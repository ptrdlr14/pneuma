//! π₀ 的 PaliGemma 前缀与 Gemma 动作专家联合前向。
//!
//! 与 π₀.₅ 的差异在 suffix：π₀ 把连续 state 与动作时间 MLP 一起送入专家，
//! 不使用 adaRMS，也不把 state 离散化进提示词。

use anyhow::{Result, ensure};
use burn::module::Module;
use burn::nn::{Embedding, EmbeddingConfig, Linear, LinearConfig};
use burn::tensor::activation::{silu, softmax};
use burn::tensor::{Bool, Device, Int, Tensor, TensorData, s};

use super::{
    config::Pi0Config,
    gemma::{Pi0ExpertLayer, Pi0GemmaSpec, Pi0LangLayer, Pi0RmsNorm, gemma_spec},
    vision::{PI0_SIGLIP, Pi0VisionTower},
};

const RMS_EPSILON: f64 = 1e-6;
const ROPE_THETA: f64 = 10_000.0;

#[derive(Clone, Debug)]
pub(super) struct Pi0KvCache {
    key: Tensor<4>,
    value: Tensor<4>,
}

#[derive(Module, Debug)]
pub(super) struct Pi0Projector {
    pub(super) linear: Linear,
}

#[derive(Module, Debug)]
pub(super) struct Pi0LanguageModel {
    pub(super) embed_tokens: Embedding,
    pub(super) layers: Vec<Pi0LangLayer>,
    pub(super) norm: Pi0RmsNorm,
}

#[derive(Module, Debug)]
pub(super) struct Pi0PaliGemmaModel {
    pub(super) language_model: Pi0LanguageModel,
    pub(super) vision_tower: Pi0VisionTower,
    pub(super) multi_modal_projector: Pi0Projector,
}

#[derive(Module, Debug)]
pub(super) struct Pi0Paligemma {
    pub(super) model: Pi0PaliGemmaModel,
}

#[derive(Module, Debug)]
pub(super) struct Pi0ExpertModel {
    pub(super) layers: Vec<Pi0ExpertLayer>,
    pub(super) norm: Pi0RmsNorm,
}

#[derive(Module, Debug)]
pub(super) struct Pi0GemmaExpert {
    pub(super) model: Pi0ExpertModel,
}

#[derive(Module, Debug)]
pub(super) struct Pi0PaligemmaWithExpert {
    pub(super) paligemma: Pi0Paligemma,
    pub(super) gemma_expert: Pi0GemmaExpert,
}

/// 一次推理的观测输入：相机张量、真实相机标记与语言 token。
pub(super) struct Pi0Observation<'a> {
    pub images: Vec<Tensor<4>>,
    pub image_pads: &'a [bool],
    pub tokens: &'a [i64],
    pub valid: &'a [bool],
}

#[derive(Module, Debug)]
pub(super) struct Pi0Net {
    pub(super) paligemma_with_expert: Pi0PaligemmaWithExpert,
    pub(super) state_proj: Linear,
    pub(super) action_in_proj: Linear,
    pub(super) action_out_proj: Linear,
    pub(super) action_time_mlp_in: Linear,
    pub(super) action_time_mlp_out: Linear,
}

impl Pi0Net {
    pub(super) fn init(cfg: &Pi0Config, device: &Device) -> Result<Self> {
        let lang: Pi0GemmaSpec = gemma_spec(&cfg.paligemma_variant)?;
        let expert: Pi0GemmaSpec = gemma_spec(&cfg.action_expert_variant)?;
        ensure!(
            lang.head_dim == expert.head_dim,
            "language and expert head dims must match for joint attention"
        );
        ensure!(
            PI0_SIGLIP.tokens() == (cfg.image_resolution[0] / PI0_SIGLIP.patch).pow(2),
            "image resolution disagrees with the SigLIP patch grid"
        );
        Ok(Self {
            paligemma_with_expert: Pi0PaligemmaWithExpert {
                paligemma: Pi0Paligemma {
                    model: Pi0PaliGemmaModel {
                        language_model: Pi0LanguageModel {
                            embed_tokens: EmbeddingConfig::new(257_152, lang.width).init(device),
                            layers: (0..lang.depth)
                                .map(|_| Pi0LangLayer::init(&lang, RMS_EPSILON, device))
                                .collect(),
                            norm: Pi0RmsNorm::init(lang.width, RMS_EPSILON, device),
                        },
                        vision_tower: Pi0VisionTower::init(&PI0_SIGLIP, device),
                        multi_modal_projector: Pi0Projector {
                            linear: LinearConfig::new(PI0_SIGLIP.hidden, lang.width).init(device),
                        },
                    },
                },
                gemma_expert: Pi0GemmaExpert {
                    model: Pi0ExpertModel {
                        layers: (0..expert.depth)
                            .map(|_| Pi0ExpertLayer::init(&expert, RMS_EPSILON, device))
                            .collect(),
                        norm: Pi0RmsNorm::init(expert.width, RMS_EPSILON, device),
                    },
                },
            },
            state_proj: LinearConfig::new(cfg.max_state_dim, expert.width).init(device),
            action_in_proj: LinearConfig::new(cfg.max_action_dim, expert.width).init(device),
            action_out_proj: LinearConfig::new(expert.width, cfg.max_action_dim).init(device),
            action_time_mlp_in: LinearConfig::new(expert.width * 2, expert.width).init(device),
            action_time_mlp_out: LinearConfig::new(expert.width, expert.width).init(device),
        })
    }

    /// 图像（含空相机）与语言 token 拼成前缀；`image_pads` 标记真实相机。
    pub(super) fn embed_prefix(
        &self,
        images: Vec<Tensor<4>>,
        image_pads: &[bool],
        tokens: &[i64],
        valid: &[bool],
        dtype: &str,
        device: &Device,
    ) -> Result<(Tensor<3>, Vec<bool>)> {
        ensure!(
            images.len() == image_pads.len(),
            "image count and mask disagree"
        );
        let inputs = Tensor::<2, Int>::from_data(
            TensorData::new(tokens.to_vec(), [1, tokens.len()]),
            device,
        );
        let language = self
            .paligemma_with_expert
            .paligemma
            .model
            .language_model
            .embed_tokens
            .forward(inputs);
        // 官方把 sqrt(hidden_size) 存为模型精度缓冲：bf16 checkpoint 先按 bf16 取整，
        // 再随权重上采到推理精度。该缓冲不落盘，重载时按配置重建。
        let scale = crate::policy::checkpoint_constant((language.dims()[2] as f32).sqrt(), dtype);
        let language = language * f64::from(scale);
        let mut embeddings = Vec::with_capacity(images.len() + 1);
        let mut pads = Vec::with_capacity(PI0_SIGLIP.tokens() * images.len() + valid.len());
        for (image, &pad) in images.into_iter().zip(image_pads) {
            let visual = self
                .paligemma_with_expert
                .paligemma
                .model
                .vision_tower
                .forward(image);
            let projected = self
                .paligemma_with_expert
                .paligemma
                .model
                .multi_modal_projector
                .linear
                .forward(visual);
            embeddings.push(projected);
            pads.extend(std::iter::repeat_n(pad, PI0_SIGLIP.tokens()));
        }
        ensure!(
            language.dims()[1] == valid.len(),
            "language tokens and mask disagree"
        );
        embeddings.push(language);
        pads.extend_from_slice(valid);
        Ok((Tensor::cat(embeddings, 1), pads))
    }

    /// 前缀只走语言模型，缓存每层的 K/V 供去噪步骤复用。
    fn prefill(
        &self,
        prefix: Tensor<3>,
        pads: &[bool],
        dtype: &str,
        device: &Device,
    ) -> Vec<Pi0KvCache> {
        let positions = prefix_positions(pads);
        let blocked = prefix_mask(pads, device);
        let language = &self.paligemma_with_expert.paligemma.model.language_model;
        let mut x = prefix;
        let mut cache = Vec::with_capacity(language.layers.len());
        for layer in &language.layers {
            let normalized = layer.input_layernorm.forward(x.clone());
            let query = heads(layer.self_attn.q(normalized.clone()), layer.self_attn.heads);
            let query = rope(query, &positions, dtype);
            let (key, value) = layer.self_attn.kv(normalized);
            let key = rope(heads(key, layer.self_attn.kv_heads), &positions, dtype);
            let value = heads(value, layer.self_attn.kv_heads);
            let attended = attend(query, key.clone(), value.clone(), blocked.clone());
            let residual = x + layer.self_attn.out(attended);
            x = residual.clone()
                + layer
                    .mlp
                    .forward(layer.post_attention_layernorm.forward(residual));
            cache.push(Pi0KvCache { key, value });
        }
        cache
    }

    /// 单个去噪步：state 与动作 token 与缓存前缀联合注意力。
    fn denoise(
        &self,
        suffix: Tensor<3>,
        cache: &[Pi0KvCache],
        pads: &[bool],
        offset: usize,
        dtype: &str,
        device: &Device,
    ) -> Tensor<3> {
        let expert = &self.paligemma_with_expert.gemma_expert.model;
        let steps = suffix.dims()[1];
        let positions: Vec<usize> = (offset..offset + steps).collect();
        let keys = pads.len() + steps;
        let mut blocked = Vec::with_capacity(steps * keys);
        // 官方 att_masks：state 属于自己的块，只能看前缀与自己；动作块可以看 state 与全部动作。
        for query in 0..steps {
            for &valid in pads {
                blocked.push(!valid);
            }
            for key in 0..steps {
                blocked.push(!(key == 0 || query >= 1));
            }
        }
        let mask =
            Tensor::<4, Bool>::from_data(TensorData::new(blocked, [1, 1, steps, keys]), device);
        let mut hidden = suffix;
        for (layer, cache) in expert.layers.iter().zip(cache) {
            let normalized = layer.input_layernorm.forward(hidden.clone());
            let query = heads(layer.self_attn.q(normalized.clone()), layer.self_attn.heads);
            let query = rope(query, &positions, dtype);
            let (key, value) = layer.self_attn.kv(normalized);
            let key = rope(heads(key, layer.self_attn.kv_heads), &positions, dtype);
            let value = heads(value, layer.self_attn.kv_heads);
            let key = Tensor::cat(vec![cache.key.clone(), key], 2);
            let value = Tensor::cat(vec![cache.value.clone(), value], 2);
            let attended = attend(query, key, value, mask.clone());
            let residual = hidden + layer.self_attn.out(attended);
            hidden = residual.clone()
                + layer
                    .mlp
                    .forward(layer.post_attention_layernorm.forward(residual));
        }
        expert.norm.forward(hidden)
    }

    /// 完整采样：前缀预填充与 `num_inference_steps` 次 Euler 积分。
    pub(super) fn sample(
        &self,
        observation: Pi0Observation,
        state: Tensor<2>,
        noise: Tensor<3>,
        cfg: &Pi0Config,
        device: &Device,
    ) -> Result<Tensor<3>> {
        ensure!(
            state.dims() == [1, cfg.max_state_dim],
            "pi0 requires state padded to max_state_dim"
        );
        let (prefix, pads) = self.embed_prefix(
            observation.images,
            observation.image_pads,
            observation.tokens,
            observation.valid,
            &cfg.dtype,
            device,
        )?;
        let cache = self.prefill(prefix, &pads, &cfg.dtype, device);
        let offset = pads.iter().filter(|&&valid| valid).count();
        let state_embedding = self.state_proj.forward(state).reshape([1, 1, -1]);
        let mut x = noise;
        let dt = -1.0 / cfg.num_inference_steps as f64;
        for step in 0..cfg.num_inference_steps {
            let time = (1.0 + step as f64 * dt) as f32;
            let action_embedding = self.action_in_proj.forward(x.clone());
            let time_embedding = self.time_embedding(time, cfg, device);
            let width = time_embedding.dims()[1];
            let time_embedding =
                time_embedding
                    .reshape([1, 1, width])
                    .expand([1, cfg.chunk_size, width]);
            let fused = Tensor::cat(vec![action_embedding, time_embedding], 2);
            let fused = self
                .action_time_mlp_out
                .forward(silu(self.action_time_mlp_in.forward(fused)));
            let suffix = Tensor::cat(vec![state_embedding.clone(), fused], 1);
            let hidden = self.denoise(suffix, &cache, &pads, offset, &cfg.dtype, device);
            let actions = hidden.slice(s![.., 1.., ..]);
            let velocity = self.action_out_proj.forward(actions);
            x = x + velocity * dt;
        }
        Ok(x)
    }

    fn time_embedding(&self, time: f32, cfg: &Pi0Config, device: &Device) -> Tensor<2> {
        let dim = self.action_time_mlp_in.weight.val().dims()[1];
        let half = dim / 2;
        // 官方在 float64 中计算正弦输入，再转回模型精度。
        let radians: Vec<f64> = (0..half)
            .map(|i| {
                let fraction = i as f64 / (half - 1) as f64;
                let period = cfg.min_period * (cfg.max_period / cfg.min_period).powf(fraction);
                time as f64 * (2.0 * std::f64::consts::PI / period)
            })
            .collect();
        let values: Vec<f32> = radians
            .iter()
            .map(|x| x.sin() as f32)
            .chain(radians.iter().map(|x| x.cos() as f32))
            .collect();
        crate::policy::float_tensor(values, [1, dim], device)
    }
}

pub(super) fn heads(x: Tensor<3>, count: usize) -> Tensor<4> {
    let [batch, seq, dim] = x.dims();
    x.reshape([batch, seq, count, dim / count])
        .permute([0, 2, 1, 3])
}

pub(super) fn rope(x: Tensor<4>, positions: &[usize], dtype: &str) -> Tensor<4> {
    let [_, _, seq, width] = x.dims();
    let half = width / 2;
    // 官方先在 f32 中算逆频率，再按 checkpoint 精度取整；相位由 f32 位置乘该频率得到。
    let frequencies: Vec<f32> = (0..half)
        .map(|i| {
            let exponent = 2.0 * i as f32 / width as f32;
            crate::policy::checkpoint_constant(1.0 / (ROPE_THETA as f32).powf(exponent), dtype)
        })
        .collect();
    let values: Vec<f32> = positions
        .iter()
        .flat_map(|&position| {
            frequencies
                .iter()
                .map(move |&frequency| position as f32 * frequency)
        })
        .collect();
    let angle = crate::policy::float_tensor(values, [1, 1, seq, half], &x.device());
    let (sin, cos) = (angle.clone().sin(), angle.cos());
    let first = x.clone().slice(s![.., .., .., ..half]);
    let second = x.slice(s![.., .., .., half..]);
    Tensor::cat(
        vec![
            first.clone() * cos.clone() - second.clone() * sin.clone(),
            second * cos + first * sin,
        ],
        3,
    )
}

fn repeat_kv(x: Tensor<4>, groups: usize) -> Tensor<4> {
    if groups == 1 {
        return x;
    }
    let [batch, heads, seq, width] = x.dims();
    x.reshape([batch, heads, 1, seq, width])
        .expand([batch, heads, groups, seq, width])
        .reshape([batch, heads * groups, seq, width])
}

pub(super) fn attend(
    q: Tensor<4>,
    k: Tensor<4>,
    v: Tensor<4>,
    blocked: Tensor<4, Bool>,
) -> Tensor<3> {
    let [batch, heads, seq, width] = q.dims();
    let groups = heads / k.dims()[1];
    let scores = q.matmul(repeat_kv(k, groups).swap_dims(2, 3)) / (width as f64).sqrt();
    let probabilities = softmax(scores.mask_fill(blocked, f32::MIN), 3);
    probabilities
        .matmul(repeat_kv(v, groups))
        .permute([0, 2, 1, 3])
        .reshape([batch, seq, heads * width])
}

pub(super) fn prefix_positions(pads: &[bool]) -> Vec<usize> {
    let mut count = 0usize;
    pads.iter()
        .map(|&valid| {
            count += usize::from(valid);
            count.saturating_sub(1)
        })
        .collect()
}

pub(super) fn prefix_mask(pads: &[bool], device: &Device) -> Tensor<4, Bool> {
    let seq = pads.len();
    let blocked: Vec<bool> = (0..seq)
        .flat_map(|query| (0..seq).map(move |key| !pads[query] || !pads[key]))
        .collect();
    Tensor::from_data(TensorData::new(blocked, [1, 1, seq, seq]), device)
}
