//! π₀-FAST 的 PaliGemma 主干与自回归动作 token 解码。
//!
//! FAST 推理只使用 PaliGemma：图像与提示词构成双向前缀，动作 token 逐个解码，
//! 再由 FAST 分词器还原为连续动作。动作专家不参与推理。

use anyhow::{Result, ensure};
use burn::module::Module;
use burn::nn::{EmbeddingConfig, Linear, LinearConfig};
use burn::tensor::{Bool, Device, Int, Tensor, TensorData, s};

use crate::policy::checkpoint_constant;

use super::super::gemma::{Pi0LangLayer, Pi0RmsNorm, gemma_spec};
use super::super::model::{
    Pi0LanguageModel, Pi0PaliGemmaModel, Pi0Paligemma, Pi0Projector, attend, heads, prefix_mask,
    prefix_positions, rope,
};
use super::super::vision::{PI0_SIGLIP, Pi0VisionTower};
use super::config::Pi0FastConfig;

const RMS_EPSILON: f64 = 1e-6;
const VOCABULARY: usize = 257_152;

#[derive(Clone, Debug)]
pub(super) struct Pi0FastKv {
    key: Tensor<4>,
    value: Tensor<4>,
}

/// 一次解码的观测输入：相机张量、真实相机标记与语言 token。
pub(super) struct Pi0FastObservation<'a> {
    pub images: Vec<Tensor<4>>,
    pub image_pads: &'a [bool],
    pub tokens: &'a [i64],
    pub valid: &'a [bool],
}

#[derive(Module, Debug)]
pub(super) struct Pi0FastNet {
    pub(super) paligemma: Pi0Paligemma,
    pub(super) lm_head: Linear,
}

impl Pi0FastNet {
    pub(super) fn init(cfg: &Pi0FastConfig, device: &Device) -> Result<Self> {
        let spec = gemma_spec(&cfg.paligemma_variant)?;
        ensure!(
            PI0_SIGLIP.tokens() == (cfg.image_resolution[0] / PI0_SIGLIP.patch).pow(2),
            "image resolution disagrees with the SigLIP patch grid"
        );
        Ok(Self {
            paligemma: Pi0Paligemma {
                model: Pi0PaliGemmaModel {
                    language_model: Pi0LanguageModel {
                        embed_tokens: EmbeddingConfig::new(VOCABULARY, spec.width).init(device),
                        layers: (0..spec.depth)
                            .map(|_| Pi0LangLayer::init(&spec, RMS_EPSILON, device))
                            .collect(),
                        norm: Pi0RmsNorm::init(spec.width, RMS_EPSILON, device),
                    },
                    vision_tower: Pi0VisionTower::init(&PI0_SIGLIP, device),
                    multi_modal_projector: Pi0Projector {
                        linear: LinearConfig::new(PI0_SIGLIP.hidden, spec.width).init(device),
                    },
                },
            },
            lm_head: LinearConfig::new(spec.width, VOCABULARY)
                .with_bias(false)
                .init(device),
        })
    }

    /// 图像（含空相机）与语言 token 拼成双向前缀；`image_pads` 标记真实相机。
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
            .paligemma
            .model
            .language_model
            .embed_tokens
            .forward(inputs);
        let scale = checkpoint_constant((language.dims()[2] as f32).sqrt(), dtype);
        let language = language * f64::from(scale);
        let mut embeddings = Vec::with_capacity(images.len() + 1);
        let mut pads = Vec::with_capacity(PI0_SIGLIP.tokens() * images.len() + valid.len());
        for (image, &pad) in images.into_iter().zip(image_pads) {
            let visual = self.paligemma.model.vision_tower.forward(image);
            let projected = self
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

    /// 前缀全量前向，缓存每层 K/V 并返回最终 norm 后的隐状态。
    fn prefill(
        &self,
        prefix: Tensor<3>,
        pads: &[bool],
        dtype: &str,
        device: &Device,
    ) -> (Vec<Pi0FastKv>, Tensor<3>) {
        let positions = prefix_positions(pads);
        let blocked = prefix_mask(pads, device);
        let language = &self.paligemma.model.language_model;
        let mut hidden = prefix;
        let mut cache = Vec::with_capacity(language.layers.len());
        for layer in &language.layers {
            let normalized = layer.input_layernorm.forward(hidden.clone());
            let query = heads(layer.self_attn.q(normalized.clone()), layer.self_attn.heads);
            let query = rope(query, &positions, dtype);
            let (key, value) = layer.self_attn.kv(normalized);
            let key = rope(heads(key, layer.self_attn.kv_heads), &positions, dtype);
            let value = heads(value, layer.self_attn.kv_heads);
            let attended = attend(query, key.clone(), value.clone(), blocked.clone());
            let residual = hidden + layer.self_attn.out(attended);
            hidden = residual.clone()
                + layer
                    .mlp
                    .forward(layer.post_attention_layernorm.forward(residual));
            cache.push(Pi0FastKv { key, value });
        }
        (cache, language.norm.forward(hidden))
    }

    /// 追加单个 token 并更新 K/V 缓存；`blocked` 屏蔽前缀里的填充位置。
    fn decode_step(
        &self,
        embedding: Tensor<3>,
        position: usize,
        cache: &mut [Pi0FastKv],
        blocked: Tensor<4, Bool>,
        dtype: &str,
    ) -> Tensor<3> {
        let language = &self.paligemma.model.language_model;
        let mut hidden = embedding;
        for (layer, slot) in language.layers.iter().zip(cache.iter_mut()) {
            let normalized = layer.input_layernorm.forward(hidden.clone());
            let query = heads(layer.self_attn.q(normalized.clone()), layer.self_attn.heads);
            let query = rope(query, &[position], dtype);
            let (key, value) = layer.self_attn.kv(normalized);
            let key = rope(heads(key, layer.self_attn.kv_heads), &[position], dtype);
            let value = heads(value, layer.self_attn.kv_heads);
            let key = Tensor::cat(vec![slot.key.clone(), key], 2);
            let value = Tensor::cat(vec![slot.value.clone(), value], 2);
            slot.key = key.clone();
            slot.value = value.clone();
            let attended = attend(query, key, value, blocked.clone());
            let residual = hidden + layer.self_attn.out(attended);
            hidden = residual.clone()
                + layer
                    .mlp
                    .forward(layer.post_attention_layernorm.forward(residual));
        }
        language.norm.forward(hidden)
    }

    /// 完整解码：前缀预填充，然后逐 token 贪心解码，直到 `stop` 或步数上限。
    pub(super) fn sample(
        &self,
        observation: Pi0FastObservation,
        cfg: &Pi0FastConfig,
        stop: usize,
        device: &Device,
    ) -> Result<Vec<usize>> {
        let (prefix, pads) = self.embed_prefix(
            observation.images,
            observation.image_pads,
            observation.tokens,
            observation.valid,
            &cfg.dtype,
            device,
        )?;
        let (mut cache, hidden) = self.prefill(prefix, &pads, &cfg.dtype, device);
        let length = hidden.dims()[1];
        let mut token = self.argmax(hidden.slice(s![.., length - 1..length, ..]));
        let mut generated = vec![token];
        let valid = pads.iter().filter(|&&pad| pad).count();
        for step in 1..cfg.max_decoding_steps {
            if token == stop {
                break;
            }
            let inputs =
                Tensor::<2, Int>::from_data(TensorData::new(vec![token as i64], [1, 1]), device);
            let embedding = self
                .paligemma
                .model
                .language_model
                .embed_tokens
                .forward(inputs);
            let scale = checkpoint_constant((embedding.dims()[2] as f32).sqrt(), &cfg.dtype);
            let embedding = embedding * f64::from(scale);
            let mut blocked = Vec::with_capacity(pads.len() + step);
            blocked.extend(pads.iter().map(|&pad| !pad));
            blocked.extend(std::iter::repeat_n(false, step));
            let keys = pads.len() + step;
            let blocked =
                Tensor::<4, Bool>::from_data(TensorData::new(blocked, [1, 1, 1, keys]), device);
            let hidden =
                self.decode_step(embedding, valid + step - 1, &mut cache, blocked, &cfg.dtype);
            token = self.argmax(hidden);
            generated.push(token);
        }
        Ok(generated)
    }

    /// 对 `[1, 1, vocab]` 的 logits 取第一个最大值的下标。
    fn argmax(&self, hidden: Tensor<3>) -> usize {
        let logits = self.lm_head.forward(hidden);
        let vocab = logits.dims()[2];
        let values: Vec<f32> = logits.reshape([vocab]).into_data().iter::<f32>().collect();
        let mut best = 0usize;
        for (index, &value) in values.iter().enumerate() {
            if value > values[best] {
                best = index;
            }
        }
        best
    }
}
