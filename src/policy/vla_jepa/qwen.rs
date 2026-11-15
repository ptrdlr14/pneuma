//! Qwen3-VL 主干：SigLIP 式视觉塔、M-RoPE 文本塔与多模态提示词构造。
//!
//! 只实现推理所需路径：图像按固定分辨率分块，文本按 Qwen 聊天模板拼装，
//! 取最后一个解码层的 embodied action token 隐状态交给动作头。

use std::path::Path;

use anyhow::{Context, Result, ensure};
use burn::module::Module;
use burn::nn::{
    Embedding, EmbeddingConfig, LayerNorm, LayerNormConfig, Linear, LinearConfig, RmsNorm,
    RmsNormConfig,
};
use burn::tensor::activation::{gelu, gelu_approximate, silu, softmax};
use burn::tensor::{Device, Int, Tensor, TensorData, s};
use serde::Deserialize;
use tokenizers::{AddedToken, Tokenizer};

const VISION_START: &str = "<|vision_start|>";

/// Qwen3-VL-2B 的推理常量；从 `qwen/config.json` 读取并校验。
#[derive(Clone, Debug)]
pub(super) struct QwenSpec {
    pub text_width: usize,
    pub text_heads: usize,
    pub text_kv_heads: usize,
    pub head_dim: usize,
    pub text_intermediate: usize,
    pub text_layers: usize,
    pub vocab: usize,
    pub epsilon: f64,
    pub rope_theta: f64,
    pub mrope_section: [usize; 3],
    pub vision_width: usize,
    pub vision_heads: usize,
    pub vision_intermediate: usize,
    pub vision_out: usize,
    pub vision_layers: usize,
    pub patch: usize,
    pub temporal_patch: usize,
    pub merge: usize,
    pub positions: usize,
    pub deepstack: Vec<usize>,
}

#[derive(Deserialize)]
struct QwenConfigFile {
    vision_config: VisionConfigFile,
    text_config: TextConfigFile,
}

#[derive(Deserialize)]
struct VisionConfigFile {
    depth: usize,
    hidden_size: usize,
    num_heads: usize,
    intermediate_size: usize,
    out_hidden_size: usize,
    patch_size: usize,
    temporal_patch_size: usize,
    spatial_merge_size: usize,
    num_position_embeddings: usize,
    deepstack_visual_indexes: Vec<usize>,
}

#[derive(Deserialize)]
struct TextConfigFile {
    hidden_size: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    vocab_size: usize,
    rms_norm_eps: f64,
    #[serde(default)]
    rope_theta: Option<f64>,
    #[serde(default)]
    rope_parameters: Option<RopeConfigFile>,
    #[serde(default)]
    rope_scaling: Option<RopeScalingFile>,
}

#[derive(Deserialize)]
struct RopeConfigFile {
    #[serde(default)]
    rope_theta: Option<f64>,
    #[serde(default)]
    mrope_section: Option<[usize; 3]>,
}

#[derive(Deserialize)]
struct RopeScalingFile {
    #[serde(default)]
    mrope_section: Option<[usize; 3]>,
}

impl QwenSpec {
    pub(super) fn parse(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path.join("config.json"))
            .with_context(|| format!("reading {}", path.join("config.json").display()))?;
        let config: QwenConfigFile =
            serde_json::from_slice(&bytes).context("parsing Qwen3-VL config.json")?;
        let text = &config.text_config;
        let rope_theta = text
            .rope_parameters
            .as_ref()
            .and_then(|rope| rope.rope_theta)
            .or(text.rope_theta)
            .unwrap_or(5_000_000.0);
        let mrope_section = text
            .rope_parameters
            .as_ref()
            .and_then(|rope| rope.mrope_section)
            .or_else(|| {
                text.rope_scaling
                    .as_ref()
                    .and_then(|scaling| scaling.mrope_section)
            })
            .unwrap_or([24, 20, 20]);
        let spec = Self {
            text_width: config.text_config.hidden_size,
            text_heads: config.text_config.num_attention_heads,
            text_kv_heads: config.text_config.num_key_value_heads,
            head_dim: config.text_config.head_dim,
            text_intermediate: config.text_config.intermediate_size,
            text_layers: config.text_config.num_hidden_layers,
            vocab: config.text_config.vocab_size,
            epsilon: config.text_config.rms_norm_eps,
            rope_theta,
            mrope_section,
            vision_width: config.vision_config.hidden_size,
            vision_heads: config.vision_config.num_heads,
            vision_intermediate: config.vision_config.intermediate_size,
            vision_out: config.vision_config.out_hidden_size,
            vision_layers: config.vision_config.depth,
            patch: config.vision_config.patch_size,
            temporal_patch: config.vision_config.temporal_patch_size,
            merge: config.vision_config.spatial_merge_size,
            positions: config.vision_config.num_position_embeddings,
            deepstack: config.vision_config.deepstack_visual_indexes,
        };
        spec.validate()?;
        Ok(spec)
    }

    fn validate(&self) -> Result<()> {
        ensure!(self.text_width == 2048, "only Qwen3-VL-2B is supported");
        ensure!(
            self.text_heads * self.head_dim == self.text_width,
            "text attention geometry is inconsistent"
        );
        ensure!(
            self.text_heads == self.text_kv_heads * 2,
            "text GQA ratio must be 2"
        );
        ensure!(
            self.text_layers == 28 && self.text_intermediate == 6144 && self.vocab == 151936,
            "unsupported Qwen3-VL text geometry"
        );
        ensure!(
            self.vision_width == 1024
                && self.vision_heads * (self.vision_width / self.vision_heads) == self.vision_width
                && self.vision_layers == 24
                && self.vision_out == self.text_width,
            "unsupported Qwen3-VL vision geometry"
        );
        ensure!(
            self.patch == 16 && self.temporal_patch == 2 && self.merge == 2,
            "unsupported Qwen3-VL patch geometry"
        );
        ensure!(
            self.positions == 2304 && self.deepstack.len() == 3,
            "unsupported Qwen3-VL vision positions"
        );
        ensure!(
            self.mrope_section.iter().sum::<usize>() == self.head_dim / 2,
            "M-RoPE sections must cover half the head dimension"
        );
        Ok(())
    }
}

#[derive(Module, Debug)]
pub(super) struct Qwen3VlModel {
    pub(super) visual: Qwen3VlVision,
    pub(super) language_model: Qwen3VlTextModel,
}

#[derive(Module, Debug)]
pub(super) struct Qwen3VlVision {
    patch_embed: VisionPatchEmbed,
    pos_embed: Embedding,
    blocks: Vec<VisionBlock>,
    merger: VisionMerger,
    deepstack_merger_list: Vec<VisionMerger>,
}

#[derive(Module, Debug)]
struct VisionPatchEmbed {
    proj: burn::nn::conv::Conv3d,
}

#[derive(Module, Debug)]
struct VisionBlock {
    norm1: LayerNorm,
    norm2: LayerNorm,
    attn: VisionAttention,
    mlp: VisionMlp,
}

#[derive(Module, Debug)]
struct VisionAttention {
    qkv: Linear,
    proj: Linear,
}

#[derive(Module, Debug)]
struct VisionMlp {
    linear_fc1: Linear,
    linear_fc2: Linear,
}

#[derive(Module, Debug)]
struct VisionMerger {
    norm: LayerNorm,
    linear_fc1: Linear,
    linear_fc2: Linear,
}

#[derive(Module, Debug)]
pub(super) struct Qwen3VlTextModel {
    embed_tokens: Embedding,
    layers: Vec<TextLayer>,
    #[allow(dead_code)]
    norm: RmsNorm,
}

#[derive(Module, Debug)]
struct TextLayer {
    input_layernorm: RmsNorm,
    post_attention_layernorm: RmsNorm,
    self_attn: TextAttention,
    mlp: TextMlp,
}

#[derive(Module, Debug)]
struct TextAttention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
}

#[derive(Module, Debug)]
struct TextMlp {
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
}

impl Qwen3VlModel {
    pub(super) fn init(spec: &QwenSpec, device: &Device) -> Self {
        let vision_linear =
            |input: usize, output: usize| LinearConfig::new(input, output).init(device);
        Self {
            visual: Qwen3VlVision {
                patch_embed: VisionPatchEmbed {
                    proj: burn::nn::conv::Conv3dConfig::new(
                        [3, spec.vision_width],
                        [spec.temporal_patch, spec.patch, spec.patch],
                    )
                    .with_stride([spec.temporal_patch, spec.patch, spec.patch])
                    .init(device),
                },
                pos_embed: EmbeddingConfig::new(spec.positions, spec.vision_width).init(device),
                blocks: (0..spec.vision_layers)
                    .map(|_| VisionBlock {
                        norm1: LayerNormConfig::new(spec.vision_width)
                            .with_epsilon(1e-6)
                            .init(device),
                        norm2: LayerNormConfig::new(spec.vision_width)
                            .with_epsilon(1e-6)
                            .init(device),
                        attn: VisionAttention {
                            qkv: vision_linear(spec.vision_width, spec.vision_width * 3),
                            proj: vision_linear(spec.vision_width, spec.vision_width),
                        },
                        mlp: VisionMlp {
                            linear_fc1: vision_linear(spec.vision_width, spec.vision_intermediate),
                            linear_fc2: vision_linear(spec.vision_intermediate, spec.vision_width),
                        },
                    })
                    .collect(),
                merger: VisionMerger {
                    norm: LayerNormConfig::new(spec.vision_width)
                        .with_epsilon(1e-6)
                        .init(device),
                    linear_fc1: vision_linear(
                        spec.vision_width * spec.merge * spec.merge,
                        spec.vision_width * spec.merge * spec.merge,
                    ),
                    linear_fc2: vision_linear(
                        spec.vision_width * spec.merge * spec.merge,
                        spec.vision_out,
                    ),
                },
                deepstack_merger_list: (0..spec.deepstack.len())
                    .map(|_| VisionMerger {
                        norm: LayerNormConfig::new(spec.vision_width * spec.merge * spec.merge)
                            .with_epsilon(1e-6)
                            .init(device),
                        linear_fc1: vision_linear(
                            spec.vision_width * spec.merge * spec.merge,
                            spec.vision_width * spec.merge * spec.merge,
                        ),
                        linear_fc2: vision_linear(
                            spec.vision_width * spec.merge * spec.merge,
                            spec.vision_out,
                        ),
                    })
                    .collect(),
            },
            language_model: Qwen3VlTextModel {
                embed_tokens: EmbeddingConfig::new(spec.vocab, spec.text_width).init(device),
                layers: (0..spec.text_layers)
                    .map(|_| TextLayer {
                        input_layernorm: RmsNormConfig::new(spec.text_width)
                            .with_epsilon(spec.epsilon)
                            .init(device),
                        post_attention_layernorm: RmsNormConfig::new(spec.text_width)
                            .with_epsilon(spec.epsilon)
                            .init(device),
                        self_attn: TextAttention {
                            q_proj: LinearConfig::new(
                                spec.text_width,
                                spec.text_heads * spec.head_dim,
                            )
                            .with_bias(false)
                            .init(device),
                            k_proj: LinearConfig::new(
                                spec.text_width,
                                spec.text_kv_heads * spec.head_dim,
                            )
                            .with_bias(false)
                            .init(device),
                            v_proj: LinearConfig::new(
                                spec.text_width,
                                spec.text_kv_heads * spec.head_dim,
                            )
                            .with_bias(false)
                            .init(device),
                            o_proj: LinearConfig::new(
                                spec.text_heads * spec.head_dim,
                                spec.text_width,
                            )
                            .with_bias(false)
                            .init(device),
                            q_norm: RmsNormConfig::new(spec.head_dim)
                                .with_epsilon(spec.epsilon)
                                .init(device),
                            k_norm: RmsNormConfig::new(spec.head_dim)
                                .with_epsilon(spec.epsilon)
                                .init(device),
                        },
                        mlp: TextMlp {
                            gate_proj: LinearConfig::new(spec.text_width, spec.text_intermediate)
                                .with_bias(false)
                                .init(device),
                            up_proj: LinearConfig::new(spec.text_width, spec.text_intermediate)
                                .with_bias(false)
                                .init(device),
                            down_proj: LinearConfig::new(spec.text_intermediate, spec.text_width)
                                .with_bias(false)
                                .init(device),
                        },
                    })
                    .collect(),
                norm: RmsNormConfig::new(spec.text_width)
                    .with_epsilon(spec.epsilon)
                    .init(device),
            },
        }
    }
}

impl Qwen3VlVision {
    /// 单张图像前向：`patches` 为 `[num_patches, 3, 2, 16, 16]`，返回合并后的视觉 token 与 deepstack 特征。
    pub(super) fn forward_image(
        &self,
        patches: Tensor<5>,
        spec: &QwenSpec,
        device: &Device,
    ) -> Result<(Tensor<2>, Vec<Tensor<2>>)> {
        let [patches_count, _, _, _, _] = patches.dims();
        let mut hidden = self
            .patch_embed
            .proj
            .forward(patches)
            .reshape([patches_count, spec.vision_width]);
        let (indices, weights) = vision_position_embeddings(
            patches_count,
            spec.merge,
            (spec.positions as f64).sqrt() as usize,
        );
        let indices =
            Tensor::<2, Int>::from_data(TensorData::new(indices, [patches_count, 4]), device);
        let weights = crate::policy::float_tensor(weights, [patches_count, 4, 1], device);
        let position = self.pos_embed.forward(indices).mul(weights).sum_dim(1);
        hidden = hidden + position.reshape([patches_count, spec.vision_width]);

        let (cos, sin) = vision_rope(patches_count, spec, device);
        let mut deepstack = Vec::with_capacity(spec.deepstack.len());
        for (index, block) in self.blocks.iter().enumerate() {
            hidden = block.forward(hidden, cos.clone(), sin.clone(), spec);
            if let Some(position) = spec.deepstack.iter().position(|&layer| layer == index) {
                deepstack.push(self.deepstack_merger_list[position].forward(
                    hidden.clone(),
                    true,
                    spec,
                ));
            }
        }
        let merged = self.merger.forward(hidden, false, spec);
        Ok((merged, deepstack))
    }
}

impl VisionBlock {
    fn forward(
        &self,
        hidden: Tensor<2>,
        cos: Tensor<4>,
        sin: Tensor<4>,
        spec: &QwenSpec,
    ) -> Tensor<2> {
        let [tokens, width] = hidden.dims();
        let normalized = self.norm1.forward(hidden.clone());
        let qkv = self.attn.qkv.forward(normalized);
        let heads = spec.vision_heads;
        let head_dim = width / heads;
        let q = rotate_half_rope(
            qkv.clone()
                .slice(s![.., 0..width])
                .reshape([tokens, heads, head_dim]),
            cos.clone(),
            sin.clone(),
        );
        let k = rotate_half_rope(
            qkv.clone()
                .slice(s![.., width..2 * width])
                .reshape([tokens, heads, head_dim]),
            cos,
            sin,
        );
        let v = qkv
            .slice(s![.., 2 * width..3 * width])
            .reshape([tokens, heads, head_dim]);
        let attended = full_attention(q, k, v, head_dim);
        let hidden = hidden + self.attn.proj.forward(attended);
        hidden.clone() + self.mlp.forward(self.norm2.forward(hidden))
    }
}

impl VisionMlp {
    fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        self.linear_fc2
            .forward(gelu_approximate(self.linear_fc1.forward(x)))
    }
}

impl VisionMerger {
    fn forward(&self, hidden: Tensor<2>, deepstack: bool, spec: &QwenSpec) -> Tensor<2> {
        let [tokens, _] = hidden.dims();
        let group = spec.merge * spec.merge;
        let reshaped = if deepstack {
            let shaped = hidden.reshape([tokens / group, spec.vision_width * group]);
            self.norm.forward(shaped)
        } else {
            self.norm
                .forward(hidden)
                .reshape([tokens / group, spec.vision_width * group])
        };
        self.linear_fc2
            .forward(gelu(self.linear_fc1.forward(reshaped)))
    }
}

impl Qwen3VlModel {
    /// 文本+视觉前向；返回最后一个解码层的隐状态。
    ///
    /// `image_positions` 是每张图像在文本序列里的起始位置，`deepstack` 与图像一一对应。
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward(
        &self,
        tokens: &[i64],
        image_positions: &[usize],
        image_embeds: &[Tensor<2>],
        deepstack: &[Vec<Tensor<2>>],
        positions: &[[i64; 3]],
        spec: &QwenSpec,
        device: &Device,
    ) -> Result<Tensor<3>> {
        ensure!(
            tokens.len() == positions.len(),
            "token and position counts disagree"
        );
        let sequence = tokens.len();
        let inputs =
            Tensor::<2, Int>::from_data(TensorData::new(tokens.to_vec(), [1, sequence]), device);
        let mut hidden = self.language_model.embed_tokens.forward(inputs);
        for (start, embed) in image_positions.iter().zip(image_embeds) {
            let count = embed.dims()[0];
            hidden = hidden.slice_assign(
                [0..1, *start..start + count, 0..spec.text_width],
                embed.clone().reshape([1, count, spec.text_width]),
            );
        }
        let (cos, sin) = text_rope(positions, spec, device);
        for (layer_index, layer) in self.language_model.layers.iter().enumerate() {
            hidden = layer.forward(hidden, cos.clone(), sin.clone(), spec);
            if layer_index < spec.deepstack.len() && layer_index < deepstack.len() {
                for (start, features) in image_positions.iter().zip(&deepstack[layer_index]) {
                    let count = features.dims()[0];
                    let current =
                        hidden
                            .clone()
                            .slice(s![0..1, *start..start + count, 0..spec.text_width]);
                    hidden = hidden.slice_assign(
                        [0..1, *start..start + count, 0..spec.text_width],
                        current + features.clone().reshape([1, count, spec.text_width]),
                    );
                }
            }
        }
        Ok(hidden)
    }
}

impl TextLayer {
    fn forward(
        &self,
        hidden: Tensor<3>,
        cos: Tensor<4>,
        sin: Tensor<4>,
        spec: &QwenSpec,
    ) -> Tensor<3> {
        let [batch, sequence, _] = hidden.dims();
        let normalized = self.input_layernorm.forward(hidden.clone());
        let q = self.self_attn.q_proj.forward(normalized.clone()).reshape([
            batch,
            sequence,
            spec.text_heads,
            spec.head_dim,
        ]);
        let q = self.self_attn.q_norm.forward(q);
        let k = self.self_attn.k_proj.forward(normalized.clone()).reshape([
            batch,
            sequence,
            spec.text_kv_heads,
            spec.head_dim,
        ]);
        let k = self.self_attn.k_norm.forward(k);
        let v = self.self_attn.v_proj.forward(normalized).reshape([
            batch,
            sequence,
            spec.text_kv_heads,
            spec.head_dim,
        ]);
        let q = rotate_half_rope_heads(q, cos.clone(), sin.clone());
        let k = rotate_half_rope_heads(k, cos, sin);
        let attended = causal_attention(q, k, v, spec.head_dim);
        let residual = hidden + self.self_attn.o_proj.forward(attended);
        residual.clone()
            + self
                .mlp
                .forward(self.post_attention_layernorm.forward(residual))
    }
}

impl TextMlp {
    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let gate = silu(self.gate_proj.forward(x.clone()));
        self.down_proj.forward(gate * self.up_proj.forward(x))
    }
}

fn rotate_half_rope(x: Tensor<3>, cos: Tensor<4>, sin: Tensor<4>) -> Tensor<3> {
    let [tokens, heads, width] = x.dims();
    let x = x.reshape([1, tokens, heads, width]);
    rotate_half_rope_heads(x, cos, sin).reshape([tokens, heads, width])
}

fn rotate_half_rope_heads(x: Tensor<4>, cos: Tensor<4>, sin: Tensor<4>) -> Tensor<4> {
    let [batch, sequence, heads, width] = x.dims();
    let x = x.permute([0, 2, 1, 3]);
    let half = width / 2;
    let first = x.clone().slice(s![.., .., .., 0..half]);
    let second = x.clone().slice(s![.., .., .., half..width]);
    let rotated = Tensor::cat(vec![second.clone().neg(), first.clone()], 3);
    let out = x * cos + rotated * sin;
    out.permute([0, 2, 1, 3])
        .reshape([batch, sequence, heads, width])
}

fn full_attention(q: Tensor<3>, k: Tensor<3>, v: Tensor<3>, head_dim: usize) -> Tensor<2> {
    let [tokens, heads, _] = q.dims();
    let q = q.permute([1, 0, 2]).reshape([1, heads, tokens, head_dim]);
    let k = k.permute([1, 0, 2]).reshape([1, heads, tokens, head_dim]);
    let v = v.permute([1, 0, 2]).reshape([1, heads, tokens, head_dim]);
    let scores = q.matmul(k.swap_dims(2, 3)) / (head_dim as f64).sqrt();
    softmax(scores, 3)
        .matmul(v)
        .permute([0, 2, 1, 3])
        .reshape([tokens, heads * head_dim])
}

fn causal_attention(q: Tensor<4>, k: Tensor<4>, v: Tensor<4>, head_dim: usize) -> Tensor<3> {
    let [batch, sequence, heads, _] = q.dims();
    let kv_heads = k.dims()[2];
    let groups = heads / kv_heads;
    let q = q.permute([0, 2, 1, 3]);
    let k = k.permute([0, 2, 1, 3]);
    let v = v.permute([0, 2, 1, 3]);
    let k = repeat_heads(k, groups);
    let v = repeat_heads(v, groups);
    let scores = q.matmul(k.swap_dims(2, 3)) / (head_dim as f64).sqrt();
    let blocked: Vec<bool> = (0..sequence)
        .flat_map(|row| (0..sequence).map(move |column| column > row))
        .collect();
    let blocked = Tensor::<4, burn::tensor::Bool>::from_data(
        TensorData::new(blocked, [1, 1, sequence, sequence]),
        &scores.device(),
    );
    let probabilities = softmax(scores.mask_fill(blocked, f32::MIN), 3);
    probabilities
        .matmul(v)
        .permute([0, 2, 1, 3])
        .reshape([batch, sequence, heads * head_dim])
}

fn repeat_heads(x: Tensor<4>, groups: usize) -> Tensor<4> {
    let [batch, heads, sequence, width] = x.dims();
    if groups == 1 {
        return x;
    }
    x.reshape([batch, heads, 1, sequence, width])
        .repeat_dim(2, groups)
        .reshape([batch, heads * groups, sequence, width])
}

/// 视觉位置嵌入：把 48×48 的学习表双线性插值到 `side×side` 的块序网格。
fn vision_position_embeddings(
    patches: usize,
    merge: usize,
    table_side: usize,
) -> (Vec<i64>, Vec<f32>) {
    let side = (patches as f64).sqrt() as usize;
    let blocks = side / merge;
    let mut indices = Vec::with_capacity(patches * 4);
    let mut weights = Vec::with_capacity(patches * 4);
    for block_row in 0..blocks {
        for block_col in 0..blocks {
            for in_row in 0..merge {
                for in_col in 0..merge {
                    let row = block_row * merge + in_row;
                    let col = block_col * merge + in_col;
                    let (h0, h1, wh) = axis_taps(row, side, table_side);
                    let (w0, w1, ww) = axis_taps(col, side, table_side);
                    for (h, wah) in [(h0, 1.0 - wh), (h1, wh)] {
                        for (w, waw) in [(w0, 1.0 - ww), (w1, ww)] {
                            indices.push((h * table_side + w) as i64);
                            weights.push(wah * waw);
                        }
                    }
                }
            }
        }
    }
    (indices, weights)
}

fn axis_taps(index: usize, output: usize, input: usize) -> (usize, usize, f32) {
    if output <= 1 || input <= 1 {
        return (0, 0, 0.0);
    }
    let source = index as f64 * (input - 1) as f64 / (output - 1) as f64;
    let lower = source.floor() as usize;
    let upper = (lower + 1).min(input - 1);
    (lower, upper, (source - lower as f64) as f32)
}

fn vision_rope(patches: usize, spec: &QwenSpec, device: &Device) -> (Tensor<4>, Tensor<4>) {
    let head_dim = spec.vision_width / spec.vision_heads;
    let spatial = head_dim / 2;
    let frequencies: Vec<f32> = (0..spatial / 2)
        .map(|i| 1.0 / 10_000f32.powf((2 * i) as f32 / spatial as f32))
        .collect();
    let side = (patches as f64).sqrt() as usize;
    let blocks = side / spec.merge;
    let mut cos = vec![0f32; patches * head_dim];
    let mut sin = vec![0f32; patches * head_dim];
    let mut patch = 0usize;
    let half = frequencies.len();
    for block_row in 0..blocks {
        for block_col in 0..blocks {
            for in_row in 0..spec.merge {
                for in_col in 0..spec.merge {
                    let row = (block_row * spec.merge + in_row) as f32;
                    let col = (block_col * spec.merge + in_col) as f32;
                    for (index, frequency) in frequencies.iter().enumerate() {
                        let (sh, ch) = (row * frequency).sin_cos();
                        let (sw, cw) = (col * frequency).sin_cos();
                        for position in [index, index + half, index + 2 * half, index + 3 * half] {
                            cos[patch * head_dim + position] =
                                if position % (2 * half) < half { ch } else { cw };
                            sin[patch * head_dim + position] =
                                if position % (2 * half) < half { sh } else { sw };
                        }
                    }
                    patch += 1;
                }
            }
        }
    }
    let cos = crate::policy::float_tensor(cos, [1, 1, patches, head_dim], device);
    let sin = crate::policy::float_tensor(sin, [1, 1, patches, head_dim], device);
    (cos, sin)
}

fn text_rope(positions: &[[i64; 3]], spec: &QwenSpec, device: &Device) -> (Tensor<4>, Tensor<4>) {
    let half = spec.head_dim / 2;
    let frequencies: Vec<f32> = (0..half)
        .map(|i| 1.0 / (spec.rope_theta as f32).powf((2 * i) as f32 / spec.head_dim as f32))
        .collect();
    let sequence = positions.len();
    let mut cos = vec![0f32; sequence * spec.head_dim];
    let mut sin = vec![0f32; sequence * spec.head_dim];
    for (token, position) in positions.iter().enumerate() {
        let mut values = vec![0f32; half];
        for (index, frequency) in frequencies.iter().enumerate() {
            values[index] = position[0] as f32 * frequency;
        }
        for (dimension, offset) in [(1usize, 1usize), (2, 2)] {
            let length = spec.mrope_section[dimension] * 3;
            for index in (offset..length.min(half)).step_by(3) {
                values[index] = position[dimension] as f32 * frequencies[index];
            }
        }
        for index in 0..half {
            let (sine, cosine) = values[index].sin_cos();
            cos[token * spec.head_dim + index] = cosine;
            cos[token * spec.head_dim + index + half] = cosine;
            sin[token * spec.head_dim + index] = sine;
            sin[token * spec.head_dim + index + half] = sine;
        }
    }
    let cos = crate::policy::float_tensor(cos, [1, 1, sequence, spec.head_dim], device);
    let sin = crate::policy::float_tensor(sin, [1, 1, sequence, spec.head_dim], device);
    (cos, sin)
}

/// Qwen3-VL 分词器与动作 token 扩展。
pub(super) struct QwenTokenizer {
    text: Tokenizer,
    embodied: u32,
    prompt_template: String,
    special_action_token: String,
    embodied_action_token: String,
    prompt_steps: usize,
    tokens_per_step: usize,
    embodied_tokens: usize,
    image_pad: u32,
}

impl QwenTokenizer {
    pub(super) fn load(
        dir: &Path,
        config: &super::config::VlaJepaConfig,
        spec: &QwenSpec,
    ) -> Result<Self> {
        let mut text = Tokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(|error| anyhow::anyhow!("loading Qwen3-VL tokenizer: {error}"))?;
        let count = config.chunk_size * 4;
        let mut added = Vec::with_capacity(count + 1);
        for index in 0..count {
            added.push(AddedToken::from(
                config
                    .special_action_token
                    .replace("{}", &index.to_string()),
                true,
            ));
        }
        added.push(AddedToken::from(config.embodied_action_token.clone(), true));
        text.add_special_tokens(added.iter().cloned())
            .map_err(|error| anyhow::anyhow!("adding action tokens: {error}"))?;
        let ids: Vec<u32> = added
            .iter()
            .map(|token| {
                text.token_to_id(&token.content)
                    .with_context(|| format!("added token {} missing", token.content))
            })
            .collect::<Result<_>>()?;
        ensure!(
            ids.len() == count + 1,
            "expected {} action token ids, got {}",
            count + 1,
            ids.len()
        );
        ensure!(
            ids.iter().all(|id| (*id as usize) < spec.vocab),
            "added action tokens exceed the Qwen vocabulary"
        );
        let image_pad = text
            .token_to_id("<|image_pad|>")
            .context("Qwen tokenizer lacks <|image_pad|>")?;
        for token in [VISION_START, "<|vision_end|>", "<|im_start|>", "<|im_end|>"] {
            ensure!(
                text.token_to_id(token).is_some(),
                "Qwen tokenizer lacks {token}"
            );
        }
        Ok(Self {
            text,
            embodied: ids[count],
            prompt_template: config.prompt_template.clone(),
            special_action_token: config.special_action_token.clone(),
            embodied_action_token: config.embodied_action_token.clone(),
            prompt_steps: config.action_prompt_steps()?,
            tokens_per_step: config.num_action_tokens_per_timestep,
            embodied_tokens: config.num_embodied_action_tokens_per_instruction,
            image_pad,
        })
    }

    pub(super) fn embodied_id(&self) -> i64 {
        self.embodied as i64
    }

    /// 组装聊天模板文本并分词；返回 token 与每张图像首 token 的位置。
    pub(super) fn tokenize(
        &self,
        task: &str,
        images: usize,
        tokens_per_image: usize,
    ) -> Result<(Vec<i64>, Vec<usize>)> {
        let action_prompt: String = (0..self.prompt_steps)
            .map(|step| {
                self.special_action_token
                    .replace("{}", &step.to_string())
                    .repeat(self.tokens_per_step)
            })
            .collect();
        let embodied_prompt = self.embodied_action_token.repeat(self.embodied_tokens);
        let prompt = self
            .prompt_template
            .replace("{instruction}", task)
            .replace("{actions}", &action_prompt)
            .replace("{e_actions}", &embodied_prompt);
        let image_block = format!(
            "{VISION_START}{}{}<|vision_end|>",
            "<|image_pad|>".repeat(tokens_per_image),
            ""
        );
        let mut message = String::from("<|im_start|>user\n");
        for _ in 0..images {
            message.push_str(&image_block);
        }
        message.push_str(&prompt);
        message.push_str("<|im_end|>\n<|im_start|>assistant\n");
        let encoding = self
            .text
            .encode(message, true)
            .map_err(|error| anyhow::anyhow!("tokenizing VLA-JEPA prompt: {error}"))?;
        let tokens: Vec<i64> = encoding.get_ids().iter().map(|id| *id as i64).collect();
        let starts = image_starts(&tokens, self.image_pad as i64);
        ensure!(
            starts.len() == images,
            "tokenized prompt contains {} image blocks, expected {images}",
            starts.len()
        );
        Ok((tokens, starts))
    }

    /// 按 Qwen3-VL 的 M-RoPE 规则计算 3D 位置。
    pub(super) fn positions(
        &self,
        tokens: &[i64],
        image_sizes: &[(usize, usize)],
        merge: usize,
    ) -> Result<Vec<[i64; 3]>> {
        let mut positions = Vec::with_capacity(tokens.len());
        let mut image = 0usize;
        let mut current = 0i64;
        let mut index = 0usize;
        while index < tokens.len() {
            if tokens[index] == self.image_pad as i64 {
                let end = tokens[index..]
                    .iter()
                    .position(|token| *token != self.image_pad as i64)
                    .map_or(tokens.len(), |offset| index + offset);
                let count = end - index;
                let (height, width) = *image_sizes
                    .get(image)
                    .context("prompt has more image blocks than images")?;
                let (grid_h, grid_w) = (height / merge, width / merge);
                ensure!(
                    grid_h * grid_w == count,
                    "image token count {count} disagrees with grid {grid_h}x{grid_w}"
                );
                for row in 0..grid_h {
                    for column in 0..grid_w {
                        positions.push([current, current + row as i64, current + column as i64]);
                    }
                }
                current += grid_h.max(grid_w) as i64;
                image += 1;
                index = end;
            } else {
                positions.push([current; 3]);
                current += 1;
                index += 1;
            }
        }
        ensure!(
            image == image_sizes.len(),
            "prompt has {} image blocks but {} images",
            image,
            image_sizes.len()
        );
        Ok(positions)
    }
}

fn image_starts(tokens: &[i64], pad: i64) -> Vec<usize> {
    let mut starts = Vec::new();
    let mut previous = -1i64;
    for (index, token) in tokens.iter().enumerate() {
        if *token == pad && previous != pad {
            starts.push(index);
        }
        previous = *token;
    }
    starts
}

/// 把 `[3, h, w]` 的 `[0,1]` 图像转成 Qwen 的 patch 序列与网格。
pub(super) fn prepare_image(
    image: &[f32],
    height: usize,
    width: usize,
    spec: &QwenSpec,
    device: &Device,
) -> Result<(Tensor<5>, [usize; 3])> {
    let channels = 3;
    ensure!(
        image.len() == channels * height * width,
        "image buffer size disagrees with shape"
    );
    let factor = spec.patch * spec.merge;
    let (resized_h, resized_w) = smart_resize(height, width, factor);
    let resized = resize_bicubic(image, channels, height, width, resized_h, resized_w);
    let (grid_h, grid_w) = (resized_h / spec.patch, resized_w / spec.patch);
    let patches = grid_h * grid_w;
    let dim = channels * spec.temporal_patch * spec.patch * spec.patch;
    let mut values = vec![0f32; patches * dim];
    for block_row in 0..grid_h / spec.merge {
        for block_col in 0..grid_w / spec.merge {
            for in_row in 0..spec.merge {
                for in_col in 0..spec.merge {
                    // 官方分块顺序：块行、块列、块内行、块内列。
                    let blocks_w = grid_w / spec.merge;
                    let patch = ((block_row * blocks_w + block_col) * spec.merge + in_row)
                        * spec.merge
                        + in_col;
                    let base = patch * dim;
                    for channel in 0..channels {
                        for temporal in 0..spec.temporal_patch {
                            for row in 0..spec.patch {
                                for column in 0..spec.patch {
                                    let y = (block_row * spec.merge + in_row) * spec.patch + row;
                                    let x = (block_col * spec.merge + in_col) * spec.patch + column;
                                    let value = resized[(channel * resized_h + y) * resized_w + x];
                                    let normalized = (value - 0.5) / 0.5;
                                    let offset = ((channel * spec.temporal_patch + temporal)
                                        * spec.patch
                                        + row)
                                        * spec.patch
                                        + column;
                                    values[base + offset] = normalized;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    let tensor = Tensor::<5>::from_data(
        TensorData::new(
            values,
            [patches, 3, spec.temporal_patch, spec.patch, spec.patch],
        ),
        device,
    )
    .cast(crate::policy::model_dtype(device));
    Ok((tensor, [1, grid_h, grid_w]))
}

fn smart_resize(height: usize, width: usize, factor: usize) -> (usize, usize) {
    const MIN_PIXELS: f64 = 65536.0;
    const MAX_PIXELS: f64 = 16777216.0;
    let height = height.max(factor);
    let width = width.max(factor);
    let mut resized_h = ((height as f64 / factor as f64).round() as usize) * factor;
    let mut resized_w = ((width as f64 / factor as f64).round() as usize) * factor;
    let pixels = (resized_h * resized_w) as f64;
    if pixels > MAX_PIXELS {
        let beta = (height as f64 * width as f64 / MAX_PIXELS).sqrt();
        resized_h = ((height as f64 / beta / factor as f64).floor() as usize).max(1) * factor;
        resized_w = ((width as f64 / beta / factor as f64).floor() as usize).max(1) * factor;
    } else if pixels < MIN_PIXELS {
        let beta = (MIN_PIXELS / (height as f64 * width as f64)).sqrt();
        resized_h = (height as f64 * beta / factor as f64).ceil().max(1.0) as usize * factor;
        resized_w = (width as f64 * beta / factor as f64).ceil().max(1.0) as usize * factor;
    }
    (resized_h, resized_w)
}

/// torchvision 抗锯齿双三次插值（`a = -0.5`，`align_corners=False`）。
///
/// 参考实现走 `tvF.resize(antialias=True)`：核宽固定为两个输入像素，
/// 越界抽头丢弃后重新归一化；横纵两向可分，故按两遍计算。
fn resize_bicubic(
    image: &[f32],
    channels: usize,
    height: usize,
    width: usize,
    output_h: usize,
    output_w: usize,
) -> Vec<f32> {
    let mut horizontal = vec![0f32; channels * height * output_w];
    for column in 0..output_w {
        let taps = resample_taps(column, width, output_w);
        for channel in 0..channels {
            for row in 0..height {
                let mut value = 0.0f32;
                for (x, weight) in &taps {
                    value += image[(channel * height + row) * width + x] * weight;
                }
                horizontal[(channel * height + row) * output_w + column] = value;
            }
        }
    }
    let mut output = vec![0f32; channels * output_h * output_w];
    for row in 0..output_h {
        let taps = resample_taps(row, height, output_h);
        for channel in 0..channels {
            for column in 0..output_w {
                let mut value = 0.0f32;
                for (y, weight) in &taps {
                    value += horizontal[(channel * height + y) * output_w + column] * weight;
                }
                output[(channel * output_h + row) * output_w + column] = value;
            }
        }
    }
    output
}

/// 一个输出样本的有效抽头；权重和为 1。
fn resample_taps(index: usize, input: usize, output: usize) -> Vec<(usize, f32)> {
    let scale = input as f32 / output as f32;
    let center = (index as f32 + 0.5) * scale - 0.5;
    let base = center.floor() as isize;
    let weights = cubic_weights(center - base as f32);
    let mut taps: Vec<(usize, f32)> = (0..4)
        .filter_map(|tap| {
            let position = base - 1 + tap as isize;
            (position >= 0 && position < input as isize).then(|| (position as usize, weights[tap]))
        })
        .collect();
    let sum: f32 = taps.iter().map(|(_, weight)| weight).sum();
    for (_, weight) in &mut taps {
        *weight /= sum;
    }
    taps
}

fn cubic_weights(offset: f32) -> [f32; 4] {
    const A: f32 = -0.5;
    let x = offset;
    let w0 = ((A * (x + 1.0) - 5.0 * A) * (x + 1.0) + 8.0 * A) * (x + 1.0) - 4.0 * A;
    let w1 = ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
    let w2 = ((A + 2.0) * (1.0 - x) - (A + 3.0)) * (1.0 - x) * (1.0 - x) + 1.0;
    let w3 = 1.0 - w0 - w1 - w2;
    [w0, w1, w2, w3]
}
