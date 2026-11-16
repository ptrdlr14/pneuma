//! X-VLA 的 soft-prompt 动作 Transformer。

use burn::module::{Module, Param};
use burn::nn::{Embedding, EmbeddingConfig, LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::tensor::activation::{gelu_approximate, softmax};
use burn::tensor::{Device, Tensor, TensorData, s};

use super::config::XvlaConfig;

const EPSILON: f64 = 1e-5;

#[derive(Module, Debug)]
pub(super) struct SoftPromptedTransformer {
    blocks: Vec<TransformerBlock>,
    vlm_proj: Linear,
    aux_visual_proj: Linear,
    pos_emb: Param<Tensor<3>>,
    norm: LayerNorm,
    action_encoder: DomainAwareLinear,
    action_decoder: DomainAwareLinear,
    soft_prompt_hub: Embedding,
    #[module(skip)]
    len_soft_prompts: usize,
    #[module(skip)]
    dim_time: usize,
}

#[derive(Module, Debug)]
struct TransformerBlock {
    norm1: LayerNorm,
    norm2: LayerNorm,
    attn: Attention,
    mlp: Mlp,
}

#[derive(Module, Debug)]
struct Attention {
    qkv: Linear,
    proj: Linear,
    #[module(skip)]
    heads: usize,
}

#[derive(Module, Debug)]
struct Mlp {
    fc1: Linear,
    fc2: Linear,
}

#[derive(Module, Debug)]
struct DomainAwareLinear {
    fc: Embedding,
    bias: Embedding,
}

pub(super) struct TransformerInputs {
    pub domain: usize,
    pub vlm_features: Tensor<3>,
    pub aux_visual: Tensor<3>,
    pub action: Tensor<3>,
    pub proprio: Tensor<2>,
    pub t: f32,
}

impl SoftPromptedTransformer {
    pub(super) fn init(
        config: &XvlaConfig,
        multimodal: usize,
        proprio: usize,
        device: &Device,
    ) -> Self {
        let width = config.hidden_size;
        let mut blocks = Vec::with_capacity(config.depth);
        for _ in 0..config.depth {
            blocks.push(TransformerBlock {
                norm1: layer_norm(width, device),
                norm2: layer_norm(width, device),
                attn: Attention {
                    qkv: linear(width, width * 3, device),
                    proj: linear(width, width, device),
                    heads: config.num_heads,
                },
                mlp: Mlp {
                    fc1: linear(width, (width as f64 * config.mlp_ratio) as usize, device),
                    fc2: linear((width as f64 * config.mlp_ratio) as usize, width, device),
                },
            });
        }
        let domain_linear = |input: usize, output: usize| DomainAwareLinear {
            fc: EmbeddingConfig::new(config.num_domains, input * output).init(device),
            bias: EmbeddingConfig::new(config.num_domains, output).init(device),
        };
        Self {
            blocks,
            vlm_proj: linear(multimodal, width, device),
            aux_visual_proj: linear(multimodal, width, device),
            pos_emb: Param::from_data(
                TensorData::zeros::<f32, _>([1, config.max_len_seq, width]),
                device,
            ),
            norm: layer_norm(width, device),
            action_encoder: domain_linear(
                super::config::ACTION_DIM + config.dim_time + proprio,
                width,
            ),
            action_decoder: domain_linear(width, super::config::ACTION_DIM),
            soft_prompt_hub: EmbeddingConfig::new(
                config.num_domains,
                config.len_soft_prompts * width,
            )
            .init(device),
            len_soft_prompts: config.len_soft_prompts,
            dim_time: config.dim_time,
        }
    }

    pub(super) fn forward(&self, inputs: TransformerInputs) -> Tensor<3> {
        let batch = inputs.action.dims()[0];
        let actions = inputs.action.dims()[1];
        let time = timestep_embedding(inputs.t, self.dim_time, &inputs.action.device())
            .repeat_dim(0, batch)
            .repeat_dim(1, actions);
        let [proprio_batch, proprio_width] = inputs.proprio.dims();
        let proprio = inputs
            .proprio
            .reshape([proprio_batch, 1, proprio_width])
            .repeat_dim(1, actions);
        let action_tokens = Tensor::cat(vec![inputs.action, proprio, time], 2);
        let encoded = self.action_encoder.forward(action_tokens, inputs.domain);
        let mut hidden = Tensor::cat(
            vec![
                encoded,
                self.vlm_proj.forward(inputs.vlm_features),
                self.aux_visual_proj.forward(inputs.aux_visual),
            ],
            1,
        );
        let length = hidden.dims()[1];
        let width = hidden.dims()[2];
        hidden = hidden + self.pos_emb.val().slice(s![0..1, 0..length, ..]);
        if self.len_soft_prompts > 0 {
            let soft = self
                .soft_prompt_hub
                .weight
                .val()
                .slice(s![inputs.domain..inputs.domain + 1, ..])
                .reshape([1, self.len_soft_prompts, width]);
            hidden = Tensor::cat(vec![hidden, soft], 1);
        }
        for block in &self.blocks {
            hidden = block.forward(hidden);
        }
        let actions_hidden = hidden.slice(s![0..batch, 0..actions, ..]);
        self.action_decoder
            .forward(self.norm.forward(actions_hidden), inputs.domain)
    }
}

impl TransformerBlock {
    fn forward(&self, hidden: Tensor<3>) -> Tensor<3> {
        let residual = hidden.clone();
        let hidden = residual + self.attn.forward(self.norm1.forward(hidden));
        let residual = hidden.clone();
        residual + self.mlp.forward(self.norm2.forward(hidden))
    }
}

impl Attention {
    fn forward(&self, hidden: Tensor<3>) -> Tensor<3> {
        let [batch, length, width] = hidden.dims();
        let heads = self.heads;
        let head_dim = width / heads;
        let qkv = self
            .qkv
            .forward(hidden)
            .reshape([batch, length, 3, heads, head_dim])
            .permute([2, 0, 3, 1, 4]);
        let q = qkv
            .clone()
            .slice(s![0..1])
            .reshape([batch, heads, length, head_dim]);
        let k = qkv
            .clone()
            .slice(s![1..2])
            .reshape([batch, heads, length, head_dim]);
        let v = qkv
            .slice(s![2..3])
            .reshape([batch, heads, length, head_dim]);
        let scores = q.matmul(k.swap_dims(2, 3)) / (head_dim as f64).sqrt();
        let attended = softmax(scores, 3)
            .matmul(v)
            .permute([0, 2, 1, 3])
            .reshape([batch, length, width]);
        self.proj.forward(attended)
    }
}

impl Mlp {
    fn forward(&self, hidden: Tensor<3>) -> Tensor<3> {
        self.fc2.forward(gelu_approximate(self.fc1.forward(hidden)))
    }
}

impl DomainAwareLinear {
    fn forward(&self, hidden: Tensor<3>, domain: usize) -> Tensor<3> {
        let [batch, length, input] = hidden.dims();
        let output = self.bias.weight.dims()[1];
        let weight = self
            .fc
            .weight
            .val()
            .slice(s![domain..domain + 1, ..])
            .reshape([input, output])
            .reshape([1, input, output])
            .repeat_dim(0, batch);
        let bias = self
            .bias
            .weight
            .val()
            .slice(s![domain..domain + 1, ..])
            .reshape([1, 1, output])
            .repeat_dim(1, length);
        hidden.matmul(weight) + bias
    }
}

/// 与 `soft_transformer.timestep_embedding` 相同：`max_period` 默认 100。
fn timestep_embedding(t: f32, dim: usize, device: &Device) -> Tensor<3> {
    let half = dim / 2;
    let mut values = vec![0f32; dim];
    for index in 0..half {
        let frequency = (-(100f64).ln() * index as f64 / half as f64).exp();
        let angle = t as f64 * frequency;
        values[index] = angle.cos() as f32;
        values[half + index] = angle.sin() as f32;
    }
    Tensor::from_data(TensorData::new(values, [1, 1, dim]), device)
}

fn linear(input: usize, output: usize, device: &Device) -> Linear {
    LinearConfig::new(input, output).init(device)
}

fn layer_norm(width: usize, device: &Device) -> LayerNorm {
    LayerNormConfig::new(width)
        .with_epsilon(EPSILON)
        .init(device)
}
