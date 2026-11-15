//! VLA-JEPA 的 flow-matching DiT-B 动作头。
//!
//! 条件 token 来自 Qwen 的 embodied action token；DiT 交替做交叉注意力与自注意力，
//! 用 4 步 Euler 积分把噪声推成归一化动作。

use anyhow::{Result, ensure};
use burn::module::Module;
use burn::nn::{Embedding, EmbeddingConfig, Linear, LinearConfig};
use burn::tensor::activation::{gelu_approximate, silu, softmax};
use burn::tensor::{Device, Int, Tensor, TensorData, s};

use super::config::VlaJepaConfig;

#[derive(Module, Debug)]
pub(super) struct VlaJepaActionHead {
    action_encoder: ActionEncoder,
    action_decoder: ActionDecoder,
    state_encoder: Option<StateEncoder>,
    future_tokens: Embedding,
    position_embedding: Embedding,
    model: Dit,
}

#[derive(Module, Debug)]
struct ActionEncoder {
    layer1: Linear,
    layer2: Linear,
    layer3: Linear,
}

#[derive(Module, Debug)]
struct ActionDecoder {
    layer1: Linear,
    layer2: Linear,
}

#[derive(Module, Debug)]
struct StateEncoder {
    layer1: Linear,
    layer2: Linear,
}

#[derive(Module, Debug)]
struct Dit {
    timestep_encoder: TimestepEncoder,
    transformer_blocks: Vec<BasicTransformerBlock>,
    proj_out_1: Linear,
    proj_out_2: Linear,
}

#[derive(Module, Debug)]
struct TimestepEncoder {
    timestep_embedder: TimestepEmbedding,
}

#[derive(Module, Debug)]
struct TimestepEmbedding {
    linear_1: Linear,
    linear_2: Linear,
}

#[derive(Module, Debug)]
struct BasicTransformerBlock {
    norm1: AdaLayerNorm,
    attn1: BlockAttention,
    norm2: NormNoAffine,
    ff: FeedForward,
    #[module(skip)]
    cross: bool,
}

#[derive(Module, Debug)]
struct AdaLayerNorm {
    linear: Linear,
    #[module(skip)]
    epsilon: f64,
}

#[derive(Module, Debug)]
struct NormNoAffine {
    #[module(skip)]
    epsilon: f64,
}

#[derive(Module, Debug)]
struct BlockAttention {
    to_q: Linear,
    to_k: Linear,
    to_v: Linear,
    to_out: Vec<Linear>,
    #[module(skip)]
    heads: usize,
}

#[derive(Module, Debug)]
struct FeedForward {
    net: Vec<FeedForwardLinear>,
}

#[derive(Module, Debug)]
struct FeedForwardLinear {
    proj: Linear,
}

impl VlaJepaActionHead {
    pub(super) fn init(config: &VlaJepaConfig, text_width: usize, device: &Device) -> Result<Self> {
        let inner = config.action_heads() * config.action_head_dim();
        ensure!(inner == 768, "DiT-B inner width must be 768");
        let hidden = config.action_hidden_size;
        let state_dim = config.state_dim();
        let linear = |input: usize, output: usize| LinearConfig::new(input, output).init(device);
        let mut transformer_blocks = Vec::with_capacity(config.action_num_layers);
        for index in 0..config.action_num_layers {
            let cross = index % 2 == 0;
            let context = if cross { text_width } else { inner };
            transformer_blocks.push(BasicTransformerBlock {
                cross,
                norm1: AdaLayerNorm {
                    linear: linear(inner, inner * 2),
                    epsilon: 1e-5,
                },
                attn1: BlockAttention {
                    to_q: linear(inner, inner),
                    to_k: linear(context, inner),
                    to_v: linear(context, inner),
                    to_out: vec![linear(inner, inner)],
                    heads: config.action_heads(),
                },
                norm2: NormNoAffine { epsilon: 1e-5 },
                ff: FeedForward {
                    net: vec![
                        FeedForwardLinear {
                            proj: linear(inner, inner * 4),
                        },
                        FeedForwardLinear {
                            proj: linear(inner * 4, inner),
                        },
                    ],
                },
            });
        }
        Ok(Self {
            action_encoder: ActionEncoder {
                layer1: linear(config.action_dim(), inner),
                layer2: linear(inner * 2, inner),
                layer3: linear(inner, inner),
            },
            action_decoder: ActionDecoder {
                layer1: linear(hidden, hidden),
                layer2: linear(hidden, config.action_dim()),
            },
            state_encoder: (state_dim > 0).then(|| StateEncoder {
                layer1: linear(state_dim, hidden),
                layer2: linear(hidden, inner),
            }),
            future_tokens: EmbeddingConfig::new(
                config.num_embodied_action_tokens_per_instruction,
                inner,
            )
            .init(device),
            position_embedding: EmbeddingConfig::new(config.action_max_seq_len, inner).init(device),
            model: Dit {
                timestep_encoder: TimestepEncoder {
                    timestep_embedder: TimestepEmbedding {
                        linear_1: linear(256, inner),
                        linear_2: linear(inner, inner),
                    },
                },
                transformer_blocks,
                proj_out_1: linear(inner, inner * 2),
                proj_out_2: linear(inner, hidden),
            },
        })
    }

    /// 4 步 Euler flow；`noise` 与返回动作形状一致。
    pub(super) fn predict(
        &self,
        conditioning: Tensor<3>,
        state: Option<Tensor<3>>,
        noise: Tensor<3>,
        config: &VlaJepaConfig,
    ) -> Tensor<3> {
        let mut actions = noise;
        let steps = config.num_inference_timesteps;
        let dt = 1.0 / steps as f64;
        for step in 0..steps {
            let timestep = (step as f64 * config.action_num_timestep_buckets as f64 / steps as f64)
                .floor() as i64;
            let hidden = self.build_inputs(actions.clone(), state.clone(), timestep, config);
            let output = self.model.forward(hidden, conditioning.clone(), timestep);
            let horizon = config.chunk_size;
            let sequence = output.dims()[1];
            let velocity =
                self.action_decoder
                    .forward(output.slice(s![.., sequence - horizon..sequence, ..]));
            actions = actions + velocity * dt;
        }
        actions
    }

    fn build_inputs(
        &self,
        actions: Tensor<3>,
        state: Option<Tensor<3>>,
        timestep: i64,
        config: &VlaJepaConfig,
    ) -> Tensor<3> {
        let [batch, horizon, _] = actions.dims();
        let inner = config.action_heads() * config.action_head_dim();
        let action_emb = self.action_encoder.layer1.forward(actions);
        let time = action_time_embedding(timestep, horizon, inner, batch, &action_emb.device());
        let combined = Tensor::cat(vec![action_emb, time], 2);
        let encoded = self
            .action_encoder
            .layer3
            .forward(silu(self.action_encoder.layer2.forward(combined)));
        let indices = Tensor::<2, Int>::from_data(
            TensorData::new((0..horizon as i64).collect::<Vec<_>>(), [1, horizon]),
            &encoded.device(),
        );
        let mut sequence = vec![
            self.future_tokens.weight.val().reshape([
                1,
                config.num_embodied_action_tokens_per_instruction,
                inner,
            ]),
            encoded + self.position_embedding.forward(indices),
        ];
        if let (Some(state), Some(encoder)) = (state, &self.state_encoder) {
            let encoded_state = encoder.layer2.forward(burn::tensor::activation::relu(
                encoder.layer1.forward(state),
            ));
            sequence.insert(0, encoded_state);
        }
        Tensor::cat(sequence, 1)
    }
}

impl Dit {
    fn forward(&self, hidden: Tensor<3>, context: Tensor<3>, timestep: i64) -> Tensor<3> {
        let device = hidden.device();
        let embedded = self.timestep_encoder.forward(timestep, &device);
        let mut x = hidden;
        for block in &self.transformer_blocks {
            x = block.forward(x, context.clone(), embedded.clone());
        }
        let scale_shift = self.proj_out_1.forward(silu(embedded));
        let width = scale_shift.dims()[2] / 2;
        let shift = scale_shift.clone().slice(s![.., .., 0..width]);
        let scale = scale_shift.slice(s![.., .., width..2 * width]);
        let normalized = self.norm_out(x);
        let scaled =
            normalized * (scale.reshape([1, 1, width]) + 1.0) + shift.reshape([1, 1, width]);
        self.proj_out_2.forward(scaled)
    }

    fn norm_out(&self, x: Tensor<3>) -> Tensor<3> {
        layer_norm_no_affine(x, 1e-6)
    }
}

impl TimestepEncoder {
    fn forward(&self, timestep: i64, device: &Device) -> Tensor<3> {
        let half = 128usize;
        let mut values = vec![0f32; half * 2];
        for index in 0..half {
            let exponent = -(10000f32.ln()) * index as f32 / (half as f32 - 1.0);
            let angle = timestep as f32 * exponent.exp();
            values[index] = angle.cos();
            values[half + index] = angle.sin();
        }
        let embedding = crate::policy::float_tensor(values, [1, 1, half * 2], device);
        let hidden = self.timestep_embedder.linear_1.forward(embedding);
        self.timestep_embedder.linear_2.forward(silu(hidden))
    }
}

impl BasicTransformerBlock {
    fn forward(&self, hidden: Tensor<3>, context: Tensor<3>, embedded: Tensor<3>) -> Tensor<3> {
        let normalized = self.norm1.forward(hidden.clone(), embedded.clone());
        // 偶数层是交叉注意力；奇数层自注意力，K/V 取自同一份归一化输入。
        let context = if self.cross {
            context
        } else {
            normalized.clone()
        };
        let attended = self.attn1.forward(normalized, context);
        let hidden = hidden + attended;
        let normalized = layer_norm_no_affine(hidden.clone(), self.norm2.epsilon);
        hidden + self.ff.forward(normalized)
    }
}

impl AdaLayerNorm {
    fn forward(&self, x: Tensor<3>, embedded: Tensor<3>) -> Tensor<3> {
        let scale_shift = self.linear.forward(silu(embedded));
        let width = scale_shift.dims()[2] / 2;
        let scale = scale_shift.clone().slice(s![.., .., 0..width]);
        let shift = scale_shift.slice(s![.., .., width..2 * width]);
        let normalized = layer_norm_no_affine(x, self.epsilon);
        normalized * (scale.reshape([1, 1, width]) + 1.0) + shift.reshape([1, 1, width])
    }
}

impl BlockAttention {
    fn forward(&self, hidden: Tensor<3>, context: Tensor<3>) -> Tensor<3> {
        let [batch, sequence, width] = hidden.dims();
        let heads = self.heads;
        let head_dim = width / heads;
        let q = self
            .to_q
            .forward(hidden)
            .reshape([batch, sequence, heads, head_dim])
            .permute([0, 2, 1, 3]);
        let context_sequence = context.dims()[1];
        let k = self
            .to_k
            .forward(context.clone())
            .reshape([batch, context_sequence, heads, head_dim])
            .permute([0, 2, 1, 3]);
        let v = self
            .to_v
            .forward(context)
            .reshape([batch, context_sequence, heads, head_dim])
            .permute([0, 2, 1, 3]);
        let scores = q.matmul(k.swap_dims(2, 3)) / (head_dim as f64).sqrt();
        let attended = softmax(scores, 3).matmul(v).permute([0, 2, 1, 3]).reshape([
            batch,
            sequence,
            heads * head_dim,
        ]);
        self.to_out[0].forward(attended)
    }
}

impl FeedForward {
    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        self.net[1]
            .proj
            .forward(gelu_approximate(self.net[0].proj.forward(x)))
    }
}

impl ActionDecoder {
    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        self.layer2
            .forward(burn::tensor::activation::relu(self.layer1.forward(x)))
    }
}

fn action_time_embedding(
    timestep: i64,
    horizon: usize,
    width: usize,
    batch: usize,
    device: &Device,
) -> Tensor<3> {
    let half = width / 2;
    let mut values = vec![0f32; width];
    for (index, value) in values.iter_mut().enumerate().take(half) {
        let exponent = -(index as f32) * (10000f32.ln() / half as f32);
        *value = timestep as f32 * exponent.exp();
    }
    for index in 0..half {
        let angle = values[index];
        values[index] = angle.sin();
        values[half + index] = angle.cos();
    }
    let single = crate::policy::float_tensor(values, [1, 1, width], device);
    single.repeat_dim(1, horizon).repeat_dim(0, batch)
}

fn layer_norm_no_affine(x: Tensor<3>, epsilon: f64) -> Tensor<3> {
    let mean = x.clone().mean_dim(2);
    let centered = x.clone() - mean.clone();
    let variance = centered.clone().powf_scalar(2.0).mean_dim(2);
    centered / (variance + epsilon).sqrt()
}
