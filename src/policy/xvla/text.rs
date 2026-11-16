//! BART 编码器：X-VLA 只使用编码器侧，权重在 checkpoint 内。

use burn::module::Module;
use burn::nn::{Embedding, EmbeddingConfig, LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::tensor::activation::{gelu, softmax};
use burn::tensor::{Device, Int, Tensor, TensorData};

use super::config::XvlaConfig;

const EPSILON: f64 = 1e-5;
const POSITION_OFFSET: i64 = 2;

#[derive(Module, Debug)]
pub(super) struct BartEncoder {
    embed_tokens: Embedding,
    embed_positions: Embedding,
    layernorm_embedding: LayerNorm,
    layers: Vec<BartLayer>,
}

#[derive(Module, Debug)]
struct BartLayer {
    self_attn: BartAttention,
    self_attn_layer_norm: LayerNorm,
    fc1: Linear,
    fc2: Linear,
    final_layer_norm: LayerNorm,
}

#[derive(Module, Debug)]
struct BartAttention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    out_proj: Linear,
    #[module(skip)]
    heads: usize,
}

impl BartEncoder {
    pub(super) fn init(config: &XvlaConfig, device: &Device) -> Self {
        let file = &config.florence_config.text_config;
        let mut layers = Vec::with_capacity(file.encoder_layers);
        for _ in 0..file.encoder_layers {
            layers.push(BartLayer {
                self_attn: BartAttention {
                    q_proj: linear(file.d_model, file.d_model, device),
                    k_proj: linear(file.d_model, file.d_model, device),
                    v_proj: linear(file.d_model, file.d_model, device),
                    out_proj: linear(file.d_model, file.d_model, device),
                    heads: file.encoder_attention_heads,
                },
                self_attn_layer_norm: layer_norm(file.d_model, device),
                fc1: linear(file.d_model, file.encoder_ffn_dim, device),
                fc2: linear(file.encoder_ffn_dim, file.d_model, device),
                final_layer_norm: layer_norm(file.d_model, device),
            });
        }
        Self {
            embed_tokens: EmbeddingConfig::new(file.vocab_size, file.d_model).init(device),
            embed_positions: EmbeddingConfig::new(
                file.max_position_embeddings + POSITION_OFFSET as usize,
                file.d_model,
            )
            .init(device),
            layernorm_embedding: layer_norm(file.d_model, device),
            layers,
        }
    }

    /// 文本 token 的嵌入；与图像 token 拼接后再调用 [`Self::forward`]。
    pub(super) fn embeddings(&self, tokens: &[i64]) -> Tensor<3> {
        let device = self.embed_tokens.weight.device();
        let length = tokens.len();
        let indices =
            Tensor::<2, Int>::from_data(TensorData::new(tokens.to_vec(), [1, length]), &device);
        self.embed_tokens.forward(indices)
    }

    /// 输入是已拼接的图像与文本嵌入；位置编码与 BART 相同，偏移 2。
    pub(super) fn forward(&self, inputs: Tensor<3>) -> Tensor<3> {
        let [batch, length, width] = inputs.dims();
        let positions: Vec<i64> = (0..length as i64)
            .map(|index| index + POSITION_OFFSET)
            .collect();
        let device = inputs.device();
        let indices = Tensor::<2, Int>::from_data(TensorData::new(positions, [1, length]), &device);
        let position = self
            .embed_positions
            .forward(indices)
            .reshape([1, length, width])
            .repeat_dim(0, batch);
        let mut hidden = self.layernorm_embedding.forward(inputs + position);
        for layer in &self.layers {
            hidden = layer.forward(hidden);
        }
        hidden
    }
}

impl BartLayer {
    fn forward(&self, hidden: Tensor<3>) -> Tensor<3> {
        let residual = hidden.clone();
        let attended = self.self_attn.forward(hidden);
        let hidden = self.self_attn_layer_norm.forward(residual + attended);
        let residual = hidden.clone();
        let activated = self.fc2.forward(gelu(self.fc1.forward(hidden)));
        self.final_layer_norm.forward(residual + activated)
    }
}

impl BartAttention {
    fn forward(&self, hidden: Tensor<3>) -> Tensor<3> {
        let [batch, length, width] = hidden.dims();
        let heads = self.heads;
        let head_dim = width / heads;
        let project = |linear: &Linear| {
            linear
                .forward(hidden.clone())
                .reshape([batch, length, heads, head_dim])
                .permute([0, 2, 1, 3])
        };
        let q = project(&self.q_proj);
        let k = project(&self.k_proj);
        let v = project(&self.v_proj);
        let scores = q.matmul(k.swap_dims(2, 3)) / (head_dim as f64).sqrt();
        let attended = softmax(scores, 3)
            .matmul(v)
            .permute([0, 2, 1, 3])
            .reshape([batch, length, width]);
        self.out_proj.forward(attended)
    }
}

fn linear(input: usize, output: usize, device: &Device) -> Linear {
    LinearConfig::new(input, output).init(device)
}

fn layer_norm(width: usize, device: &Device) -> LayerNorm {
    LayerNormConfig::new(width)
        .with_epsilon(EPSILON)
        .init(device)
}
