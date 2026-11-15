//! VQ-BeT 的 minGPT 策略网络：学习 token 位置、因果自注意力与 GELU MLP。

use burn::module::Module;
use burn::nn::{Embedding, EmbeddingConfig, LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::tensor::activation::{gelu, softmax};
use burn::tensor::{Bool, Device, Int, Tensor};

use super::config::VqbetConfig;

#[derive(Module, Debug)]
pub(super) struct VqbetCausalSelfAttention {
    pub c_attn: Linear,
    pub c_proj: Linear,
    #[module(skip)]
    heads: usize,
    #[module(skip)]
    head_dim: usize,
}

impl VqbetCausalSelfAttention {
    fn init(hidden: usize, heads: usize, device: &Device) -> Self {
        Self {
            c_attn: LinearConfig::new(hidden, 3 * hidden).init(device),
            c_proj: LinearConfig::new(hidden, hidden).init(device),
            heads,
            head_dim: hidden / heads,
        }
    }

    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let [batch, steps, hidden] = x.dims();
        let projected = self.c_attn.forward(x);
        let split = |index: usize| {
            projected
                .clone()
                .slice([0..batch, 0..steps, index * hidden..(index + 1) * hidden])
                .reshape([batch, steps, self.heads, self.head_dim])
                .permute([0, 2, 1, 3])
        };
        let query = split(0);
        let key = split(1);
        let value = split(2);
        let scores = query.matmul(key.swap_dims(2, 3)) / (self.head_dim as f64).sqrt();
        // Burn 的 `tril_mask` 在严格上三角为 true；这正是未来 token 的位置。
        let causal = Tensor::<2, Bool>::tril_mask([steps, steps], 0, &scores.device())
            .reshape([1, 1, steps, steps]);
        let probabilities = softmax(scores.mask_fill(causal, f32::NEG_INFINITY), 3);
        let attended = probabilities
            .matmul(value)
            .permute([0, 2, 1, 3])
            .reshape([batch, steps, hidden]);
        self.c_proj.forward(attended)
    }
}

#[derive(Module, Debug)]
pub(super) struct VqbetGptBlock {
    pub ln_1: LayerNorm,
    pub attn: VqbetCausalSelfAttention,
    pub ln_2: LayerNorm,
    pub mlp_in: Linear,
    pub mlp_out: Linear,
}

impl VqbetGptBlock {
    fn init(hidden: usize, heads: usize, device: &Device) -> Self {
        Self {
            ln_1: LayerNormConfig::new(hidden).init(device),
            attn: VqbetCausalSelfAttention::init(hidden, heads, device),
            ln_2: LayerNormConfig::new(hidden).init(device),
            mlp_in: LinearConfig::new(hidden, 4 * hidden).init(device),
            mlp_out: LinearConfig::new(4 * hidden, hidden).init(device),
        }
    }

    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let x = x.clone() + self.attn.forward(self.ln_1.forward(x));
        x.clone()
            + self
                .mlp_out
                .forward(gelu(self.mlp_in.forward(self.ln_2.forward(x))))
    }
}

#[derive(Module, Debug)]
pub(super) struct VqbetTransformer {
    pub wte: Linear,
    pub wpe: Embedding,
    pub h: Vec<VqbetGptBlock>,
    pub ln_f: LayerNorm,
}

#[derive(Module, Debug)]
pub(super) struct VqbetGpt {
    pub transformer: VqbetTransformer,
    pub lm_head: Linear,
}

impl VqbetGpt {
    pub fn init(cfg: &VqbetConfig, device: &Device) -> Self {
        let hidden = cfg.gpt_hidden_dim;
        Self {
            transformer: VqbetTransformer {
                wte: LinearConfig::new(cfg.gpt_input_dim, hidden).init(device),
                wpe: EmbeddingConfig::new(cfg.gpt_block_size, hidden).init(device),
                h: (0..cfg.gpt_n_layer)
                    .map(|_| VqbetGptBlock::init(hidden, cfg.gpt_n_head, device))
                    .collect(),
                ln_f: LayerNormConfig::new(hidden).init(device),
            },
            lm_head: LinearConfig::new(hidden, cfg.gpt_output_dim)
                .with_bias(false)
                .init(device),
        }
    }

    /// 输入 `[B,T,input]`，输出 `[B,T,output]`。
    pub fn forward(&self, input: Tensor<3>) -> Tensor<3> {
        let [_, steps, _] = input.dims();
        let positions =
            Tensor::<1, Int>::arange(0..steps as i64, &input.device()).reshape([1, steps]);
        let mut x = self.transformer.wte.forward(input) + self.transformer.wpe.forward(positions);
        for block in &self.transformer.h {
            x = block.forward(x);
        }
        self.lm_head.forward(self.transformer.ln_f.forward(x))
    }
}
