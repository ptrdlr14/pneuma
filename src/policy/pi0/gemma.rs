//! π₀ 的 Gemma 构件：语言塔与动作专家都使用标准 Gemma 层。

use anyhow::{Result, ensure};
use burn::module::{Module, Param};
use burn::nn::{Linear, LinearConfig};
use burn::tensor::activation::gelu_approximate;
use burn::tensor::{Device, Tensor};

/// 官方 `get_gemma_config` 的常量；变体决定宽度、深度与注意力头数。
#[derive(Clone, Copy, Debug)]
pub(super) struct Pi0GemmaSpec {
    pub width: usize,
    pub depth: usize,
    pub mlp: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
}

pub(super) fn gemma_spec(variant: &str) -> Result<Pi0GemmaSpec> {
    let spec = match variant {
        "gemma_300m" => Pi0GemmaSpec {
            width: 1024,
            depth: 18,
            mlp: 4096,
            heads: 8,
            kv_heads: 1,
            head_dim: 256,
        },
        "gemma_2b" => Pi0GemmaSpec {
            width: 2048,
            depth: 18,
            mlp: 16_384,
            heads: 8,
            kv_heads: 1,
            head_dim: 256,
        },
        other => anyhow::bail!("unknown Gemma variant {other}"),
    };
    ensure!(
        spec.heads.is_multiple_of(spec.kv_heads),
        "invalid Gemma attention geometry"
    );
    Ok(spec)
}

/// 标准 Gemma RMSNorm：权重按 `1 + w` 生效，与官方零初始化一致。
#[derive(Module, Debug)]
pub(super) struct Pi0RmsNorm {
    weight: Param<Tensor<1>>,
    #[module(skip)]
    epsilon: f64,
}

impl Pi0RmsNorm {
    pub(super) fn init(dim: usize, epsilon: f64, device: &Device) -> Self {
        Self {
            weight: Param::from_tensor(Tensor::zeros([dim], device)),
            epsilon,
        }
    }

    pub(super) fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let dim = x.dims()[2];
        normalized(x, self.epsilon) * (self.weight.val().reshape([1, 1, dim]) + 1.0)
    }
}

fn normalized(x: Tensor<3>, epsilon: f64) -> Tensor<3> {
    let rms = (x.clone().powf_scalar(2.0).mean_dim(2) + epsilon).sqrt();
    x / rms
}

/// Gemma 的 gated MLP：`down(gelu(gate(x)) * up(x))`。
#[derive(Module, Debug)]
pub(super) struct Pi0Mlp {
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
}

impl Pi0Mlp {
    pub(super) fn init(hidden: usize, intermediate: usize, device: &Device) -> Self {
        let linear = |input, output| {
            LinearConfig::new(input, output)
                .with_bias(false)
                .init(device)
        };
        Self {
            gate_proj: linear(hidden, intermediate),
            up_proj: linear(hidden, intermediate),
            down_proj: linear(intermediate, hidden),
        }
    }

    pub(super) fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        self.down_proj
            .forward(gelu_approximate(self.gate_proj.forward(x.clone())) * self.up_proj.forward(x))
    }
}

/// 无偏置的 Gemma 投影；`q_dim` 与 `kv_dim` 可不同，供专家层复用。
#[derive(Module, Debug)]
pub(super) struct Pi0Attention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    #[module(skip)]
    pub(super) heads: usize,
    #[module(skip)]
    pub(super) kv_heads: usize,
    #[module(skip)]
    pub(super) head_dim: usize,
}

impl Pi0Attention {
    pub(super) fn init(
        hidden: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        device: &Device,
    ) -> Self {
        let linear = |input, output| {
            LinearConfig::new(input, output)
                .with_bias(false)
                .init(device)
        };
        Self {
            q_proj: linear(hidden, heads * head_dim),
            k_proj: linear(hidden, kv_heads * head_dim),
            v_proj: linear(hidden, kv_heads * head_dim),
            o_proj: linear(heads * head_dim, hidden),
            heads,
            kv_heads,
            head_dim,
        }
    }

    pub(super) fn q(&self, x: Tensor<3>) -> Tensor<3> {
        self.q_proj.forward(x)
    }

    pub(super) fn kv(&self, x: Tensor<3>) -> (Tensor<3>, Tensor<3>) {
        (self.k_proj.forward(x.clone()), self.v_proj.forward(x))
    }

    pub(super) fn out(&self, x: Tensor<3>) -> Tensor<3> {
        self.o_proj.forward(x)
    }
}

#[derive(Module, Debug)]
pub(super) struct Pi0LangLayer {
    pub(super) self_attn: Pi0Attention,
    pub(super) mlp: Pi0Mlp,
    pub(super) input_layernorm: Pi0RmsNorm,
    pub(super) post_attention_layernorm: Pi0RmsNorm,
}

impl Pi0LangLayer {
    pub(super) fn init(spec: &Pi0GemmaSpec, epsilon: f64, device: &Device) -> Self {
        Self {
            self_attn: Pi0Attention::init(
                spec.width,
                spec.heads,
                spec.kv_heads,
                spec.head_dim,
                device,
            ),
            mlp: Pi0Mlp::init(spec.width, spec.mlp, device),
            input_layernorm: Pi0RmsNorm::init(spec.width, epsilon, device),
            post_attention_layernorm: Pi0RmsNorm::init(spec.width, epsilon, device),
        }
    }
}

#[derive(Module, Debug)]
pub(super) struct Pi0ExpertLayer {
    pub(super) self_attn: Pi0Attention,
    pub(super) mlp: Pi0Mlp,
    pub(super) input_layernorm: Pi0RmsNorm,
    pub(super) post_attention_layernorm: Pi0RmsNorm,
}

impl Pi0ExpertLayer {
    pub(super) fn init(spec: &Pi0GemmaSpec, epsilon: f64, device: &Device) -> Self {
        Self {
            self_attn: Pi0Attention::init(
                spec.width,
                spec.heads,
                spec.kv_heads,
                spec.head_dim,
                device,
            ),
            mlp: Pi0Mlp::init(spec.width, spec.mlp, device),
            input_layernorm: Pi0RmsNorm::init(spec.width, epsilon, device),
            post_attention_layernorm: Pi0RmsNorm::init(spec.width, epsilon, device),
        }
    }
}
