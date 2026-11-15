//! TD-MPC 的观测编码器、隐空间动力学、奖励、策略与 Q/V 集成。
//!
//! 网络结构按官方 `TDMPCTOLD` 逐层实现；层间激活用显式描述表，避免绑死字段名。

use burn::module::Module;
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::norm::{LayerNorm, LayerNormConfig};
use burn::nn::{Linear, LinearConfig};
use burn::tensor::activation::{elu, mish, relu, sigmoid, tanh};
use burn::tensor::{Device, Tensor};

use super::config::TdmpcConfig;

#[derive(Clone, Copy, Debug)]
pub(super) enum Op {
    Linear(usize),
    Norm(usize),
    Mish,
    Tanh,
    Elu,
    Sigmoid,
}

#[derive(Module, Debug)]
pub(super) struct TdmpcMlp {
    linears: Vec<Linear>,
    norms: Vec<LayerNorm>,
    #[module(skip)]
    ops: Vec<Op>,
}

impl TdmpcMlp {
    /// 两段隐藏层 + 输出，Mish 激活；`sigmoid` 为真时输出再归一化到 (0,1)。
    fn tanh_stack(
        input: usize,
        hidden: usize,
        output: usize,
        sigmoid: bool,
        device: &Device,
    ) -> Self {
        let mut linears = Vec::with_capacity(3);
        let mut norms = Vec::with_capacity(if sigmoid { 3 } else { 2 });
        let mut ops = Vec::new();
        for (index, (from, to)) in [(input, hidden), (hidden, hidden), (hidden, output)]
            .into_iter()
            .enumerate()
        {
            linears.push(LinearConfig::new(from, to).init(device));
            ops.push(Op::Linear(index));
            if index < 2 || sigmoid {
                norms.push(LayerNormConfig::new(to).init(device));
                ops.push(Op::Norm(norms.len() - 1));
            }
            if index < 2 {
                ops.push(Op::Mish);
            }
        }
        if sigmoid {
            ops.push(Op::Sigmoid);
        }
        Self {
            linears,
            norms,
            ops,
        }
    }

    /// Q/V 结构：`Linear -> LayerNorm -> Tanh -> Linear -> ELU -> Linear`。
    fn value_stack(input: usize, hidden: usize, device: &Device) -> Self {
        let linears = vec![
            LinearConfig::new(input, hidden).init(device),
            LinearConfig::new(hidden, hidden).init(device),
            LinearConfig::new(hidden, 1).init(device),
        ];
        let norms = vec![LayerNormConfig::new(hidden).init(device)];
        let ops = vec![
            Op::Linear(0),
            Op::Norm(0),
            Op::Tanh,
            Op::Linear(1),
            Op::Elu,
            Op::Linear(2),
        ];
        Self {
            linears,
            norms,
            ops,
        }
    }

    fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        let mut x = x;
        for op in &self.ops {
            x = match *op {
                Op::Linear(index) => self.linears[index].forward(x),
                Op::Norm(index) => self.norms[index].forward(x),
                Op::Mish => mish(x),
                Op::Tanh => tanh(x),
                Op::Elu => elu(x, 1.0),
                Op::Sigmoid => sigmoid(x),
            };
        }
        x
    }
}

#[derive(Module, Debug)]
pub(super) struct TdmpcImageEncoder {
    conv1: Conv2d,
    conv2: Conv2d,
    conv3: Conv2d,
    conv4: Conv2d,
    flatten: Linear,
    norm: LayerNorm,
    #[module(skip)]
    flat: usize,
    #[module(skip)]
    latent: usize,
}

impl TdmpcImageEncoder {
    fn init(cfg: &TdmpcConfig, image: [usize; 3], device: &Device) -> Self {
        let hidden = cfg.image_encoder_hidden_dim;
        let conv = |input, output, kernel| {
            Conv2dConfig::new([input, output], [kernel; 2])
                .with_stride([2; 2])
                .init(device)
        };
        let mut size = image[1];
        for kernel in [7usize, 5, 3, 3] {
            size = size.saturating_sub(kernel) / 2 + 1;
        }
        let flat = hidden * size * size;
        Self {
            conv1: conv(image[0], hidden, 7),
            conv2: conv(hidden, hidden, 5),
            conv3: conv(hidden, hidden, 3),
            conv4: conv(hidden, hidden, 3),
            flatten: LinearConfig::new(flat, cfg.latent_dim).init(device),
            norm: LayerNormConfig::new(cfg.latent_dim).init(device),
            flat,
            latent: cfg.latent_dim,
        }
    }

    fn forward(&self, image: Tensor<4>) -> Tensor<2> {
        let x = relu(self.conv2.forward(relu(self.conv1.forward(image))));
        let x = relu(self.conv4.forward(relu(self.conv3.forward(x))));
        let [batch, channels, height, width] = x.dims();
        let x = x.reshape([batch, channels * height * width]);
        sigmoid(self.norm.forward(self.flatten.forward(x))).reshape([batch, self.latent])
    }
}

#[derive(Module, Debug)]
pub(super) struct TdmpcStateEncoder {
    first: Linear,
    second: Linear,
    norm: LayerNorm,
    #[module(skip)]
    latent: usize,
}

impl TdmpcStateEncoder {
    fn init(cfg: &TdmpcConfig, state: usize, device: &Device) -> Self {
        Self {
            first: LinearConfig::new(state, cfg.state_encoder_hidden_dim).init(device),
            second: LinearConfig::new(cfg.state_encoder_hidden_dim, cfg.latent_dim).init(device),
            norm: LayerNormConfig::new(cfg.latent_dim).init(device),
            latent: cfg.latent_dim,
        }
    }

    fn forward(&self, state: Tensor<2>) -> Tensor<2> {
        let [batch, _] = state.dims();
        let x = elu(self.first.forward(state), 1.0);
        sigmoid(self.norm.forward(self.second.forward(x))).reshape([batch, self.latent])
    }
}

#[derive(Module, Debug)]
pub(super) struct TdmpcEncoder {
    pub(super) image: Option<TdmpcImageEncoder>,
    pub(super) state: TdmpcStateEncoder,
    #[module(skip)]
    latent: usize,
}

impl TdmpcEncoder {
    fn init(cfg: &TdmpcConfig, image: Option<[usize; 3]>, device: &Device) -> Self {
        Self {
            image: image.map(|shape| TdmpcImageEncoder::init(cfg, shape, device)),
            state: TdmpcStateEncoder::init(cfg, cfg.state_dim(), device),
            latent: cfg.latent_dim,
        }
    }

    pub(super) fn forward(&self, image: Option<Tensor<4>>, state: Tensor<2>) -> Tensor<2> {
        let [batch, _] = state.dims();
        let mut features = Vec::with_capacity(2);
        if let (Some(encoder), Some(image)) = (&self.image, image) {
            features.push(encoder.forward(image));
        }
        features.push(self.state.forward(state));
        Tensor::stack::<3>(features, 0)
            .mean_dim(0)
            .reshape([batch, self.latent])
    }
}

#[derive(Module, Debug)]
pub(super) struct TdmpcNet {
    pub(super) encoder: TdmpcEncoder,
    pub(super) dynamics: TdmpcMlp,
    pub(super) reward: TdmpcMlp,
    pub(super) pi: TdmpcMlp,
    pub(super) qs: Vec<TdmpcMlp>,
    pub(super) v: TdmpcMlp,
    #[module(skip)]
    latent: usize,
    #[module(skip)]
    action: usize,
}

impl TdmpcNet {
    pub(super) fn init(cfg: &TdmpcConfig, device: &Device) -> Self {
        let image = cfg
            .image_feature()
            .map(|(_, feature)| [feature.shape[0], feature.shape[1], feature.shape[2]]);
        let latent = cfg.latent_dim;
        let action = cfg.action_dim();
        Self {
            encoder: TdmpcEncoder::init(cfg, image, device),
            dynamics: TdmpcMlp::tanh_stack(latent + action, cfg.mlp_dim, latent, true, device),
            reward: TdmpcMlp::tanh_stack(latent + action, cfg.mlp_dim, 1, false, device),
            pi: TdmpcMlp::tanh_stack(latent, cfg.mlp_dim, action, false, device),
            qs: (0..cfg.q_ensemble_size)
                .map(|_| TdmpcMlp::value_stack(latent + action, cfg.mlp_dim, device))
                .collect(),
            v: TdmpcMlp::value_stack(latent, cfg.mlp_dim, device),
            latent,
            action,
        }
    }

    pub(super) fn latent(&self, image: Option<Tensor<4>>, state: Tensor<2>) -> Tensor<2> {
        self.encoder.forward(image, state)
    }

    pub(super) fn dynamics(&self, z: Tensor<2>, action: Tensor<2>) -> Tensor<2> {
        self.dynamics.forward(Tensor::cat(vec![z, action], 1))
    }

    pub(super) fn dynamics_and_reward(
        &self,
        z: Tensor<2>,
        action: Tensor<2>,
    ) -> (Tensor<2>, Tensor<1>) {
        let [samples, _] = z.dims();
        let x = Tensor::cat(vec![z, action], 1);
        (
            self.dynamics.forward(x.clone()),
            self.reward.forward(x).reshape([samples]),
        )
    }

    /// 策略输出 `tanh` 后的动作；`std > 0` 时叠加截断高斯噪声。
    pub(super) fn pi(&self, z: Tensor<2>, std: f32) -> Tensor<2> {
        let action = tanh(self.pi.forward(z));
        if std > 0.0 {
            let [samples, _] = action.dims();
            let noise = Tensor::random(
                [samples, self.action],
                burn::tensor::Distribution::Normal(0.0, 1.0),
                &action.device(),
            );
            let noise = crate::policy::to_model_dtype(noise, &action.device());
            return action + noise * std as f64;
        }
        action
    }

    /// Q 集成，输出 `[q_ensemble, samples]`。
    pub(super) fn qs(&self, z: Tensor<2>, action: Tensor<2>) -> Tensor<2> {
        let [samples, _] = z.dims();
        let x = Tensor::cat(vec![z, action], 1);
        let values: Vec<Tensor<1>> = self
            .qs
            .iter()
            .map(|q| q.forward(x.clone()).reshape([samples]))
            .collect();
        Tensor::stack::<2>(values, 0)
    }
}
