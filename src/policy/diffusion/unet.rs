//! Diffusion Policy 的 1D 条件 U-Net：FiLM 调制、Conv1d 残差块与时间步嵌入。

use burn::module::Module;
use burn::nn::conv::{Conv1d, Conv1dConfig, ConvTranspose1d, ConvTranspose1dConfig};
use burn::nn::norm::{GroupNorm, GroupNormConfig};
use burn::nn::{Linear, LinearConfig, PaddingConfig1d};
use burn::tensor::activation::mish;
use burn::tensor::{Device, Int, Tensor};

use super::config::DiffusionConfig;

#[derive(Module, Debug)]
pub(super) struct DiffusionConv1dBlock {
    pub conv: Conv1d,
    pub norm: GroupNorm,
}

impl DiffusionConv1dBlock {
    fn init(input: usize, output: usize, kernel: usize, groups: usize, device: &Device) -> Self {
        Self {
            conv: Conv1dConfig::new(input, output, kernel)
                .with_padding(PaddingConfig1d::Explicit(kernel / 2, kernel / 2))
                .init(device),
            norm: GroupNormConfig::new(groups, output).init(device),
        }
    }

    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        mish(self.norm.forward(self.conv.forward(x)))
    }
}

#[derive(Module, Debug)]
pub(super) struct DiffusionConditionEncoder {
    pub linear: Linear,
}

#[derive(Module, Debug)]
pub(super) struct DiffusionResidual {
    pub conv1: DiffusionConv1dBlock,
    pub cond_encoder: DiffusionConditionEncoder,
    pub conv2: DiffusionConv1dBlock,
    pub residual_conv: Option<Conv1d>,
    #[module(skip)]
    film_scale: bool,
    #[module(skip)]
    channels: usize,
}

impl DiffusionResidual {
    fn init(
        input: usize,
        output: usize,
        cond: usize,
        kernel: usize,
        groups: usize,
        film_scale: bool,
        device: &Device,
    ) -> Self {
        Self {
            conv1: DiffusionConv1dBlock::init(input, output, kernel, groups, device),
            cond_encoder: DiffusionConditionEncoder {
                linear: LinearConfig::new(cond, if film_scale { output * 2 } else { output })
                    .init(device),
            },
            conv2: DiffusionConv1dBlock::init(output, output, kernel, groups, device),
            residual_conv: (input != output).then(|| {
                Conv1dConfig::new(input, output, 1)
                    .with_padding(PaddingConfig1d::Valid)
                    .init(device)
            }),
            film_scale,
            channels: output,
        }
    }

    fn forward(&self, x: Tensor<3>, cond: Tensor<2>) -> Tensor<3> {
        let out = self.conv1.forward(x.clone());
        // 官方 `cond_encoder` 是 `Sequential(Mish, Linear)`，激活在映射之前。
        let embed = self.cond_encoder.linear.forward(mish(cond));
        let [batch, _] = embed.dims();
        let out = if self.film_scale {
            let embed = embed.reshape([batch, 2, self.channels]);
            let scale = embed
                .clone()
                .slice([0..batch, 0..1, 0..self.channels])
                .reshape([batch, self.channels, 1]);
            let bias =
                embed
                    .slice([0..batch, 1..2, 0..self.channels])
                    .reshape([batch, self.channels, 1]);
            out * scale + bias
        } else {
            out + embed.reshape([batch, self.channels, 1])
        };
        let out = self.conv2.forward(out);
        match &self.residual_conv {
            Some(conv) => out + conv.forward(x),
            None => out + x,
        }
    }
}

#[derive(Module, Debug)]
pub(super) struct DiffusionDownBlock {
    pub res1: DiffusionResidual,
    pub res2: DiffusionResidual,
    pub downsample: Option<Conv1d>,
}

#[derive(Module, Debug)]
pub(super) struct DiffusionUpBlock {
    pub res1: DiffusionResidual,
    pub res2: DiffusionResidual,
    pub upsample: Option<ConvTranspose1d>,
}

#[derive(Module, Debug)]
pub(super) struct DiffusionFinal {
    pub block: DiffusionConv1dBlock,
    pub out: Conv1d,
}

#[derive(Module, Debug)]
pub(super) struct DiffusionStepEncoder {
    pub linear1: Linear,
    pub linear3: Linear,
    #[module(skip)]
    dim: usize,
}

impl DiffusionStepEncoder {
    fn init(dim: usize, device: &Device) -> Self {
        Self {
            linear1: LinearConfig::new(dim, dim * 4).init(device),
            linear3: LinearConfig::new(dim * 4, dim).init(device),
            dim,
        }
    }

    fn forward(&self, timestep: Tensor<1, Int>) -> Tensor<2> {
        let device = timestep.device();
        let half = self.dim / 2;
        let factor = 10000f64.ln() / (half - 1) as f64;
        let table: Vec<f32> = (0..half)
            .map(|index| (-factor * index as f64).exp() as f32)
            .collect();
        let table = crate::policy::float_tensor::<2>(table, [1, half], &device);
        let batch = timestep.dims()[0];
        let steps = crate::policy::to_model_dtype(timestep.float(), &device);
        let angles = steps.reshape([batch, 1]) * table;
        let embedding = Tensor::cat(vec![angles.clone().sin(), angles.cos()], 1);
        self.linear3.forward(mish(self.linear1.forward(embedding)))
    }
}

#[derive(Module, Debug)]
pub(super) struct DiffusionUnet {
    pub diffusion_step_encoder: DiffusionStepEncoder,
    pub down_modules: Vec<DiffusionDownBlock>,
    pub mid_modules: Vec<DiffusionResidual>,
    pub up_modules: Vec<DiffusionUpBlock>,
    pub final_conv: DiffusionFinal,
}

impl DiffusionUnet {
    pub fn init(cfg: &DiffusionConfig, global_cond_dim: usize, device: &Device) -> Self {
        let action = cfg.action_dim();
        let cond = cfg.diffusion_step_embed_dim + global_cond_dim;
        let residual = |input: usize, output: usize| {
            DiffusionResidual::init(
                input,
                output,
                cond,
                cfg.kernel_size,
                cfg.n_groups,
                cfg.use_film_scale_modulation,
                device,
            )
        };
        let in_out: Vec<(usize, usize)> = std::iter::once((action, cfg.down_dims[0]))
            .chain(cfg.down_dims.windows(2).map(|pair| (pair[0], pair[1])))
            .collect();
        let down_modules = in_out
            .iter()
            .enumerate()
            .map(|(index, &(input, output))| {
                let last = index + 1 == in_out.len();
                DiffusionDownBlock {
                    res1: residual(input, output),
                    res2: residual(output, output),
                    downsample: (!last).then(|| {
                        Conv1dConfig::new(output, output, 3)
                            .with_stride(2)
                            .with_padding(PaddingConfig1d::Explicit(1, 1))
                            .init(device)
                    }),
                }
            })
            .collect();
        let last = *cfg.down_dims.last().expect("validated down_dims");
        let mid_modules = (0..2).map(|_| residual(last, last)).collect();
        let up_modules = in_out[1..]
            .iter()
            .rev()
            .enumerate()
            .map(|(index, &(dim_out, dim_in))| {
                // 官方实现的上采样条件为 `ind < len(in_out) - 1`。
                let upsample = index < in_out.len() - 1;
                DiffusionUpBlock {
                    res1: residual(dim_in * 2, dim_out),
                    res2: residual(dim_out, dim_out),
                    upsample: upsample.then(|| {
                        ConvTranspose1dConfig::new([dim_out, dim_out], 4)
                            .with_stride(2)
                            .with_padding(1)
                            .init(device)
                    }),
                }
            })
            .collect();
        Self {
            diffusion_step_encoder: DiffusionStepEncoder::init(
                cfg.diffusion_step_embed_dim,
                device,
            ),
            down_modules,
            mid_modules,
            up_modules,
            final_conv: DiffusionFinal {
                block: DiffusionConv1dBlock::init(
                    cfg.down_dims[0],
                    cfg.down_dims[0],
                    cfg.kernel_size,
                    cfg.n_groups,
                    device,
                ),
                out: Conv1dConfig::new(cfg.down_dims[0], action, 1)
                    .with_padding(PaddingConfig1d::Valid)
                    .init(device),
            },
        }
    }

    /// `x` 为 `[B,T,action]`，`global_cond` 为 `[B,cond]`。
    pub fn forward(
        &self,
        x: Tensor<3>,
        timestep: Tensor<1, Int>,
        global_cond: Tensor<2>,
    ) -> Tensor<3> {
        let [batch, steps, action] = x.dims();
        let mut x = x.permute([0, 2, 1]);
        let time = self.diffusion_step_encoder.forward(timestep);
        let cond = Tensor::cat(vec![time, global_cond], 1);
        let mut skips = Vec::with_capacity(self.down_modules.len());
        for block in &self.down_modules {
            x = block.res1.forward(x, cond.clone());
            x = block.res2.forward(x, cond.clone());
            skips.push(x.clone());
            if let Some(downsample) = &block.downsample {
                x = downsample.forward(x);
            }
        }
        for module in &self.mid_modules {
            x = module.forward(x, cond.clone());
        }
        for block in &self.up_modules {
            let skip = skips.pop().expect("U-Net skip connection");
            x = Tensor::cat(vec![x, skip], 1);
            x = block.res1.forward(x, cond.clone());
            x = block.res2.forward(x, cond.clone());
            if let Some(upsample) = &block.upsample {
                x = upsample.forward(x);
            }
        }
        self.final_conv
            .out
            .forward(self.final_conv.block.forward(x))
            .permute([0, 2, 1])
            .reshape([batch, steps, action])
    }
}
