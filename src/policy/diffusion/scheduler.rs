//! DDPM 调度器：与 diffusers `DDPMScheduler` 的 epsilon 推理路径一致。

use anyhow::{Result, ensure};
use burn::tensor::Tensor;

pub(super) struct DiffusionScheduler {
    alphas_cumprod: Vec<f32>,
}

impl DiffusionScheduler {
    pub fn new(steps: usize, schedule: &str) -> Result<Self> {
        ensure!(
            schedule == "squaredcos_cap_v2",
            "unsupported beta schedule {schedule:?}"
        );
        let alpha_bar = |t: f64| {
            ((t + 0.008) / 1.008 * std::f64::consts::PI / 2.0)
                .cos()
                .powi(2)
        };
        let mut product = 1.0f32;
        let mut alphas_cumprod = Vec::with_capacity(steps);
        for index in 0..steps {
            let t1 = index as f64 / steps as f64;
            let t2 = (index + 1) as f64 / steps as f64;
            let beta = (1.0 - alpha_bar(t2) / alpha_bar(t1)).min(0.999) as f32;
            product *= 1.0 - beta;
            alphas_cumprod.push(product);
        }
        Ok(Self { alphas_cumprod })
    }

    /// 仅数值参照测试使用；生产路径只通过 [`Self::step`] 读取。
    #[cfg(test)]
    pub fn alphas_cumprod(&self) -> &[f32] {
        &self.alphas_cumprod
    }

    /// `x_t -> x_{t-1}`；`noise` 只在该步仍然加噪时使用（t > 0）。
    pub fn step(
        &self,
        sample: Tensor<3>,
        model_output: Tensor<3>,
        timestep: usize,
        noise: &Tensor<3>,
        clip: f32,
    ) -> Tensor<3> {
        let alpha = self.alphas_cumprod[timestep];
        let alpha_prev = if timestep > 0 {
            self.alphas_cumprod[timestep - 1]
        } else {
            1.0
        };
        let beta_prod = 1.0 - alpha;
        let beta_prod_prev = 1.0 - alpha_prev;
        let current_alpha = alpha / alpha_prev;
        let current_beta = 1.0 - current_alpha;
        let predicted = (sample.clone() - model_output * beta_prod.sqrt()) / alpha.sqrt();
        let predicted = predicted.clamp(-clip, clip);
        let original_coeff = (alpha_prev.sqrt() * current_beta) / beta_prod;
        let sample_coeff = (current_alpha.sqrt() * beta_prod_prev) / beta_prod;
        let previous = predicted * original_coeff + sample * sample_coeff;
        if timestep == 0 {
            return previous;
        }
        let variance = (beta_prod_prev / beta_prod * current_beta).max(1e-20);
        previous + noise.clone() * variance.sqrt()
    }
}
