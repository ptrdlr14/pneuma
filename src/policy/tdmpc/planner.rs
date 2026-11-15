//! TD-MPC 的 MPPI/CEM 规划器。
//!
//! 与官方 `TDMPCPolicy.plan` 对应：策略采样、CEM 迭代、精英加权与热启动。
//! Pneuma 的服务批次固定为 1，因此张量省去 batch 维，形状为 `[样本, 维度]`。

use burn::tensor::{Device, Distribution, Tensor};

use super::config::TdmpcConfig;
use super::nets::TdmpcNet;

/// 规划结果：`horizon` 个动作与更新后的 CEM 均值。
pub(super) struct Planned {
    pub actions: Tensor<2>,
    pub mean: Tensor<2>,
}

pub(super) fn plan(
    net: &TdmpcNet,
    z: Tensor<2>,
    cfg: &TdmpcConfig,
    previous_mean: Option<Tensor<2>>,
    device: &Device,
) -> Planned {
    let action_dim = cfg.action_dim();
    let horizon = cfg.horizon;
    let gaussian = cfg.n_gaussian_samples;
    let pi_samples = cfg.n_pi_samples;

    // 先从策略模型采样 n_pi_samples 条轨迹。
    let mut pi_actions = Vec::with_capacity(horizon);
    if pi_samples > 0 {
        let mut latent = z.clone().expand([pi_samples, cfg.latent_dim]);
        for _ in 0..horizon {
            let action = net.pi(latent.clone(), cfg.min_std);
            latent = net.dynamics(latent, action.clone());
            pi_actions.push(action);
        }
    }
    let pi_actions = if pi_actions.is_empty() {
        None
    } else {
        Some(Tensor::stack::<3>(pi_actions, 0))
    };

    let mut mean = Tensor::zeros([horizon, action_dim], device);
    if let Some(previous) = previous_mean {
        // 官方用上一轮均值的后 horizon-1 步热启动。
        mean = mean.slice_assign(
            [0..horizon - 1, 0..action_dim],
            previous.slice([1..horizon, 0..action_dim]),
        );
    }
    let mut std = Tensor::full([horizon, action_dim], cfg.max_std as f64, device);

    let samples = gaussian + pi_samples;
    let repeated = z.expand([samples, cfg.latent_dim]);
    let mut elite_actions = Tensor::zeros([horizon, cfg.n_elites, action_dim], device);
    let mut score = Tensor::zeros([cfg.n_elites], device);

    for _ in 0..cfg.cem_iterations {
        let noise = Tensor::random(
            [horizon, gaussian, action_dim],
            Distribution::Normal(0.0, 1.0),
            device,
        );
        let noise = crate::policy::to_model_dtype(noise, device);
        let gaussian_actions = (mean.clone().reshape([horizon, 1, action_dim])
            + std.clone().reshape([horizon, 1, action_dim]) * noise)
            .clamp(-1.0, 1.0);
        let actions = match &pi_actions {
            Some(extra) => Tensor::cat(vec![gaussian_actions, extra.clone()], 1),
            None => gaussian_actions,
        };
        let value = estimate_value(net, repeated.clone(), actions.clone(), cfg, device);
        let (elite_value, indices) = value.topk_with_indices(cfg.n_elites, 0);
        elite_actions = actions.select(1, indices);
        let max = elite_value.clone().max().into_scalar::<f32>();
        score = ((elite_value - max as f64) * cfg.elite_weighting_temperature as f64).exp();
        score = score.clone() / score.sum();
        let weights = score.clone().reshape([1, cfg.n_elites, 1]);
        let update = (weights.clone() * elite_actions.clone()).sum_dim(1);
        let update = update.reshape([horizon, action_dim]);
        let centered = elite_actions.clone() - update.clone().reshape([horizon, 1, action_dim]);
        let variance = (weights * centered.clone().powf_scalar(2.0)).sum_dim(1);
        let spread = variance.reshape([horizon, action_dim]).sqrt();
        mean = mean * cfg.gaussian_mean_momentum as f64
            + update * (1.0 - cfg.gaussian_mean_momentum) as f64;
        std = spread.clamp(cfg.min_std as f64, cfg.max_std as f64);
    }

    let chosen = multinomial(&score, device);
    let actions = elite_actions
        .select(
            1,
            Tensor::<1, burn::tensor::Int>::from_data([chosen as i64], device),
        )
        .reshape([horizon, action_dim]);
    Planned { actions, mean }
}

/// 按 softmax 权重抽取一个精英索引；与 `torch.multinomial` 的单次抽样对应。
fn multinomial(score: &Tensor<1>, device: &Device) -> usize {
    let values: Vec<f32> = score.clone().into_data().iter::<f32>().collect();
    let draw = Tensor::<1>::random([1], Distribution::Uniform(0.0, 1.0), device)
        .into_data()
        .iter::<f32>()
        .next()
        .expect("uniform draw");
    let mut cumulative = 0.0f32;
    for (index, value) in values.iter().enumerate() {
        cumulative += value;
        if draw <= cumulative {
            return index;
        }
    }
    values.len() - 1
}

/// 轨迹价值：折扣回报、Q 集成不确定度惩罚与终值。
fn estimate_value(
    net: &TdmpcNet,
    z: Tensor<2>,
    actions: Tensor<3>,
    cfg: &TdmpcConfig,
    device: &Device,
) -> Tensor<1> {
    let [horizon, samples, action_dim] = actions.dims();
    let mut latent = z;
    let mut value = Tensor::zeros([samples], device);
    let mut discount = 1.0f64;
    for step in 0..horizon {
        let action = actions
            .clone()
            .slice([step..step + 1, 0..samples, 0..action_dim])
            .reshape([samples, action_dim]);
        let qs = net.qs(latent.clone(), action.clone());
        let regularization = if cfg.uncertainty_regularizer_coeff > 0.0 {
            ensemble_std(&qs) * -(cfg.uncertainty_regularizer_coeff as f64)
        } else {
            Tensor::zeros([samples], device)
        };
        let (next, reward) = net.dynamics_and_reward(latent, action);
        latent = next;
        value = value + (reward + regularization) * discount;
        discount *= cfg.discount;
    }
    let next_action = net.pi(latent.clone(), cfg.min_std);
    let terminal = net.qs(latent, next_action);
    let [ensemble, _] = terminal.dims();
    let minimum = if ensemble > 2 {
        let first = random_index(ensemble, device);
        let second = random_index(ensemble, device);
        let a = terminal.clone().select(0, first);
        let b = terminal.clone().select(0, second);
        Tensor::cat(vec![a, b], 0).min_dim(0).reshape([samples])
    } else {
        terminal.clone().min_dim(0).reshape([samples])
    };
    value = value + minimum * discount;
    if cfg.uncertainty_regularizer_coeff > 0.0 {
        let spread = ensemble_std(&terminal);
        value = value - spread * discount * (cfg.uncertainty_regularizer_coeff as f64);
    }
    value
}

/// 均匀抽取一个 Q 索引。
fn random_index(ensemble: usize, device: &Device) -> Tensor<1, burn::tensor::Int> {
    let draw: f32 = Tensor::<1>::random(
        [1],
        Distribution::Uniform(0.0, (ensemble as f64 - 1e-6).max(0.0)),
        device,
    )
    .into_scalar();
    let index = (draw as usize).min(ensemble - 1) as i64;
    Tensor::<1, burn::tensor::Int>::from_data([index], device)
}

/// Q 集成的无偏标准差；官方 `torch.std(dim=0)` 默认使用 `n-1` 分母。
fn ensemble_std(qs: &Tensor<2>) -> Tensor<1> {
    let [ensemble, samples] = qs.dims();
    let mean = qs.clone().mean_dim(0);
    let centered = qs.clone() - mean;
    let variance = centered.powf_scalar(2.0).sum_dim(0) / (ensemble as f64 - 1.0);
    variance.reshape([samples]).sqrt()
}
