//! Burn 原生 TD-MPC：观测编码、隐空间世界模型与 MPPI/CEM 规划。

mod config;
mod nets;
mod planner;
mod processing;

use std::path::PathBuf;
use std::sync::Mutex;

use anyhow::{Context, Result, ensure};
use burn::tensor::{Device, Tensor};
use burn_store::{
    FloatCastAdapter, ModuleAdapter, ModuleSnapshot, PyTorchToBurnAdapter, SafetensorsStore,
};

use crate::contract::FeatureSpec;
use crate::policy::Policy;
use crate::processor::{Batch, Data};

use config::TdmpcConfig;
use nets::TdmpcNet;

/// 跨请求的规划状态：上一轮 CEM 均值，用于热启动。
#[derive(Default)]
struct PlannerState {
    mean: Option<Tensor<2>>,
}

pub struct TdmpcPolicy {
    model: TdmpcNet,
    cfg: TdmpcConfig,
    device: Device,
    state: Mutex<PlannerState>,
}

/// TD-MPC 策略的构造配置。
#[derive(Debug, bon::Builder)]
#[builder(start_fn = new)]
pub struct TdmpcPolicyConfig {
    #[builder(into)]
    path: PathBuf,
    device: Device,
}

impl TdmpcPolicyConfig {
    pub fn import_configured(
        &self,
        features: &[FeatureSpec],
        action: &FeatureSpec,
    ) -> Result<(
        TdmpcPolicy,
        crate::processor::Pipeline,
        crate::processor::Pipeline,
        Vec<String>,
    )> {
        let cfg = config::parse(&self.path.join("config.json"))?;
        let (pre, post) = processing::import_pipelines(&self.path, &cfg, features, action)?;
        let (policy, unused) = self.import_lerobot()?;
        Ok((policy, pre, post, unused))
    }

    pub fn import_lerobot(&self) -> Result<(TdmpcPolicy, Vec<String>)> {
        let cfg = config::parse(&self.path.join("config.json"))?;
        let model = TdmpcNet::init(&cfg, &self.device);
        let mut policy = TdmpcPolicy {
            model,
            cfg,
            device: self.device.clone(),
            state: Mutex::new(PlannerState::default()),
        };
        let weights = self.path.join("model.safetensors");
        let mut store = SafetensorsStore::from_file(&weights)
            .with_from_adapter(PyTorchToBurnAdapter.chain(FloatCastAdapter::to(
                crate::policy::model_dtype(&self.device),
            )))
            .allow_partial(true);
        for (from, to) in [
            (r"^model\.", ""),
            (r"^_encoder\.image_enc_layers\.0\.", "encoder.image.conv1."),
            (r"^_encoder\.image_enc_layers\.2\.", "encoder.image.conv2."),
            (r"^_encoder\.image_enc_layers\.4\.", "encoder.image.conv3."),
            (r"^_encoder\.image_enc_layers\.6\.", "encoder.image.conv4."),
            (
                r"^_encoder\.image_enc_layers\.9\.",
                "encoder.image.flatten.",
            ),
            (r"^_encoder\.image_enc_layers\.10\.", "encoder.image.norm."),
            (r"^_encoder\.state_enc_layers\.0\.", "encoder.state.first."),
            (r"^_encoder\.state_enc_layers\.2\.", "encoder.state.second."),
            (r"^_encoder\.state_enc_layers\.3\.", "encoder.state.norm."),
            (r"^_dynamics\.(?P<i>[0-9]+)\.", "dynamics.${i}."),
        ] {
            store = store.with_key_remapping(from, to);
        }
        for (name, prefix) in [
            ("_dynamics", "dynamics"),
            ("_reward", "reward"),
            ("_pi", "pi"),
            ("_V", "v"),
        ] {
            for (index, target) in [
                (0, "linears.0"),
                (1, "norms.0"),
                (3, "linears.1"),
                (4, "norms.1"),
                (6, "linears.2"),
                (7, "norms.2"),
            ] {
                store = store.with_key_remapping(
                    format!(r"^({name}|{})\.{index}\.", prefix),
                    format!("{prefix}.{target}."),
                );
            }
        }
        for index in 0..policy.cfg.q_ensemble_size {
            for (source, target) in [
                (0, "linears.0"),
                (1, "norms.0"),
                (3, "linears.1"),
                (4, "linears.2"),
            ] {
                store = store.with_key_remapping(
                    format!(r"^(_Qs|qs)\.{index}\.{source}\."),
                    format!("qs.{index}.{target}."),
                );
            }
        }
        let applied = policy
            .model
            .load_from(&mut store)
            .context("loading tdmpc weights")?;
        ensure!(
            applied.missing.is_empty() && applied.errors.is_empty(),
            "incomplete tdmpc weights: missing={:?} errors={:?}",
            applied.missing,
            applied.errors
        );
        tracing::info!(
            applied = applied.applied.len(),
            unused = applied.unused.len(),
            device = ?policy.device,
            "tdmpc weights imported"
        );
        Ok((policy, applied.unused))
    }
}

impl TdmpcPolicy {
    pub fn horizon(&self) -> (u64, u64) {
        let steps = if self.cfg.n_action_repeats > 1 {
            self.cfg.n_action_repeats
        } else {
            self.cfg.n_action_steps
        };
        (steps as u64, steps as u64)
    }

    pub fn device(&self) -> Device {
        self.device.clone()
    }

    pub fn reset(&self) {
        *self.state.lock().unwrap_or_else(|error| error.into_inner()) = PlannerState::default();
    }
}

impl Policy for TdmpcPolicy {
    fn predict(&self, mut batch: Batch) -> Result<Batch> {
        let state = batch.take("observation.state")?.into_float2()?;
        ensure!(
            state.dims() == [1, self.cfg.state_dim()],
            "tdmpc requires one prepared state sample"
        );
        let state = crate::policy::to_model_dtype(state, &self.device);
        let image = match self.cfg.image_feature() {
            Some((camera, _)) => {
                let image = batch.take(camera)?.into_float4()?;
                ensure!(
                    image.dims()[0] == 1 && image.dims()[1] == 3,
                    "tdmpc requires one prepared CHW image for {camera}"
                );
                Some(crate::policy::to_model_dtype(image, &self.device))
            }
            None => None,
        };
        let latent = self.model.latent(image, state);
        let mut planner = self.state.lock().unwrap_or_else(|error| error.into_inner());
        let planned = planner::plan(
            &self.model,
            latent,
            &self.cfg,
            planner.mean.clone(),
            &self.device,
        );
        planner.mean = Some(planned.mean);
        let mut actions = planned.actions;
        if self.cfg.n_action_repeats > 1 {
            actions = actions
                .clone()
                .slice([0..1, 0..self.cfg.action_dim()])
                .reshape([1, 1, self.cfg.action_dim()])
                .expand([self.cfg.n_action_repeats, 1, self.cfg.action_dim()])
                .reshape([self.cfg.n_action_repeats, self.cfg.action_dim()]);
        } else {
            actions = actions.slice([0..self.cfg.n_action_steps, 0..self.cfg.action_dim()]);
        }
        let actions =
            actions
                .clamp(-1.0, 1.0)
                .reshape([1, self.cfg.n_action_steps, self.cfg.action_dim()]);
        Ok(Batch {
            values: [(
                "action".into(),
                Data::Float3(actions.cast(burn::tensor::DType::F32)),
            )]
            .into(),
            ..Batch::default()
        })
    }

    fn reset(&self) {
        TdmpcPolicy::reset(self);
    }
}

#[cfg(test)]
mod smoke {
    use super::*;
    use config::{PolicyFeature, TdmpcConfig};

    fn tiny_config() -> TdmpcConfig {
        let feature = |feature_type: &str, shape: Vec<usize>| PolicyFeature {
            feature_type: feature_type.into(),
            shape,
        };
        TdmpcConfig {
            input_features: vec![
                (
                    "observation.images.image".into(),
                    feature("VISUAL", vec![3, 64, 64]),
                ),
                ("observation.state".into(), feature("STATE", vec![2])),
            ],
            output_features: vec![("action".into(), feature("ACTION", vec![2]))],
            latent_dim: 4,
            mlp_dim: 8,
            image_encoder_hidden_dim: 2,
            state_encoder_hidden_dim: 4,
            q_ensemble_size: 3,
            horizon: 2,
            n_action_steps: 2,
            n_action_repeats: 1,
            n_gaussian_samples: 8,
            n_pi_samples: 2,
            n_elites: 4,
            cem_iterations: 2,
            normalization_mapping: [("ACTION".to_string(), "MIN_MAX".to_string())].into(),
            ..TdmpcConfig::default()
        }
    }

    /// 随机权重下验证编码、规划与输出形状；不需要 checkpoint。
    #[test]
    fn planning_returns_finite_actions() {
        let device = Device::flex();
        let cfg = tiny_config();
        cfg.validate().expect("config");
        let model = nets::TdmpcNet::init(&cfg, &device);
        let latent = model.latent(
            Some(Tensor::zeros([1, 3, 64, 64], &device)),
            Tensor::zeros([1, 2], &device),
        );
        assert_eq!(latent.dims(), [1, cfg.latent_dim]);
        let planned = planner::plan(&model, latent, &cfg, None, &device);
        assert_eq!(planned.actions.dims(), [cfg.horizon, 2]);
        assert_eq!(planned.mean.dims(), [cfg.horizon, 2]);
        let values: Vec<f32> = planned.actions.into_data().iter::<f32>().collect();
        assert!(values.iter().all(|value| value.is_finite()));
    }
}
