//! 从部署 profile 装载模型与 processor，并在启动时绑定执行合约。

use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use burn::prelude::Device;

use crate::{
    config::{ModelDType, ServerConfig},
    inference::PolicyRunner,
    policy::{self, Policy, PolicyKind, zero::ZeroActionPolicy},
    processor::{Batch, DType, Data, Field, Layout, Pipeline, Schema},
    protocol::Capabilities,
};

/// 一个策略的装载结果：模型、两条 pipeline、设备与两个 horizon。
struct Loaded {
    policy: Box<dyn Policy>,
    pre: Pipeline,
    post: Pipeline,
    device: Device,
    prediction: u64,
    execution: u64,
}

/// 在服务启动时绑定策略、pipeline 与执行合约。
pub fn build(cfg: &ServerConfig) -> Result<(Arc<PolicyRunner>, Capabilities)> {
    let Loaded {
        policy,
        pre,
        post,
        device,
        prediction,
        execution: default_steps,
    } = load(cfg)?;
    let execution = cfg.execution.n_action_steps.unwrap_or(default_steps);
    ensure!(
        execution > 0 && execution <= prediction,
        "execution.n_action_steps must be in 1..={prediction}"
    );
    let declared = input_schema(cfg)?;
    for (name, field) in &declared {
        ensure!(
            pre.input_schema().get(name) == Some(field),
            "deployment input differs from pipeline: {name}"
        );
    }
    ensure!(
        pre.input_schema()
            .iter()
            .all(|(name, field)| field.optional || declared.contains_key(name)),
        "pipeline requires an undeclared deployment input"
    );
    let dim = usize::try_from(cfg.action_feature.shape[0])?;
    let caps = cfg.capabilities(prediction, execution);
    let runner = Arc::new(PolicyRunner::new(
        policy,
        (pre, post),
        device,
        usize::try_from(prediction)?,
        usize::try_from(execution)?,
        dim,
    )?);
    let started = std::time::Instant::now();
    for _ in 0..cfg.execution.warmup_calls {
        runner.predict(zero_observation(cfg)?)?;
    }
    tracing::info!(elapsed = ?started.elapsed(), "pipeline warmup complete");
    // 预热会写入有状态策略的观测历史，必须清空后才接受真实观测。
    runner.reset();
    Ok((runner, caps))
}

/// 按策略类型选择加载入口。每种策略负责自己的权重键、processor 与 horizon；
/// 公共部分只有 `PolicyRunner` 的组装。
fn load(cfg: &ServerConfig) -> Result<Loaded> {
    let path = &cfg.model.repo_or_path;
    let mut device = cfg.model.device.clone();
    configure_dtype(&mut device, cfg.model.dtype)?;
    match cfg.model.policy {
        PolicyKind::Zero => {
            let prediction = cfg
                .execution
                .prediction_steps
                .ok_or_else(|| anyhow::anyhow!("zero requires execution.prediction_steps"))?;
            let steps = usize::try_from(prediction)?;
            let dim = usize::try_from(cfg.action_feature.shape[0])?;
            ensure!(
                steps > 0
                    && steps
                        .checked_mul(dim)
                        .and_then(|n| n.checked_mul(4))
                        .is_some(),
                "action size exceeds capacity"
            );
            let device = Device::flex();
            let output = Schema::from([(
                "action".into(),
                Field {
                    shape: vec![Some(1), Some(steps), Some(dim)],
                    dtype: DType::F32,
                    layout: Layout::Flat,
                    optional: false,
                },
            )]);
            Ok(Loaded {
                policy: Box::new(ZeroActionPolicy {
                    steps,
                    dim,
                    device: device.clone(),
                }),
                pre: Pipeline::new(input_schema(cfg)?, vec![])?,
                post: Pipeline::new(output, vec![])?,
                device,
                prediction,
                execution: prediction,
            })
        }
        PolicyKind::Act => {
            policy::act::validate_contract(&cfg.features, &cfg.action_feature)?;
            let device = device.clone();
            let (policy, pre, post, unused) = policy::act::ActPolicyConfig::builder()
                .path(path)
                .build()
                .import_configured(&device)?;
            trace_unused(&unused);
            let (prediction, execution) = policy.horizon();
            Ok(Loaded {
                policy: Box::new(policy),
                pre,
                post,
                device,
                prediction,
                execution,
            })
        }
        PolicyKind::Smolvla => {
            let device = device.clone();
            let (policy, pre, post, unused) = policy::smolvla::SmolVlaPolicyConfig::new()
                .path(path)
                .build()
                .import_configured(&cfg.features, &cfg.action_feature, &device)?;
            trace_unused(&unused);
            let (prediction, execution) = policy.horizon();
            let device = policy.device();
            Ok(Loaded {
                policy: Box::new(policy),
                pre,
                post,
                device,
                prediction,
                execution,
            })
        }
        PolicyKind::Tdmpc => {
            let (policy, pre, post, unused) = policy::tdmpc::TdmpcPolicyConfig::new()
                .path(path)
                .device(device.clone())
                .build()
                .import_configured(&cfg.features, &cfg.action_feature)?;
            trace_unused(&unused);
            let (prediction, execution) = policy.horizon();
            let device = policy.device();
            Ok(Loaded {
                policy: Box::new(policy),
                pre,
                post,
                device,
                prediction,
                execution,
            })
        }
        PolicyKind::Pi0 => {
            let (policy, pre, post, unused) = policy::pi0::Pi0PolicyConfig::new()
                .path(path)
                .device(device.clone())
                .build()
                .import_configured(&cfg.features, &cfg.action_feature)?;
            trace_unused(&unused);
            let (prediction, execution) = policy.horizon();
            let device = policy.device();
            Ok(Loaded {
                policy: Box::new(policy),
                pre,
                post,
                device,
                prediction,
                execution,
            })
        }
        PolicyKind::Pi0Fast => {
            let (policy, pre, post, unused) = policy::pi0::fast::Pi0FastPolicyConfig::new()
                .path(path)
                .device(device.clone())
                .build()
                .import_configured(&cfg.features, &cfg.action_feature)?;
            trace_unused(&unused);
            let (prediction, execution) = policy.horizon();
            let device = policy.device();
            Ok(Loaded {
                policy: Box::new(policy),
                pre,
                post,
                device,
                prediction,
                execution,
            })
        }
        PolicyKind::Pi05 => {
            let (policy, pre, post, unused) = policy::pi05::Pi05PolicyConfig::new()
                .path(path)
                .device(device.clone())
                .build()
                .import_configured(&cfg.features, &cfg.action_feature)?;
            trace_unused(&unused);
            let (prediction, execution) = policy.horizon();
            let device = policy.device();
            Ok(Loaded {
                policy: Box::new(policy),
                pre,
                post,
                device,
                prediction,
                execution,
            })
        }
        PolicyKind::VlaJepa => {
            let (policy, pre, post, unused) = policy::vla_jepa::VlaJepaPolicyConfig::new()
                .path(path)
                .device(device.clone())
                .build()
                .import_configured(&cfg.features, &cfg.action_feature)?;
            trace_unused(&unused);
            let (prediction, execution) = policy.horizon();
            let device = policy.device();
            Ok(Loaded {
                policy: Box::new(policy),
                pre,
                post,
                device,
                prediction,
                execution,
            })
        }
        PolicyKind::Xvla => {
            let (policy, pre, post, unused) = policy::xvla::XvlaPolicyConfig::new()
                .path(path)
                .device(device.clone())
                .build()
                .import_configured(&cfg.features, &cfg.action_feature)?;
            trace_unused(&unused);
            let (prediction, execution) = policy.horizon();
            let device = policy.device();
            Ok(Loaded {
                policy: Box::new(policy),
                pre,
                post,
                device,
                prediction,
                execution,
            })
        }
        PolicyKind::Vqbet => {
            // 先校验 processor 布局：旧 checkpoint 在这里失败，不必先花时间加载权重。
            let (pre, post) =
                policy::vqbet::import_pipelines(path, &cfg.features, &cfg.action_feature)?;
            let device = device.clone();
            let (policy, unused) = policy::vqbet::VqbetPolicy::import_lerobot(path, &device)?;
            trace_unused(&unused);
            let (prediction, execution) = policy.horizon();
            let device = policy.device();
            Ok(Loaded {
                policy: Box::new(policy),
                pre,
                post,
                device,
                prediction,
                execution,
            })
        }
        PolicyKind::Diffusion => {
            let (pre, post) =
                policy::diffusion::import_pipelines(path, &cfg.features, &cfg.action_feature)?;
            let device = device.clone();
            let (policy, unused) =
                policy::diffusion::DiffusionPolicy::import_lerobot(path, &device)?;
            trace_unused(&unused);
            let (prediction, execution) = policy.horizon();
            let device = policy.device();
            Ok(Loaded {
                policy: Box::new(policy),
                pre,
                post,
                device,
                prediction,
                execution,
            })
        }
        PolicyKind::Cosmos3Edge => {
            let (policy, pre, post, unused) = policy::cosmos3::Cosmos3PolicyConfig::new()
                .path(path)
                .device(device.clone())
                .build()
                .import_configured(&cfg.features, &cfg.action_feature)?;
            trace_unused(&unused);
            let (prediction, execution) = policy.horizon();
            let device = policy.device();
            Ok(Loaded {
                policy: Box::new(policy),
                pre,
                post,
                device,
                prediction,
                execution,
            })
        }
    }
}

/// 在创建任何 tensor 之前设置设备默认浮点 dtype。Burn 的默认值只能初始化一次。
fn configure_dtype(device: &mut Device, dtype: ModelDType) -> Result<()> {
    let target = dtype.to_burn();
    if policy::model_dtype(device) == target {
        return Ok(());
    }
    device
        .configure(burn::tensor::DeviceConfig::default().float_dtype(target))
        .with_context(|| format!("configuring {dtype} device"))
}

fn trace_unused(unused: &[String]) {
    if !unused.is_empty() {
        tracing::debug!(
            count = unused.len(),
            "checkpoint parameters unused by inference"
        );
    }
}

fn input_schema(cfg: &ServerConfig) -> Result<Schema> {
    cfg.features
        .iter()
        .map(|feature| {
            let dtype = match feature.dtype.as_str() {
                "uint8" => DType::U8,
                "float32" => DType::F32,
                other => anyhow::bail!("pipeline does not support input dtype {other}"),
            };
            Ok((
                feature.name.clone(),
                Field {
                    shape: feature
                        .shape
                        .iter()
                        .map(|&n| usize::try_from(n).map(Some))
                        .collect::<Result<_, _>>()?,
                    dtype,
                    layout: if feature.kind == "rgb" {
                        Layout::Hwc
                    } else {
                        Layout::Flat
                    },
                    optional: false,
                },
            ))
        })
        .collect()
}

fn zero_observation(cfg: &ServerConfig) -> Result<Batch> {
    let mut batch = Batch {
        tasks: vec!["warmup".into()],
        ..Batch::default()
    };
    for feature in &cfg.features {
        let shape: Vec<usize> = feature
            .shape
            .iter()
            .map(|&n| usize::try_from(n))
            .collect::<Result<_, _>>()?;
        let count = shape
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d))
            .ok_or_else(|| anyhow::anyhow!("warmup input size exceeds capacity"))?;
        let value = match feature.dtype.as_str() {
            "uint8" => Data::u8(vec![0; count], shape),
            "float32" => Data::f32(vec![0.; count], shape),
            other => anyhow::bail!("pipeline does not support input dtype {other}"),
        };
        batch.values.insert(feature.name.clone(), value);
    }
    Ok(batch)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_produces_advertised_zero_actions() {
        let cfg = ServerConfig::load(std::path::Path::new("examples/so101.toml")).unwrap();
        let (runner, caps) = build(&cfg).unwrap();
        let chunk = runner.predict(zero_observation(&cfg).unwrap()).unwrap();
        assert_eq!(chunk.steps as u64, caps.execution_steps);
        assert_eq!(
            chunk.values.len() as u64,
            caps.execution_steps * caps.action_feature.shape[0]
        );
        assert!(chunk.values.iter().all(|&v| v == 0.));
    }

    #[test]
    fn model_serving_reports_unreadable_checkpoint() {
        let cfg = ServerConfig::load(std::path::Path::new("examples/aloha_sim.toml")).unwrap();
        let Err(error) = build(&cfg) else {
            panic!("missing checkpoint accepted")
        };
        assert!(error.to_string().contains("ACT statistics"), "{error}");
    }

    #[test]
    fn zero_rejects_overflowing_action_size_at_startup() {
        let mut cfg = ServerConfig::load(std::path::Path::new("examples/so101.toml")).unwrap();
        cfg.execution.prediction_steps = Some(u64::MAX);
        let Err(error) = build(&cfg) else {
            panic!("overflow accepted")
        };
        assert!(error.to_string().contains("capacity"));
    }
}
