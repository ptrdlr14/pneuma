//! 从部署 profile 装载模型与 processor，并在启动时绑定执行合约。

use std::sync::Arc;

use anyhow::{Result, ensure};
use burn::prelude::Device;

use crate::{
    config::ServerConfig,
    inference::PolicyRunner,
    policy::{PolicyKind, zero::ZeroActionPolicy},
    processor::{Batch, DType, Data, Field, Layout, Pipeline, Schema},
    protocol::Capabilities,
};

/// 在服务启动时绑定策略、pipeline 与执行合约。
///
/// 当前分支只保留 zero 冒烟路径。模型策略正在改为直接加载 LeRobot checkpoint。
pub fn build(cfg: &ServerConfig) -> Result<(Arc<PolicyRunner>, Capabilities)> {
    ensure!(
        matches!(cfg.model.policy, PolicyKind::Zero),
        "model serving is not implemented on this branch; loading LeRobot checkpoints is being rebuilt"
    );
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
    let policy = Box::new(ZeroActionPolicy {
        steps,
        dim,
        device: device.clone(),
    });
    let pre = Pipeline::new(input_schema(cfg)?, vec![])?;
    let post = Pipeline::new(output, vec![])?;
    let default_steps = prediction;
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
    Ok((runner, caps))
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
    fn model_serving_is_explicitly_unavailable_on_this_branch() {
        let cfg = ServerConfig::load(std::path::Path::new("examples/aloha_sim.toml")).unwrap();
        let Err(error) = build(&cfg) else {
            panic!("model policy accepted before LeRobot loader landed")
        };
        assert!(error.to_string().contains("not implemented"), "{error}");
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
