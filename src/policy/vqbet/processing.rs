//! 将 VQ-BeT 的 LeRobot processor 导入通用 pipeline。

use std::collections::{BTreeMap, HashMap};
use std::path::{Component, Path};

use anyhow::{Context, Result, ensure};
use safetensors::{Dtype, SafeTensors};
use serde::Deserialize;
use serde_json::Value;

use super::config::{VqbetConfig, VqbetFeature};
use crate::contract::FeatureSpec;
use crate::processor::{DType, Field, Layout, Pipeline, Schema, Step};

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ImportedPipeline {
    #[serde(rename = "name")]
    _name: String,
    steps: Vec<ImportedStep>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ImportedStep {
    registry_name: String,
    config: Value,
    state_file: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct NormalizerConfig {
    #[serde(default = "default_eps")]
    eps: f32,
    features: HashMap<String, VqbetFeature>,
    norm_map: HashMap<String, String>,
}

fn default_eps() -> f32 {
    1e-8
}

#[derive(Clone, Debug)]
enum Normalization {
    Identity,
    MeanStd {
        mean: Vec<f32>,
        std: Vec<f32>,
        eps: f32,
    },
    Range {
        low: Vec<f32>,
        span: Vec<f32>,
    },
}

impl Normalization {
    fn steps(&self, key: &str, axis: usize, inverse: bool) -> Vec<Step> {
        let affine = |offset, scale| Step::Affine {
            key: key.into(),
            offset,
            scale,
            axis,
        };
        let linear = |offset, scale| Step::Linear {
            key: key.into(),
            offset,
            scale,
            axis,
        };
        match self {
            Self::Identity => Vec::new(),
            Self::MeanStd { mean, std, eps } if !inverse => {
                vec![affine(mean.clone(), std.iter().map(|v| v + eps).collect())]
            }
            Self::MeanStd { mean, std, .. } => vec![linear(mean.clone(), std.clone())],
            Self::Range { low, span } if !inverse => vec![
                affine(low.clone(), span.clone()),
                linear(vec![-1.0], vec![2.0]),
            ],
            Self::Range { low, span } => vec![
                linear(vec![1.0], vec![1.0]),
                affine(vec![0.0], vec![2.0]),
                linear(low.clone(), span.clone()),
            ],
        }
    }
}

/// 前置：state 归一化与图像 HWC→CHW；后置：动作反归一化。
pub(super) fn import_pipelines(
    dir: &Path,
    cfg: &VqbetConfig,
    features: &[FeatureSpec],
    action: &FeatureSpec,
) -> Result<(Pipeline, Pipeline)> {
    validate_contract(cfg, features, action)?;
    let pre = load_pipeline(
        &dir.join("policy_preprocessor.json"),
        &[
            "rename_observations_processor",
            "to_batch_processor",
            "device_processor",
            "normalizer_processor",
        ],
    )?;
    let post = load_pipeline(
        &dir.join("policy_postprocessor.json"),
        &["unnormalizer_processor", "device_processor"],
    )?;
    validate_device(&pre.steps[2], "device_processor")?;
    validate_device(&post.steps[1], "device_processor")?;
    ensure!(
        pre.steps[1]
            .config
            .as_object()
            .is_some_and(|map| map.is_empty()),
        "unsupported to_batch_processor options"
    );
    let pre_norms = load_normalizers(dir, &pre.steps[3], cfg, false)?;
    let post_norms = load_normalizers(dir, &post.steps[0], cfg, true)?;

    let (camera, image) = cfg
        .image_feature()
        .ok_or_else(|| anyhow::anyhow!("VQ-BeT requires one camera"))?;
    let mut schema = Schema::new();
    schema.insert(
        "observation.state".into(),
        Field {
            shape: vec![Some(cfg.state_dim())],
            dtype: DType::F32,
            layout: Layout::Flat,
            optional: false,
        },
    );
    schema.insert(
        camera.into(),
        Field {
            shape: vec![Some(image.shape[1]), Some(image.shape[2]), Some(3)],
            dtype: DType::U8,
            layout: Layout::Hwc,
            optional: false,
        },
    );
    schema.insert(
        "action".into(),
        Field {
            shape: vec![Some(cfg.action_chunk_size), Some(cfg.action_dim())],
            dtype: DType::F32,
            layout: Layout::Flat,
            optional: true,
        },
    );
    let mut steps = vec![Step::Batch, Step::Rgb { key: camera.into() }];
    steps.extend(
        pre_norms
            .get("observation.state")
            .context("missing state normalizer")?
            .steps("observation.state", 1, false),
    );
    steps.push(Step::Device);

    let output_schema = BTreeMap::from([(
        "action".into(),
        Field {
            shape: vec![None, Some(cfg.action_chunk_size), Some(cfg.action_dim())],
            dtype: DType::F32,
            layout: Layout::Flat,
            optional: false,
        },
    )]);
    let mut output_steps = Vec::new();
    output_steps.extend(
        post_norms
            .get("action")
            .context("missing action unnormalizer")?
            .steps("action", 2, true),
    );
    Ok((
        Pipeline::new(schema, steps)?,
        Pipeline::new(output_schema, output_steps)?,
    ))
}

/// 部署合约的特征名、形状与 dtype 必须与 checkpoint 配置一致。
pub(super) fn validate_contract(
    cfg: &VqbetConfig,
    features: &[FeatureSpec],
    action: &FeatureSpec,
) -> Result<()> {
    let (camera, image) = cfg
        .image_feature()
        .ok_or_else(|| anyhow::anyhow!("VQ-BeT requires one camera"))?;
    ensure!(
        features
            .iter()
            .any(|feature| feature.name == "observation.state"
                && feature.shape == [cfg.state_dim() as u64]
                && feature.dtype == "float32"),
        "VQ-BeT deployment state differs from checkpoint"
    );
    ensure!(
        features.iter().any(|feature| feature.name == camera
            && feature.shape == [image.shape[1] as u64, image.shape[2] as u64, 3]
            && feature.dtype == "uint8"),
        "VQ-BeT deployment camera differs from checkpoint"
    );
    ensure!(
        action.name == "action"
            && action.shape == [cfg.action_dim() as u64]
            && action.dtype == "float32",
        "VQ-BeT deployment action differs from checkpoint"
    );
    Ok(())
}

fn load_pipeline(path: &Path, expected: &[&str]) -> Result<ImportedPipeline> {
    let bytes =
        std::fs::read(path).with_context(|| format!("reading processor {}", path.display()))?;
    let pipeline: ImportedPipeline = serde_json::from_slice(&bytes)
        .with_context(|| format!("parsing processor {}", path.display()))?;
    let names: Vec<_> = pipeline
        .steps
        .iter()
        .map(|step| step.registry_name.as_str())
        .collect();
    ensure!(
        names == expected,
        "unsupported processor steps in {}: {names:?}; expected {expected:?}",
        path.display()
    );
    Ok(pipeline)
}

fn validate_device(step: &ImportedStep, name: &str) -> Result<()> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct DeviceConfig {
        device: Option<String>,
        float_dtype: Option<String>,
    }
    let config: DeviceConfig =
        serde_json::from_value(step.config.clone()).context("parsing device_processor")?;
    ensure!(
        config
            .float_dtype
            .as_deref()
            .is_none_or(|value| matches!(value, "float32" | "torch.float32")),
        "unsupported {name} float_dtype={:?}",
        config.float_dtype
    );
    ensure!(
        config.device.as_deref().is_none_or(|value| {
            value == "cpu" || value == "cuda" || value == "mps" || value.starts_with("cuda:")
        }),
        "unsupported {name} device={:?}",
        config.device
    );
    Ok(())
}

fn load_normalizers(
    dir: &Path,
    step: &ImportedStep,
    cfg: &VqbetConfig,
    inverse: bool,
) -> Result<HashMap<String, Normalization>> {
    let config: NormalizerConfig = serde_json::from_value(step.config.clone())
        .with_context(|| format!("parsing {} config", step.registry_name))?;
    ensure!(
        config.eps.is_finite() && config.eps > 0.0,
        "normalizer eps must be finite and positive"
    );
    let expected: HashMap<String, VqbetFeature> = if inverse {
        cfg.output_features.clone().into_iter().collect()
    } else {
        cfg.input_features
            .iter()
            .chain(cfg.output_features.iter())
            .map(|(name, feature)| (name.clone(), feature.clone()))
            .collect()
    };
    ensure!(
        config.features.len() == expected.len()
            && config.features.iter().all(|(name, feature)| {
                expected.get(name).is_some_and(|wanted| {
                    wanted.kind == feature.kind && wanted.shape == feature.shape
                })
            }),
        "{} features disagree with config.json",
        step.registry_name
    );
    let stats = match &step.state_file {
        Some(file) => {
            let mut parts = Path::new(file).components();
            ensure!(
                matches!(parts.next(), Some(Component::Normal(_))) && parts.next().is_none(),
                "state_file must be a local filename: {file}"
            );
            Some(
                std::fs::read(dir.join(file))
                    .with_context(|| format!("reading normalizer stats {file}"))?,
            )
        }
        None => None,
    };
    let tensors = stats
        .as_deref()
        .map(SafeTensors::deserialize)
        .transpose()
        .context("parsing normalizer safetensors")?;
    let mut normalizers = HashMap::new();
    for (name, feature) in &config.features {
        let mode = config
            .norm_map
            .get(&feature.kind)
            .map_or("IDENTITY", String::as_str);
        let read = |stat: &str| -> Result<Vec<f32>> {
            let key = format!("{name}.{stat}");
            let tensor = tensors
                .as_ref()
                .with_context(|| format!("normalization requires {key}"))?
                .tensor(&key)
                .with_context(|| format!("missing normalization statistic {key}"))?;
            ensure!(
                tensor.dtype() == Dtype::F32 && tensor.shape() == feature.shape,
                "normalization statistic {key} must be F32 with shape {:?}",
                feature.shape
            );
            let values: Vec<f32> = tensor
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|bytes| f32::from_le_bytes(*bytes))
                .collect();
            ensure!(
                values.iter().all(|value| value.is_finite()),
                "non-finite normalization statistic {key}"
            );
            Ok(values)
        };
        let normalization = match mode {
            "IDENTITY" => Normalization::Identity,
            "MEAN_STD" => Normalization::MeanStd {
                mean: read("mean")?,
                std: read("std")?,
                eps: config.eps,
            },
            "MIN_MAX" => {
                let low = read("min")?;
                let high = read("max")?;
                Normalization::Range {
                    low: low.clone(),
                    span: low
                        .iter()
                        .zip(&high)
                        .map(
                            |(low, high)| {
                                if high > low { high - low } else { config.eps }
                            },
                        )
                        .collect(),
                }
            }
            other => anyhow::bail!("unsupported normalization mode {other:?} for {name}"),
        };
        normalizers.insert(name.clone(), normalization);
    }
    Ok(normalizers)
}
