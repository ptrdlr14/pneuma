//! 将 VLA-JEPA checkpoint 的 processor 严格导入通用 pipeline。

use std::{
    collections::HashMap,
    path::{Component, Path},
};

use anyhow::{Context, Result, bail, ensure};
use safetensors::{Dtype as SafeDType, SafeTensors};
use serde::Deserialize;
use serde_json::Value;

use crate::contract::FeatureSpec;
use crate::processor::{DType, Field, Layout, Pipeline, Schema, Step};

use super::config::VlaJepaConfig;
use crate::policy::pi0::config::PolicyFeature;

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
    features: HashMap<String, PolicyFeature>,
    norm_map: HashMap<String, String>,
}

fn default_eps() -> f32 {
    1e-8
}

#[derive(Clone, Debug)]
enum Normalization {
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
            Self::MeanStd { mean, std, eps } if !inverse => vec![affine(
                mean.clone(),
                std.iter().map(|value| value + eps).collect(),
            )],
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

    fn width(&self) -> usize {
        match self {
            Self::MeanStd { mean, .. } => mean.len(),
            Self::Range { low, .. } => low.len(),
        }
    }
}

pub(super) fn import_pipelines(
    dir: &Path,
    cfg: &VlaJepaConfig,
) -> Result<(Pipeline, Pipeline, usize)> {
    let pre = load_pipeline(
        &dir.join("policy_preprocessor.json"),
        &[
            "rename_observations_processor",
            "to_batch_processor",
            "device_processor",
            "normalizer_processor",
        ],
        &[],
    )?;
    let post = load_pipeline(
        &dir.join("policy_postprocessor.json"),
        &[
            "vla_jepa_clip_actions",
            "vla_jepa_pre_snap_gripper",
            "unnormalizer_processor",
            "vla_jepa_binarize_gripper",
            "device_processor",
        ],
        &[],
    )?;
    validate_steps(&pre, &post, cfg)?;
    let pre_norms = load_normalizers(dir, find_step(&pre, "normalizer_processor")?, cfg)?;
    let post_norms = load_normalizers(dir, find_step(&post, "unnormalizer_processor")?, cfg)?;
    let state_dim = pre_norms
        .get("observation.state")
        .context("vla_jepa requires observation.state normalization")?
        .width();

    let mut schema = Schema::new();
    schema.insert(
        "observation.state".into(),
        Field {
            shape: vec![Some(state_dim)],
            dtype: DType::F32,
            layout: Layout::Flat,
            optional: false,
        },
    );
    let mut steps = vec![Step::Batch];
    for (name, feature) in cfg.image_features() {
        let [_, height, width] = feature.shape.as_slice() else {
            bail!("invalid checkpoint image shape for {name}");
        };
        schema.insert(
            name.into(),
            Field {
                shape: vec![Some(*height), Some(*width), Some(3)],
                dtype: DType::U8,
                layout: Layout::Hwc,
                optional: false,
            },
        );
        steps.push(Step::Rgb { key: name.into() });
    }
    schema.insert(
        "action".into(),
        Field {
            shape: vec![Some(cfg.chunk_size), Some(cfg.action_dim())],
            dtype: DType::F32,
            layout: Layout::Flat,
            optional: true,
        },
    );
    steps.extend(
        pre_norms
            .get("observation.state")
            .expect("state normalization present")
            .steps("observation.state", 1, false),
    );
    steps.extend(
        pre_norms
            .get("action")
            .map(|norm| norm.steps("action", 2, false))
            .unwrap_or_default(),
    );
    steps.push(Step::Device);
    let input = Pipeline::new(schema, steps)?;
    let output_schema = std::collections::BTreeMap::from([(
        "action".into(),
        Field {
            shape: vec![Some(1), Some(cfg.n_action_steps), Some(cfg.action_dim())],
            dtype: DType::F32,
            layout: Layout::Flat,
            optional: false,
        },
    )]);
    let mut output_steps = post_norms
        .get("action")
        .context("vla_jepa requires action unnormalization")?
        .steps("action", 2, true);
    if cfg.binarize_gripper_action {
        output_steps.push(Step::GripperBinarize {
            key: "action".into(),
            dim: cfg.gripper_dim,
            threshold: cfg.gripper_threshold,
        });
    }
    let output = Pipeline::new(output_schema, output_steps)?;
    Ok((input, output, state_dim))
}

/// 部署特征必须与 checkpoint 的相机名、分辨率与维度一致。
pub(super) fn validate_contract(
    cfg: &VlaJepaConfig,
    features: &[FeatureSpec],
    action: &FeatureSpec,
    state_dim: usize,
) -> Result<()> {
    let declared: Vec<_> = cfg.image_features().collect();
    ensure!(
        features.len() == declared.len() + 1,
        "vla_jepa feature count disagrees with checkpoint"
    );
    for (name, expected) in declared {
        let mut matches = features.iter().filter(|feature| &feature.name == name);
        let feature = matches
            .next()
            .with_context(|| format!("missing vla_jepa feature {name}"))?;
        ensure!(
            matches.next().is_none(),
            "duplicate vla_jepa feature {name}"
        );
        let [_, height, width] = expected.shape.as_slice() else {
            bail!("invalid checkpoint image shape for {name}");
        };
        ensure!(
            feature.kind == "rgb"
                && feature.dtype == "uint8"
                && feature.shape == [*height as u64, *width as u64, 3],
            "vla_jepa requires {name} uint8 HWC [{height},{width},3]"
        );
    }
    let state = features
        .iter()
        .find(|feature| feature.kind == "tensor" && feature.name == "observation.state")
        .context("vla_jepa requires observation.state")?;
    ensure!(
        state.dtype == "float32" && state.shape == [state_dim as u64],
        "vla_jepa requires observation.state float32 [{state_dim}]"
    );
    ensure!(
        action.name == "action"
            && action.kind == "tensor"
            && action.dtype == "float32"
            && action.shape == [cfg.action_dim() as u64],
        "vla_jepa action contract disagrees with checkpoint dimension {}",
        cfg.action_dim()
    );
    Ok(())
}

fn find_step<'a>(pipeline: &'a ImportedPipeline, name: &str) -> Result<&'a ImportedStep> {
    pipeline
        .steps
        .iter()
        .find(|step| step.registry_name == name)
        .with_context(|| format!("missing processor step {name}"))
}

fn load_pipeline(path: &Path, expected: &[&str], optional: &[&str]) -> Result<ImportedPipeline> {
    let bytes =
        std::fs::read(path).with_context(|| format!("reading processor {}", path.display()))?;
    let pipeline: ImportedPipeline = serde_json::from_slice(&bytes)
        .with_context(|| format!("parsing processor {}", path.display()))?;
    let names: Vec<_> = pipeline
        .steps
        .iter()
        .map(|step| step.registry_name.as_str())
        .filter(|name| !optional.contains(name))
        .collect();
    ensure!(
        names == expected,
        "unsupported processor steps in {}: {names:?}; expected {expected:?}",
        path.display()
    );
    for step in &pipeline.steps {
        ensure!(
            step.config.is_object(),
            "{} config must be an object",
            step.registry_name
        );
        ensure!(
            step.state_file.is_none()
                || matches!(
                    step.registry_name.as_str(),
                    "normalizer_processor" | "unnormalizer_processor"
                ),
            "unexpected state_file for {}",
            step.registry_name
        );
    }
    Ok(pipeline)
}

fn validate_steps(
    pre: &ImportedPipeline,
    post: &ImportedPipeline,
    cfg: &VlaJepaConfig,
) -> Result<()> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct RenameConfig {
        rename_map: HashMap<String, String>,
    }
    let rename: RenameConfig =
        serde_json::from_value(pre.steps[0].config.clone()).context("parsing rename processor")?;
    ensure!(
        rename.rename_map.is_empty(),
        "vla_jepa does not support observation renaming"
    );
    ensure!(
        pre.steps[1]
            .config
            .as_object()
            .is_some_and(|map| map.is_empty()),
        "unsupported to_batch options"
    );
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct DeviceConfig {
        device: Option<String>,
        float_dtype: Option<String>,
    }
    for step in pre.steps.iter().chain(&post.steps) {
        if step.registry_name != "device_processor" {
            continue;
        }
        let config: DeviceConfig =
            serde_json::from_value(step.config.clone()).context("parsing device_processor")?;
        ensure!(
            config
                .float_dtype
                .as_deref()
                .is_none_or(|s| matches!(s, "float32" | "torch.float32")),
            "unsupported processor float_dtype={:?}",
            config.float_dtype
        );
        ensure!(
            config
                .device
                .as_deref()
                .is_none_or(|s| s == "cpu" || s == "cuda" || s == "mps" || s.starts_with("cuda:")),
            "unsupported processor device={:?}",
            config.device
        );
    }
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct GripperConfig {
        #[serde(default = "default_gripper_dim")]
        gripper_dim: usize,
        #[serde(default = "default_gripper_threshold")]
        threshold: f32,
    }
    fn default_gripper_dim() -> usize {
        6
    }
    fn default_gripper_threshold() -> f32 {
        0.5
    }
    for name in [
        "vla_jepa_clip_actions",
        "vla_jepa_pre_snap_gripper",
        "vla_jepa_binarize_gripper",
    ] {
        let step = find_step(post, name)?;
        let map = step
            .config
            .as_object()
            .context("processor config must be an object")?;
        if name == "vla_jepa_clip_actions" {
            ensure!(map.is_empty(), "unsupported clip options");
            ensure!(
                cfg.clip_normalized_actions,
                "checkpoint clips normalized actions but config disables it"
            );
            continue;
        }
        let config: GripperConfig =
            serde_json::from_value(step.config.clone()).context("parsing gripper processor")?;
        ensure!(
            config.gripper_dim == cfg.gripper_dim
                && (config.threshold - cfg.gripper_threshold).abs() <= f32::EPSILON,
            "gripper processor disagrees with config.json"
        );
        ensure!(
            if name == "vla_jepa_pre_snap_gripper" {
                cfg.pre_snap_gripper_action
            } else {
                cfg.binarize_gripper_action
            },
            "checkpoint enables {name} but config.json disables it"
        );
    }
    Ok(())
}

fn load_normalizers(
    dir: &Path,
    step: &ImportedStep,
    cfg: &VlaJepaConfig,
) -> Result<HashMap<String, Normalization>> {
    let config: NormalizerConfig = serde_json::from_value(step.config.clone())
        .with_context(|| format!("parsing {} config", step.registry_name))?;
    ensure!(
        config.eps.is_finite() && config.eps > 0.0,
        "normalizer eps must be finite and positive"
    );
    // 官方 pre/post normalizer 都声明完整的特征表；非目标类型由 norm_map 归为 IDENTITY。
    let expected: HashMap<String, PolicyFeature> = cfg
        .input_features
        .iter()
        .chain(cfg.output_features.iter())
        .cloned()
        .collect();
    ensure!(
        config.features == expected,
        "{} features disagree with config.json: checkpoint declares {:?}",
        step.registry_name,
        config.features.keys().collect::<Vec<_>>()
    );
    let file = step
        .state_file
        .as_ref()
        .with_context(|| format!("{} requires a state_file", step.registry_name))?;
    let relative = Path::new(file);
    ensure!(
        matches!(relative.components().next(), Some(Component::Normal(_)))
            && relative.components().count() == 1,
        "state_file must be a local filename: {file}"
    );
    let bytes = std::fs::read(dir.join(relative))
        .with_context(|| format!("reading normalizer stats {file}"))?;
    let tensors = SafeTensors::deserialize(&bytes).context("parsing normalizer safetensors")?;
    let mut normalizers = HashMap::new();
    for (name, feature) in &config.features {
        let mode = config
            .norm_map
            .get(&feature.feature_type)
            .map_or("IDENTITY", String::as_str);
        if mode == "IDENTITY" {
            continue;
        }
        ensure!(
            feature.feature_type == "STATE" || feature.feature_type == "ACTION",
            "normalization of {name} ({}) is not supported",
            feature.feature_type
        );
        let read = |stat: &str| -> Result<(Vec<f32>, Vec<usize>)> {
            let key = format!("{name}.{stat}");
            let tensor = tensors
                .tensor(&key)
                .with_context(|| format!("missing normalization statistic {key}"))?;
            ensure!(
                tensor.dtype() == SafeDType::F32,
                "normalization statistic {key} must be F32"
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
                "non-finite statistic {key}"
            );
            Ok((values, tensor.shape().to_vec()))
        };
        let norm = match mode {
            "MEAN_STD" => {
                let (mean, shape) = read("mean")?;
                let (std, std_shape) = read("std")?;
                ensure!(
                    shape == std_shape,
                    "mean and std shapes disagree for {name}"
                );
                ensure!(
                    shape == feature.shape,
                    "normalization statistic {name} shape {shape:?} != {:?}",
                    feature.shape
                );
                ensure!(
                    std.iter().all(|&value| value >= 0.0),
                    "negative std for {name}"
                );
                Normalization::MeanStd {
                    mean,
                    std,
                    eps: config.eps,
                }
            }
            "MIN_MAX" => {
                let (low, low_shape) = read("min")?;
                let (high, high_shape) = read("max")?;
                ensure!(low_shape == high_shape, "range shapes disagree for {name}");
                ensure!(
                    low_shape == feature.shape,
                    "normalization statistic {name} shape {low_shape:?} != {:?}",
                    feature.shape
                );
                let span: Vec<f32> = high
                    .iter()
                    .zip(&low)
                    .map(|(&hi, &lo)| if hi > lo { hi - lo } else { config.eps })
                    .collect();
                Normalization::Range { low, span }
            }
            other => bail!("unsupported normalization mode {other} for {name}"),
        };
        normalizers.insert(name.clone(), norm);
    }
    Ok(normalizers)
}
