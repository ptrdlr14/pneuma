//! 将 X-VLA checkpoint 的 processor 严格导入通用 pipeline。

use std::{
    collections::{BTreeMap, HashMap},
    path::Path,
};

use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use serde_json::Value;

use crate::contract::FeatureSpec;
use crate::processor::{DType, Field, Layout, Pipeline, Schema, Step};

use super::config::{ACTION_DIM, XvlaConfig};
use crate::policy::pi0::config::PolicyFeature;

/// 图像预处理常量；官方 `XVLAImageNetNormalizeProcessorStep` 固定使用该统计量。
const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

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
struct TokenizerConfig {
    max_length: usize,
    task_key: String,
    padding_side: String,
    padding: String,
    truncation: bool,
    tokenizer_name: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct DomainConfig {
    domain_id: usize,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct DeviceConfig {
    device: Option<String>,
    float_dtype: Option<String>,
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

/// 分词器设置由 checkpoint 声明，路径由调用方提供。
#[derive(Clone, Debug)]
pub(super) struct TokenizerSettings {
    pub max_length: usize,
    pub padding: String,
    pub padding_side: String,
}

pub(super) fn import_pipelines(
    dir: &Path,
    cfg: &XvlaConfig,
) -> Result<(Pipeline, Pipeline, TokenizerSettings, usize)> {
    let pre = load_pipeline(
        &dir.join("policy_preprocessor.json"),
        &[
            "rename_observations_processor",
            "to_batch_processor",
            "tokenizer_processor",
            "xvla_add_domain_id",
            "device_processor",
            "normalizer_processor",
        ],
    )?;
    let post = load_pipeline(
        &dir.join("policy_postprocessor.json"),
        &["unnormalizer_processor", "device_processor"],
    )?;
    validate_steps(&pre, &post, cfg)?;

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct RenameConfig {
        rename_map: HashMap<String, String>,
    }
    let rename: RenameConfig =
        serde_json::from_value(pre.steps[0].config.clone()).context("parsing rename processor")?;
    ensure!(
        rename.rename_map.is_empty(),
        "xvla does not support observation renaming"
    );
    ensure!(
        pre.steps[1]
            .config
            .as_object()
            .is_some_and(|map| map.is_empty()),
        "unsupported to_batch options"
    );
    let tokenizer: TokenizerConfig = serde_json::from_value(pre.steps[2].config.clone())
        .context("parsing tokenizer_processor")?;
    ensure!(
        tokenizer.task_key == "task",
        "unsupported tokenizer task_key={}",
        tokenizer.task_key
    );
    ensure!(tokenizer.truncation, "tokenizer requires truncation=true");
    ensure!(
        tokenizer.tokenizer_name == cfg.tokenizer_name,
        "tokenizer processor disagrees with config.json"
    );
    let domain: DomainConfig = serde_json::from_value(pre.steps[3].config.clone())
        .context("parsing xvla_add_domain_id")?;
    ensure!(
        domain.domain_id < cfg.num_domains,
        "domain id exceeds num_domains"
    );
    let normalizers = &pre.steps[5].config;
    validate_normalizers(normalizers, cfg)?;
    let unnormalizer = &post.steps[0].config;
    validate_unnormalizer(unnormalizer)?;

    let [height, width] = cfg.resize_to()?;
    let state_dim = cfg.state_dim();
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
    for (name, feature) in cfg.client_image_features() {
        let [_, feature_height, feature_width] = feature.shape.as_slice() else {
            bail!("invalid checkpoint image shape for {name}");
        };
        schema.insert(
            name.into(),
            Field {
                shape: vec![Some(*feature_height), Some(*feature_width), Some(3)],
                dtype: DType::U8,
                layout: Layout::Hwc,
                optional: false,
            },
        );
        steps.push(Step::Rgb { key: name.into() });
        steps.push(Step::Affine {
            key: name.into(),
            offset: IMAGENET_MEAN.to_vec(),
            scale: IMAGENET_STD.to_vec(),
            axis: 1,
        });
        steps.push(Step::ResizePad {
            key: name.into(),
            height,
            width,
        });
    }
    schema.insert(
        "action".into(),
        Field {
            shape: vec![Some(cfg.chunk_size), Some(ACTION_DIM)],
            dtype: DType::F32,
            layout: Layout::Flat,
            optional: true,
        },
    );
    steps.push(Step::Device);
    let input = Pipeline::new(schema, steps)?;
    let output_schema = BTreeMap::from([(
        "action".into(),
        Field {
            shape: vec![Some(1), Some(cfg.n_action_steps), Some(7)],
            dtype: DType::F32,
            layout: Layout::Flat,
            optional: false,
        },
    )]);
    let output = Pipeline::new(output_schema, Vec::new())?;
    Ok((
        input,
        output,
        TokenizerSettings {
            max_length: tokenizer.max_length,
            padding: tokenizer.padding,
            padding_side: tokenizer.padding_side,
        },
        domain.domain_id,
    ))
}

/// 部署特征必须与 checkpoint 声明的相机、分辨率、state 与动作维度一致。
pub(super) fn validate_contract(
    cfg: &XvlaConfig,
    features: &[FeatureSpec],
    action: &FeatureSpec,
) -> Result<()> {
    let declared: Vec<_> = cfg.client_image_features().collect();
    ensure!(
        features.len() == declared.len() + 1,
        "xvla feature count disagrees with checkpoint"
    );
    for (name, expected) in declared {
        let mut matches = features.iter().filter(|feature| &feature.name == name);
        let feature = matches
            .next()
            .with_context(|| format!("missing xvla feature {name}"))?;
        ensure!(matches.next().is_none(), "duplicate xvla feature {name}");
        let [_, height, width] = expected.shape.as_slice() else {
            bail!("invalid checkpoint image shape for {name}");
        };
        ensure!(
            feature.kind == "rgb"
                && feature.dtype == "uint8"
                && feature.shape == [*height as u64, *width as u64, 3],
            "xvla requires {name} uint8 HWC [{height},{width},3]"
        );
    }
    let state = features
        .iter()
        .find(|feature| feature.kind == "tensor" && feature.name == "observation.state")
        .context("xvla requires observation.state")?;
    ensure!(
        state.dtype == "float32"
            && state.shape == [cfg.state_dim() as u64]
            && cfg.state_dim() <= cfg.max_state_dim,
        "xvla requires observation.state float32 [{}]",
        cfg.state_dim()
    );
    ensure!(
        action.name == "action" && action.kind == "tensor" && action.dtype == "float32",
        "xvla requires a float32 action feature"
    );
    ensure!(
        action.shape == [7],
        "xvla produces the 7-dimensional LIBERO action after conversion"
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
    for step in &pipeline.steps {
        ensure!(
            step.config.is_object(),
            "{} config must be an object",
            step.registry_name
        );
        ensure!(
            step.state_file.is_none(),
            "unexpected state_file for {}",
            step.registry_name
        );
    }
    Ok(pipeline)
}

fn validate_steps(pre: &ImportedPipeline, post: &ImportedPipeline, cfg: &XvlaConfig) -> Result<()> {
    let _ = cfg;
    let device: DeviceConfig =
        serde_json::from_value(pre.steps[4].config.clone()).context("parsing device_processor")?;
    ensure!(
        device
            .float_dtype
            .as_deref()
            .is_none_or(|value| matches!(value, "float32" | "torch.float32")),
        "xvla requires float32 processing"
    );
    ensure!(
        device
            .device
            .as_deref()
            .is_none_or(|value| value == "cpu" || value == "cuda" || value.starts_with("cuda:")),
        "unsupported processor device={:?}",
        device.device
    );
    let post_device: DeviceConfig = serde_json::from_value(post.steps[1].config.clone())
        .context("parsing post device_processor")?;
    ensure!(
        post_device
            .float_dtype
            .as_deref()
            .is_none_or(|value| matches!(value, "float32" | "torch.float32")),
        "xvla requires float32 processing"
    );
    Ok(())
}

fn validate_normalizers(config: &Value, cfg: &XvlaConfig) -> Result<()> {
    let config: NormalizerConfig =
        serde_json::from_value(config.clone()).context("parsing normalizer_processor")?;
    ensure!(
        config.eps.is_finite() && config.eps > 0.0,
        "normalizer eps must be finite and positive"
    );
    for kind in ["VISUAL", "STATE", "ACTION"] {
        ensure!(
            config.norm_map.get(kind).map_or("IDENTITY", String::as_str) == "IDENTITY",
            "xvla requires identity {kind} normalization"
        );
    }
    let [height, width] = cfg.resize_to()?;
    let mut expected: HashMap<String, PolicyFeature> = cfg
        .client_image_features()
        .map(|(name, feature)| {
            (
                name.clone(),
                PolicyFeature {
                    feature_type: feature.feature_type.clone(),
                    shape: vec![feature.shape[0], height, width],
                },
            )
        })
        .collect();
    expected.insert(
        "observation.state".into(),
        PolicyFeature {
            feature_type: "STATE".into(),
            shape: vec![cfg.state_dim()],
        },
    );
    expected.insert(
        "action".into(),
        PolicyFeature {
            feature_type: "ACTION".into(),
            shape: vec![ACTION_DIM],
        },
    );
    ensure!(
        config.features == expected,
        "normalizer features disagree with config.json"
    );
    Ok(())
}

fn validate_unnormalizer(config: &Value) -> Result<()> {
    let config: NormalizerConfig =
        serde_json::from_value(config.clone()).context("parsing unnormalizer_processor")?;
    ensure!(
        config.features.keys().all(|name| name == "action"),
        "xvla unnormalizer must only declare the action"
    );
    ensure!(
        config
            .norm_map
            .get("ACTION")
            .map_or("IDENTITY", String::as_str)
            == "IDENTITY",
        "xvla requires identity action unnormalization"
    );
    Ok(())
}
