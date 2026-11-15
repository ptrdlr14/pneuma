//! 官方 π₀-FAST checkpoint 配置与本端口的运行时约束。

use std::{collections::HashMap, path::Path};

use anyhow::{Context, Result, ensure};
use serde::Deserialize;

use crate::policy::PolicyKind;

use super::super::config::{PolicyFeature, is_empty_camera, ordered_features};

/// 推理有关字段与官方配置同名；训练、优化器与发布选项不影响推理。
#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub(super) struct Pi0FastConfig {
    #[serde(rename = "type")]
    pub policy_type: String,
    #[serde(deserialize_with = "ordered_features")]
    pub input_features: Vec<(String, PolicyFeature)>,
    #[serde(deserialize_with = "ordered_features")]
    pub output_features: Vec<(String, PolicyFeature)>,
    pub n_obs_steps: usize,
    pub chunk_size: usize,
    pub n_action_steps: usize,
    pub max_state_dim: usize,
    pub max_action_dim: usize,
    pub max_action_tokens: usize,
    pub image_resolution: [usize; 2],
    pub empty_cameras: usize,
    pub tokenizer_max_length: usize,
    pub paligemma_variant: String,
    pub dtype: String,
    pub temperature: f64,
    pub max_decoding_steps: usize,
    pub fast_skip_tokens: usize,
    pub use_kv_cache: bool,
    pub use_relative_actions: Option<bool>,
    pub normalization_mapping: HashMap<String, String>,
}

impl Default for Pi0FastConfig {
    fn default() -> Self {
        Self {
            policy_type: PolicyKind::Pi0Fast.as_str().into(),
            input_features: Vec::new(),
            output_features: Vec::new(),
            n_obs_steps: 1,
            chunk_size: 10,
            n_action_steps: 10,
            max_state_dim: 32,
            max_action_dim: 32,
            max_action_tokens: 256,
            image_resolution: [224, 224],
            empty_cameras: 0,
            tokenizer_max_length: 200,
            paligemma_variant: "gemma_2b".into(),
            dtype: "float32".into(),
            temperature: 0.0,
            max_decoding_steps: 256,
            fast_skip_tokens: 128,
            use_kv_cache: true,
            use_relative_actions: None,
            normalization_mapping: HashMap::new(),
        }
    }
}

impl Pi0FastConfig {
    /// 模型输入的全部相机（含空相机），顺序与 checkpoint 一致。
    pub fn image_features(&self) -> impl Iterator<Item = &(String, PolicyFeature)> {
        self.input_features
            .iter()
            .filter(|(_, feature)| feature.feature_type == "VISUAL")
    }

    /// 客户端必须发送的真实相机。
    pub fn client_image_features(&self) -> impl Iterator<Item = &(String, PolicyFeature)> {
        self.image_features()
            .filter(|(name, _)| !is_empty_camera(name))
    }

    pub fn state_feature(&self) -> Result<&PolicyFeature> {
        let mut states = self
            .input_features
            .iter()
            .filter(|(_, feature)| feature.feature_type == "STATE")
            .map(|(_, feature)| feature);
        let state = states
            .next()
            .context("pi0_fast config requires one STATE feature")?;
        ensure!(
            states.next().is_none(),
            "pi0_fast supports one STATE feature"
        );
        Ok(state)
    }

    pub fn action_feature(&self) -> Result<&PolicyFeature> {
        let mut actions = self
            .output_features
            .iter()
            .filter(|(name, _)| name == "action")
            .map(|(_, feature)| feature);
        let action = actions
            .next()
            .context("pi0_fast config requires an action feature")?;
        ensure!(
            actions.next().is_none(),
            "pi0_fast supports one action feature"
        );
        ensure!(
            action.feature_type == "ACTION",
            "action feature has wrong type"
        );
        Ok(action)
    }

    pub fn action_dim(&self) -> usize {
        self.action_feature().map_or(0, |f| f.shape[0])
    }

    /// 推理期必需的架构常量；未知变体或尺寸在构造模块前拒绝。
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.policy_type == PolicyKind::Pi0Fast.as_str(),
            "config type must be pi0_fast"
        );
        ensure!(
            self.paligemma_variant == "gemma_2b",
            "only PaliGemma gemma_2b is supported"
        );
        ensure!(
            matches!(self.dtype.as_str(), "float32" | "bfloat16"),
            "unsupported pi0_fast dtype {}",
            self.dtype
        );
        let state = self.state_feature()?;
        ensure!(
            state.shape.len() == 1 && state.shape[0] > 0,
            "state feature must be a non-empty vector"
        );
        let action = self.action_feature()?;
        ensure!(
            action.shape.len() == 1 && action.shape[0] > 0,
            "action feature must be a non-empty vector"
        );
        ensure!(
            action.shape[0] <= self.max_action_dim && state.shape[0] <= self.max_state_dim,
            "feature width exceeds max_action_dim or max_state_dim"
        );
        ensure!(
            self.n_obs_steps == 1,
            "pi0_fast supports a single observation step"
        );
        ensure!(
            self.chunk_size > 0
                && self.n_action_steps > 0
                && self.n_action_steps <= self.chunk_size,
            "invalid chunk_size or n_action_steps"
        );
        ensure!(
            self.image_resolution == [224, 224],
            "pi0_fast requires 224x224 model images"
        );
        ensure!(
            self.tokenizer_max_length > 0 && self.tokenizer_max_length <= 512,
            "tokenizer_max_length must be in 1..=512"
        );
        ensure!(
            self.max_action_tokens > 0 && self.max_decoding_steps > 0,
            "max_action_tokens and max_decoding_steps must be positive"
        );
        ensure!(
            self.max_decoding_steps <= self.max_action_tokens,
            "max_decoding_steps exceeds max_action_tokens"
        );
        ensure!(
            self.fast_skip_tokens > 0,
            "fast_skip_tokens must be positive"
        );
        ensure!(
            self.temperature == 0.0,
            "pi0_fast currently supports greedy decoding only (temperature=0)"
        );
        ensure!(self.use_kv_cache, "pi0_fast requires use_kv_cache=true");
        ensure!(
            self.use_relative_actions != Some(true),
            "relative actions are not supported"
        );
        let images = self.client_image_features().count();
        ensure!(images > 0, "pi0_fast requires at least one camera");
        ensure!(
            self.image_features()
                .filter(|(name, _)| is_empty_camera(name))
                .count()
                == self.empty_cameras,
            "empty camera features must match empty_cameras"
        );
        for (name, feature) in self.image_features() {
            ensure!(
                feature.shape.len() == 3
                    && feature.shape[0] == 3
                    && feature.shape[1] > 0
                    && feature.shape[2] > 0,
                "camera {name} must be CHW with three channels"
            );
        }
        for kind in ["VISUAL", "STATE", "ACTION"] {
            let mode = self
                .normalization_mapping
                .get(kind)
                .map_or("IDENTITY", String::as_str);
            ensure!(
                matches!(
                    (kind, mode),
                    ("VISUAL", "IDENTITY") | ("STATE", "MEAN_STD") | ("ACTION", "MEAN_STD")
                ),
                "unsupported normalization mode {mode} for {kind}"
            );
        }
        Ok(())
    }
}

pub(super) fn parse(path: &Path) -> Result<Pi0FastConfig> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let config: Pi0FastConfig = serde_json::from_slice(&bytes)
        .with_context(|| format!("parsing pi0_fast config {}", path.display()))?;
    config.validate()?;
    Ok(config)
}
