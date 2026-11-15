//! 官方 VLA-JEPA checkpoint 配置与本端口的运行时约束。

use std::{collections::HashMap, path::Path};

use anyhow::{Context, Result, ensure};
use serde::Deserialize;

use crate::policy::PolicyKind;
use crate::policy::pi0::config::{PolicyFeature, is_empty_camera, ordered_features};

/// 推理有关字段与官方配置同名；训练、优化器与发布选项不影响推理。
#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub(super) struct VlaJepaConfig {
    #[serde(rename = "type")]
    pub policy_type: String,
    #[serde(deserialize_with = "ordered_features")]
    pub input_features: Vec<(String, PolicyFeature)>,
    #[serde(deserialize_with = "ordered_features")]
    pub output_features: Vec<(String, PolicyFeature)>,
    pub n_obs_steps: usize,
    pub chunk_size: usize,
    pub n_action_steps: usize,
    pub normalization_mapping: HashMap<String, String>,
    pub prompt_template: String,
    pub special_action_token: String,
    pub embodied_action_token: String,
    pub action_dim: usize,
    pub state_dim: usize,
    pub num_action_tokens_per_timestep: usize,
    pub num_embodied_action_tokens_per_instruction: usize,
    pub num_inference_timesteps: usize,
    pub action_hidden_size: usize,
    pub action_model_type: String,
    pub action_num_layers: usize,
    pub action_num_heads: Option<usize>,
    pub action_attention_head_dim: Option<usize>,
    pub action_num_timestep_buckets: usize,
    pub action_max_seq_len: usize,
    pub num_video_frames: usize,
    pub jepa_tubelet_size: usize,
    pub resize_images_to: Option<[usize; 2]>,
    pub binarize_gripper_action: bool,
    pub pre_snap_gripper_action: bool,
    pub clip_normalized_actions: bool,
    pub gripper_dim: usize,
    pub gripper_threshold: f32,
    pub dtype: Option<String>,
}

impl Default for VlaJepaConfig {
    fn default() -> Self {
        Self {
            policy_type: PolicyKind::VlaJepa.as_str().into(),
            input_features: Vec::new(),
            output_features: Vec::new(),
            n_obs_steps: 1,
            chunk_size: 7,
            n_action_steps: 7,
            normalization_mapping: HashMap::from([
                ("VISUAL".into(), "IDENTITY".into()),
                ("STATE".into(), "MEAN_STD".into()),
                ("ACTION".into(), "MIN_MAX".into()),
            ]),
            prompt_template:
                "Your task is {instruction}. Infer the temporal dynamics from frames {actions} and produce the corresponding policy actions {e_actions}."
                    .into(),
            special_action_token: "<|action_{}|>".into(),
            embodied_action_token: "<|embodied_action|>".into(),
            action_dim: 7,
            state_dim: 8,
            num_action_tokens_per_timestep: 8,
            num_embodied_action_tokens_per_instruction: 32,
            num_inference_timesteps: 4,
            action_hidden_size: 1024,
            action_model_type: "DiT-B".into(),
            action_num_layers: 16,
            action_num_heads: None,
            action_attention_head_dim: None,
            action_num_timestep_buckets: 1000,
            action_max_seq_len: 1024,
            num_video_frames: 8,
            jepa_tubelet_size: 2,
            resize_images_to: None,
            binarize_gripper_action: false,
            pre_snap_gripper_action: false,
            clip_normalized_actions: true,
            gripper_dim: 6,
            gripper_threshold: 0.5,
            dtype: None,
        }
    }
}

impl VlaJepaConfig {
    pub fn image_features(&self) -> impl Iterator<Item = &(String, PolicyFeature)> {
        self.input_features
            .iter()
            .filter(|(_, feature)| feature.feature_type == "VISUAL")
    }

    pub fn state_feature(&self) -> Result<&PolicyFeature> {
        let mut states = self
            .input_features
            .iter()
            .filter(|(_, feature)| feature.feature_type == "STATE")
            .map(|(_, feature)| feature);
        let state = states
            .next()
            .context("vla_jepa config requires one STATE feature")?;
        ensure!(
            states.next().is_none(),
            "vla_jepa supports one STATE feature"
        );
        Ok(state)
    }

    pub fn action_feature(&self) -> Result<&PolicyFeature> {
        let action = self
            .output_features
            .iter()
            .find(|(name, _)| name == "action")
            .map(|(_, feature)| feature)
            .context("vla_jepa config requires an action feature")?;
        ensure!(
            action.feature_type == "ACTION",
            "action feature has wrong type"
        );
        Ok(action)
    }

    /// 状态宽度：优先取 checkpoint 的 STATE 特征。
    pub fn state_dim(&self) -> usize {
        self.state_feature().map_or(self.state_dim, |f| f.shape[0])
    }

    pub fn action_dim(&self) -> usize {
        self.action_feature()
            .map_or(self.action_dim, |f| f.shape[0])
    }

    /// 动作头注意力几何：DiT-B 固定 12 头 × 64 维。
    pub fn action_heads(&self) -> usize {
        self.action_num_heads.unwrap_or(12)
    }

    pub fn action_head_dim(&self) -> usize {
        self.action_attention_head_dim.unwrap_or(64)
    }

    /// 问题长度 = (num_video_frames / tubelet_size) - 1 个时间步。
    pub fn action_prompt_steps(&self) -> Result<usize> {
        ensure!(
            self.jepa_tubelet_size > 0 && self.num_video_frames >= 2 * self.jepa_tubelet_size,
            "num_video_frames must cover at least two tubelets"
        );
        let steps = self.num_video_frames / self.jepa_tubelet_size;
        ensure!(steps > 1, "num_video_frames yields no action prompt steps");
        Ok(steps - 1)
    }

    pub fn dtype(&self) -> &str {
        self.dtype.as_deref().unwrap_or("bfloat16")
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.policy_type == PolicyKind::VlaJepa.as_str(),
            "config type must be vla_jepa"
        );
        ensure!(
            self.action_model_type == "DiT-B",
            "only the DiT-B action head is supported"
        );
        ensure!(
            matches!(self.dtype(), "float32" | "bfloat16"),
            "unsupported vla_jepa dtype"
        );
        ensure!(
            self.n_obs_steps == 1,
            "vla_jepa supports a single observation step"
        );
        ensure!(
            self.chunk_size > 0
                && self.n_action_steps > 0
                && self.n_action_steps <= self.chunk_size,
            "invalid chunk_size or n_action_steps"
        );
        ensure!(
            self.chunk_size <= self.action_max_seq_len,
            "chunk_size exceeds action_max_seq_len"
        );
        ensure!(
            self.action_dim() > 0 && self.state_dim() > 0,
            "state and action must be non-empty vectors"
        );
        ensure!(
            self.num_action_tokens_per_timestep > 0
                && self.num_embodied_action_tokens_per_instruction > 0,
            "action prompt token counts must be positive"
        );
        ensure!(
            self.num_inference_timesteps > 0 && self.action_num_timestep_buckets > 0,
            "flow matching step and bucket counts must be positive"
        );
        ensure!(
            self.action_num_layers > 0 && self.action_hidden_size > 0,
            "action head dimensions must be positive"
        );
        ensure!(
            self.action_heads() * self.action_head_dim() * 4 == self.action_hidden_size * 3,
            "DiT geometry must be 768 wide with a 1024 output"
        );
        ensure!(
            self.prompt_template.contains("{instruction}")
                && self.prompt_template.contains("{actions}")
                && self.prompt_template.contains("{e_actions}"),
            "prompt_template must contain instruction, actions and e_actions"
        );
        ensure!(
            self.special_action_token.contains("{}") && !self.embodied_action_token.is_empty(),
            "action token templates are invalid"
        );
        let state = self.state_feature()?;
        ensure!(
            state.shape.len() == 1 && state.shape[0] == self.state_dim(),
            "state feature must be a non-empty vector"
        );
        let action = self.action_feature()?;
        ensure!(
            action.shape.len() == 1 && action.shape[0] == self.action_dim(),
            "action feature must be a non-empty vector"
        );
        if self.pre_snap_gripper_action || self.binarize_gripper_action {
            ensure!(
                self.gripper_dim < self.action_dim(),
                "gripper_dim is out of range for the action vector"
            );
            ensure!(
                self.gripper_threshold.is_finite(),
                "gripper_threshold must be finite"
            );
        }
        let image = self
            .image_features()
            .next()
            .context("vla_jepa requires at least one camera")?;
        let [channels, height, width] = image.1.shape.as_slice() else {
            anyhow::bail!("camera features must be CHW");
        };
        ensure!(*channels == 3, "camera features must have three channels");
        let [target_h, target_w] = self
            .resize_images_to
            .context("vla_jepa requires resize_images_to")?;
        ensure!(
            *height == target_h && *width == target_w,
            "checkpoint camera size must match resize_images_to"
        );
        for (name, feature) in self.image_features() {
            ensure!(
                feature.shape == [3, target_h, target_w],
                "camera {name} must be CHW [{target_h}, {target_w}]"
            );
            ensure!(!is_empty_camera(name), "empty cameras are unsupported");
        }
        for kind in ["VISUAL", "STATE", "ACTION"] {
            let mode = self
                .normalization_mapping
                .get(kind)
                .map_or("IDENTITY", String::as_str);
            ensure!(
                matches!(
                    (kind, mode),
                    ("VISUAL", "IDENTITY") | ("STATE", "MEAN_STD") | ("ACTION", "MIN_MAX")
                ),
                "unsupported normalization mode {mode} for {kind}"
            );
        }
        Ok(())
    }
}

pub(super) fn parse(path: &Path) -> Result<VlaJepaConfig> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let config: VlaJepaConfig = serde_json::from_slice(&bytes)
        .with_context(|| format!("parsing vla_jepa config {}", path.display()))?;
    config.validate()?;
    Ok(config)
}
