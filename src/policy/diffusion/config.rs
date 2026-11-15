//! Diffusion Policy checkpoint 配置解析与支持范围检查。

use std::collections::BTreeMap;

use anyhow::{Result, ensure};
use serde::Deserialize;

#[derive(Clone, Debug, Deserialize)]
pub(super) struct DiffusionFeature {
    #[serde(rename = "type")]
    pub kind: String,
    pub shape: Vec<usize>,
}

#[derive(Clone, Debug, Deserialize)]
pub(super) struct DiffusionConfig {
    pub n_obs_steps: usize,
    pub horizon: usize,
    pub n_action_steps: usize,
    pub resize_shape: Option<[usize; 2]>,
    pub crop_shape: Option<[usize; 2]>,
    pub vision_backbone: String,
    pub use_group_norm: bool,
    pub spatial_softmax_num_keypoints: usize,
    pub use_separate_rgb_encoder_per_camera: bool,
    pub down_dims: Vec<usize>,
    pub kernel_size: usize,
    pub n_groups: usize,
    pub diffusion_step_embed_dim: usize,
    pub use_film_scale_modulation: bool,
    pub noise_scheduler_type: String,
    pub num_train_timesteps: usize,
    pub beta_schedule: String,
    pub prediction_type: String,
    pub clip_sample: bool,
    pub clip_sample_range: f64,
    pub num_inference_steps: Option<usize>,
    pub normalization_mapping: BTreeMap<String, String>,
    pub input_features: BTreeMap<String, DiffusionFeature>,
    pub output_features: BTreeMap<String, DiffusionFeature>,
}

impl DiffusionConfig {
    /// 只支持共享 RGB 编码器、GroupNorm resnet18 与 epsilon/DDPM。
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.resize_shape.is_none(),
            "resize_shape is not supported; preprocess images instead"
        );
        ensure!(
            self.vision_backbone == "resnet18",
            "only resnet18 Diffusion Policy checkpoints are supported"
        );
        ensure!(
            self.use_group_norm,
            "Diffusion Policy without use_group_norm needs BatchNorm running statistics"
        );
        ensure!(
            !self.use_separate_rgb_encoder_per_camera,
            "use_separate_rgb_encoder_per_camera=true is not supported"
        );
        ensure!(
            self.image_feature().is_some(),
            "Diffusion Policy requires one VISUAL input feature"
        );
        ensure!(
            self.input_features
                .values()
                .filter(|feature| feature.kind == "VISUAL")
                .count()
                == 1,
            "Diffusion Policy supports exactly one camera"
        );
        ensure!(
            self.state_feature().is_some(),
            "Diffusion Policy requires observation.state"
        );
        ensure!(
            self.output_features
                .get("action")
                .is_some_and(|feature| feature.kind == "ACTION" && feature.shape.len() == 1),
            "Diffusion Policy requires a one-dimensional ACTION output feature"
        );
        ensure!(
            self.noise_scheduler_type == "DDPM",
            "only DDPM inference is supported"
        );
        ensure!(
            self.beta_schedule == "squaredcos_cap_v2",
            "only the squaredcos_cap_v2 beta schedule is supported"
        );
        ensure!(
            self.prediction_type == "epsilon",
            "only epsilon prediction is supported"
        );
        ensure!(self.clip_sample, "clip_sample=false is not supported");
        ensure!(
            self.num_train_timesteps > 0 && self.inference_steps() > 0,
            "diffusion step counts must be positive"
        );
        ensure!(
            self.n_obs_steps > 0 && self.horizon > self.n_obs_steps,
            "horizon must be larger than n_obs_steps"
        );
        ensure!(
            self.n_action_steps > 0 && self.n_action_steps <= self.horizon - self.n_obs_steps + 1,
            "n_action_steps exceeds the generated horizon"
        );
        ensure!(
            self.down_dims.len() >= 2
                && self.kernel_size > 0
                && self.kernel_size % 2 == 1
                && self.n_groups > 0,
            "invalid U-Net geometry"
        );
        for width in self.down_dims.iter().copied() {
            ensure!(
                width.is_multiple_of(self.n_groups),
                "channel width {width} is not divisible by n_groups"
            );
        }
        let [channels, height, width] = self.image_shape();
        ensure!(channels == 3, "camera must have three channels");
        if let Some([crop_h, crop_w]) = self.crop_shape {
            ensure!(
                crop_h > 0 && crop_w > 0 && crop_h <= height && crop_w <= width,
                "crop_shape must fit inside the camera frame"
            );
        }
        Ok(())
    }

    pub fn inference_steps(&self) -> usize {
        self.num_inference_steps.unwrap_or(self.num_train_timesteps)
    }

    pub fn image_feature(&self) -> Option<(&str, &DiffusionFeature)> {
        self.input_features
            .iter()
            .find(|(_, feature)| feature.kind == "VISUAL")
            .map(|(name, feature)| (name.as_str(), feature))
    }

    pub fn state_feature(&self) -> Option<&DiffusionFeature> {
        self.input_features
            .values()
            .find(|feature| feature.kind == "STATE")
    }

    pub fn image_shape(&self) -> [usize; 3] {
        let (_, feature) = self.image_feature().expect("validated Diffusion camera");
        [feature.shape[0], feature.shape[1], feature.shape[2]]
    }

    /// 编码器看到的裁剪尺寸；`resize_shape` 暂不支持。
    pub fn crop(&self) -> [usize; 2] {
        self.crop_shape
            .unwrap_or_else(|| self.image_shape()[1..].try_into().expect("camera size"))
    }

    pub fn state_dim(&self) -> usize {
        self.state_feature()
            .expect("validated Diffusion state")
            .shape[0]
    }

    pub fn action_dim(&self) -> usize {
        self.output_features["action"].shape[0]
    }
}
