//! 官方 X-VLA checkpoint 配置与本端口的运行时约束。

use std::{collections::HashMap, path::Path};

use anyhow::{Context, Result, ensure};
use serde::Deserialize;

use crate::policy::PolicyKind;
use crate::policy::pi0::config::{PolicyFeature, is_empty_camera, ordered_features};

#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub(super) struct XvlaConfig {
    #[serde(rename = "type")]
    pub policy_type: String,
    #[serde(deserialize_with = "ordered_features")]
    pub input_features: Vec<(String, PolicyFeature)>,
    #[serde(deserialize_with = "ordered_features")]
    pub output_features: Vec<(String, PolicyFeature)>,
    pub n_obs_steps: usize,
    pub chunk_size: usize,
    pub n_action_steps: usize,
    pub hidden_size: usize,
    pub depth: usize,
    pub num_heads: usize,
    pub mlp_ratio: f64,
    pub dim_time: usize,
    pub len_soft_prompts: usize,
    pub max_len_seq: usize,
    pub num_domains: usize,
    pub num_denoising_steps: usize,
    pub max_state_dim: usize,
    pub use_proprio: bool,
    pub use_hetero_proj: bool,
    pub action_mode: String,
    pub resize_imgs_with_padding: Option<[usize; 2]>,
    pub num_image_views: Option<usize>,
    pub empty_cameras: usize,
    pub tokenizer_max_length: usize,
    pub tokenizer_name: String,
    pub normalization_mapping: HashMap<String, String>,
    pub florence_config: FlorenceFile,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub(super) struct FlorenceFile {
    pub vision_config: FlorenceVisionFile,
    pub text_config: FlorenceTextFile,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub(super) struct FlorenceVisionFile {
    pub in_channels: usize,
    pub depths: Vec<usize>,
    pub patch_size: Vec<usize>,
    pub patch_stride: Vec<usize>,
    pub patch_padding: Vec<usize>,
    pub patch_prenorm: Vec<bool>,
    pub embed_dim: Vec<usize>,
    pub num_heads: Vec<usize>,
    pub num_groups: Vec<usize>,
    pub window_size: usize,
    pub mlp_ratio: f64,
    pub qkv_bias: bool,
    pub projection_dim: usize,
    pub max_temporal_embeddings: usize,
    pub max_position_embeddings: usize,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub(super) struct FlorenceTextFile {
    pub d_model: usize,
    pub encoder_layers: usize,
    pub encoder_attention_heads: usize,
    pub encoder_ffn_dim: usize,
    pub activation_function: String,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub pad_token_id: usize,
}

impl Default for XvlaConfig {
    fn default() -> Self {
        Self {
            policy_type: PolicyKind::Xvla.as_str().into(),
            input_features: Vec::new(),
            output_features: Vec::new(),
            n_obs_steps: 1,
            chunk_size: 30,
            n_action_steps: 30,
            hidden_size: 1024,
            depth: 24,
            num_heads: 16,
            mlp_ratio: 4.0,
            dim_time: 32,
            len_soft_prompts: 32,
            max_len_seq: 512,
            num_domains: 30,
            num_denoising_steps: 10,
            max_state_dim: 20,
            use_proprio: true,
            use_hetero_proj: false,
            action_mode: "ee6d".into(),
            resize_imgs_with_padding: None,
            num_image_views: None,
            empty_cameras: 0,
            tokenizer_max_length: 1024,
            tokenizer_name: "facebook/bart-large".into(),
            normalization_mapping: HashMap::new(),
            florence_config: FlorenceFile::default(),
        }
    }
}

impl Default for FlorenceVisionFile {
    fn default() -> Self {
        Self {
            in_channels: 3,
            depths: vec![1, 1, 9, 1],
            patch_size: vec![7, 3, 3, 3],
            patch_stride: vec![4, 2, 2, 2],
            patch_padding: vec![3, 1, 1, 1],
            patch_prenorm: vec![false, true, true, true],
            embed_dim: vec![256, 512, 1024, 2048],
            num_heads: vec![8, 16, 32, 64],
            num_groups: vec![8, 16, 32, 64],
            window_size: 12,
            mlp_ratio: 4.0,
            qkv_bias: true,
            projection_dim: 1024,
            max_temporal_embeddings: 100,
            max_position_embeddings: 50,
        }
    }
}

impl Default for FlorenceTextFile {
    fn default() -> Self {
        Self {
            d_model: 1024,
            encoder_layers: 12,
            encoder_attention_heads: 16,
            encoder_ffn_dim: 4096,
            activation_function: "gelu".into(),
            vocab_size: 51289,
            max_position_embeddings: 4096,
            pad_token_id: 1,
        }
    }
}

pub(super) const ACTION_DIM: usize = 20;
pub(super) const GRIPPER_DIMS: [usize; 2] = [9, 19];

impl XvlaConfig {
    pub fn image_features(&self) -> impl Iterator<Item = &(String, PolicyFeature)> {
        self.input_features
            .iter()
            .filter(|(_, feature)| feature.feature_type == "VISUAL")
    }

    /// 客户端必须发送的真实相机；空相机由实现补零。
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
            .context("xvla config requires one STATE feature")?;
        ensure!(states.next().is_none(), "xvla supports one STATE feature");
        Ok(state)
    }

    pub fn state_dim(&self) -> usize {
        self.state_feature().map_or(9, |feature| feature.shape[0])
    }

    /// 总视角数；官方在 `validate_features` 里取声明的视角数与相机总数的较大值。
    pub fn total_views(&self) -> usize {
        let cameras = self.image_features().count() + self.empty_cameras;
        self.num_image_views
            .map_or(cameras, |views| views.max(cameras))
    }

    pub fn resize_to(&self) -> Result<[usize; 2]> {
        self.resize_imgs_with_padding
            .context("xvla requires resize_imgs_with_padding")
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.policy_type == PolicyKind::Xvla.as_str(),
            "config type must be xvla"
        );
        ensure!(
            self.action_mode == "ee6d",
            "only the ee6d action space is supported"
        );
        ensure!(
            self.chunk_size > 0
                && self.n_action_steps > 0
                && self.n_action_steps <= self.chunk_size,
            "invalid chunk_size or n_action_steps"
        );
        ensure!(
            self.chunk_size <= self.max_len_seq,
            "chunk_size exceeds max_len_seq"
        );
        ensure!(
            self.hidden_size == self.num_heads * 64 && self.depth > 0,
            "invalid transformer geometry"
        );
        ensure!(
            self.num_denoising_steps > 0 && self.dim_time > 0 && self.len_soft_prompts > 0,
            "invalid denoising or prompt options"
        );
        let state = self.state_feature()?;
        ensure!(
            state.shape.len() == 1 && state.shape[0] > 0,
            "state feature must be one-dimensional"
        );
        ensure!(
            self.max_state_dim >= state.shape[0],
            "state feature exceeds max_state_dim"
        );
        ensure!(self.use_proprio, "xvla requires proprio");
        ensure!(
            !self.use_hetero_proj,
            "heterogeneous projections are unsupported"
        );
        for kind in ["VISUAL", "STATE", "ACTION"] {
            let mode = self
                .normalization_mapping
                .get(kind)
                .map_or("IDENTITY", String::as_str);
            ensure!(
                mode == "IDENTITY",
                "xvla requires identity {kind} normalization"
            );
        }
        let vision = &self.florence_config.vision_config;
        let text = &self.florence_config.text_config;
        ensure!(
            vision.depths.len() == 4
                && vision.embed_dim.len() == 4
                && vision.patch_size.len() == 4
                && vision.patch_prenorm.len() == 4,
            "only the four-stage DaViT tower is supported"
        );
        ensure!(
            vision.embed_dim.last().unwrap().is_multiple_of(2),
            "odd final vision width is unsupported"
        );
        ensure!(
            text.d_model == self.hidden_size && text.max_position_embeddings >= 100,
            "unsupported text encoder geometry"
        );
        let [height, width] = self.resize_to()?;
        ensure!(height % 32 == 0 && width % 32 == 0, "invalid resize target");
        let action = self
            .output_features
            .iter()
            .find(|(name, _)| name == "action")
            .map(|(_, feature)| feature)
            .context("xvla config requires an action feature")?;
        ensure!(
            action.shape == [ACTION_DIM],
            "xvla action feature must be the {ACTION_DIM}-dimensional ee6d vector"
        );
        let image = self
            .client_image_features()
            .next()
            .context("xvla requires at least one camera")?;
        ensure!(
            image.1.shape.len() == 3 && image.1.shape[0] == vision.in_channels,
            "xvla cameras must be CHW"
        );
        for (name, feature) in self.client_image_features() {
            ensure!(
                feature.shape.len() == 3
                    && feature.shape[0] == vision.in_channels
                    && feature.shape[1] == feature.shape[2],
                "camera {name} must be square CHW"
            );
        }
        Ok(())
    }
}

pub(super) fn parse(path: &Path) -> Result<XvlaConfig> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let config: XvlaConfig = serde_json::from_slice(&bytes)
        .with_context(|| format!("parsing xvla config {}", path.display()))?;
    config.validate()?;
    Ok(config)
}
