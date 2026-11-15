//! VQ-BeT checkpoint 配置解析与支持范围检查。

use std::collections::BTreeMap;

use anyhow::{Result, bail, ensure};
use serde::Deserialize;

#[derive(Clone, Debug, Deserialize)]
pub(super) struct VqbetFeature {
    #[serde(rename = "type")]
    pub kind: String,
    pub shape: Vec<usize>,
}

#[derive(Clone, Debug, Deserialize)]
pub(super) struct VqbetConfig {
    pub n_obs_steps: usize,
    pub n_action_pred_token: usize,
    pub action_chunk_size: usize,
    pub crop_shape: Option<[usize; 2]>,
    pub crop_is_random: bool,
    pub use_group_norm: bool,
    pub spatial_softmax_num_keypoints: usize,
    pub vqvae_n_embed: usize,
    pub vqvae_embedding_dim: usize,
    pub vqvae_enc_hidden_dim: usize,
    pub gpt_block_size: usize,
    pub gpt_input_dim: usize,
    pub gpt_output_dim: usize,
    pub gpt_n_layer: usize,
    pub gpt_n_head: usize,
    pub gpt_hidden_dim: usize,
    #[allow(dead_code)]
    pub dropout: f64,
    pub bet_softmax_temperature: f64,
    pub sequentially_select: bool,
    pub vision_backbone: String,
    pub input_features: BTreeMap<String, VqbetFeature>,
    pub output_features: BTreeMap<String, VqbetFeature>,
}

impl VqbetConfig {
    /// 只支持单相机、GroupNorm、联合码本选择的 VQ-BeT 变体。
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.vision_backbone == "resnet18",
            "only resnet18 VQ-BeT checkpoints are supported"
        );
        ensure!(
            self.use_group_norm,
            "VQ-BeT without use_group_norm needs BatchNorm running statistics"
        );
        ensure!(
            !self.sequentially_select,
            "sequentially_select=true is not supported"
        );
        ensure!(
            !self.crop_is_random || self.crop_shape.is_some(),
            "crop_is_random without crop_shape is invalid"
        );
        let (key, image) = self
            .image_feature()
            .ok_or_else(|| anyhow::anyhow!("VQ-BeT requires exactly one VISUAL input feature"))?;
        ensure!(
            self.input_features
                .values()
                .filter(|feature| feature.kind == "VISUAL")
                .count()
                == 1,
            "VQ-BeT supports exactly one camera; {key} is ambiguous"
        );
        ensure!(
            image.shape.len() == 3 && image.shape[0] == 3,
            "VQ-BeT camera must be CHW with three channels: {key}"
        );
        ensure!(
            self.state_feature().is_some(),
            "VQ-BeT requires observation.state"
        );
        ensure!(
            self.output_features
                .get("action")
                .is_some_and(|feature| feature.kind == "ACTION" && !feature.shape.is_empty()),
            "VQ-BeT requires an ACTION output feature"
        );
        ensure!(
            self.n_obs_steps > 0 && self.n_action_pred_token > 0 && self.action_chunk_size > 0,
            "observation and action token counts must be positive"
        );
        ensure!(
            self.gpt_hidden_dim.is_multiple_of(self.gpt_n_head) && self.gpt_n_head > 0,
            "gpt_hidden_dim must be divisible by gpt_n_head"
        );
        ensure!(
            self.gpt_input_dim == self.gpt_hidden_dim && self.gpt_output_dim == self.gpt_hidden_dim,
            "VQ-BeT GPT uses the same input, hidden and output width"
        );
        ensure!(
            self.gpt_block_size >= self.n_obs_steps * 3 + self.n_action_pred_token - 1,
            "gpt_block_size is smaller than the observation token count"
        );
        ensure!(
            self.vqvae_n_embed > 0 && self.vqvae_embedding_dim > 0,
            "codebook sizes must be positive"
        );
        ensure!(
            self.bet_softmax_temperature > 0.0,
            "bet_softmax_temperature must be positive"
        );
        let [height, width] = self.image_shape()[1..]
            .try_into()
            .map_err(|_| anyhow::anyhow!("camera must have height and width"))?;
        if let Some([crop_h, crop_w]) = self.crop_shape {
            ensure!(
                crop_h > 0 && crop_w > 0 && crop_h <= height && crop_w <= width,
                "crop_shape must fit inside the camera frame"
            );
            for size in [crop_h, crop_w] {
                let map = feature_map(size)?;
                ensure!(map > 0, "crop size {size} is too small for resnet18");
            }
        } else {
            for size in [height, width] {
                let map = feature_map(size)?;
                ensure!(map > 0, "image size {size} is too small for resnet18");
            }
        }
        Ok(())
    }

    pub fn image_feature(&self) -> Option<(&str, &VqbetFeature)> {
        self.input_features
            .iter()
            .find(|(_, feature)| feature.kind == "VISUAL")
            .map(|(name, feature)| (name.as_str(), feature))
    }

    pub fn state_feature(&self) -> Option<&VqbetFeature> {
        self.input_features
            .values()
            .find(|feature| feature.kind == "STATE")
    }

    pub fn image_shape(&self) -> [usize; 3] {
        let (_, feature) = self.image_feature().expect("validated VQ-BeT camera");
        [feature.shape[0], feature.shape[1], feature.shape[2]]
    }

    pub fn crop(&self) -> [usize; 2] {
        self.crop_shape
            .unwrap_or_else(|| self.image_shape()[1..].try_into().expect("camera size"))
    }

    pub fn state_dim(&self) -> usize {
        self.state_feature().expect("validated VQ-BeT state").shape[0]
    }

    pub fn action_dim(&self) -> usize {
        self.output_features["action"].shape[0]
    }
}

/// resnet18（conv1 7/2/3、maxpool 3/2/1、layer1..4 stride 1/2/2/2）的输出边长。
fn feature_map(mut size: usize) -> Result<usize> {
    for (kernel, stride, padding) in [
        (7, 2, 3),
        (3, 2, 1),
        (3, 1, 1),
        (3, 2, 1),
        (3, 2, 1),
        (3, 2, 1),
    ] {
        let padded = size
            .checked_add(2 * padding)
            .ok_or_else(|| anyhow::anyhow!("image size overflows padding"))?;
        if padded < kernel {
            bail!("image size {size} is smaller than kernel {kernel}");
        }
        size = (padded - kernel) / stride + 1;
    }
    Ok(size)
}
