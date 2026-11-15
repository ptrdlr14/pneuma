//! 官方 SmolVLA checkpoint 配置与本端口的运行时约束。

use std::{collections::HashMap, fmt};

use crate::policy::PolicyKind;
use serde::{
    Deserialize, Deserializer,
    de::{MapAccess, Visitor},
};

/// 特征形状沿用 checkpoint 的 CHW / 向量约定。
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
pub(super) struct PolicyFeature {
    #[serde(rename = "type")]
    pub feature_type: String,
    pub shape: Vec<usize>,
}

// 不经过 serde_json::Value，避免未启用 preserve_order 时相机顺序被排序。
fn ordered_features<'de, D>(
    deserializer: D,
) -> std::result::Result<Vec<(String, PolicyFeature)>, D::Error>
where
    D: Deserializer<'de>,
{
    struct FeaturesVisitor;
    impl<'de> Visitor<'de> for FeaturesVisitor {
        type Value = Vec<(String, PolicyFeature)>;
        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("an ordered feature object")
        }
        fn visit_map<A: MapAccess<'de>>(
            self,
            mut map: A,
        ) -> std::result::Result<Self::Value, A::Error> {
            let mut features = Vec::new();
            while let Some((name, feature)) = map.next_entry::<String, PolicyFeature>()? {
                if features.iter().any(|(key, _)| key == &name) {
                    return Err(serde::de::Error::custom(format!(
                        "duplicate feature {name}"
                    )));
                }
                features.push((name, feature));
            }
            Ok(features)
        }
    }
    deserializer.deserialize_map(FeaturesVisitor)
}

/// 推理有关字段与官方配置同名；训练、Hub 发布选项不影响推理。
#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub(super) struct SmolVlaConfig {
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
    pub max_state_dim: usize,
    pub max_action_dim: usize,
    /// 官方顺序为 width、height；None 表示不缩放。
    pub resize_imgs_with_padding: Option<[usize; 2]>,
    pub empty_cameras: usize,
    pub adapt_to_pi_aloha: bool,
    pub use_delta_joint_actions_aloha: bool,
    pub tokenizer_max_length: usize,
    pub num_steps: usize,
    pub use_cache: bool,
    pub vlm_model_name: String,
    pub load_vlm_weights: bool,
    pub add_image_special_tokens: bool,
    pub attention_mode: String,
    pub prefix_length: i64,
    pub pad_language_to: String,
    pub num_expert_layers: i64,
    pub num_vlm_layers: i64,
    pub self_attn_every_n_layers: i64,
    pub expert_width_multiplier: f64,
    pub min_period: f64,
    pub max_period: f64,
    pub rtc_config: Option<serde_json::Value>,
}

impl Default for SmolVlaConfig {
    fn default() -> Self {
        Self {
            policy_type: PolicyKind::Smolvla.as_str().into(),
            input_features: Vec::new(),
            output_features: Vec::new(),
            n_obs_steps: 1,
            chunk_size: 50,
            n_action_steps: 50,
            normalization_mapping: [
                ("VISUAL", "IDENTITY"),
                ("STATE", "MEAN_STD"),
                ("ACTION", "MEAN_STD"),
            ]
            .into_iter()
            .map(|(k, v)| (k.into(), v.into()))
            .collect(),
            max_state_dim: 32,
            max_action_dim: 32,
            resize_imgs_with_padding: Some([512, 512]),
            empty_cameras: 0,
            adapt_to_pi_aloha: false,
            use_delta_joint_actions_aloha: false,
            tokenizer_max_length: 48,
            num_steps: 10,
            use_cache: true,
            vlm_model_name: concat!("HuggingFaceTB/", "SmolVLM2-500M-Video-Instruct").into(),
            load_vlm_weights: false,
            add_image_special_tokens: false,
            attention_mode: "cross_attn".into(),
            prefix_length: -1,
            pad_language_to: "longest".into(),
            num_expert_layers: -1,
            num_vlm_layers: 16,
            self_attn_every_n_layers: 2,
            expert_width_multiplier: 0.75,
            min_period: 0.004,
            max_period: 4.0,
            rtc_config: None,
        }
    }
}

impl SmolVlaConfig {
    pub fn image_features(&self) -> impl Iterator<Item = (&str, &PolicyFeature)> {
        self.input_features
            .iter()
            .filter(|(_, f)| f.feature_type == "VISUAL")
            .map(|(n, f)| (n.as_str(), f))
    }
    pub fn state_dim(&self) -> usize {
        self.input_features
            .iter()
            .find(|(n, _)| n == "observation.state")
            .map_or(0, |(_, f)| f.shape[0])
    }
    pub fn action_dim(&self) -> usize {
        self.output_features
            .iter()
            .find(|(n, _)| n == "action")
            .map_or(0, |(_, f)| f.shape[0])
    }
}
