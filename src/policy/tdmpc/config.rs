//! 官方 TD-MPC checkpoint 配置与本端口的运行时约束。

use std::{collections::HashMap, fmt, path::Path};

use crate::policy::PolicyKind;
use anyhow::{Context, Result, ensure};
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

fn ordered_features<'de, D>(
    deserializer: D,
) -> std::result::Result<Vec<(String, PolicyFeature)>, D::Error>
where
    D: Deserializer<'de>,
{
    struct FeaturesVisitor;
    impl<'de> Visitor<'de> for FeaturesVisitor {
        type Value = Vec<(String, PolicyFeature)>;
        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("an ordered feature object")
        }
        fn visit_map<A: MapAccess<'de>>(
            self,
            mut map: A,
        ) -> std::result::Result<Self::Value, A::Error> {
            let mut features = Vec::new();
            while let Some((name, feature)) = map.next_entry::<String, PolicyFeature>()? {
                if features
                    .iter()
                    .any(|(key, _): &(String, PolicyFeature)| key == &name)
                {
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

/// 推理有关字段与官方配置同名；训练与优化器选项不影响推理。
#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub(super) struct TdmpcConfig {
    #[serde(rename = "type")]
    pub policy_type: String,
    #[serde(deserialize_with = "ordered_features")]
    pub input_features: Vec<(String, PolicyFeature)>,
    #[serde(deserialize_with = "ordered_features")]
    pub output_features: Vec<(String, PolicyFeature)>,
    pub n_obs_steps: usize,
    pub n_action_repeats: usize,
    pub horizon: usize,
    pub n_action_steps: usize,
    pub image_encoder_hidden_dim: usize,
    pub state_encoder_hidden_dim: usize,
    pub latent_dim: usize,
    pub q_ensemble_size: usize,
    pub mlp_dim: usize,
    pub discount: f64,
    pub use_mpc: bool,
    pub cem_iterations: usize,
    pub max_std: f32,
    pub min_std: f32,
    pub n_gaussian_samples: usize,
    pub n_pi_samples: usize,
    pub uncertainty_regularizer_coeff: f32,
    pub n_elites: usize,
    pub elite_weighting_temperature: f32,
    pub gaussian_mean_momentum: f32,
    pub normalization_mapping: HashMap<String, String>,
}

impl Default for TdmpcConfig {
    fn default() -> Self {
        Self {
            policy_type: PolicyKind::Tdmpc.as_str().into(),
            input_features: Vec::new(),
            output_features: Vec::new(),
            n_obs_steps: 1,
            n_action_repeats: 2,
            horizon: 5,
            n_action_steps: 1,
            image_encoder_hidden_dim: 32,
            state_encoder_hidden_dim: 256,
            latent_dim: 50,
            q_ensemble_size: 5,
            mlp_dim: 512,
            discount: 0.9,
            use_mpc: true,
            cem_iterations: 6,
            max_std: 2.0,
            min_std: 0.05,
            n_gaussian_samples: 512,
            n_pi_samples: 51,
            uncertainty_regularizer_coeff: 1.0,
            n_elites: 50,
            elite_weighting_temperature: 0.5,
            gaussian_mean_momentum: 0.1,
            normalization_mapping: HashMap::new(),
        }
    }
}

impl TdmpcConfig {
    pub fn image_feature(&self) -> Option<(&str, &PolicyFeature)> {
        self.input_features
            .iter()
            .find(|(_, feature)| feature.feature_type == "VISUAL")
            .map(|(name, feature)| (name.as_str(), feature))
    }

    pub fn state_feature(&self) -> Option<&PolicyFeature> {
        self.input_features
            .iter()
            .find(|(_, feature)| feature.feature_type == "STATE")
            .map(|(_, feature)| feature)
    }

    pub fn state_dim(&self) -> usize {
        self.state_feature().map_or(0, |f| f.shape[0])
    }

    pub fn action_dim(&self) -> usize {
        self.action_feature().map_or(0, |f| f.shape[0])
    }

    pub fn action_feature(&self) -> Option<&PolicyFeature> {
        self.output_features
            .iter()
            .find(|(name, feature)| name == "action" && feature.feature_type == "ACTION")
            .map(|(_, feature)| feature)
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.policy_type == PolicyKind::Tdmpc.as_str(),
            "config type must be tdmpc"
        );
        let action = self
            .action_feature()
            .context("tdmpc requires an ACTION output feature")?;
        ensure!(
            action.shape.len() == 1 && action.shape[0] > 0,
            "action feature must be a non-empty vector"
        );
        ensure!(
            self.n_obs_steps == 1,
            "tdmpc supports a single observation step"
        );
        ensure!(
            self.horizon > 0 && self.n_action_steps > 0 && self.n_action_steps <= self.horizon,
            "invalid planning horizon or action steps"
        );
        if self.n_action_steps > 1 {
            ensure!(
                self.n_action_repeats == 1,
                "n_action_steps > 1 requires n_action_repeats = 1"
            );
        }
        ensure!(
            self.n_gaussian_samples > 0,
            "n_gaussian_samples must be positive"
        );
        ensure!(
            self.n_elites > 0 && self.n_elites <= self.n_gaussian_samples + self.n_pi_samples,
            "n_elites exceeds the sample count"
        );
        ensure!(self.cem_iterations > 0, "cem_iterations must be positive");
        ensure!(
            self.max_std > self.min_std && self.min_std > 0.0,
            "invalid planner noise bounds"
        );
        ensure!(
            self.discount > 0.0 && self.discount < 1.0,
            "discount must be in (0, 1)"
        );
        ensure!(
            self.elite_weighting_temperature > 0.0,
            "elite weighting temperature must be positive"
        );
        ensure!(
            self.gaussian_mean_momentum >= 0.0 && self.gaussian_mean_momentum < 1.0,
            "gaussian mean momentum must be in [0, 1)"
        );
        ensure!(
            matches!(
                self.normalization_mapping
                    .get("ACTION")
                    .map_or("MIN_MAX", String::as_str),
                "MIN_MAX"
            ),
            "TD-MPC requires MIN_MAX action normalization"
        );
        if let Some((name, image)) = self.image_feature() {
            ensure!(
                image.shape.len() == 3 && image.shape[0] == 3 && image.shape[1] == image.shape[2],
                "camera {name} must be square CHW with three channels"
            );
            ensure!(
                self.input_features
                    .iter()
                    .filter(|(_, feature)| feature.feature_type == "VISUAL")
                    .count()
                    == 1,
                "tdmpc supports at most one camera"
            );
        }
        ensure!(
            self.state_feature().is_some(),
            "tdmpc requires observation.state"
        );
        ensure!(
            self.state_dim() > 0 && self.latent_dim > 0 && self.mlp_dim > 0,
            "invalid encoder dimensions"
        );
        ensure!(
            self.q_ensemble_size >= 2,
            "tdmpc requires at least two Q functions"
        );
        ensure!(
            self.use_mpc,
            "use_mpc=false is not supported; use MPPI planning"
        );
        Ok(())
    }
}

pub(super) fn parse(path: &Path) -> Result<TdmpcConfig> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let config: TdmpcConfig = serde_json::from_slice(&bytes)
        .with_context(|| format!("parsing tdmpc config {}", path.display()))?;
    config.validate()?;
    Ok(config)
}
