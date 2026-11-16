//! TOML 部署配置与完整性校验；CLI 在加载后直接覆盖常用启动字段。

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use burn::tensor::Device;
#[cfg(feature = "cuda")]
use burn::tensor::DeviceIndex;
#[cfg(feature = "metal")]
use burn::tensor::DeviceKind;
use serde::Deserialize;

use crate::contract::FeatureSpec;
use crate::policy::PolicyKind;
use crate::protocol::{Capabilities, deployment_prefix};

/// 把 CLI / TOML 的设备字符串解析成 Burn 运行时设备。
///
/// `auto` 交给 Burn 在已编译后端中按 GPU 优先顺序选择，并读取 `BURN_DEVICE`；
/// `cuda` 使用后端默认卡，`cuda:N` 指定硬件序号。
/// GPU 后端须在构建时启用对应 Cargo feature；未编译的后端返回明确错误。
pub fn parse_device(value: &str) -> Result<Device> {
    let (kind, index) = match value.split_once(':') {
        Some((kind, index)) => {
            // `cuda:` 写了冒号却没给序号，多半是笔误；当成 `cuda` 会跑到非预期的卡上。
            ensure!(!index.is_empty(), "device index is empty in {value:?}");
            (kind, Some(index))
        }
        None => (value, None),
    };
    let index = index
        .map(|index| {
            index
                .parse::<usize>()
                .with_context(|| format!("invalid device index in {value:?}"))
        })
        .transpose()?;
    match kind {
        "auto" => {
            ensure!(index.is_none(), "auto does not accept an index: {value:?}");
            Ok(Device::default())
        }
        "flex" => {
            ensure!(index.is_none(), "flex does not accept an index: {value:?}");
            Ok(Device::flex())
        }
        "metal" => {
            ensure!(index.is_none(), "metal does not accept an index: {value:?}");
            metal()
        }
        "cuda" => cuda(index),
        other => anyhow::bail!(
            "unknown device {other:?}; compiled backends: {}",
            compiled_backends()
        ),
    }
}

/// 未编译后端的统一错误；提示对应的重建命令。
#[cfg(any(not(feature = "metal"), not(feature = "cuda")))]
fn not_compiled(backend: &str) -> anyhow::Error {
    anyhow::anyhow!("{backend} backend is not compiled; rebuild with --features {backend}")
}

/// 当前二进制包含的后端，用于未知设备的错误信息。
fn compiled_backends() -> String {
    let names: &[&str] = &[
        "flex",
        #[cfg(feature = "metal")]
        "metal",
        #[cfg(feature = "cuda")]
        "cuda",
    ];
    names.join(", ")
}

#[cfg(feature = "metal")]
fn metal() -> Result<Device> {
    Ok(Device::metal(DeviceKind::default()))
}

#[cfg(not(feature = "metal"))]
fn metal() -> Result<Device> {
    Err(not_compiled("metal"))
}

#[cfg(feature = "cuda")]
fn cuda(index: Option<usize>) -> Result<Device> {
    Ok(Device::cuda(
        index.map_or(DeviceIndex::Default, DeviceIndex::Specified),
    ))
}

#[cfg(not(feature = "cuda"))]
fn cuda(_index: Option<usize>) -> Result<Device> {
    Err(not_compiled("cuda"))
}

/// 推理权重精度。参数、常量与激活共用同一 dtype。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelDType {
    #[default]
    F32,
    Bf16,
}

impl ModelDType {
    /// Burn 的浮点 dtype。
    pub fn to_burn(self) -> burn::tensor::DType {
        match self {
            Self::F32 => burn::tensor::DType::F32,
            Self::Bf16 => burn::tensor::DType::BF16,
        }
    }
}

impl std::fmt::Display for ModelDType {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::F32 => "f32",
            Self::Bf16 => "bf16",
        })
    }
}

/// 解析 CLI / TOML 的 dtype 字符串；只接受 `f32` 与 `bf16`。
pub fn parse_dtype(value: &str) -> Result<ModelDType> {
    match value {
        "f32" => Ok(ModelDType::F32),
        "bf16" => Ok(ModelDType::Bf16),
        other => anyhow::bail!("unknown dtype {other:?}; expected f32 or bf16"),
    }
}

/// 供 TOML 字段使用的反序列化入口；Burn `Device` 本身没有 serde 实现。
fn deserialize_device<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<Device, D::Error> {
    let value = String::deserialize(deserializer)?;
    parse_device(&value).map_err(serde::de::Error::custom)
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelConfig {
    pub policy: PolicyKind,
    #[serde(default)]
    pub repo_or_path: PathBuf,
    #[serde(default, deserialize_with = "deserialize_device")]
    pub device: Device,
    /// 推理精度；默认 f32。bf16 需要后端支持。
    #[serde(default)]
    pub dtype: ModelDType,
}

#[derive(Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ExecutionConfig {
    pub supported_modes: Vec<String>,
    pub action_fps: f64,
    pub action_deadline_s: f64,
    pub idle_timeout_s: f64,
    pub warmup_calls: usize,
    /// 模型策略从 checkpoint 读取；zero 必须显式给出预测步数。
    pub prediction_steps: Option<u64>,
    pub n_action_steps: Option<u64>,
}

impl Default for ExecutionConfig {
    fn default() -> Self {
        Self {
            supported_modes: vec!["chunk".into()],
            action_fps: 30.0,
            action_deadline_s: 5.0,
            idle_timeout_s: 10.0,
            warmup_calls: 2,
            prediction_steps: None,
            n_action_steps: None,
        }
    }
}

#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ZenohConfig {
    pub mode: String,
    pub listen_endpoints: Vec<String>,
    pub connect_endpoints: Vec<String>,
    pub config_file: Option<PathBuf>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ServerConfig {
    pub deployment: String,
    pub semantics: String,
    pub model: ModelConfig,
    #[serde(default)]
    pub execution: ExecutionConfig,
    pub zenoh: ZenohConfig,
    pub features: Vec<FeatureSpec>,
    pub action_feature: FeatureSpec,
    /// zero 的固定身份；模型策略未指定时由策略名与本地 checkpoint 路径派生。
    #[serde(default)]
    pub artifact_identity: Option<String>,
}

impl ServerConfig {
    /// 读取部署文件；CLI 覆盖完成后由调用方校验最终配置。
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("reading config {}", path.display()))?;
        Self::parse(&text).with_context(|| format!("loading config {}", path.display()))
    }

    fn parse(text: &str) -> Result<Self> {
        let document: toml::Value = toml::from_str(text).context("parsing TOML")?;
        // FeatureSpec 在线协议上允许默认值；配置入口另行严格检查字段拼写。
        for feature in document
            .get("features")
            .and_then(toml::Value::as_array)
            .into_iter()
            .flatten()
            .chain(document.get("action_feature"))
        {
            let fields = feature.as_table().context("feature must be a table")?;
            for key in fields.keys() {
                ensure!(
                    ["name", "shape", "dtype", "kind", "names", "semantics"]
                        .contains(&key.as_str()),
                    "unknown feature field {key}"
                );
            }
        }
        document.try_into().context("deserializing server config")
    }

    pub fn validate(&self) -> Result<()> {
        deployment_prefix(&self.deployment)?;
        ensure!(!self.semantics.trim().is_empty(), "semantics is required");
        let execution = &self.execution;
        ensure!(
            execution.supported_modes == ["chunk"],
            "execution.supported_modes must be [\"chunk\"]"
        );
        for (name, value) in [
            ("action_fps", execution.action_fps),
            ("action_deadline_s", execution.action_deadline_s),
            ("idle_timeout_s", execution.idle_timeout_s),
        ] {
            ensure!(
                value.is_finite() && value > 0.0,
                "execution.{name} must be finite and positive"
            );
        }
        ensure!(
            execution.warmup_calls > 0,
            "execution.warmup_calls must be positive"
        );
        self.validate_features()?;
        match self.model.policy {
            PolicyKind::Zero => ensure!(
                execution.prediction_steps.is_some(),
                "zero requires execution.prediction_steps"
            ),
            PolicyKind::Act
            | PolicyKind::Smolvla
            | PolicyKind::Tdmpc
            | PolicyKind::Pi0
            | PolicyKind::Pi0Fast
            | PolicyKind::Pi05
            | PolicyKind::VlaJepa
            | PolicyKind::Vqbet
            | PolicyKind::Diffusion
            | PolicyKind::Cosmos3Edge
            | PolicyKind::Xvla => {
                ensure!(
                    !self.model.repo_or_path.as_os_str().is_empty(),
                    "model policy requires model.repo_or_path"
                );
                ensure!(
                    execution.prediction_steps.is_none(),
                    "prediction_steps comes from checkpoint; use execution.n_action_steps to limit execution"
                );
            }
        }
        if let Some(steps) = execution.prediction_steps {
            ensure!(steps > 0, "execution.prediction_steps must be positive");
        }
        if let Some(steps) = execution.n_action_steps {
            ensure!(steps > 0, "execution.n_action_steps must be positive");
            if let Some(prediction) = execution.prediction_steps {
                ensure!(
                    steps <= prediction,
                    "execution.n_action_steps exceeds prediction_steps"
                );
            }
        }
        ensure!(
            matches!(self.zenoh.mode.as_str(), "peer" | "client"),
            "zenoh.mode must be peer or client"
        );
        ensure!(
            !self.zenoh.listen_endpoints.is_empty() || !self.zenoh.connect_endpoints.is_empty(),
            "explicit Zenoh endpoints are required"
        );
        ensure!(
            self.zenoh.mode != "client"
                || (self.zenoh.listen_endpoints.is_empty()
                    && !self.zenoh.connect_endpoints.is_empty()),
            "Zenoh client mode requires connect endpoints and cannot listen"
        );
        ensure!(
            self.zenoh
                .listen_endpoints
                .iter()
                .chain(&self.zenoh.connect_endpoints)
                .all(|e| !e.trim().is_empty()),
            "Zenoh endpoints must not be empty"
        );
        Ok(())
    }

    fn validate_features(&self) -> Result<()> {
        ensure!(!self.features.is_empty(), "features must not be empty");
        let mut names = std::collections::HashSet::new();
        for feature in &self.features {
            ensure!(
                names.insert(&feature.name),
                "duplicate feature {}",
                feature.name
            );
        }
        for feature in self.features.iter().chain([&self.action_feature]) {
            ensure!(
                !feature.name.is_empty()
                    && !feature.shape.is_empty()
                    && feature.shape.iter().all(|&d| d > 0),
                "invalid feature name/shape: {}",
                feature.name
            );
            ensure!(
                crate::codec::dtype_size(&feature.dtype).is_some(),
                "unsupported dtype {}",
                feature.dtype
            );
            ensure!(
                !feature.semantics.is_empty(),
                "feature {} requires semantics",
                feature.name
            );
            ensure!(
                feature.names.is_empty()
                    || (feature.shape.len() == 1 && feature.names.len() as u64 == feature.shape[0]),
                "feature {} component names differ from shape",
                feature.name
            );
            ensure!(
                matches!(feature.kind.as_str(), "tensor" | "rgb"),
                "unsupported feature kind {}",
                feature.kind
            );
            if feature.kind == "rgb" {
                ensure!(
                    feature.dtype == "uint8" && feature.shape.len() == 3 && feature.shape[2] == 3,
                    "RGB feature {} must be H×W×3 uint8",
                    feature.name
                );
            }
        }
        ensure!(
            self.action_feature.name == "action"
                && self.action_feature.kind == "tensor"
                && self.action_feature.dtype == "float32"
                && self.action_feature.shape.len() == 1,
            "action_feature must be a one-dimensional float32 action tensor"
        );
        Ok(())
    }

    pub fn capabilities(&self, prediction_steps: u64, execution_steps: u64) -> Capabilities {
        Capabilities {
            modes: self.execution.supported_modes.clone(),
            prediction_steps,
            execution_steps,
            action_interval: 1.0 / self.execution.action_fps,
            features: self.features.clone(),
            action_feature: self.action_feature.clone(),
            language: false,
            training_max_delay: 0,
            rtc_horizon: 0,
            current_observation_only: true,
            retains_session_state: true,
            action_representation: "canonical".into(),
            model_action_dim: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const SO101: &str = include_str!("../examples/so101.toml");
    const ALOHA: &str = include_str!("../examples/aloha_sim.toml");
    const VQBET: &str = include_str!("../examples/vqbet_pusht.toml");

    #[test]
    fn examples_preserve_contract() {
        let config = ServerConfig::parse(SO101).unwrap();
        config.validate().unwrap();
        let caps = config.capabilities(50, 16);
        assert_eq!(caps.action_feature.shape, [6]);
        assert_eq!(caps.features[1].name, "observation.images.front");
        assert_eq!(caps.action_interval, 1.0 / 30.0);
        let config = ServerConfig::parse(ALOHA).unwrap();
        config.validate().unwrap();
        assert_eq!(config.action_feature.shape, [14]);
        assert_eq!(config.execution.action_fps, 50.0);
        let config = ServerConfig::parse(VQBET).unwrap();
        config.validate().unwrap();
        assert_eq!(config.action_feature.shape, [2]);
    }

    #[test]
    fn rejects_invalid_values_unknown_fields_and_incompatible_steps() {
        for (key, value) in [
            ("execution.action_fps", toml::Value::Integer(0)),
            ("execution.action_fps", toml::Value::Float(f64::NAN)),
            ("execution.action_fps", toml::Value::String("abc".into())),
            ("execution.n_action_steps", toml::Value::Integer(51)),
            ("execution.warmup_calls", toml::Value::Integer(0)),
            ("model.device", toml::Value::String("vulkan".into())),
            ("zenoh.mode", toml::Value::String("router".into())),
            ("execution.typo", toml::Value::Integer(1)),
        ] {
            let (section, field) = key.split_once('.').unwrap();
            let mut document: toml::Value = toml::from_str(SO101).unwrap();
            document[section]
                .as_table_mut()
                .unwrap()
                .insert(field.into(), value);
            let error = ServerConfig::parse(&toml::to_string(&document).unwrap())
                .and_then(|config| config.validate())
                .unwrap_err();
            assert!(format!("{error:#}").contains(field), "{key}: {error:#}");
        }
        assert!(ServerConfig::parse(&SO101.replace("shape = [6]", "shpae = [6]")).is_err());
    }

    #[test]
    fn device_parses_pytorch_style_cuda_index() {
        // 与 PyTorch 同一套写法：无后缀由后端自选，`:N` 指定硬件序号。
        assert_eq!(parse_device("flex").unwrap(), Device::flex());
        assert!(parse_device("auto").is_ok());
        #[cfg(feature = "cuda")]
        {
            assert_eq!(
                parse_device("cuda").unwrap(),
                Device::cuda(DeviceIndex::Default)
            );
            assert_eq!(parse_device("cuda:7").unwrap(), Device::cuda(7));
            assert_eq!(parse_device("cuda:0").unwrap(), Device::cuda(0));
        }
        // 无效写法要报错，不能被当成 auto 静默通过。
        for bad in [
            "vulkan", "cuda:", "cuda:x", "cuda:-1", "cuda:1:2", "CUDA:7", "flex:0", "auto:0",
        ] {
            assert!(parse_device(bad).is_err(), "{bad} must be rejected");
        }
    }

    #[test]
    fn uncompiled_backends_name_the_feature() {
        #[cfg(not(feature = "cuda"))]
        assert!(
            format!("{:#}", parse_device("cuda").unwrap_err()).contains("--features cuda"),
            "cuda must name its build feature"
        );
        #[cfg(not(feature = "metal"))]
        assert!(
            format!("{:#}", parse_device("metal").unwrap_err()).contains("--features metal"),
            "metal must name its build feature"
        );
    }

    #[test]
    fn dtype_parses_and_defaults_to_f32() {
        assert_eq!(parse_dtype("f32").unwrap(), ModelDType::F32);
        assert_eq!(parse_dtype("bf16").unwrap(), ModelDType::Bf16);
        assert!(parse_dtype("fp16").is_err());
        let default = ServerConfig::parse(SO101).expect("default dtype");
        assert_eq!(default.model.dtype, ModelDType::F32);
        let bf16 = ServerConfig::parse(
            &SO101.replace("device = \"auto\"", "device = \"auto\"\ndtype = \"bf16\""),
        )
        .expect("dtype=bf16 must parse");
        assert_eq!(bf16.model.dtype, ModelDType::Bf16);
    }

    #[test]
    #[cfg(feature = "cuda")]
    fn toml_accepts_cuda_index() {
        let config =
            ServerConfig::parse(&SO101.replace("device = \"auto\"", "device = \"cuda:7\""))
                .expect("device=cuda:7 must parse");
        assert_eq!(config.model.device, Device::cuda(7));
    }

    /// bf16 自检：配置设备默认 dtype 后，tensor 与矩阵乘保持 bf16。
    /// 运行：`cargo test -- --ignored bf16_device_runs_a_matmul --nocapture`
    #[test]
    #[ignore = "修改设备默认 dtype，需单独运行"]
    fn bf16_device_runs_a_matmul() {
        use burn::tensor::{DType, Tensor};

        let mut device = Device::flex();
        device
            .configure(burn::tensor::DeviceConfig::default().float_dtype(DType::BF16))
            .expect("configure bf16");
        assert_eq!(crate::policy::model_dtype(&device), DType::BF16);
        let product = Tensor::<2>::ones([2, 3], &device).matmul(Tensor::<2>::ones([3, 2], &device));
        assert_eq!(product.dtype(), DType::BF16);
    }

    /// 后端真机自检：解析 `PNEUMA_DEVICE`（默认 `cuda`），建设备并跑一次矩阵乘。
    /// 运行：`PNEUMA_DEVICE=cuda:0 cargo test --features cuda -- --ignored device_backend_runs_a_matmul --nocapture`
    #[test]
    #[ignore = "需要真实设备；用 PNEUMA_DEVICE 指定后端"]
    fn device_backend_runs_a_matmul() {
        use burn::tensor::Tensor;

        let text = std::env::var("PNEUMA_DEVICE").unwrap_or_else(|_| "cuda".into());
        let device = parse_device(&text).unwrap_or_else(|e| panic!("PNEUMA_DEVICE={text}: {e}"));

        // 全 1 的 [2,3] 乘全 2 的 [3,2]，每个元素应为 3×2 = 6。
        let a = Tensor::<2>::ones([2, 3], &device);
        let b = Tensor::<2>::ones([3, 2], &device) * 2.0;
        let got = a.matmul(b).into_data().try_to_vec::<f32>().unwrap();
        assert_eq!(got, vec![6.0; 4], "{text}");
    }
}
