//! 策略只处理模型坐标下的 batch；数据转换与执行生命周期由调用方组合。

pub mod act;
pub mod cosmos3;
pub mod diffusion;
pub mod pi0;
pub mod pi05;
pub mod smolvla;
pub mod tdmpc;
pub mod vla_jepa;
pub mod vqbet;
pub mod xvla;
pub mod zero;

use std::fmt;
use std::str::FromStr;

use anyhow::{Context, Result};
use burn::tensor::{DType, Device, Shape, Tensor, TensorData};
use serde::{Deserialize, Serialize};

use crate::processor::Batch;

/// 设备当前的默认浮点 dtype。部署阶段按 `model.dtype` 配置；未配置时为后端默认值。
pub fn model_dtype(device: &Device) -> DType {
    device.settings().float_dtype.into()
}

/// 用 f32 主机数据构建设备 tensor，并按设备默认浮点 dtype 落盘。
///
/// 模型参数与常量必须保持同一 dtype。权重导入同样使用 [`model_dtype`]。
pub fn float_tensor<const D: usize>(
    values: Vec<f32>,
    shape: impl Into<Shape>,
    device: &Device,
) -> Tensor<D> {
    let tensor: Tensor<D> = Tensor::from_data(TensorData::new(values, shape), device);
    tensor.cast(model_dtype(device))
}

/// 把管线产生的 f32 tensor 转成模型 dtype；输出侧再用 `cast(DType::F32)` 转回。
pub fn to_model_dtype<const D: usize>(tensor: Tensor<D>, device: &Device) -> Tensor<D> {
    tensor.cast(model_dtype(device))
}

/// 把模型构造期常量的 f32 值按 checkpoint 精度取整。
///
/// 官方 Gemma 的非持久缓冲（嵌入缩放、RoPE 逆频率）在 bf16 模型中先取整到 bf16，
/// 权重上采到 f32 推理时仍保留该值。未知精度按原值返回。
pub fn checkpoint_constant(value: f32, dtype: &str) -> f32 {
    if dtype == "bfloat16" {
        let bits = value.to_bits();
        let bias = 0x7fff + ((bits >> 16) & 1);
        f32::from_bits(bits.wrapping_add(bias) & 0xffff_0000)
    } else {
        value
    }
}

/// 策略类型：部署配置的 `policy` 与 checkpoint 清单的 `policy_kind` 共用。
///
/// 字符串形式同时是 LeRobot checkpoint 的 `type` 取值，因此只在一处定义。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PolicyKind {
    Zero,
    Act,
    Smolvla,
    Tdmpc,
    Pi0,
    Pi0Fast,
    Pi05,
    VlaJepa,
    Vqbet,
    Diffusion,
    Cosmos3Edge,
    Xvla,
}

impl PolicyKind {
    /// 全部取值，供字符串解析与命令行帮助枚举。
    pub const ALL: [PolicyKind; 12] = [
        PolicyKind::Zero,
        PolicyKind::Act,
        PolicyKind::Smolvla,
        PolicyKind::Tdmpc,
        PolicyKind::Pi0,
        PolicyKind::Pi0Fast,
        PolicyKind::Pi05,
        PolicyKind::VlaJepa,
        PolicyKind::Vqbet,
        PolicyKind::Diffusion,
        PolicyKind::Cosmos3Edge,
        PolicyKind::Xvla,
    ];

    /// checkpoint 与配置中使用的固定拼写。
    pub const fn as_str(self) -> &'static str {
        match self {
            PolicyKind::Zero => "zero",
            PolicyKind::Act => "act",
            PolicyKind::Smolvla => "smolvla",
            PolicyKind::Tdmpc => "tdmpc",
            PolicyKind::Pi0 => "pi0",
            PolicyKind::Pi0Fast => "pi0_fast",
            PolicyKind::Pi05 => "pi05",
            PolicyKind::VlaJepa => "vla_jepa",
            PolicyKind::Vqbet => "vqbet",
            PolicyKind::Diffusion => "diffusion",
            PolicyKind::Cosmos3Edge => "cosmos3_edge",
            PolicyKind::Xvla => "xvla",
        }
    }
}

impl fmt::Display for PolicyKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

impl FromStr for PolicyKind {
    type Err = anyhow::Error;

    fn from_str(value: &str) -> Result<Self> {
        Self::ALL
            .into_iter()
            .find(|kind| kind.as_str() == value)
            .with_context(|| format!("unknown policy type {value:?}"))
    }
}

/// 生成标准正态噪声；Box-Muller 变换，种子来自当前时间。
///
/// 推理没有固定随机源要求，但必须避免低熵种子。
pub fn random_noise<const D: usize>(shape: [usize; D], device: &Device) -> Tensor<D> {
    let count = shape.iter().product::<usize>();
    let mut state = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0x9e37_79b9_7f4a_7c15, |time| time.as_nanos() as u64)
        | 1;
    let mut uniform = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    let mut values = Vec::with_capacity(count);
    while values.len() < count {
        let first = uniform();
        let second = uniform();
        let radius = (-2.0 * first.ln()).sqrt();
        let angle = std::f64::consts::TAU * second;
        values.push((radius * angle.cos()) as f32);
        if values.len() < count {
            values.push((radius * angle.sin()) as f32);
        }
    }
    Tensor::from_data(TensorData::new(values, shape), device)
}

/// 模型预测完整动作块，不拥有协议、动作播放队列或执行片段配置。
pub trait Policy: Send + Sync {
    fn predict(&self, batch: Batch) -> Result<Batch>;

    /// 清除跨请求状态；默认策略无状态，不需要覆盖。
    fn reset(&self) {}
}

#[cfg(test)]
mod tests {
    use super::PolicyKind;

    /// `as_str` 与 serde 派生必须给出同一套拼写；改名时这里会先失败。
    #[test]
    fn policy_kind_spelling_matches_serde() {
        for kind in PolicyKind::ALL {
            let text = kind.as_str();
            let encoded = serde_json::to_string(&kind).expect("serializing policy kind");
            assert_eq!(
                encoded,
                format!("{text:?}"),
                "serde spelling differs for {text}"
            );
            let decoded: PolicyKind =
                serde_json::from_str(&encoded).expect("deserializing policy kind");
            assert_eq!(decoded, kind);
            assert_eq!(text.parse::<PolicyKind>().expect("parsing"), kind);
        }
    }
}
