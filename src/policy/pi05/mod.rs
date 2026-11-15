//! Burn 原生 π₀.₅：PaliGemma 前缀、Gemma 动作专家与 flow-matching Euler 推理。

mod config;
mod gemma;
mod model;
mod processing;
mod vision;

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use burn::tensor::{Device, Distribution, Tensor};
use burn_store::{
    FloatCastAdapter, ModuleAdapter, ModuleSnapshot, ModuleStore, PyTorchToBurnAdapter,
    SafetensorsStore,
};

use crate::contract::FeatureSpec;
use crate::policy::Policy;
use crate::processor::{Batch, Data};

use config::Pi05Config;
use model::Pi05Net;

pub struct Pi05Policy {
    model: Pi05Net,
    cfg: Pi05Config,
    device: Device,
    /// 官方 PaliGemma 只存 `lm_head`，`embed_tokens` 与之绑定。
    tied_embeddings: bool,
}

const EMBEDDINGS: &str = "paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight";

/// π₀.₅ 策略的构造配置。
///
/// 用 bon 生成具名 builder；`init` 只构建模型结构，
/// 权重由 LeRobot checkpoint 导入。
#[derive(Debug, bon::Builder)]
#[builder(start_fn = new)]
pub struct Pi05PolicyConfig {
    #[builder(into)]
    path: PathBuf,
    vlm_path: Option<PathBuf>,
    device: Device,
}

impl Pi05PolicyConfig {
    /// 解析 `config.json` 并构建未加载权重的策略。
    pub fn init(&self) -> Result<Pi05Policy> {
        let cfg = config::parse(&self.path.join("config.json"))?;
        let device = self.device.clone();
        let model = Pi05Net::init(&cfg, &device)?;
        Ok(Pi05Policy {
            model,
            cfg,
            device,
            tied_embeddings: true,
        })
    }

    pub fn import_configured(
        &self,
        features: &[FeatureSpec],
        action: &FeatureSpec,
    ) -> Result<(
        Pi05Policy,
        crate::processor::Pipeline,
        crate::processor::Pipeline,
        Vec<String>,
    )> {
        let cfg = config::parse(&self.path.join("config.json"))?;
        processing::validate_contract(&cfg, features, action)?;
        let tokenizer_dir = self
            .vlm_path
            .clone()
            .unwrap_or_else(|| self.path.join("vlm"));
        let (preprocessor, postprocessor) =
            processing::import_pipelines(&self.path, &cfg, &tokenizer_dir)?;
        let (policy, unused) = self.import_lerobot()?;
        Ok((policy, preprocessor, postprocessor, unused))
    }

    /// 转换边界导入 LeRobot 参数；未使用参数（专家 lm_head）留给 checkpoint 转换器保存。
    pub fn import_lerobot(&self) -> Result<(Pi05Policy, Vec<String>)> {
        let weights = self.path.join("model.safetensors");
        let names = tensor_names(&weights)?;
        let prefixed = names.iter().any(|name| name.starts_with("model."));
        let mut policy = self.init()?;
        policy.tied_embeddings =
            !names.contains(EMBEDDINGS) && !names.contains(&format!("model.{EMBEDDINGS}"));
        let mut store = SafetensorsStore::from_file(&weights)
            .with_from_adapter(PyTorchToBurnAdapter.chain(FloatCastAdapter::to(
                crate::policy::model_dtype(&self.device),
            )))
            .allow_partial(true);
        if prefixed {
            store = store.with_key_remapping(r"^model\.", "");
        }
        if policy.tied_embeddings {
            // 前缀可能已在上一条规则中移除，所以两种写法都接受。
            store = store.with_key_remapping(
                r"^(model\.)?paligemma_with_expert\.paligemma\.lm_head\.weight$",
                EMBEDDINGS,
            );
        }
        let keys = store.keys().context("listing pi05 safetensors keys")?;
        tracing::debug!(
            count = keys.len(),
            sample = ?keys.iter().take(3).collect::<Vec<_>>(),
            "pi05 safetensors keys"
        );
        let applied = policy
            .model
            .load_from(&mut store)
            .context("loading pi05 weights")?;
        ensure!(
            applied.missing.is_empty() && applied.errors.is_empty(),
            "incomplete pi05 weights: missing={:?} errors={:?}",
            applied.missing,
            applied.errors
        );
        tracing::info!(
            applied = applied.applied.len(),
            unused = applied.unused.len(),
            device = ?policy.device,
            "pi05 weights imported"
        );
        Ok((policy, applied.unused))
    }
}

impl Pi05Policy {
    pub fn horizon(&self) -> (u64, u64) {
        (self.cfg.chunk_size as u64, self.cfg.n_action_steps as u64)
    }

    pub fn device(&self) -> Device {
        self.device.clone()
    }
}

impl Policy for Pi05Policy {
    fn predict(&self, batch: Batch) -> Result<Batch> {
        self.predict_with_noise(batch, None)
    }
}

impl Pi05Policy {
    /// 推理主体；`noise` 为 `None` 时按标准正态采样，测试可用固定噪声。
    pub(super) fn predict_with_noise(
        &self,
        mut batch: Batch,
        noise: Option<Tensor<3>>,
    ) -> Result<Batch> {
        let tokens = match batch.take("observation.language.tokens")? {
            Data::Int2(tokens) => {
                ensure!(tokens.dims()[0] == 1, "pi05 requires one task sample");
                tokens.into_data().iter::<i64>().collect::<Vec<_>>()
            }
            _ => anyhow::bail!("pi05 requires prepared integer language tokens"),
        };
        let valid = match batch.take("observation.language.attention_mask")? {
            Data::Bool2(mask) => {
                ensure!(
                    mask.dims() == [1, tokens.len()],
                    "pi05 language mask shape differs from tokens"
                );
                mask.into_data().iter::<bool>().collect::<Vec<_>>()
            }
            _ => anyhow::bail!("pi05 requires prepared boolean language mask"),
        };
        let mut images = Vec::new();
        for (name, _) in self.cfg.image_features() {
            let image = batch.take(name)?.into_float4()?;
            ensure!(
                image.dims()[0] == 1,
                "pi05 requires one prepared image sample"
            );
            ensure!(
                image.dims()[1] == 3,
                "pi05 requires CHW camera input for {name}"
            );
            images.push(crate::policy::to_model_dtype(image, &self.device));
        }
        let noise = noise.unwrap_or_else(|| {
            Tensor::random(
                [1, self.cfg.chunk_size, self.cfg.max_action_dim],
                Distribution::Normal(0., 1.),
                &self.device,
            )
        });
        let noise = crate::policy::to_model_dtype(noise, &self.device);
        let action = self
            .model
            .sample(images, &tokens, &valid, noise, &self.cfg, &self.device)?;
        Ok(Batch {
            values: [(
                "action".into(),
                Data::Float3(action.cast(burn::tensor::DType::F32)),
            )]
            .into(),
            ..Batch::default()
        })
    }
}

/// 只读 safetensors 头部，判断绑定权重是否存在，不加载张量数据。
fn tensor_names(path: &Path) -> Result<std::collections::BTreeSet<String>> {
    use std::io::Read;
    let mut file =
        std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut length = [0u8; 8];
    file.read_exact(&mut length)
        .context("reading safetensors header length")?;
    let length = usize::try_from(u64::from_le_bytes(length))
        .context("safetensors header length overflow")?;
    ensure!(
        length > 0 && length <= 64 * 1024 * 1024,
        "invalid safetensors header length"
    );
    let mut header = vec![0u8; length];
    file.read_exact(&mut header)
        .context("reading safetensors header")?;
    let value: serde_json::Value =
        serde_json::from_slice(&header).context("parsing safetensors header")?;
    Ok(value
        .as_object()
        .context("safetensors header must be an object")?
        .keys()
        .filter(|key| key.as_str() != "__metadata__")
        .cloned()
        .collect())
}
