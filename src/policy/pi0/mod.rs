//! Burn 原生 π₀：PaliGemma 前缀、Gemma 动作专家与 flow-matching Euler 推理。

pub(crate) mod config;
pub mod fast;
mod gemma;
mod model;
mod processing;
mod vision;

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use burn::tensor::{Device, Distribution, Tensor};
use burn_store::{
    FloatCastAdapter, ModuleAdapter, ModuleSnapshot, PyTorchToBurnAdapter, SafetensorsStore,
};

use crate::contract::FeatureSpec;
use crate::policy::Policy;
use crate::processor::{Batch, Data};

use config::Pi0Config;
use model::Pi0Net;

pub struct Pi0Policy {
    model: Pi0Net,
    cfg: Pi0Config,
    device: Device,
    /// 官方 PaliGemma 只存 `lm_head`，`embed_tokens` 与之绑定。
    tied_embeddings: bool,
}

const EMBEDDINGS: &str = "paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight";

/// π₀ 策略的构造配置。
///
/// 用 bon 生成具名 builder；`init` 只构建模型结构，
/// 权重由 LeRobot checkpoint 导入。
#[derive(Debug, bon::Builder)]
#[builder(start_fn = new)]
pub struct Pi0PolicyConfig {
    #[builder(into)]
    path: PathBuf,
    tokenizer_path: Option<PathBuf>,
    device: Device,
}

impl Pi0PolicyConfig {
    /// 解析 `config.json` 并构建未加载权重的策略。
    pub fn init(&self) -> Result<Pi0Policy> {
        let cfg = config::parse(&self.path.join("config.json"))?;
        let device = self.device.clone();
        let model = Pi0Net::init(&cfg, &device)?;
        Ok(Pi0Policy {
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
        Pi0Policy,
        crate::processor::Pipeline,
        crate::processor::Pipeline,
        Vec<String>,
    )> {
        let cfg = config::parse(&self.path.join("config.json"))?;
        processing::validate_contract(&cfg, features, action)?;
        let tokenizer_dir = self
            .tokenizer_path
            .clone()
            .unwrap_or_else(|| self.path.join("vlm"));
        let (preprocessor, postprocessor) =
            processing::import_pipelines(&self.path, &cfg, &tokenizer_dir)?;
        let (policy, unused) = self.import_lerobot()?;
        Ok((policy, preprocessor, postprocessor, unused))
    }

    /// 转换边界导入 LeRobot 参数；未使用参数（专家 lm_head）留给 checkpoint 转换器保存。
    pub fn import_lerobot(&self) -> Result<(Pi0Policy, Vec<String>)> {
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
        let applied = policy
            .model
            .load_from(&mut store)
            .context("loading pi0 weights")?;
        ensure!(
            applied.missing.is_empty() && applied.errors.is_empty(),
            "incomplete pi0 weights: missing={:?} errors={:?}",
            applied.missing,
            applied.errors
        );
        tracing::info!(
            applied = applied.applied.len(),
            unused = applied.unused.len(),
            device = ?policy.device,
            "pi0 weights imported"
        );
        Ok((policy, applied.unused))
    }
}

impl Pi0Policy {
    pub fn horizon(&self) -> (u64, u64) {
        (self.cfg.chunk_size as u64, self.cfg.n_action_steps as u64)
    }

    pub fn device(&self) -> Device {
        self.device.clone()
    }
}

impl Policy for Pi0Policy {
    fn predict(&self, batch: Batch) -> Result<Batch> {
        self.predict_with_noise(batch, None)
    }
}

impl Pi0Policy {
    /// 推理主体；`noise` 为 `None` 时按标准正态采样，测试可用固定噪声。
    pub(super) fn predict_with_noise(
        &self,
        mut batch: Batch,
        noise: Option<Tensor<3>>,
    ) -> Result<Batch> {
        let tokens = match batch.take("observation.language.tokens")? {
            Data::Int2(tokens) => {
                ensure!(tokens.dims()[0] == 1, "pi0 requires one task sample");
                tokens.into_data().iter::<i64>().collect::<Vec<_>>()
            }
            _ => anyhow::bail!("pi0 requires prepared integer language tokens"),
        };
        let valid = match batch.take("observation.language.attention_mask")? {
            Data::Bool2(mask) => {
                ensure!(
                    mask.dims() == [1, tokens.len()],
                    "pi0 language mask shape differs from tokens"
                );
                mask.into_data().iter::<bool>().collect::<Vec<_>>()
            }
            _ => anyhow::bail!("pi0 requires prepared boolean language mask"),
        };
        let state = batch.take("observation.state")?.into_float2()?;
        ensure!(
            state.dims() == [1, self.cfg.state_dim()],
            "pi0 requires one prepared state sample"
        );
        let state = crate::policy::to_model_dtype(state, &self.device);
        let mut state_padded = Tensor::<2>::zeros([1, self.cfg.max_state_dim], &self.device);
        let width = self.cfg.state_dim();
        state_padded = state_padded.slice_assign([0..1, 0..width], state);

        let mut supplied = Vec::with_capacity(self.cfg.client_image_features().count());
        for (name, _) in self.cfg.client_image_features() {
            let image = batch.take(name)?.into_float4()?;
            ensure!(
                image.dims()[0] == 1 && image.dims()[1] == 3,
                "pi0 requires one prepared CHW image for {name}"
            );
            supplied.push(crate::policy::to_model_dtype(image, &self.device));
        }
        let mut supplier = supplied.into_iter();
        let mut images = Vec::with_capacity(self.cfg.image_features().count());
        let mut image_pads = Vec::with_capacity(images.capacity());
        for (name, feature) in self.cfg.image_features() {
            if config::is_empty_camera(name) {
                let [channels, height, width] =
                    [feature.shape[0], feature.shape[1], feature.shape[2]];
                let empty = Tensor::<4>::full([1, channels, height, width], -1.0, &self.device);
                images.push(crate::policy::to_model_dtype(empty, &self.device));
                image_pads.push(false);
            } else {
                images.push(supplier.next().context("missing prepared camera")?);
                image_pads.push(true);
            }
        }
        ensure!(supplier.next().is_none(), "unexpected prepared camera");

        let noise = noise.unwrap_or_else(|| {
            Tensor::random(
                [1, self.cfg.chunk_size, self.cfg.max_action_dim],
                Distribution::Normal(0., 1.),
                &self.device,
            )
        });
        let noise = crate::policy::to_model_dtype(noise, &self.device);
        let observation = model::Pi0Observation {
            images,
            image_pads: &image_pads,
            tokens: &tokens,
            valid: &valid,
        };
        let action =
            self.model
                .sample(observation, state_padded, noise, &self.cfg, &self.device)?;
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
pub(super) fn tensor_names(path: &Path) -> Result<std::collections::BTreeSet<String>> {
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

#[cfg(test)]
mod reference {
    use super::*;
    use burn::tensor::TensorData;
    use std::path::{Path, PathBuf};

    fn read_f32(dir: &Path, name: &str) -> Vec<f32> {
        let path = dir.join(format!("{name}.bin"));
        let bytes = std::fs::read(&path)
            .unwrap_or_else(|error| panic!("reading {}: {error}", path.display()));
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|value| f32::from_le_bytes(*value))
            .collect()
    }

    fn shape_of(manifest: &serde_json::Value, name: &str) -> Vec<usize> {
        manifest["tensors"][name]["shape"]
            .as_array()
            .unwrap_or_else(|| panic!("{name}: missing shape in manifest"))
            .iter()
            .map(|value| value.as_u64().expect("shape is integer") as usize)
            .collect()
    }

    fn load<const D: usize>(
        root: &Path,
        manifest: &serde_json::Value,
        name: &str,
        device: &Device,
    ) -> Tensor<D> {
        Tensor::from_data(
            TensorData::new(read_f32(root, name), shape_of(manifest, name)),
            device,
        )
    }

    /// 与官方 `PI0Policy.model.sample_actions` 比较固定输入下的动作块。
    ///
    /// 需要 `PNEUMA_PI0_REF`（`scripts/dump_pi0_reference.py` 的输出目录）；
    /// checkpoint 路径取自参照的 `manifest.json`。实测最大差约 1.9e-6，
    /// 容差留给不同 CPU 数学库的累加顺序差异。
    #[test]
    #[ignore = "需要 7 GB 权重与官方 π₀ 参照"]
    fn model_matches_official() {
        let root = PathBuf::from(std::env::var("PNEUMA_PI0_REF").expect("PNEUMA_PI0_REF"));
        let manifest: serde_json::Value =
            serde_json::from_slice(&std::fs::read(root.join("manifest.json")).expect("manifest"))
                .expect("manifest json");
        let checkpoint = PathBuf::from(manifest["checkpoint"].as_str().expect("checkpoint"));
        let device = Device::flex();
        let (policy, unused) = Pi0PolicyConfig::new()
            .path(&checkpoint)
            .device(device.clone())
            .build()
            .import_lerobot()
            .expect("loading pi0");
        println!("unused weight keys: {unused:?}");

        let mut values = std::collections::BTreeMap::new();
        values.insert(
            "observation.state".to_string(),
            Data::Float2(load(&root, &manifest, "state_normalized", &device)),
        );
        for index in 0..manifest["camera_keys"]
            .as_array()
            .expect("camera_keys")
            .len()
        {
            let camera = manifest["camera_keys"][index]
                .as_str()
                .expect("camera key")
                .to_string();
            values.insert(
                camera,
                Data::Float4(load(
                    &root,
                    &manifest,
                    &format!("prepared_image_{index}"),
                    &device,
                )),
            );
        }
        let tokens: Vec<i64> = read_f32(&root, "tokens")
            .iter()
            .map(|&value| value as i64)
            .collect();
        let mask: Vec<bool> = read_f32(&root, "token_mask")
            .iter()
            .map(|&value| value != 0.0)
            .collect();
        values.insert(
            "observation.language.tokens".to_string(),
            Data::Int2(Tensor::from_data(
                TensorData::new(tokens, shape_of(&manifest, "tokens")),
                &device,
            )),
        );
        values.insert(
            "observation.language.attention_mask".to_string(),
            Data::Bool2(Tensor::from_data(
                TensorData::new(mask, shape_of(&manifest, "token_mask")),
                &device,
            )),
        );
        let noise: Tensor<3> = load(&root, &manifest, "noise", &device);
        let out = policy
            .predict_with_noise(
                Batch {
                    values,
                    tasks: Vec::new(),
                },
                Some(noise),
            )
            .expect("predict");
        let got: Vec<f32> = match &out.values["action"] {
            Data::Float3(action) => action.clone().into_data().iter::<f32>().collect(),
            other => panic!("unexpected action type {:?}", other.shape()),
        };
        let want = read_f32(&root, "actions_model");
        assert_eq!(got.len(), want.len(), "action length");
        let max = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let mean = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / got.len() as f32;
        println!(
            "actions: max {max:.3e} mean {mean:.3e} over {} values",
            got.len()
        );
        assert!(max <= 1e-4, "actions differ by {max:.3e}");
    }
}
