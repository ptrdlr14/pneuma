//! π₀-FAST：PaliGemma 前缀加 FAST 动作 token 自回归解码。
//!
//! 权重只有 PaliGemma 主干与 `lm_head`；动作由生成的 token 经 FAST 分词器还原。

mod config;
mod fast_tokenizer;
mod model;
mod processing;

use std::path::PathBuf;

use anyhow::{Context, Result, ensure};
use burn::tensor::{Device, Tensor, TensorData};
use burn_store::{
    FloatCastAdapter, ModuleAdapter, ModuleSnapshot, PyTorchToBurnAdapter, SafetensorsStore,
};

use crate::contract::FeatureSpec;
use crate::policy::Policy;
use crate::processor::{Batch, Data};

use self::config::Pi0FastConfig;
use self::fast_tokenizer::Pi0FastTokenizer;
use self::model::{Pi0FastNet, Pi0FastObservation};

pub struct Pi0FastPolicy {
    model: Pi0FastNet,
    cfg: Pi0FastConfig,
    tokenizer: Pi0FastTokenizer,
    device: Device,
}

/// π₀-FAST 策略的构造配置。
///
/// 默认从 checkpoint 的 `vlm/` 读取 PaliGemma 分词器，从 `fast_tokenizer/`
/// 读取 FAST 动作分词器；两者都可用 `tokenizer_path` / `action_tokenizer_path` 覆盖。
#[derive(Debug, bon::Builder)]
#[builder(start_fn = new)]
pub struct Pi0FastPolicyConfig {
    #[builder(into)]
    path: PathBuf,
    tokenizer_path: Option<PathBuf>,
    action_tokenizer_path: Option<PathBuf>,
    device: Device,
}

impl Pi0FastPolicyConfig {
    fn tokenizer_dir(&self) -> PathBuf {
        self.tokenizer_path
            .clone()
            .unwrap_or_else(|| self.path.join("vlm"))
    }

    fn action_tokenizer_dir(&self) -> PathBuf {
        self.action_tokenizer_path
            .clone()
            .unwrap_or_else(|| self.path.join("fast_tokenizer"))
    }

    /// 解析 `config.json`、导入权重与两条管线。
    pub fn import_configured(
        &self,
        features: &[FeatureSpec],
        action: &FeatureSpec,
    ) -> Result<(
        Pi0FastPolicy,
        crate::processor::Pipeline,
        crate::processor::Pipeline,
        Vec<String>,
    )> {
        let cfg = config::parse(&self.path.join("config.json"))?;
        let tokenizer_dir = self.tokenizer_dir();
        let action_tokenizer_dir = self.action_tokenizer_dir();
        let (preprocessor, postprocessor, state_dim) =
            processing::import_pipelines(&self.path, &cfg, &tokenizer_dir, features)?;
        processing::validate_contract(&cfg, features, action, state_dim)?;
        let tokenizer = Pi0FastTokenizer::load(&tokenizer_dir, &action_tokenizer_dir, &cfg)?;
        let (policy, unused) = self.import_lerobot(cfg, tokenizer)?;
        Ok((policy, preprocessor, postprocessor, unused))
    }

    fn import_lerobot(
        &self,
        cfg: Pi0FastConfig,
        tokenizer: Pi0FastTokenizer,
    ) -> Result<(Pi0FastPolicy, Vec<String>)> {
        let weights = self.path.join("model.safetensors");
        let names = super::tensor_names(&weights)?;
        let prefixed = names.iter().any(|name| name.starts_with("model."));
        let mut model = Pi0FastNet::init(&cfg, &self.device)?;
        let mut store = SafetensorsStore::from_file(&weights)
            .with_from_adapter(PyTorchToBurnAdapter.chain(FloatCastAdapter::to(
                crate::policy::model_dtype(&self.device),
            )))
            .allow_partial(true);
        if prefixed {
            store = store.with_key_remapping(r"^model\.", "");
        }
        store = store
            .with_key_remapping(
                r"^paligemma_with_expert\.paligemma\.model\.",
                "paligemma.model.",
            )
            .with_key_remapping(r"^paligemma_with_expert\.paligemma\.lm_head\.", "lm_head.");
        let applied = model
            .load_from(&mut store)
            .context("loading pi0_fast weights")?;
        ensure!(
            applied.missing.is_empty() && applied.errors.is_empty(),
            "incomplete pi0_fast weights: missing={:?} errors={:?}",
            applied.missing,
            applied.errors
        );
        tracing::info!(
            applied = applied.applied.len(),
            unused = applied.unused.len(),
            device = ?self.device,
            "pi0_fast weights imported"
        );
        Ok((
            Pi0FastPolicy {
                model,
                cfg,
                tokenizer,
                device: self.device.clone(),
            },
            applied.unused,
        ))
    }
}

impl Pi0FastPolicy {
    pub fn horizon(&self) -> (u64, u64) {
        let steps = self.cfg.n_action_steps as u64;
        (steps, steps)
    }

    pub fn device(&self) -> Device {
        self.device.clone()
    }
}

impl Policy for Pi0FastPolicy {
    fn predict(&self, mut batch: Batch) -> Result<Batch> {
        let tokens = match batch.take("observation.language.tokens")? {
            Data::Int2(tokens) => {
                ensure!(tokens.dims()[0] == 1, "pi0_fast requires one task sample");
                tokens.into_data().iter::<i64>().collect::<Vec<_>>()
            }
            _ => anyhow::bail!("pi0_fast requires prepared integer language tokens"),
        };
        let valid = match batch.take("observation.language.attention_mask")? {
            Data::Bool2(mask) => {
                ensure!(
                    mask.dims() == [1, tokens.len()],
                    "pi0_fast language mask shape differs from tokens"
                );
                mask.into_data().iter::<bool>().collect::<Vec<_>>()
            }
            _ => anyhow::bail!("pi0_fast requires a prepared boolean language mask"),
        };
        let mut supplied = Vec::with_capacity(self.cfg.client_image_features().count());
        for (name, _) in self.cfg.client_image_features() {
            let image = batch.take(name)?.into_float4()?;
            ensure!(
                image.dims()[0] == 1
                    && image.dims()[1] == 3
                    && image.dims()[2] == self.cfg.image_resolution[0]
                    && image.dims()[3] == self.cfg.image_resolution[1],
                "pi0_fast requires one prepared CHW image for {name}"
            );
            supplied.push(crate::policy::to_model_dtype(image, &self.device));
        }
        let mut supplier = supplied.into_iter();
        let mut images = Vec::with_capacity(self.cfg.image_features().count());
        let mut image_pads = Vec::with_capacity(images.capacity());
        for (name, feature) in self.cfg.image_features() {
            if super::config::is_empty_camera(name) {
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
        // 官方在提示词末尾追加 BOS，作为第一个动作 token 的查询位置。
        let mut tokens = tokens;
        let mut valid = valid;
        tokens.push(self.tokenizer.bos() as i64);
        valid.push(true);

        let observation = Pi0FastObservation {
            images,
            image_pads: &image_pads,
            tokens: &tokens,
            valid: &valid,
        };
        let generated = self.model.sample(
            observation,
            &self.cfg,
            self.tokenizer.end_of_action(),
            &self.device,
        )?;
        let actions = self.tokenizer.decode(&generated)?;
        let values = Tensor::<3>::from_data(
            TensorData::new(actions, [1, self.cfg.n_action_steps, self.cfg.action_dim()]),
            &self.device,
        )
        .cast(burn::tensor::DType::F32);
        batch.values.clear();
        batch.values.insert("action".into(), Data::Float3(values));
        Ok(batch)
    }
}

#[cfg(test)]
mod reference {
    use super::*;
    use crate::processor::{Context, Mode};
    use std::collections::BTreeMap;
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

    fn spec(name: &str, shape: Vec<u64>, dtype: &str, kind: &str) -> FeatureSpec {
        FeatureSpec {
            name: name.into(),
            shape,
            dtype: dtype.into(),
            kind: kind.into(),
            ..FeatureSpec::default()
        }
    }

    fn max_error(got: &[f32], want: &[f32]) -> (f32, f32) {
        let max = got
            .iter()
            .zip(want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let mean = got
            .iter()
            .zip(want)
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / got.len() as f32;
        (max, mean)
    }

    /// 与官方 `PI0FastPolicy.predict_action_chunk` 比较固定输入下的动作块。
    ///
    /// 需要 `PNEUMA_PI0_FAST_REF`（`scripts/dump_pi0_fast_reference.py` 的输出目录）；
    /// checkpoint 路径取自参照的 `manifest.json`。
    #[test]
    #[ignore = "需要 7.7 GB 权重与官方 π₀-FAST 参照"]
    fn actions_match_official() {
        let root =
            PathBuf::from(std::env::var("PNEUMA_PI0_FAST_REF").expect("PNEUMA_PI0_FAST_REF"));
        let manifest: serde_json::Value =
            serde_json::from_slice(&std::fs::read(root.join("manifest.json")).expect("manifest"))
                .expect("manifest json");
        let checkpoint = PathBuf::from(manifest["checkpoint"].as_str().expect("checkpoint"));
        let device = Device::flex();
        let features = vec![
            spec(
                "observation.images.image",
                vec![256, 256, 3],
                "uint8",
                "rgb",
            ),
            spec(
                "observation.images.image2",
                vec![256, 256, 3],
                "uint8",
                "rgb",
            ),
            spec("observation.state", vec![8], "float32", "tensor"),
        ];
        let action = spec("action", vec![7], "float32", "tensor");
        let (policy, pre, post, unused) = Pi0FastPolicyConfig::new()
            .path(&checkpoint)
            .device(device.clone())
            .build()
            .import_configured(&features, &action)
            .expect("loading pi0_fast");
        println!("unused weight keys: {unused:?}");

        let raw_state = read_f32(&root, "raw_state");
        let mut values = BTreeMap::new();
        values.insert(
            "observation.state".to_string(),
            Data::f32(raw_state, vec![8]),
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
            let pixels: Vec<u8> = read_f32(&root, &format!("raw_image_{index}"))
                .iter()
                .map(|value| *value as u8)
                .collect();
            values.insert(
                camera,
                Data::u8(pixels, shape_of(&manifest, &format!("raw_image_{index}"))),
            );
        }
        let batch = Batch {
            values,
            tasks: vec![manifest["task"].as_str().expect("task").to_string()],
        };
        let context = Context {
            device: device.clone(),
            mode: Mode::Eval,
        };
        let prepared = pre.run(batch, &context).expect("preprocessing");

        let want_tokens: Vec<i64> = read_f32(&root, "tokens")
            .iter()
            .map(|value| i64::from(*value as i32))
            .collect();
        let want_mask: Vec<bool> = read_f32(&root, "token_mask")
            .iter()
            .map(|value| *value != 0.0)
            .collect();
        let got_tokens: Vec<i64> = match &prepared.values["observation.language.tokens"] {
            Data::Int2(tokens) => tokens.clone().into_data().iter::<i64>().collect(),
            other => panic!("unexpected token type {:?}", other.shape()),
        };
        let got_mask: Vec<bool> = match &prepared.values["observation.language.attention_mask"] {
            Data::Bool2(mask) => mask.clone().into_data().iter::<bool>().collect(),
            other => panic!("unexpected mask type {:?}", other.shape()),
        };
        assert_eq!(got_tokens, want_tokens, "prompt tokens differ");
        assert_eq!(got_mask, want_mask, "prompt mask differs");

        let predicted = policy.predict(prepared).expect("predict");
        let got: Vec<f32> = match &predicted.values["action"] {
            Data::Float3(action) => action.clone().into_data().iter::<f32>().collect(),
            other => panic!("unexpected action type {:?}", other.shape()),
        };
        let want = read_f32(&root, "actions_model");
        assert_eq!(got.len(), want.len(), "action length");
        let (max, mean) = max_error(&got, &want);
        println!(
            "model actions: max {max:.3e} mean {mean:.3e} over {} values",
            got.len()
        );
        assert!(max <= 1e-6, "model actions differ by {max:.3e}");

        let canonical = post.run(predicted, &context).expect("postprocessing");
        let got: Vec<f32> = canonical.values["action"]
            .clone()
            .into_float3()
            .expect("canonical")
            .into_data()
            .iter::<f32>()
            .collect();
        let want = read_f32(&root, "actions_canonical");
        let (max, mean) = max_error(&got, &want);
        println!("canonical actions: max {max:.3e} mean {mean:.3e}");
        assert!(max <= 1e-6, "canonical actions differ by {max:.3e}");
    }
}
