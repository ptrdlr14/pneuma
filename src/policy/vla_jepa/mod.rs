//! VLA-JEPA：Qwen3-VL 主干 + flow-matching DiT-B 动作头。
//!
//! 推理只使用 Qwen3-VL 与动作头；checkpoint 里的 V-JEPA2 世界模型权重不参与。

mod action;
mod config;
mod processing;
mod qwen;

use std::path::PathBuf;

use anyhow::{Context, Result, ensure};
use burn::module::Module;
use burn::tensor::{Device, Tensor, TensorData};
use burn_store::{
    FloatCastAdapter, ModuleAdapter, ModuleSnapshot, PyTorchToBurnAdapter, SafetensorsStore,
};

use crate::contract::FeatureSpec;
use crate::policy::Policy;
use crate::processor::{Batch, Data};

use self::action::VlaJepaActionHead;
use self::config::VlaJepaConfig;
use self::qwen::{Qwen3VlModel, QwenSpec, QwenTokenizer, prepare_image};

#[derive(Module, Debug)]
struct VlaJepaNet {
    qwen: Qwen3VlModel,
    action: VlaJepaActionHead,
}

pub struct VlaJepaPolicy {
    net: VlaJepaNet,
    tokenizer: QwenTokenizer,
    spec: QwenSpec,
    cfg: VlaJepaConfig,
    device: Device,
}

/// VLA-JEPA 策略的构造配置。
///
/// 默认从 checkpoint 的 `qwen/` 读取 Qwen3-VL 的 `config.json` 与 `tokenizer.json`；
/// 可用 `qwen_path` 覆盖。
#[derive(Debug, bon::Builder)]
#[builder(start_fn = new)]
pub struct VlaJepaPolicyConfig {
    #[builder(into)]
    path: PathBuf,
    qwen_path: Option<PathBuf>,
    device: Device,
}

impl VlaJepaPolicyConfig {
    fn qwen_dir(&self) -> PathBuf {
        self.qwen_path
            .clone()
            .unwrap_or_else(|| self.path.join("qwen"))
    }

    pub fn import_configured(
        &self,
        features: &[FeatureSpec],
        action: &FeatureSpec,
    ) -> Result<(
        VlaJepaPolicy,
        crate::processor::Pipeline,
        crate::processor::Pipeline,
        Vec<String>,
    )> {
        let cfg = config::parse(&self.path.join("config.json"))?;
        let qwen_dir = self.qwen_dir();
        let spec = QwenSpec::parse(&qwen_dir)?;
        let (preprocessor, postprocessor, state_dim) =
            processing::import_pipelines(&self.path, &cfg)?;
        processing::validate_contract(&cfg, features, action, state_dim)?;
        let tokenizer = QwenTokenizer::load(&qwen_dir, &cfg, &spec)?;
        let (policy, unused) = self.import_lerobot(cfg, spec, tokenizer)?;
        Ok((policy, preprocessor, postprocessor, unused))
    }

    fn import_lerobot(
        &self,
        cfg: VlaJepaConfig,
        spec: QwenSpec,
        tokenizer: QwenTokenizer,
    ) -> Result<(VlaJepaPolicy, Vec<String>)> {
        let weights = self.path.join("model.safetensors");
        let mut net = VlaJepaNet {
            qwen: Qwen3VlModel::init(&spec, &self.device),
            action: VlaJepaActionHead::init(&cfg, spec.text_width, &self.device)?,
        };
        let mut store = SafetensorsStore::from_file(&weights)
            .with_from_adapter(PyTorchToBurnAdapter.chain(FloatCastAdapter::to(
                crate::policy::model_dtype(&self.device),
            )))
            .allow_partial(true)
            .with_key_remapping(r"^model\.", "")
            .with_key_remapping(r"^qwen\.model\.model\.", "qwen.")
            .with_key_remapping(r"^action_model\.", "action.")
            .with_key_remapping(
                r"^action\.model\.transformer_blocks\.(\d+)\.ff\.net\.2\.",
                "action.model.transformer_blocks.$1.ff.net.1.proj.",
            );
        let applied = net
            .load_from(&mut store)
            .context("loading vla_jepa weights")?;
        ensure!(
            applied.missing.is_empty() && applied.errors.is_empty(),
            "incomplete vla_jepa weights: missing={:?} errors={:?}",
            applied.missing,
            applied.errors
        );
        tracing::info!(
            applied = applied.applied.len(),
            unused = applied.unused.len(),
            device = ?self.device,
            "vla_jepa weights imported"
        );
        Ok((
            VlaJepaPolicy {
                net,
                tokenizer,
                spec,
                cfg,
                device: self.device.clone(),
            },
            applied.unused,
        ))
    }
}

impl VlaJepaPolicy {
    pub fn horizon(&self) -> (u64, u64) {
        let steps = self.cfg.n_action_steps as u64;
        (steps, steps)
    }

    pub fn device(&self) -> Device {
        self.device.clone()
    }

    /// 官方后处理的模型侧部分：裁剪到 [-1,1]，并把夹爪维 snap 到 {0,1}。
    fn clip_and_snap(&self, mut actions: Tensor<3>) -> Tensor<3> {
        if self.cfg.clip_normalized_actions {
            actions = actions.clamp(-1.0, 1.0);
        }
        if self.cfg.pre_snap_gripper_action {
            let dim = self.cfg.gripper_dim;
            let values = actions
                .clone()
                .slice(burn::tensor::s![.., .., dim..dim + 1]);
            let mask = values
                .clone()
                .greater_equal_elem(self.cfg.gripper_threshold);
            let snapped = values.ones_like().mask_where(mask, values.zeros_like());
            let before = actions.clone().slice(burn::tensor::s![.., .., 0..dim]);
            let after =
                actions
                    .clone()
                    .slice(burn::tensor::s![.., .., dim + 1..self.cfg.action_dim()]);
            actions = Tensor::cat(vec![before, snapped, after], 2);
        }
        actions.cast(burn::tensor::DType::F32)
    }

    /// 返回动作头输出的归一化动作；剪辑与夹爪 snap 在输出前执行。
    fn predict_with_noise(&self, mut batch: Batch, noise: Tensor<3>) -> Result<Batch> {
        let state = match batch.take("observation.state")? {
            Data::Float2(state) => {
                ensure!(
                    state.dims() == [1, self.cfg.state_dim()],
                    "state shape differs"
                );
                crate::policy::to_model_dtype(
                    state.reshape([1, 1, self.cfg.state_dim()]),
                    &self.device,
                )
            }
            other => anyhow::bail!("vla_jepa requires prepared state, got {:?}", other.shape()),
        };
        let mut images = Vec::with_capacity(self.cfg.image_features().count());
        for (name, feature) in self.cfg.image_features() {
            let image = batch.take(name)?.into_float4()?;
            let [_, channels, height, width] = image.dims();
            let [_, expected_h, expected_w] = feature.shape.as_slice() else {
                anyhow::bail!("invalid checkpoint image shape for {name}");
            };
            ensure!(
                channels == 3 && height == *expected_h && width == *expected_w,
                "vla_jepa requires one {expected_h}x{expected_w} CHW image for {name}"
            );
            let pixels = image.into_data().iter::<f32>().collect::<Vec<_>>();
            images.push(prepare_image(
                &pixels,
                height,
                width,
                &self.spec,
                &self.device,
            )?);
        }
        let task = batch
            .tasks
            .first()
            .context("vla_jepa requires a task string")?
            .clone();
        let [_, grid_h, grid_w] = images[0].1;
        let tokens_per_image = (grid_h / self.spec.merge) * (grid_w / self.spec.merge);
        let (tokens, starts) = self
            .tokenizer
            .tokenize(&task, images.len(), tokens_per_image)?;
        let sizes: Vec<(usize, usize)> = images.iter().map(|(_, [_, h, w])| (*h, *w)).collect();
        let positions = self.tokenizer.positions(&tokens, &sizes, self.spec.merge)?;

        let mut merged = Vec::with_capacity(images.len());
        let mut deepstack: Vec<Vec<Tensor<2>>> = vec![Vec::new(); self.spec.deepstack.len()];
        for (patches, grid) in &images {
            let (grid_h, grid_w) = (grid[1], grid[2]);
            let (features, layers) =
                self.net
                    .qwen
                    .visual
                    .forward_image(patches.clone(), &self.spec, &self.device)?;
            let expected = grid_h * grid_w / (self.spec.merge * self.spec.merge);
            ensure!(
                features.dims()[0] == expected,
                "vision tower returned {} tokens, expected {expected}",
                features.dims()[0]
            );
            merged.push(features);
            for (index, layer) in layers.into_iter().enumerate() {
                deepstack[index].push(layer);
            }
        }
        let hidden = self.net.qwen.forward(
            &tokens,
            &starts,
            &merged,
            &deepstack,
            &positions,
            &self.spec,
            &self.device,
        )?;
        let embodied = self.tokenizer.embodied_id();
        let first = tokens
            .iter()
            .position(|token| *token == embodied)
            .context("prompt has no embodied action token")?;
        let count = tokens.iter().filter(|token| **token == embodied).count();
        ensure!(
            tokens[first..first + count]
                .iter()
                .all(|token| *token == embodied),
            "embodied action tokens are not contiguous"
        );
        let conditioning = hidden.slice(burn::tensor::s![
            0..1,
            first..first + count,
            0..self.spec.text_width
        ]);
        let actions = self.clip_and_snap(self.net.action.predict(
            conditioning,
            Some(state),
            noise,
            &self.cfg,
        ));
        batch.values.clear();
        batch.values.insert("action".into(), Data::Float3(actions));
        Ok(batch)
    }
}

impl Policy for VlaJepaPolicy {
    fn predict(&self, batch: Batch) -> Result<Batch> {
        let noise = random_noise(
            [1, self.cfg.chunk_size, self.cfg.action_dim()],
            &self.device,
        );
        self.predict_with_noise(batch, crate::policy::to_model_dtype(noise, &self.device))
    }
}

fn random_noise<const D: usize>(shape: [usize; D], device: &Device) -> Tensor<D> {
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

#[cfg(test)]
mod reference {
    use std::collections::BTreeMap;

    use super::*;
    use crate::processor::{Context, Mode};

    fn read_f32(dir: &std::path::Path, name: &str) -> Vec<f32> {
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
        assert_eq!(got.len(), want.len(), "length differs");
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

    /// 与官方 `VLAJEPAPolicy.predict_action_chunk` 比较固定输入下的全部中间量。
    ///
    /// 需要 `PNEUMA_VLA_JEPA_REF`（`scripts/dump_vla_jepa_reference.py` 的输出目录）。
    #[test]
    #[ignore = "需要 6 GB 权重与官方 VLA-JEPA 参照"]
    fn actions_match_official() {
        let root = std::path::PathBuf::from(
            std::env::var("PNEUMA_VLA_JEPA_REF").expect("PNEUMA_VLA_JEPA_REF"),
        );
        let manifest: serde_json::Value =
            serde_json::from_slice(&std::fs::read(root.join("manifest.json")).expect("manifest"))
                .expect("manifest json");
        let checkpoint =
            std::path::PathBuf::from(manifest["checkpoint"].as_str().expect("checkpoint"));
        let qwen_path =
            std::path::PathBuf::from(manifest["qwen_path"].as_str().expect("qwen_path"));
        let device = Device::flex();
        let features = vec![
            spec(
                "observation.images.image",
                vec![224, 224, 3],
                "uint8",
                "rgb",
            ),
            spec(
                "observation.images.image2",
                vec![224, 224, 3],
                "uint8",
                "rgb",
            ),
            spec("observation.state", vec![8], "float32", "tensor"),
        ];
        let action = spec("action", vec![7], "float32", "tensor");
        let (policy, pre, post, unused) = VlaJepaPolicyConfig::new()
            .path(&checkpoint)
            .qwen_path(qwen_path)
            .device(device.clone())
            .build()
            .import_configured(&features, &action)
            .expect("loading vla_jepa");
        println!("unused weight keys: {unused:?}");

        let raw_state = read_f32(&root, "raw_state");
        let mut values = BTreeMap::new();
        values.insert(
            "observation.state".to_string(),
            Data::f32(raw_state, vec![8]),
        );
        for index in 0..2 {
            let pixels: Vec<u8> = read_f32(&root, &format!("raw_image_{index}"))
                .iter()
                .map(|value| *value as u8)
                .collect();
            values.insert(
                manifest["camera_keys"][index]
                    .as_str()
                    .expect("camera key")
                    .to_string(),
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

        let got_state: Vec<f32> = prepared.values["observation.state"]
            .clone()
            .into_float2()
            .expect("state")
            .into_data()
            .iter::<f32>()
            .collect();
        let (max, mean) = max_error(&got_state, &read_f32(&root, "state_normalized"));
        println!("state: max {max:.3e} mean {mean:.3e}");
        assert!(max <= 1e-6, "state differs by {max:.3e}");

        let mut images = Vec::new();
        let mut pixel_values = Vec::new();
        for (name, _) in policy.cfg.image_features() {
            let image = prepared.values[name].clone().into_float4().expect("image");
            let [_, _, height, width] = image.dims();
            let pixels = image.into_data().iter::<f32>().collect::<Vec<_>>();
            let (patches, grid) = prepare_image(&pixels, height, width, &policy.spec, &device)
                .expect("prepare image");
            pixel_values.extend(patches.clone().into_data().iter::<f32>());
            images.push((patches, grid));
        }
        let (max, mean) = max_error(&pixel_values, &read_f32(&root, "pixel_values"));
        println!("pixel_values: max {max:.3e} mean {mean:.3e}");
        assert!(max <= 1e-6, "pixel_values differ by {max:.3e}");

        let [_, grid_h, grid_w] = images[0].1;
        let tokens_per_image = (grid_h / policy.spec.merge) * (grid_w / policy.spec.merge);
        let task = manifest["task"].as_str().expect("task");
        let (tokens, starts) = policy
            .tokenizer
            .tokenize(task, images.len(), tokens_per_image)
            .expect("tokenize");
        let want_tokens: Vec<i64> = read_f32(&root, "input_ids")
            .iter()
            .map(|value| i64::from(*value as i32))
            .collect();
        assert_eq!(tokens, want_tokens, "prompt tokens differ");
        let sizes: Vec<(usize, usize)> = images.iter().map(|(_, [_, h, w])| (*h, *w)).collect();
        let positions = policy
            .tokenizer
            .positions(&tokens, &sizes, policy.spec.merge)
            .expect("positions");
        let flat: Vec<f32> = (0..3)
            .flat_map(|component| {
                positions
                    .iter()
                    .map(move |position| position[component] as f32)
            })
            .collect();
        let (max, mean) = max_error(&flat, &read_f32(&root, "position_ids"));
        println!("positions: max {max:.3e} mean {mean:.3e}");
        assert_eq!(max, 0.0, "positions differ");

        let mut merged = Vec::new();
        let mut deepstack: Vec<Vec<Tensor<2>>> = vec![Vec::new(); policy.spec.deepstack.len()];
        for (patches, _) in &images {
            let (features, layers) = policy
                .net
                .qwen
                .visual
                .forward_image(patches.clone(), &policy.spec, &device)
                .expect("vision");
            merged.push(features);
            for (index, layer) in layers.into_iter().enumerate() {
                deepstack[index].push(layer);
            }
        }
        let hidden = policy
            .net
            .qwen
            .forward(
                &tokens,
                &starts,
                &merged,
                &deepstack,
                &positions,
                &policy.spec,
                &device,
            )
            .expect("qwen forward");
        let got_hidden: Vec<f32> = hidden.clone().into_data().iter::<f32>().collect();
        let (max, mean) = max_error(&got_hidden, &read_f32(&root, "last_hidden"));
        println!("last_hidden: max {max:.3e} mean {mean:.3e}");
        // 参照自身 f32 与 f64 的最大差约 1.4e-2；这里容许同样的数值噪声。
        assert!(max <= 2e-2, "last_hidden differs by {max:.3e}");

        let embodied = policy.tokenizer.embodied_id();
        let first = tokens
            .iter()
            .position(|token| *token == embodied)
            .expect("embodied");
        let count = tokens.iter().filter(|token| **token == embodied).count();
        let conditioning = hidden.slice(burn::tensor::s![
            0..1,
            first..first + count,
            0..policy.spec.text_width
        ]);
        let got_embodied: Vec<f32> = conditioning.clone().into_data().iter::<f32>().collect();
        let (max, mean) = max_error(&got_embodied, &read_f32(&root, "embodied_hidden"));
        println!("embodied_hidden: max {max:.3e} mean {mean:.3e}");
        assert!(max <= 1e-3, "embodied_hidden differs by {max:.3e}");

        let model_state = prepared.values["observation.state"]
            .clone()
            .into_float2()
            .expect("state")
            .reshape([1, 1, policy.cfg.state_dim()]);
        let model_state = crate::policy::to_model_dtype(model_state, &device);
        let noise = Tensor::<3>::from_data(
            TensorData::new(
                read_f32(&root, "noise"),
                [1, policy.cfg.chunk_size, policy.cfg.action_dim()],
            ),
            &device,
        );
        let noise = crate::policy::to_model_dtype(noise, &device);
        let actions =
            policy
                .net
                .action
                .predict(conditioning, Some(model_state), noise, &policy.cfg);
        let got_actions: Vec<f32> = actions.clone().into_data().iter::<f32>().collect();
        let (max, mean) = max_error(&got_actions, &read_f32(&root, "actions_normalized"));
        println!("actions: max {max:.3e} mean {mean:.3e}");
        assert!(max <= 2e-6, "actions differ by {max:.3e}");

        let mut final_batch = Batch {
            values: BTreeMap::new(),
            tasks: prepared.tasks.clone(),
        };
        final_batch
            .values
            .insert("action".into(), Data::Float3(policy.clip_and_snap(actions)));
        let canonical = post.run(final_batch, &context).expect("postprocessing");
        let got: Vec<f32> = canonical.values["action"]
            .clone()
            .into_float3()
            .expect("canonical")
            .into_data()
            .iter::<f32>()
            .collect();
        let (max, mean) = max_error(&got, &read_f32(&root, "actions_canonical"));
        println!("canonical: max {max:.3e} mean {mean:.3e}");
        assert!(max <= 2e-6, "canonical actions differ by {max:.3e}");
    }
}
