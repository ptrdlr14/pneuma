//! Burn 原生 VQ-BeT：ResNet18 图像编码、minGPT 策略与双层残差码本动作头。

mod config;
mod gpt;
mod head;
mod processing;
mod vision;

use std::collections::VecDeque;
use std::path::Path;
use std::sync::Mutex;

use anyhow::{Context, Result, ensure};
use burn::module::{Module, Param};
use burn::tensor::{Device, Int, Tensor};
use burn_store::{
    FloatCastAdapter, ModuleAdapter, ModuleSnapshot, PyTorchToBurnAdapter, SafetensorsStore,
};

use crate::contract::FeatureSpec;
use crate::policy::Policy;
use crate::processor::{Batch, Data, Pipeline};

use config::VqbetConfig;
use gpt::VqbetGpt;
use head::{VqbetHead, VqbetLinear};
use vision::VqbetRgbEncoder;

#[derive(Module, Debug)]
struct VqbetNet {
    rgb_encoder: VqbetRgbEncoder,
    action_token: Param<Tensor<3>>,
    state_projector: VqbetLinear,
    rgb_feature_projector: VqbetLinear,
    policy: VqbetGpt,
    action_head: VqbetHead,
    #[module(skip)]
    obs_steps: usize,
    #[module(skip)]
    future_tokens: usize,
    #[module(skip)]
    chunk: usize,
    #[module(skip)]
    action_dim: usize,
    #[module(skip)]
    width: usize,
}

impl VqbetNet {
    fn init(cfg: &VqbetConfig, device: &Device) -> Self {
        let width = cfg.gpt_input_dim;
        Self {
            rgb_encoder: VqbetRgbEncoder::init(
                Some(cfg.crop()),
                cfg.image_shape(),
                cfg.spatial_softmax_num_keypoints,
                device,
            ),
            action_token: Param::from_tensor(Tensor::zeros([1, 1, width], device)),
            state_projector: VqbetLinear::init(cfg.state_dim(), width, device),
            rgb_feature_projector: VqbetLinear::init(
                cfg.spatial_softmax_num_keypoints * 2,
                width,
                device,
            ),
            policy: VqbetGpt::init(cfg, device),
            action_head: VqbetHead::init(cfg, device),
            obs_steps: cfg.n_obs_steps,
            future_tokens: cfg.n_action_pred_token - 1,
            chunk: cfg.action_chunk_size,
            action_dim: cfg.action_dim(),
            width,
        }
    }
}

/// 观测历史的键：每步只保留预处理后的 state 与单相机图像。
type Observation = (Tensor<2>, Tensor<4>);

pub struct VqbetPolicy {
    model: VqbetNet,
    cfg: VqbetConfig,
    device: Device,
    history: Mutex<VecDeque<Observation>>,
}

/// 读取并校验 checkpoint 配置。
fn read_config(path: &Path) -> Result<VqbetConfig> {
    let config_path = path.join("config.json");
    let raw = std::fs::read(&config_path)
        .with_context(|| format!("reading VQ-BeT config {}", config_path.display()))?;
    let cfg: VqbetConfig = serde_json::from_slice(&raw)
        .with_context(|| format!("parsing VQ-BeT config {}", config_path.display()))?;
    cfg.validate()?;
    Ok(cfg)
}

/// 导入部署合约对应的前后处理 pipeline。
pub(crate) fn import_pipelines(
    path: &Path,
    features: &[FeatureSpec],
    action: &FeatureSpec,
) -> Result<(Pipeline, Pipeline)> {
    if !path.join("policy_preprocessor.json").is_file() {
        anyhow::bail!(
            "VQ-BeT checkpoint has no policy_preprocessor.json; run scripts/migrate_vqbet_checkpoint.py first"
        );
    }
    let cfg = read_config(path)?;
    processing::import_pipelines(path, &cfg, features, action)
}

impl VqbetPolicy {
    pub fn import_lerobot(path: &Path, device: &Device) -> Result<(Self, Vec<String>)> {
        let cfg = read_config(path)?;
        let mut policy = Self {
            model: VqbetNet::init(&cfg, device),
            cfg,
            device: device.clone(),
            history: Mutex::new(VecDeque::new()),
        };
        let weights = path.join("model.safetensors");
        let mut store = SafetensorsStore::from_file(&weights)
            .with_from_adapter(
                PyTorchToBurnAdapter
                    .chain(FloatCastAdapter::to(crate::policy::model_dtype(device))),
            )
            .allow_partial(true);
        // 官方 checkpoint 把 torchvision Sequential、MLP 与码本层编号写进键名；
        // 这里逐条映射到与结构体字段同名的路径。
        for (from, to) in [
            (r"^vqbet\.", ""),
            (r"^rgb_encoder\.backbone\.0\.", "rgb_encoder.backbone.conv."),
            (r"^rgb_encoder\.backbone\.1\.", "rgb_encoder.backbone.norm."),
            (
                r"^rgb_encoder\.backbone\.4\.",
                "rgb_encoder.backbone.layer1.",
            ),
            (
                r"^rgb_encoder\.backbone\.5\.",
                "rgb_encoder.backbone.layer2.",
            ),
            (
                r"^rgb_encoder\.backbone\.6\.",
                "rgb_encoder.backbone.layer3.",
            ),
            (
                r"^rgb_encoder\.backbone\.7\.",
                "rgb_encoder.backbone.layer4.",
            ),
            (
                r"^rgb_encoder\.backbone\.layer([1-4])\.([01])\.bn1\.",
                "rgb_encoder.backbone.layer$1.$2.norm1.",
            ),
            (
                r"^rgb_encoder\.backbone\.layer([1-4])\.([01])\.bn2\.",
                "rgb_encoder.backbone.layer$1.$2.norm2.",
            ),
            (
                r"^rgb_encoder\.backbone\.layer([1-4])\.([01])\.downsample\.0\.",
                "rgb_encoder.backbone.layer$1.$2.downsample.conv.",
            ),
            (
                r"^rgb_encoder\.backbone\.layer([1-4])\.([01])\.downsample\.1\.",
                "rgb_encoder.backbone.layer$1.$2.downsample.norm.",
            ),
            (
                r"^rgb_feature_projector\.0\.",
                "rgb_feature_projector.linear.",
            ),
            (r"^state_projector\.0\.", "state_projector.linear."),
            (
                r"^policy\.transformer\.h\.(\d+)\.mlp\.0\.",
                "policy.transformer.h.$1.mlp_in.",
            ),
            (
                r"^policy\.transformer\.h\.(\d+)\.mlp\.2\.",
                "policy.transformer.h.$1.mlp_out.",
            ),
            (
                r"^action_head\.map_to_cbet_preds_bin\.0\.",
                "action_head.map_to_cbet_preds_bin.linear.",
            ),
            (
                r"^action_head\.map_to_cbet_preds_offset\.0\.",
                "action_head.map_to_cbet_preds_offset.linear.",
            ),
            (
                r"^action_head\.vqvae_model\.encoder\.0\.",
                "action_head.vqvae_model.encoder.linear0.",
            ),
            (
                r"^action_head\.vqvae_model\.encoder\.2\.",
                "action_head.vqvae_model.encoder.linear1.",
            ),
            (
                r"^action_head\.vqvae_model\.encoder\.4\.",
                "action_head.vqvae_model.encoder.linear2.",
            ),
            (
                r"^action_head\.vqvae_model\.decoder\.0\.",
                "action_head.vqvae_model.decoder.linear0.",
            ),
            (
                r"^action_head\.vqvae_model\.decoder\.2\.",
                "action_head.vqvae_model.decoder.linear1.",
            ),
            (
                r"^action_head\.vqvae_model\.decoder\.4\.",
                "action_head.vqvae_model.decoder.linear2.",
            ),
        ] {
            store = store.with_key_remapping(from, to);
        }
        let applied = policy
            .model
            .load_from(&mut store)
            .with_context(|| format!("loading VQ-BeT weights {}", weights.display()))?;
        ensure!(
            applied.missing.is_empty() && applied.errors.is_empty(),
            "incomplete VQ-BeT weights: missing={:?} errors={:?}",
            applied.missing,
            applied.errors
        );
        let unused = applied.unused;
        tracing::info!(
            applied = applied.applied.len(),
            unused = unused.len(),
            device = ?policy.device,
            "VQ-BeT weights imported"
        );
        Ok((policy, unused))
    }

    pub fn horizon(&self) -> (u64, u64) {
        (
            self.cfg.action_chunk_size as u64,
            self.cfg.action_chunk_size as u64,
        )
    }

    pub fn device(&self) -> Device {
        self.device.clone()
    }

    pub fn reset(&self) {
        self.history
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .clear();
    }

    /// 首次观测重复填满历史，之后滑动一步。
    fn observe(&self, state: Tensor<2>, image: Tensor<4>) -> (Tensor<3>, Tensor<5>) {
        let mut history = self
            .history
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if history.is_empty() {
            for _ in 0..self.cfg.n_obs_steps {
                history.push_back((state.clone(), image.clone()));
            }
        } else {
            history.pop_front();
            history.push_back((state, image));
        }
        let states: Vec<Tensor<2>> = history.iter().map(|(state, _)| state.clone()).collect();
        let images: Vec<Tensor<4>> = history.iter().map(|(_, image)| image.clone()).collect();
        (Tensor::stack::<3>(states, 1), Tensor::stack::<5>(images, 1))
    }
}

impl VqbetNet {
    /// 图像特征投影 token，`[B,S,1,width]`。
    fn rgb_tokens(&self, images: Tensor<5>) -> Tensor<4> {
        let [batch, steps, channels, height, width] = images.dims();
        let flat = images.reshape([batch * steps, channels, height, width]);
        let features = self.rgb_encoder.forward(flat);
        let feature_dim = features.dims()[1];
        self.rgb_feature_projector
            .forward(features.reshape([batch, steps, 1, feature_dim]))
    }

    /// GPT 输入 `[B,3*S+P-1,width]`。
    fn input_tokens(&self, images: Tensor<5>, state: Tensor<3>) -> Tensor<3> {
        let [batch, steps, _, _, _] = images.dims();
        let rgb = self.rgb_tokens(images).squeeze_dim::<3>(2);
        let state = self.state_projector.forward(state);
        let query = self
            .action_token
            .val()
            .clone()
            .expand([batch, steps, self.width]);
        let input =
            Tensor::stack::<4>(vec![rgb, state, query], 2).reshape([batch, steps * 3, self.width]);
        let future =
            self.action_token
                .val()
                .clone()
                .expand([batch, self.future_tokens, self.width]);
        Tensor::cat(vec![input, future], 1)
    }

    /// 只保留历史动作查询位与未来的动作查询位，`[B,S+P-1,output]`。
    fn action_features(&self, gpt_output: Tensor<3>) -> Tensor<3> {
        let [batch, _, width] = gpt_output.dims();
        let mut selected = Vec::with_capacity(self.obs_steps + self.future_tokens);
        for step in 0..self.obs_steps {
            let index = step * 3 + 2;
            selected.push(
                gpt_output
                    .clone()
                    .slice([0..batch, index..index + 1, 0..width]),
            );
        }
        let total = self.obs_steps * 3;
        for index in total..total + self.future_tokens {
            selected.push(
                gpt_output
                    .clone()
                    .slice([0..batch, index..index + 1, 0..width]),
            );
        }
        Tensor::cat(selected, 1)
    }

    /// 完整动作头输入，`[S+P-1,output]`。
    fn features(&self, images: Tensor<5>, state: Tensor<3>) -> Tensor<2> {
        let tokens = self.input_tokens(images, state);
        let output = self.policy.forward(tokens);
        let features = self.action_features(output);
        let [_, count, width] = features.dims();
        features.reshape([count, width])
    }

    /// 用给定码字生成当前时刻的动作块，`[1,chunk,action]`。
    fn act(&self, features: Tensor<2>, centers: Tensor<2, Int>) -> Tensor<3> {
        self.action_head.forward(features, centers).slice([
            self.obs_steps - 1..self.obs_steps,
            0..self.chunk,
            0..self.action_dim,
        ])
    }
}

impl Policy for VqbetPolicy {
    fn predict(&self, mut batch: Batch) -> Result<Batch> {
        let state = batch.take("observation.state")?.into_float2()?;
        ensure!(
            state.dims() == [1, self.cfg.state_dim()],
            "VQ-BeT requires one prepared state sample"
        );
        let (camera, _) = self.cfg.image_feature().expect("validated VQ-BeT camera");
        let image = batch.take(camera)?.into_float4()?;
        let [channels, height, width] = self.cfg.image_shape();
        ensure!(
            image.dims() == [1, channels, height, width],
            "VQ-BeT requires one prepared image sample"
        );
        let state = crate::policy::to_model_dtype(state, &self.device);
        let image = crate::policy::to_model_dtype(image, &self.device);
        let (states, images) = self.observe(state, image);
        let features = self.model.features(images, states);
        let logits = self.model.action_head.logits(features.clone());
        let centers = self
            .model
            .action_head
            .sample_centers(logits, self.cfg.bet_softmax_temperature);
        let action = self.model.act(features, centers);
        Ok(Batch {
            values: [(
                "action".into(),
                Data::Float3(action.cast(burn::tensor::DType::F32)),
            )]
            .into(),
            ..Batch::default()
        })
    }

    fn reset(&self) {
        VqbetPolicy::reset(self);
    }
}

#[cfg(test)]
mod reference {
    use super::*;
    use crate::processor::{Context, Mode};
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

    fn load<const D: usize>(
        root: &Path,
        manifest: &serde_json::Value,
        name: &str,
        device: &Device,
    ) -> Tensor<D> {
        let shape: Vec<usize> = manifest["tensors"][name]["shape"]
            .as_array()
            .unwrap_or_else(|| panic!("{name}: missing shape in manifest"))
            .iter()
            .map(|value| value.as_u64().expect("shape is integer") as usize)
            .collect();
        Tensor::from_data(TensorData::new(read_f32(root, name), shape), device)
    }

    fn load_centers(root: &Path, manifest: &serde_json::Value, device: &Device) -> Tensor<2, Int> {
        let shape: Vec<usize> = manifest["tensors"]["sampled_centers"]["shape"]
            .as_array()
            .expect("sampled_centers shape")
            .iter()
            .map(|value| value.as_u64().expect("shape is integer") as usize)
            .collect();
        let values: Vec<i64> = read_f32(root, "sampled_centers")
            .into_iter()
            .map(|value| value as i64)
            .collect();
        Tensor::from_data(TensorData::new(values, shape), device)
    }

    fn compare<const D: usize>(name: &str, got: Tensor<D>, want: &[f32], tolerance: f32) {
        let got = got.into_data().try_to_vec::<f32>().expect("float tensor");
        assert_eq!(got.len(), want.len(), "{name}: length");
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
        println!(
            "{name}: max {max:.3e} mean {mean:.3e} over {} values",
            got.len()
        );
        assert!(
            max <= tolerance,
            "{name} differs by {max:.3e} > {tolerance:.1e}"
        );
    }

    /// 与 LeRobot CPU/F32 参照比较视觉、GPT、动作头与最终动作块。
    #[test]
    #[ignore = "需要 LeRobot 参照；PNEUMA_VQBET_REF=<dump_vqbet_reference.py 输出目录>"]
    fn matches_lerobot_reference() {
        let root = PathBuf::from(std::env::var("PNEUMA_VQBET_REF").expect("PNEUMA_VQBET_REF"));
        let manifest: serde_json::Value =
            serde_json::from_slice(&std::fs::read(root.join("manifest.json")).expect("manifest"))
                .expect("manifest json");
        let checkpoint = PathBuf::from(manifest["checkpoint"].as_str().expect("checkpoint"));
        let device = Device::flex();
        let (policy, unused) =
            VqbetPolicy::import_lerobot(&checkpoint, &device).expect("loading VQ-BeT");
        println!("unused weight keys: {unused:?}");
        let model = &policy.model;

        let images: Tensor<5> = load(&root, &manifest, "image_normalized", &device);
        let state: Tensor<3> = load(&root, &manifest, "state_normalized", &device);
        compare(
            "rgb_tokens",
            model.rgb_tokens(images.clone()),
            &read_f32(&root, "rgb_tokens"),
            1e-5,
        );
        let tokens = model.input_tokens(images.clone(), state.clone());
        compare(
            "gpt_input",
            tokens.clone(),
            &read_f32(&root, "gpt_input"),
            1e-5,
        );
        let output = model.policy.forward(tokens);
        compare(
            "gpt_output",
            output.clone(),
            &read_f32(&root, "gpt_output"),
            5e-5,
        );
        let features = model.action_features(output);
        compare(
            "head_input",
            features.clone(),
            &read_f32(&root, "head_input"),
            1e-5,
        );
        let flat = features.reshape([7, model.width]);
        let logits = model.action_head.logits(flat.clone());
        compare(
            "cbet_logits",
            logits.clone(),
            &read_f32(&root, "cbet_logits"),
            1e-4,
        );
        let offsets = model.action_head.offsets(flat.clone());
        compare(
            "cbet_offsets",
            offsets.clone(),
            &read_f32(&root, "cbet_offsets"),
            1e-5,
        );
        let centers = load_centers(&root, &manifest, &device);
        compare(
            "decoded_action",
            model.action_head.vqvae_model.decode(centers.clone()),
            &read_f32(&root, "decoded_action"),
            5e-6,
        );
        compare(
            "sampled_offsets",
            model.action_head.gather_offsets(offsets, centers.clone()),
            &read_f32(&root, "sampled_offsets"),
            5e-6,
        );
        let actions = model.act(flat, centers);
        compare(
            "action_chunk",
            actions.clone(),
            &read_f32(&root, "action_chunk"),
            1e-6,
        );

        // 再验证 Pneuma 的 processor 导入：单步 state/图像与官方归一化一致，
        // 动作反归一化与官方 postprocessor 一致。
        let (features, action) = deployment_specs();
        let (pre, post) = import_pipelines(&checkpoint, &features, &action).expect("pipelines");
        let context = Context {
            device: device.clone(),
            mode: Mode::Eval,
        };
        let raw_state: Tensor<3> = load(&root, &manifest, "raw_state", &device);
        let state_step = raw_state
            .slice([0..1, 0..1, 0..2])
            .reshape([2])
            .into_data()
            .try_to_vec::<f32>()
            .expect("state step");
        let raw_image = read_f32(&root, "raw_image");
        let mut hwc = Vec::with_capacity(96 * 96 * 3);
        for y in 0..96 {
            for x in 0..96 {
                for channel in 0..3 {
                    hwc.push(raw_image[channel * 96 * 96 + y * 96 + x] as u8);
                }
            }
        }
        let mut batch = Batch {
            tasks: vec!["pusht".into()],
            ..Batch::default()
        };
        batch
            .values
            .insert("observation.state".into(), Data::f32(state_step, vec![2]));
        batch
            .values
            .insert("observation.image".into(), Data::u8(hwc, vec![96, 96, 3]));
        let mut prepared = pre.run(batch, &context).expect("preprocessor");
        compare(
            "preprocessor_state",
            prepared
                .take("observation.state")
                .expect("state")
                .into_float2()
                .expect("state tensor"),
            &read_f32(&root, "state_normalized")[..2],
            1e-6,
        );
        compare(
            "preprocessor_image",
            prepared
                .take("observation.image")
                .expect("image")
                .into_float4()
                .expect("image tensor"),
            &read_f32(&root, "image_normalized")[..3 * 96 * 96],
            1e-7,
        );
        let predicted = Batch {
            values: [("action".into(), Data::Float3(actions))].into(),
            ..Batch::default()
        };
        let mut canonical = post.run(predicted, &context).expect("postprocessor");
        compare(
            "canonical_action",
            canonical
                .take("action")
                .expect("action")
                .into_float3()
                .expect("action tensor"),
            &read_f32(&root, "canonical_action"),
            2e-4,
        );
    }

    fn deployment_specs() -> (Vec<FeatureSpec>, FeatureSpec) {
        let state = FeatureSpec {
            name: "observation.state".into(),
            shape: vec![2],
            dtype: "float32".into(),
            kind: "STATE".into(),
            ..FeatureSpec::default()
        };
        let image = FeatureSpec {
            name: "observation.image".into(),
            shape: vec![96, 96, 3],
            dtype: "uint8".into(),
            kind: "rgb".into(),
            ..FeatureSpec::default()
        };
        let action = FeatureSpec {
            name: "action".into(),
            shape: vec![2],
            dtype: "float32".into(),
            kind: "ACTION".into(),
            ..FeatureSpec::default()
        };
        (vec![state, image], action)
    }
}
