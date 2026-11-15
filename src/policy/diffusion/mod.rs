//! Burn 原生 Diffusion Policy：ResNet18 观测编码、1D 条件 U-Net 与 DDPM 推理。

mod config;
mod processing;
mod scheduler;
mod unet;
mod vision;

use std::collections::VecDeque;
use std::path::Path;
use std::sync::Mutex;

use anyhow::{Context, Result, ensure};
use burn::module::Module;
use burn::tensor::{Device, Distribution, Int, Tensor};
use burn_store::{
    FloatCastAdapter, ModuleAdapter, ModuleSnapshot, PyTorchToBurnAdapter, SafetensorsStore,
};

use crate::contract::FeatureSpec;
use crate::policy::Policy;
use crate::processor::{Batch, Data, Pipeline};

use config::DiffusionConfig;
use scheduler::DiffusionScheduler;
use unet::DiffusionUnet;
use vision::DiffusionRgbEncoder;

#[derive(Module, Debug)]
struct DiffusionNet {
    rgb_encoder: DiffusionRgbEncoder,
    unet: DiffusionUnet,
    #[module(skip)]
    obs_steps: usize,
    #[module(skip)]
    horizon: usize,
    #[module(skip)]
    action_steps: usize,
    #[module(skip)]
    action_dim: usize,
    #[module(skip)]
    state_dim: usize,
    #[module(skip)]
    inference_steps: usize,
}

impl DiffusionNet {
    fn init(cfg: &DiffusionConfig, device: &Device) -> Self {
        let image_features = cfg.spatial_softmax_num_keypoints * 2;
        let global_cond_dim = (cfg.state_dim() + image_features) * cfg.n_obs_steps;
        Self {
            rgb_encoder: DiffusionRgbEncoder::init(
                Some(cfg.crop()),
                cfg.image_shape(),
                cfg.spatial_softmax_num_keypoints,
                device,
            ),
            unet: DiffusionUnet::init(cfg, global_cond_dim, device),
            obs_steps: cfg.n_obs_steps,
            horizon: cfg.horizon,
            action_steps: cfg.n_action_steps,
            action_dim: cfg.action_dim(),
            state_dim: cfg.state_dim(),
            inference_steps: cfg.inference_steps(),
        }
    }

    /// 图像与 state 按时间拼接后展平，`[B, n_obs_steps*(state+64)]`。
    fn global_cond(&self, images: Tensor<5>, state: Tensor<3>) -> Tensor<2> {
        let [batch, steps, channels, height, width] = images.dims();
        let features =
            self.rgb_encoder
                .forward(images.reshape([batch * steps, channels, height, width]));
        let feature_dim = features.dims()[1];
        let features = features.reshape([batch, steps, feature_dim]);
        let cond = Tensor::cat(vec![state, features], 2);
        let [_, steps, width] = cond.dims();
        cond.reshape([batch, steps * width])
    }

    fn timestep(value: usize, device: &Device) -> Tensor<1, Int> {
        Tensor::<1, Int>::from_data([value as i64], device)
    }

    /// 用新采样的噪声完成全部去噪步。
    fn sample(
        &self,
        cond: Tensor<2>,
        noise: Tensor<3>,
        scheduler: &DiffusionScheduler,
        clip: f32,
    ) -> Tensor<3> {
        let device = noise.device();
        let mut sample = noise;
        for timestep in (0..self.inference_steps).rev() {
            let input = Self::timestep(timestep, &device);
            let model_output = self.unet.forward(sample.clone(), input, cond.clone());
            let step_noise = Tensor::random(
                [1, self.horizon, self.action_dim],
                Distribution::Normal(0.0, 1.0),
                &device,
            );
            let step_noise = crate::policy::to_model_dtype(step_noise, &device);
            sample = scheduler.step(sample, model_output, timestep, &step_noise, clip);
        }
        sample
    }

    /// 从完整轨迹裁出当前可执行的动作块。
    fn crop(&self, sample: Tensor<3>) -> Tensor<3> {
        let start = self.obs_steps - 1;
        sample.slice([0..1, start..start + self.action_steps, 0..self.action_dim])
    }
}

/// 观测历史的键：每步只保留预处理后的 state 与单相机图像。
type Observation = (Tensor<2>, Tensor<4>);

pub struct DiffusionPolicy {
    model: DiffusionNet,
    cfg: DiffusionConfig,
    device: Device,
    scheduler: DiffusionScheduler,
    history: Mutex<VecDeque<Observation>>,
}

fn read_config(path: &Path) -> Result<DiffusionConfig> {
    let config_path = path.join("config.json");
    let raw = std::fs::read(&config_path)
        .with_context(|| format!("reading Diffusion config {}", config_path.display()))?;
    let cfg: DiffusionConfig = serde_json::from_slice(&raw)
        .with_context(|| format!("parsing Diffusion config {}", config_path.display()))?;
    cfg.validate()?;
    Ok(cfg)
}

pub(crate) fn import_pipelines(
    path: &Path,
    features: &[FeatureSpec],
    action: &FeatureSpec,
) -> Result<(Pipeline, Pipeline)> {
    if !path.join("policy_preprocessor.json").is_file() {
        anyhow::bail!(
            "Diffusion checkpoint has no policy_preprocessor.json; run scripts/migrate_diffusion_checkpoint.py first"
        );
    }
    let cfg = read_config(path)?;
    processing::import_pipelines(path, &cfg, features, action)
}

impl DiffusionPolicy {
    pub fn import_lerobot(path: &Path, device: &Device) -> Result<(Self, Vec<String>)> {
        let cfg = read_config(path)?;
        let scheduler = DiffusionScheduler::new(cfg.num_train_timesteps, &cfg.beta_schedule)?;
        let model = DiffusionNet::init(&cfg, device);
        let mut policy = Self {
            model,
            cfg,
            device: device.clone(),
            scheduler,
            history: Mutex::new(VecDeque::new()),
        };
        let weights = path.join("model.safetensors");
        let mut store = SafetensorsStore::from_file(&weights)
            .with_from_adapter(
                PyTorchToBurnAdapter
                    .chain(FloatCastAdapter::to(crate::policy::model_dtype(device))),
            )
            .allow_partial(true);
        for (from, to) in [
            (r"^diffusion\.", ""),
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
                r"^unet\.diffusion_step_encoder\.1\.",
                "unet.diffusion_step_encoder.linear1.",
            ),
            (
                r"^unet\.diffusion_step_encoder\.3\.",
                "unet.diffusion_step_encoder.linear3.",
            ),
            (r"\.cond_encoder\.1\.", ".cond_encoder.linear."),
            (
                r"^unet\.down_modules\.(\d+)\.0\.",
                "unet.down_modules.$1.res1.",
            ),
            (
                r"^unet\.down_modules\.(\d+)\.1\.",
                "unet.down_modules.$1.res2.",
            ),
            (
                r"^unet\.down_modules\.(\d+)\.2\.",
                "unet.down_modules.$1.downsample.",
            ),
            (r"^unet\.up_modules\.(\d+)\.0\.", "unet.up_modules.$1.res1."),
            (r"^unet\.up_modules\.(\d+)\.1\.", "unet.up_modules.$1.res2."),
            (
                r"^unet\.up_modules\.(\d+)\.2\.",
                "unet.up_modules.$1.upsample.",
            ),
            (r"^unet\.final_conv\.0\.", "unet.final_conv.block."),
            (r"^unet\.final_conv\.1\.", "unet.final_conv.out."),
            (r"\.conv1\.block\.0\.", ".conv1.conv."),
            (r"\.conv1\.block\.1\.", ".conv1.norm."),
            (r"\.conv2\.block\.0\.", ".conv2.conv."),
            (r"\.conv2\.block\.1\.", ".conv2.norm."),
            (r"\.block\.0\.", ".conv."),
            (r"\.block\.1\.", ".norm."),
        ] {
            store = store.with_key_remapping(from, to);
        }
        let applied = policy
            .model
            .load_from(&mut store)
            .with_context(|| format!("loading Diffusion weights {}", weights.display()))?;
        ensure!(
            applied.missing.is_empty() && applied.errors.is_empty(),
            "incomplete Diffusion weights: missing={:?} errors={:?}",
            applied.missing,
            applied.errors
        );
        let unused = applied.unused;
        tracing::info!(
            applied = applied.applied.len(),
            unused = unused.len(),
            device = ?policy.device,
            "Diffusion weights imported"
        );
        Ok((policy, unused))
    }

    pub fn horizon(&self) -> (u64, u64) {
        (
            self.cfg.n_action_steps as u64,
            self.cfg.n_action_steps as u64,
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

impl Policy for DiffusionPolicy {
    fn predict(&self, mut batch: Batch) -> Result<Batch> {
        let state = batch.take("observation.state")?.into_float2()?;
        ensure!(
            state.dims() == [1, self.model.state_dim],
            "Diffusion Policy requires one prepared state sample"
        );
        let (camera, _) = self
            .cfg
            .image_feature()
            .expect("validated Diffusion camera");
        let image = batch.take(camera)?.into_float4()?;
        let [channels, height, width] = self.cfg.image_shape();
        ensure!(
            image.dims() == [1, channels, height, width],
            "Diffusion Policy requires one prepared image sample"
        );
        let state = crate::policy::to_model_dtype(state, &self.device);
        let image = crate::policy::to_model_dtype(image, &self.device);
        let (states, images) = self.observe(state, image);
        let cond = self.model.global_cond(images, states);
        let noise = Tensor::random(
            [1, self.model.horizon, self.model.action_dim],
            Distribution::Normal(0.0, 1.0),
            &self.device,
        );
        let noise = crate::policy::to_model_dtype(noise, &self.device);
        let sample = self.model.sample(
            cond,
            noise,
            &self.scheduler,
            self.cfg.clip_sample_range as f32,
        );
        let action = self.model.crop(sample);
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
        DiffusionPolicy::reset(self);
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

    /// 把 `[N,1,H,A]` 的逐步噪声拆成 N 个 `[1,H,A]`。
    fn split_noises(
        flat: &[f32],
        shape: &[usize],
        count: usize,
        device: &Device,
    ) -> Vec<Tensor<3>> {
        let width: usize = shape.iter().product();
        flat.chunks_exact(width)
            .take(count)
            .map(|values| {
                Tensor::from_data(TensorData::new(values.to_vec(), shape.to_vec()), device)
            })
            .collect()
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

    /// 与 LeRobot CPU/F32 参照比较编码、全局条件、100 步 U-Net 与最终动作。
    #[test]
    #[ignore = "需要 LeRobot 参照；PNEUMA_DIFFUSION_REF=<dump_diffusion_reference.py 输出目录>"]
    fn matches_lerobot_reference() {
        let root =
            PathBuf::from(std::env::var("PNEUMA_DIFFUSION_REF").expect("PNEUMA_DIFFUSION_REF"));
        let manifest: serde_json::Value =
            serde_json::from_slice(&std::fs::read(root.join("manifest.json")).expect("manifest"))
                .expect("manifest json");
        let checkpoint = PathBuf::from(manifest["checkpoint"].as_str().expect("checkpoint"));
        let device = Device::flex();
        let (policy, unused) =
            DiffusionPolicy::import_lerobot(&checkpoint, &device).expect("loading Diffusion");
        println!("unused weight keys: {unused:?}");
        let model = &policy.model;

        let images: Tensor<5> = load(&root, &manifest, "image_normalized", &device);
        let state: Tensor<3> = load(&root, &manifest, "state_normalized", &device);
        let [batch, steps, channels, height, width] = images.dims();
        let features = model.rgb_encoder.forward(images.clone().reshape([
            batch * steps,
            channels,
            height,
            width,
        ]));
        compare(
            "rgb_features",
            features,
            &read_f32(&root, "rgb_features"),
            5e-5,
        );
        let cond = model.global_cond(images, state);
        compare(
            "global_cond",
            cond.clone(),
            &read_f32(&root, "global_cond"),
            5e-5,
        );
        let alphas = policy.scheduler.alphas_cumprod().to_vec();
        let width = alphas.len();
        compare(
            "alphas_cumprod",
            Tensor::<1>::from_data(TensorData::new(alphas, [width]), &device),
            &read_f32(&root, "alphas_cumprod"),
            5e-7,
        );

        let noise: Tensor<3> = load(&root, &manifest, "noise", &device);
        let steps = policy.cfg.inference_steps();
        let noises = split_noises(
            &read_f32(&root, "ddpm_noise"),
            &shape_of(&manifest, "noise"),
            steps - 1,
            &device,
        );
        assert_eq!(noises.len(), steps - 1);
        let zero = Tensor::zeros([1, model.horizon, model.action_dim], &device);
        let clip = policy.cfg.clip_sample_range as f32;
        let mut sample = noise;
        let mut outputs = Vec::with_capacity(steps);
        for (index, timestep) in (0..steps).rev().enumerate() {
            let input = DiffusionNet::timestep(timestep, &device);
            let output = model.unet.forward(sample.clone(), input, cond.clone());
            outputs.push(output.clone());
            let step_noise = if timestep > 0 { &noises[index] } else { &zero };
            sample = policy
                .scheduler
                .step(sample, output, timestep, step_noise, clip);
        }
        assert_eq!(outputs.len(), steps);
        compare(
            "unet_outputs",
            Tensor::stack::<4>(outputs, 0),
            &read_f32(&root, "unet_outputs"),
            5e-5,
        );
        compare(
            "sample_final",
            sample.clone(),
            &read_f32(&root, "sample_final"),
            1e-6,
        );
        let actions = model.crop(sample);
        compare(
            "actions",
            actions.clone(),
            &read_f32(&root, "actions"),
            1e-6,
        );

        // Pneuma 的 processor 导入：单步归一化与官方一致，动作反归一化一致。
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
            1e-6,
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
            1e-4,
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
