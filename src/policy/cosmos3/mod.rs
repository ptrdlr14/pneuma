//! Cosmos3 Edge：世界动作模型。
//!
//! 结构为 Nemotron-3-Dense-VL 与动作 DiT 的 MoT 主干，加 Wan2.2 VAE 和 UniPC 采样。
//! 当前进度：配置解析、SigLIP2 视觉塔、patch merger、MoT 文本主干、Wan2.2 VAE 编码器、
//! 生成流嵌入、uniPC 采样、联合位置索引、整网接线、运行时循环与推理主体已实现。处理器、
//! 合约与协议接入尚未实现，服务不注册该策略。

pub(crate) mod canvas;
pub mod config;
mod gen_embed;
mod net;
mod positions;
mod processing;
mod prompt;
mod runtime;
mod sampler;
mod text;
mod vae;
mod vision;

use std::path::PathBuf;

use anyhow::{Result, ensure};
use burn::tensor::{Device, Tensor};

use crate::{
    policy::Policy,
    processor::{Batch, Data},
};

use self::config::Cosmos3Config;
pub(crate) use prompt::{Canvas, caption, text as prompt_text};

use positions::{GenGrid, GenPlan, append_generation, understanding_positions};
use runtime::{Cosmos3Runtime, FlowState, Prompt, SequencePlan};

/// Cosmos3 Edge 策略：VAE 编码条件帧、生成流嵌入、uniPC 采样。
pub struct Cosmos3Policy {
    runtime: Cosmos3Runtime,
    cfg: Cosmos3Config,
    device: Device,
    /// 动作维度（真实通道数），由部署合约给出。
    action_dim: usize,
}

/// Cosmos3 Edge 策略的构造配置。
///
/// 用 bon 生成具名 builder；`init` 只构建模型结构，
/// 权重由 LeRobot checkpoint 导入。
#[derive(Debug, bon::Builder)]
#[builder(start_fn = new)]
pub struct Cosmos3PolicyConfig {
    #[builder(into)]
    path: PathBuf,
    device: Device,
}

impl Cosmos3PolicyConfig {
    /// 解析 `config.json` 并构建未加载权重的策略。
    pub fn init(&self) -> Result<Cosmos3Policy> {
        let cfg = config::parse(&self.path.join("config.json"))?;
        let device = self.device.clone();
        let runtime = Cosmos3Runtime::init(&cfg, &device);
        Ok(Cosmos3Policy {
            runtime,
            cfg,
            device,
            action_dim: 7,
        })
    }

    /// 从 LeRobot checkpoint 导入权重并构建两条管线。
    pub fn import_configured(
        &self,
        features: &[crate::contract::FeatureSpec],
        action: &crate::contract::FeatureSpec,
    ) -> Result<(
        Cosmos3Policy,
        crate::processor::Pipeline,
        crate::processor::Pipeline,
        Vec<String>,
    )> {
        let cfg = config::parse(&self.path.join("config.json"))?;
        processing::validate_contract(&cfg, features, action)?;
        let tokenizer_dir = self.path.join("tokenizer");
        let (pre, post) = processing::import_pipelines(&cfg, &tokenizer_dir, features, action)?;
        let device = self.device.clone();
        let (runtime, unused) = Cosmos3Runtime::import_lerobot(&self.path, &cfg, &device)?;
        let action_dim = action.shape[0] as usize;
        Ok((
            Cosmos3Policy {
                runtime,
                cfg,
                device,
                action_dim,
            },
            pre,
            post,
            unused,
        ))
    }
}

impl Cosmos3Policy {
    pub fn horizon(&self) -> (u64, u64) {
        (self.cfg.chunk_size as u64, self.cfg.n_action_steps as u64)
    }

    pub fn device(&self) -> Device {
        self.device.clone()
    }
}

impl Cosmos3Policy {
    /// 由 token 序列构造理解流位置，再追加生成流位置。
    fn prompt(
        &self,
        tokens: Vec<i64>,
        grid: GenGrid,
        action_offset: i64,
        text_len: usize,
    ) -> Prompt {
        let kinds = vec![0u8; text_len];
        let text = understanding_positions(&kinds, &[], 2);
        let plan = GenPlan {
            batch: 1,
            text_len,
            grid,
            second_per_frame: (self.cfg.vae.scale_factor_temporal as f64
                / self.cfg.fps.unwrap_or(20.0)) as f32,
            num_actions: self.cfg.chunk_size + usize::from(self.cfg.use_state),
            action_offset,
        };
        let positions = append_generation([&text[0], &text[1], &text[2]], &plan, &self.cfg);
        Prompt {
            tokens,
            positions,
            image: None,
            image_span: 0..0,
        }
    }
}

impl Policy for Cosmos3Policy {
    fn predict(&self, batch: Batch) -> Result<Batch> {
        self.predict_with_noise(batch, None)
    }
}

impl Cosmos3Policy {
    /// 推理主体；`noise` 为 `None` 时按标准正态采样，测试可传入固定噪声。
    pub(crate) fn predict_with_noise(
        &self,
        mut batch: Batch,
        noise: Option<FlowState>,
    ) -> Result<Batch> {
        let device = self.device.clone();
        let canvas = match batch.take("observation.images.canvas")? {
            Data::Float4(canvas) => canvas,
            _ => anyhow::bail!("cosmos3 requires a float canvas image"),
        };
        let state = match batch.take("observation.state")? {
            Data::Float2(state) => state,
            _ => anyhow::bail!("cosmos3 requires a float state vector"),
        };
        let canvas = crate::policy::to_model_dtype(canvas, &device);
        let state = crate::policy::to_model_dtype(state, &device);
        let tokens: Vec<i64> = match batch.take("observation.language.tokens")? {
            Data::Int2(tokens) => tokens.into_data().iter::<i64>().collect(),
            _ => anyhow::bail!("cosmos3 requires prepared integer tokens"),
        };
        let negative: Option<Vec<i64>> =
            match batch.values.remove("observation.language.negative_tokens") {
                Some(Data::Int2(tokens)) => Some(tokens.into_data().iter::<i64>().collect()),
                Some(other) => {
                    anyhow::bail!("negative tokens must be integer, got {:?}", other.shape())
                }
                None => None,
            };
        ensure!(
            self.cfg.guidance_scale == 1.0 || negative.is_some(),
            "cosmos3 needs observation.language.negative_tokens when guidance_scale != 1"
        );

        let cfg = &self.cfg;
        let plan = SequencePlan::new(cfg);
        let latent_frames = plan.video_condition.len();
        let action_count = plan.action_condition.len();

        // 条件帧编码后放到第 0 个隐变量帧，其余为零。
        let encoded = self.runtime.encode_condition(canvas, cfg, &device)?;
        let shape = encoded.dims();
        let mut video = Tensor::<5>::zeros(
            [1, cfg.vae.z_dim, latent_frames, shape[3], shape[4]],
            &device,
        );
        video = video.slice_assign(
            [0..1, 0..cfg.vae.z_dim, 0..1, 0..shape[3], 0..shape[4]],
            encoded,
        );

        // 动作序列：状态占第一个 token。
        let mut actions = Tensor::<3>::zeros([1, action_count, cfg.max_action_dim], &device);
        let state = pad_state(&state, cfg.max_action_dim, &device);
        actions = actions.slice_assign([0..1, 0..1, 0..cfg.max_action_dim], state);

        let noise = noise.unwrap_or_else(|| FlowState {
            video: Tensor::random(
                [1, cfg.vae.z_dim, latent_frames, shape[3], shape[4]],
                burn::tensor::Distribution::Normal(0.0, 1.0),
                &device,
            ),
            actions: Tensor::random(
                [1, action_count, cfg.max_action_dim],
                burn::tensor::Distribution::Normal(0.0, 1.0),
                &device,
            ),
        });
        let noise = FlowState {
            video: crate::policy::to_model_dtype(noise.video, &device),
            actions: crate::policy::to_model_dtype(noise.actions, &device),
        };
        let start = self
            .runtime
            .add_noise(&FlowState { video, actions }, &noise, &plan, &device);

        let grid = GenGrid {
            frames: latent_frames,
            height: shape[3],
            width: shape[4],
        };
        let text_len = tokens.len();
        let prompt = self.prompt(tokens, grid, plan.action_offset, text_len);
        let negative = negative.map(|tokens| {
            let length = tokens.len();
            self.prompt(tokens, grid, plan.action_offset, length)
        });
        let rope = Cosmos3Runtime::rope(cfg);
        let velocity = self.runtime.guided_velocity(
            cfg,
            &prompt,
            negative.as_ref(),
            &plan,
            &rope,
            cfg.domain_id.min(cfg.num_embodiment_domains - 1),
            self.action_dim,
            &device,
        );
        let sampled = self
            .runtime
            .sample(cfg, velocity, start, cfg.num_inference_steps, &device);
        let predicted = if cfg.use_state {
            sampled
                .actions
                .slice([0..1, 1..action_count, 0..self.action_dim])
        } else {
            sampled
                .actions
                .slice([0..1, 0..action_count, 0..self.action_dim])
        };
        batch.values.clear();
        batch.values.insert(
            "action".into(),
            Data::Float3(predicted.cast(burn::tensor::DType::F32)),
        );
        Ok(batch)
    }
}

/// 状态补零到 `width`，超出时截断。
fn pad_state(state: &Tensor<2>, width: usize, device: &Device) -> Tensor<3> {
    let [_, dim] = state.dims();
    let mut values = state.clone().reshape([1, 1, dim]);
    if dim < width {
        let zeros = burn::tensor::Tensor::<3>::zeros([1, 1, width - dim], device);
        values = Tensor::cat(vec![values, zeros], 2);
    } else if dim > width {
        values = values.slice([0..1, 0..1, 0..width]);
    }
    values
}

#[cfg(test)]
mod smoke {
    use super::*;
    use burn::tensor::TensorData;
    use std::collections::BTreeMap;

    /// 随机权重下的形状与数值冒烟测试：验证整条推理能跑通且输出有限。
    #[test]
    #[ignore = "随机权重冒烟测试，耗时较长"]
    fn predicts_finite_actions() {
        let device = Device::flex();
        let cfg = Cosmos3Config {
            guidance_scale: 1.0,
            ..Cosmos3Config::default()
        };
        let runtime = Cosmos3Runtime::init(&cfg, &device);
        let policy = Cosmos3Policy {
            runtime,
            cfg,
            device: device.clone(),
            action_dim: 7,
        };
        let mut values = BTreeMap::new();
        values.insert(
            "observation.images.canvas".to_string(),
            Data::Float4(Tensor::zeros([1, 3, 256, 256], &device)),
        );
        values.insert(
            "observation.state".to_string(),
            Data::Float2(Tensor::zeros([1, 7], &device)),
        );
        values.insert(
            "observation.language.tokens".to_string(),
            Data::Int2(Tensor::<2, burn::tensor::Int>::from_data(
                TensorData::new(vec![2i64, 5, 6, 7, 8], [1, 5]),
                &device,
            )),
        );
        let batch = Batch {
            values,
            tasks: Vec::new(),
        };
        let out = policy.predict(batch).expect("predict");
        let action = match &out.values["action"] {
            Data::Float3(action) => action,
            other => panic!("unexpected action type {:?}", other.shape()),
        };
        assert_eq!(action.dims(), [1, 32, 7]);
        let values: Vec<f32> = action.clone().into_data().try_to_vec().expect("action");
        assert!(
            values.iter().all(|value| value.is_finite()),
            "non-finite action"
        );
    }
}
