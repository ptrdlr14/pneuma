//! X-VLA：Florence-2 编码器 + soft-prompt 动作 Transformer。
//!
//! 推理按官方 10 步 Euler flow 生成 20 维 ee6d 动作，再转换为 LIBERO 的 7 维动作。

mod config;
mod processing;
mod text;
mod tokenizer;
mod transformer;
mod vision;

use std::path::PathBuf;

use anyhow::{Context, Result, ensure};
use burn::module::Module;
use burn::tensor::activation::sigmoid;
use burn::tensor::{Device, Tensor, TensorData, s};
use burn_store::{
    FloatCastAdapter, ModuleAdapter, ModuleSnapshot, PyTorchToBurnAdapter, SafetensorsStore,
};

use crate::contract::FeatureSpec;
use crate::policy::Policy;
use crate::processor::{Batch, Data};

use self::config::{ACTION_DIM, GRIPPER_DIMS, XvlaConfig};
use self::text::BartEncoder;
use self::tokenizer::XvlaTokenizer;
use self::transformer::{SoftPromptedTransformer, TransformerInputs};
use self::vision::{FlorenceProjector, FlorenceVision};

#[derive(Module, Debug)]
struct XvlaNet {
    vision: FlorenceVision,
    projector: FlorenceProjector,
    language: BartEncoder,
    transformer: SoftPromptedTransformer,
}

pub struct XvlaPolicy {
    net: XvlaNet,
    tokenizer: XvlaTokenizer,
    cfg: XvlaConfig,
    device: Device,
    domain: usize,
}

/// X-VLA 策略的构造配置。
///
/// BART 分词器不随 checkpoint 发布；默认从 `path/tokenizer` 读取，
/// 可用 `tokenizer_path` 覆盖。
#[derive(Debug, bon::Builder)]
#[builder(start_fn = new)]
pub struct XvlaPolicyConfig {
    #[builder(into)]
    path: PathBuf,
    tokenizer_path: Option<PathBuf>,
    device: Device,
}

impl XvlaPolicyConfig {
    fn tokenizer_dir(&self) -> PathBuf {
        self.tokenizer_path
            .clone()
            .unwrap_or_else(|| self.path.join("tokenizer"))
    }

    pub fn import_configured(
        &self,
        features: &[FeatureSpec],
        action: &FeatureSpec,
    ) -> Result<(
        XvlaPolicy,
        crate::processor::Pipeline,
        crate::processor::Pipeline,
        Vec<String>,
    )> {
        let cfg = config::parse(&self.path.join("config.json"))?;
        let (preprocessor, postprocessor, tokenizer_settings, domain) =
            processing::import_pipelines(&self.path, &cfg)?;
        processing::validate_contract(&cfg, features, action)?;
        let tokenizer = XvlaTokenizer::load(
            &self.tokenizer_dir(),
            tokenizer_settings.max_length,
            &tokenizer_settings.padding,
            &tokenizer_settings.padding_side,
        )?;
        let (policy, unused) = self.import_lerobot(cfg, tokenizer, domain)?;
        Ok((policy, preprocessor, postprocessor, unused))
    }

    fn import_lerobot(
        &self,
        cfg: XvlaConfig,
        tokenizer: XvlaTokenizer,
        domain: usize,
    ) -> Result<(XvlaPolicy, Vec<String>)> {
        let weights = self.path.join("model.safetensors");
        let mut net = XvlaNet {
            vision: FlorenceVision::init(&cfg, &self.device)?,
            projector: FlorenceProjector::init(&cfg, &self.device),
            language: BartEncoder::init(&cfg, &self.device),
            transformer: SoftPromptedTransformer::init(
                &cfg,
                cfg.florence_config.vision_config.projection_dim,
                cfg.max_state_dim,
                &self.device,
            ),
        };
        let applied = load_weights(&mut net, &weights, &self.device)?;
        ensure!(
            applied.missing.is_empty() && applied.errors.is_empty(),
            "incomplete xvla weights: missing={:?} errors={:?}",
            applied.missing,
            applied.errors
        );
        tracing::info!(
            applied = applied.applied.len(),
            unused = applied.unused.len(),
            device = ?self.device,
            "xvla weights imported"
        );
        Ok((
            XvlaPolicy {
                net,
                tokenizer,
                cfg,
                device: self.device.clone(),
                domain,
            },
            applied.unused,
        ))
    }
}

/// 官方 checkpoint 的 vendored 布局；BART 的 `final_logits_bias` 不参与推理。
fn load_weights(
    net: &mut XvlaNet,
    weights: &std::path::Path,
    device: &Device,
) -> Result<burn_store::ApplyResult> {
    let mut store = SafetensorsStore::from_file(weights)
        .with_from_adapter(PyTorchToBurnAdapter.chain(FloatCastAdapter::to(
            crate::policy::model_dtype(device),
        )))
        .allow_partial(true)
        .with_key_remapping(r"^model\.", "")
        .with_key_remapping(r"^vlm\.vision_tower\.", "vision.")
        .with_key_remapping(
            r"^vision\.blocks\.(\d+)\.(\d+)\.(spatial_block|channel_block)\.conv1\.fn\.dw\.",
            "vision.blocks.$1.$2.$3.conv1.",
        )
        .with_key_remapping(
            r"^vision\.blocks\.(\d+)\.(\d+)\.(spatial_block|channel_block)\.conv2\.fn\.dw\.",
            "vision.blocks.$1.$2.$3.conv2.",
        )
        .with_key_remapping(
            r"^vision\.blocks\.(\d+)\.(\d+)\.(spatial_block|channel_block)\.(window_attn|channel_attn)\.norm\.",
            "vision.blocks.$1.$2.$3.norm1.",
        )
        .with_key_remapping(
            r"^vision\.blocks\.(\d+)\.(\d+)\.(spatial_block|channel_block)\.(window_attn|channel_attn)\.fn\.",
            "vision.blocks.$1.$2.$3.$4.",
        )
        .with_key_remapping(
            r"^vision\.blocks\.(\d+)\.(\d+)\.(spatial_block|channel_block)\.ffn\.norm\.",
            "vision.blocks.$1.$2.$3.norm2.",
        )
        .with_key_remapping(
            r"^vision\.blocks\.(\d+)\.(\d+)\.(spatial_block|channel_block)\.ffn\.fn\.net\.",
            "vision.blocks.$1.$2.$3.ffn.net.",
        )
        .with_key_remapping(r"^vlm\.image_projection$", "projector.image_projection")
        .with_key_remapping(r"^vlm\.image_proj_norm\.", "projector.image_proj_norm.")
        .with_key_remapping(r"^vlm\.image_pos_embed\.", "projector.")
        .with_key_remapping(
            r"^vlm\.visual_temporal_embed\.",
            "projector.visual_temporal_embed.",
        )
        .with_key_remapping(r"^vlm\.language_model\.model\.encoder\.", "language.");
    net.load_from(&mut store).context("loading xvla weights")
}

impl XvlaPolicy {
    pub fn horizon(&self) -> (u64, u64) {
        let steps = self.cfg.n_action_steps as u64;
        (steps, steps)
    }

    pub fn device(&self) -> Device {
        self.device.clone()
    }

    /// 官方 `action_space.preprocess`：proprio 与当前动作的夹爪维清零。
    fn clear_gripper<const D: usize>(&self, tensor: Tensor<D>) -> Tensor<D> {
        let mut mask = vec![1f32; ACTION_DIM];
        for dim in GRIPPER_DIMS {
            mask[dim] = 0.0;
        }
        let mut shape = [1; D];
        shape[D - 1] = ACTION_DIM;
        let mask = Tensor::from_data(TensorData::new(mask, shape), &tensor.device());
        tensor * mask
    }

    fn vision_features(&self, images: Vec<Tensor<4>>) -> Result<Tensor<3>> {
        ensure!(
            !images.is_empty(),
            "xvla requires at least one camera per request"
        );
        let total = self.cfg.total_views();
        ensure!(
            images.len() <= total,
            "xvla received {} cameras but the checkpoint supports {total} views",
            images.len()
        );
        for image in &images {
            let [batch, channels, _, _] = image.dims();
            ensure!(
                batch == 1 && channels == 3,
                "xvla expects one RGB view per camera"
            );
        }
        Ok(self
            .net
            .projector
            .forward(self.net.vision.forward(Tensor::cat(images, 0))))
    }

    /// 编码任务、图像与 state；返回动作头的三个条件输入。
    fn encode(&self, batch: &mut Batch) -> Result<(Tensor<3>, Tensor<3>, Tensor<2>)> {
        let state = match batch.take("observation.state")? {
            Data::Float2(state) => {
                ensure!(
                    state.dims() == [1, self.cfg.state_dim()],
                    "state shape differs"
                );
                let [_, width] = state.dims();
                let mut padded = vec![0f32; self.cfg.max_state_dim];
                let values = state.into_data().iter::<f32>().collect::<Vec<_>>();
                padded[..width].copy_from_slice(&values);
                let padded = Tensor::from_data(
                    TensorData::new(padded, [1, self.cfg.max_state_dim]),
                    &self.device,
                );
                crate::policy::to_model_dtype(padded, &self.device)
            }
            other => anyhow::bail!("xvla requires prepared state, got {:?}", other.shape()),
        };
        let mut images = Vec::with_capacity(self.cfg.client_image_features().count());
        for (name, _) in self.cfg.client_image_features() {
            images.push(batch.take(name)?.into_float4()?);
        }
        let task = batch
            .tasks
            .first()
            .context("xvla requires a task string")?
            .clone();
        let (tokens, _) = self.tokenizer.encode(&task)?;
        let features = self.vision_features(images)?;
        let [views, tokens_per_view, width] = features.dims();
        let text = self.net.language.embeddings(&tokens);
        let merged = Tensor::cat(vec![features.clone().slice(s![0..1]), text], 1);
        let vlm = self.net.language.forward(merged);
        let device = features.device();
        let aux = if views > 1 {
            let mut pieces = vec![features.slice(s![1..views])];
            if views < self.cfg.total_views() {
                pieces.push(Tensor::zeros(
                    [self.cfg.total_views() - views, tokens_per_view, width],
                    &device,
                ));
            }
            Tensor::cat(pieces, 0)
        } else {
            Tensor::zeros(
                [
                    self.cfg.total_views().saturating_sub(1),
                    tokens_per_view,
                    width,
                ],
                &device,
            )
        }
        .reshape([1, (self.cfg.total_views() - 1) * tokens_per_view, width]);
        Ok((vlm, aux, state))
    }

    /// 官方 `generate_actions` 的 10 步 Euler flow 与夹爪后处理。
    fn sample(
        &self,
        vlm: Tensor<3>,
        aux: Tensor<3>,
        proprio: Tensor<2>,
        noise: Tensor<3>,
    ) -> Tensor<3> {
        let mut action = Tensor::<3>::zeros([1, self.cfg.chunk_size, ACTION_DIM], &self.device);
        let steps = self.cfg.num_denoising_steps;
        for index in (1..=steps).rev() {
            let t = index as f32 / steps as f32;
            let x_t = noise.clone() * (t as f64) + action * ((1.0 - t) as f64);
            action = self.net.transformer.forward(TransformerInputs {
                domain: self.domain,
                vlm_features: vlm.clone(),
                aux_visual: aux.clone(),
                action: self.clear_gripper(x_t),
                proprio: self.clear_gripper(proprio.clone()),
                t,
            });
        }
        self.postprocess(action)
    }

    /// 返回动作头输出的 7 维 LIBERO 动作。
    fn predict_with_noise(&self, mut batch: Batch, noise: Tensor<3>) -> Result<Batch> {
        let (vlm, aux, proprio) = self.encode(&mut batch)?;
        let action = self.sample(vlm, aux, proprio, noise);
        let canonical = canonical_actions(&action)?;
        batch.values.clear();
        batch
            .values
            .insert("action".into(), Data::Float3(canonical));
        Ok(batch)
    }

    /// 官方 `EE6DActionSpace.postprocess`：只对夹爪维做 sigmoid。
    fn postprocess(&self, action: Tensor<3>) -> Tensor<3> {
        let [batch, steps, width] = action.dims();
        let mut output = action;
        for dim in GRIPPER_DIMS {
            let values = sigmoid(output.clone().slice(s![.., .., dim..dim + 1]));
            output = output.slice_assign(s![.., .., dim..dim + 1], values);
        }
        output.reshape([batch, steps, width])
    }
}

impl Policy for XvlaPolicy {
    fn predict(&self, batch: Batch) -> Result<Batch> {
        let noise = crate::policy::random_noise([1, self.cfg.chunk_size, ACTION_DIM], &self.device);
        self.predict_with_noise(batch, crate::policy::to_model_dtype(noise, &self.device))
    }
}

/// `XVLARotation6DToAxisAngleProcessorStep`：位置、轴角、二值夹爪。
fn canonical_actions(action: &Tensor<3>) -> Result<Tensor<3>> {
    let [batch, steps, width] = action.dims();
    ensure!(batch == 1 && width == ACTION_DIM, "unexpected action shape");
    let values = action.clone().into_data().iter::<f32>().collect::<Vec<_>>();
    let mut output = Vec::with_capacity(steps * 7);
    for step in 0..steps {
        let row = &values[step * ACTION_DIM..(step + 1) * ACTION_DIM];
        output.extend_from_slice(&row[0..3]);
        let axis_angle = rotate6d_to_axis_angle([row[3], row[4], row[5], row[6], row[7], row[8]]);
        output.extend_from_slice(&axis_angle);
        output.push(if row[9] > 0.5 { 1.0 } else { -1.0 });
    }
    Ok(Tensor::from_data(
        TensorData::new(output, [1, steps, 7]),
        &action.device(),
    ))
}

/// 与官方 `utils.rotate6d_to_axis_angle` 相同的 float32 实现。
fn rotate6d_to_axis_angle(r6d: [f32; 6]) -> [f32; 3] {
    let norm = |v: [f32; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let a1 = [r6d[0], r6d[1], r6d[2]];
    let a2 = [r6d[3], r6d[4], r6d[5]];
    let n1 = norm(a1) + 1e-6;
    let b1 = [a1[0] / n1, a1[1] / n1, a1[2] / n1];
    let dot = b1[0] * a2[0] + b1[1] * a2[1] + b1[2] * a2[2];
    let orthogonal = [
        a2[0] - dot * b1[0],
        a2[1] - dot * b1[1],
        a2[2] - dot * b1[2],
    ];
    let n2 = norm(orthogonal) + 1e-6;
    let b2 = [orthogonal[0] / n2, orthogonal[1] / n2, orthogonal[2] / n2];
    let b3 = [
        b1[1] * b2[2] - b1[2] * b2[1],
        b1[2] * b2[0] - b1[0] * b2[2],
        b1[0] * b2[1] - b1[1] * b2[0],
    ];
    // rotation_matrix 的列是 b1、b2、b3；mat2quat 读取的是转置后的元素，
    // 与 numpy 的 `rotation_matrix[i]`（行）一致。
    let m = [
        [b1[0], b2[0], b3[0]],
        [b1[1], b2[1], b3[1]],
        [b1[2], b2[2], b3[2]],
    ];
    let (x, y, z, w) = matrix_to_quaternion(m);
    let w = w.clamp(-1.0, 1.0);
    let denominator = (1.0 - w * w).sqrt();
    if denominator < 1e-6 {
        return [0.0; 3];
    }
    let angle = 2.0 * w.acos();
    [
        x * angle / denominator,
        y * angle / denominator,
        z * angle / denominator,
    ]
}

/// Shepperd 方法；结果与 `mat2quat` 的特征向量一致，并固定 `w >= 0`。
fn matrix_to_quaternion(m: [[f32; 3]; 3]) -> (f32, f32, f32, f32) {
    let trace = m[0][0] + m[1][1] + m[2][2];
    let (mut x, mut y, mut z, mut w);
    if trace > 0.0 {
        let s = (trace + 1.0).sqrt() * 2.0;
        w = 0.25 * s;
        x = (m[2][1] - m[1][2]) / s;
        y = (m[0][2] - m[2][0]) / s;
        z = (m[1][0] - m[0][1]) / s;
    } else if m[0][0] > m[1][1] && m[0][0] > m[2][2] {
        let s = (1.0 + m[0][0] - m[1][1] - m[2][2]).sqrt() * 2.0;
        w = (m[2][1] - m[1][2]) / s;
        x = 0.25 * s;
        y = (m[0][1] + m[1][0]) / s;
        z = (m[0][2] + m[2][0]) / s;
    } else if m[1][1] > m[2][2] {
        let s = (1.0 + m[1][1] - m[0][0] - m[2][2]).sqrt() * 2.0;
        w = (m[0][2] - m[2][0]) / s;
        x = (m[0][1] + m[1][0]) / s;
        y = 0.25 * s;
        z = (m[1][2] + m[2][1]) / s;
    } else {
        let s = (1.0 + m[2][2] - m[0][0] - m[1][1]).sqrt() * 2.0;
        w = (m[1][0] - m[0][1]) / s;
        x = (m[0][2] + m[2][0]) / s;
        y = (m[1][2] + m[2][1]) / s;
        z = 0.25 * s;
    }
    if w < 0.0 {
        x = -x;
        y = -y;
        z = -z;
        w = -w;
    }
    (x, y, z, w)
}

#[cfg(test)]
mod reference {
    use std::path::{Path, PathBuf};

    use super::*;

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

    fn tensor(ref_dir: &Path, name: &str, shape: Vec<usize>, device: &Device) -> Tensor<3> {
        Tensor::from_data(TensorData::new(read_f32(ref_dir, name), shape), device)
    }

    fn image(ref_dir: &Path, name: &str, device: &Device) -> Tensor<4> {
        Tensor::from_data(
            TensorData::new(read_f32(ref_dir, name), [1, 3, 224, 224]),
            device,
        )
    }

    fn max_diff(actual: &[f32], expected: &[f32]) -> f32 {
        assert_eq!(actual.len(), expected.len(), "tensor length differs");
        actual
            .iter()
            .zip(expected)
            .map(|(left, right)| (left - right).abs())
            .fold(0.0, f32::max)
    }

    fn fixture() -> (PathBuf, PathBuf) {
        let reference = PathBuf::from(
            std::env::var("PNEUMA_XVLA_REF").expect("set PNEUMA_XVLA_REF to the dump directory"),
        );
        let model = PathBuf::from(
            std::env::var("PNEUMA_XVLA_MODEL")
                .expect("set PNEUMA_XVLA_MODEL to the checkpoint directory"),
        );
        (reference, model)
    }

    fn fixture_config(model: &Path) -> XvlaConfig {
        config::parse(&model.join("config.json")).expect("parsing config")
    }

    fn fixture_policy(reference: &Path, model: &Path) -> XvlaPolicy {
        let cfg = fixture_config(model);
        let device = Device::default();
        let mut net = XvlaNet {
            vision: FlorenceVision::init(&cfg, &device).expect("vision"),
            projector: FlorenceProjector::init(&cfg, &device),
            language: BartEncoder::init(&cfg, &device),
            transformer: SoftPromptedTransformer::init(
                &cfg,
                cfg.florence_config.vision_config.projection_dim,
                cfg.max_state_dim,
                &device,
            ),
        };
        let applied = load_weights(&mut net, &model.join("model.safetensors"), &device)
            .expect("loading weights");
        assert!(applied.missing.is_empty(), "missing: {:?}", applied.missing);
        assert!(applied.errors.is_empty(), "errors: {:?}", applied.errors);
        let tokenizer_dir = std::env::var("PNEUMA_XVLA_TOKENIZER")
            .map_or_else(|_| model.join("tokenizer"), PathBuf::from);
        let tokenizer =
            XvlaTokenizer::load(&tokenizer_dir, 50, "max_length", "right").expect("tokenizer");
        let _ = reference;
        XvlaPolicy {
            net,
            tokenizer,
            cfg,
            device,
            domain: 3,
        }
    }

    fn task() -> &'static str {
        "pick up the black bowl and place it on the plate"
    }

    #[test]
    #[ignore = "requires PNEUMA_XVLA_REF, PNEUMA_XVLA_MODEL and the BART tokenizer"]
    fn encoder_matches_official_reference() {
        let (reference, model) = fixture();
        let policy = fixture_policy(&reference, &model);
        let device = policy.device.clone();

        let (ids, _) = policy.tokenizer.encode(task()).expect("tokenizer");
        let expected_ids: Vec<i64> = read_f32(&reference, "input_ids")
            .into_iter()
            .map(|value| value as i64)
            .collect();
        assert_eq!(ids, expected_ids, "BART token ids differ");

        let state = read_f32(&reference, "raw_state");
        let mut batch = Batch {
            tasks: vec![task().to_string()],
            ..Default::default()
        };
        batch.values.insert(
            "observation.state".into(),
            Data::Float2(Tensor::from_data(TensorData::new(state, [1, 9]), &device)),
        );
        for (index, (name, _)) in policy.cfg.client_image_features().enumerate() {
            batch.values.insert(
                name.clone(),
                Data::Float4(image(&reference, &format!("model_image_{index}"), &device)),
            );
        }
        let (vlm, aux, proprio) = policy.encode(&mut batch).expect("encoding");

        let features = policy
            .vision_features({
                let mut views = Vec::new();
                for index in 0..2 {
                    views.push(image(&reference, &format!("model_image_{index}"), &device));
                }
                views
            })
            .expect("features");
        let actual = features.into_data().iter::<f32>().collect::<Vec<_>>();
        let diff = max_diff(&actual, &read_f32(&reference, "florence_features"));
        eprintln!("florence_features max diff {diff}");
        assert!(diff < 1e-4, "florence_features max diff {diff}");

        let actual = vlm.into_data().iter::<f32>().collect::<Vec<_>>();
        let diff = max_diff(&actual, &read_f32(&reference, "vlm_features"));
        eprintln!("vlm_features max diff {diff}");
        assert!(diff < 1e-4, "vlm_features max diff {diff}");

        let actual = aux.into_data().iter::<f32>().collect::<Vec<_>>();
        let diff = max_diff(&actual, &read_f32(&reference, "aux_visual_inputs"));
        eprintln!("aux_visual_inputs max diff {diff}");
        assert!(diff < 1e-4, "aux_visual_inputs max diff {diff}");

        let actual = proprio.into_data().iter::<f32>().collect::<Vec<_>>();
        let diff = max_diff(&actual, &read_f32(&reference, "proprio"));
        assert!(diff < 1e-6, "proprio max diff {diff}");
    }

    #[test]
    #[ignore = "requires PNEUMA_XVLA_REF, PNEUMA_XVLA_MODEL and the BART tokenizer"]
    fn flow_matches_official_reference() {
        let (reference, model) = fixture();
        let policy = fixture_policy(&reference, &model);
        let device = policy.device.clone();

        let state = read_f32(&reference, "raw_state");
        let mut batch = Batch {
            tasks: vec![task().to_string()],
            ..Default::default()
        };
        batch.values.insert(
            "observation.state".into(),
            Data::Float2(Tensor::from_data(TensorData::new(state, [1, 9]), &device)),
        );
        for (index, (name, _)) in policy.cfg.client_image_features().enumerate() {
            batch.values.insert(
                name.clone(),
                Data::Float4(image(&reference, &format!("model_image_{index}"), &device)),
            );
        }
        let noise = tensor(&reference, "noise", vec![1, 30, 20], &device);
        let (vlm, aux, proprio) = policy.encode(&mut batch).expect("encoding");
        let action = policy.sample(vlm, aux, proprio, noise);

        let actual = action.clone().into_data().iter::<f32>().collect::<Vec<_>>();
        let diff = max_diff(&actual, &read_f32(&reference, "actions_postprocessed"));
        eprintln!("actions_postprocessed max diff {diff}");
        assert!(diff < 1e-5, "actions_postprocessed max diff {diff}");

        let canonical = canonical_actions(&action).expect("canonical");
        let actual = canonical.into_data().iter::<f32>().collect::<Vec<_>>();
        let diff = max_diff(&actual, &read_f32(&reference, "actions_canonical"));
        eprintln!("actions_canonical max diff {diff}");
        assert!(diff < 1e-5, "actions_canonical max diff {diff}");
    }
}
