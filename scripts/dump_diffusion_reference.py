#!/usr/bin/env python3
"""生成官方 Diffusion Policy CPU/F32 参照；必须以 python -I 从可信仓库运行。

参照 checkpoint 必须是现代 processor 布局（见 migrate_diffusion_checkpoint.py）。
DDPM 调度器每一步都会叠加新噪声；本脚本替换 `randn_tensor` 记录全部噪声，
Rust parity 测试逐毫秒重放同一序列。
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--lerobot-src", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not sys.flags.isolated:
        parser.error("读取下载模型必须使用 python -I")
    checkpoint, lerobot_src, output = (
        path.expanduser().resolve() for path in (args.checkpoint, args.lerobot_src, args.output)
    )
    if output == checkpoint or checkpoint in output.parents or output in checkpoint.parents:
        parser.error("输出目录与源 checkpoint 必须互不包含")
    for name in ("config.json", "model.safetensors", "policy_preprocessor.json", "policy_postprocessor.json"):
        if not (checkpoint / name).is_file():
            parser.error(f"checkpoint 缺少 {name}；请先运行 migrate_diffusion_checkpoint.py")

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    sys.path.insert(0, str(lerobot_src))
    import numpy as np
    import torch
    import diffusers.schedulers.scheduling_ddpm as ddpm_module
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
    from lerobot.processor import PolicyProcessorPipeline
    from lerobot.processor.converters import policy_action_to_transition, transition_to_policy_action
    from lerobot.utils.constants import OBS_IMAGES, OBS_STATE

    torch.set_num_threads(4)
    torch.set_default_dtype(torch.float32)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        manifest_path.unlink()

    policy = DiffusionPolicy.from_pretrained(str(checkpoint), local_files_only=True)
    policy.to("cpu").float().eval()
    config = policy.config
    model = policy.diffusion
    scheduler = model.noise_scheduler
    if type(scheduler).__name__ != "DDPMScheduler":
        raise ValueError(f"本参照只覆盖 DDPM，实际 {type(scheduler).__name__}")
    if config.prediction_type != "epsilon" or not config.clip_sample:
        raise ValueError("本参照要求 prediction_type=epsilon 且 clip_sample=true")
    if config.use_separate_rgb_encoder_per_camera:
        raise ValueError("本参照只覆盖共享 RGB 编码器")

    preprocessor = PolicyProcessorPipeline.from_pretrained(
        checkpoint, config_filename="policy_preprocessor.json", local_files_only=True,
        overrides={"device_processor": {"device": "cpu"}},
    )
    postprocessor = PolicyProcessorPipeline.from_pretrained(
        checkpoint, config_filename="policy_postprocessor.json", local_files_only=True,
        overrides={"device_processor": {"device": "cpu"}},
        to_transition=policy_action_to_transition, to_output=transition_to_policy_action,
    )

    manifest = {
        "format_version": 1,
        "storage": "每个张量独立文件，C 连续 float32 little-endian；整数和 bool 无损转换为 f32。",
        "checkpoint": str(checkpoint),
        "lerobot_src": str(lerobot_src),
        "versions": {name: importlib.metadata.version(name) for name in ("torch", "numpy", "safetensors", "diffusers")},
        "upstream_source_sha256": {
            name: sha256(lerobot_src / "lerobot/policies/diffusion" / name)
            for name in ("configuration_diffusion.py", "modeling_diffusion.py", "processor_diffusion.py")
        },
        "device": "cpu", "dtype": "float32",
        "noise": "初始采样固定 seed=0；DDPM 每步噪声按顺序落盘为 ddpm_noise",
        "tensors": {},
    }

    def dump(name, tensor, description):
        if not isinstance(tensor, torch.Tensor):
            tensor = torch.as_tensor(tensor)
        original_dtype = str(tensor.dtype)
        array = tensor.detach().cpu().to(torch.float32).contiguous().numpy().astype("<f4", copy=False)
        if not np.isfinite(array).all():
            raise ValueError(f"张量 {name} 含非有限数值")
        path = output / f"{name}.bin"
        array.tofile(path)
        manifest["tensors"][name] = {
            "file": path.name, "shape": list(array.shape), "dtype": "float32", "byte_order": "little",
            "source_dtype": original_dtype, "description": description,
            "sha256": sha256(path), "min": float(array.min()), "max": float(array.max()),
            "mean": float(array.astype(np.float64).mean()), "first_values": array.reshape(-1)[:8].tolist(),
        }
        print(f"{name}: {list(array.shape)} min={array.min():.8g} max={array.max():.8g}", flush=True)

    steps = config.n_obs_steps
    raw_state = torch.tensor(
        [[[100.0 + 20.0 * step, 200.0 + 30.0 * step] for step in range(steps)]], dtype=torch.float32
    )
    yy, xx = np.indices((96, 96), dtype=np.int32)
    images = np.stack([
        np.stack(((xx + 17 * step) % 256, (3 * yy + 29 * step) % 256, (xx + 2 * yy + 43 * step) % 256), axis=0)
        for step in range(steps)
    ]).astype(np.uint8)[None]
    dump("raw_state", raw_state, "原始 state，[1,steps,2]")
    dump("raw_image", torch.from_numpy(images), "原始 CHW RGB uint8，[1,steps,3,96,96]")

    batch = {
        OBS_STATE: raw_state.clone(),
        "observation.image": torch.from_numpy(images).float() / 255.0,
    }
    batch = preprocessor(batch)
    dump("state_normalized", batch[OBS_STATE], "官方 preprocessor 输出 state")
    dump("image_normalized", batch["observation.image"], "官方 preprocessor 输出 image")
    batch[OBS_IMAGES] = batch["observation.image"].unsqueeze(2)

    rgb_encoder = model.rgb_encoder
    flat = batch[OBS_IMAGES].reshape(-1, *batch[OBS_IMAGES].shape[-3:])
    cropped = rgb_encoder.center_crop(flat) if rgb_encoder.do_crop else flat
    dump("image_crop", cropped, "eval 中心裁剪 84x84")
    rgb_features = rgb_encoder(flat)
    dump("rgb_features", rgb_features, "ResNet18 + SpatialSoftmax 特征，[steps,64]")
    global_cond = model._prepare_global_conditioning(batch)
    dump("global_cond", global_cond, "state 与图像特征拼接并展平，[1,132]")

    dump("betas", scheduler.betas, "DDPM beta 序列，[100]")
    dump("alphas_cumprod", scheduler.alphas_cumprod, "DDPM 累积 alpha，[100]")
    scheduler.set_timesteps(model.num_inference_steps)
    dump("timesteps", scheduler.timesteps, "set_timesteps 后的时间步，[100]")

    torch.manual_seed(0)
    noise = torch.randn((1, config.horizon, config.action_feature.shape[0]))
    dump("noise", noise, "固定初始噪声，[1,16,2]")

    recorded = []
    original_randn = ddpm_module.randn_tensor

    def record_randn(shape, generator=None, device=None, dtype=None, layout=None):
        value = torch.randn(shape, generator=torch.Generator().manual_seed(1000 + len(recorded)))
        recorded.append(value)
        return value

    ddpm_module.randn_tensor = record_randn
    try:
        sample = noise
        outputs = []
        with torch.no_grad():
            for timestep in scheduler.timesteps:
                step_input = torch.full(
                    sample.shape[:1], timestep, dtype=torch.long, device=sample.device
                )
                model_output = model.unet(sample, step_input, global_cond=global_cond)
                outputs.append(model_output)
                sample = scheduler.step(model_output, timestep, sample).prev_sample
    finally:
        ddpm_module.randn_tensor = original_randn

    dump("unet_outputs", torch.stack(outputs), "100 步 U-Net 输出，[100,1,16,2]")
    dump("ddpm_noise", torch.stack(recorded), "99 个逐步噪声，[99,1,16,2]")
    dump("sample_final", sample, "DDPM 最终样本，[1,16,2]")
    start = steps - 1
    actions = sample[:, start:start + config.n_action_steps]
    dump("actions", actions, "裁出的执行动作，[1,8,2]")

    replay = iter(recorded)
    ddpm_module.randn_tensor = lambda shape, **kwargs: next(replay)
    try:
        with torch.no_grad():
            official = policy.predict_action_chunk(dict(batch), noise=noise.clone())
    finally:
        ddpm_module.randn_tensor = original_randn
    difference = float((official - actions).abs().max().detach())
    if difference > 0:
        raise ValueError(f"手动复算与官方 predict_action_chunk 不一致：{difference}")
    manifest["manual_replay_matches_official"] = True

    with torch.inference_mode():
        canonical = postprocessor(actions.clone())
    dump("canonical_action", canonical, "官方 postprocessor 反归一化动作")

    manifest["source_unchanged"] = {
        name: sha256(checkpoint / name) for name in ("config.json", "model.safetensors",
                                                    "policy_preprocessor.json", "policy_postprocessor.json")
    }
    write_json(manifest_path, manifest)
    print(f"参照生成成功：{manifest_path}；{len(manifest['tensors'])} 个张量。", flush=True)
    print("首个动作块：", actions[0].tolist(), flush=True)


if __name__ == "__main__":
    main()
