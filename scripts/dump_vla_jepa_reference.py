#!/usr/bin/env python3
"""导出 VLA-JEPA 的固定输入数值参照，供 Rust 侧逐值比较。

需要 Python 3.12、LeRobot 的 vla_jepa 依赖（torch、transformers、diffusers）。
脚本离线运行；Qwen3-VL 与 V-JEPA2 路径必须指向本地副本。
输出目录包含 manifest.json 与每个张量的独立 .bin 文件（C 连续 float32）。
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--qwen-path", type=Path, required=True)
    parser.add_argument("--jepa-path", type=Path, required=True)
    parser.add_argument("--lerobot-src", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not sys.flags.isolated:
        parser.error("读取下载模型必须使用 python -I")
    checkpoint, qwen_path, jepa_path, lerobot_src, output = (
        path.expanduser().resolve()
        for path in (args.checkpoint, args.qwen_path, args.jepa_path, args.lerobot_src, args.output)
    )
    for path in (checkpoint, qwen_path, jepa_path, lerobot_src):
        if not path.is_dir():
            parser.error(f"目录不存在：{path}")
    if not (lerobot_src / "lerobot/policies/vla_jepa/modeling_vla_jepa.py").is_file():
        parser.error("--lerobot-src 必须指向含 lerobot/ 的官方 src 目录")

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    sys.path.insert(0, str(lerobot_src))
    import numpy as np
    import torch
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.vla_jepa import VLAJEPAConfig, VLAJEPAPolicy

    torch.set_num_threads(4)
    torch.set_default_dtype(torch.float32)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        manifest_path.unlink()

    print("加载官方 VLAJEPAPolicy CPU/F32 ...", flush=True)
    config = VLAJEPAConfig.from_pretrained(str(checkpoint), local_files_only=True)
    config.qwen_model_name = str(qwen_path)
    config.jepa_encoder_name = str(jepa_path)
    config.device = "cpu"
    policy = VLAJEPAPolicy.from_pretrained(str(checkpoint), config=config, local_files_only=True)
    policy.float().eval()
    config = policy.config
    if any(p.is_floating_point() and p.dtype != torch.float32 for p in policy.parameters()):
        raise ValueError("policy 中仍存在非 F32 参数")

    preprocessor, postprocessor = make_pre_post_processors(
        config,
        str(checkpoint),
        preprocessor_overrides={"device_processor": {"device": "cpu"}},
        postprocessor_overrides={"device_processor": {"device": "cpu"}},
    )

    manifest = {
        "format_version": 1,
        "storage": "每个张量独立文件，C 连续 float32 little-endian。",
        "checkpoint": str(checkpoint),
        "qwen_path": str(qwen_path),
        "jepa_path": str(jepa_path),
        "lerobot_src": str(lerobot_src),
        "chunk_size": config.chunk_size,
        "n_action_steps": config.n_action_steps,
        "action_dim": config.action_dim,
        "state_dim": config.state_dim,
        "num_inference_timesteps": config.num_inference_timesteps,
        "num_embodied_action_tokens_per_instruction": config.num_embodied_action_tokens_per_instruction,
        "num_action_tokens_per_timestep": config.num_action_tokens_per_timestep,
        "action_num_timestep_buckets": config.action_num_timestep_buckets,
        "prompt_template": config.prompt_template,
        "task": "pick up the black bowl and place it on the plate",
        "tensors": {},
    }

    def dump(name, tensor, description):
        tensor = torch.as_tensor(tensor)
        source_dtype = str(tensor.dtype)
        array = (
            tensor.detach().cpu().to(torch.float32).contiguous().numpy().astype("<f4", copy=False)
        )
        if not np.isfinite(array).all():
            raise ValueError(f"张量 {name} 含非有限数值")
        path = output / f"{name}.bin"
        array.tofile(path)
        manifest["tensors"][name] = {
            "shape": list(array.shape),
            "source_dtype": source_dtype,
            "description": description,
            "sha256": sha256(path),
            "first_values": array.reshape(-1)[:8].tolist(),
        }
        print(f"{name}: {list(array.shape)}", flush=True)

    state = torch.tensor(
        [0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8], dtype=torch.float32
    )
    dump("raw_state", state, "原始 state8")
    camera_keys = [key for key in config.image_features if "empty_camera" not in key]
    if len(camera_keys) != 2:
        raise ValueError(f"本参照需要两路相机，实际 {camera_keys}")
    manifest["camera_keys"] = camera_keys
    yy, xx = np.indices((224, 224), dtype=np.int32)
    batch = {"observation.state": state.clone(), "task": manifest["task"]}
    for index, key in enumerate(camera_keys):
        image = np.stack(
            (
                (xx + 17 * index) % 256,
                (3 * yy + 29 * index) % 256,
                (xx + 2 * yy + 43 * index) % 256,
            ),
            axis=-1,
        ).astype(np.uint8)
        dump(f"raw_image_{index}", torch.from_numpy(image), f"{key} 原始 HWC RGB")
        batch[key] = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0

    batch = preprocessor(batch)
    dump("state_normalized", batch["observation.state"], "官方 preprocessor 输出 state")

    inputs = policy._prepare_model_inputs(batch, training=False)  # noqa: SLF001
    images = inputs["images"]
    instructions = inputs["instructions"]
    model_state = inputs.get("state")
    for index, views in enumerate(images):
        for view, image in enumerate(views):
            dump(f"model_image_{index}_{view}", image, f"样本 {index} 相机 {view} 的模型输入")
    if model_state is not None:
        dump("model_state", model_state, "动作头 state 输入")

    qwen_inputs = policy.model.qwen.build_inputs(
        images=images,
        instructions=instructions,
        action_prompt=policy.model.replace_prompt,
        embodied_prompt=policy.model.embodied_replace_prompt,
    )
    for key in ("input_ids", "attention_mask", "pixel_values", "image_grid_thw", "mm_token_type_ids"):
        if key in qwen_inputs:
            dump(key, qwen_inputs[key], f"Qwen 处理器输出 {key}")

    position_ids, _ = policy.model.qwen.model.model.get_rope_index(
        qwen_inputs["input_ids"],
        qwen_inputs["mm_token_type_ids"],
        image_grid_thw=qwen_inputs.get("image_grid_thw"),
        video_grid_thw=None,
        attention_mask=qwen_inputs.get("attention_mask"),
    )
    dump("position_ids", position_ids, "MRoPE 位置 [3, batch, seq]")

    last_hidden = policy.model._qwen_last_decoder_hidden(qwen_inputs)  # noqa: SLF001
    dump("last_hidden", last_hidden, "最后一层解码器输出（RMSNorm 之前）")
    embodied_idx = (qwen_inputs["input_ids"] == policy.model.embodied_action_token_id).nonzero(
        as_tuple=True
    )
    b, _, h = last_hidden.shape
    embodied = last_hidden[embodied_idx[0], embodied_idx[1], :].view(b, -1, h)
    dump("embodied_hidden", embodied, "embodied action token 隐状态")

    noise = torch.linspace(-0.5, 0.5, steps=config.chunk_size * config.action_dim).reshape(
        1, config.chunk_size, config.action_dim
    )
    dump("noise", noise, "动作头固定初始噪声")
    with torch.no_grad():
        actions = policy.model.action_model.predict_action(
            embodied.float(), model_state.float() if model_state is not None else None, noise=noise
        )
    dump("actions_normalized", actions, "动作头输出（归一化空间）")
    canonical = postprocessor(actions)
    dump("actions_canonical", canonical, "后处理后的动作")

    prompt = config.prompt_template.format(
        instruction=instructions[0],
        actions=policy.model.replace_prompt,
        e_actions=policy.model.embodied_replace_prompt,
    )
    manifest["prompt"] = prompt
    manifest["versions"] = {
        name: __import__("importlib.metadata", fromlist=["version"]).version(name)
        for name in ("torch", "numpy", "safetensors", "transformers", "diffusers")
    }
    manifest["source_sha256"] = {
        name: sha256(lerobot_src / "lerobot/policies/vla_jepa" / name)
        for name in (
            "configuration_vla_jepa.py",
            "modeling_vla_jepa.py",
            "processor_vla_jepa.py",
            "action_head.py",
            "qwen_interface.py",
        )
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"完成：{manifest_path}", flush=True)


if __name__ == "__main__":
    main()
