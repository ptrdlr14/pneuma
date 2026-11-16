#!/usr/bin/env python3
"""导出 X-VLA 的固定输入数值参照，供 Rust 侧逐值比较。

需要 Python 3.12 与运行 LeRobot xvla 的依赖（torch、transformers）。
脚本离线运行；BART 分词器与 checkpoint 必须指向本地副本。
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
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--lerobot-src", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not sys.flags.isolated:
        parser.error("读取下载模型必须使用 python -I")
    checkpoint, tokenizer_dir, lerobot_src, output = (
        path.expanduser().resolve()
        for path in (args.checkpoint, args.tokenizer, args.lerobot_src, args.output)
    )
    for path in (checkpoint, tokenizer_dir, lerobot_src):
        if not path.is_dir():
            parser.error(f"目录不存在：{path}")
    if not (lerobot_src / "lerobot/policies/xvla/modeling_xvla.py").is_file():
        parser.error("--lerobot-src 必须指向含 lerobot/ 的官方 src 目录")

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    sys.path.insert(0, str(lerobot_src))
    import numpy as np
    import torch
    from transformers import AutoTokenizer
    from lerobot.policies.xvla import XVLAConfig, XVLAPolicy
    from lerobot.policies.xvla.modeling_xvla import resize_with_pad

    torch.set_num_threads(8)
    torch.set_default_dtype(torch.float32)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        manifest_path.unlink()

    print("加载官方 XVLAPolicy CPU/F32 ...", flush=True)
    config = XVLAConfig.from_pretrained(str(checkpoint), local_files_only=True)
    policy = XVLAPolicy.from_pretrained(str(checkpoint), config=config, local_files_only=True)
    policy.float().eval()

    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir), local_files_only=True)
    # ModelScope 镜像缺 special_tokens_map.json；官方 HF 仓库的取值是 <pad>。
    tokenizer.pad_token = "<pad>"
    task = "pick up the black bowl and place it on the plate"
    tokens = tokenizer(
        task,
        max_length=50,
        truncation=True,
        padding="max_length",
        padding_side="right",
        return_tensors="pt",
    )

    manifest = {
        "format_version": 1,
        "storage": "每个张量独立文件，C 连续 float32 little-endian。",
        "checkpoint": str(checkpoint),
        "tokenizer": str(tokenizer_dir),
        "lerobot_src": str(lerobot_src),
        "task": task,
        "chunk_size": config.chunk_size,
        "n_action_steps": config.n_action_steps,
        "num_denoising_steps": config.num_denoising_steps,
        "state_dim": 9,
        "padded_state_dim": policy.model.dim_proprio,
        "dim_action": policy.model.dim_action,
        "domain_id": 3,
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
        }
        print(f"{name}: {list(array.shape)}", flush=True)

    state = torch.tensor([0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8, 0.9])
    dump("raw_state", state, "原始 state9")
    yy, xx = np.indices((256, 256), dtype=np.int32)
    raw_images = []
    for index in range(2):
        image = np.stack(
            (
                (xx + 17 * index) % 256,
                (3 * yy + 29 * index) % 256,
                (xx + 2 * yy + 43 * index) % 256,
            ),
            axis=-1,
        ).astype(np.uint8)
        raw_images.append(image)
        dump(f"raw_image_{index}", torch.from_numpy(image), "原始 HWC RGB")

    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    images = torch.stack(
        [torch.from_numpy(image).permute(2, 0, 1).float() / 255.0 for image in raw_images]
    )
    normalized = (images - mean) / std
    resized = resize_with_pad(normalized, 224, 224, pad_value=0.0)
    for index in range(2):
        dump(f"model_image_{index}", resized[index], "模型输入图像")
    # 官方 _prepare_images 把视角补齐到 num_image_views，缺失视角用零图与 false 掩码。
    total_views = config.num_image_views
    image_input = resized.unsqueeze(0)
    if total_views > image_input.shape[1]:
        pad = image_input.new_zeros(
            (1, total_views - image_input.shape[1], *image_input.shape[2:])
        )
        image_input = torch.cat([image_input, pad], dim=1)
    image_mask = torch.zeros(1, total_views, dtype=torch.bool)
    image_mask[0, :2] = True
    input_ids = tokens["input_ids"]
    dump("input_ids", input_ids, "BART token ids")
    dump("attention_mask", tokens["attention_mask"], "BART attention mask")
    proprio = torch.zeros(1, policy.model.dim_proprio)
    proprio[0, : state.shape[0]] = state
    dump("proprio", proprio, "动作头 proprio")

    with torch.no_grad():
        features = policy.model.vlm.get_image_features(resized).pooler_output
    dump("florence_features", features, "Florence 图像特征（两路）")
    vlm = policy.model.forward_vlm(input_ids, image_input, image_mask)
    dump("vlm_features", vlm["vlm_features"], "BART 编码器输出")
    dump("aux_visual_inputs", vlm["aux_visual_inputs"], "辅助视角特征")

    noise = torch.linspace(-0.5, 0.5, steps=config.chunk_size * policy.model.dim_action).reshape(
        1, config.chunk_size, policy.model.dim_action
    )
    dump("noise", noise, "动作头固定初始噪声")
    domain = torch.tensor([3], dtype=torch.long)
    with torch.no_grad():
        actions = policy.model.generate_actions(
            input_ids=input_ids,
            image_input=image_input,
            image_mask=image_mask,
            domain_id=domain,
            proprio=proprio,
            steps=config.num_denoising_steps,
            noise=noise,
        )
    dump("actions_postprocessed", actions, "generate_actions 输出（夹爪已 sigmoid）")

    with torch.no_grad():
        action = torch.zeros_like(noise)
        steps = config.num_denoising_steps
        for i in range(steps, 0, -1):
            t = torch.full((1,), i / steps)
            x_t = noise * t.view(-1, 1, 1) + action * (1 - t).view(-1, 1, 1)
            proprio_m, x_t_m = policy.model.action_space.preprocess(proprio, x_t)
            action = policy.model.transformer(
                domain_id=domain,
                action_with_noise=x_t_m,
                proprio=proprio_m,
                t=t,
                **vlm,
            )
    dump("actions_raw", action, "generate_actions 原始输出（夹爪未 sigmoid）")
    from lerobot.policies.xvla.utils import rotate6d_to_axis_angle

    # generate_actions 已在 9/19 维做过 sigmoid；这里只做 6D→axis-angle 与夹爪二值化。
    canonical = actions[0].float().numpy()
    axis_angle = rotate6d_to_axis_angle(canonical[:, 3:9])
    converted = np.concatenate([canonical[:, :3], axis_angle, canonical[:, 9:10]], axis=-1)
    converted[:, -1] = np.where(converted[:, -1] > 0.5, 1.0, -1.0)
    dump("actions_canonical", torch.from_numpy(converted), "LIBERO 7 维动作")

    manifest["versions"] = {
        name: __import__("importlib.metadata", fromlist=["version"]).version(name)
        for name in ("torch", "numpy", "transformers")
    }
    manifest["source_sha256"] = {
        name: sha256(lerobot_src / "lerobot/policies/xvla" / name)
        for name in (
            "modeling_xvla.py",
            "configuration_xvla.py",
            "processor_xvla.py",
            "soft_transformer.py",
            "action_hub.py",
            "utils.py",
        )
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"完成：{manifest_path}", flush=True)


if __name__ == "__main__":
    main()
