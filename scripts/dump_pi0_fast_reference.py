#!/usr/bin/env python3
"""导出 π₀-FAST 的固定输入数值参照，供 Rust 侧逐值比较。

需要 Python 3.12、LeRobot 的 pi0 依赖（torch、transformers、scipy、safetensors）。
脚本离线运行；分词器路径必须指向本地副本。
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
    parser.add_argument("--vlm-path", type=Path, required=True)
    parser.add_argument("--fast-path", type=Path, required=True)
    parser.add_argument("--lerobot-src", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not sys.flags.isolated:
        parser.error("读取下载模型必须使用 python -I")
    checkpoint, vlm_path, fast_path, lerobot_src, output = (
        path.expanduser().resolve()
        for path in (args.checkpoint, args.vlm_path, args.fast_path, args.lerobot_src, args.output)
    )
    for path in (checkpoint, vlm_path, fast_path, lerobot_src):
        if not path.is_dir():
            parser.error(f"目录不存在：{path}")
    if not (lerobot_src / "lerobot/policies/pi0_fast/modeling_pi0_fast.py").is_file():
        parser.error("--lerobot-src 必须指向含 lerobot/ 的官方 src 目录")

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    sys.path.insert(0, str(lerobot_src))
    import numpy as np
    import torch
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.pi0_fast import PI0FastConfig, PI0FastPolicy

    torch.set_num_threads(4)
    torch.set_default_dtype(torch.float32)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        manifest_path.unlink()

    print("加载官方 PI0FastPolicy CPU/F32 ...", flush=True)
    config = PI0FastConfig.from_pretrained(str(checkpoint), local_files_only=True)
    config.text_tokenizer_name = str(vlm_path)
    config.action_tokenizer_name = str(fast_path)
    policy = PI0FastPolicy.from_pretrained(
        str(checkpoint), config=config, local_files_only=True
    )
    policy.float().eval()
    config = policy.config
    if any(p.is_floating_point() and p.dtype != torch.float32 for p in policy.parameters()):
        raise ValueError("policy 中仍存在非 F32 参数")

    preprocessor, postprocessor = make_pre_post_processors(
        config,
        str(checkpoint),
        preprocessor_overrides={
            "tokenizer_processor": {"tokenizer_name": str(vlm_path)},
            "action_tokenizer_processor": {
                "action_tokenizer_name": str(fast_path),
                "paligemma_tokenizer_name": str(vlm_path),
            },
            "device_processor": {"device": "cpu"},
        },
        postprocessor_overrides={"device_processor": {"device": "cpu"}},
    )

    manifest = {
        "format_version": 1,
        "storage": "每个张量独立文件，C 连续 float32 little-endian。",
        "checkpoint": str(checkpoint),
        "vlm_path": str(vlm_path),
        "fast_path": str(fast_path),
        "lerobot_src": str(lerobot_src),
        "chunk_size": config.chunk_size,
        "n_action_steps": config.n_action_steps,
        "max_decoding_steps": config.max_decoding_steps,
        "fast_skip_tokens": config.fast_skip_tokens,
        "max_action_tokens": config.max_action_tokens,
        "image_resolution": list(config.image_resolution),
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
    yy, xx = np.indices((256, 256), dtype=np.int32)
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
    dump("tokens", batch["observation.language.tokens"], "token IDs")
    dump("token_mask", batch["observation.language.attention_mask"], "attention mask")
    manifest["processed_task"] = batch["task"]

    images, image_masks = policy._preprocess_images(batch)  # noqa: SLF001
    for index, image in enumerate(images):
        dump(f"prepared_image_{index}", image, f"camera {index} 进入 SigLIP 的 [-1,1] 图像")
        dump(f"camera_mask_{index}", image_masks[index], f"camera {index} 有效位")

    with torch.no_grad():
        action_tokens = policy.model.sample_actions_fast_kv_cache(
            images,
            image_masks,
            batch["observation.language.tokens"],
            batch["observation.language.attention_mask"],
            max_decoding_steps=config.max_decoding_steps,
            temperature=config.temperature,
        )
    dump("action_tokens", action_tokens, "生成的 PaliGemma 动作 token")

    action_dim = config.output_features["action"].shape[0]
    with torch.no_grad():
        actions = policy.detokenize_actions(
            action_tokens,
            action_horizon=config.n_action_steps,
            action_dim=action_dim,
        )
    dump("actions_model", actions, "模型坐标动作 [1, n_action_steps, action_dim]")
    canonical = postprocessor(actions)
    dump("actions_canonical", canonical, "反归一化后的动作")

    manifest["versions"] = {
        name: __import__("importlib.metadata", fromlist=["version"]).version(name)
        for name in ("torch", "numpy", "safetensors", "transformers", "scipy")
    }
    manifest["source_sha256"] = {
        name: sha256(lerobot_src / "lerobot/policies/pi0_fast" / name)
        for name in (
            "configuration_pi0_fast.py",
            "modeling_pi0_fast.py",
            "processor_pi0_fast.py",
        )
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"完成：{manifest_path}", flush=True)


if __name__ == "__main__":
    main()
