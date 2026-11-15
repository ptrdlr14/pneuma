#!/usr/bin/env python3
"""生成官方 VQ-BeT CPU/F32 参照；必须以 python -I 从可信仓库运行。

参照 checkpoint 是 `migrate_policy_normalization.py` 生成的现代布局：归一化统计量
在 policy_preprocessor.json / policy_postprocessor.json 中，模型权重已移除旧版
normalize_* / unnormalize_* buffer。原始 `lerobot/vqbet_pusht` 是旧布局，
LeRobot 0.6 不能直接加载。

码本选择使用 torch.multinomial；参照固定 seed=0 并落盘 sampled_centers，
Rust parity 测试注入同一组码字，避免比较不同 RNG。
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
            parser.error(f"checkpoint 缺少 {name}；请先用迁移脚本生成现代布局")

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    sys.path.insert(0, str(lerobot_src))
    import numpy as np
    import torch
    from lerobot.policies.vqbet.modeling_vqbet import VQBeTPolicy
    from lerobot.processor import PolicyProcessorPipeline
    from lerobot.processor.converters import policy_action_to_transition, transition_to_policy_action
    from lerobot.utils.constants import OBS_IMAGES, OBS_STATE

    torch.set_num_threads(4)
    torch.set_default_dtype(torch.float32)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        manifest_path.unlink()

    policy = VQBeTPolicy.from_pretrained(str(checkpoint), local_files_only=True)
    policy.to("cpu").float().eval()
    config = policy.config
    if not policy.vqbet.action_head.vqvae_model.discretized.item():
        raise ValueError("参照要求已冻结的 Residual VQ 码本")
    if config.sequentially_select:
        raise ValueError("本参照只覆盖 sequentially_select=False")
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
        "versions": {name: importlib.metadata.version(name) for name in ("torch", "numpy", "safetensors")},
        "upstream_source_sha256": {
            name: sha256(lerobot_src / "lerobot/policies/vqbet" / name)
            for name in ("configuration_vqbet.py", "modeling_vqbet.py", "vqbet_utils.py", "processor_vqbet.py")
        },
        "config": {
            key: config[key] if isinstance(config, dict) else getattr(config, key)
            for key in (
                "n_obs_steps", "n_action_pred_token", "action_chunk_size", "crop_shape",
                "use_group_norm", "vqvae_n_embed", "vqvae_embedding_dim", "gpt_input_dim",
                "gpt_output_dim", "gpt_hidden_dim", "gpt_n_layer", "gpt_n_head",
                "bet_softmax_temperature", "sequentially_select",
            )
        },
        "device": "cpu", "dtype": "float32",
        "sampling": "torch.manual_seed(0) 后 torch.multinomial(softmax(logits/T), 1)；码字随本文件落盘",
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

    # 5 步观测，单相机 96x96。数值覆盖 MIN_MAX 归一化范围且不依赖随机数库版本。
    steps = config.n_obs_steps
    raw_state = torch.tensor(
        [[[100.0 + 20.0 * step, 200.0 + 30.0 * step] for step in range(steps)]], dtype=torch.float32
    )
    # 每步 3 通道固定图案。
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
    dump("state_normalized", batch[OBS_STATE], "官方 preprocessor 输出 state，[1,5,2]")
    dump("image_normalized", batch["observation.image"], "官方 preprocessor 输出 image，[1,5,3,96,96]")

    model = policy.vqbet
    images = batch["observation.image"]
    batch_size, n_obs_steps, channels, height, width = images.shape
    num_images = len(config.image_features)
    flat = images.reshape(batch_size * n_obs_steps * num_images, channels, height, width)
    cropped = model.rgb_encoder.center_crop(flat)
    dump("image_crop", cropped, "eval 中心裁剪 84x84，[5,3,84,84]")
    rgb_features = model.rgb_encoder(flat).reshape(batch_size, n_obs_steps, num_images, -1)
    dump("rgb_features", rgb_features, "ResNet18 + SpatialSoftmax 特征，[1,5,1,64]")
    rgb_tokens = model.rgb_feature_projector(rgb_features)
    dump("rgb_tokens", rgb_tokens, "图像特征投影，[1,5,1,512]")
    state_tokens = model.state_projector(batch[OBS_STATE])
    dump("state_tokens", state_tokens, "状态投影，[1,5,512]")

    action_token = model.action_token.expand(batch_size, n_obs_steps, -1)
    tokens = [rgb_tokens[:, :, index] for index in range(num_images)]
    tokens.append(state_tokens)
    tokens.append(action_token)
    input_tokens = torch.stack(tokens, dim=2).reshape(batch_size, -1, config.gpt_input_dim)
    future = model.action_token.repeat(batch_size, config.n_action_pred_token - 1, 1)
    input_tokens = torch.cat([input_tokens, future], dim=1)
    dump("gpt_input", input_tokens, "GPT 输入 token，[1,17,512]")
    gpt_output = model.policy(input_tokens)
    dump("gpt_output", gpt_output, "GPT 输出，[1,17,512]")

    input_feature_count = len(config.input_features)
    historical = np.arange(0, n_obs_steps) * (input_feature_count + 1) + input_feature_count
    extra = config.n_action_pred_token - 1
    features = gpt_output[:, historical]
    if extra > 0:
        features = torch.cat([features, gpt_output[:, -extra:]], dim=1)
    dump("head_input", features, "动作头输入，[1,7,512]")

    head = model.action_head
    vqvae = head.vqvae_model
    layers = vqvae.vqvae_num_layers
    embed = config.vqvae_n_embed
    chunk = config.action_chunk_size
    action_dim = config.action_feature.shape[0]
    x = features.reshape(-1, config.gpt_output_dim)
    logits = head.map_to_cbet_preds_bin(x).reshape(-1, layers, embed)
    dump("cbet_logits", logits, "码本 logits，[7,2,16]")
    offsets = head.map_to_cbet_preds_offset(x).reshape(-1, layers, embed, chunk, action_dim)
    dump("cbet_offsets", offsets, "码本偏移，[7,2,16,5,2]")
    probabilities = torch.softmax(logits / config.bet_softmax_temperature, dim=-1)
    torch.manual_seed(0)
    centers = torch.multinomial(probabilities.reshape(-1, embed), num_samples=1).reshape(-1, layers)
    dump("sampled_centers", centers, "固定 seed=0 采样码字，[7,2]")
    codebooks = vqvae.vq_layer.codebooks
    latent = codebooks[torch.arange(layers).unsqueeze(0), centers].sum(dim=1)
    dump("latent", latent, "两层码字嵌入之和，[7,256]")
    decoded = vqvae.get_action_from_latent(latent)
    dump("decoded_action", decoded, "RVQ 解码动作，[7,5,2]")
    gathered = offsets[
        torch.arange(centers.shape[0]).unsqueeze(1),
        torch.arange(layers).unsqueeze(0),
        centers,
    ].sum(dim=1)
    dump("sampled_offsets", gathered, "按码字选取的偏移之和，[7,5,2]")
    predicted = decoded + gathered
    dump("predicted_action", predicted.reshape(1, -1, chunk, action_dim), "动作头输出，[1,7,5,2]")
    chunk_actions = predicted.reshape(1, -1, chunk, action_dim)[:, n_obs_steps - 1]
    dump("action_chunk", chunk_actions, "rollout 使用的当前动作块，[1,5,2]")

    # 与官方完整前向对照，确认手动复算没有偏离；采样的随机性用同一 seed 对齐。
    replay = {
        OBS_STATE: batch[OBS_STATE],
        OBS_IMAGES: batch["observation.image"].unsqueeze(2),
    }
    torch.manual_seed(0)
    official = model(replay, rollout=True)
    difference = float((official - chunk_actions).abs().max().detach())
    if difference > 0:
        raise ValueError(f"手动复算与官方 rollout 不一致：{difference}")
    manifest["manual_replay_matches_official"] = True

    with torch.inference_mode():
        canonical_action = postprocessor(chunk_actions.clone())
    dump("canonical_action", canonical_action, "官方 postprocessor 反归一化动作")

    manifest["source_unchanged"] = {
        name: sha256(checkpoint / name) for name in ("config.json", "model.safetensors",
                                                    "policy_preprocessor.json", "policy_postprocessor.json")
    }
    write_json(manifest_path, manifest)
    print(f"参照生成成功：{manifest_path}；{len(manifest['tensors'])} 个张量。", flush=True)
    print("首个动作块：", chunk_actions[0].tolist(), flush=True)


if __name__ == "__main__":
    main()
