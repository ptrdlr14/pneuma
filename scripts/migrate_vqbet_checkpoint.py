#!/usr/bin/env python3
"""把旧布局 VQ-BeT checkpoint 转成 LeRobot 0.6 可直接加载的布局。

旧检查点（例如 `lerobot/vqbet_pusht`）把归一化统计量存在
`normalize_inputs.*` / `unnormalize_outputs.*` 权重里，且 config.json 带
当前 `VQBeTConfig` 不认识的 `mlp_hidden_dim`。官方
`migrate_policy_normalization.py` 在保存阶段无法编码旧的 tuple 字段。

本脚本只做等价转换：拆出统计量、移除这些权重、写出 processor JSON。
以 `python -I` 运行，输出目录必须与源目录不同。
"""

import argparse
import json
import os
from pathlib import Path
import sys


def load_tensor(path, key):
    from safetensors import safe_open
    with safe_open(path, framework="pt") as handle:
        return handle.get_tensor(key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not sys.flags.isolated:
        parser.error("读取下载模型必须使用 python -I")
    source, output = (path.expanduser().resolve() for path in (args.source, args.output))
    if output == source or source in output.parents or output in source.parents:
        parser.error("输出目录与源 checkpoint 必须互不包含")

    config = json.loads((source / "config.json").read_text())
    for key in ("device", "use_amp", "normalization_mapping", "mlp_hidden_dim"):
        config.pop(key, None)
    config["type"] = "vqbet"

    weights_path = source / "model.safetensors"
    sources = {
        "observation.state.min": "normalize_inputs.buffer_observation_state.min",
        "observation.state.max": "normalize_inputs.buffer_observation_state.max",
        "action.min": "unnormalize_outputs.buffer_action.min",
        "action.max": "unnormalize_outputs.buffer_action.max",
    }
    stats = {name: load_tensor(weights_path, key) for name, key in sources.items()}

    from safetensors.torch import load_file, save_file

    tensors = load_file(weights_path)
    dropped = [k for k in tensors if k.startswith(("normalize_inputs.", "normalize_targets.", "unnormalize_outputs."))]
    cleaned = {k: v for k, v in tensors.items() if k not in dropped}

    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
    save_file(cleaned, output / "model.safetensors")

    features = {}
    for name, feature in {**config["input_features"], **config["output_features"]}.items():
        features[name] = {"type": feature["type"], "shape": feature["shape"]}
    norm_map = {"VISUAL": "IDENTITY", "STATE": "MIN_MAX", "ACTION": "MIN_MAX"}
    for name in ("observation.state", "action"):
        kind = features[name]["type"]
        mode = config.get("normalization_mapping", {}).get(kind, norm_map[kind])
        norm_map[kind] = mode
        if mode != "MIN_MAX":
            raise ValueError(f"本脚本只迁移 MIN_MAX 的 {name}，实际 {mode}")

    state_stats = {key: value for key, value in stats.items()}
    pre_file = "policy_preprocessor_step_3_normalizer_processor.safetensors"
    post_file = "policy_postprocessor_step_0_unnormalizer_processor.safetensors"
    save_file(state_stats, output / pre_file)
    save_file(state_stats, output / post_file)

    def step(name, config_value, state_file=None):
        step = {"registry_name": name, "config": config_value}
        if state_file:
            step["state_file"] = state_file
        return step

    pre = {
        "name": "policy_preprocessor",
        "steps": [
            step("rename_observations_processor", {"rename_map": {}}),
            step("to_batch_processor", {}),
            step("device_processor", {"device": "cpu", "float_dtype": None}),
            step(
                "normalizer_processor",
                {"eps": 1e-8, "features": features, "norm_map": norm_map},
                pre_file,
            ),
        ],
    }
    post = {
        "name": "policy_postprocessor",
        "steps": [
            step(
                "unnormalizer_processor",
                {"eps": 1e-8, "features": {"action": features["action"]}, "norm_map": norm_map},
                post_file,
            ),
            step("device_processor", {"device": "cpu", "float_dtype": None}),
        ],
    }
    (output / "policy_preprocessor.json").write_text(json.dumps(pre, ensure_ascii=False, indent=2) + "\n")
    (output / "policy_postprocessor.json").write_text(json.dumps(post, ensure_ascii=False, indent=2) + "\n")
    print(f"迁移完成：{output}；移除 {len(dropped)} 个归一化权重键。")


if __name__ == "__main__":
    main()
