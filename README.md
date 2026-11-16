# Pneuma

**基于 Rust 与 [Burn](https://github.com/tracel-ai/burn) 的机器人策略推理运行时。**

Pneuma 将策略模型加载、推理与远程服务放在 Rust 中，通过
[LeRobot](https://github.com/huggingface/lerobot) 的 remote-inference 协议接入仿真与机器人客户端。
LeRobot 提供训练、数据和仿真生态，Pneuma 负责接收观测并返回动作块。

Pneuma（πνεῦμα）意为“气息”：策略赋予身体行动。

> 项目处于早期开发阶段，接口与协议仍可能变化。`serve` 直接加载 LeRobot checkpoint 目录：
> `act`、`smolvla`、`pi0`、`pi0_fast`、`pi05`、`vqbet`、`diffusion`、`cosmos3_edge`、`vla_jepa`
> 与 `xvla` 已接入。另有返回全零动作的
> `zero` 后端，用于协议验证。

## 目录

- [安装](#安装)
- [用法](#用法)
- [文档](#文档)
- [贡献](#贡献)
- [许可证](#许可证)

## 安装

需要满足 `Cargo.toml` 要求的 Rust 工具链。从源码构建：

```sh
git clone https://github.com/ptrdlr14/pneuma.git
cd pneuma
cargo build --release
```

产物为 `target/release/pneuma`，可加入 `PATH`。默认构建只含纯 Rust 的 `flex` CPU 后端。
需要 GPU 时显式启用对应 feature：

```sh
# Linux + NVIDIA，需要 CUDA toolkit
cargo build --release --features cuda
# macOS
cargo build --release --features metal
```

二进制只含已启用的后端。运行时用 `--device` 或 `BURN_DEVICE` 在已编译后端中选择。

## 用法

### 启动协议验证服务

```sh
pneuma serve --config=examples/so101.toml
```

服务默认监听 `tcp/127.0.0.1:7447`。此示例使用 `zero`，无需模型权重或硬件，
返回全零动作块，用于验证客户端连接和会话流程。保持服务运行后，可按
[接入指南](docs/usage.md#无硬件协议冒烟)运行 Python 客户端冒烟。

### 加载模型策略

`serve` 直接加载本地 LeRobot checkpoint 目录，不经过中间格式：

```sh
pneuma serve --config=examples/aloha_sim.toml \
  --checkpoint=/absolute/path/to/lerobot-checkpoint \
  --device=flex
```

`--device` 可选 `auto`、`flex`、`metal` 或 `cuda[:N]`；`metal` 与 `cuda` 须在构建时启用。
未编译的后端会返回带 `--features` 提示的错误。
`--dtype` 可选 `f32` 或 `bf16`，默认 `f32`；`bf16` 把权重与激活的内存减半。
ACT、SmolVLA、π₀、π₀-FAST、π₀.₅、VQ-BeT、Diffusion Policy、Cosmos3 Edge、VLA-JEPA 与 X-VLA 各自读取 `config.json`、processor 配置、
统计量和 `model.safetensors`，随后校验部署合约并预热。SmolVLA 还需要 checkpoint 内
`vlm/` 子目录的模型配置与 tokenizer；π₀ 与 π₀-FAST 也需要 `vlm/` 下的 PaliGemma 分词器，
π₀-FAST 另需 `fast_tokenizer/`；
Cosmos3 Edge 需要 checkpoint 内 `tokenizer/` 子目录；VLA-JEPA 需要 checkpoint 的 `qwen/`
子目录放 Qwen3-VL-2B 的 `config.json` 与 `tokenizer.json`；X-VLA 需要 `tokenizer/`
子目录放 `facebook/bart-large` 的分词器文件。
VQ-BeT 与 Diffusion Policy 的旧版 checkpoint 需先运行 `scripts/migrate_vqbet_checkpoint.py`
或 `scripts/migrate_diffusion_checkpoint.py`。

原生 bpk 产物与 LeRobot ↔ Pneuma 双向转换保存在 `native-format-convert` 分支。

### 命令行

配置由 TOML 定义，CLI 可覆盖常用启动选项。查看全部命令行参数：

```sh
pneuma --help
```

## 文档

| 文档 | 内容 |
|---|---|
| [运行与接入](docs/usage.md) | 配置、CLI 覆盖、Python 客户端冒烟与 LeRobot rollout 接入 |
| [协议与支持范围](docs/protocol.md) | 协议对齐版本、消息流、通道、能力限制与实现索引 |
| [cosmos3_edge 笔记](docs/cosmos3.md) | 权重结构、模块移植与数值验证 |
| [通用 pipeline](docs/pipeline.md) | 训练/推理数据转换、梯度与执行语义 |
| [策略全景与进度](docs/policies.md) | LeRobot 策略清单、依赖关系与 Pneuma 实现状态 |
| [配置示例](examples/) | SO-101 zero、ALOHA ACT、SmolVLA / π₀ / π₀-FAST / π₀.₅ / VLA-JEPA / X-VLA LIBERO、PushT VQ-BeT / Diffusion 与 Cosmos3 Edge 部署合约 |

## 贡献

1. 问题、建议与缺陷请提交到 [GitHub Issues](https://github.com/ptrdlr14/pneuma/issues)。
2. 接受 Pull Request。提交前运行 `cargo test` 与 `cargo clippy`。
3. 修改 README 时遵守 standard-readme 结构，见 [.claude/rules/readme.md](.claude/rules/readme.md)。

## 许可证

[MIT](LICENSE) © 2026 ptrdlr14
