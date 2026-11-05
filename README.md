# Pneuma

**基于 Rust 与 [Burn](https://github.com/tracel-ai/burn) 的机器人策略推理运行时。**

Pneuma 将策略模型加载、推理与远程服务放在 Rust 中，通过
[LeRobot](https://github.com/huggingface/lerobot) 的 remote-inference 协议接入仿真与机器人客户端。
LeRobot 提供训练、数据和仿真生态，Pneuma 负责接收观测并返回动作块。

Pneuma（πνεῦμα）意为“气息”：策略赋予身体行动。

> 项目处于早期开发阶段，接口与协议仍可能变化。`serve` 直接加载 LeRobot checkpoint 目录：
> `act`、`smolvla`、`pi05` 已接入，`cosmos3_edge` 尚未实现。另有返回全零动作的
> `zero` 后端，用于协议验证。

## 快速开始

### 启动协议验证服务

```sh
pneuma serve --config=examples/so101.toml
```

服务默认监听 `tcp/127.0.0.1:7447`。此示例使用 `zero`，无需模型权重或硬件，
返回全零动作块，用于验证客户端连接和会话流程。保持服务运行后，可按
[接入指南](docs/usage.md#无硬件协议冒烟)运行 Python 客户端冒烟。

### 模型策略

`serve` 直接加载本地 LeRobot checkpoint 目录，不经过中间格式：

```sh
pneuma serve --config=examples/aloha_sim.toml \
  --checkpoint=/absolute/path/to/lerobot-checkpoint \
  --device=flex
```

`--device` 可选 `auto`、`flex`、`metal` 或 `cuda[:N]`。
ACT、SmolVLA 与 π₀.₅ 各自读取 `config.json`、processor 配置、统计量和
`model.safetensors`，随后校验部署合约并预热。SmolVLA 还需要 checkpoint 内
`vlm/` 子目录的模型配置与 tokenizer。Cosmos3 返回明确错误。

原生 bpk 产物与 LeRobot ↔ Pneuma 双向转换保存在 `native-format-convert` 分支。

配置由 TOML 定义，CLI 可覆盖常用启动选项。查看全部命令行参数：

```sh
pneuma --help
```

## 文档

| 文档 | 内容 |
|---|---|
| [运行与接入](docs/usage.md) | 配置、CLI 覆盖、Python 客户端冒烟与 LeRobot rollout 接入 |
| [协议与支持范围](docs/protocol.md) | 协议对齐版本、消息流、通道、能力限制与实现索引 |
| [cosmos3_edge 评估](docs/cosmos3.md) | 未实现；权重结构、差异与推进顺序 |
| [通用 pipeline](docs/pipeline.md) | 训练/推理数据转换、梯度与执行语义 |
| [策略全景与进度](docs/policies.md) | LeRobot 策略清单、依赖关系与 Pneuma 实现状态 |
| [设计快照](DESIGN.md) | 架构边界、运行时选择与开发路线 |
| [配置示例](examples/) | SO-101 zero、ALOHA ACT 与 SmolVLA LIBERO 部署合约 |
