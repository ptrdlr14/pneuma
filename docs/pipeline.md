# 通用 processor pipeline

[返回 README](../README.md) · [设计边界](../DESIGN.md)

Pneuma 以一套有序数据转换服务模型推理和后续训练。ACT 的旧权重归一化缓冲、
SmolVLA 的 LeRobot processor JSON 在加载时导入同一套步骤，运行时不再保留模型专用预处理路径。

## 调用路径

```mermaid
flowchart LR
    wire["协议解码 / 本地数据"] --> batch["Batch"]
    batch --> pre["输入 Pipeline"]
    pre --> model["Policy：模型坐标下的完整预测"]
    model --> post["输出 Pipeline"]
    post --> runner["PolicyRunner：验证完整输出、截取执行片段"]
    runner --> action["canonical 动作"]
```

`contract::FeatureSpec` 表达部署特征和语义；`processor::Schema` 表达每一步的数据形状、dtype、
layout 和可选性。二者用途不同：前者描述边界数据，后者描述转换过程中每个字段的表示。
`codec` 转换 MessagePack 与 `Batch`；模型与 pipeline 不依赖协议类型。

`Batch.values` 保存具名主机数组或 Burn tensor，`Batch.tasks` 保存逐样本任务文本。
F32 主机数组有显式 shape；设备值区分浮点 rank 2/3/4、整数 rank 2 与布尔 rank 2。
Schema 中 `None` 表示动态维度，`optional` 允许训练动作目标在推理时缺省；未声明字段会报错。
整数 schema 表达逻辑 I64，实际 Burn 设备可以用 I32 存储，取回时使用显式元素转换。

## 步骤与训练语义

当前步骤为版本化 `Step` 枚举：Rename、Batch、Rgb、ResizePad、Affine、Linear、Pad、Crop、
Newline、Tokenize、Device、Host。未知步骤、版本或参数会在加载时拒绝。

- `Batch` 给单样本主机数据增加大小为 1 的 batch 轴。训练已有 batch 的数据使用相应 schema，省略此步骤。
- `Rgb` 将 `[B,H,W,3]` uint8 转成 `[B,3,H,W]` F32 并除以 255。
- `ResizePad` 使用 half-pixel 双线性插值，零 padding 在左侧和顶部；数值范围变换用独立步骤表达。
- `Affine` 执行 `(x-offset)/scale`；`Linear` 执行 `x*scale+offset`，按明确指定的轴广播。
- `Pad` / `Crop` 改变末维。状态与训练动作先按真实维度归一化再补零；输出先裁真实动作维度再反归一化。
- `Tokenize` 从本地资源构造，显式保存 max length、padding 策略与方向，截断方向来自 tokenizer 配置。
- `Device` 显式上传或迁移设备；`Host` 导出浮点 tensor，但禁止训练模式和自动微分 tensor，防止隐式截断梯度。

`Context` 显式指定 `Train/Eval` 与设备。tensor 的 Affine、Linear、Crop 和 Device 保留自动微分图；
RGB、ResizePad 与 Pad 当前处理主机数组。pipeline 构造时推导各步 schema，执行时校验动态形状，
输入输出检查数值有限性。任务数量需要与显式 batch 维匹配。

输入 pipeline 可同时归一化观测与可选动作目标，供模型坐标下的 loss 使用；输出 pipeline 还原
canonical 动作。当前 ACT / SmolVLA 模型接口仍只实现单样本预测，尚无 loss、优化器、训练循环、
统计 fit、随机增强或训练恢复 API。自动微分测试验证的是 pipeline 本身，不能视作模型训练已完成。
首批步骤均确定性，不提供无实际用途的 RNG 接口；未来随机步骤必须定义播种与恢复语义。

## 当前状态

本分支已移除 pipeline 持久化、原生 checkpoint 与格式转换。`Pipeline` 只在进程内构造和执行；
LeRobot processor JSON 与步骤统计由各策略的加载入口在启动时翻译成同一套 `Step`。
保存格式、bpk 产物和 `pneuma convert` 在 `native-format-convert` 分支维护。

Serve 重做完成后，加载入口将直接读取 LeRobot checkpoint 中的 processor 配置、
归一化统计与权重；pipeline 定义不进入持久化格式。

## 验证

```sh
cargo test
cargo clippy --all-targets -- -D warnings
cargo doc --no-deps
```

测试覆盖 schema、训练/推理模式、梯度、可选动作目标、协议任务条件、reset 和旧结果隔离。
真实 checkpoint 的数值验证随模型加载入口一起在后续 Serve 工作中恢复。
