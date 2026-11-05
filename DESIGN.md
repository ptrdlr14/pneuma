# DESIGN — 开发期快照（可推翻）

本文件记录 Pneuma 当前的边界与路线选择，供讨论先改文档、再改代码。
开发阶段一切可推翻：讨论改了边界，先改本文件。

## 边界

- **Pneuma（本仓，Rust）**：以 Burn 为模型执行基础，目标覆盖策略训练、推理部署及模型与 processor 的加载；remote-inference v1 是部署入口之一。当前 `main` 的 `serve` 直接从 LeRobot checkpoint 加载 ACT、SmolVLA 与 π₀.₅，并保留 zero 冒烟；原生格式与转换在 `native-format-convert` 分支。
- **LeRobot（外部，Python）**：当前提供仿真环境、数据集、训练产物、rollout 客户端与数值参照；通过数据和产物适配接入，不限定 Pneuma 只能做推理。
- 当前边界：`policy::Policy` 表达模型预测，`processor::Pipeline` 组合数据转换，具体 `inference::PolicyRunner` 组合模型与两条 pipeline；`deployment` 绑定执行配置，`codec` 承担在线记录转换。库入口供本地 Rust 调用方复用。训练执行器与模型 loss 接口尚待实现。
- 一个部署 = 一套合约 profile；协议字段、semantics、类型名一处一名，不留第二套说法。

下图同时展示当前组合与训练扩展方向；pipeline 已实现，训练执行器及训练恢复状态尚待实现。

```mermaid
flowchart TB
    client["LeRobot / 本地调用方"] --> server["协议与会话：解码、generation、调度"]
    server --> runner["PolicyRunner：推理组合与执行片段"]
    dataset["数据集适配"] --> trainer["训练执行器：采样、损失、优化与恢复"]
    runner --> pre["输入 Pipeline"]
    trainer --> pre
    pre --> policy["Policy：ACT / SmolVLA"]
    policy --> post["输出 Pipeline"]
    post --> runner
    policy -->|损失| trainer
    checkpoint["LeRobot checkpoint 目录：配置、processor 与权重"] -.加载.-> pre
    checkpoint -.加载.-> policy
    checkpoint -.加载.-> post
```

## 通用 processor pipeline

`src/processor/` 提供训练与部署共享的数据转换。ACT 的 `NormStats` 仅作为旧权重导入器，SmolVLA 的 processor JSON 转成同一套 `Step`；旧专用执行路径已删除。数值公式、处理顺序与 padding 行为遵循 checkpoint，后端整数 / 布尔存储通过显式元素转换读取。网络、MessagePack 与机器人环境结构留在适配层。

### 数据与执行

- 采用统一的 `Batch`：具名特征、动作目标、任务文本及有效性 mask；数值值域区分主机数组、Burn 浮点 / 整数 / 布尔 tensor，shape、dtype、layout 与语义由共享 schema 描述。训练显式携带 batch / time 维，单样本推理由入口补 batch 维，不按 rank 猜测图像或时间轴。
- 版本化 `Step` 枚举声明输入输出 schema，按顺序转换 `Batch`；`Pipeline` 在构造时推导并校验完整 schema，执行时校验动态维度及必需字段。模型接收处理后的 batch，返回模型坐标下的动作；输出 pipeline 还原 canonical 动作。训练目标的动作归一化由输入 pipeline 处理，loss 在模型坐标下计算。
- 训练与推理使用显式执行上下文，当前携带设备与 `Train/Eval` 模式。首批步骤均为确定性变换，未引入随机增强和 RNG API；未来随机步骤必须绑定可恢复 RNG，并显式记录模式分支。resize、normalize、tokenize 等共享步骤沿用同一份定义与统计。
- tensor 的 Affine / Linear / Crop / Device 步骤保留 Burn 设备与自动微分图，不经主机往返或隐式 detach；主机到设备转换由显式步骤完成。Host 在 Train 模式执行前拒绝，并拒绝自动微分 tensor 导出。RGB / resize / pad 当前只支持主机数据，传入 tensor 明确报错。统计估计仍待独立 fit 阶段实现，当前加载固定统计，不在请求期间更新。
- 首批步骤覆盖特征重命名、batch / layout 转换、RGB 数值转换、resize / pad、归一化 / 反归一化、任务换行、tokenize、特征 pad / crop 和设备迁移。只注册实现过的步骤，未知标识、版本、配置或不支持的组合加载时报错。

### 所有权与状态

模型权重、步骤定义和只读统计可共享；运行状态由训练执行器或推理 worker 独占，按 episode / session 隔离。输入输出 pipeline 成对构造，未来相对动作等转换通过显式调用上下文传递当前锚点，避免步骤间隐藏引用。逐次调用的状态与跨调用的历史分别管理。

`PolicyRunner` 负责输入 pipeline → 模型预测 → 输出 pipeline → 完整输出校验 → 执行片段截取。训练执行器负责输入 pipeline → 模型损失 → 反向传播与优化，评估时使用输出 pipeline。动作播放队列、generation 与协议回复不进入模型或 processor。

reset 与 predict 在拥有状态的 worker 上串行处理；server 可以先推进 generation 并丢弃旧结果，但旧推理实际退出前不重置它正在使用的 pipeline。当前无历史策略可继续使用逐请求上下文，支持有状态步骤时必须执行这一所有权约束。

### 保存、加载与互操作

`main` 分支不再定义统一的 `Checkpoint` 类型。原生 v2 产物（manifest、`model.bpk`、
pipeline 配置与 `interop/extra.bpk`）和 LeRobot ↔ Pneuma 转换整体移到
`native-format-convert` 分支。理由是各策略的保存方式不同，统一 checkpoint 边界会把
策略私有布局带进公共 API，也与 LeRobot 没有统一 checkpoint 类的事实不符。

当前 Serve：`model.repo_or_path` 直接指向 LeRobot checkpoint 目录，
从 `config.json` 与 `policy_preprocessor.json` / `policy_postprocessor.json` 及其引用的
步骤 safetensors 读取结构、shape 与归一化统计；策略权重从 `model.safetensors` 导入；
SmolVLA 另读 checkpoint 内 `vlm/` 的模型配置与 tokenizer。启动时校验执行 contract，
再用完整 runner 预热。模型代码保留在各自策略目录，加载入口属于策略模块，
不经过通用序列化层。

训练恢复 checkpoint 尚未实现。未来若实现，优化器、训练进度、采样器和 RNG 等状态
由训练执行器定义；部署 artifact 不包含 episode cache。数据统计、模型参数与调用缓存
是三类不同生命周期，不能合并为一个笼统的 processor state。

### 迁移与验证

先建立 schema / batch、pipeline 执行与步骤持久化，再迁移 ACT 和 SmolVLA，随后将具体 `PolicyRunner` 与协议适配分开接线。迁移时保持现有数值参照、canonical 动作语义、执行片段与会话调度行为；不保留旧 processor 作为长期兼容分支。

当前验证覆盖实际训练 / 推理模式分支、保存加载后等价、资源迁移与摘要检查，以及需要梯度路径的反向传播。未来新增随机步骤与跨调用状态时，分别补充固定 RNG 的增强复现与状态隔离 / reset。既有 ACT / SmolVLA 固定输入 parity 验证迁移数值，协议测试验证任务、generation 和失效结果隔离。训练循环、数据加载与优化器集成是后续实现，通用 pipeline 的完成不等同于训练能力已交付。

## 会话调度

`server.rs` 的 pump 独占会话状态、准入、控制回复和推理结果发布。同步 `PolicyRunner::predict` 在至多一个 blocking worker 中执行；reset 可以推进，close 标记 `closing`，两者都不把 abort 当作同步推理取消。旧 worker 实际退出前仍占推理名额，所有权也保持不变：在途推理期间的 close 等 worker 退出后才回 ACK 并释放，未完成推理不被新会话接管。completion 回到 pump 后比对当前 session/generation，失效的成功和错误结果均丢弃。

会话在场由客户端在 `<session>/alive` 声明的 liveliness 令牌表示；服务端在 OPEN 时以 history 订阅该 key。令牌缺失先进入宽限（`execution.idle_timeout_s`），到期后按 `client_absence` 或 `initial_presence_timeout` 标记清理；宽限内恢复在场会取消清理。描述符暴露 `client_present`、`absence_grace_remaining_s`、`cleanup_pending`、`cleanup_reason`、`admission_blocker` 与 `session_status`。

回调入口使用容量 32 的有界通道和非阻塞发送。observation 在复制 payload 前取得全实例唯一名额，该名额跨排队、推理和 completion 处理存活，不另设等待观测队列。忙时最多保留一个额外 payload 用于发布关联的 Busy；此回复名额或入口已满时直接丢弃超量消息，不生成额外任务/overflow 事件。language 同样只有一个待处理 payload 名额；入口已满的 query 由客户端超时处理。控制不会等待 predict，有限的入口积压不会保留无限图像。

ACTION 的 `server_durations.queue` 从回调接收时刻计到 worker 内 predict 开始，包含调度等待；`worker` 仅计 predict 的实际执行时间，排除发布。慢策略回归通过进入/释放握手验证控制推进、过载和旧结果隔离，超时仅作为死锁保护。

## 运行时决策：Burn 单路径

1. **实现**：策略用 Burn 手写模块，结构体与字段名对齐 PyTorch 属性名（`ACTPolicy`、`resnet`、`encoder`…），使权重键无需批量重映射。不用 `burn-onnx`，不用 `ort`——lerobot checkpoint 本身就是 `model.safetensors` + `config.json`，ONNX 中介只会引入算子覆盖与动态 shape 两类无谓风险。
2. **版本与 features**：Cargo 版本要求为 `0.22.0-pre.3`，当前 lockfile 解析为 Burn `0.22.1`（0.22 与 0.21 API 断裂：`Tensor::<D>` 不再泛型于 Backend）。关闭 `burn`、`burn-store` 默认 features，分别显式启用 `std/flex/metal/autodiff` 和 `std/safetensors/memmap`，支持推理、pipeline 梯度与 safetensors 适配，未启用训练执行器、optimizer 和 PyTorch archive reader 依赖路径。MSRV 1.95，本机 nightly 1.101 满足。
3. **后端**：`model.device=auto|flex|metal` 选择设备；`auto` 使用 `Device::default()`（启用后端 GPU 优先于 CPU，遵循 Burn 的 `BURN_DEVICE` 默认设备机制），显式 `flex`/`metal` 调用对应构造器。编译期同时启 `flex`（纯 Rust CPU，数值可复现）与 `metal`（Apple GPU）。部署构建完成后按 `execution.warmup_calls` 通过完整 runner 做零观测预热：metal 首推理的内核 JIT（秒级）挪进启动期，兼作权重/算子的加载自检。dtype 固定 f32。
4. **权重**：Serve 用 `SafetensorsStore + PyTorchToBurnAdapter` 直接读取 LeRobot `model.safetensors`，并按模型键名执行重映射。键对不上时按键对照修正，不做名称猜测。当前分支不保存中间 bpk。
5. **推理形态**：首版只做 plain chunk——观测进、`[chunk_size, action_dim]` 出，配合客户端 `chunk_merge=append`。temporal ensembling、RTC/blending、aligned merge 不在首版，入口处显式拒绝（与骨架既有原则一致）。
6. **构造约定**：面向部署的 `*PolicyConfig` 用 bon 生成具名 builder，`build()` 只收集选项，`init()` 构建结构并返回可加载权重的策略。ACT、π₀.₅、Cosmos3 的配置同时保存 `crate::config::Device`；SmolVLA 由调用方在 `init`、`import_*` 传入已解析的 Burn `Device`。来自 checkpoint 的配置结构保持 serde 反序列化，内部模型组件沿用 Burn `XxxConfig::init(device)`。裸 `new` 只保留给不持有张量的普通数据结构。

## 合约 profile

部署合约写在 TOML 文件中，字段分组沿用 LeRobot（`model`、`execution`、`zenoh`、`features`、`action_feature`）。`--config server.toml` 指定文件，CLI 只提供常见启动调整：checkpoint、设备、策略、动作频率、执行步数、预热次数及网络拓扑；schema、semantics 和完整部署信息只在 TOML 中维护。so101 / aloha_sim 是 `examples/` 下的部署示例，不在源码中维护另一套 profile。

`cli/` 用 clap 子命令组织入口。当前分支只有 `serve`，`mod.rs` 定义 `Cli`、`Command` 和共享的 `PolicyKind` 展示适配，`serve.rs` 以 `ModelArgs`、`ExecutionArgs`、`NetworkArgs` 组织类型化参数。serve 采用 `--device`、`--action-fps` 等长选项；仅将显式传入的值直接赋给 `ServerConfig` 字段，不经过 TOML 序列化和点号路径解析。字符串按 argv 原样接收；`--listen`、`--connect` 可重复指定地址，`--clear-listen`、`--clear-connect` 显式清空对应列表（与同一列表的地址参数互斥）。`ServerConfig::load` 只读取和反序列化 TOML；应用 CLI 覆盖后，由 `Server::new` 校验最终配置，再加载策略。`main` 通过 clap 处理帮助、版本和参数诊断，配置模块不退出进程。

部署配置负责通用 schema、semantics、执行和网络约束；ACT 支持的固定 state/image/action 特征由 ACT 模块的纯校验函数维护，策略构建在读取权重和预热之前校验，并在最终通告合约上复用。checkpoint 数值不变量在构造模块前校验，归一化统计在预热前校验；不合法输入返回启动错误。

`model.policy=zero|act|smolvla|pi05|cosmos3_edge` 选择实现。`deployment::load` 按策略分派：
ACT、SmolVLA、π₀.₅ 分别导入自己的权重与 processor；zero 不加载模型；cosmos3_edge 返回未实现错误。
`model.repo_or_path` 指向 LeRobot checkpoint 目录；`model.device=auto|flex|metal` 显式选择 Burn 后端。
预测与执行步数来自 checkpoint 的 `chunk_size` / `n_action_steps`，`execution.n_action_steps`
可限制执行片段；zero 的步数在示例中显式声明。配置中不支持的字段或取值在启动时拒绝。

| profile | state | 相机 | action | action_interval | semantics |
|---|---|---|---|---|---|
| `so101.toml`（zero 冒烟） | 6×f32 | front 480×640×3 u8 | 6×f32 | 1/30 | `so101-degrees-gripper-percent-v1` |
| `aloha_sim.toml`（仿真主线） | 14×f32 | top 480×640×3 u8 | 14×f32 | 1/50 | `aloha-sim-14d-v1` |

`aloha_sim` 的 `prediction_steps`/`execution_steps` 从 checkpoint `config.json` 的 `chunk_size`/`n_action_steps` 读取，不二次发明。图像 resize/归一化等预处理归 Burn 侧（对照 lerobot processor 管线实现），Python 端只发环境原图。

## 首个策略：官方 ACT（aloha 仿真）

权重取官方 `lerobot/act_aloha_sim_transfer_cube_human`（官方 namespace 唯一的仿真 ACT checkpoint；pusht 官方无 ACT）。移植面：ResNet18（conv/BN/残差/pool）+ Transformer encoder-decoder + 位置编码 + action/state 投影，`burn::nn` 构件齐备。

## SmolVLA

SmolVLA 沿用 `PolicyRunner` 与 Burn 单路径，直接加载 LeRobot 本地 checkpoint。新增 SmolVLM2 视觉/文本编码与动作专家，使用 flow matching 生成动作块。`OBSERVATION.body.task` 随请求传入策略，作为语言条件；`capabilities.language` 仍表示独立的语言生成能力，不因支持任务文本而开启。请求不在策略内保留任务或 KV cache，避免 reset/close 与旧 worker 之间共享可变状态；每次推理内部缓存视觉与文本前缀。

图像、状态与动作的 shape 来自 checkpoint 的特征配置，部署相机按 checkpoint 顺序匹配。tokenizer 和 VLM 配置作为本地模型资源加载，运行时不隐式联网。

LIBERO 与 ALOHA 闭环评测脚本依赖模型 Serve 路径；这些脚本和记录随
`native-format-convert` 分支保留，Serve 重做后再恢复。

## 里程碑

| # | 交付 | 通过判据 |
|---|---|---|
| M1 | `aloha_sim` profile + so101 回归 | `integration_smoke.py` 验证 so101 zero 生命周期与全零动作；`cargo test` 绿 |
| M2 | Burn ACT 移植 | 模型代码已移植；权重加载与 parity 测试随 Serve 重做恢复，参照脚本见 `native-format-convert` 分支 |
| M3 | 仿真 harness `scripts/sim_rollout.py` | aloha env ↔ 官方 `RemoteClient` 闭环（connect→admit→infer→step）；脚本随 `native-format-convert` 分支保留 |
| M4 | GPU 后端 | `BURN_DEVICE=metal` 下 parity 与 M3 重跑通过，给出延迟对比 |

## 评测

ALOHA 与 LIBERO 的闭环评测依赖模型 Serve 路径，详细命令、统计口径与已有结果
保存在 `native-format-convert` 分支。`main` 当前只验证协议与 zero 生命周期。
