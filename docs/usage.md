# 运行与接入

[返回 README](../README.md) · [协议与支持范围](protocol.md) · [策略状态](policies.md)

以下命令均在仓库根目录执行。Rust 工具链须满足 `Cargo.toml` 的 MSRV；
构建与检查直接使用 `cargo build`、`cargo test`、`cargo clippy`。
默认构建只含 `flex` CPU 后端；GPU 后端按目标显式启用：
`--features cuda`（Linux，需 CUDA toolkit）或 `--features metal`（macOS）。

## 启动服务

```sh
cargo run -- serve --config=examples/so101.toml
cargo run -- --help
```

启动方式为「配置文件 + CLI 覆盖」，文件格式为 TOML。覆盖顺序为：
结构体默认值 < TOML 文件 < CLI；合并后校验，未知字段、非法数值与不支持的配置在启动时报错。
必须显式指定 `--config`，服务端不读取 `PI_*` 环境变量。

```sh
# 临时改频率和监听地址。
cargo run -- serve --config=examples/so101.toml \
  --action-fps=50 \
  --listen=tcp/127.0.0.1:7555
```

`serve` 直接加载本地 LeRobot checkpoint 目录。`act`、`smolvla`、`pi0`、`pi0_fast`、`pi05`、`vqbet`、`diffusion`、
`cosmos3_edge`、`vla_jepa` 与 `xvla` 已接入；`tdmpc` 的模型与处理器已接入，但没有官方权重可验证。
原生格式转换与 LeRobot ↔ Pneuma 互操作在 `native-format-convert` 分支维护。

## 配置与命令行

`model`、`execution`、`zenoh` 字段分组及 `features`、`action_feature` 命名与 LeRobot 对齐。
Pneuma 扩展 `model.policy=zero|act|smolvla|tdmpc|pi0|pi0_fast|pi05|vqbet|diffusion|cosmos3_edge|vla_jepa|xvla`。
除 `tdmpc` 外均有可加载的 checkpoint；`tdmpc` 需要带 processor JSON 的现代布局。
`model.repo_or_path` 指向 LeRobot checkpoint 目录。
`model.dtype=f32|bf16` 选择推理精度，默认 `f32`。`bf16` 把权重与激活的内存减半；
模型参数、常量与输入共用同一 dtype，pipeline 仍按 f32 运行。
`bf16` 需要后端支持：flex 已支持，CUDA 需要安装 CUDA toolkit（提供 `nvvm/libdevice/libdevice.10.bc`）。
`model.device=auto|flex|metal|cuda|cuda:N` 对应 Burn 后端；可用项由构建特性决定，默认只有 `flex`。
未编译的后端返回带 `--features cuda` 或 `--features metal` 提示的错误。
`auto` 在已编译后端中按 GPU 优先顺序挑选，也接受 `BURN_DEVICE` 环境变量。
`cuda` 由后端自选卡号，`cuda:N` 指定第 N 号卡（同 PyTorch 写法，例如 `cuda:0`）。
卡号越界不会静默回退到 CPU：CubeCL 在首次使用该设备时报错。
无 CUDA 运行时的机器上，`auto` 会选到其它已编译后端。
ACT 与 SmolVLA 的预测步数与默认执行步数来自 LeRobot checkpoint 的
`chunk_size` 与 `n_action_steps`，`execution.n_action_steps` 可覆盖执行步数；
π₀.₅ 采用同一规则。
zero 要求显式声明 `execution.prediction_steps`。`execution.warmup_calls` 默认为 2。
[so101.toml](../examples/so101.toml) 为 zero 零动作协议冒烟，
[aloha_sim.toml](../examples/aloha_sim.toml) 为 14 维 ACT 仿真合约模板，
[smolvla_libero.toml](../examples/smolvla_libero.toml)、
[pi05_libero.toml](../examples/pi05_libero.toml) 与
[vqbet_pusht.toml](../examples/vqbet_pusht.toml)、
[diffusion_pusht.toml](../examples/diffusion_pusht.toml)、
[pi0_libero.toml](../examples/pi0_libero.toml)、
[pi0_fast_libero.toml](../examples/pi0_fast_libero.toml)、
[cosmos3_edge.toml](../examples/cosmos3_edge.toml)、
[vla_jepa_libero.toml](../examples/vla_jepa_libero.toml) 与
[xvla_libero.toml](../examples/xvla_libero.toml) 为对应策略的合约模板。
π₀ 与 π₀-FAST 的 checkpoint 需在 `vlm/` 子目录放入 PaliGemma 分词器文件；π₀-FAST 还需要把
FAST 动作分词器放入 `fast_tokenizer/`。ModelScope 的 `lerobot/pi0fast-libero` 快照不含这两个
分词器，需要从 HF 另取。
X-VLA 的 checkpoint 不含 BART 分词器；把 `facebook/bart-large` 的 `tokenizer.json` 等文件放入
checkpoint 的 `tokenizer/` 子目录。checkpoint 只支持 `ee6d` 动作空间，输出为 LIBERO 7 维动作。
Cosmos3 Edge 权重为 bf16，模板设置 `dtype = "bf16"`；CPU 推理较慢，模板把
`action_deadline_s` 设为 600。
VQ-BeT 的 `lerobot/vqbet_pusht` 与 Diffusion Policy 的 `lerobot/diffusion_pusht` 是旧布局，
需先运行 `scripts/migrate_vqbet_checkpoint.py` 或 `scripts/migrate_diffusion_checkpoint.py`
生成带 processor JSON 的目录。
路径相对进程工作目录解析，含空格的路径应给整个 CLI 参数加 shell 引号。

`zenoh.config_file` 可指定 JSON5 安全配置底座（TLS、证书、ACL），
`zenoh.mode`、`zenoh.listen_endpoints`、`zenoh.connect_endpoints` 显式覆盖底座拓扑，
包括空数组；multicast/gossip 侦察关闭，连通性只靠显式 endpoints。

CLI 使用常规长选项，不接受 `--model.device` 等点号参数。完整 schema、semantics、
部署名称和安全配置在 TOML 中修改。常用选项为 `--checkpoint`、`--device`、`--dtype`、
`--policy`、`--action-fps`、`--action-steps`、`--prediction-steps`、`--warmup-calls` 和
`--zenoh-mode`。
`--listen`、`--connect` 可重复使用，出现时替换对应的整个地址列表；未提供则保留文件值。
`--clear-listen`、`--clear-connect` 清空对应列表，分别与 `--listen`、`--connect` 互斥。
例如将 peer 部署临时切到 client：

```sh
cargo run -- serve --config=examples/so101.toml \
  --zenoh-mode=client --clear-listen --connect=tcp/127.0.0.1:7447
```

CLI 只覆盖显式提供的值，不经 TOML 字面量解析；应用覆盖后统一校验。
`--help` 和 `--version` 返回 0，参数错误返回 2，文件加载或配置校验失败返回 1。

## 无硬件协议冒烟

需要 Python 3.12、uv，以及包含 `lerobot.remote_inference` 和 `lerobot.inference`
的 LeRobot 源码。当前协议对齐版本见[协议说明](protocol.md)。
安装路径中的 `<lerobot 仓>` 替换为该源码仓库的本地路径。

```sh
uv venv .venv --python 3.12
uv pip install -p .venv/bin/python -e "<lerobot 仓>[remote]"
```

在一个终端启动 zero 服务：

```sh
cargo run -- serve --config=examples/so101.toml
```

在另一个终端运行官方 Python 客户端冒烟：

```sh
.venv/bin/python scripts/integration_smoke.py
```

脚本验证全零动作、reset/Stale 和 close/reopen。zero 只用于协议验证。

## LeRobot rollout 接入

下面的命令展示 SO-101 客户端所需的参数；机器人端口、相机配置和服务端地址需按实际环境填写。
SO-101 示例服务使用 zero，返回全零动作，不提供操控策略。

```sh
lerobot-rollout \
  --inference.type=remote \
  --inference.deployment=manipulation \
  --inference.semantics=so101-degrees-gripper-percent-v1 \
  --inference.chunk_merge=append \
  --inference.endpoint=tcp/<服务端IP>:7447 \
  --robot.type=so101_follower --robot.port=/dev/ttyACM0 --robot.cameras='{front: ...}' \
  --fps=30
```

`chunk_merge` 默认 `auto` 会解析为 aligned，当前服务端会显式拒绝，接入时必须传 `append`。
`--fps` 决定客户端 action_interval，必须等于服务端的 `execution.action_fps`。
跨机器接入时，服务端监听地址需要允许客户端连接；示例默认只监听本机回环地址。

常见失败：

| 现象 | 排查方向 |
|---|---|
| `BUSY` + `admission_blocker` | 已有会话占用实例 |
| `INCOMPATIBLE feature/order` | 机器人相机名、rename_map 与 TOML 特征合约不一致 |
| `TimeoutError ... discovery` | endpoint 不通或 deployment 名不符 |
