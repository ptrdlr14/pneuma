# LeRobot 策略全景与 Pneuma 进度

[返回 README](../README.md) · [通用 pipeline](pipeline.md)

本文记录 LeRobot 当前的策略清单、每个策略的基本形态，以及 Pneuma 已实现的部分。
事实对齐 LeRobot main @ `fe1c545`（2026-11-13），来源 `src/lerobot/policies/`。
清单随上游增加而变化，本文以该 commit 为快照。

## 分类与全景

```mermaid
flowchart TD
    subgraph own["自包含：权重全在 checkpoint 内"]
        act["act<br/>ResNet18 + Transformer"]
        diffusion["diffusion<br/>ResNet18 + U-Net + DDPM"]
        tdmpc["tdmpc<br/>CNN 编码器 + MPPI"]
        vqbet["vqbet<br/>ResNet18 + VQ-BeT"]
        smolvla["smolvla<br/>SmolVLM2 + flow matching"]
        cosmos3["cosmos3_edge / cosmos3_nano<br/>Qwen3-VL / Nemotron MoT"]
        g05["g05<br/>Qwen3.5-2B 自回归"]
        lingbot_vla_v2["lingbot_vla_v2<br/>Qwen3-VL-4B + MoE 专家"]
        xvla["xvla<br/>Florence-2 + BART + soft prompt"]
    end
    subgraph vlm["依赖外部 VLM 权重"]
        pi0["pi0 / pi05 / pi0_fast"]
        other["eo1 / wall_x / wall_oss_05 / vla_jepa<br/>multi_task_dit / lawam / lingbot_va<br/>molmoact2 / fastwam / flux3 / groot<br/>dm05 / evo1 / fineart_vla<br/>praxis / gaussian_actor"]
    end
    rtc["rtc<br/>推理期增强，非独立策略"]
    pi0 --> rtc
    smolvla --> rtc
```

判断口径是**能否只靠 checkpoint 目录完成推理**：自包含策略的 `from_pretrained`
不需要联网或额外模型仓库；依赖外部 VLM 的策略会加载 `transformers` / `diffusers`
模型（PaliGemma、Qwen2.5-VL、Qwen3-VL、Qwen3.5、InternVL3、Florence-2、CLIP、Wan2.2 等），
或要求 `base_model_path` 指向另一个 HF 仓库。Pneuma 目前只覆盖自包含一侧。

## LeRobot 策略清单

`type` 取自各策略 config 的 `@PreTrainedConfig.register_subclass`，是命令行 `--policy.type`
和 `config.json` 里 `type` 字段的取值。

| type | 方法 | 观察 | 动作头 | 外部权重 | checkpoint 大小 | Pneuma |
|---|---|---|---|---|---|---|
| `act` | ACT / ALOHA，VAE + Transformer 编码器 | RGB + state（可加 `env_state`） | 一次前向出整块 | 无（torchvision ResNet18 可选预训练） | **207 MB** | **已实现** |
| `smolvla` | SmolVLA，VLM + 动作专家 | 多视角 RGB + state + 语言 | flow matching，Euler | SmolVLM2-500M 资源目录 | **907 MB** | **已实现** |
| `tdmpc` | TD-MPC，隐空间模型预测控制 | 1 路方形 RGB + state（单步） | MPPI / CEM 规划 | 无 | **22 MB** | 模型代码已移植；无 ModelScope 权重 |
| `vqbet` | VQ-BeT，离散动作码本 | 单视角 RGB + state（5 步观测） | VQ 码本 + GPT 式解码 | 可选 ResNet18 ImageNet | **158 MB** | **已实现** |
| `diffusion` | Diffusion Policy | 多视角 RGB + state（2 步观测） | DDIM / DDPM 去噪 | 可选 ResNet18 ImageNet | **1.05 GB** | **已实现** |
| `multi_task_dit` | 多任务 DiT | 2 步观测 + 语言 | DiT 去噪 | CLIP ViT-B/16（598 MB） | **0.88 GB** | 未开始 |
| `xvla` | X-VLA，Florence-2 + soft prompt 动作 Transformer | 多视角 RGB + state + 语言 | flow matching，10 步 Euler | 无（Florence-2 与 BART 权重在 checkpoint 内） | **3.52 GB** | **已实现** |
| `pi0` | π₀，Gemma + flow matching 专家 | 多视角 RGB + state + 语言 | flow matching | PaliGemma-3B（11.7 GB） | **7.0 / 14.0 GB** | **已实现** |
| `pi05` | π₀.₅，AdaRMS 时间条件 | 多视角 RGB + state + 语言 | flow matching | PaliGemma-3B（11.7 GB） | **7.5 / 14.5 GB** | **已实现** |
| `groot` | GR00T N1.7 | 多视角 RGB + state + 语言 | DiT 流匹配 | Cosmos-Reason2-2B（4.9 GB，需 `base_model_path`） | **7.6 GB** | 未开始 |
| `wall_oss_05` | Wall-OSS-0.5（4B） | 多视角 RGB + state + 语言 | flow matching | Qwen2.5-VL（7.5 GB） | **8.3 GB** | 未开始 |
| `eo1` | EO-1 | 多视角 RGB + state + 语言 | flow matching | Qwen2.5-VL | **7.6 GB** | 未开始 |
| `vla_jepa` | VLA-JEPA | 多视角 RGB + state + 语言 | DiT 流匹配 | Qwen3-VL-2B（4.25 GB）；V-JEPA2 权重在 checkpoint 内，推理不用 | **6.2 GB** | **已实现** |
| `lawam` | LaWAM，潜世界模型 | 多视角 RGB + state | 潜空间策略 | Qwen3-VL-2B | **7.2 GB** | 未开始 |
| `pi0_fast` | π₀-FAST，离散动作 token 自回归 | 多视角 RGB + state + 语言 | FAST 自回归解码 | PaliGemma-3B + FAST tokenizer | **11.7 GB** | **已实现** |
| `lingbot_va` | LingBot-VA，视频-动作世界模型 | 视频 + state + 语言 | 自回归视频+动作 | Wan2.2（VAE/UMT5） | **10.2 GB** | 未开始 |
| `dm05` | DM0.5 | 多视角 RGB + state + 语言 | flow matching | 内置 VLM（`core/`） | **10.3 GB** | 未开始 |
| `wall_x` | WALL-OSS | 多视角 RGB + state + 语言 | flow matching / FAST | Qwen2.5-VL + FAST tokenizer | **8.3 GB** | 未开始 |
| `fastwam` | FastWAM | 视频 + state + 语言 | 视频-动作联合 | Wan2.2-TI2V-5B（20 GB） | **26.2 GB** | 未开始 |
| `molmoact2` | MolmoAct2 | 多视角 RGB + state + 语言 | flow matching / FAST | `allenai/MolmoAct2`（21.8 GB） | **21.8 GB** | 未开始 |
| `flux3` | FLUX 3 Action（7B） | RGB + state + 语言 | 动作+帧联合去噪 | Qwen3-VL 文本编码器（8.9 GB）+ VAE | **25.4 GB** | 未开始 |
| `evo1` | EVO-1 | 多视角 RGB + state + 语言 | flow matching | InternVL3 | 无官方 LeRobot 权重 | 未开始 |
| `fineart_vla` | FineART-VLA（π₀.₅ + 语言头） | 多视角 RGB + state + 语言 | flow matching | PaliGemma-3B | 与 π₀.₅ 同量级 | 未开始 |
| `gaussian_actor` | 高斯 actor-critic | RGB + state（可选） | 高斯采样 | 可选视觉编码器（如 `lerobot/resnet10`，20 MB） | 无官方权重 | 未开始 |
| `cosmos3_edge` | Cosmos3 Edge（4.6B），MoT 世界动作模型 | 多视角 RGB 片段 + state + 语言 | 视频与动作联合去噪 | 无（权重在 checkpoint 内） | **9.14 GB** | **已实现** |
| `cosmos3_nano` | Cosmos3 Nano（16.5B） | 多视角 RGB 片段 + state + 语言 | 视频与动作联合去噪 | 无（权重在 checkpoint 内） | **32.94 GB** | 未开始 |
| `g05` | G0.5，Qwen3.5-2B 自回归 VLA | 多视角 RGB + state + 语言（含 CoT） | 自回归 ActionCodec / flow | 无（converted checkpoint 内） | **11.4 GB**（+ ActionCodec 0.17 GB） | 未开始 |
| `lingbot_vla_v2` | LingBot-VLA 2.0，Qwen3-VL-4B + MoE 动作专家 | 多视角 RGB + state + 语言 | flow matching，55 维动作空间 | 无（权重在 checkpoint 内） | **25.5 GB** | 未开始 |
| `praxis` | Praxis-1，视频-动作模型 | 单臂 2 路 / 双臂 3 路 RGB + state + 语言 | 视频与动作联合去噪（24 命令 @ 15 Hz） | Wan2.2 VAE + Qwen3.5-2B 文本编码器 | 待测 | 未开始 |

`rtc`（Real-Time Chunking）不是独立策略：它是对 flow matching 策略的推理期增强，
把动作块生成当作 inpainting 处理，挂在 π₀ / π₀.₅ / SmolVLA / LingBot-VLA 2.0 之上，配置项为 `RTCConfig`
（`guided` 为推理期 Jacobian 引导，`trained` 需要配套的 RTC 训练 checkpoint）。
Pneuma 的能力广播里有 `rtc_horizon` 字段，当前固定为 0。

## 权重大小与实现顺序

大小取 HF API 的仓库文件清单，只统计 `model.safetensors` 等权重文件。

| 来源 | 权重 | 说明 |
|---|---|---|
| `lerobot/act_aloha_sim_transfer_cube_human` | 206.8 MB | 已实现；`act_aloha_sim_insertion_human` 同为 206.8 MB |
| `lerobot/smolvla_base` / `lerobot/smolvla_libero` | 906.7 MB | 已实现；两者同大小 |
| `alexandersoare/tdmpc_pusht_keypoints` | 21.5 MB | 官方 hub 上无 `lerobot/tdmpc*`，此为非官方社区权重 |
| `lerobot/vqbet_pusht` | 158.2 MB | 旧布局；需用 `scripts/migrate_vqbet_checkpoint.py` 迁移 |
| `lerobot/diffusion_pusht` | 1050.9 MB | 已实现；旧布局，需用 `scripts/migrate_diffusion_checkpoint.py` 迁移 |
| `naavox/multitask-dit` | 883.9 MB | 官方 hub 无 `lerobot/multi_task_dit*`，plus CLIP ViT-B/16 598.6 MB |
| `lerobot/xvla-base` / `lerobot/xvla-libero` | 3519.1 MB | 已实现；Florence-2 与 BART 权重在单文件内；`libero` 另放 BART 分词器 |
| `lerobot/pi0_libero_finetuned_v044` | 7.0 GB | 已实现；`lerobot/pi0_base` 为 14.0 GB |
| `lerobot/pi05_libero_finetuned_v044` | 7.5 GB | 微调版；`lerobot/pi05_base` 为 14.5 GB |
| `aractingi/groot-libero-lerobot` | 7.6 GB | 官方 hub 无 `lerobot/groot*`；`nvidia/GR00T-N1.7-3B` 为 6.9 GB（2 分片） |
| `lerobot/eo1-base` | 7.6 GB | |
| `lerobot/VLA-JEPA-LIBERO` | 6.2 GB | 已实现；另放 Qwen3-VL-2B 到 checkpoint 的 `qwen/` |
| `jialei02/lawam-libero-sft-lerobot` | 7.2 GB | |
| `lerobot/pi0fast-base` | 11.7 GB | 无归一化统计 |
| `lerobot/pi0fast-libero` | 7.73 GB | 已实现；带统计；FAST 分词器不在 ModelScope |
| `lerobot/lingbot_va_base` | 10.2 GB | |
| `lerobot/dm05_base` / `lerobot/dm05_libero` | 10.3 GB | 二者同大小 |
| `lerobot/wall-oss-0.5` / `x-square-robot/wall-oss-0.5` | 8.3 GB | |
| `ZibinDong/fastwam_libero_uncond_2cam224` | 26.2 GB | 12.0 GB 策略 + 11.4 GB UMT5 + 2.8 GB VAE |
| `lerobot/MolmoAct2-LIBERO-LeRobot` | 21.8 GB | 与 `allenai/MolmoAct2` 同大小 |
| `black-forest-labs/flux-3-action-base` | 25.4 GB | 14.0 GB 主干 + 8.9 GB 文本编码器 |
| `lerobot/Cosmos3-Edge` | 9.14 GB | 单文件；VAE 权重也在其中 |
| `lerobot/Cosmos3-Nano` | 32.94 GB | 单文件 |
| `lerobot/g05_base` | 11.44 GB | 另有 `action_tokenizer.safetensors` 169.6 MB |
| `lerobot/lingbot_vla_v2_base` | 25.50 GB | |
| praxis | 待测 | 官方 checkpoint 仓库待确认 |

```mermaid
flowchart LR
    t1["1 GB 以下<br/>tdmpc 22 MB<br/>vqbet 158 MB<br/>multi_task_dit 884 MB"]
    t2["1 GB 档<br/>act 207 MB（已实现）<br/>smolvla 907 MB（已实现）<br/>diffusion 1.05 GB（已实现）"]
    t3["3–8 GB<br/>xvla 3.5（已实现） · vla_jepa 6.2<br/>pi0 7.0 · lawam 7.2<br/>pi05 7.5 · groot/eo1 7.6<br/>wall_oss_05 8.3"]
    t4["≥ 9 GB<br/>cosmos3_edge 9.1（已实现） · lingbot_va 10.2<br/>dm05 10.3 · g05 11.4 · pi0_fast 11.7<br/>molmoact2 21.8 · flux3 25.4<br/>lingbot_vla_v2 25.5 · fastwam 26.2<br/>cosmos3_nano 32.9"]
    t1 --> t2 --> t3 --> t4
    t3 -.->|"另需外部 VLM<br/>4.9–11.7 GB"| vlm["PaliGemma / Qwen2.5-VL<br/>Cosmos-Reason2-2B 等"]
```

按 checkpoint 权重大小升序执行。已实现的 `act`、`smolvla`、`pi0`、`pi05`、`vqbet`、`diffusion`、`cosmos3_edge`、`vla_jepa`、`xvla` 不再排期，表中保留行用于对照。

| 顺序 | 策略 | 权重 | 前置条件 | Pneuma |
|---:|---|---:|---|---|
| 1 | `tdmpc` | 22 MB | 无官方 LeRobot 权重 | 模型已移植；未数值对齐 |
| 2 | `vqbet` | 158 MB | 5 步观测 + 码本缓存 | 已实现 |
| 3 | `multi_task_dit` | 884 MB | + CLIP 599 MB；2 步观测 | 未开始 |
| 4 | `diffusion` | 1.05 GB | 2 步观测队列 | 已实现 |
| 5 | `xvla` | 3.52 GB | 需要 BART 分词器放入 checkpoint 的 `tokenizer/` | 已实现 |
| 6 | `vla_jepa` | 6.2 GB | + Qwen3-VL-2B 4.25 GB；V-JEPA2 权重在 checkpoint 内，推理不用 | 已实现 |
| 7 | `pi0` | 7.0 GB | v044 checkpoint 自包含；需本地 PaliGemma 分词器 | 已实现 |
| 8 | `lawam` | 7.2 GB | + Qwen3-VL-2B | 未开始 |
| 9 | `groot` | 7.6 GB | + Cosmos-Reason2-2B 4.9 GB | 未开始 |
| 10 | `eo1` | 7.6 GB | + Qwen2.5-VL | 未开始 |
| 11 | `wall_oss_05` | 8.3 GB | + Qwen2.5-VL 7.5 GB | 未开始 |
| 12 | `wall_x` | 8.3 GB | + Qwen2.5-VL + FAST tokenizer | 未开始 |
| 13 | `cosmos3_edge` | 9.14 GB | 需要 checkpoint 内 tokenizer 与 bf16 内存 | 已实现 |
| 14 | `lingbot_va` | 10.2 GB | + Wan2.2 | 未开始 |
| 15 | `dm05` | 10.3 GB | 内置 VLM | 未开始 |
| 16 | `g05` | 11.44 GB | + ActionCodec 0.17 GB | 未开始 |
| 17 | `pi0_fast` | 11.7 GB | PaliGemma 与 FAST tokenizer；libero 7.73 GB 带统计 | **已实现** |
| 18 | `molmoact2` | 21.8 GB | + MolmoAct2 21.8 GB | 未开始 |
| 19 | `flux3` | 25.4 GB | 含文本编码器 | 未开始 |
| 20 | `lingbot_vla_v2` | 25.50 GB | 无 | 未开始 |
| 21 | `fastwam` | 26.2 GB | + Wan2.2 | 未开始 |
| 22 | `cosmos3_nano` | 32.94 GB | 无 | 未开始 |
| 23 | `praxis` | 待测 | + Wan2.2 VAE + Qwen3.5-2B | 未开始 |
| 24 | `evo1` | 无官方权重 | + InternVL3 | 未开始 |
| 25 | `fineart_vla` | 与 π₀.₅ 同量级 | + PaliGemma | 未开始 |
| 26 | `gaussian_actor` | 无官方权重 | 可选视觉编码器 | 未开始 |

外部 VLM 策略的总成本等于 checkpoint 加外部权重，表中只列 checkpoint。
按 checkpoint 大小排序不等于按总成本排序。

**注意大小不应是唯一排序依据。** `tdmpc`（22 MB）最小，但它的 MPPI/CEM 规划是
循环采样，前向形态与现有 `Batch → Batch` 差异最大；`multi_task_dit`（884 MB）小，
却要先解决 CLIP 文本/图像编码器与 2 步观测；`vqbet`（158 MB）有 5 步观测与
VQ 码本缓存。反过来 `diffusion`（1.05 GB）虽不是最小，但无外部权重、
结构（ResNet18 + U-Net，都已有 Burn 对应物）与 ACT 最近。
按大小排序只在前置条件相当时才有意义，见下节。

## Pneuma 已实现部分

`policy::PolicyKind` 是策略类型的唯一定义，取值 `zero`、`act`、`smolvla`、`tdmpc`、`pi0`、`pi0_fast`、`pi05`、`vqbet`、`diffusion`、`cosmos3_edge`、`vla_jepa`、`xvla`。
部署配置的 `policy`、命令行 `--policy` 都用这一个枚举，字符串形式由 `as_str()` 给出。
其中 `zero` 返回全零动作块，只用于协议与会话冒烟。

`main` 的 `serve` 直接加载 LeRobot checkpoint：`act`、`smolvla`、`pi0`、`pi0_fast`、`pi05`、`vqbet`、
`diffusion`、`cosmos3_edge`、`vla_jepa` 与 `xvla` 可用。每个策略在 `deployment::load` 中选择自己的加载入口，
共同部分只保留 `PolicyRunner` 组装。
原生 bpk checkpoint 与 `pneuma convert` 已移到 `native-format-convert` 分支。

### ACT（`src/policy/act/`）

- 结构：`resnet.rs` 移植 torchvision ResNet18（含 `FrozenBatchNorm2d` 语义）、
  `transformer.rs` 为 ACT 编解码器、`position.rs` 为位置编码。
- 权重：`ActPolicy::import_lerobot` 用 `PyTorchToBurnAdapter` 处理布局，并按键重映射
  `model.` 前缀、`in_proj_weight/bias`、`downsample.0/1`；`allow_partial(true)` 放过
  VAE 编码器等推理期不参与的参数。
- 合约：`validate_contract` 在启动时硬校验 `observation.state [14]`、
  `observation.images.top [480,640,3]`、`action [14]`，即官方 ALOHA 口径。
  单视角、单步观测、无语言条件。
- 未覆盖：`temporal_ensemble_coeff` 时间集成、`env_state` 特征、
  除 `[14]`/`[480,640,3]` 以外的合约维度。后续将从 checkpoint 推导合约。

### SmolVLA（`src/policy/smolvla/`）

- 结构：`vision.rs` 为 SigLIP 视觉塔、`transformer.rs` 为 SmolVLM2 文本模型（含 KV cache）
  与动作专家、`processing.rs` 导入 LeRobot processor JSON。
- 权重：`PyTorchToBurnAdapter` + `model.` 前缀去除；VLM 权重在完整策略 checkpoint 内，
  但需要本地资源目录提供 `config.json` 与 tokenizer。
- 约束：只支持 SmolVLM2-500M 架构（hidden 960 / 15 头 / vocab 49280 / 图像 512 / patch 16 / scale 4）；
  图像必须 resize 到 512×512；`add_image_special_tokens=true` 明确拒绝。

### π₀（`src/policy/pi0/`）

- 结构：复用 PaliGemma 前缀（SigLIP 视觉塔 + Gemma 2B 语言塔）与 Gemma 300M 动作专家；
  `model.rs` 实现连续 state 投影、动作时间 MLP 与联合注意力。
- 与 π₀.₅ 的差异：π₀ 不使用 adaRMS，state 不进入提示词，而是与噪声动作一起作为 suffix token；
  时间步由 `action_time_mlp` 融合。
- 观测：多视角 RGB、单步 state 与语言任务；空相机按 `-1` 填充且不参与注意力。
- 推理：10 步 flow-matching Euler，前缀 K/V 缓存，动作块 50 步、内部宽度 32。
- checkpoint：`lerobot/pi0_libero_finetuned_v044` 带归一化统计；checkpoint 不含分词器，
  需把 PaliGemma 分词器文件放入 `vlm/` 子目录。
- 数值：与官方 `sample_actions` 参照比较，10 步动作块最大差 1.9e-6。
  官方以 bf16 构造模型，`embed_scale` 与 RoPE `inv_freq` 先取整到 bf16 再上采 f32；
  实现必须复现该取整，否则动作差约 1e-2。

### π₀.₅（`src/policy/pi05/`）

- 结构：`vision.rs` 为 SigLIP-So400m（27 层、1152 宽、patch 14、224×224）、
  `gemma.rs` 为 Gemma 层（RMSNorm / adaRMS / gated MLP）、`model.rs` 为前缀缓存与联合去噪。
- 权重：官方 checkpoint 带 `model.` 前缀（v044）或不带（`pi05_libero`），
  导入时按 safetensors 头部检测；`lm_head` 与 `embed_tokens` 绑定，导入时重映射。
- 输入：状态按 MEAN_STD 归一化后离散化为 256 桶写入提示词；动作块 50 步、内部宽度 32，
  输出裁剪到 7 维再反归一化。
- 常量：`embed_scale` 与 RoPE 逆频率按 checkpoint 精度取整，与 π₀ 同规则。
- 数值：尚无 π₀.₅ 参照数据，未做逐值比较。
- 约束：只支持 `gemma_2b` + `gemma_300m`；不支持 RTC、相对动作与历史观测记忆。

### π₀-FAST（`src/policy/pi0/fast/`）

- 结构：复用 PaliGemma 前缀与 Gemma 2B 语言塔，加 `lm_head`；推理不使用动作专家。
- 提示词：`Task: {task}, State: {bins};\n`，state 已归一化并离散为 256 桶；
  分词器最大长度 200，末尾再追加一个 BOS 作为首个动作 token 的查询位置。
- 推理：贪心自回归解码，前缀 K/V 缓存；生成到 `|` 或 256 步为止。
- 还原：PaliGemma token → FAST token（`vocab-1-fast_skip-id`）→ BPE 解码 →
  DCT 系数 → 沿时间轴正交 IDCT；输出 `n_action_steps × action_dim`。
- 资源：checkpoint 的 `vlm/` 放 PaliGemma 分词器，`fast_tokenizer/` 放 FAST 动作分词器。
  `lerobot/pi0fast-libero` 的 FAST 分词器只在 HF，需要单独取得。
- 数值：与官方 `predict_action_chunk` 参照比较，提示词 token 与注意力掩码逐值相同；
  10 步动作块 70 个值最大差 0，反归一化后最大差 0。
  官方的 token 映射按 HF `vocab_size`（不含 added tokens，257152）计算；用含 added tokens
  的 257153 会整体偏移一个 token。

### VLA-JEPA（`src/policy/vla_jepa/`）

- 结构：`qwen.rs` 为 Qwen3-VL-2B（Conv3d 分块嵌入、24 层视觉塔与 3 个 deepstack merger、
  28 层 M-RoPE 文本塔），`action.rs` 为 DiT-B 动作头（16 层交叉/自注意力交替），
  `processing.rs` 导入 processor JSON。checkpoint 内的 V-JEPA2 世界模型只用于训练。
- 权重：`PyTorchToBurnAdapter` 后重映射 `model.`、`qwen.model.model.`、`action_model.`；
  `video_encoder`、`video_predictor` 与 `lm_head` 留在 `unused`（embed 与 lm_head 绑定）。
  checkpoint 的 `qwen/` 放 Qwen3-VL-2B 的 `config.json` 与 `tokenizer.json`。
- 提示词：`<|im_start|>user\n` 后每图插入 `<|vision_start|>`、64 个 `<|image_pad|>`、`<|vision_end|>`，
  再拼接任务文本；文本塔输出取最后一个解码层的 RMSNorm 之前结果。
- 推理：4 步 Euler flow matching，时间桶为 `floor(step/4×1000)`；state 经 ReLU 编码器进入
  DiT 序列；动作先裁剪到 `[-1,1]`，按配置做夹爪二值化，再按 MIN_MAX 反归一化。
- 图像：224×224 输入经 `smart_resize` 到 256×256，使用 torchvision 抗锯齿双三次
  （`a=-0.5`，权重归一化）。
- 数值：与官方 `VLAJEPAPolicy` 参照比较；state、position_ids 精确，`pixel_values` 最大差
  4.8e-7，last_hidden 1.6e-2，embodied 5.8e-4，动作与反归一化动作 7.5e-7。
  last_hidden 的重尾来自模型自身的 f32 噪声：参照 f32 与 f64 本身相差 1.4e-2。
  RoPE 逆频率必须保持 f32；取整到 bf16 会让动作差升到 6e-4。

### X-VLA（`src/policy/xvla/`）

- 结构：`vision.rs` 为 Florence-2 的 DaViT 视觉塔与多模态投影，`text.rs` 为 BART 编码器，
  `transformer.rs` 为 24 层 soft-prompt 动作 Transformer，`processing.rs` 导入 processor JSON，
  `tokenizer.rs` 读取 BART 分词器。
- 权重：`PyTorchToBurnAdapter` 后重映射 vendored Florence-2 的包装层
  （`.fn.dw`、`.window_attn.fn`、`.ffn.fn.net`，`norm` → `norm1`/`norm2`）；
  `image_projection` 保持 `x @ p` 的参数布局；BART 只导入 `encoder`，
  `decoder`、`final_logits_bias` 与共享嵌入别名留在 `unused`。
- 图像：256×256 RGB 先除以 255，再按 ImageNet 均值/方差归一化，然后
  `resize_with_pad` 到 224（双线性、左/上补 0）；视角补齐到 4 路，空相机用零图。
- 提示：BART 分词器最大长度 50、右侧补齐；domain id 来自 preprocessor 的
  `xvla_add_domain_id`（LIBERO 为 3）。
- 推理：10 步 Euler flow，`t` 从 1 到 0.1；每步把 proprio 与当前动作的夹爪维（9、19）清零；
  输出只对夹爪维做 sigmoid。最后按 `xvla_rotation_6d_to_axis_angle` 转成 LIBERO 7 维动作：
  `[位置 3, 轴角 3, 二值夹爪 1]`，夹爪 `> 0.5` 取 1，否则取 -1。
- 约束：只支持 `ee6d` 动作空间与 IDENTITY 归一化；`use_hetero_proj` 必须为 false。
- 资源：checkpoint 不包含分词器；把 `facebook/bart-large` 的 `tokenizer.json` 等文件
  放进 `tokenizer/` 子目录。
- 数值：与官方 `XVLAPolicy` 参照比较（2 路 256×256 固定图、固定噪声）；Florence 图像特征
  最大差 1.0e-5，BART 编码器输出 2.4e-5，辅助视角 1.0e-5，20 维动作 1.3e-6，
  LIBERO 7 维动作 2.5e-6。

### TD-MPC（`src/policy/tdmpc/`）

- 结构：`nets.rs` 为观测编码器与隐空间世界模型（dynamics / reward / π / Q 集成 / V），
  `planner.rs` 为 MPPI/CEM 规划，`processing.rs` 导入 processor JSON。
- 观测：1 路方形 RGB 加 state；图像与 state 各自编码后取均值作为隐变量。
- 规划：策略采样 + 高斯采样、精英加权、CEM 迭代、上一轮均值热启动；
  动作裁剪到 `[-1, 1]`，会话 reset 清空规划状态。
- 约束：`use_mpc=true`、动作 `MIN_MAX` 归一化、图像 `IDENTITY` 归一化；
  训练用的随机平移增强不参与推理。
- 状态：模型与处理器已接入，但没有官方 LeRobot 权重，未做数值对齐；
  `lerobot/tdmpc_pusht` 在 ModelScope 上不存在。

### VQ-BeT（`src/policy/vqbet/`）

- 结构：`vision.rs` 为 torchvision ResNet18 的 GroupNorm 变体加 SpatialSoftmax，
  `gpt.rs` 为 minGPT 策略网络，`head.rs` 为双层残差码本、码字/偏移预测与解码。
- 权重：`VqbetPolicy::import_lerobot` 按 checkpoint 键名把 torchvision `Sequential`、
  MLP 与码本层编号映射到结构体字段；未参与推理的 BN bias、`embed_avg`、
  `cluster_size` 等留在 `unused`。
- 观测：单相机、5 步历史。策略内部维护历史队列，首个观测重复填满，之后滑动一步；
  会话 reset 与预热结束后清空。
- 码字：官方用 `torch.multinomial`；Pneuma 用累积分布加均匀随机数采样，
  数值参照固定码字以保证可比较。
- checkpoint：`lerobot/vqbet_pusht` 是旧布局，需先运行
  `scripts/migrate_vqbet_checkpoint.py` 拆出归一化统计量并移除旧 buffer。
  官方迁移脚本在当前 `VQBeTConfig` 上保存失败，因此由本仓脚本完成等价转换。

### Diffusion Policy（`src/policy/diffusion/`）

- 结构：`vision.rs` 为 torchvision ResNet18 的 GroupNorm 变体加 SpatialSoftmax，
  `unet.rs` 为 1D 条件 U-Net（FiLM 调制、Conv1d 残差块、时间步嵌入），
  `scheduler.rs` 为 DDPM 调度器。
- 权重：`DiffusionPolicy::import_lerobot` 去除 `diffusion.` 前缀，并映射 ResNet 的
  `Sequential` 编号与 U-Net 的 `down_modules` / `up_modules` 序号；未参与推理的
  BN bias 等留在 `unused`。
- 观测：单相机、2 步历史。策略内部维护历史队列，首个观测重复填满，之后滑动一步；
  会话 reset 与预热结束后清空。
- 推理：epsilon 预测，`squaredcos_cap_v2` beta 表，100 步 DDPM，每步重新采样噪声，
  裁剪范围 1；噪声固定时逐步结果与官方一致。
- 约束：只支持共享 RGB 编码器、`resnet18` + `use_group_norm=true`、
  `DDPM` + `epsilon` + `squaredcos_cap_v2`；`resize_shape` 明确拒绝。
- checkpoint：`lerobot/diffusion_pusht` 是旧布局，需先运行
  `scripts/migrate_diffusion_checkpoint.py` 拆出归一化统计量并移除旧 buffer。

### Cosmos3 Edge（`src/policy/cosmos3/`）

- 结构：`net.rs` 为 MoT 主干，`text.rs` 与 `vision.rs` 为文本塔和视觉塔，
  `vae.rs` 为 Wan2.2 VAE，`sampler.rs` 为视频与动作联合去噪，`runtime.rs` 负责导入。
- 权重：`Cosmos3Runtime::import_lerobot` 读 checkpoint 的 `model.safetensors`；
  主干在 `model.network.mot_backbone.model.` 下，VAE 在 `model.network.vae.` 下，
  按固定前缀重映射。
- 部署：`deployment::load` 调用 `Cosmos3PolicyConfig::import_configured`；输入管线为
  `Step::Cosmos3Canvas` → `Step::Cosmos3Caption` → `Step::Tokenize` → `Step::Device`，
  tokenizer 取自 checkpoint 的 `tokenizer/` 子目录。`examples/cosmos3_edge.toml` 给出模板。
- 数值：分段与官方参照比较，整网生成动作的最大误差为 2e-6 量级。

### 共享基础设施

新策略接入时以下部分可复用，不需要重建：

- `contract::FeatureSpec` 与 `processor` 通用 pipeline（Rename / Batch / Rgb / ResizePad /
  Affine / Linear / Pad / Crop / Newline / Tokenize / Device / Host）。
  ACT 的旧权重归一化缓冲与 SmolVLA 的 processor JSON 在加载时落成同一套步骤。
- `policy::Policy` 只要求 `predict(&self, Batch) -> Batch`，不接触协议类型。
- `inference::PolicyRunner` 负责任务文本长度校验、前后处理、完整输出校验与执行片段截取。

## 接入新策略的前置条件

按顺序判断，任一步不成立就不适合当前架构直接接入：

1. **权重自包含**：checkpoint 目录能独立推理。依赖外部 VLM 的策略需要先解决
   外部权重的本地化与 Burn 侧实现，工作量远大于单个策略。
2. **有稳定的官方 checkpoint 用于逐值验证**：Pneuma 现有策略都做过
   官方模型 reload 或固定噪声比对。没有可比对权重就不要宣称对齐。
3. **前向是纯函数或会话状态可显式表达**：`Batch` 进 `Batch` 出。
   多步观测历史（diffusion / vqbet / multi_task_dit 的 `n_obs_steps`）、
   TD-MPC 的规划状态都需要先决定状态放在 `Policy` 内还是进 `Batch`；
   当前协议能力广播声明 `current_observation_only=true`。
   VQ-BeT 与 Diffusion Policy 已用 `Policy::reset` 加内部观测队列实现，其他多步策略可复用同一模式。
4. **新的处理步骤能进 `Step`**：目前只有表里的十二种。
   Tokenize 依赖本地 tokenizer 资源；VLM 策略的多模态 prompt 模板、
   FAST 离散动作 tokenizer 都还不在其中。

按这个顺序筛选后，实现顺序按 checkpoint 权重大小升序执行，见上节。
自包含且权重最小的三个是 `tdmpc`（22 MB）、`vqbet`（158 MB）、`diffusion`（1.05 GB）。
三者都有观测队列或规划状态：`diffusion` 是 2 步队列，`vqbet` 是 5 步加码本选择，
`tdmpc` 的 MPPI 是循环采样。`vqbet` 与 `diffusion` 已实现；`tdmpc` 的模型代码已移植，
但没有官方 LeRobot 权重，尚未做数值对齐。

外部 VLM 策略的总成本由外部权重决定，且要先完成外部权重的本地化与 Burn 实现。
这是独立的一类工作，不随 checkpoint 大小线性增加。

## 更新本文

上游增加或删除策略时，按 `src/lerobot/policies/*/configuration_*.py` 里的
`register_subclass` 取 `type`，按 `modeling_*.py` 判断是否 `from_pretrained` 外部模型，
然后更新清单与 Pneuma 列。Pneuma 侧以 `policy::PolicyKind` 和 `src/policy/` 子目录为准。

大小用 HF API 重新取，不要抄旧值：

```sh
python3 -I -c "
import json, urllib.request
for i in ['lerobot/smolvla_base', 'lerobot/diffusion_pusht']:
    d = json.load(urllib.request.urlopen(f'https://huggingface.co/api/models/{i}?blobs=true'))
    tot = sum(s['size'] or 0 for s in d['siblings']
              if 'safetensors' in s['rfilename'])
    print(i, f'{tot/1e6:.1f} MB')
"
```
