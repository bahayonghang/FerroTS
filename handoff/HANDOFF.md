# FerroTS 交接：WaveForM 任务（`10-13-waveform`）

快照时间：2026-12-10 UTC。分支 `dev`，基线提交 `f011c24`（与 `origin/dev` 一致）。任务状态 `in_progress`，模型 registry 保持 `preview`。

## 结论

- 已完成：WF-AC1–AC5（开发验收）、WF-AC6 的 ETT 部分（配对 ETT96，32/32）。
- 已有结果但未入库：Weather24 配对正式矩阵已于 2026-12-09 完成并通过 8/8 对齐。证据只在被 Git 忽略的 `runs/` 下，`implement.md`、`task.json` 仍停留在“控制器 running”。**下一步先补记这一结果。**
- 未开始：WF-AC7（水泥 9 次）、WF-AC8（性能记录、模型卡、最终质量门）。
- 当前无后台训练进程，两张 RTX 4090 空闲，无未提交改动。

## 验收进度

| 条款 | 状态 | 依据 |
| --- | --- | --- |
| WF-AC1 来源与参考路线 | 完成 | `research/sources.md` |
| WF-AC2 三协议冻结 | 完成 | `research/protocol.md` |
| WF-AC3 CUDA Haar/图/MixHop 数值与梯度 | 完成 | `implement.md` 步骤 3–4 |
| WF-AC4 形状边界、IDWT 反传 | 完成 | 同上 |
| WF-AC5 短训与独立进程恢复 | 完成 | `research/development-budget.md` |
| WF-AC6 ETT96 + Weather24 | ETT 完成；Weather 结果已出，待记录 | 见下 |
| WF-AC7 水泥 9/9 与 H60 三变量复算 | 未开始 | 需单独审批 |
| WF-AC8 129 条性能记录、模型卡、最终质量门 | 未开始 | 全部通过前保持 `preview` |

## 关键结果（磁盘证据，均在 `runs/`，不入 Git）

**ETT96 配对套件** `runs/waveform-acceptance/20261208-ett-paired-rng-v1/`

- `suite.json` SHA-256 `e7a81f433911d2c525843c651ebd76d195bb87e5c633dadacbd272e710848b3f`。
- 完成于 2026-12-08T10:14:26Z，Rust 与独立 PyTorch 各 48 条，对齐 32/32。
- `ett-comparison.json` SHA-256 `df91d3df6883a60f090d2cb3b67a9af283b85a53860e2cfaf70106a06733b2ed`。
- 累计 20,858.221 GPU 秒，磁盘峰值 2,035,658,752 B。
- 原独立训练套件 `20261207-ett-attempt-001` 的 28/32 结果保留。超界项为 ETTh2/H336 与 ETTm1/H96 的 MSE、MAE，诊断结论是差异来自训练随机输入，不是模型实现。

**Weather24 配对套件** `runs/waveform-acceptance/20261209-weather-paired-rng-v1/`（2026-12-09 本地 07:34 完成）

- `suite.json` SHA-256 `66385023a4887f59698533754b742107e0a939d40f66c6f4931aa2e6461068f0`，协议 `custom-lsf-v1-weather-paired-rng-v1`。
- `weather-final.json`：`completed=true`，24 条运行，`alignment_passed=true`。
- `weather-comparison.json`（SHA-256 `782408fdf96887dee284b5c5f177ea1efd6be7dee7bb7b7e777f3205b8882107`，`ddof=0`）8/8 通过，最大均值差 1.02e-3（H96 MAE，阈值 8.14e-3）。
- 累计 16,883.974 GPU 秒（约 4.69 GPU 小时），磁盘峰值 1,967,960,064 B，均在 100 GPU 小时与 35 GiB 预算内。
- 过程中有两次 GPU 外部进程守卫中断，`recoveries/20261209T101105656284Z/` 保留了原账本与中断 attempt。续跑用同一冻结套件。
- 抽查 H720：Rust 与 Python 单种子差在 1e-8 量级，均值差为零是配对随机输入生效的结果，不是比较器错误。

## 下一步（按顺序）

1. **补记 Weather24 结果**（只改 Trellis 文档，无需 GPU）：
   - `.trellis/tasks/10-13-waveform/implement.md` 的“Weather24 实施”之后追加终态小节。
   - `task.json` 的 `meta.formal_weather_paired` 把 `controller_state` 改为 `completed`，补 `completed_runs=24`、`alignment_checks_passed=8`、`alignment_checks_total=8`、`comparison_sha256`、`gpu_seconds_used`、`disk_peak_bytes`。`notes` 同步更新。
   - `prd.md` 把 WF-AC6 勾选，并说明 ETT 采用配对协议。
   - 做之前先独立复算一次 8 项，与 ETT 的做法一致。
2. **提交水泥 9 次的阶段申请**：`cement-twin-v1`（`configs/engineering/cement-twin.toml`，数据说明见 `docs/datasets/cement-yangquan.md`），H15/30/60 × 种子 2021/2022/2023，18 变量原始单位，108 格分变量均值/标准差。须先做 CUDA 短运行测预算，再按 Weather 阶段申请的格式写 `research/` 文档，**经用户批准后才执行**。WF-AC7 还要求 H60/seed2021 三变量 18,574,560 行独立复算 6 项误差 < 1e-6。
3. **WF-AC8 收尾**：129 条性能记录、节点图/小波各阶段显存与耗时、CLI/模型卡/registry/检查点一致、NOTICE、结果报告，再跑最终 CUDA 质量门并做独立审阅。
4. 父任务 `09-28-ferrots-implementation` 另有 `p4-experiment-platform`、`p5-precision-serving` 处于 planning，各自审批，不并入本任务预算。

## 工具与入口

- 预检与协议：`tools/validation/waveform_preflight.py`
- ETT 配对：`tools/validation/waveform_ett_paired.py`、`waveform_ett_paired_results.py`
- Weather 配对：`tools/validation/waveform_weather_paired.py`、`waveform_weather_paired_results.py`、`waveform_weather_qualification.{py,rs}`、`waveform_weather_resume.py`、`waveform_weather_rng_export.rs`
- 独立 Python 参考：`tools/reference/run_waveform*.py`、`waveform.py`、`waveform_data.py`
- 失败恢复：`tools/validation/waveform_ett_recover.py`、`waveform_weather_resume.py`。只可用于已结算的外部 GPU 中断，并保留原账本。
- 开发证据：`runs/waveform-development/`（含 `20261209-weather-readiness-attempt-001/` 的数据预检与预算）。
- Trellis 记录：`.trellis/tasks/10-13-waveform/{prd,design,implement}.md`、`research/`、`task.json`。

## 规则与注意事项

- 验证以 CUDA 为准，不安排例行 CPU 测试或 CPU 训练（见仓库 `AGENTS.md`）。CUDA 失败要保留原证据。
- 正式运行必须带预算账本（GPU 秒、磁盘）并经用户批准。启动前核验物理 GPU UUID 和计算 PID：GPU 0 `GPU-685c4c16-3a40-a06c-2c83-8321973130b0`，GPU 1 `GPU-d6a853fe-086b-e654-d183-cc1a65aa9c27`。出现预留组外的计算进程时守卫会停止派发。
- 失败一律走新 attempt 路径，不覆盖已提交检查点或收据。
- 所有产物不进入 Git（`runs/` 被忽略）。提交前运行 `bash tools/check_private_data.sh`、`cargo fmt --all --check`，文档改动再跑 `task.py validate`。
- 作者仓库无 LICENSE，不复制其代码，不声称 MIT/Apache。结果不得称为直接重现论文表格（论文 70/20/10 与代码 70/10/20 切分不同）。
- 本交接的 Weather 数字来自对 `runs/` 的只读核查。本次没有重跑 CUDA，也没有重算 Rust 与 Python 的 8 项对齐，只核对了 `weather-comparison.json` 内容并抽查 H720 的收据。
