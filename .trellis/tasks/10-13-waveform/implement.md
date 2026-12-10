# WaveForM 实施计划

状态 `in_progress`。步骤 1–5 已通过开发验收。配对正式 ETT96 已完成，ETT 对齐 32/32。Weather24 已通过 C21 CUDA 资格预检，正式矩阵由同一冻结套件和累计账本续跑。

1. [x] 核对论文、仓库 SHA、许可和实际依赖，确立论文独立参考路线（AC1）。
2. [x] 冻结三协议、种子、split/scaler/列序/尾批及训练日程。23 组窗口数与起点逐一一致，含 Weather 行连续性修正后的复验（AC2）。[协议记录](research/protocol.md)
3. [x] CUDA Haar DWT/IDWT 正逆重建和真实损失反向。独立稠密矩阵夹具通过，覆盖 symmetric 延拓、奇数、非 8 倍数、H1/15/30/60、B1/3，并逐个验证未来时间点的预测系数梯度。证据位于 `runs/waveform-development/haar-attempt-001/test.log`。整模条款由步骤 4 验证。
4. [x] 接入共享图、top-k、膨胀卷积、双向 MixHop、预测头、静态配置和派发。独立 Python 与 Rust 的 5 组 CUDA 夹具使用相同权重、输入、目标，逐层前向最大绝对差 `7.16e-7`，全参数 MSE 梯度最大绝对差 `2.39e-7`。两个引擎均验证选中边的梯度和 tie；静态 registry 为 `preview`（AC3、AC4）。
5. [x] CUDA 开发短训、独立恢复、评价和预测闭环通过，验证状态隔离通过。实测图、小波与端到端成本并形成分阶段预算（AC5 和 AC8 的开发部分）。[开发证据和预算](research/development-budget.md)
6. [ ] ETT 独立 Python48 + Rust48、Weather 独立 Python12 + Rust12，计算 32+8 项同协议对齐检查，保留全部失败证据（AC6）。
7. [ ] 水泥9次、108格报告、H60三变量独立复算（AC7）。
8. [ ] 跑适用最终CUDA质量门并独立审阅，更新NOTICE、模型卡、能力表与结果报告，核对129次与preview边界后提交收尾（AC8）。

## 步骤 1 证据

- 在干净 `dev` 上从 `cf874b4a9225d044c4f05017c25f919f6c629f03` 启动。`task.py validate` 通过，`task.py start` 将任务绑定到当前 Codex 会话。P3 档案和 105 次正式验收的冻结目录保留，`suite.json` 的 SHA-256 与归档记录 `6393878dba08074883fa5f56765ac48f3fab8b882370fa15361aa1c003d0aa08` 一致。P2 的 CPU 对照、CPU 恢复及设备条款继续由 P2 跟踪。
- 启动时 `nvidia-smi` 未列出 CUDA 计算 PID。两张 RTX 4090 的物理 UUID 为 GPU 0 `GPU-685c4c16-3a40-a06c-2c83-8321973130b0` 和 GPU 1 `GPU-d6a853fe-086b-e654-d183-cc1a65aa9c27`，显存占用分别为 544 MiB 和 28 MiB。短训前仍须重新核验。
- 论文、固定 SHA、依赖和入口的静态审计已完成。作者源码路径保留原证据。用户已批准独立 Python 参考替换 60 次作者参考运行，WF-AC1 的来源与执行决定通过。[一手来源与决定](research/sources.md)
- 本增量通过子任务和父任务的 Trellis 上下文验证、`cargo fmt --all --check`、`bash tools/check_private_data.sh` 和 `git diff --check`。CUDA Clippy、CUDA 行为测试和 Python 工具测试对应后续代码增量。

## CUDA 数值证据

- Python 原始夹具、Torch/CUDA 身份和 SHA-256 见 `runs/waveform-development/python-fixture-attempt-002/receipt.json`。5 个夹具含 L96/H15/C7、L97/H15/C7、L95/H30/C18、L98/H60/C21 和 L1/H1/C1，每组比较 322 个参数张量梯度。C18/C21 的 47/85 条丢弃正边的梯度为零。
- Rust 初始两次整模比对在卷积权重梯度上失败。最小 CUDA probe 复现 Candle 0.11 原生卷积在权重 VJP 中将转置非连续核当成连续数据，dilation 1/2 的权重梯度最大误差为 12.9033/9.6904。用显式膨胀取样和可导矩阵乘法保留卷积数学语义后，probe 的梯度差降至 `9.54e-7` 内。完整夹具和选中边数值重验通过。记录见 `runs/waveform-development/{conv-probe-attempt-001,rust-fixture-attempt-001,rust-fixture-attempt-002,rust-fixture-attempt-004}/`。

## 验证与产物

验证沿用 P3 的 Linux CUDA 环境。最终开发构建已通过 fmt、CUDA Clippy、CUDA workspace 137 项、Python 工具 152 项、任务上下文验证、私有数据检查和 diff 检查。预检与独立参考入口为 `tools/validation/waveform_preflight.py` 和 `tools/reference/run_waveform.py`，整模夹具使用 `ferrots-nn` 的 `waveform_verify` CUDA example。

开发产物位于 `runs/waveform-development/`。正式结果在 `runs/waveform-acceptance/<suite-id>/`，完成后出具对应阶段报告。失败采用新 attempt 路径，保留已提交检查点和累计资源记录。当前任务继续 `in_progress`。

## ETT 正式阶段

- 用户已批准冻结和执行 ETT96，上限为累计 190 GPU 小时及增量磁盘 30 GiB，包含质量探针、失败和评价命令。Weather24、水泥9及后续任务待各自审批。
- 正式 suite `runs/waveform-acceptance/20261207-ett-attempt-001/` 的初始冻结摘要为 `0c9553d8bff7281529d59f16b85cbae672858bf2cd3eda57fbab54cfbeacf1cd`。16 组 ETT 数据、scaler、切分和窗口预检依次通过，独立 Python 和 Rust 各 48 个训练单元。入口为 `tools/validation/waveform_ett.py`。Python 工具测试 166 项通过。
- 控制器于 `2026-12-07T08:31:04Z` 启动。实时进展见 `controller.log`、`entries/` 和 `budget.json`，正式身份见 `suite.json`、`preflight.json`。ETT 完成后复核 96 项身份和输出并计算 32 项同协议对齐；以 `ett-final.json` 和 `ett-comparison.json` 为准。
- `2026-12-07T08:34:42Z` 首次核验通过的两条收据为 ETTh1/H96、seed 2021 的 Rust 和独立 Python。两次测试各覆盖 2,785 个窗口和 1,871,520 个元素。快照时已发布 2/96，累计约 0.121 GPU 小时，磁盘峰值约 0.296 GiB，控制器继续派发。

### 正式 ETT 终态

原冻结套件于 `2026-12-08T03:49:09Z` 完成 ETT96，Rust、独立 Python 各 48 条。独立复核重新验证全部运行身份、覆盖、收据、账本归属和产物摘要，并逐字段重算 `ett-comparison.json`。原双侧门通过 28/32 项，超界项仍为 ETTh2/H336 和 ETTm1/H96 的 MSE、MAE，数值见下表。`ett-final.json` 记录 `completed=true`、`alignment_passed=false`。账本共 164 条命令，162 条成功、2 条中断。累计 21,525.141556 GPU 秒（5.979206 GPU 小时），含中断的 428.661098 秒，磁盘峰值 1,185,120,256 B（1.103729 GiB）。两个中断 attempt 及其恢复后的成功 attempt 均保留。Weather24 和水泥9 保持前置门约束，WF-AC6–AC8 仍未完成，模型保持 `preview`。

### 2026-12-08 UTC 同套件续跑与部分对齐

原控制器在 `2026-12-07T09:29:30Z` 发现 GPU0 上出现预留组外的 CUDA PID `1945136`，按预算守卫停止两条在途命令。退出码均为 `-15`。两边 ETTm1/H192、seed 2021 各留存 3 轮检查点。暂停时 54/96 条收据、6,974.932 秒（1.9375 GPU 小时）累计消耗、791,240,704 B 历史磁盘峰值均已重新核对。两卡空闲后，在 `2026-12-08T01:46:28Z` 归档原账本并重开同一预算，恢复记录位于 `recoveries/20261208T014628446108Z/`。`tools/validation/waveform_ett_recover.py` 仅从已经结算且原额度有余量的外部 GPU 中断恢复。当前冻结验收器使用独立完整训练记录，两个中断单元重新生成 attempt，保留原始检查点、日志与累计消耗。54 条已验收结果不重跑。

截至 `2026-12-08T01:52:34Z`，首个重跑单元 Python ETTm1/H192、seed 2021 已通过收据核验。累计通过 55/96 条，消耗 7,700.981 秒（2.1392 GPU 小时），磁盘峰值 808,128,512 B。复核快照 `recoveries/20261208T014628446108Z/partial-comparison.json` 记录 55 条收据的摘要及当时齐全的 18 项对齐计算。恢复相关的三项离线测试通过，Python 工具共 169 项通过，Trellis 上下文和私有数据检查也通过。

这 55 条包含 9 组完整三种子对照。按正式公式复核，14/18 项在界内，以下四项超界。

| 组合 | 指标 | Python 均值 | Rust 均值 | 差值 | 上限 |
| --- | --- | ---: | ---: | ---: | ---: |
| ETTh2/H336 | MSE | 1.625304743 | 1.259257478 | 0.366047264 | 0.273414469 |
| ETTh2/H336 | MAE | 0.920543718 | 0.807444366 | 0.113099351 | 0.085545897 |
| ETTm1/H96 | MSE | 0.481697372 | 0.451552449 | 0.030144922 | 0.011493767 |
| ETTm1/H96 | MAE | 0.474253955 | 0.449441536 | 0.024812419 | 0.009485079 |

用户已同意继续 WaveForM 后续内容。当前套件继续补齐 ETT96 以保留完整诊断依据。已发布的超界结果按原门槛保留。Weather24 和水泥9 的启动仍依赖前置对齐门。续跑日志为 `controller-recovery-001.log`，与原 `controller.log` 分开保存。

### 对齐阻断的 CUDA 诊断

ETTm1/H96、seed 2021 使用正式训练集的三个明确批次，每批 32 个窗口、21,504 个监督元素。共享相同 FP32 初始权重及窗口张量，Rust 使用生产 `masked_mse`、梯度累积器与 StatefulAdam，另加均值直接反向作为控制。逐步核对四个频带与共享图、预测、损失、322 个参数梯度、Adam 两组矩和更新后权重。关闭 dropout 的三步预测最大绝对差 `1.64e-7`，共享 Rust 公开算子生成的逐位 dropout 掩码后为 `2.38e-7`。两组梯度最大差分别为 `1.73e-8`、`1.49e-8`，一阶矩为 `2.45e-9`、`1.87e-9`，二阶矩均小于 `2.73e-12`，更新后权重为 `1.44e-6`、`2.63e-6`。前向和梯度沿用夹具容差，优化器状态和权重使用诊断容差 `atol=1e-5, rtol=1e-4`。所有已配对张量在对应容差内。

保持同一 PyTorch 模型和首批输入，只切换生产 dropout 掩码，首步预测最大差 `0.7263`，损失差 `0.00547`。保持 PyTorch 模型与 dropout 流，仅切换训练批序，首步损失差 `0.04037`。Rust 与 Python 的前三个原生批次逐批无共同窗口起点。两端原生初始化的 322 个张量最大差 `2.98e-8`。这些控制把首步差异定位到训练随机输入，并复核了生产损失反向的浮点顺序影响。三步探针尚不能量化各因素对三种子正式指标的贡献。

对 ETTm1/H96 和 ETTh2/H336 的 seed 2021，逐一取 Rust 与 Python 共四份正式最佳权重，分别用两端在匹配的完整测试窗口上交叉推理。ETTm1 覆盖 11,425 个窗口、7,677,600 个元素，ETTh2 覆盖 2,545 个窗口、5,985,840 个元素。相同权重跨实现的 MSE/MAE 最大绝对差 `1.22e-9`；各自正式指标回放最大差 `6.1e-13`。两组跨权重的效果差随权重重现，当前证据支持继续从训练轨迹排查。

三步探针和检查点交叉评估位于 `runs/waveform-development/ett-alignment-probe-attempt-001/` 和 `runs/waveform-development/ett-checkpoint-cross-eval-attempt-002/`。各自 `receipt.json` 绑定正式套件摘要、独立探针源码、二进制、物理 GPU UUID、输入、产物以及实测资源。两次 CUDA 分别为 5.45 秒和 45.37 秒，采样显存峰值约 1,702 MiB 和 548 MiB。正式套件及原阈值保留，生产实现无需为这两项诊断变更。

本轮 `cargo fmt --all --check`、CUDA Clippy、CUDA workspace 137 项、Python 工具 169 项、父子任务上下文验证、私有数据检查和 `git diff --check` 均通过。CUDA 与 Python 验证日志位于 `ett-alignment-probe-attempt-001/`。

### Seed 2021 配对训练诊断

用户批准 ETTm1/H96 与 ETTh2/H336 的两个 seed 2021 Python 训练诊断，分别最多 5、4 个 epoch，累计上限 900 GPU 秒、2 GiB。诊断共享原冻结 Rust 初始化、逐轮窗口序和逐位 dropout mask，沿用正式训练超参数、严格最佳轮选择和测试一次规则。身份、覆盖、数值或预算异常触发停止。证据保存在 `runs/waveform-development/ett-rng-replay-attempt-001/`，GPU 与磁盘由独立的 `budget.json` 结算，历史 ETT 正式套件不写入。

启动前从生产 Rust 算子导出 9 轮完整排列与掩码。两组冻结 `post_init`、4 个保存的轮边界排列摘要与 forward 游标全部匹配。首轮摘要由独立 MT19937 重建复核。ETTm1 的 322 个初始张量和前 12 张掩码与此前 CUDA 夹具逐值相同；ETTh2 的前三个同形状批次掩码也匹配这 64,512 位。`suite.json` 记录导出器、诊断源码、数据和正式收据摘要。回放检查点用于验证权重、Adam 和训练历史，实际随机输入由排列和掩码摘要及 forward 游标保存。

两条运行均因原 patience3 结束，各完成 5 轮与 4 轮，最佳轮与原 Rust 一致，分别为第 2、1 轮。共 6,403 次更新、9 轮完整训练和两次独立测试。跨两组逐轮验证 MSE 最大绝对差为 `4.89e-7`。四组同轮最佳或末轮检查点中，权重、Adam 一阶矩、二阶矩最大绝对差分别为 `5.05e-6`、`6.62e-8`、`2.10e-9`。证据见诊断目录的 `comparison.json` 和 `checkpoint-comparison.json`。

| 组合 | 指标 | 原独立 Python 与 Rust 的绝对差 | 回放 Python 与 Rust 的绝对差 |
| --- | --- | ---: | ---: |
| ETTm1/H96 | MSE | 0.0206251658 | 3.6448e-8 |
| ETTm1/H96 | MAE | 0.0171622036 | 2.1051e-8 |
| ETTh2/H336 | MSE | 0.6209150457 | 7.8413e-9 |
| ETTh2/H336 | MAE | 0.1966569023 | 5.1356e-9 |

累计 198.460 GPU 秒，磁盘峰值 233,349,120 B，GPU 1 采样显存峰值 1,138 MiB。预检的历史 profile 键读取失败发生在 CUDA 派发前，保留 `controller-preflight-001.log`，修正后两条 CUDA 命令均一次成功。正式套件摘要和原 28/32 结果保留。联合匹配批序、dropout 和初始化足以复现这两条 Rust 训练轨迹，单项贡献及其他种子的结论尚待核验。`cargo fmt --all --check`、Rust 导出器格式检查、Python 工具 169 项、私有数据检查和 diff 检查均通过。

### Seed 2022、2023 配对训练诊断

用户批准两组各补 seed 2022、2023，共四条配对 Python 训练诊断。上限依原 Rust 停止轮，ETTm1 分别 7、5 轮，ETTh2 分别 4、4 轮。预算累计 900 GPU 秒、2 GiB。预检复验了四组各自的 Rust/Python 正式收据、4 个由冻结 MT19937 状态独立重建的首轮排列摘要、8 个保存的 Rust 轮边界摘要及 forward 游标，以及 20 轮完整排列和掩码字节数。运行目录 `runs/waveform-development/ett-rng-replay-attempt-002/`。两组的 seed 2022 原 Python 停止轮与 Rust 不同，比较保留所有配对轮，原 Python 无覆盖的轮次留空。正式结果与诊断独立保存。

四条运行均以 patience3 停止，依次完成 7、5、4、4 轮及 14,956 次更新，最佳轮均与原 Rust 一致，每条仅测试一次。两批诊断合计六个种子实例中，逐轮验证 MSE 最大绝对差为 `4.89e-7`，单种子测试 MSE 最大差为 `6.83e-7`。本轮八组同轮检查点中，权重、Adam 一阶矩和二阶矩最大绝对差分别为 `5.94e-6`、`8.95e-8`、`2.22e-9`。

| 三种子对照 | 指标 | 原绝对差 | 配对绝对差 | 原冻结阈值 | 配对参考按原公式重算阈值 |
| --- | --- | ---: | ---: | ---: | ---: |
| ETTh2/H336 | MSE | 0.3660472645 | 3.6328e-7 | 0.2734144688 | 0.4416391311 |
| ETTh2/H336 | MAE | 0.1130993511 | 8.4206e-8 | 0.0855458969 | 0.1224438802 |
| ETTm1/H96 | MSE | 0.0301449223 | 4.3770e-9 | 0.0114937671 | 0.0157360105 |
| ETTm1/H96 | MAE | 0.0248124185 | 4.1995e-9 | 0.0094850791 | 0.0170212235 |

诊断的四项均低于原冻结数值和配对参考重算阈值。正式结果仍为原独立训练的 28/32，原冻结文件与四项失败保持供审计。四条 CUDA 命令均成功，累计 462.179 GPU 秒，磁盘峰值 285,655,040 B，整卡采样显存峰值 1,729 MiB。收尾汇总因 seed 2021 报告的路径类型错误退出，`finalize.py` 离线复核四条完成收据及原账本并重新发布 `comparison.json`、`three-seed-comparison.json`，保留原控制器错误和账本状态。未产生额外 CUDA 运行。`cargo fmt --all --check`、导出器格式检查、Python 工具 169 项、Trellis 上下文验证、私有数据检查和 Git 差异检查通过。

下一项申请为修订正式 ETT 对齐协议，将共享初始权重、逐轮窗口排列和逐位 dropout 掩码作为输入，让现有 Rust 与独立 PyTorch 实现保留各自的模型和优化器实现。按新身份完成 16 组预检并冻结新的 ETT96，原套件继续保留。正式执行拟沿用 30 GiB 磁盘上限，申请 15 GPU 小时。以原 Rust 4.44 GPU 小时、按对应 Rust 停止轮重估的 Python 1.58 GPU 小时及配对实测估算，预计约 6.0 GPU 小时。若 48 条 Python 训练均保留 100 轮，已知编解码格式的随机输入约 8.71 GiB，按历史单轮峰值估计的 Python 检查点约 10.55 GiB。新正式比较沿用原公式 `max(2σ, 0.02 × |μ|)` 与 `ddof=0`。Weather24、水泥9、P4 和 P5 仍按既有门与各自审批推进。

### 配对正式 ETT96

用户批准冻结并执行新的 ETT96，上限 15 GPU 小时、30 GiB。新协议见 [配对随机输入协议](research/paired-protocol.md)。套件目录 `runs/waveform-acceptance/20261208-ett-paired-rng-v1/`，`suite.json` SHA-256 为 `e7a81f433911d2c525843c651ebd76d195bb87e5c633dadacbd272e710848b3f`。生产 Rust 二进制与原正式运行的审计构建一致。独立 Python 使用新配对入口。两个实现的新训练各占 48 条。验证原 96 条完整收据，并在新套件记录原套件和最终报告摘要，原 28/32 基线保留。

16 组切分、窗口、列序和 scaler 预检、两张物理卡的 CUDA doctor、48 份 RNG 计划均通过。每份计划包含初始权重、post-init、100 轮排列摘要和首轮掩码摘要。独立复核用 NumPy MT19937 与 PyTorch CPU `randperm` 重建了全部 4,800 个排列摘要，逐项一致。其余掩码按每端实际训练轮由冻结导出器派生，逐轮保留输入字节和收据。两端分别按自己的验证损失决定停止和最佳轮。预算账本含 48 条 CPU 导出、16 条 CPU 数据预检及两条 CUDA doctor。预检累计 5.306 GPU 秒，磁盘峰值 593,580,032 B。源码、构建日志和 CUDA 链接身份见 `runs/waveform-development/paired-freeze-build-attempt-001/build.json`。

常驻控制器见新套件 `controller-start.json` 和 `controller.log`。累计资源见 `budget.json`，通过逐运行验证后发布 `entries/`，96 条齐备后计算独立的 `ett-comparison.json` 和 `ett-final.json`。本轮 Python 工具 180 项、Rust 导出器 CUDA Clippy、格式、父子 Trellis 校验、私有数据和 Git 差异检查已通过。正式对齐和后续阶段继续按已批准门执行。

截至 `2026-12-08T07:21:16Z`，新套件已验收前 2/96 条，即 ETTh1/H96、seed 2021 的新 Rust 与配对 Python。两端均运行 6 轮并选择第 3 轮，各测试 2,785 个窗口、1,871,520 个元素。测试 MSE 和 MAE 的绝对差分别为 `1.4017e-8`、`1.8170e-10`。快照的累计消耗为 337.135 GPU 秒，磁盘峰值 625,881,088 B。两张卡继续派发 seed 2022 的训练，32 项新正式对齐待完整矩阵。

### 配对 ETT96 完成与 Weather 准备

配对正式 ETT96 于 `2026-12-08T10:14:26Z` 完成。96 条均为新套件内运行，Rust 和独立 PyTorch 各 48 条。重新核验全部收据及引用产物，并从原始结果独立复算 32 项。配对阈值与原冻结数值阈值均为 **32/32**。`ett-comparison.json` SHA-256 为 `df91d3df6883a60f090d2cb3b67a9af283b85a53860e2cfaf70106a06733b2ed`。原 ETT96 的 28/32 结果及引用证据完整复核，P3 冻结套件仍匹配归档摘要。

48 对训练的停止轮、最佳轮均一致，两端各 250 轮，均由 patience 3 结束。最大三种子均值差为 ETTm2/H336 的 MSE 0.0084434320、MAE 0.0046600908。该组 seed 2023 的单种子差为 MSE 0.0253401889、MAE 0.0139853888。矩阵结论依据预定的三种子门槛，保留单种子差异供审计。210 条命令全部成功，其中 146 条使用 GPU。累计 20,858.221 GPU 秒（5.79395 GPU 小时），磁盘峰值 2,035,658,752 B（1.89585 GiB）。终态证据见套件的 `ett-final.json`、`ett-comparison.json` 和 `budget.json`。

WF-AC6 的 ETT 部分通过。Weather 四个 H 的本地数据预检完成，证据位于 `runs/waveform-development/20261209-weather-readiness-attempt-001/`。已按 C21 配对随机输入重算预算，申请 Weather24 的适配、CUDA 资格预检、正式冻结和运行，上限为 100 GPU 小时、35 GiB。WF-AC6 的 Weather 部分、WF-AC7、WF-AC8 继续开放，模型保持 `preview`。[Weather24 正式阶段申请](research/weather-stage-request.md)

### Weather24 实施

用户批准 C21 配对协议、CUDA 资格预检、正式冻结与 24 条运行，上限 100 GPU 小时、35 GiB，磁盘停派线 29.75 GiB。Weather 使用新的独立 Python 入口、Rust RNG 导出器和结果验证器，保留原生与配对 ETT 的冻结输入。两个先前 ETT 套件已复验。CUDA 资格使用 Weather/H96 的 B24 尾批以及 H336 的 B8 尾批，核对实际四频带掩码、选边和真实 MSE 梯度。

`runs/waveform-acceptance/20261209-weather-paired-rng-v1/` 的首次冻结在 `2026-12-09T09:54:12Z` 触发物理 GPU 守卫，记录 GPU0 外部计算 PID `1691667`。预算账本中命令为 0、GPU 消耗为 0，正式套件及 CUDA 资格收据均尚未生成。首次冻结异常见 `runs/waveform-development/weather-paired-build-attempt-001/freeze.log`，保留已复制的构建和配置。两张卡都有外部计算进程。常驻控制器 PID `1702222` 在 `controller.log` 记录等待，核实两卡空闲后归档原停机账本并恢复同一预算。Weather 正式任务以本地数据预检和 CUDA 资格均通过为进入条件。

离线 Python 工具测试 194 项通过，覆盖待启动账本的恢复和拒绝条件。C21 导出器和资格探针均已通过 CUDA Clippy 和编译。最初资格探针因 `safetensors` 写入的映射类型不符而编译失败，改为兼容映射后重建成功。首次失败与通过的构建收据位于 `runs/waveform-development/weather-paired-build-attempt-001/`。等卡期间用 NumPy MT19937 和独立 CPU PyTorch `randperm` 复算了 12 个 C21 组合的全部 1,200 个排列摘要，全部一致，首轮掩码字节数与 B24/B8 尾批核验通过，见尝试目录的 `offline-rng-audit.json`。

常驻控制器于 `2026-12-09T10:03:52Z` 核实两卡空闲并恢复首次停机账本。12 份计划和四组数据预检完成。H96/B24 和 H336/B8 的 GPU 资格均通过，两条各比较 322 个生产参数梯度、输入梯度及实际共享掩码。Rust 选边局部 VJP 对 85 条裁剪正边的梯度均为零，125 条选中正边均有梯度。冻结套件 `suite.json` SHA-256 为 `66385023a4887f59698533754b742107e0a939d40f66c6f4931aa2e6461068f0`。

本地 `05:05:12` 的守卫记录来自 GPU0 当时出现的 CUDA 计算 PID `1729327`。同一时段已登记的 Rust/Python 计算 PID 分别为 `1727770`、`1727836`，两条 Weather 进程组均以 `-15` 退出，未写出完整 epoch 的检查点。此后 `05:09:44` 的 `nvidia-smi --query-compute-apps` 无输出，两卡利用率均为 0%，与本地 `05:09:06` 的截图一致，图形进程和其显存不参与守卫判断。累计停止账本经逐命令复算为 56.069 GPU 秒。原停止和两条中断 attempt 保留于 `recoveries/20261209T101105656284Z/` 的账本及原 `attempts/`。

本地 `05:11:05` 从同一冻结套件续跑，两条未验收的 Weather/H96、seed 2021 各用新 attempt，沿用同一计费上限。控制器 PID `1750485`，日志 `controller-resume-001.log`。本地 `05:12:33` 核实两张卡的计算进程均属于这两条正式训练，Python 已完成一整轮训练和验证，训练覆盖 36,696 个窗口且尾批 B24。快照累计消耗 228.490 GPU 秒。Weather 的 24 条收据和 8 项对齐仍待完成。
