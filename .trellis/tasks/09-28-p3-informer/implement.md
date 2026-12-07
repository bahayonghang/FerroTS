# Informer 实施计划

状态 in_progress。用户已于 2026-10-13 授权按顺序实施；开发门已通过，正式矩阵预算已于 2026-10-13 获用户批准。证据见 research/implementation-evidence.md。

1. [x] 冻结TSLib来源/许可、官方profile、fixture manifest、AC、CUDA预算和磁盘估算。
2. [x] 实现PrefixSum、采样score、top-query、ReplaceRows及蒸馏算子；CUDA前后向夹具、边界、scan峰值和shape门通过（AC1–AC3）。
3. [x] 接入配置/静态派发、embedding、encoder/decoder、历史尾部+未来零值；全参数真实损失梯度与标签隔离检查（AC1、AC6）。
4. [x] 命名BatchNorm buffer及采样身份贯穿snapshot、manifest、save/load、resume、freeze、预测，检查损坏buffer和验证隔离（AC4、AC5）。
5. [x] CUDA独立进程连续/恢复训练比对，开启dropout/BN/采样，覆盖B=1、尾批及CLI预测（AC4–AC6）。
6. [x] 跑L96/192/384/768/1536复杂度门、CUDA短训练及阶段性能；通过后冻结suite并审批正式矩阵预算（AC2、AC3、AC9）。
7. [x] 官方ETT48+RustETT48，校验身份/退出/全窗口，计算32项D4；失败保留证据，不改门槛（AC7）。
8. [x] 水泥9次，108格分变量报告；H60/seed2021三变量18,574,560行独立复算6项（AC8）。
9. [ ] 最终质量与独立证据审阅，更新模型卡/registry/报告，核对105次及未执行项，提交并按真实状态收尾（AC9、AC10）。

## 验证与产物

使用docs/environment.md固定Linux Rust/CUDA环境与target/linux-cuda。

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets --features cuda --locked -- -D warnings
cargo test --workspace --features cuda --locked
uv run --frozen --project tools/reference python -m unittest discover -s tools/validation/tests -p 'test_*.py'
bash tools/check_private_data.sh
git diff --check
```

每个增量先跑相关CUDA行为测试，最终跑适用质量门。CUDA workspace含既有CPU数值用例，不额外安排CPU-only套件或CPU训练。P3专用fixture/runner在步骤1定义CLI/manifest后实现，不虚构已存在命令。

正式产物在runs/p3-acceptance/<suite-id>/，报告为docs/results/p3-informer-{ett,cement,performance}.md。逐增量提交，失败仅回退局部修改，不覆盖旧suite。CPU约三epoch仅限CUDA失败后必要诊断。

## 当前执行边界

### 2026-12-07 UTC 正式 CUDA 验收完成，等待本地提交确认

H60 seed 2022 在 GPU1 从第 27,987 步续跑，最终完成 4 轮、37,316 步，验证选中第 1 轮并完成全部 103,192 个测试窗口。正式套件覆盖 ETT 96/96、D4 32/32、水泥 9/9 和 105 条性能记录。108 格水泥原单位聚合通过独立复核，且 Informer 的误差均值在 108 格均高于历史 iTransformer。H60 seed 2021 对 18,574,560 行双重复算，正式门六项最大误差 1.08e-12，额外独立实现最大误差 1.42e-14。Rust CUDA 132 项和 Python 149 项通过。

独立终审通过。结果表和模型卡已同步，冻结 CLI 与 registry 均显示 `preview`。水泥阶段实际使用 36.779 GPU 小时，阶段增量磁盘峰值约 4.64 GiB。第 9 步待 Trellis 3.4 的本地提交确认，任务仍为 `in_progress`。见 [实施证据](research/implementation-evidence.md)。

### 2026-12-06 UTC 水泥 8/9，等待 H60 最后一项续跑

H60 seed 2021 和 2023 新增两条已验收结果，水泥正式进度 8/9。仅余 seed 2022，保留 GPU1 第 3 轮末的 `last`、27,987 次优化更新和三行实测性能记录。第一次自动重试实际触发，第二次启动前在 GPU0 再遇外部 CUDA 进程。预算检查当时记录了缺少异常类型前缀的原因，旧监督入口拒绝继续。

监督入口已支持这类未派发训练命令的停止。先验证执行器与账本一致，再归档原记录，仅补齐停止原因的类型前缀。原阶段累计 35.502 GPU 小时，磁盘实测峰值约 4.06 GiB。149 项离线验证通过。后台监督已启动，两卡仍受其他进程占用，待连续采样空闲满 60 秒后调用原续跑控制器。ETT 仍为 96/96、D4 32/32。正式导出复算和最终质量门待水泥矩阵完成，Informer 保持 `preview`。见 [实施证据](research/implementation-evidence.md)。

### 2026-12-06 UTC 水泥已验收 6/9，启用空闲等待和自动续跑

H15 和 H30 的各三个种子均已验收，剩 H60 三项。02:37 UTC，GPU0 上出现预算账本外的 CUDA 进程，监督器停止了 H60 seed 2021 和 seed 2022。两条进程均以 `-15` 结算。seed 2021 保存到第 3 轮末、27,987 次优化更新。seed 2022 首轮尚未提交，seed 2023 尚未开始。

新增项目内监督入口。两卡连续采样空闲满 60 秒才调用冻结续跑控制器。随后只对新核验的外部 GPU 停止自动重试，最多三次，连续两次没有提交进展时退出。仍按批准的 GPU 与磁盘限额累计记账。主机继续使用共享 GPU 模式。见 [实施证据](research/implementation-evidence.md)。

02:58 UTC 已核对实机续跑。H60 seed 2021 在 GPU0 从 27,987 步恢复，seed 2022 在 GPU1 启动新 attempt。阶段累计约 28.87 GPU 小时，磁盘峰值约 3.16 GiB。实机证据覆盖空闲等待和检查点恢复，自动重试条件和上限已通过离线测试。Informer 仍为 `preview`。

### 2026-12-05 UTC 水泥仍为 1/9，双卡再次续跑

上一轮于 04 日 07:01 UTC 因 GPU0 出现账本外计算进程停止。两条在途 H15 作业均在下一次轮末提交之前停止，所以 seed 2022 保留第 2 轮末和 18,740 次优化更新，seed 2023 仍无可恢复的检查点。已验收的 seed 2021 原收据复核通过并继续计入矩阵。

05 日 16:27 UTC 确认 seed 2022 已在 GPU1 加载原检查点，seed 2023 已在 GPU0 启动新 attempt。沿用原批准额度和累计账本，阶段已耗 8.539 GPU 小时，磁盘峰值约 1.20 GiB。ETT 仍为 96/96、D4 32/32，Informer 保持 `preview`。见 [实施证据](research/implementation-evidence.md)。

### 2026-12-04 UTC 水泥已验收首项，再次恢复 H15

H15 seed 2021 正常完成 7 轮、65,590 次优化更新，按验证损失选中第 4 轮。103,417 个测试窗口的收据已与阶段账本逐条复核，水泥正式进度为 1/9。02:55 UTC，GPU0 出现另一个账本外计算进程，监督器停止了在途的 seed 2022 和 2023，均以 `-15` 结算。

双卡空闲后使用已有续跑入口重新打开同一账本。06:38 UTC 已查到 seed 2022 在 GPU1 从第 2 轮末、18,740 次优化更新恢复的原生收据，seed 2023 在 GPU0 执行新 attempt。seed 2023 的原 attempt 在提交首轮前中断。已验收的 seed 2021 原收据继续计入矩阵，阶段累计 7.744 GPU 小时，磁盘峰值约 1.05 GiB。当前 ETT 仍为 96/96、D4 32/32，Informer 保持 `preview`。见 [实施证据](research/implementation-evidence.md)。

### 2026-12-04 UTC 水泥外部 GPU 中断后的同套件续跑

03 日 09:39 UTC，GPU1 出现阶段账本外的计算进程，原预算监督器停止了两条 H15 作业，均以 `-15` 结算。两条原 run 的 `last` 和性能记录完整。04 日 01:04 UTC 已核对两条真实 CUDA 续跑收据。seed 2021 在 GPU0 从第 4 轮末、优化器第 37,480 步恢复，seed 2022 在 GPU1 从第 1 轮末、第 9,370 步恢复。正式水泥仍为 0/9。阶段累计实耗 4.018 GPU 小时，已测磁盘峰值 641,449,984 字节。

水泥续跑入口沿用原放行收据、配置、物理设备及累计额度，以原生 Rust `resume` 恢复已提交轮次。继续执行命令如下。见 [实施证据](research/implementation-evidence.md)。

```bash
bash tools/validation/p3_cement_continue.sh runs/p3-acceptance/20261201-current-source-linux-cuda-attempt-003
```

141 项离线验证通过。当前实机验证覆盖外部 GPU 停止后的恢复，硬断电续接有离线回归覆盖。当前 ETT 独立复核仍为 96/96、D4 32/32。水泥正式指标、导出复算和最终质量门待完成，Informer 保持 `preview`。

### 2026-12-03 ETT 完成独立复核，水泥正式矩阵启动

当前冻结套件正式 ETT 96/96、D4 32/32。独立复核对 96 条收据、两条 Rust 续跑血缘和 48 组官方全窗口 FP32 数组完成重验。两条 Rust ETTm2/H192 续跑均在第 4 轮、优化器第 4288 步正常完成。ETTh2/H96 的两项比较均通过，其中 MAE 的阈值余量为全套最小的 0.01660948。三次 ETT 尝试实耗 28.013 GPU 小时，当前套件磁盘实测峰值 25.802 GiB。

独立复核满足已有水泥条件批准。阶段沿用原套件身份和 H15/H30/H60 × seed 2021/2022/2023，按 135 GPU 小时、15 GiB 的已批准增量上限执行，磁盘提前停止值为 10 GiB。07:40 UTC 已核对首批 H15 的 seed 2021、2022 分别在物理 GPU0、GPU1 运行。水泥训练沿用 Rust 轮末检查点，水泥阶段账本的断电续接仍待接入。完整水泥结果、正式导出复算和最终质量门仍待完成。Informer 仍为 `preview`。见 [实施证据](research/implementation-evidence.md)。

### 2026-12-02 断电后恢复训练检查点

现有正式 ETT 套件继续复用 82/96 条已验收结果。ETTm2/H192 两条 Rust 训练已在原物理卡上进入续跑，seed 2021 从已提交的第 3 轮末和优化器第 3216 步继续，seed 2023 从第 1 轮末和第 1072 步继续。首次加载因两卡重启前后的 CUDA 可见显存容量各变化 9 MiB 被拒绝，失败收据已归档。重试使用经哈希校验的检查点副本，仅更新实测容量及其校验记录，原训练状态和原检查点保持完整。

下次重启后在仓库根目录执行同一条命令。执行器复核已验收结果，接续最近完成提交的状态，并保留原套件、设备绑定、计费基线及累计预算。断电时尚未提交的一轮从上一次检查点重做。

```bash
bash tools/validation/p3_ett_continue.sh runs/p3-acceptance/20261201-current-source-linux-cuda-attempt-003
```

剩余官方 ETT 任务使用新入口，在每个轮末保存模型、优化器、随机状态、早停状态和最佳权重。旧官方运行只留最佳权重，缺少精确续跑所需状态。新官方保存和恢复逻辑已通过离线测试，真实 CUDA 中断恢复仍待验证。完整 ETT D4、独立复核及其后的水泥门仍待完成。见 [实施证据](research/implementation-evidence.md)。

### 2026-12-02 主机关机后的 ETT 同套件续跑

执行器在 82/96 条已验收后收到 SIGTERM，约 5 秒后有主机关机记录。两条 ETTm2/H192 Rust 在途任务均以 `-15` 结算，产物与失败收据保留。82 条已验收结果重新核验通过。恢复控制器保留同一冻结套件、原批准额度和累计账本，仅在两张物理卡空闲时归档旧终态并重新开放账本。随后用新 run ID 执行缺失的 14 条。

98 项离线测试通过。续跑启动器已经在后台等两卡空闲，当前仍有外部进程。执行器退出后会重新预检所有收据与 D4。水泥门继续等待正式 D4 32/32 和独立审核。见 [实施证据](research/implementation-evidence.md)。

### 2026-12-02 ETTm2/H96 与终态预检

正式 ETT 已复核 80/96 条，41 条官方 MSE/MAE 从保存数组按 FP32 精确复现。13 个已齐组合的 26 项比较均在原阈值内，包括 ETTm2/H96。剩余 16 条位于 ETTm2/H192/H336/H720。CPU 预检已附加在现有执行器上，退出后自动核验完整矩阵、账本和 D4，供独立审核。水泥仍等待当前套件正式 D4 32/32。见 [实施证据](research/implementation-evidence.md)。

### 2026-12-02 正式 ETT 中途复核

截至 01:54:53 UTC，逐条复核 78/96，官方 40 条预测数组按固定 FP32 归约重算的 MSE 和 MAE 与收据完全一致。12 个已齐组合的 24 项比较均在原 D4 阈值内，覆盖旧套件失败的 ETTh2/H96 和守护组合 ETTh1/H720。剩余 18 条均属 ETTm2。

截至 01:55:55 UTC，双卡继续执行，前三轮累计 19.002 GPU 小时，已测磁盘峰值合计 20.521 GiB。水泥阶段等待 96 条及正式 D4 32/32 独立复核。见 [实施证据](research/implementation-evidence.md)。

### 2026-12-01 水泥阶段执行器准备

新增独立的 `tools/validation/p3_cement_acceptance.py` 和配套预算控制。原 ETT 执行器继续双卡运行，16:56:10 UTC 已复核 8/96 条，D4 待完整矩阵。水泥入口先复核 ETT 原始门和 96 条收据，独立重算 32 项 D4，并绑定独立审核记录与已获条件批准。通过后按原冻结身份执行水泥 9 次、H60/2021 三变量导出、独立复算和最终质量门。终报、阶段预算账本和原 ETT 报告分路径保存。

在正式目录结构下 93 项离线 Python 测试通过。用活动 ETT 套件实测，两种入口都在创建水泥阶段目录前拒绝。水泥预算为 135 GPU 小时、15 GiB，等待 D4 32/32 独立复核。完成阶段执行后仍须独立终审，P3 第 7–9 步、AC7–AC10 和 Informer `preview` 状态保持开放。见 [实施证据](research/implementation-evidence.md)。

### 2026-12-01 官方 CUDA 设备隔离与 ETT 续跑

第二轮在 5/96 条通过后停止。账本中同一个官方 ETTh1/H192、seed 2021 CUDA 子进程先在分配的物理 GPU1 被采到，随后因出现在 GPU0 触发停止，两条活动命令随即被终止。原条目和失败证据均已保留。现在每个官方子进程只暴露分配的物理 GPU UUID，内部使用 `--gpu 0`，账本和显存采样继续按物理卡记录。Rust 映射及原验收协议沿用。回归测试先红后绿，正式临时目录环境下 85 项 Python 测试通过。

因为执行工具指纹变化，新套件为 `runs/p3-acceptance/20261201-current-source-linux-cuda-attempt-003/`，共执行 96 格。先单独验收原停止的 GPU1 格，再并行执行其余 95 格。前两轮实耗 1,480.591 GPU 秒，按 1,482 GPU 秒和 2.293 GiB 从原额度扣除。水泥与收尾的 135 GPU 小时、15 GiB 批准已记录，仍以新 ETT 的 D4 32/32 独立复核为启动条件。见 [实施证据](research/implementation-evidence.md)。

截至 16:39:16 UTC，GPU1 官方 ETTh1/H192、seed 2021 耗时 29.131 秒并正常退出，完整核验 2,689 个测试窗口和物理 GPU1 进程证据。新套件已有 2/96，双卡并行执行中。三轮实耗 0.473 GPU 小时，已测磁盘峰值合计 2.985 GiB。D4 待完整矩阵。

### 2026-12-01 当前源码正式 ETT 启动

用户已批准双卡正式 ETT，官方 48 次和 Rust 48 次，累计上限 110 GPU 小时、额外磁盘 55 GiB。首个冻结套件在 Python 质量门因测试临时路径位于 `runs/` 内停止，未启动正式训练。修正测试夹具后，在同一临时目录条件复验 83 项通过。续作保留首个套件及日志，从原批准额度中扣除 132 GPU 秒和 300 MiB。

当前冻结套件为 `runs/p3-acceptance/20261201-current-source-linux-cuda-attempt-002/`。执行器先完成初始质量和数据门，再调度 ETT。用量、进程和终态由套件内 `budget.json`、`executor.json` 和 `ett-final.json` 记录。验收源码未改变，启动证据和预算控制验证见 [实施证据](research/implementation-evidence.md)。

截至 12:16:36 UTC，初始质量门及 19 项数据门全部通过，两卡已进入正式训练，已复核的正式单元为 2/96。两次 attempt 累计 0.161 GPU 小时，已测磁盘峰值合计 1.267 GiB。执行器继续运行，D4 待完整矩阵。

依原协议复核 96 条结果和 32 项 D4。当前套件 D4 全部通过并完成独立审核后，水泥 9 次及收尾另申请 135 GPU 小时和 15 GiB。步骤 7–9、AC7–AC10 保持开放，Informer 保持 `preview`。

### 2026-12-01 当前源码正式预算核定

四项开发测量已纳入正式预算。ETT 官方 48 + Rust 48 的十轮双卡情景为 81.5–103.9 GPU 小时，申请硬上限 110 GPU 小时和 55 GiB 新增磁盘。水泥 9 次及最终复算为 97.2–127.1 GPU 小时，D4 达 32/32 后再申请 135 GPU 小时及 15 GiB 阶段增量。范围、外推、设备身份、产物估算和停止条件见 [正式 CUDA 验收预算](research/formal-cuda-budget.md)。

下一项待明确批准的是 ETT 的具体额度和执行。现有正式控制器仍固化旧审批且缺少累计资源监督，须在冻结前补齐本次预算绑定、ETT 分阶段入口和进程组停止验证。新套件尚未冻结。旧套件 D4 30/32、水泥 0/9，步骤 7–9 和 AC7–AC10 仍开放，Informer 为 `preview`。

### 2026-12-01 水泥 H60 导出成本测量

已完成获批的第 4 项。GPU0 用 seed 2021 在 32 步暂停，复用该 `last` 检查点评估全部 103,192 个窗口。18 个变量共 111,447,360 个标签，评估与导出指标一致。三变量 gzip 为 413,452,816 字节，18,574,560 行独立复算的六项误差全部小于 `1e-6`，最大为 `3.88e-12`。

全测试 51.478 秒，含再次全测试的导出 118.471 秒，CPU 独立复算 39.892 秒。GPU 命令累计墙钟 210.672 秒，两段有效运行约 442.654 秒，最终产物约 0.842 GB。首次 GPU 忙预检和评估后诊断脚本的原始单位聚合读取错误均保留。修正后使用原有训练与评估继续导出，无重复 GPU 命令。见 [实施证据](research/implementation-evidence.md) 和 `runs/p3-development/20261201-cement-h60-export-probe-attempt-002/summary.json`。

四项开发预算测量已经完成。正式矩阵仍需单独核定并批准预算，先完成 ETT 的 D4 32/32 再进入水泥。旧套件 D4 30/32、水泥 0/9，步骤 7–9 和 AC7–AC10 仍开放，Informer 保持 `preview`。

### 2026-12-01 GPU1 ETTh1/H720 吞吐

已完成获批的第 3 项。物理 GPU1 的 ETTh1/H720、seed 2023 单进程在 32 次更新后正常暂停。首个 32 窗口批次用时 7.327 秒，后续 992 窗口为 19.702 窗口/秒。检查点 staging 可见到 last 引用可见约 5.719 秒，设备采样峰值 11,408 MiB。命令用时 64.383 秒，最终产物 167.93 MB，均在批准预算内。旧外推为 16.449 窗口/秒，新实测用于本案例预算。见 [实施证据](research/implementation-evidence.md) 和 `runs/p3-development/20261201-etth1-h720-gpu1-32steps/summary.json`。

下一项待批准的是水泥 H60、seed 2021 的导出成本测量。GPU0 最多 32 次更新，随后完成 103,192 个窗口的测试、原定三变量 gzip 导出和 18,574,560 行独立复算。预计 0.2–0.4 GPU 小时，硬上限 1 GPU 小时和 4 GB。正式套件无新增，旧套件 D4 30/32、水泥 0/9，步骤 7–9 和 AC7–AC10 仍开放，Informer 保持 `preview`。

### 2026-12-01 ETTh1/H720 三种子对照

已完成获批的第 2 项。GPU0 三组官方与 Rust 配对均正常完成，三组的最佳轮次分别为 4、2、4，双方一致。每次测试覆盖 2,161 个窗口。按原 D4 计算，MSE 开发余量 `+0.020551543`，MAE `+0.015266597`，两项通过。GPU 命令墙钟 4,686.531 秒（1.302 小时），最终产物 1.67 GB，监测峰值 1.82 GB，均在批准预算内。见 [实施证据](research/implementation-evidence.md) 和 `runs/p3-development/20261201-etth1-h720-cross-seed/summary.json`。

下一项待批准的是在物理 GPU1 单进程运行 ETTh1/H720、seed 2023 的 32 步 Rust 吞吐测量，预计 0.02–0.05 GPU 小时，硬上限 15 分钟和 0.5 GB。水泥导出继续单独申请。正式套件无新增，旧套件 D4 30/32、水泥 0/9，步骤 7–9 和 AC7–AC10 仍开放，Informer 保持 `preview`。

### 2026-12-01 ETTh2/H96 三种子对照

已完成获批的第 1 项。GPU0 完成原三个种子的官方与 Rust 配对训练和全窗口测试。Rust 三次均使用同一个当前 CLI，双方六次均在第 4 轮早停并选第 1 轮。按原 D4 公式计算，MSE 开发余量 `+0.323541429`，MAE `+0.056399109`，两项均在阈值内。seed 2022 的 Rust 终态与已选检查点哈希通过，补做的完整评估正常退出，原训练退出码因监督中断未记录。其余五次训练退出码为 0。

GPU 命令墙钟约 975.803 秒（0.271 小时，含中断训练的终态估算），保守计费 1,231.321 秒，最终产物约 1.44 GB，采样峰值约 1.60 GB。证据见 [实施证据](research/implementation-evidence.md) 与 `runs/p3-development/20261130-etth2-h96-cross-seed/summary.json`。

下一项待批准 ETTh1/H720 当前源码的三个原种子 GPU0 配对训练和全窗口测试，预计 2.2–3.0 GPU 小时，硬上限 4 GPU 小时和 6 GB。GPU1/H720 和水泥导出继续单独申请。正式套件无新增，旧套件 D4 30/32、水泥 0/9，步骤 7–9 和 AC7–AC10 仍开放，Informer 保持 `preview`。

### 2026-11-30 CUDA 验收准备

本轮绑定现有 P3，核对源码、固定 TSLib 和数据身份，复用 CUDA 独立进程恢复与前五步采样和 dropout 证据。离线复核通过，旧首步 decoder/encoder 的 tokenConv 权重梯度最大差分别为 `1.862645149e-9` 和 `6.984919310e-10`。GPU0 的隔离重放在默认条件复现同量级差异。确定性条件下每个算子 10 次逐位相同，梯度值与默认条件有差别。孤立算子证据适用于本轮测试栈，旧完整训练和 D4 的因果归因仍需要独立证据。目前未定位到需要生产修复的实现错误。

四个 CUDA 进程总墙钟 8.765 秒，每条件两个进程，每进程每算子五次，均正常退出。产物共 1,845,331 字节。命令、哈希、布局、开关、梯度和资源收据见 `runs/p3-development/20261130-tokenconv-replay/`，分项预算见 [实施证据](research/implementation-evidence.md)。

下一项仅申请 ETTh2/H96 在 GPU0 上以当前统一 CLI 身份完成三个原种子（2021/2022/2023）的官方与 Rust 配对训练及全窗口测试，用时估计 0.26–0.64 GPU 小时，硬上限 1 GPU 小时和 3 GB。当前缓存 Rust CLI 的二进制哈希与旧 seed 2023 收据不同，旧配对用于成本估计。随后才分别评估 ETTh1/H720 当前源码余量、GPU1/H720 吞吐与水泥导出体积。正式训练和新套件冻结需另行审批。旧套件 D4 30/32、水泥 0/9，步骤 7–9 与 AC7–AC10 仍开放，Informer 保持 `preview`。

### 既有执行记录

步骤 7 未完成。20261014 旧冻结套件完成 official48 + Rust48，D4 30/32，仅 ETTh2/H96 的 MSE、MAE 失败；水泥0/9。它不验收当前 Philox、torch.randint 与 checkpoint 源码。

2026-10-18 当前源码的 ETTh2/H96、seed2023 前两批 CUDA 对照固定了数据、初始权重、完整采样索引和精度设置。12处 dropout mask 每批逐元素匹配官方，Philox offset 分别为 0→188、188→376；第一处主要前向分歧在 encoder 第0层 1×1 conv：官方 cuDNN TF32 与 Rust FP32 线性计算差约 8.9e-4。仅在诊断中关闭官方 cuDNN TF32，前两批 loss、梯度和 Adam 矩接近；这不修改固定官方行为或正式要求。当前最小代码修复是保存/加载/恢复 Philox offset 并更新 Informer RNG 身份，MT19937 采样游标按 post_init/epoch/batch 重放；CUDA 独立进程恢复已重验。完整数值与命令见 research/implementation-evidence.md。

当前运行源码摘要 `8a39414aa10f879daa0dd692590a26fd17460b6f362c170965a465ae04a06a47`；ETTh2/H96、ETTh1/H720 与预算对照案例各完成32步 CUDA 暂停运行，该阶段未形成新 D4。旧 ETTh1/H720 的 D4 MSE/MAE 余量分别为 0.018374219934、0.011763713868；当前源码余量未测。正式训练损失的旧 Rust/官方差使用了不同尾批聚合口径，不能视为逐步差。当前短运行估算的训练预算约146.64 GPU小时（均衡分配假设）至198.89 GPU小时（慢卡外推），尚未计验证等开销，超过旧约80 GPU小时授权；186 GiB磁盘量仍是旧估算。AC4/AC5已用当前CUDA证据复验，AC7–AC10未完成。生产早停、D4 阈值和 seed 未改；Informer 仍为 preview。新正式 suite 尚未冻结，需先评审源码身份、局部证据和预算并取得新的正式运行批准，保留旧失败 attempt。

同一源码的 ETTh2/H96、seed2023 官方/Rust 单案例完整训练与测试已完成：官方 MSE/MAE 为 2.9419164657592773/1.3997275829315186，Rust 为 2.6772834590976093/1.3073967803726594；仍有明显差距，单 seed 不构成 D4。随后的前5批对照验证完整采样索引与60处 dropout 掩码一致，Philox offset 到940；关闭官方 cuDNN TF32 的诊断控制使第5批更新参数最大差从约5.30e-4降到2.04e-5；一轮训练控制也使与Rust的参数平均绝对差从1.87e-4降到1.17e-4，但没有消除差距。对保留的独立官方epoch1控制、完整运行官方epoch2与Rust epoch1权重，用同一官方评估器、2,785个窗口、相同稀疏采样在验证/测试集各重放8次：官方epoch2相对epoch1控制的验证MSE始终低0.0115–0.0125，测试MSE却高约0.241；Rust epoch1相对官方epoch1控制测试MSE低约0.0246。等批次与按标签加权口径均无选点排序翻转。该对照量化了独立epoch1控制和选中epoch2之间的单案例指标差，但未保留完整运行的epoch1权重，不能严格归因全程选点；也没有发现现行验证MSE选点的实现错误。不能凭此改生产早停或推断三seed D4。按先前失败即停止扩展的边界，ETTh1/H720 的完整训练守护未启动。ETTh2 实测验证、检查点、评估耗时及配对运行约396 MB产物已记入 research/implementation-evidence.md；五批轨迹另行保留，GPU1、H720和水泥的完整开销仍未测，预算尚不能签准。步骤7及AC7–AC10保持未完成，不冻结或启动新正式 suite。

2026-10-18 同运行检查点诊断增量：原完整官方运行仅留 epoch2 best，无法复原其 epoch1 权重；新 `attempt-002` 在同一次默认精度官方训练中保留 epoch1/epoch2 完整权重和 BatchNorm buffer，原验证MSE选中 epoch1（0.822675330 对 0.863464478），与旧完整运行选中 epoch2 的轨迹不同。验证与测试各2,785窗口、8组共同稀疏采样的四种 MSE/MAE 口径均支持新运行 epoch1 优于 epoch2；新官方 epoch1 与 Rust epoch1 的测试 label-weighted MSE 均值分别为 2.680610086、2.676746030。旧/新官方第100训练批已出现 loss 差，早于新观察钩子，具体首发训练差异仍未定位；本次新权重不能回填旧完整运行的缺失权重。首个失败 attempt 及修复后的完整 attempt 均保留，独立只读核查通过。无生产修复、无新 D4；详情及哈希见 research/implementation-evidence.md。训练-only预算仍为 146.64–198.89 GPU小时；单案例开销比率的条件外推为 164.13–222.47 GPU小时，尚不含正式全量评估、导出等，也没有可信的全矩阵磁盘上界。ETTh2 跨训练 seed、当前源码 ETTh1/H720 完整余量与 GPU1/H720 未测，故尚不具备新正式 suite 的最终预算审批条件。步骤7–9及 AC7–AC10 保持未完成，Informer 保持 preview。

2026-10-19 有界官方对官方 CUDA 轨迹增量：同 seed2023、ETTh2/H96、官方 profile/精度/TF32/cuDNN、GPU0 与固定源码/数据的两次独立进程，各执行1次 optimizer update。初态、四组输入、四组随机 key 索引、12处 dropout 掩码、42处被观测模块输出、前向、loss 与 BatchNorm buffer 逐位一致；首次被观测差异在第1步反向阶段，仅两处 tokenConv 权重梯度不同（最大差约1.86e-9/6.98e-10），对应 Adam 矩和更新权重随后不同。该旧轨迹未记录 ProbSparse M_top 和 backward cotangent，故不能证明具体首发算子，也不能将新进程差异归因到旧完整官方运行的第100批或其缺失的 epoch1 权重。首个进程的诊断快照约576 MB，使原控制器按每 attempt 2 GB 写盘上限在第二进程前中止；保留原始错误；在控制器因完整采集预算中止后，又以更窄的一步范围手工使用第二个进程完成同脚本对照，未恢复原控制器。第二、第五步与100步均未运行，独立只读审计和统一比较脚本复核通过。详情、原执行版源码、失败与全量哈希见 research/implementation-evidence.md 及 `runs/p3-development/20261019-official-trajectory/`。

2026-10-19 第1次更新反向算子归因增量：另获准最多两次独立官方 CUDA 进程，各只执行1次 update、15分钟、1,000,000,000字节。静态每进程估算717,508,910字节；实际两进程17.6304/17.4277秒、约330.87/330.87 MB，完整保留产物约661.79 MB。首进程诊断相对路径错误使控制器误报零步，但原始receipt和一步轨迹完整；保留错误并只修正第二进程路径。两个执行版使用相同官方 bootstrap、初态/数据/采样身份，新增直接比较四组 ProbSparse M_top、42个模块输出反向梯度和七个 Conv1d 输入梯度，全部逐位相等。两个 tokenConv 权重梯度再次首先不同；对应 Adam 矩和更新权重随后不同。可观察边界落在 tokenConv backward-weight 计算或梯度累加，尚不能指定cuDNN内核，也不能把新进程的微小差异因果外推至旧完整运行第100批或D4。无生产修复、新正式训练、D4或预算审批；research/implementation-evidence.md 与 `runs/p3-development/20261019-official-backward/` 保留完整原始和比较证据。当前正式预算仍是训练-only 146.64–198.89 GPU小时、单案例开销条件外推164.13–222.47 GPU小时，全矩阵磁盘上界与跨 seed/H720 等缺口未关。步骤7–9、AC7–AC10、P3/父任务 in_progress 与 Informer preview 保持原状态。
