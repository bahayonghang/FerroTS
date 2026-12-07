# WaveForM 实施计划

状态 `in_progress`。用户已批准独立论文参考路线及步骤 1–5 的开发验收与预算准备。正式 suite 冻结与 129 次训练须另行批准。

1. [x] 核对论文、仓库 SHA、许可和实际依赖，确立论文独立参考路线（AC1）。
2. [x] 冻结三协议、种子、split/scaler/列序/尾批及训练日程。23 组窗口数与起点逐一一致，含 Weather 行连续性修正后的复验（AC2）。[协议记录](research/protocol.md)
3. [x] CUDA Haar DWT/IDWT 正逆重建和真实损失反向。独立稠密矩阵夹具通过，覆盖 symmetric 延拓、奇数、非 8 倍数、H1/15/30/60、B1/3，并逐个验证未来时间点的预测系数梯度。证据位于 `runs/waveform-development/haar-attempt-001/test.log`。整模条款由步骤 4 验证。
4. [x] 接入共享图、top-k、膨胀卷积、双向 MixHop、预测头、静态配置和派发。独立 Python 与 Rust 的 5 组 CUDA 夹具使用相同权重、输入、目标，逐层前向最大绝对差 `7.16e-7`，全参数 MSE 梯度最大绝对差 `2.39e-7`。两个引擎均验证选中边的梯度和 tie；静态 registry 为 `preview`（AC3、AC4）。
5. [x] CUDA 开发短训、独立恢复、评价和预测闭环通过，验证状态隔离通过。实测图、小波与端到端成本并形成 129 次预算申请。正式 suite 冻结待审批（AC5 和 AC8 的开发部分）。[开发证据和预算](research/development-budget.md)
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

开发产物位于 `runs/waveform-development/`。获批后才创建 `runs/waveform-acceptance/<suite-id>/`，正式报告在 `docs/results/waveform-{ett,weather,cement,performance}.md`。失败采用新 attempt 路径，保留已提交检查点和累计资源记录。当前任务继续 `in_progress`，等待正式阶段审批。
