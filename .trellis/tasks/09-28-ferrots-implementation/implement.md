# 后续任务执行顺序

本文件跟踪分阶段实施，未勾选步骤不表示已执行。开发分支为 `dev`；父任务只协调，不直接承载模型实施。父任务状态为 `in_progress`。

1. [x] 将 P2 已提交结果通过合并提交纳入 `main`，清理对应 feat 分支，从 `main` 创建 `dev`。
2. [x] 保留 P2 `in_progress`，更新当前 Linux CUDA 状态与剩余验收条款；不把旧 Windows executor 状态作为当前进度。
3. [x] 补齐 P3 Informer 的 PRD、设计、实施计划及上下文。
4. [x] 建立独立 WaveForM 任务与一手来源证据；明确许可、协议、可导 IDWT 和长度边界门。
5. [x] 按可独立验证的增量细化 P4；候选模型与发布后 P5 不阻塞首个比较报告。
6. [x] 用户授权按顺序实施并启动 P3；复用已有 P2 技术交付，P2 剩余 CPU/设备条款继续保留，未归档或追认为通过。
7. [x] 按 P3 `implement.md` 完成算子、持久化、模型闭环、105 次 CUDA 正式验收、独立复核与提交。
8. [ ] 按 WaveForM `implement.md` 先完成来源/许可/协议/算子门，再审批正式训练预算并运行 129 次矩阵。
9. [ ] 按 P4 `implement.md` 交付 compare/报告、扩展数据矩阵、回测与搜索；新增模型分别审批。
10. [ ] 各阶段更新能力表与 `docs/results/`；第一版集成评审后才考虑 P5。

## 本次规划验证

- `task.py validate` 检查父任务、P2、P3、P4、WaveForM 的上下文路径；逐项检查验收条款是否有设计机制和实施步骤。
- 检查矩阵算术、任务父子关系、分支字段与状态；未启动任务保持 `planning`。
- `bash tools/check_private_data.sh` 与 `git diff --check`。
- 确认运行时源码摘要等于现有 Linux suite；本轮仅规划变化不重跑已通过的训练或质量矩阵。
- 本地提交后验证 `main`/`dev` 与远端引用，并确认对应 feat 引用不存在。

## 后续实施验证

使用 `docs/environment.md` 的 Linux CUDA 命令与固定 Rust/CUDA 环境。各代码增量运行相关 CUDA 行为测试与 workspace fmt、CUDA Clippy/测试；训练和模型行为检查默认 CUDA。约三 CPU epoch 仅限 CUDA 失败后必要诊断，保留原错误且不替代验收。冻结新 suite 后，工具或运行时变化必须另建身份，不覆盖已接受证据。

P3 当前 Linux CUDA 冻结套件 `20261201-current-source-linux-cuda-attempt-003` 已完成 105 次正式运行，ETT D4 为 32/32，水泥为 9/9。18,574,560 行独立复算、最终质量门和独立终审均通过。Informer 的冻结 CLI 仍显示 `preview`，P3 已完成本地提交与归档，详见[子任务实施记录](../archive/2026-12/09-28-p3-informer/implement.md)。20261014 旧套件仍为 D4 30/32、水泥 0/9，证据单独保留。

WaveForM 步骤 1–5 已通过开发验收。原 ETT96 对齐 28/32 的证据保留。配对正式 ETT96 已完成并复核，WF-AC6 的 ETT 部分通过 32/32。Weather24 的数据预检和 C21 CUDA 资格通过，正式矩阵在同一预算下续跑。水泥9 依赖 Weather 对齐门，模型保持 `preview`。见 [WaveForM 实施与诊断证据](../10-13-waveform/implement.md)。P4 和 P5 仍待审批，P2 剩余 CPU 和设备条款保持开放。
