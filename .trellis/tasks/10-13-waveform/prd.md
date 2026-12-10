# WaveForM 图增强小波预测

父任务 `09-28-ferrots-implementation`，分支 `dev`。当前证据见 [实施记录](implement.md)。

## Goal

根据 WaveForM 论文在现有 Rust 运行时增加可训练的图增强多尺度小波预测。公开数据以依据论文独立编写的 Python 实现做同协议对照，水泥验证采用 Rust 工程协议。固定作者提交用于来源与差异审计。

## 前置与边界

依赖P2已交付数据、训练、派发与检查点技术合同；不依赖Informer内部实现。默认排在Informer之后，来源研究可独立开展。审批本计划后先完成来源研究；明确来源/许可、参考执行依据与论文/代码协议差异后才实现模型。CUDA算子可导性、恢复、短训和预算是129次正式矩阵之前的门，不是产生这些证据所需实现的前置。P2未关闭条款仍单独保留。

## Requirements

- WF-R1：固定论文、作者仓库完整SHA、实际依赖和参考运行方式，记录许可状态。不把无LICENSE的上游声明为MIT/Apache，不在未明确代码复用依据时复制实现。
- WF-R2：明确论文70/20/10与代码70/10/20差异；项目使用ett-lsf-v1、custom-lsf-v1和cement-twin-v1，Python/Rust同协议对照。改动的种子、切分、尾批和数据适配必须有记录，不称为直接重现论文表格。
- WF-R3：Haar多级DWT/IDWT、共享学习图、膨胀卷积与双向MixHop保持参考数学语义；IDWT必须有CUDA反向，不使用Candle无反向ConvTranspose1D直接充当训练路径。
- WF-R4：明确symmetric边界、层数、系数拼接、重建裁剪和[B,H,C]输出，覆盖奇数长度、非8倍数、H15/30/60、B=1与尾批；不靠裸squeeze丢轴。
- WF-R5：图top-k仅索引不可导，被选边值到embedding的梯度保留；tie确定；记录节点图的O(C²)资源成本，不宣称整个模型线性复杂度。
- WF-R6：沿用静态派发、掩码监督、训练/恢复/评价/预测合同。采用FP32、三种子2021/2022/2023，CUDA优先。
- WF-R7：正式矩阵为ETT四数据集×四H×三种子×两实现96次，Weather四H×三种子×两实现24次，水泥三H×三种子9次，共129次。先CUDA短运行测预算再审批完整矩阵。
- WF-R8：全部18变量水泥原始单位报告，与P1/P2/可用Informer结果并列；报告标识同机/跨机与单种子基线边界，产物不进入Git。

## Acceptance Criteria

- [x] WF-AC1：来源、固定 SHA、实际依赖、许可及参考执行方式形成可审阅决定。用户批准论文独立 Python 参考；作者源码、环境及输出证据仍按各自来源记录。详见 [来源决定](research/sources.md)。
- [x] WF-AC2：冻结三协议的行边界、scaler、变量序、窗口数、种子、训练日程、padding 和尾批。两端精确计数与窗口起点见 [协议预检](research/protocol.md)。CUDA padding 和训练行为在后续验收条款执行。
- [x] WF-AC3：CUDA Haar 正逆变换、图构造、MixHop、卷积和逐层前向满足 `atol=1e-5, rtol=1e-4`，真实损失下参数梯度满足 `atol=1e-4, rtol=1e-3`，非退化路径梯度存在。见 [实施记录](implement.md)。
- [x] WF-AC4：CUDA 夹具覆盖奇偶长度、L/H 不整除 `2^J`、H15/30/60、B=1 与小尾批形状，输出 `[B,H,C]`；正逆重建与参考边界相符，IDWT 真实损失可反传。
- [x] WF-AC5：CUDA 实际数据一轮短训和合成两轮独立进程恢复通过。权重、Adam 矩、状态和预测的最大差为 0，计数、RNG 和游标一致；验证保持训练对象的命名状态不变。见 [开发证据](research/development-budget.md)。
- [ ] WF-AC6：ETT96 和 Weather24 正常完成，全部 120 个公共运行有完整身份、覆盖与退出证据。ETT 采用已批准的[配对随机输入协议](research/paired-protocol.md)。ETT32 及 Weather8 项同协议 MSE/MAE 的 Rust 与独立 Python 三种子均值之差不超过 `max(2σ, 0.02 × |μ|)`，`μ`、`σ` 取对应 Python 参考的三种子均值和总体标准差（`ddof=0`）。该门适用于本任务，不追改父任务 D4。
- [ ] WF-AC7：水泥9/9完成、108格分变量均值/标准差；H60/seed2021三变量18,574,560行独立复算6项误差<1e-6。
- [ ] WF-AC8：129条性能记录，节点图/小波各阶段显存与耗时可核验；CLI/模型卡/registry/检查点一致，最终CUDA质量门通过。全部门通过前为preview。

## Out of Scope

首次完整论文数据覆盖中的Solar/Temperature、新数据下载、低精度、预训练、分布式训练、CPU正式训练、扩展软测量。P4再安排其他五公共数据集，避免混入本模型首轮预算。
