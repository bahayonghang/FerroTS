# WaveForM CUDA 开发证据与正式预算申请

截至 2026-12-07 UTC，步骤 1–5 的开发范围完成。正式训练已执行 0/129，正式 suite 待批准，模型注册为 `preview`。正式对照使用论文独立 Python 与 Rust 的项目同协议结果。

## 开发训练和恢复

| 引擎与数据 | 开发范围 | 训练计算秒 | 训练命令墙钟秒 | 显存峰值 MiB |
| --- | --- | ---: | ---: | ---: |
| Rust ETTh1/H96 | 1 epoch | 28.727 | 30.376 | 1804 |
| Rust ETTh1/H720 | 16 步 | 1.672 | 2.333 | 1804 |
| Rust Weather/H96 | 16 步 | 2.031 | 2.842 | 3404 |
| Rust Weather/H720 | 16 步 | 2.162 | 2.946 | 3404 |
| Rust 水泥/H15 | 16 步 | 1.799 | 18.432 | 3020 |
| Rust 水泥/H60 | 16 步 | 1.822 | 18.607 | 3020 |
| Python ETTh1/H96 | 1 epoch | 9.392 | 12.408 | 518 |
| Python ETTh1/H720 | 16 步 | 0.849 | 2.722 | 524 |
| Python Weather/H96 | 16 步 | 1.001 | 2.916 | 1524 |
| Python Weather/H720 | 16 步 | 1.055 | 2.951 | 1526 |

Rust 显存取 50 ms 整卡采样，含 GPU0 桌面基线 544 MiB。Python 列为进程 PyTorch allocator 的 reserved peak。每次训练前复核物理 UUID 和无其他计算 PID，Rust 使用物理 GPU0 `GPU-685c4c16-3a40-a06c-2c83-8321973130b0`，Python 使用物理 GPU1 `GPU-d6a853fe-086b-e654-d183-cc1a65aa9c27`。Rust 总训练目录单次最大 2,430,058 B，Python 单次模型与 Adam/RNG checkpoint 最大 2,516,631 B。水泥短测的墙钟包含约 16.6 秒数据加载、内容校验及状态保存。

两端 ETTh1/H96 完整覆盖 train/validation/test 的 `8449/2785/2785` 个窗口。Rust 验证 0.739 秒，完整测试命令 1.283 秒，标准化 MSE/MAE 为 `0.610810/0.539828`。Python 验证 0.551 秒，完整测试 0.566 秒，MSE/MAE 为 `0.616933/0.543184`。单种子一轮短训用于覆盖、性能和输出行为验证。16 步运行仅产生开发检查点及性能证据。

Rust 另用 C3/L9/H15、B3 和 B1 尾批完成两轮共 8 次更新。在首轮训练结束、验证开始前保存 v2 并退出，独立 CLI 进程恢复。与连续运行比较，226 组权重、Adam 一二阶矩和训练/评价预测最大差为 `0`。调度、完整 RNG、计数、游标和 best 一致。验证前后训练状态及所有命名权重和优化器状态精确一致。训练 test 访问为 0。独立评价与预测覆盖 450 个测试输出和 45 个未来输出。完整验证的 checkpoint 占 651,469 B。

## 前向阶段与峰值

FP32、B32、L96，使用匹配各数据的合成张量并预热。每个阶段同步 CUDA，Rust 取 async-pool `USED_MEM_HIGH`，Python 取 `max_memory_allocated`，下表给出全部测量组合的范围。显存列是阶段高水位相对入场基线的增量。这里测量训练图开启时的前向，独立测量的峰值不能相加；端到端训练峰值见上表。

| 阶段 | Rust 耗时 ms | Rust 峰值增量 MiB | Python 耗时 ms | Python 峰值增量 MiB |
| --- | ---: | ---: | ---: | ---: |
| 共享图和 top-k | 0.106–0.386 | 0.002–0.019 | 0.214–0.305 | 0.004–0.016 |
| Haar DWT | 0.124–0.332 | 0.205–0.615 | 0.162–0.190 | 0.144–0.431 |
| GP 卷积、双向 MixHop 和系数头 | 7.635–10.116 | 702.8–2111.5 | 6.354–6.726 | 128.3–383.6 |
| Haar 合成、拼接和裁剪 | 0.092–0.123 | 1.025–13.074 | 0.193–0.201 | 0.574–7.322 |

Rust 覆盖 C7/18/21 和各组最短、最长 H；Python 测量本轮公共参考的 C7/21。节点图以 `[C,C]` 稠密矩阵表示，邻接存储为 `O(C²)`。阶段探针只产出 JSON 测量记录，实际磁盘开销来自缓存、训练日志、检查点和预测导出。

## 分阶段预算申请

按 23 个实测窗口组合和 32 的批大小逐项计算批数，乘 3 个 seed 及正式日程上限，公共数据按 100 轮、水泥按 10 轮。各引擎与数据组取实测端点中较慢的训练时长。验证和测试采用实际整段测时或 1.35 倍的形状匹配推理测时中的较大值，计入每轮验证、保存、一次完整测试和启动开销。水泥额外预留 300 秒用于完整预测及输出、180 秒用于复算流程。早停节省未用于减少上限。墙钟按 GPU 各自累计，双卡并行可减少历时。

存储估算计入 Rust 每次最多三份同时存在的 checkpoint（含写入中的一份）、Python 按当前保留策略每轮一份 checkpoint（含一份写入余量）。公共预算同时预留 FP32 预测和真值数组的全窗口空间。水泥另按 512 B/行预留 `18,574,560` 行独立导出空间。每阶段预留 1 GiB 缓存与日志，计算值再增加 25% 并向上取整作为所申请的硬上限，累计计入失败和续跑。

| 阶段 | 正式次数 | 训练 GPU 小时 | 验证 GPU 小时 | 测试、导出与其他 GPU 小时 | 合计估算 GPU 小时 | 申请 GPU 小时上限 | 申请增量磁盘上限 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ETT | 96 | 142.58 | 6.31 | 3.00 | 151.89 | **190** | **30 GiB** |
| Weather | 24 | 76.38 | 1.10 | 0.76 | 78.23 | **98** | **21 GiB** |
| 水泥 | 9 | 26.62 | 0.58 | 0.35 | 27.55 | **35** | **13 GiB** |

优先申请冻结基于最终源码的正式身份及 ETT96 的执行范围。冻结时绑定数据、配置、源文件、二进制、Python 锁、物理 GPU UUID 和批准额度。ETT32 项同协议比较通过后再申请 Weather24，Weather8 项通过后再申请水泥9。硬上限达到时停止当前阶段，磁盘用量达到阶段上限的 85% 时停止派发并核查余量。发现外来 CUDA PID、身份哈希不符、CUDA OOM、非有限数值或实际窗口覆盖不同，停止受影响阶段，保留日志、检查点和累计消耗。正式续跑复核原身份和账本，保留失败 attempt。P4/P5 继续各自审批。

## 证据索引

- `runs/waveform-development/protocol-attempt-003/{preflight.json,split-span-audit.json}` 为最终构建复验。Rust CLI 二进制 SHA-256 为 `50b00d33e163459671126dd576c7e4e7cbe99f5b6e5c8b88ee33b86399bc46a5`，运行时源码摘要为 `976abb0e867682f3be3c78a61be473a4adbf7bea0a59c2eea0722d904216fcdd`。
- `runs/waveform-development/rust-fixture-attempt-004/` 为最终 Rust 与独立 Python 逐层比较。`conv-probe-attempt-001/`、`rust-fixture-attempt-001/002` 和 `python-fixture-attempt-001/` 保存原失败与最小探针。
- `runs/waveform-development/resume-process-cuda-1796629644315791955/receipt.json` 与 `resume-execution-attempt-001/` 保存独立进程恢复、验证隔离、评价和预测证据。
- `runs/waveform-development/rust-smoke-*-attempt-001/` 与 `python-smoke-attempt-001/` 保存配置、数据检查、收据、性能、采样、checkpoint 及退出状态。Rust 和 Python 分阶段测量分别为 `rust-profile-attempt-001/profile.json`、`python-smoke-attempt-001/profile.json`。
- `runs/waveform-development/quality/{cuda-workspace.log,cuda-clippy-final.log,python-final.log}` 分别记录 CUDA workspace 137 项、CUDA Clippy 和 Python 152 项。预算具体参数及精确值见同目录 `budget.json`，可由 `extrapolate_budget.py` 重算。
