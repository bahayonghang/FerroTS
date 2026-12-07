# WaveForM 数据与训练协议

Python 独立实现和 Rust 使用同一项目协议。AAAI 论文按时间先后 70/20/10。作者 loader 使用 `floor(0.7N)` 训练、`floor(0.2N)` 测试，余数作验证，验证和测试各带前置 L 行历史。作者各切分 `drop_last=true`，训练和验证打乱，每轮访问测试，早停相等时更新 best。[论文第 10758 页](https://ojs.aaai.org/index.php/AAAI/article/download/26276/26048)、[固定 loader](https://github.com/alanyoungCN/WaveForM/blob/6d307ffe77f2b626b9f4993613d8a234bb80ea72/data_provider/data_loader.py#L26-L76)、[批加载](https://github.com/alanyoungCN/WaveForM/blob/6d307ffe77f2b626b9f4993613d8a234bb80ea72/data_provider/data_factory.py#L9-L35)

## 项目切分

公共数据按文件列序读取 `date` 后全部变量。ETT 与 Weather 的 `OT` 已在末列。验证和测试的首个目标在本切分起点，前面 96 行只用作上下文。Weather 保留文件原序、重复日期和采样间隔异常。水泥按稳定运行段分配切分，保持 18 个变量原列序。每段中的窗口只在相同的连续完整分钟区间内生成，因果填充的完整分钟属于合法目标。[ETT](../../../../docs/datasets/ett.md)、[Weather](../../../../docs/datasets/custom-lsf.md)、[水泥](../../../../docs/datasets/cement-yangquan.md)

| 数据 | 训练目标范围 | 验证目标范围 | 测试目标范围 |
| --- | --- | --- | --- |
| ETTh1、ETTh2 | `[0,8640)` | `[8640,11520)` | `[11520,14400)` |
| ETTm1、ETTm2 | `[0,34560)` | `[34560,46080)` | `[46080,57600)` |
| Weather | `[0,36887)` | `[36887,42157)` | `[42157,52696)` |
| 水泥 | 首 37 个运行段，303,009 个可用分钟 | 接续 4 个运行段，58,246 个可用分钟 | 最后 7 个运行段，104,051 个可用分钟 |

所有输入/目标历史跨度取 L96、gap=0、stride=1。缩放器以训练行或完整训练分钟单列计算 FP64 均值和总体标准差，常量列的 scale 为 1，模型输入/监督使用 FP32。模型只读取规范化历史值。时间特征协议保留在数据流程中，模型前向不消费。Haar 延拓在模型内独立于数据窗口完成，行为见 [设计](../design.md)。

## 批与日程

种子为 2021、2022、2023，batch=32，梯度累积为 1。训练打乱，验证和测试固定顺序，三个切分均保留尾批。Adam 使用 `β₁=0.9, β₂=0.999, ε=1e-8, weight_decay=0`。`type1` 在 epoch 结束后更新下一轮 LR，前两轮相同。公共 profile 上限 100 epoch，基础 LR 0.001。水泥工程 profile 上限 10 epoch，基础 LR 0.0001。两者均为 patience 3，验证 MSE 严格下降才更新 best。按有效元素等权聚合验证和测试 MSE，只在训练完成后评价测试。公共测试 MSE/MAE 采用标准化空间，水泥分变量报告原始单位 MAE/RMSE。

ETT 作者切分使用全文件比例，项目受固定 20 个 30 天月的前缀限制。Weather 行切分与作者 loader 的比例相同，保留尾批后实际访问量改变。水泥按完整运行段切分，沿用工程日程。独立 Python 与 Rust 使用不同的 dropout 流，模型的逐层夹具以共享的显式 FP32 参数和目标比较数值。开发阶段的受限训练单独记录配置覆盖。

## Weather 行连续性回归

第一次 `ferrots data inspect` 在 Weather/H96 返回 `[36314,5175,10444]`，Python 返回 `[36696,5175,10444]`。Rust 的通用预处理在训练段第 19,044 与 21,514 行之前断段，每次损失 `L+H−1=191` 个合法窗口。修正让严格缺失策略、行或比例切分、无聚合和运行规则的 `custom-lsf-v1` 按 CSV 行连续。相应协议指纹区分旧缓存和旧 checkpoint。ETT、cement 及通用工程分段继续使用原路径。

首次失败保留在 `runs/waveform-development/protocol-attempt-001/Weather-96.stdout`。合成回归的修正前后日志见 `runs/waveform-development/weather-regression/{before,after}.log`，修正前得到 `[0,1,1]`，修正后行协议得到 `[4,1,1]`，工程协议仍为 `[0,1,1]`。

## 双端预检结果

23 个数据集与 H 的组合全部通过。下表每格按训练/验证/测试排列，Rust 与 Python 独立计算的值相同。两端的文件 SHA-256、列序、训练 scaler 样本数和全部 2,145,610 个窗口起点一致。FP64 scaler 逐列以 `atol=1e-9, rtol=1e-10` 比较通过。水泥的 48 个运行段、40 个连续完整区间及逐行 split 标签均一致。

| 数据 | H | 窗口数 | 尾批大小 |
| --- | ---: | --- | --- |
| ETTh1、ETTh2 | 96 | 8449 / 2785 / 2785 | 1 / 1 / 1 |
| 同上 | 192 | 8353 / 2689 / 2689 | 1 / 1 / 1 |
| 同上 | 336 | 8209 / 2545 / 2545 | 17 / 17 / 17 |
| 同上 | 720 | 7825 / 2161 / 2161 | 17 / 17 / 17 |
| ETTm1、ETTm2 | 96 | 34369 / 11425 / 11425 | 1 / 1 / 1 |
| 同上 | 192 | 34273 / 11329 / 11329 | 1 / 1 / 1 |
| 同上 | 336 | 34129 / 11185 / 11185 | 17 / 17 / 17 |
| 同上 | 720 | 33745 / 10801 / 10801 | 17 / 17 / 17 |
| Weather | 96 | 36696 / 5175 / 10444 | 24 / 23 / 12 |
| 同上 | 192 | 36600 / 5079 / 10348 | 24 / 23 / 12 |
| 同上 | 336 | 36456 / 4935 / 10204 | 8 / 7 / 28 |
| 同上 | 720 | 36072 / 4551 / 9820 | 8 / 7 / 28 |
| 水泥 | 15 | 299819 / 57806 / 103417 | 11 / 14 / 25 |
| 同上 | 30 | 299384 / 57746 / 103342 | 24 / 18 / 14 |
| 同上 | 60 | 298514 / 57626 / 103192 | 18 / 26 / 24 |

复验命令 `uv run --frozen --project tools/reference python tools/validation/waveform_preflight.py --output runs/waveform-development/<new-attempt>`。`runs/waveform-development/protocol-attempt-002/` 初次通过，最终构建在 `protocol-attempt-003/` 再次通过。目录含 `preflight.json`、`split-span-audit.json`、`audit_spans.py`、23 份 Rust 原始报告、命令收据和探针配置。数据门使用生产 `ferrots data inspect`，探针模型为 `last_value`。最终 WaveForM 配置复用同一数据表，训练日程由 `model_config` 生成，实际覆盖见 [开发证据](development-budget.md)。
