# WaveForM 一手来源与实现风险

核验日期 2026-12-07 UTC。**WF-AC1 未通过，停在实施步骤 1。** 论文身份、固定树、入口和实际依赖已核实。缺少适用于该提交的参考执行及必要适配依据，也缺少经过验证的参考环境。以下证据来自静态审查，含独立复核。

## 身份

- Fuhao Yang 等，*WaveForM: Graph Enhanced Wavelet Learning for Long Sequence Forecasting of Multivariate Time Series*，AAAI 2023，10754–10761，DOI `10.1609/aaai.v37i9.26276`。[出版页](https://ojs.aaai.org/index.php/AAAI/article/view/26276)、[论文 PDF](https://ojs.aaai.org/index.php/AAAI/article/download/26276/26048)
- 出版方 PDF 的 SHA-256 为 `7a72658473fdf08d1b3fdd109fa3267e0fe710ddd797a8e2642d60ffaa881b0f`。第 10758 页链接到作者仓库。表 1 使用 Electricity、Solar-Energy、Weather、Traffic，L96，H96/192/336/720，每格三次取平均。表 2 另用 Temperature，L336，H720/1260。ETT 和水泥是项目扩展。正文指向附录，所取 8 页 PDF 未包含独立附录，无法据此补齐运行环境与完整超参数。
- `git ls-tree -r --name-only 6d307ffe77f2b626b9f4993613d8a234bb80ea72` 解析至根树 `a199963d094e8cd6a3454801a7194fb7e106f4fe`，共 15 个跟踪文件。GitHub 递归树返回 `truncated: false`，文件列表一致。[固定作者树](https://github.com/alanyoungCN/WaveForM/tree/6d307ffe77f2b626b9f4993613d8a234bb80ea72)、[GitHub 固定树 API](https://api.github.com/repos/alanyoungCN/WaveForM/git/trees/6d307ffe77f2b626b9f4993613d8a234bb80ea72?recursive=1)

## 实际依赖与运行入口

固定 README 仅给出 Python ≥3.9.12、PyTorch ≥1.11.0，并指向 `pytorch_wavelets` 的安装说明。所引用的 `requirements.txt` 缺失，固定树也没有依赖锁、CI 环境、checkpoint 或参考预测文件。[固定 README](https://github.com/alanyoungCN/WaveForM/blob/6d307ffe77f2b626b9f4993613d8a234bb80ea72/README.md#requirements)

| 入口实际导入 | 用途与位置 |
| --- | --- |
| `torch` | CUDA 张量、训练、Adam 和 DataLoader，见 `run.py`、`exp/exp_main.py` 和 `data_provider/data_factory.py` |
| `numpy` | 训练与评价聚合、指标和早停，见 `exp/exp_main.py`、`utils/metrics.py` 和 `utils/tools.py` |
| `pandas`、`scikit-learn` | CSV 和 `StandardScaler`，见 `data_provider/data_loader.py:2–4` |
| `matplotlib` | `utils/tools.py:3–5` 在模块导入时载入 `pyplot` 并切换至 `agg` |
| `pytorch_wavelets` | `models/WaveForM.py:11` 载入 `DWT1DForward` 和 `DWT1DInverse`。以静态检查过的 PyPI 1.3.0 wheel 为例，包元数据声明 `numpy`、`six`、`torch`，而 1D 变换和底层模块还直接 `import pywt`，因此需显式纳入 `PyWavelets`。该 wheel 发布于 2023-04-13，晚于作者提交，版本仅作为依赖核查样本。[PyPI 版本与元数据](https://pypi.org/pypi/pytorch-wavelets/1.3.0/json) |

`models/WaveForM.py:1–2` 额外导入标准库 `imp` 和 `turtle`，后者在导入时依赖 `tkinter`。`imp` 在 Python 3.12 移除。`utils/tools.py:31` 的 `np.Inf` 在 NumPy 2.0 移除。项目现有 `tools/reference/pyproject.toml` 固定 Python 3.12 与 NumPy 2.1.2，且未声明 `pytorch_wavelets` 或 `PyWavelets`，因此该入口无法直接在现有锁定环境运行。库样本的 `DWT1DInverse` 默认 `mode='zero'`，作者仅对正变换显式设置 `symmetric`。参考版本及其边界行为仍需验证。[固定模型](https://github.com/alanyoungCN/WaveForM/blob/6d307ffe77f2b626b9f4993613d8a234bb80ea72/models/WaveForM.py)、[固定训练工具](https://github.com/alanyoungCN/WaveForM/blob/6d307ffe77f2b626b9f4993613d8a234bb80ea72/utils/tools.py#L24-L32)、[Python 3.12](https://docs.python.org/3/whatsnew/3.12.html#imp)、[NumPy 2.0](https://numpy.org/doc/2.0/numpy_2_0_migration_guide.html#main-namespace)

## 许可与参考决定

固定树无 `LICENSE`、`COPYING`、`NOTICE` 或包许可声明。仓库 API 的 `license` 为 `null`，许可端点返回 404，tags 和 releases 均为空。唯一公开 issue #1 讨论 Weather 的 Informer 基线，未见作者回复。README 对 Autoformer、MTGNN 等的致谢未标明本树文件的组件级许可。GitHub 公开可见与其站内 fork 权限不足以建立 FerroTS 所需的复用和执行依据。[许可端点](https://api.github.com/repos/alanyoungCN/WaveForM/license)、[发布页](https://github.com/alanyoungCN/WaveForM/releases)、[issue #1](https://github.com/alanyoungCN/WaveForM/issues/1)、[GitHub 许可说明](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository)

| 路径 | 本轮决定 |
| --- | --- |
| 作者源码复用 | 现有公开证据不足以支持复制、移植或分发固定树代码。获得覆盖所用文件及拟议改动的许可前，不纳入 FerroTS。 |
| 作者参考运行 | README 提供 `run.sh → run.py`，脚本默认 Electricity/L96/H96，使用 `nohup` 后台运行。它还需要 CSV、CUDA、兼容的依赖栈和协议适配。保留 SHA 与入口证据，等待明确的执行及适配依据，或具有可验证来源的作者参考产物，再锁定环境并核验参考数值。当前没有执行作者代码。 |
| 依据论文独立实现 | 论文的 DWT/IDWT、共享图、膨胀卷积和双向 MixHop 可作为独立数学实现的依据。独立 Python/Rust 仅能在经定义的协议和算子语义下验证两份实现的一致性。现有步骤 6 指定作者参考的 48 次 ETT 和 12 次 Weather。以独立 Python 作为参考需要用户批准修订该证据合同，并约定独立的数学夹具、边界与对照依据。 |

## 已核对事实

| 事实 | 一手来源 | 规划影响 |
| --- | --- | --- |
| Haar多尺度分解、学习图、膨胀卷积、双向MixHop和IDWT | [模型](https://github.com/alanyoungCN/WaveForM/blob/6d307ffe77f2b626b9f4993613d8a234bb80ea72/models/WaveForM.py)、[GP](https://github.com/alanyoungCN/WaveForM/blob/6d307ffe77f2b626b9f4993613d8a234bb80ea72/models/GP.py) | 分模块CUDA前后向验证 |
| 论文 70/20/10，代码 70/10/20 | 论文第 10758 页与[固定 loader](https://github.com/alanyoungCN/WaveForM/blob/6d307ffe77f2b626b9f4993613d8a234bb80ea72/data_provider/data_loader.py#L26-L76)。代码用 `floor(0.7N)` 训练、`floor(0.2N)` 测试，验证取余数。验证和测试读前置 L 行作历史，以训练行拟合 scaler，并把 `OT` 放到末列。 | 属于来源差异，项目三协议的双端预检留在步骤 2 |
| loader各split drop_last，validation shuffle；入口未主动固定seed | [factory](https://github.com/alanyoungCN/WaveForM/blob/6d307ffe77f2b626b9f4993613d8a234bb80ea72/data_provider/data_factory.py)、[入口](https://github.com/alanyoungCN/WaveForM/blob/6d307ffe77f2b626b9f4993613d8a234bb80ea72/run.py) | 显式适配种子与全部评价窗口 |
| 脚本 batch32/lr0.001/dropout0.30/Haar J3/top-k6/GNN3，入口默认最多 100 epoch、patience 3 | [脚本](https://github.com/alanyoungCN/WaveForM/blob/6d307ffe77f2b626b9f4993613d8a234bb80ea72/run.sh)、[入口](https://github.com/alanyoungCN/WaveForM/blob/6d307ffe77f2b626b9f4993613d8a234bb80ea72/run.py#L35-L60) | 项目日程冻结留在步骤 2 |
| 作者用 Adam/MSE，每轮访问 test，以验证损失早停。`type1` 在轮末写入基础 LR 乘 `0.5^(epoch-1)`，故第一、二轮使用相同基础 LR，第三轮才减半。相等验证分数会更新 best。 | [训练入口](https://github.com/alanyoungCN/WaveForM/blob/6d307ffe77f2b626b9f4993613d8a234bb80ea72/exp/exp_main.py#L41-L134)、[调度与早停](https://github.com/alanyoungCN/WaveForM/blob/6d307ffe77f2b626b9f4993613d8a234bb80ea72/utils/tools.py#L8-L53) | 逐轮 test、LR 次序和早停 tie 是后续适配比对项 |
| Candle0.11.0 ConvTranspose1D反向不支持 | [固定版本backprop](https://docs.rs/crate/candle-core/0.11.0/source/src/backprop.rs) | IDWT先验可导解析实现 |

作者模型的symmetric DWT/默认IDWT边界、DWT(L+H)-DWT(L)系数长度和无轴squeeze，要求单独覆盖奇数、非8倍数、水泥H15/30/60及B=1。不能以一次前向成功证明模型可训练。top-k图索引不可导，但选中边权必须保留到节点embedding的梯度。

## 开发与预算状态

现有计划保留 FP32、seed 2021/2022/2023 和三套项目协议。步骤 2 需要在参考路线明确后给出双方精确窗口数，当前协议、适配和训练日程均未冻结。CUDA 夹具、恢复、短训和分阶段实测预算待前置门通过。ETT 96、Weather 24、水泥 9 的正式矩阵与 suite 冻结另行审批。

候选PatchTST来源为[作者仓库](https://github.com/yuqinie98/PatchTST)/[论文](https://arxiv.org/abs/2211.14730)；TimeMixer来源为[作者仓库](https://github.com/kwuking/TimeMixer)/[论文](https://openreview.net/forum?id=7oLshfEIC2)。这两者仅为候选，仍需独立固定版本与任务规划，TimeMixer不等于TSMixer。
