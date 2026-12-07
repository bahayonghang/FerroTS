# Informer model card

The frozen Linux CUDA suite passed all 105 formal runs on December 6, 2026. The CLI and registry expose `preview` for the verified runtime identity.

## Source and configuration

The source is Time-Series-Library commit `4e938a1767106324dd753b2a44832bf870a0252e`, especially models/Informer.py, layers/Embed.py, layers/Transformer_EncDec.py and layers/SelfAttention_Family.py. Copyright (c) 2021 THUML @ Tsinghua University.

The reproduction uses ProbAttention in the encoder and in both decoder attention positions. It preserves the pinned implementation's BHLD context view, sparse score denominator, circular convolution padding, and unapplied attention-weight dropout. No dense cross-attention is substituted.

ETT configurations are under configs/reference/informer/. ETTh1 follows the pinned Informer_ETTh1.sh; ETTh2/ETTm1/ETTm2 are explicitly derived profiles, as specified by docs/datasets/ett.md. The pinned TSLib loader keeps training/validation/test tail batches (`drop_last=False`), unlike the separate iTransformer upstream. L96, label_len48, H96/192/336/720, d_model512, heads8, d_ff2048, encoder2/decoder1, factor3, distillation, dropout0.1 and GELU are fixed for ETT.

Cement configurations are separate engineering profiles using cement-twin-v1, all 18 variables, minute features, L96 and H15/30/60. They do not redefine the ETT defaults. Formal seeds are 2021/2022/2023, FP32, one CUDA device per experiment.

## Model and training state

ModelInput contains history and known calendar features only. Decoder numeric input consists of the final label_len historical steps followed by H zeros. Supervision is separate. Initial support requires gap=0 and rejects future-known numeric columns.

The static dispatcher exposes Informer through the existing trainer, resume, evaluate, predict and model-list interfaces. BatchNorm running mean/variance and batch counters, together with positional buffers, are copied into snapshots, atomic v2 checkpoints and independent frozen inference models. Counters use U32 with checked overflow. Buffers do not enter Adam. Loading validates complete names/shapes/dtypes/devices and finite floating values before applying the buffer set.

Informer requires v2 checkpoints; the v1 stateless inference bundle cannot store its buffers. Existing baseline/iTransformer empty-buffer bundles retain their behavior.

Training draws ProbSparse indices from the matching CPU `torch.randint` stream position and saves the CUDA Philox offset used for dropout. Validation uses persisted validation batch counts, evaluation binds split and batch, and future prediction records its sampling identity. Validation leaves the training stream intact. Informer RNG v2 also retains the batch-order state and cursor. Token convolution initialization follows the pinned PyTorch uniform draw count and blockwise Box–Muller path. The formal three-seed D4 result measures agreement in aggregate test metrics.

## CUDA evidence and limits

Synthetic pinned-upstream fixtures cover evaluation/training forward traces and all 72 parameter MSE gradients for the two-encoder/one-decoder small model. A projection probe separately verifies connectivity for mathematically zero softmax key-bias gradients. Shape checks cover B/head=1, L=1 and private H15/30/60. Sparse cutoff ties, large-positive ELU gradients, tail batches, buffer corruption, supervision isolation and fresh-process restoration have dedicated CUDA checks.

PrefixSum uses a linear-storage CUDA scan and its suffix-sum VJP. At n=1,000,000 FP32, the specified operator forward-plus-VJP measurement reports an 8,000,000-byte peak increment, 2× the 4,000,000-byte input. Input and supplied cotangent are preallocated; output, returned gradient and operator workspace are included. The measurement uses CUDA async-pool USED_MEM_HIGH, not periodic device-wide samples. An outer multiply/sum/full-autograd diagnostic used 40,000,004 additional bytes (10.000001×); the operator result does not describe the memory of that larger graph or a complete training batch.

Complexity checks record encoder and decoder self/cross score/mask shapes at L96/192/384/768/1536. Scores have u×Lk rather than full Lq×Lk shape. Q/K/V remain on CUDA; only random discrete sample indices are generated on the host. Equal importance scores use the pinned Candle bitonic sort's deterministic index ordering; no match to PyTorch's tie selection is claimed.

The runtime source SHA256 is `8a39414aa10f879daa0dd692590a26fd17460b6f362c170965a465ae04a06a47`. ETT passed all 32 D4 comparisons across 48 official and 48 Rust runs. Cement passed all 9 coverage checks and records 108 original-unit comparisons. The independent H60 seed 2021 calculation covered 18,574,560 prediction rows, and all six discrepancies from evaluation were at most `1.08e-12`. Informer's tested cement means were higher than the historical iTransformer means in all 108 comparison cells. The suite covers Linux CUDA on two RTX 4090 GPUs. Full CPU training was out of scope.

The formal tables are in [ETT comparison](../results/p3-informer-ett.md), [cement comparison](../results/p3-informer-cement.md), and [CUDA performance](../results/p3-informer-performance.md). The acceptance and recovery records are indexed by the [P3 implementation evidence](../../.trellis/tasks/archive/2026-12/09-28-p3-informer/research/implementation-evidence.md).

## Upstream license

MIT License

Copyright (c) 2021 THUML @ Tsinghua University

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
