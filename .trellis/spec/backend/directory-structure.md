# Directory Structure

> How backend code, configurations, validation tooling, and fixtures are organized in FerroTS.

---

## Overview

FerroTS is a single-repo Cargo workspace (Rust edition `2024`, `rust-version = "1.98"`, `resolver = "3"`) with five Rust crates under `crates/`, paired with Python reference/validation tooling under `tools/`. Production Rust binaries have zero Python dependency.

Crate dependencies form a strict DAG:

- `ferrots-cli -> ferrots-train -> ferrots-nn -> ferrots-core`
- `ferrots-cli -> ferrots-data -> ferrots-core`
- `ferrots-train -> ferrots-data`

**Hard architectural boundaries**:
- `ferrots-core` and `ferrots-data` MUST NOT depend on `candle-core` or `candle-nn`.
- Default crate features are CPU-only (`default = []`). Optional CUDA support propagates along `ferrots-cli/cuda -> ferrots-train/cuda -> ferrots-nn/cuda -> candle-core/cuda & candle-nn/cuda` (plus `dep:cudarc` in `ferrots-cli`).

---

## Directory Layout

```text
.
├── Cargo.toml                  # Workspace manifest, pinned deps, dev opt-level=3 overrides
├── Cargo.lock                  # Tracked lockfile
├── rust-toolchain.toml         # Pinned Rust 1.98.0 + rustfmt + clippy
├── configs/
│   ├── engineering/            # Cement/engineering configs (not reference reproductions)
│   └── reference/              # Reproducible configs (ETT, Exchange, synthetic, models)
├── crates/
│   ├── ferrots-core/           # Backend-free schemas, device/dtype/metrics, ModelDescriptor, ReferenceRng
│   ├── ferrots-data/           # CSV reader, preprocessing, cache, scaler, time features, windows, batches
│   ├── ferrots-nn/             # Differentiable train_ops, infer_ops, models, static registry
│   ├── ferrots-train/          # Loss, accumulation, Adam/AdamW, scheduler, session, checkpoints, eval
│   └── ferrots-cli/            # Binary `ferrots` (`models`, `doctor`, `data`, `train`, `resume`, `evaluate`, `predict`)
├── docs/                       # Environment receipts, dataset cards, model cards, result summaries
├── tests/fixtures/             # Checked-in synthetic/public fixtures (`optim/`, `p1/`, `p2/`, `p3/`)
└── tools/
    ├── check_private_data.sh   # Git guard blocking `data/`, `runs/`, and private headers
    ├── datasets/               # Dataset profiling and manifest verification scripts
    ├── reference/              # `uv` Python project (`pyproject.toml`, `uv.lock`) & PyTorch runners
    └── validation/             # Acceptance suites, quality scripts, and Python `unittest` tests
```

Gitignored local/runtime directories (`.gitignore`): `data/`, `runs/`, `target/`, `tools/reference/.cache/`, `tools/reference/.venv/`, and `__pycache__/`.

---

## Module Organization

- **Domain types & configuration**: Place TOML/serde specs, `Device`, `DTypePolicy`, `MetricGrid`, `ModelDescriptor`, and `ReferenceRng` in `crates/ferrots-core/src/`.
- **Data pipeline**: Keep CSV parsing, grid/segment preprocessing, SHA-256 cache, `Scaler`, calendar features, `WindowIndex`, and `HostBatch` in `crates/ferrots-data/src/`.
- **Neural ops & models**: Keep differentiable training ops in `crates/ferrots-nn/src/train_ops.rs` and frozen-only ops in `crates/ferrots-nn/src/infer_ops.rs`. Place each model family in its own module (`baselines.rs`, `itransformer.rs`, `informer.rs`), wire static dispatch in `crates/ferrots-nn/src/model.rs` (`ForecastModel`), and register capabilities in `crates/ferrots-nn/src/registry.rs` (`MODELS`).
- **Training & persistence**: Keep gradient accumulation, optimizers (`StatefulAdam`/`StatefulAdamW`), `TrainingSession`, v1/v2 `checkpoint` logic, `Trainer`, and streaming `evaluation` in `crates/ferrots-train/src/`.
- **CLI & build provenance**: Keep command parsing (`main.rs`), `doctor.rs`, `pipeline.rs`, and compile-time provenance (`build.rs`) in `crates/ferrots-cli/`.
- **Configs**: Keep reproducible upstream configs under `configs/reference/` separate from engineering variants under `configs/engineering/`.

---

## Naming Conventions

- **Crates**: `ferrots-<layer>` in `Cargo.toml` (`ferrots_<layer>` in Rust imports).
- **Rust modules & tests**: `snake_case.rs`; integration tests live in `crates/<crate>/tests/<topic>.rs` with shared helpers in `tests/common/mod.rs`.
- **On-disk config & run artifacts**: kebab-case (`resolved-config.toml`, `data-schema.json`, `optimizer-state.json`, `trainer-state.json`, `train-summary.json`).

---

## Examples

- Crate root exports and layer boundaries: `crates/ferrots-core/src/lib.rs`, `crates/ferrots-nn/src/lib.rs`, `crates/ferrots-train/src/lib.rs`.
- Static model registry: `crates/ferrots-nn/src/registry.rs`.
- Submodule split for v1/v2 checkpoints: `crates/ferrots-train/src/checkpoint.rs` and `crates/ferrots-train/src/checkpoint/training.rs`.
- CLI entrypoint and subcommand dispatch: `crates/ferrots-cli/src/main.rs`.
