# Quality Guidelines

> Toolchain pinning, forbidden patterns, numerical gates, and review checklist.

---

## Overview

Quality is enforced through a pinned Rust `1.98.0` toolchain, strict Clippy (`-D warnings`), automated static source guards, numerical/resumption tests, Python validation tests, and private-data Git checks. Validation follows the **CUDA-first policy** (`AGENTS.md`, 2026-09-29).

---

## Toolchain & Dependency Discipline

- Pin Rust via `rust-toolchain.toml` (`channel = "1.98.0"`, `components = ["rustfmt", "clippy"]`). Set `RUSTUP_AUTO_INSTALL=0` and `RUSTUP_TOOLCHAIN=1.98.0` (plus `RUSTC`/`RUSTDOC` in validation runners) to keep dependency manifests from invoking another toolchain (`docs/environment.md`).
- Keep `Cargo.lock` tracked; keep `candle-core = "=0.11.0"`, `candle-nn = "=0.11.0"`, `cudarc = "=0.19.8"`, and `safetensors = "=0.8.0"` pinned.
- Package-scoped `[profile.dev.package.*] opt-level = 3` in `Cargo.toml` (`ferrots-nn`, `ferrots-train`, `rand_chacha`, `ppv-lite86`) is allowed for host bottlenecks while keeping debug assertions enabled.
- Reuse `tools/reference/.venv` via `uv run --frozen --project tools/reference`.

---

## Forbidden Patterns

1. **Non-differentiable upstream Candle ops in training paths**: `softmax_last_dim`, `candle_nn::LayerNorm`, `rms_norm`, `ops::layer_norm`, `apply_op1_no_bwd`, and `apply_op3_no_bwd` cut gradients in Candle 0.11.0. Enforced automatically across `crates/ferrots-nn/src/` (except `infer_ops.rs`) by `crates/ferrots-nn/tests/no_fused_in_train.rs`:
   ```rust
   // Wrong in training code:
   // let w = candle_nn::ops::softmax_last_dim(&scores)?;
   // Correct:
   let w = ferrots_nn::train_ops::softmax(&scores, scores.rank() - 1)?;
   ```
2. **Silent CPU fallback or skipped CUDA tests**: Explicit `cuda:N` requests must fail with `DeviceError::CudaUnavailable`; CUDA tests must fail when CUDA is unavailable.
3. **Candle dependencies in `ferrots-core` or `ferrots-data`**: Both crates remain backend-free.
4. **Partial state mutation or in-place overwrites**: Validate full checkpoint/optimizer/buffer bundles before mutating live state; write immutable files with `write_synced` (`create_new(true)`).
5. **Private data in Git or fixtures**: `data/` and `runs/` must remain untracked; `tests/fixtures/` holds synthetic or public values only (`tools/check_private_data.sh`).
6. **Silent schema drift or stale receipt reuse**: Never omit `#[serde(deny_unknown_fields)]` on persisted schemas, suppress Windows `LNK4098`, promote a `preview` model in `crates/ferrots-nn/src/registry.rs` without formal acceptance, or reuse receipts after source/binary/config/device changes.

---

## Required Patterns

- Use `ferrots_nn::train_ops::*` for differentiable ops; restrict `ferrots_nn::infer_ops::*` to explicitly frozen inputs (`InferenceOnly::evaluation()`, rejecting `track_op() == true`).
- Call `device.synchronize()?` around CUDA timing and memory measurements.
- Accumulate reported metrics in `f64` by valid element count; key multi-variable original-unit metrics by exact column name.
- Keep `ModelInput` free of supervision fields and freeze independent weights (`freeze_for_eval()`) during validation.

---

## Testing & Quality Gate Commands

Per `AGENTS.md` (2026-09-29), prefer CUDA for training and model checks; do not schedule routine CPU-only tests or CPU training. After a CUDA failure, retain original evidence and limit CPU diagnostic runs to ~3 epochs when needed.

Standard CUDA quality gates (`tools/validation/p2_acceptance.py` `QUALITY_COMMANDS`, `tools/validation/p2_quality.py`; use `docs/environment.md` and `tools/validation/p2_quality.ps1` on native Windows):

```bash
cargo fmt --all --check
cargo build --workspace --features cuda
cargo clippy --workspace --all-targets --features cuda -- -D warnings
cargo test --workspace --features cuda
cargo run -p ferrots-cli --features cuda -- doctor --device cuda:0 --training-smoke-test
cargo run -p ferrots-cli --features cuda -- doctor --device cuda:9   # must fail nonzero
uv run --frozen --project tools/reference python -m unittest discover -s tools/validation/tests -p "test_*.py"
bash tools/check_private_data.sh
git diff --check
```

Numerical tolerances: CPU F64 finite differences for `train_ops`; CPU/CUDA F32 forward & true MSE gradients `atol=1e-5, rtol=1e-4`; optimizer & fresh-process CUDA resume `atol=1e-6, rtol=0` with exact integer/RNG/cursor match.

---

## Code Review Checklist

- Crate DAG respected (`ferrots-core` and `ferrots-data` have zero Candle dependencies)?
- New config/checkpoint/cache structs carry `#[serde(deny_unknown_fields)]`?
- `no_fused_in_train` passes and connectivity probes cover zero-bias paths?
- No `unwrap()`/`expect()` on external input or tensor ops in `src/`?
- No silent device fallback, skipped CUDA tests, or partial state updates?
- `fmt`, CUDA `clippy -D warnings`, CUDA `test`, Python validation tests, `tools/check_private_data.sh`, and `git diff --check` pass?
- Affected domain specs (`training-foundation.md`, `data-pipeline.md`, `training-loop.md`, `itransformer-training.md`, `informer-training.md`) updated?
