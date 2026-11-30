# Logging Guidelines

> Output channels, structured run artifacts, and compile-time provenance in FerroTS.

---

## Overview

FerroTS intentionally has **no `log` or `tracing` dependency** in workspace `Cargo.toml`. Operational visibility is split cleanly between machine-readable `stdout`, human-readable `stderr`, and per-run structured files.

---

## Output Channels

- **`stdout` (machine-readable output only)**:
  - `crates/ferrots-cli/src/pipeline.rs` (`emit`) writes pretty JSON to `stdout` (and optionally via `write_synced` to `--output`) for `models list`, `data inspect`, `train`, `resume`, `evaluate`, and `predict`.
  - `crates/ferrots-cli/src/doctor.rs` prints deterministic `key: value` lines (`code_sha`, `source_sha256`, `rustc`, `target`, `build_features`, `candle`, `requested_device`, GPU/CUDA versions, and smoke timings). Unavailable CPU fields print `n/a`; missing `nvidia-smi` prints `unavailable (nvidia-smi)`.
- **`stderr` (progress and failures)**:
  - Cache telemetry (`crates/ferrots-cli/src/pipeline.rs`): `eprintln!("cache_hit={} parse_count={} data_seconds={:.3}", ...)`.
  - Per-epoch training progress (`crates/ferrots-train/src/trainer.rs`): `eprintln!("epoch={} train_mse={} validation_mse={} optimizer_steps={} seconds={:.3}", ...)`.
  - Command failure (`crates/ferrots-cli/src/main.rs`): `eprintln!("{label} failed: {error}")`.
- **Library silence**: `ferrots-core`, `ferrots-data`, and `ferrots-nn` do not print to `stdout`/`stderr` in production paths (diagnostic lines such as `PREFIX_MEMORY ...` in `crates/ferrots-nn/src/informer_ops.rs` live inside `#[cfg(test)]`).

---

## Structured Run Artifacts & Provenance

Each training run (`crates/ferrots-train/src/trainer.rs`) writes durable structured records:

- `resolved-config.toml` — effective experiment configuration.
- `epochs.jsonl` — one `EpochRecord` JSON line per epoch, flushed immediately.
- `performance.jsonl` — per-epoch synchronized timings (`train_seconds`, `validation_seconds`, `checkpoint_seconds`, `training_windows`, `steady_seconds`, `steady_windows`, `steady_samples_per_second`, `steady_definition`), flushed immediately.
- `train-summary.json` — final `TrainSummary` or `PauseSummary` written via `write_synced`.
- `continuation.json` — parent run/generation/manifest SHA-256 and continuation provenance created on `resume`.

Compile-time provenance (`crates/ferrots-cli/build.rs`) embeds `FERROTS_SOURCE_SHA256` (hashing `crates/**/*.rs` excluding `tests/`, plus `Cargo.toml`, `Cargo.lock`, and `rust-toolchain.toml`), `FERROTS_CODE_SHA`, `FERROTS_DIRTY`, `FERROTS_RUSTC`, `FERROTS_TARGET`, and `FERROTS_FEATURES`.

Python quality/acceptance scripts (`tools/validation/p2_quality.py`, `tools/validation/gpu_observer.py`) print flushed `START`/`END` markers, persist per-command `.log` files + `quality.json` with `log_sha256`, and sample GPU memory at 50 ms via `nvidia-smi`.

---

## What to Log

- Provenance: `code_sha`, `source_sha256`, `dirty`, `rustc`, `target`, `build_features`, GPU/CUDA identity.
- Synchronized CUDA timings (`device.synchronize()?` before reading elapsed wall time), cache hit/parse counts, valid label counts, skipped empty batches, optimizer steps, and `next_forward_id`.

---

## What NOT to Log

- **Private data rows**: Never write raw rows or sample values from private datasets (`cement-twin` / `data/`) into logs, fixtures, or tracked reports; emit aggregate counts/metrics and file SHA-256 only.
- **Secrets or local credentials**: Never log proxy credentials, tokens, or local user paths.
- **Fabricated zero values**: Report missing GPU process memory or `nvidia-smi` as `unavailable` / `null`, never `0`.
- **Progress text on `stdout`**: Never print progress messages to `stdout` in JSON-emitting CLI commands.
