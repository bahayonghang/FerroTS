# Error Handling

> Error types, validation guards, and CLI error reporting conventions.

---

## Overview

Library crates define domain-specific `thiserror::Error` types and crate-local `pub type Result<T>` aliases (`anyhow` is not used in the workspace). Errors propagate with `?` up to `crates/ferrots-cli/src/main.rs`, which formats one error line to `stderr` and exits with `ExitCode::FAILURE`.

---

## Error Types

- `ferrots-core`:
  - `ConfigError` (`crates/ferrots-core/src/config.rs`): `Io`, `Toml`, `Invalid(String)`.
  - `DeviceError` (`crates/ferrots-core/src/device.rs`): `InvalidSpec { value }`, `CudaUnavailable { index, #[source] source }`.
  - `DTypeError` (`crates/ferrots-core/src/dtype.rs`): `Unsupported { dtype }`.
  - `MetricError` (`crates/ferrots-core/src/metrics.rs`): `MetricError(pub &'static str)`.
  - `InvalidRngState` (`crates/ferrots-core/src/reference_rng.rs`): unit error struct.
- `ferrots-data`:
  - `DataError` (`crates/ferrots-data/src/lib.rs`): `Io`, `Json`, `Tensors(safetensors::SafeTensorError)`, `Invalid(String)`.
- `ferrots-nn`:
  - `OpError` (`crates/ferrots-nn/src/train_ops.rs`): `Tensor(candle_core::Error)`, `FullyMaskedRow`, `InvalidArgument(&'static str)`, `UnsupportedDType(DType)`.
  - `resolve_device` (`crates/ferrots-nn/src/device.rs`) returns `Result<candle_core::Device, ferrots_core::DeviceError>`.
- `ferrots-train`:
  - `TrainError` (`crates/ferrots-train/src/lib.rs`): `#[error(transparent)]` `#[from]` wrappers for `Csv`, `Data`, `Config`, `Metrics`, `Toml`, `Tensor`, `Io`, `Json`, `DType`, plus `InvalidState(String)`.

---

## Error Handling Patterns

Wrap upstream errors cleanly and validate invariants with small guard helpers (`ensure` in `crates/ferrots-data/src/lib.rs`, `require` in `crates/ferrots-core/src/config.rs` and `crates/ferrots-train/src/checkpoint.rs`):

```rust
// crates/ferrots-train/src/lib.rs
#[derive(Debug, thiserror::Error)]
pub enum TrainError {
    #[error(transparent)]
    Data(#[from] ferrots_data::DataError),
    #[error(transparent)]
    Tensor(#[from] candle_core::Error),
    #[error("invalid training state: {0}")]
    InvalidState(String),
    // ...
}
```

**No silent device fallback** (`crates/ferrots-nn/src/device.rs`):

```rust
DeviceSpec::Cuda(index) => {
    #[cfg(feature = "cuda")]
    {
        if index > i32::MAX as usize { /* return DeviceError::CudaUnavailable */ }
        Device::new_cuda(index).map_err(|source| DeviceError::CudaUnavailable {
            index,
            source: source.into(),
        })
    }
    #[cfg(not(feature = "cuda"))]
    Err(DeviceError::CudaUnavailable {
        index,
        source: std::io::Error::other("binary was built without the cuda feature").into(),
    })
}
```

- **Validate before mutating**: Checkpoint, optimizer, and model-buffer loaders validate every file hash, parameter name, shape, dtype, device, and finite value before mutating live state.
- **`unwrap()` / `expect()` discipline**: Permitted in `tests/` and `build.rs`. In library and CLI `src/`, reserve `.expect("...")` strictly for post-validation invariants (e.g., `*shape.last_mut().expect("validated rank")` in `crates/ferrots-nn/src/train_ops.rs` or `s.early.best.expect("validated labels")` in `crates/ferrots-train/src/trainer.rs`). Never `unwrap()` external inputs, I/O, or tensor ops in `src/`.

---

## CLI Error Responses

`crates/ferrots-cli/src/main.rs` converts subcommand errors into `Box<dyn Error + Send + Sync>`, prints `{label} failed: {error}` to `stderr`, and returns `std::process::ExitCode::FAILURE`. Multi-stage commands like `ferrots doctor` wrap steps with `stage(label, ...)` in `crates/ferrots-cli/src/doctor.rs` to attach stage context (`{stage_label}: {error}`).

---

## Common Mistakes

- Silently retrying CPU when a `cuda:N` device fails or is unavailable.
- Swallowing missing files, checksum mismatches, or damaged latest checkpoint references.
- Partially updating model parameters, optimizer moments, or session cursors before full validation passes.
- Accepting unknown config or checkpoint fields instead of failing deserialization with `#[serde(deny_unknown_fields)]`.
