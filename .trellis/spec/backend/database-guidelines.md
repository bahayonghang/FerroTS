# Storage & Persistence Guidelines (No SQL Database / ORM)

> File-based persistence, content-addressed cache, and immutable checkpoint conventions.

---

## Overview

FerroTS uses **no SQL database or ORM**. Workspace `Cargo.toml` contains no database or ORM dependencies (optional SQLite indexing is deferred per P4-R8 and is not in first-phase scope). All persistent state is stored as immutable, checksummed local files (`safetensors`, JSON, JSONL, TOML, and CSV/CSV.gz).

---

## Content-Addressed Data Cache

Implemented in `crates/ferrots-data/src/cache.rs` (`CACHE_VERSION = 1`):

- Cache keys combine the source CSV SHA-256 (`fingerprint`) and the normalized `DataSpec` hash (`protocol_hash`, which zeroes `path`, `cache_dir`, and `cache_bypass`).
- Each cache directory stores `table.safetensors` (6 tensors: `timestamps` `I64`, `values` `F64`, `observed`/`available`/`imputed`/`splits` `U8`), `metadata.json`, and `manifest.json` (`table_sha256`, `metadata_sha256`).
- On load, verify version, key, SHA-256 checksums, metadata invariants, tensor count (`6`), dtypes, and shapes before accepting. Corruption returns `DataError::Invalid`; bypass requires explicit `cache_bypass`.

---

## Immutable Checkpoints & Append-Only References

Implemented in `crates/ferrots-train/src/checkpoint.rs` and `crates/ferrots-train/src/checkpoint/training.rs`:

- **v1 inference bundle** (`4` payload files + `manifest.json`): `model.safetensors`, `scaler.json`, `data-schema.json`, `resolved-config.toml`.
- **v2 resumable bundle** (`11` payload files + `manifest.json`): adds `optimizer.safetensors`, `optimizer-state.json`, `buffers.safetensors`, `trainer-state.json`, `scheduler-state.json`, `rng-state.json`, `environment.json`.
- **Publish protocol (`PublishStage`)**: stage payloads into a temporary staging directory, write `manifest.json` with byte sizes and SHA-256 digests, validate payloads, atomically commit the `generation-*` directory, then write an append-only 20-digit zero-padded JSON pointer (`best/{sequence:020}.json`, `last/{sequence:020}.json`). Never rewrite existing reference files.
- `output.checkpoint_history` defaults to `final` (prunes unreferenced generations after commit); `all` keeps every generation.
- Resuming writes a new continuation run directory with `continuation.json` referencing `parent_generation` and `parent_manifest_sha256`; the parent run directory is never modified.

---

## Durable Writes, Strict Serde & Streaming Exports

Always write immutable JSON/TOML/safetensors files via `ferrots_data::cache::write_synced`:

```rust
pub fn write_synced(path: impl AsRef<Path>, bytes: &[u8]) -> Result<()> {
    let mut file = File::options().write(true).create_new(true).open(path)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}
```

- Annotate persisted config, cache, checkpoint, optimizer, and state structs with `#[serde(deny_unknown_fields)]`.
- Enable `serde_json` feature `"float_roundtrip"` (workspace `Cargo.toml`) so FP64 training/scheduler/metric state roundtrips bit-exact.
- Stream predictions (`crates/ferrots-train/src/evaluation.rs`, `PredictionWriter`) directly to CSV or `.gz` (`flate2::write::GzEncoder` with `Compression::fast()`, `create_new(true)`, `flush()` + `sync_all()`). Never materialize the entire prediction matrix in memory.

---

## Naming Conventions & Private Data Isolation

- Artifact filenames use kebab-case (`resolved-config.toml`, `optimizer-state.json`); parameter and manifest maps use `BTreeMap` for deterministic ordering.
- `data/` and `runs/` are gitignored; private datasets must never be placed in `tests/fixtures/` or tracked by Git. Only file sizes and SHA-256 digests may appear in tracked docs.

---

## Common Mistakes

- Overwriting artifacts in place instead of `create_new(true)` + staging/commit.
- Silently falling back to an older generation when the latest `best/` or `last/` reference is damaged.
- Mutating live model, optimizer, or session state before validating the entire bundle.
- Omitting `#[serde(deny_unknown_fields)]` on persisted schemas or dropping `float_roundtrip` for FP64 state.
