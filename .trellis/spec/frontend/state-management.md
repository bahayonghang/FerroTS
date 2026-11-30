# State Management

> **Status: Not Applicable** — FerroTS has no client/UI state layer.

Persistent experiment, optimizer, scheduler, and RNG state is managed in Rust via immutable checkpoint bundles and content-addressed file caches.

See [Backend Storage & Persistence Guidelines](../backend/database-guidelines.md) and [iTransformer and Resume](../backend/itransformer-training.md) for actual state contracts. Populate this file only if a future approved task introduces a frontend state layer.
