# Type Safety

> **Status: Not Applicable** — FerroTS has no TypeScript/JavaScript frontend codebase.

Type safety and schema validation are enforced in Rust through strong domain types (`Device`, `DTypePolicy`, `ModelDescriptor`), `#[serde(deny_unknown_fields)]`, and runtime tensor/checkpoint validators.

See [Backend Error Handling](../backend/error-handling.md) and [Backend Quality Guidelines](../backend/quality-guidelines.md) for actual validation rules. Populate this file only if a future approved task introduces a typed frontend codebase.
