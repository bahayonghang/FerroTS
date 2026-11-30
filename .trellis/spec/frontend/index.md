# Frontend Development Guidelines

> **Status: Not Applicable** — FerroTS has no web or desktop frontend layer.

---

## Overview

FerroTS is a pure Rust CLI/library workspace (`crates/ferrots-*`) with Python reference and validation scripts (`tools/`). There is **no frontend application, UI framework, or browser runtime** in this repository:

- Desktop UI is explicitly out of scope (`.trellis/tasks/09-28-ferrots-implementation/prd.md` and `.trellis/tasks/09-28-p4-experiment-platform/prd.md`).
- Planned P4 reporting (`09-28-p4-experiment-platform`) generates static Markdown/HTML reports from verified run artifacts (with no raw private data rows), and planned P5 serving (`09-28-p5-precision-serving`) provides an HTTP prediction endpoint without a UI.

For all active project conventions, read [Backend Development Guidelines](../backend/index.md). Populate the files below only if a future approved task introduces a dedicated frontend package or UI application.

---

## Guidelines Index

| Guide | Description | Status |
|-------|-------------|--------|
| [Directory Structure](./directory-structure.md) | Not applicable (no frontend codebase) | Not applicable |
| [Component Guidelines](./component-guidelines.md) | Not applicable (no UI components) | Not applicable |
| [Hook Guidelines](./hook-guidelines.md) | Not applicable (no frontend hooks) | Not applicable |
| [State Management](./state-management.md) | Not applicable (no client state) | Not applicable |
| [Quality Guidelines](./quality-guidelines.md) | Not applicable (no frontend linter/test suite) | Not applicable |
| [Type Safety](./type-safety.md) | Not applicable (no TypeScript/JS app) | Not applicable |

---

**Language**: All documentation should be written in **English**.
