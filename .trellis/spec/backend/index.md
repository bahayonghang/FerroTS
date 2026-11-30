# Backend Development Guidelines

> Best practices for backend development in this project.

---

## Overview

This directory holds coding guidelines and domain contracts for the FerroTS Rust workspace and its validation tooling.

---

## Guidelines Index

| Guide | Description | Status |
|-------|-------------|--------|
| [Training Foundation](./training-foundation.md) | P0 device, tensor, optimizer, checkpoint and doctor contracts | Implemented |
| [Data Pipeline](./data-pipeline.md) | P1 CSV, preprocessing, scaler, cache, windows and input contracts | Implemented |
| [Training Loop](./training-loop.md) | P1 baseline RNG, masked training, inference bundles and acceptance | Implemented |
| [iTransformer and Resume](./itransformer-training.md) | P2 model mapping, training state, v2 resume and acceptance contracts | Linux CUDA matrix passed on two RTX 4090s; full CPU control and RTX 5090 Laptop matrix remain open |
| [Informer and Buffers](./informer-training.md) | P3 sparse operators, persistent model buffers and evaluation sampling | Preview; CUDA development checks passed, formal matrix pending |
| [Directory Structure](./directory-structure.md) | Rust workspace crates, tooling layout and dependency boundaries | Implemented |
| [Storage & Persistence (No SQL DB)](./database-guidelines.md) | File-based cache, immutable checkpoints, atomic writes and private-data isolation | Implemented |
| [Error Handling](./error-handling.md) | Crate error enums, validation guards and CLI failure reporting | Implemented |
| [Quality Guidelines](./quality-guidelines.md) | Toolchain pinning, forbidden patterns, numerical gates and review checklist | Implemented |
| [Logging Guidelines](./logging-guidelines.md) | Stdout/stderr channels, structured run artifacts and provenance | Implemented |

---

## Pre-Development Checklist

Read [Directory Structure](./directory-structure.md), [Error Handling](./error-handling.md), and [Quality Guidelines](./quality-guidelines.md) before modifying workspace code; read [Storage & Persistence (No SQL DB)](./database-guidelines.md) and [Logging Guidelines](./logging-guidelines.md) when touching cache, checkpoints, CLI output, or run artifacts.

For Rust core, nn, train, or CLI work, read [Training Foundation](./training-foundation.md) and the task PRD/design/implementation plan. Data/configuration/input work also requires [Data Pipeline](./data-pipeline.md). Baseline/training/evaluation work also requires [Training Loop](./training-loop.md).

For iTransformer, model dispatch, v2 persistence or resume work, also read [iTransformer and Resume](./itransformer-training.md).

For Informer, sparse CUDA operators or stateful model buffers, also read [Informer and Buffers](./informer-training.md).

## Quality Check

Run `cargo fmt --all --check`, CPU and CUDA `cargo clippy --workspace --all-targets -- -D warnings` (add `--features cuda` before `--` for CUDA), and both workspace test variants. Follow docs/environment.md for native Windows CUDA setup. Run the private-data guard before staging.

The 2026-09-29 user instruction in AGENTS.md overrides routine CPU reruns. Current validation is CUDA-first. Retain prior CPU evidence and identify the unexecuted full CPU control. CPU training is limited to about three diagnostic epochs after a CUDA failure when needed.

## How to Fill These Guidelines

For each guideline file:

1. Document your project's **actual conventions** (not ideals)
2. Include **code examples** from your codebase
3. List **forbidden patterns** and why
4. Add **common mistakes** your team has made

The goal is to help AI assistants and new team members understand how YOUR project works.

---

**Language**: All documentation should be written in **English**.
