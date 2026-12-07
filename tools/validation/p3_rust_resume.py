"""Resume frozen Rust P3 cells without rewriting their original attempts or receipts.

This sidecar deliberately leaves the frozen acceptance controller unchanged.
Only native v2 checkpoints are resumable; missing measured epoch timing blocks
formal acceptance even when training itself can continue successfully.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import os
from pathlib import Path
import tomllib

import p3_acceptance as p3
import p3_checkpoint_rebind as rebind


PERFORMANCE_FIELDS = ("epoch", "training_windows", "train_seconds",
                      "validation_seconds", "steady_windows", "steady_seconds")


def _write(path, value):
    """Publish sidecar evidence durably without exposing a partially written file."""
    path = Path(path)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        stream.write(value if isinstance(value, str) else json.dumps(value, indent=2) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _generation(suite, path):
    path = Path(path)
    p3.require(path.resolve() == path and path.parent.name == "checkpoints"
               and path.parent.parent.parent == suite / "rust", "checkpoint outside Rust suite")
    manifest = p3.read_json(path / "manifest.json")
    p3.require(manifest["format_version"] == 2 and not manifest["inference_only"],
               "resume requires a native v2 training checkpoint")
    for name, record in manifest["files"].items():
        payload = path / name
        p3.require(payload.resolve().parent == path, "checkpoint payload escapes generation")
        p3.verify_artifacts({str(payload): record})
    return manifest, p3.read_json(path / "trainer-state.json")


def _chain(suite, run, generation, seen=None):
    seen = set() if seen is None else seen
    p3.require(run not in seen, "cyclic continuation ancestry")
    seen.add(run)
    if (run / "checkpoint-rebind.json").exists():
        source = rebind.verify(run, suite)
        p3.require(generation.name == source.name, "native resume did not select adapted last")
        return _chain(suite, source.parent.parent, source, seen)
    manifest, state = _generation(suite, generation)
    node = dict(run=str(run), generation=str(generation),
                manifest_sha256=p3.sha256(generation / "manifest.json"),
                manifest=manifest, state=state)
    if (run / "continuation.json").exists():
        continuation = p3.read_json(run / "continuation.json")
        parent = Path(continuation["parent_run"])
        parent_generation = parent / "checkpoints" / continuation["parent_generation"]
        p3.require(parent.resolve() == parent and parent.parent == suite / "rust",
                   "continuation parent escapes suite")
        p3.require(p3.sha256(parent_generation / "manifest.json") ==
                   continuation["parent_manifest_sha256"], "continuation parent changed")
        expected = dict(generation=parent_generation.name,
                        manifest_sha256=continuation["parent_manifest_sha256"])
        # A completed-state resume inherits its last checkpoint by publishing a
        # fresh generation, whose native training identity still binds this parent.
        p3.require(manifest["training"]["parent"] == expected, "checkpoint parent differs")
        if (parent / "checkpoint-rebind.json").exists():
            node["native_checkpoint"] = str(parent_generation)
        return _chain(suite, parent, parent_generation, seen) + [node]
    p3.require(manifest["training"]["parent"] is None, "missing native continuation metadata")
    return [node]


def _validate_chain(suite, info, cell, chain):
    _, name, horizon, seed = cell
    root = Path(chain[0]["run"])
    p3.require(root.name.startswith(p3.key_for(*cell) + "-"), "checkpoint belongs to another cell")
    device = chain[0]["manifest"]["device"]
    p3.require(device in info["devices"], "checkpoint device is not approved")
    gpu = int(device.split(":")[1])
    previous = -1
    previous_epochs = []
    for node in chain:
        manifest, state = node["manifest"], node["state"]
        cfg = tomllib.loads((Path(node["generation"]) / "resolved-config.toml").read_text())
        p3.validate_config(cfg, name, horizon, seed, device)
        p3.require(cfg["data"]["cache_dir"] == str(suite / "cache") and
                   cfg["output"]["root"] == str(suite / "rust") and cfg["output"]["run_id"] == root.name,
                   "saved cache/output identity differs")
        p3.require(manifest["model"] == "informer" and manifest["dtype"] == "f32"
                   and manifest["upstream_sha"] == p3.TSLIB_SHA and manifest["seed"] == seed
                   and manifest["device"] == device and manifest["training"]["rng_version"] == 2
                   and manifest["provenance"]["source_sha256"] == info["source"]["source_sha256"]
                   and manifest["data_sha256"] == info["data"][cfg["data"]["path"]],
                   "checkpoint protocol/source/data identity differs")
        p3.require(manifest["provenance"]["environment"]["gpu_uuid_and_driver"].split(",")[0]
                   == info["approval"]["gpu_uuids"][gpu], "checkpoint physical GPU changed")
        p3.require(state["global_optimizer_step"] >= previous, "continuation optimizer progress regressed")
        p3.require(state["epochs"][:len(previous_epochs)] == previous_epochs,
                   "continuation changed committed epoch history")
        previous = state["global_optimizer_step"]
        previous_epochs = state["epochs"]
    return device


def candidate(suite, info, cell):
    """Select committed progress, ignoring newer attempts with no last reference."""
    suite = Path(suite).resolve()
    p3.require(cell[0] == "rust", "Rust recovery requires a Rust cell")
    roots = sorted((suite / "rust").glob(p3.key_for(*cell) + "-*"))
    related = {p.resolve() for p in roots}
    continuations = sorted((suite / "rust").glob("continuation-*"))
    rebound = {}
    for path in (suite / "rust").glob("rebind-*/checkpoint-rebind.json"):
        source = rebind.verify(path.parent, suite)
        rebound[path.parent] = source.parent.parent
    while True:
        additions = {p.resolve() for p in continuations if (p / "continuation.json").exists()
                     and (lambda parent: rebound.get(parent, parent))(
                         Path(p3.read_json(p / "continuation.json")["parent_run"])) in related}
        if additions <= related:
            break
        related.update(additions)
    choices = []
    for run in sorted(related):
        if not list((run / "last").glob("*.json")):
            continue
        generation = p3.bundle_at(run, "last")
        chain = _chain(suite, run, generation)
        device = _validate_chain(suite, info, cell, chain)
        choices.append(dict(run=str(run), generation=str(generation), device=device,
                            manifest=chain[-1]["manifest"], state=chain[-1]["state"], chain=chain))
    if not choices:
        return None
    # Selection uses committed progress only, never validation/test performance.
    return max(choices, key=lambda item: (item["state"]["global_optimizer_step"],
               item["state"]["phase"] == "complete", len(item["chain"]), item["run"]))


def _performance(chain, epochs):
    """Collect only measured rows committed by each ancestor's checkpoint."""
    rows, sources = {}, []
    for node in chain:
        run = Path(node["run"])
        path = run / "performance-native.jsonl"
        if not path.exists():
            path = run / "performance.jsonl"
        if not path.exists():
            continue
        committed = {row["epoch"]: row for row in node["state"]["epochs"]}
        lines = path.read_text().splitlines(keepends=True)
        for index, line in enumerate(lines):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                # A power loss can tear the append after the checkpoint commit.
                # Its epoch will remain missing; never manufacture timing.
                if index == len(lines) - 1 and not line.endswith("\n"):
                    continue
                raise
            epoch = row["epoch"]
            if epoch not in committed:
                continue
            p3.require(all(row[k] == committed[epoch][k] for k in PERFORMANCE_FIELDS),
                       "measured timing differs from committed epoch")
            p3.require(math.isfinite(row["checkpoint_seconds"]) and row["checkpoint_seconds"] >= 0,
                       "invalid measured checkpoint time")
            p3.require(epoch not in rows or rows[epoch] == row, "conflicting measured epoch timing")
            rows[epoch] = row
        sources.append(path)
    missing = [row["epoch"] for row in epochs if row["epoch"] not in rows]
    return [rows[row["epoch"]] for row in epochs if row["epoch"] in rows], missing, sources


def _execution_history(suite, info, cell, chain, device):
    """Bind checkpoint publishers to real historical budget commands and GPU ownership."""
    commands = p3.read_json(suite / "budget.json")["commands"]
    _, name, horizon, seed = cell
    gpu = int(device.split(":")[1])
    uuid = info["approval"]["gpu_uuids"][gpu]
    history = []
    for index, node in enumerate(chain):
        run = Path(node["run"])
        if index == 0:
            command = [info["binary"], "train", "--config", p3.config_path(name, horizon),
                       "--seed", str(seed), "--device", device, "--cache-dir", str(suite / "cache"),
                       "--output-root", str(run.parent), "--run-id", run.name]
            label = p3.key_for(*cell) + "-train"
        else:
            command = [info["binary"], "resume", "--checkpoint",
                       node.get("native_checkpoint", chain[index-1]["generation"])]
            label = p3.key_for(*cell) + "-resume"
        publisher = int(Path(node["generation"]).name.split("-")[-2])
        matches = [(i, row) for i, row in enumerate(commands)
                   if row["command"] == command and row.get("pid") == publisher]
        p3.require(len(matches) == 1, "checkpoint publisher has no unique historical command")
        offset, row = matches[0]
        observed = row.get("observed_compute_by_gpu", {}).get(uuid, {})
        p3.require(row["label"] == label and row["gpus"] == [gpu] and row["gpu_uuids"] == [uuid]
                   and observed.get("uuid") == uuid and observed.get("pgid") == row["pgid"],
                   "historical checkpoint publisher GPU identity differs")
        history.append(dict(index=offset, command=row))
    return history


def _identity(info, cell, device):
    engine, name, horizon, seed = cell
    return dict(engine=engine, dataset=name, horizon=horizon, seed=seed, model="informer", device=device,
                gpu_uuid=info["approval"]["gpu_uuids"][int(device.split(":")[1])],
                source_sha256=info["source"]["source_sha256"],
                config_sha256=info["inputs"][str(p3.ROOT / p3.config_path(name, horizon))]["sha256"],
                binary_sha256=info["binary_files"][info["binary"]]["sha256"])


def _evaluate(suite, info, cell, run, device, budget):
    return p3.execute(suite, info, p3.key_for(*cell) + "-evaluate",
                      [info["binary"], "evaluate", "--checkpoint", str(run / "best"),
                       "--device", device, "--output", str(run / "evaluation.json")],
                      budget, gpus=(int(device.split(":")[1]),))


def resume(suite, info, cell, candidate, budget):
    suite = Path(suite).resolve()
    p3.context(suite)
    budget.check()
    source = Path(candidate["generation"])
    chain = _chain(suite, Path(candidate["run"]), source)
    device = _validate_chain(suite, info, cell, chain)
    p3.require(chain == candidate["chain"] and device == candidate["device"], "resume candidate changed")
    historical_commands = _execution_history(suite, info, cell, chain, device)
    native_source = rebind.prepare(suite, info, source)
    budget.check()
    receipt, output = p3.execute(suite, info, p3.key_for(*cell) + "-resume",
        [info["binary"], "resume", "--checkpoint", str(native_source)], budget,
        gpus=(int(device.split(":")[1]),), observe=True)
    summary = json.loads(output)
    run = Path(summary["run_dir"])
    p3.require(run.parent == suite / "rust" and run.name.startswith("continuation-"),
               "native continuation returned an unexpected output directory")
    completed = _chain(suite, run, p3.bundle_at(run, "last"))
    p3.require(completed[:-1] == chain, "native continuation ancestry differs")
    p3.require(completed[-1]["state"]["phase"] == "complete", "resume did not finish training")
    native = run / "performance-native.jsonl"
    p3.require(not native.exists(), "native performance preservation already exists")
    # Preserve the exact original bytes before assembling the complete report.
    _write(native, (run / "performance.jsonl").read_text())
    rows, missing, timing_sources = _performance(completed, summary["epochs"])
    lineage = dict(format_version=1, checkpoint=str(source), native_checkpoint=str(native_source),
                   checkpoint_sha256=p3.sha256(source / "manifest.json"),
                   ancestors=[dict(run=n["run"], generation=n["generation"],
                                   manifest_sha256=n["manifest_sha256"]) for n in chain],
                   timing_sources=p3.artifacts(timing_sources), missing_epochs=missing,
                   historical_commands=historical_commands)
    _write(run / "resume-lineage.json", lineage)
    if missing:
        _write(run / "missing-performance.json", dict(missing_epochs=missing,
            reason="Committed checkpoint has no surviving measured performance row; timings were not invented."))
        raise ValueError(f"formal performance evidence missing for epochs {missing}; preserved at {run}")
    _write(run / "performance.jsonl", "".join(json.dumps(row) + "\n" for row in rows))
    second, result = _evaluate(suite, info, cell, run, device, budget)
    entry = dict(identity=_identity(info, cell, device), run=str(run), summary=summary,
                 evaluation=json.loads(result), receipts=[receipt, second], rust_resume=lineage)
    entry["artifacts"] = p3.artifacts([p for p in run.rglob("*") if p.is_file()])
    _write(run / "candidate-entry.json", entry)
    verify_entry(entry, suite, info)
    return entry


def run_cell(suite, info, cell, device, budget, candidate=None):
    """Return a verified candidate; the caller owns atomic entry publication."""
    p3.require(cell[0] == "rust", "Rust runner requires Rust cell")
    if candidate is not None:
        p3.require(device == candidate["device"], "resume must use its original physical GPU")
        return resume(suite, info, cell, candidate, budget)
    suite = Path(suite).resolve()
    p3.context(suite)
    budget.check()
    _, name, horizon, seed = cell
    key = p3.key_for(*cell)
    run = suite / "rust" / (key + "-" + dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d-%H%M%S-%f"))
    command = [info["binary"], "train", "--config", p3.config_path(name, horizon), "--seed", str(seed),
               "--device", device, "--cache-dir", str(suite / "cache"),
               "--output-root", str(run.parent), "--run-id", run.name]
    receipt, output = p3.execute(suite, info, key + "-train", command, budget,
                                 gpus=(int(device.split(":")[1]),), observe=True)
    second, result = _evaluate(suite, info, cell, run, device, budget)
    entry = dict(identity=_identity(info, cell, device), run=str(run), summary=json.loads(output),
                 evaluation=json.loads(result), receipts=[receipt, second])
    entry["artifacts"] = p3.artifacts([p for p in run.rglob("*") if p.is_file()])
    _write(run / "candidate-entry.json", entry)
    verify_entry(entry, suite, info)
    return entry


def verify_entry(entry, suite, info):
    """Validate native resume receipts without pretending a train command ran."""
    if "rust_resume" not in entry:
        return p3.verify_entry(entry, suite, info)
    suite = Path(suite).resolve()
    identity = entry["identity"]
    cell = tuple(identity[k] for k in ("engine", "dataset", "horizon", "seed"))
    _, name, horizon, seed = cell
    device = identity["device"]
    p3.require(cell in p3.matrix(name == "cement") and cell[0] == "rust", "invalid resumed matrix cell")
    p3.require(identity == _identity(info, cell, device), "resumed identity changed")
    p3.verify_artifacts(entry["artifacts"])
    run = Path(entry["run"])
    lineage = entry["rust_resume"]
    p3.require(lineage == p3.read_json(run / "resume-lineage.json") and
               lineage["format_version"] == 1 and not lineage["missing_epochs"], "resume lineage changed/incomplete")
    chain = _chain(suite, run, p3.bundle_at(run, "last"))
    p3.require(_validate_chain(suite, info, cell, chain) == device, "continuation device differs")
    p3.require(lineage["ancestors"] == [dict(run=n["run"], generation=n["generation"],
               manifest_sha256=n["manifest_sha256"]) for n in chain[:-1]], "resume ancestors differ")
    p3.require(lineage["checkpoint"] == chain[-2]["generation"] and
               lineage["checkpoint_sha256"] == chain[-2]["manifest_sha256"], "resume source differs")
    p3.require(lineage["historical_commands"] == _execution_history(suite, info, cell, chain[:-1], device),
               "historical execution evidence changed")
    p3.verify_artifacts(lineage["timing_sources"])
    receipts = entry["receipts"]
    p3.require(len(receipts) == 2, "resume requires native resume and evaluation receipts")
    native_source = chain[-1].get("native_checkpoint", lineage["checkpoint"])
    p3.require(lineage.get("native_checkpoint", lineage["checkpoint"]) == native_source,
               "native source and logical ancestry differ")
    p3.require(receipts[0]["command"] == [info["binary"], "resume", "--checkpoint", native_source],
               "native resume command differs")
    p3.require(receipts[1]["command"] == [info["binary"], "evaluate", "--checkpoint", str(run / "best"),
               "--device", device, "--output", str(run / "evaluation.json")], "evaluation command differs")
    gpu = int(device.split(":")[1])
    for receipt in receipts:
        p3.verify_receipt(receipt, info, suite)
        reservation = receipt["budget"]
        p3.require(reservation["gpus"] == [gpu] and reservation["gpu_uuids"] == [identity["gpu_uuid"]]
                   and reservation["command"] == receipt["command"], "resume GPU reservation differs")
    training = receipts[0]["budget"]
    observed = training.get("observed_compute_by_gpu", {}).get(identity["gpu_uuid"], {})
    p3.require(observed.get("uuid") == identity["gpu_uuid"] and observed.get("pgid") == training["pgid"],
               "resume GPU ownership was not observed")
    memory = p3.read_json(Path(receipts[0]["directory"]) / "memory/device-memory.json")
    p3.require(memory["device"] == gpu, "memory observed wrong GPU")
    cfg = tomllib.loads((run / "resolved-config.toml").read_text())
    p3.validate_config(cfg, name, horizon, seed, device)
    counts = p3.read_json(suite / "data-gate.json")["reports"][f"{name}-{horizon}"]["window_counts"]
    channels = len(cfg["data"]["target_columns"])
    summary, evaluation = entry["summary"], entry["evaluation"]
    p3.require(summary == p3.read_json(run / "train-summary.json") and
               evaluation == p3.read_json(run / "evaluation.json"), "native outputs changed")
    p3.require(summary["epochs"] == chain[-1]["state"]["epochs"] and
               summary["optimizer_steps"] == chain[-1]["state"]["global_optimizer_step"],
               "summary differs from committed final training state")
    p3.require(json.loads((Path(receipts[0]["directory"]) / "stdout.log").read_text()) == summary and
               json.loads((Path(receipts[1]["directory"]) / "stdout.log").read_text()) == evaluation,
               "native receipt output differs")
    best = p3.validate_epochs(summary["epochs"], counts[0], horizon, channels)
    p3.require(summary["model"] == evaluation["model"] == "informer" and summary["best_epoch"] == best["epoch"],
               "selection/model differs")
    p3.require(summary["access"]["windows"] == [counts[0] * len(summary["epochs"]), counts[1] * len(summary["epochs"]), 0],
               "training accesses test or misses windows")
    p3.require(summary["source_sha256"] == identity["source_sha256"] and summary["data_sha256"] ==
               evaluation["data_sha256"] == info["data"][cfg["data"]["path"]], "Rust provenance differs")
    p3.require(evaluation["seed"] == seed and evaluation["windows"] == counts[2] and
               evaluation["metrics"]["standardized"]["overall"]["count"] == counts[2] * horizon * channels,
               "Rust test coverage differs")
    p3.require(evaluation["sampling_policy"] == "evaluation-split-batch-v1" and evaluation["batch_size"] == 32
               and evaluation["split"] == 2, "evaluation sampling differs")
    best_dir = p3.bundle_at(run)
    manifest, _ = _generation(suite, best_dir)
    p3.require(manifest["upstream_sha"] == p3.TSLIB_SHA and manifest["epoch"] == best["epoch"]
               and manifest["provenance"]["source_sha256"] == identity["source_sha256"]
               and evaluation["checkpoint_sha256"] == p3.sha256(best_dir / "manifest.json")
               and manifest["provenance"]["environment"]["gpu_uuid_and_driver"].split(",")[0] == identity["gpu_uuid"],
               "best checkpoint differs")
    p3.require((best_dir / "buffers.safetensors").stat().st_size > 0 and chain[-1]["state"]["phase"] == "complete",
               "buffers/end state missing")
    rows, missing, sources = _performance(chain, summary["epochs"])
    measured = [json.loads(line) for line in (run / "performance.jsonl").read_text().splitlines()]
    p3.require(not missing and measured == rows and p3.artifacts(sources) == lineage["timing_sources"],
               "full measured performance evidence differs")
    metrics = evaluation["metrics"]["standardized"]["overall"]
    p3.require(all(math.isfinite(metrics[k]) and metrics[k] >= 0 for k in ("mse", "mae", "rmse")), "nonfinite metrics")
