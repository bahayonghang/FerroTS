"""Continue cement cells against their own cumulative stage ledger.

Frozen ETT helpers retain ownership of native checkpoint, CUDA portability and
timing semantics. This sidecar supplies the explicit cement accounting boundary;
it never redirects ETT globals or rewrites an existing controller or receipt.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import tomllib

import p3_acceptance as p3
import p3_checkpoint_rebind as rebind
import p3_rust_resume as rust
from p3_rust_resume import (_chain, _evaluate, _generation, _identity,
                            _performance, _validate_chain, _write)


def _cell(cell):
    p3.require(tuple(cell) in p3.matrix(cement=True), "cell is outside the approved cement matrix")


def candidate(suite, info, cell):
    """Read committed native progress without touching CUDA or writing outputs."""
    _cell(cell)
    return rust.candidate(suite, info, cell)


def _stage_ledger(stage, suite, info):
    stage, suite = Path(stage), Path(suite).resolve()
    p3.require(stage.resolve() == stage and stage.parent == suite.parent and stage != suite,
               "cement ledger must be an explicit canonical sibling stage")
    release = p3.read_json(stage / "release.json")
    ledger = p3.read_json(stage / "budget.json")
    p3.require(release["suite_path"] == str(suite) and release["phase"] == "cement_and_finalization"
               and release["cement_runs"] == 9 and release["gpu_uuids"] == info["approval"]["gpu_uuids"]
               and release["evidence"]["suite_sha256"] == p3.sha256(suite / "suite.json")
               and ledger["approval"] == release, "cement stage release or ledger identity differs")
    return ledger


def _stage_receipts(entry, stage, suite, info):
    ledger = _stage_ledger(stage, suite, info)
    for receipt in entry["receipts"]:
        command = receipt["budget"]
        matches = [row for row in ledger["commands"] if
                   (row.get("label"), row.get("pgid"), row.get("start_ticks")) ==
                   (command["label"], command["pgid"], command["start_ticks"])]
        p3.require(len(matches) == 1 and matches[0] == command and
                   command["status"] == "finished" and command["returncode"] == 0,
                   "cement receipt differs from the cumulative stage ledger")


def run_cell(suite, info, cell, device, budget, candidate=None):
    """Return a verified entry; only the coordinator publishes suite entries."""
    _cell(cell)
    suite, stage = Path(suite).resolve(), Path(budget.suite)
    _stage_ledger(stage, suite, info)
    if candidate is not None:
        p3.require(device == candidate["device"], "resume must use its original physical GPU")
        return _resume(suite, info, cell, candidate, budget, stage)
    entry = rust.run_cell(suite, info, cell, device, budget)
    verify_entry(entry, suite, info, stage)
    return entry


def _execution_history(suite, info, cell, chain, device, stage):
    """Bind checkpoint publishers to real historical budget commands and GPU ownership."""
    commands = _stage_ledger(stage, suite, info)["commands"]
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


def _resume(suite, info, cell, candidate, budget, stage):
    suite = Path(suite).resolve()
    p3.context(suite)
    budget.check()
    source = Path(candidate["generation"])
    chain = _chain(suite, Path(candidate["run"]), source)
    device = _validate_chain(suite, info, cell, chain)
    p3.require(chain == candidate["chain"] and device == candidate["device"], "resume candidate changed")
    historical_commands = _execution_history(suite, info, cell, chain, device, stage)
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
    lineage = dict(format_version=1, stage_ledger=str(stage / "budget.json"), checkpoint=str(source), native_checkpoint=str(native_source),
                   checkpoint_sha256=p3.sha256(source / "manifest.json"),
                   ancestors=[dict(run=n["run"], generation=n["generation"],
                                   manifest_sha256=n["manifest_sha256"]) for n in chain],
                   timing_sources=p3.artifacts(timing_sources), missing_epochs=missing,
                   historical_commands=historical_commands)
    _write(run / "cement-resume-lineage.json", lineage)
    if missing:
        _write(run / "missing-performance.json", dict(missing_epochs=missing,
            reason="Committed checkpoint has no surviving measured performance row; timings were not invented."))
        raise ValueError(f"formal performance evidence missing for epochs {missing}; preserved at {run}")
    _write(run / "performance.jsonl", "".join(json.dumps(row) + "\n" for row in rows))
    second, result = _evaluate(suite, info, cell, run, device, budget)
    entry = dict(identity=_identity(info, cell, device), run=str(run), summary=summary,
                 evaluation=json.loads(result), receipts=[receipt, second], cement_resume=lineage)
    entry["artifacts"] = p3.artifacts([p for p in run.rglob("*") if p.is_file()])
    _write(run / "candidate-entry.json", entry)
    verify_entry(entry, suite, info, stage)
    return entry


def verify_entry(entry, suite, info, stage):
    """Validate native resume receipts without pretending a train command ran."""
    cell = tuple(entry["identity"][k] for k in ("engine", "dataset", "horizon", "seed"))
    _cell(cell)
    _stage_receipts(entry, stage, suite, info)
    if "cement_resume" not in entry:
        p3.require("rust_resume" not in entry, "ETT resume marker is not cement stage evidence")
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
    lineage = entry["cement_resume"]
    p3.require(lineage["stage_ledger"] == str(Path(stage) / "budget.json"), "resume names another stage ledger")
    p3.require(lineage == p3.read_json(run / "cement-resume-lineage.json") and
               lineage["format_version"] == 1 and not lineage["missing_epochs"], "resume lineage changed/incomplete")
    chain = _chain(suite, run, p3.bundle_at(run, "last"))
    p3.require(_validate_chain(suite, info, cell, chain) == device, "continuation device differs")
    p3.require(lineage["ancestors"] == [dict(run=n["run"], generation=n["generation"],
               manifest_sha256=n["manifest_sha256"]) for n in chain[:-1]], "resume ancestors differ")
    p3.require(lineage["checkpoint"] == chain[-2]["generation"] and
               lineage["checkpoint_sha256"] == chain[-2]["manifest_sha256"], "resume source differs")
    p3.require(lineage["historical_commands"] == _execution_history(suite, info, cell, chain[:-1], device, stage),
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
