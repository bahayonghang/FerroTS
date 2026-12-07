"""Release the approved P3 cement phase after independent ETT verification."""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import itertools
import json
import math
import os
from pathlib import Path
import signal

import p3_acceptance as p3
import p3_cement_budget
import p3_ett_continue
import p3_ett_recovery
from p3_budget import _tree_bytes
from p3_reports import write_reports

GIB = 2**30
CEMENT_GPU_SECONDS = 135 * 3600
CONTROLLER_FILES = (Path(__file__).resolve(), Path(p3_cement_budget.__file__).resolve(),
                    Path(p3_ett_recovery.__file__).resolve(),
                    Path(p3_ett_continue.__file__).resolve(),
                    Path(__file__).resolve().parent / "tests/test_p3_cement_acceptance.py")


def verify_d4(info, rows, report):
    """Recompute the frozen D4 using an independent population-variance calculation."""
    identities = [(r["identity"]["engine"], r["identity"]["dataset"],
                   r["identity"]["horizon"], r["identity"]["seed"]) for r in rows]
    p3.require(len(identities) == len(set(identities)) and set(identities) == set(p3.matrix()),
               "ETT matrix does not contain the exact 96 cells")
    by_cell = dict(zip(identities, rows))
    comparisons = list(itertools.product(p3.ETT, p3.HORIZONS, ("mse", "mae")))
    by_metric = {(r["dataset"], r["horizon"], r["metric"]): r for r in report["rows"]}
    p3.require(report["complete"] is True and report["passed"] is True and report["ddof"] == 0
               and report["source"]["source_sha256"] == info["source"]["source_sha256"]
               and report["official_runs"] == report["rust_runs"] == 48
               and len(report["rows"]) == len(comparisons) == 32 and set(by_metric) == set(comparisons),
               "D4 report does not bind the complete current matrix")
    for name, horizon, metric in comparisons:
        row = by_metric[name, horizon, metric]
        official = [by_cell["official", name, horizon, seed]["metrics"][metric] for seed in p3.SEEDS]
        rust = [by_cell["rust", name, horizon, seed]["evaluation"]["metrics"]["standardized"]["overall"][metric]
                for seed in p3.SEEDS]
        mean_o, mean_r = (math.fsum(values) / len(values) for values in (official, rust))
        std_o, std_r = (math.sqrt(math.fsum((value - mean)**2 for value in values) / len(values))
                        for values, mean in ((official, mean_o), (rust, mean_r)))
        threshold = max(2 * std_o, 0.02 * abs(mean_o))
        difference = abs(mean_r - mean_o)
        expected = dict(official_mean=mean_o, official_std=std_o, rust_mean=mean_r,
                        rust_std=std_r, threshold=threshold, difference=difference)
        p3.require(row["official"] == official and row["rust"] == rust and row["passed"] is True
                   and difference <= threshold
                   and all(math.isclose(row[k], value, rel_tol=1e-12, abs_tol=1e-15)
                           for k, value in expected.items()),
                   f"independent D4 failed or differs for {name}/H{horizon} {metric}")


def ett_evidence(suite, info):
    suite_sha = p3.sha256(suite / "suite.json")
    owner = p3.read_json(suite / "executor.json")
    p3.require(owner["phase"] == "ett" and owner["status"] == "ett_passed_pending_independent_review"
               and owner["suite_sha256"] == suite_sha and owner.get("ended_utc"),
               "ETT must finish successfully before cement")
    for name in ("preflight", "initial-quality", "data-gate"):
        p3.checked_gate(suite, info, name)
    gate = p3.checked_gate(suite, info, "ett-final")
    d4 = suite / "d4.json"
    p3.require(gate["ett_runs"] == 96 and gate["d4_passed"] == 32 and gate["cement_runs"] == 0
               and str(d4) in gate["artifacts"], "ETT completion receipt does not bind D4 32/32")
    paths = {path.name: path for path in (suite / "entries").glob("*.json")
             if not path.name.startswith("rust-cement-")}
    p3.require(set(paths) == {p3.key_for(*cell) + ".json" for cell in p3.matrix()},
               "ETT entry filenames differ from the frozen matrix")
    verified = {}
    for name, path in sorted(paths.items()):
        row = p3.read_json(path)
        identity = row["identity"]
        cell = (identity["engine"], identity["dataset"], identity["horizon"], identity["seed"])
        p3.require(name == p3.key_for(*cell) + ".json", "ETT filename and identity differ")
        p3_ett_continue.verify_entry(row, suite, info)
        verified[name] = row
    verify_d4(info, list(verified.values()), p3.read_json(d4))
    ledger_path = suite / "budget.json"
    ledger = p3.read_json(ledger_path)
    recovered = p3_ett_recovery.validate_recovery_history(suite, ledger)
    p3.require(ledger["approval"] == info["approval"] and ledger["status"] == "ready"
               and all(index in recovered or (row["status"] == "finished" and row["returncode"] is not None)
                       for index, row in enumerate(ledger["commands"]))
               and ledger["gpu_seconds_used"] < info["approval"]["gpu_seconds"]
               and ledger["disk_peak_bytes"] <= info["approval"]["disk_bytes"],
               "ETT budget is unsettled, differs, or exceeded its ceiling")
    commands = {(row["label"], row["pgid"], row["start_ticks"]): row for row in ledger["commands"]
                if "pgid" in row and "start_ticks" in row}
    for name, row in verified.items():
        for receipt in row["receipts"]:
            command = receipt["budget"]
            key = (command["label"], command["pgid"], command["start_ticks"])
            p3.require(command["status"] == "finished" and command["returncode"] == 0
                       and commands.get(key) == command, f"ETT receipt differs from the ledger: {name}")
    return dict(suite_sha256=suite_sha, ett_final_sha256=p3.sha256(suite / "ett-final.json"),
                d4_sha256=p3.sha256(d4), ledger_sha256=p3.sha256(ledger_path),
                entry_sha256={name: p3.sha256(path) for name, path in sorted(paths.items())},
                ett_ended_utc=owner["ended_utc"], ett_runs=len(verified), d4_passed=32)


def stage_limits(approval, info, ett_ledger, suite_baseline):
    """Use both the approved incremental caps and conservative ETT campaign debits."""
    p3.require(approval["format_version"] == 1 and approval["phase"] == "cement_and_finalization"
               and approval["status"] == "pending_ett_gate" and approval["cement_runs"] == 9
               and approval["ett_d4_required"] == 32 and approval["requires_independent_ett_review"] is True
               and approval["gpu_seconds"] == CEMENT_GPU_SECONDS and approval["disk_bytes"] == 15 * GIB
               and approval["user_reply"].strip()
               and approval["reference_plan_sha256"] == info["approval"]["approved_budget_document_sha256"],
               "approval does not cover the approved cement phase")
    retained = max(suite_baseline["file_bytes"], suite_baseline["allocated_file_bytes"])
    ett_cap = info["approval"]["disk_bytes"]
    p3.require(0 < ett_cap <= 55 * GIB, "invalid ETT campaign allowance")
    earlier_debit = 55 * GIB - ett_cap
    ett_peak = earlier_debit + max(ett_ledger["disk_peak_bytes"], retained)
    disk_bytes = min(approval["disk_bytes"], 70 * GIB - ett_peak)
    disk_stop_bytes = min(10 * GIB, 65 * GIB - ett_peak)
    p3.require(0 < disk_stop_bytes < disk_bytes, "no remaining approved cement disk capacity")
    return dict(gpu_seconds=approval["gpu_seconds"], disk_bytes=disk_bytes,
                disk_stop_bytes=disk_stop_bytes, ett_campaign_disk_debit_bytes=ett_peak)


def bind_release(stage, suite, info, approval_path, review_path, evidence):
    approval, review = p3.read_json(approval_path), p3.read_json(review_path)
    p3.require(review["format_version"] == 1 and review["passed"] is True
               and review["reviewer"].strip() and review["evidence"] == evidence
               and dt.datetime.fromisoformat(review["reviewed_at_utc"]) >=
               dt.datetime.fromisoformat(evidence["ett_ended_utc"]),
               "independent ETT review does not bind this completed suite")
    frozen = dict(suite_path=str(suite), phase="cement_and_finalization", cement_runs=9,
                  gpu_uuids=info["approval"]["gpu_uuids"], evidence=evidence,
                  conditional_approval_path=str(approval_path.resolve()),
                  conditional_approval_sha256=p3.sha256(approval_path), review_path=str(review_path.resolve()),
                  review_sha256=p3.sha256(review_path),
                  controller_inputs=p3.artifacts(CONTROLLER_FILES))
    new = not stage.exists()
    if new:
        p3.require(not list((suite / "entries").glob("rust-cement-*.json")),
                   "cement entries already exist without the phase ledger")
        baseline = _tree_bytes(suite)
    else:
        existing = p3.read_json(stage / "release.json")
        baseline = existing["suite_disk_baseline"]
    limits = stage_limits(approval, info, p3.read_json(suite / "budget.json"), baseline)
    release = dict(frozen, **limits, suite_disk_baseline=baseline)
    if new:
        stage.mkdir(mode=0o700)
        p3.write_json(stage / "release.json", release)
    else:
        p3.require(existing == release and (stage / "budget.json").is_file(),
                   "cement release/tool identity or budget history changed")
    return release, new


def cement_entry_hashes(suite, rows, budget, stage_receipts):
    expected = {p3.key_for(*cell) + ".json" for cell in p3.matrix(cement=True)}
    cement = [row for row in rows if row["identity"]["dataset"] == "cement"]
    ledger = {(row["label"], row["pgid"]): row for row in budget.state["commands"]}
    receipts = [receipt for row in cement for receipt in row["receipts"]] + stage_receipts
    for receipt in receipts:
        command = receipt["budget"]
        p3.require(command["status"] == "finished" and command["returncode"] == 0
                   and ledger.get((command["label"], command["pgid"])) == command,
                   "cement receipt differs from the phase ledger")
    entries = {path.name: p3.sha256(path) for path in (suite / "entries").glob("rust-cement-*.json")}
    p3.require(len(cement) == 9 and set(entries) == expected,
               "cement entries do not match the nine approved cells")
    return entries


def run(suite, approval, review):
    suite, info = p3.context(suite)
    stage = suite.with_name(suite.name + "-cement-stage")
    with (suite / "executor.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("an ETT or cement executor still owns this suite") from error
        evidence = ett_evidence(suite, info)
        p3.require(not (stage / "cement-final.json").exists(), "cement phase already finalized")
        target_dir = Path(os.environ["CARGO_TARGET_DIR"]).resolve()
        p3.require(str(target_dir) == p3.read_json(suite / "budget.json")["target_dir"],
                   "CUDA build target differs from ETT")
        p3.require_environment()
        p3.require(p3.gpu_inventory(info["approval"]) == info["environment"]["physical_gpus"],
                   "frozen physical GPU environment differs")
        for name, digest in info["data"].items():
            p3.require(p3.sha256(p3.ROOT / name) == digest, f"frozen dataset fingerprint changed: {name}")
        release, new = bind_release(stage, suite, info, approval, review, evidence)
        owner = dict(phase="cement_and_finalization", status="running", pid=os.getpid(),
                     started_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                     suite_sha256=evidence["suite_sha256"])
        budget = None
        try:
            p3.write_json(stage / "executor.json", owner)
            budget = p3_cement_budget.CementBudget(stage, release, target_dir,
                                                  create=new, quality_root=p3.ROOT)
            p3.run_matrix(suite, info, p3.matrix(cement=True), budget)
            rows = p3_ett_continue.entries(suite, info)
            p3.require(len(rows) == 105, "the combined ETT and cement matrix is incomplete")
            recomputed = p3.recompute(suite, info, rows, budget)
            quality = p3.quality(suite, info, "final-quality", budget)
            entry_hashes = cement_entry_hashes(suite, rows, budget, recomputed["receipts"] + quality["receipts"])
            reports = write_reports(stage, info, rows, docs_dir=stage / "reports")
            p3.require(reports["passed"] and len(reports["cement"]["rows"]) == 108,
                       "combined report or cement coverage is incomplete")
            p3.context(suite)
            p3.verify_artifacts(release["controller_inputs"])
            p3.checked_gate(suite, info, "ett-final")
            budget.check()
            stage_reports = [stage / name for name in ("d4.json", "cement.json", "performance.json")]
            result = dict(passed=True, independent_final_review_pending=True,
                          suite_path=str(suite), suite_sha256=evidence["suite_sha256"],
                          reports_path=str(stage / "reports"), ett_runs=96, d4_passed=32, cement_runs=9,
                          cement_metrics=len(reports["cement"]["rows"]), recompute=recomputed["result"],
                          quality=quality["counts"], cement_entry_sha256=entry_hashes,
                          release_sha256=p3.sha256(stage / "release.json"), budget_sha256="0" * 64,
                          artifacts=p3.artifacts([suite / "recompute.json", suite / "final-quality.json",
                                                 *stage_reports, *sorted((stage / "reports").glob("*.md"))]))
            pending = stage / "cement-final.json.pending"
            p3.write_json(pending, result)
            budget.check()
            result["budget_sha256"] = p3.sha256(stage / "budget.json")
            p3.write_json(pending, result)
            pending.replace(stage / "cement-final.json")
            owner["status"] = "passed_pending_independent_final_review"
        except BaseException as error:
            owner.update(status="failed", error=f"{type(error).__name__}: {error}")
            if budget is not None:
                budget.cancel(owner["error"])
            raise
        finally:
            try:
                if budget is not None:
                    budget.close()
            finally:
                owner["ended_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
                p3.write_json(stage / "executor.json", owner)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit-ett", "run"))
    parser.add_argument("--suite", required=True)
    parser.add_argument("--review", type=Path, required=True, help="independent ETT review output or input")
    parser.add_argument("--reviewer", help="identity of the independent ETT reviewer")
    parser.add_argument("--approval", type=Path, help="conditional cement approval receipt")
    args = parser.parse_args()
    if args.action == "audit-ett":
        if not args.reviewer or not args.reviewer.strip():
            parser.error("audit-ett requires the independent reviewer identity")
        suite, info = p3.context(args.suite)
        review = args.review.resolve()
        p3.require(review.is_relative_to(p3.ROOT / "runs/p3-development"),
                   "review output must be in ignored P3 development evidence")
        evidence = ett_evidence(suite, info)
        with review.open("x", encoding="utf-8") as handle:
            json.dump(dict(format_version=1, reviewer=args.reviewer, passed=True, evidence=evidence,
                           reviewed_at_utc=dt.datetime.now(dt.timezone.utc).isoformat()),
                      handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
    else:
        if args.approval is None:
            parser.error("run requires the conditional cement approval receipt")

        def interrupt(signum, _frame):
            raise KeyboardInterrupt(f"received signal {signum}")

        signal.signal(signal.SIGTERM, interrupt)
        run(args.suite, args.approval, args.review)


if __name__ == "__main__":
    main()
