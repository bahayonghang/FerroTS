"""Verify the cement release gates and budget with synthetic, offline receipts."""
import copy
import os
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools/validation"))
import p3_acceptance as p3
import p3_budget
import p3_cement_acceptance as cement
from p3_cement_budget import CementBudget
from p3_reports import d4_rows


GIB = 2**30
KIB = 2**10
GPU = "GPU-test-0"
ETT_ENDED = "2026-12-01T12:00:00+00:00"
REVIEWED = "2026-12-01T13:00:00+00:00"


def matrix_receipts():
    by_engine = {"official": [], "rust": []}
    for engine, dataset, horizon, seed in p3.matrix():
        identity = dict(engine=engine, dataset=dataset, horizon=horizon, seed=seed, model="informer")
        base = 0.4 + tuple(p3.ETT).index(dataset) / 100 + horizon / 1000
        base += p3.SEEDS.index(seed) * (0.03 if horizon == 96 else 0.002)
        if engine == "rust":
            base += 0.004
        scores = {"mse": base, "mae": base * 0.7}
        if engine == "official":
            entry = dict(identity=identity, metrics=scores)
        else:
            entry = dict(identity=identity, evaluation={"metrics": {"standardized": {"overall": scores}}})
        by_engine[engine].append(entry)
    source = {"source_sha256": "matrix-source"}
    rows = by_engine["official"] + by_engine["rust"]
    report = dict(source=source.copy(), complete=True, passed=True, ddof=0, official_runs=48, rust_runs=48,
                  rows=d4_rows(by_engine["official"], by_engine["rust"]))
    return {"source": source}, rows, report


class CementAcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.suite = self.directory / "ett"
        self.suite.mkdir()
        self.stage = self.directory / "ett-cement-stage"
        self.info = dict(approval=dict(disk_bytes=55 * GIB, gpu_uuids=[GPU],
                                       approved_budget_document_sha256="plan-hash"))
        self.approval = dict(format_version=1, phase="cement_and_finalization", status="pending_ett_gate",
                             cement_runs=9, ett_d4_required=32, requires_independent_ett_review=True,
                             gpu_seconds=135 * 3600, disk_bytes=15 * GIB, user_reply="批准继续",
                             reference_plan_sha256="plan-hash")

    def test_independent_d4_accepts_the_complete_matrix_and_rejects_any_changed_result(self):
        info, rows, report = matrix_receipts()
        self.assertEqual(len(rows), 96)
        self.assertEqual(len(report["rows"]), 32)
        cement.verify_d4(info, rows, report)
        for index, row in enumerate(report["rows"]):
            with self.subTest(dataset=row["dataset"], horizon=row["horizon"], metric=row["metric"]):
                changed = copy.deepcopy(report)
                changed["rows"][index]["threshold"] *= 1.01
                with self.assertRaisesRegex(ValueError, "independent D4"):
                    cement.verify_d4(info, rows, changed)

    def test_independent_d4_rejects_duplicate_missing_and_forged_rows(self):
        info, rows, report = matrix_receipts()
        for invalid in (rows[:-1], rows[:-1] + rows[:1]):
            with self.assertRaisesRegex(ValueError, "exact 96 cells"):
                cement.verify_d4(info, invalid, report)
        d4 = report["rows"]
        for invalid in (d4[:-1], d4[:-1] + d4[:1]):
            with self.assertRaisesRegex(ValueError, "complete current matrix"):
                cement.verify_d4(info, rows, report | {"rows": invalid})

        # Rebuild the numerical report from failing raw receipts, then forge the pass flags.
        official = [row for row in rows if row["identity"]["engine"] == "official"]
        rust = copy.deepcopy([row for row in rows if row["identity"]["engine"] == "rust"])
        rust[-1]["evaluation"]["metrics"]["standardized"]["overall"]["mse"] += 1
        failing = d4_rows(official, rust)
        self.assertEqual(sum(not row["passed"] for row in failing), 1)
        forged = report | {"rows": [row | {"passed": True} for row in failing]}
        with self.assertRaisesRegex(ValueError, "independent D4"):
            cement.verify_d4(info, official + rust, forged)

    def test_active_ett_stops_release_before_any_stage_artifact(self):
        p3.write_json(self.suite / "suite.json", {"test": "active ETT"})
        p3.write_json(self.suite / "executor.json", dict(
            phase="ett", status="running", suite_sha256=p3.sha256(self.suite / "suite.json"),
        ))
        approval = self.directory / "approval.json"
        review = self.directory / "review.json"
        with (patch.object(p3, "context", return_value=(self.suite, self.info)),
              patch.object(p3, "checked_gate") as gate,
              patch.object(p3, "require_environment") as environment,
              patch.object(cement, "bind_release") as release,
              self.assertRaisesRegex(ValueError, "ETT must finish successfully")):
            cement.run(self.suite, approval, review)
        gate.assert_not_called()
        environment.assert_not_called()
        release.assert_not_called()
        self.assertFalse(self.stage.exists())

    def test_stage_caps_follow_incremental_and_campaign_limits(self):
        self.info["approval"]["disk_bytes"] = 50 * GIB
        ledger = {"disk_peak_bytes": 48 * GIB}
        for apparent, allocated, debit, stop, cap in ((40, 41, 53, 10, 15), (51, 52, 57, 8, 13)):
            with self.subTest(debit=debit):
                limits = cement.stage_limits(self.approval, self.info, ledger, {
                    "file_bytes": apparent * GIB, "allocated_file_bytes": allocated * GIB,
                })
                self.assertEqual(limits, dict(gpu_seconds=135 * 3600, disk_bytes=cap * GIB,
                                              disk_stop_bytes=stop * GIB,
                                              ett_campaign_disk_debit_bytes=debit * GIB))
        baseline = {"file_bytes": 60 * GIB, "allocated_file_bytes": 60 * GIB}
        with self.assertRaisesRegex(ValueError, "no remaining approved cement disk capacity"):
            cement.stage_limits(self.approval, self.info, ledger, baseline)
        with self.assertRaisesRegex(ValueError, "approval does not cover"):
            cement.stage_limits(self.approval | {"reference_plan_sha256": "other-plan"},
                                self.info, ledger, baseline)

    def test_unbound_or_early_review_is_rejected_before_stage_creation(self):
        approval = self.directory / "approval.json"
        review = self.directory / "review.json"
        p3.write_json(approval, self.approval)
        evidence = {"suite_sha256": "current-suite", "ett_runs": 96, "d4_passed": 32,
                    "ett_ended_utc": ETT_ENDED}
        receipt = dict(format_version=1, reviewer="test reviewer", passed=True,
                       reviewed_at_utc=REVIEWED, evidence=evidence)
        for changes in ({"evidence": evidence | {"suite_sha256": "other-suite"}},
                        {"reviewed_at_utc": "2026-12-01T11:59:59+00:00"}):
            with self.subTest(changes=changes):
                p3.write_json(review, receipt | changes)
                with self.assertRaisesRegex(ValueError, "independent ETT review does not bind"):
                    cement.bind_release(self.stage, self.suite, self.info, approval, review, evidence)
                self.assertFalse(self.stage.exists())

    def test_cement_disk_guard_charges_main_suite_growth_and_stage_files(self):
        self.stage.mkdir()
        target = self.directory / "cargo-build"
        target.mkdir()
        before = self.suite / "ett-only.bin"
        before.write_bytes(b"e" * (128 * KIB))
        stage_file = self.stage / "cement-receipt.bin"
        after = self.suite / "cement-export.bin"
        approval = dict(suite_path=str(self.suite), suite_disk_baseline=p3_budget._tree_bytes(self.suite),
                        gpu_seconds=135 * 3600, gpu_uuids=[GPU], disk_bytes=96 * KIB,
                        disk_stop_bytes=64 * KIB)
        with (patch.object(p3_budget, "_gpu_snapshot", return_value={GPU: []}),
              patch.object(p3_budget, "FREE_FLOOR_BYTES", 0),
              closing(CementBudget(self.stage, approval, target, create=True,
                                   quality_root=self.directory)) as budget):
            stage_file.write_bytes(b"s" * (24 * KIB))
            after.write_bytes(b"c" * (24 * KIB))
            budget.check()
            ledger = p3.read_json(self.stage / "budget.json")
            self.assertEqual(ledger["phase_disk_sample"]["main_suite_growth"]["file_bytes"], 24 * KIB)
            self.assertLess(ledger["phase_disk_current_bytes"], 64 * KIB)

            after.write_bytes(b"c" * (48 * KIB))
            with self.assertRaisesRegex(RuntimeError, "including main suite growth"):
                budget.check()
            ledger = p3.read_json(self.stage / "budget.json")
            self.assertEqual(ledger["status"], "stopped")
            self.assertEqual(ledger["phase_disk_sample"]["main_suite_growth"]["file_bytes"], 48 * KIB)
            self.assertLess(ledger["disk_peak_bytes"], approval["disk_stop_bytes"])
            self.assertGreaterEqual(ledger["phase_disk_peak_bytes"], approval["disk_stop_bytes"])
            self.assertLess(ledger["phase_disk_peak_bytes"], approval["disk_bytes"])
        self.assertEqual(before.stat().st_size, 128 * KIB)
        self.assertEqual(after.stat().st_size, 48 * KIB)

    def cement_receipts(self):
        rows = []
        commands = []

        def receipt(label):
            command = dict(label=label, pgid=len(commands) + 100, status="finished", returncode=0)
            commands.append(command)
            return {"budget": command.copy()}

        for cell in p3.matrix(cement=True):
            key = p3.key_for(*cell)
            row = dict(identity=dict(zip(("engine", "dataset", "horizon", "seed"), cell)),
                       receipts=[receipt(key + "-train"), receipt(key + "-evaluate")])
            rows.append(row)
        return rows, commands, receipt("private-export"), receipt("final-quality-python")

    def write_cement_entries(self, rows):
        entries = self.suite / "entries"
        entries.mkdir()
        for row in rows:
            identity = row["identity"]
            key = p3.key_for(identity["engine"], identity["dataset"], identity["horizon"], identity["seed"])
            p3.write_json(entries / (key + ".json"), row)

    def test_cement_entries_and_stage_receipts_bind_to_the_budget(self):
        rows, commands, export, quality = self.cement_receipts()
        self.write_cement_entries(rows)
        budget = Mock(state={"commands": commands})
        entry_hashes = cement.cement_entry_hashes(self.suite, rows, budget, [export, quality])
        self.assertEqual(len(entry_hashes), 9)
        self.assertEqual(entry_hashes, {
            path.name: p3.sha256(path) for path in (self.suite / "entries").glob("*.json")
        })
        for receipt in (rows[-1]["receipts"][0], export, quality):
            with self.subTest(label=receipt["budget"]["label"]):
                with patch.dict(receipt["budget"], pgid=999):
                    with self.assertRaisesRegex(ValueError, "receipt differs from the phase ledger"):
                        cement.cement_entry_hashes(self.suite, rows, budget, [export, quality])

    def test_success_dispatches_nine_cement_cells_and_keeps_ett_report(self):
        self.info.update(environment={"physical_gpus": [GPU]}, data={})
        target = self.directory / "cargo-build"
        approval = self.directory / "approval.json"
        review = self.directory / "review.json"
        p3.write_json(approval, self.approval)
        evidence = {"suite_sha256": "current-suite", "ett_runs": 96, "d4_passed": 32,
                    "ett_ended_utc": ETT_ENDED}
        p3.write_json(review, dict(format_version=1, reviewer="test reviewer", passed=True,
                                  reviewed_at_utc=REVIEWED, evidence=evidence))
        p3.write_json(self.suite / "budget.json", dict(target_dir=str(target), disk_peak_bytes=4 * GIB))
        original_d4 = self.suite / "d4.json"
        original_d4.write_bytes(b"frozen ETT D4 report")
        p3.write_json(self.suite / "recompute.json", {"passed": True})
        p3.write_json(self.suite / "final-quality.json", {"passed": True})
        cement_rows, commands, export, quality_check = self.cement_receipts()
        rows = [{"identity": {"dataset": "ETTh1"}}] * 96 + cement_rows
        budget = Mock(state={"commands": commands})

        def open_budget(stage, release, target_dir, *, create, quality_root):
            self.assertEqual((stage, target_dir, create), (self.stage, target, True))
            p3.write_json(stage / "budget.json", {"status": "ready", "approval": release})
            return budget

        def write_reports(directory, _info, _rows, *, docs_dir):
            self.assertEqual(directory, self.stage)
            self.assertEqual(docs_dir, self.stage / "reports")
            for name in ("d4.json", "cement.json", "performance.json"):
                p3.write_json(directory / name, {"passed": True})
            return {"passed": True, "cement": {"rows": [{}] * 108}}

        with (patch.dict(os.environ, CARGO_TARGET_DIR=str(target)),
              patch.object(p3, "context", return_value=(self.suite, self.info)),
              patch.object(cement, "ett_evidence", return_value=evidence),
              patch.object(p3, "require_environment"),
              patch.object(p3, "gpu_inventory", return_value=[GPU]),
              patch.object(cement.p3_cement_budget, "CementBudget", side_effect=open_budget),
              patch.object(p3, "run_matrix", side_effect=lambda *_: self.write_cement_entries(cement_rows)) as dispatch,
              patch.object(cement.p3_ett_continue, "entries", return_value=rows),
              patch.object(p3, "recompute", return_value={"result": {"passed": True},
                                                        "receipts": [export]}) as recompute,
              patch.object(p3, "quality", return_value={"counts": {}, "receipts": [quality_check]}) as quality,
              patch.object(cement, "write_reports", side_effect=write_reports) as reports,
              patch.object(p3, "checked_gate")):
            cement.run(self.suite, approval, review)
        cells = p3.matrix(cement=True)
        self.assertEqual(len(cells), 9)
        self.assertTrue(all(engine == "rust" and dataset == "cement" for engine, dataset, _, _ in cells))
        dispatch.assert_called_once_with(self.suite, self.info, cells, budget)
        recompute.assert_called_once_with(self.suite, self.info, rows, budget)
        quality.assert_called_once_with(self.suite, self.info, "final-quality", budget)
        reports.assert_called_once_with(self.stage, self.info, rows, docs_dir=self.stage / "reports")
        self.assertEqual(original_d4.read_bytes(), b"frozen ETT D4 report")
        final = p3.read_json(self.stage / "cement-final.json")
        self.assertEqual((final["ett_runs"], final["d4_passed"], final["cement_runs"]), (96, 32, 9))
        self.assertEqual(len(final["cement_entry_sha256"]), 9)
        self.assertEqual(final["budget_sha256"], p3.sha256(self.stage / "budget.json"))
        self.assertIs(final["independent_final_review_pending"], True)
        self.assertEqual(p3.read_json(self.stage / "executor.json")["status"],
                         "passed_pending_independent_final_review")
        self.assertFalse((self.suite / "final.json").exists())


if __name__ == "__main__":
    unittest.main()
