"""Account for the separately approved cement phase without changing frozen P3 tools.

The stage owns its budget ledger. The completed ETT suite remains separate: only
positive growth from its approval-bound baseline is charged to the cement phase.
The parent clamps the supplied disk limits to the remaining campaign allowance.
"""
from __future__ import annotations

import json
from pathlib import Path

import p3_budget
from p3_budget import Budget, _tree_bytes


class CementBudget(Budget):
    def __init__(self, stage: Path, approval: dict, target_dir: Path, *, create=False,
                 quality_root: Path):
        raw_suite = approval["suite_path"]
        if not isinstance(raw_suite, str) or not Path(raw_suite).is_absolute():
            raise ValueError("cement suite_path must be an absolute path")
        self.main_suite = Path(raw_suite).resolve()
        stage = Path(stage).resolve()
        target_dir = Path(target_dir).resolve()
        quality_root = Path(quality_root).resolve()
        if str(self.main_suite) != raw_suite or not self.main_suite.is_dir():
            raise ValueError("cement suite_path must name an existing canonical directory")
        if stage.parent != self.main_suite.parent:
            raise ValueError("cement stage must be a sibling of the ETT suite")
        roots = [stage, self.main_suite, target_dir,
                 quality_root / "target/test-artifacts",
                 quality_root / "runs/p2-development",
                 quality_root / "runs/p3-development"]
        for index, root in enumerate(roots):
            if any(root.is_relative_to(other) or other.is_relative_to(root)
                   for other in roots[index + 1:]):
                raise ValueError("cement budget output trees must not overlap")
        self.main_baseline = json.loads(json.dumps(approval["suite_disk_baseline"], allow_nan=False))
        fields = {"file_count", "file_bytes", "allocated_file_bytes", "max_file_bytes"}
        if (not isinstance(self.main_baseline, dict) or set(self.main_baseline) != fields
                or any(type(value) is not int or value < 0 for value in self.main_baseline.values())
                or self.main_baseline["max_file_bytes"] > self.main_baseline["file_bytes"]
                or (self.main_baseline["file_count"] == 0 and any(self.main_baseline.values()))):
            raise ValueError("cement suite_disk_baseline must be a valid _tree_bytes snapshot")
        if create and _tree_bytes(self.main_suite) != self.main_baseline:
            raise RuntimeError("ETT suite changed since the approved cement disk baseline")
        super().__init__(stage, approval, target_dir, create=create, quality_root=quality_root)

    def _inspect(self, *, force=False):
        previous = self.state.get("disk_sample")
        try:
            super()._inspect(force=force)
        finally:
            # Also retain the combined sample if the base refused its own disk use.
            sample = self.state.get("disk_sample")
            if sample is not None and sample is not previous:
                if not self.main_suite.is_dir():
                    raise RuntimeError("approved ETT suite directory disappeared")
                main = _tree_bytes(self.main_suite)
                totals = {}
                growth = {}
                for key in ("file_bytes", "allocated_file_bytes"):
                    growth[key] = max(0, main[key] - self.main_baseline[key])
                    base = sample["suite"][key] + max(
                        0, sample["target"][key] - self.state["target_baseline"][key])
                    base += sum(max(0, sizes[key] - self.state["quality_baseline"][name][key])
                                for name, sizes in sample["quality"].items())
                    totals[key] = base + growth[key]
                used = max(totals.values())
                self.state.update(
                    phase_disk_current_bytes=used,
                    phase_disk_peak_bytes=max(self.state.get("phase_disk_peak_bytes", 0), used),
                    phase_disk_sample=dict(main_suite=main, main_suite_growth=growth,
                                           combined=totals),
                )
                self._accrue()
                self._save()
                if main["max_file_bytes"] > p3_budget.FILE_LIMIT_BYTES:
                    raise RuntimeError("main suite file exceeds the 2 GiB write ceiling")
                if used >= self.approval["disk_stop_bytes"]:
                    raise RuntimeError("cement phase early disk stop reached, including main suite growth")
                reserved = sum(len(item["row"]["gpus"]) for item in self._active.values())
                if self.state["gpu_seconds_used"] >= (
                    self.approval["gpu_seconds"] - reserved * p3_budget.GPU_STOP_RESERVE_SECONDS
                ):
                    raise RuntimeError("aggregate GPU wall-second budget reached its early stop reserve")
