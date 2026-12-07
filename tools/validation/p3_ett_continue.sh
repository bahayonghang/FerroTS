#!/usr/bin/env bash
# Run the existing frozen Linux CUDA suite after restart, with its original device mapping.
set -euo pipefail
if [[ "$#" != 1 ]]; then
    printf 'Usage: %s <frozen P3 ETT suite>\n' "$0" >&2
    exit 2
fi
p3_root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$p3_root"
p3_suite="$1"
umask 077
p3_contract=$(python3 - "$p3_suite" <<'PY'
import json
from pathlib import Path
import sys

root = Path.cwd()
suite = (root / sys.argv[1]).resolve()
if not suite.is_relative_to(root / "runs/p3-acceptance") or suite == root / "runs/p3-acceptance":
    raise SystemExit("expected a frozen P3 acceptance suite")
info = json.loads((suite / "suite.json").read_text())
ledger = json.loads((suite / "budget.json").read_text())
if ledger["approval"] != info["approval"]:
    raise SystemExit("frozen budget approval differs")
print(",".join(info["approval"]["gpu_uuids"]))
print(ledger["target_dir"])
print(info["approval"]["precision_environment"]["LD_LIBRARY_PATH"])
PY
)
mapfile -t p3_values <<<"$p3_contract"
[[ "${#p3_values[@]}" == 3 ]]
export RUSTUP_AUTO_INSTALL=0 RUSTUP_TOOLCHAIN=1.98.0
RUSTC=$(rustup which --toolchain 1.98.0 rustc)
RUSTDOC=$(rustup which --toolchain 1.98.0 rustdoc)
export RUSTC RUSTDOC
export CUDA_PATH=/usr/local/cuda-12.9 CARGO_TARGET_DIR="${p3_values[1]}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${p3_values[0]}"
export PATH="$CUDA_PATH/bin:$PATH" LD_LIBRARY_PATH="${p3_values[2]}"
export CARGO_NET_OFFLINE=true UV_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
exec uv run --frozen --project tools/reference python tools/validation/p3_ett_continue.py run --suite "$p3_suite"
