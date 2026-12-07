#!/usr/bin/env bash
# Resume the existing P3 cement stage with its original Linux CUDA identity.
set -euo pipefail
if [[ "$#" != 1 ]]; then
    printf 'Usage: %s <frozen P3 ETT suite>\n' "$0" >&2
    exit 2
fi
cement_root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$cement_root"
cement_suite="$1"
umask 077
cement_contract=$(python3 - "$cement_suite" <<'PY'
import json
from pathlib import Path
import sys

root = (Path.cwd() / "runs/p3-acceptance").resolve()
suite = Path(sys.argv[1]).resolve()
if suite.parent != root:
    raise SystemExit("expected a frozen P3 acceptance suite")
stage = suite.with_name(suite.name + "-cement-stage")
frozen = json.loads((suite / "suite.json").read_bytes())
ett = json.loads((suite / "budget.json").read_bytes())
cement = json.loads((stage / "budget.json").read_bytes())
if ett["approval"] != frozen["approval"] or cement["target_dir"] != ett["target_dir"]:
    raise SystemExit("frozen P3 run identity differs")
print(",".join(frozen["approval"]["gpu_uuids"]))
print(ett["target_dir"])
print(frozen["approval"]["precision_environment"]["LD_LIBRARY_PATH"])
PY
)
mapfile -t cement_values <<<"$cement_contract"
[[ "${#cement_values[@]}" == 3 ]]
export RUSTUP_AUTO_INSTALL=0 RUSTUP_TOOLCHAIN=1.98.0
RUSTC=$(rustup which --toolchain 1.98.0 rustc)
RUSTDOC=$(rustup which --toolchain 1.98.0 rustdoc)
export RUSTC RUSTDOC
export CUDA_PATH=/usr/local/cuda-12.9 CARGO_TARGET_DIR="${cement_values[1]}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${cement_values[0]}"
export PATH="$CUDA_PATH/bin:$PATH" LD_LIBRARY_PATH="${cement_values[2]}"
export CARGO_NET_OFFLINE=true UV_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
exec uv run --frozen --project tools/reference python tools/validation/p3_cement_continue.py --suite "$cement_suite"
