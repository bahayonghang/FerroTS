"""Verify paired RNG evidence alongside the formal WaveForM ETT protocol."""
from __future__ import annotations

import hashlib
from pathlib import Path
import struct

from p1_acceptance import read_json, require, sha256
from waveform_ett_results import BATCH, MAX_EPOCHS, verify_cell

PROTOCOL = "ett-lsf-v1-paired-rng-v1"
SAMPLING_POLICY = "pytorch-five-draws-per-epoch-v1"
DROPOUT_SITE_VERSION = 1


def _digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _read_plan(path, cell, source):
    plan = read_json(path)
    plan_sha = sha256(path)
    identity = {name: cell[name] for name in ("data_sha256", "config_sha256", "exporter_sha256", "source_sha256")}
    require(plan_sha == cell["rng_plan_sha256"] and plan["format_version"] == 1
            and all(plan[name] == cell[name] for name in ("dataset", "horizon", "seed"))
            and plan["train_windows"] == cell["counts"][0]
            and plan["identity"] == dict(identity, protocol=PROTOCOL)
            and identity["source_sha256"] == source["rust"] and all(map(_digest, identity.values())),
            "paired RNG plan identity differs from the frozen cell")
    orders = plan["epoch_orders"]
    require(set(orders) == {str(i) for i in range(1, MAX_EPOCHS + 1)}
            and all(map(_digest, orders.values()))
            and plan["first_epoch"]["order_sha256"] == orders["1"]
            and _digest(plan["first_epoch"]["masks_sha256"]), "paired RNG plan epoch anchors differ")
    for name in ("initial", "post_init"):
        artifact = plan[name]
        path = Path(artifact["path"])
        require(path.is_absolute() and _digest(artifact["sha256"]) and sha256(path) == artifact["sha256"],
                f"paired RNG plan {name} artifact differs")
    post_init = read_json(Path(plan["post_init"]["path"]))
    require(post_init["format_version"] == 1 and post_init["algorithm"] == "mt19937-pytorch-cpu-v1"
            and type(post_init["index"]) is int and 0 <= post_init["index"] <= 624
            and len(post_init["words"]) == 624
            and all(type(word) is int and 0 <= word < 2**32 for word in post_init["words"]),
            "paired RNG post-init state is invalid")
    return plan, plan_sha, post_init


def _verify_order(path, digest, windows, epoch):
    payload = path.read_bytes()
    require(len(payload) == windows * 8 and hashlib.sha256(payload).hexdigest() == digest,
            f"paired Python order payload differs at epoch {epoch}")
    permutation = {word for (word,) in struct.iter_unpack("<Q", payload)}
    require(len(permutation) == windows and max(permutation) < windows,
            f"paired Python order does not permute all train windows at epoch {epoch}")


def _verify_masks(path, digest, full_bytes, tail_bits, epoch):
    payload = path.read_bytes()
    require(len(payload) == full_bytes + sum((bits + 7) // 8 for bits in tail_bits)
            and hashlib.sha256(payload).hexdigest() == digest,
            f"paired Python mask payload differs at epoch {epoch}")
    end = full_bytes
    for bits in tail_bits:
        end += (bits + 7) // 8
        used = bits % 8
        require(used == 0 or payload[end - 1] >> used == 0,
                f"paired Python mask has invalid tail padding at epoch {epoch}")


def _verify_python_rng(directory, cell, config, result, plan, plan_sha, plan_path):
    receipt = read_json(directory / "receipt.json")
    evidence = receipt["paired_rng"]
    require(receipt["paired_rng_plan_sha256"] == plan_sha
            and Path(receipt["paired_rng_plan_path"]) == plan_path
            and sha256(directory / "rng-plan.json") == plan_sha
            and evidence["identity"] == plan["identity"]
            and evidence["initial_sha256"] == plan["initial"]["sha256"]
            and evidence["post_init_sha256"] == plan["post_init"]["sha256"]
            and evidence["exporter_sha256"] == plan["identity"]["exporter_sha256"]
            and Path(evidence["exporter_path"]).is_absolute()
            and evidence["resume_supported"] is False
            and evidence["checkpoint_shuffle_rng"] == "placeholder_not_used",
            "paired Python RNG receipt differs from the frozen plan")
    rng = directory / "rng"
    require(sha256(rng / "initial.safetensors") == plan["initial"]["sha256"]
            and sha256(rng / "post-init.json") == plan["post_init"]["sha256"],
            "paired Python initialization artifacts differ")
    windows = plan["train_windows"]
    batches = (windows + BATCH - 1) // BATCH
    tail = windows - (batches - 1) * BATCH
    lookback, levels = config["window"]["lookback"], config["model"]["levels"]
    require((lookback, levels, cell["channels"]) == (96, 3, 7), "paired Python mask layout differs")
    bands = (12, 48, 24, 12)
    full_bytes = (batches - 1) * sum(BATCH * cell["channels"] * band // 8 for band in bands)
    tail_bits = [tail * cell["channels"] * band for band in bands]
    masks_bytes = full_bytes + sum((bits + 7) // 8 for bits in tail_bits)
    epochs = read_json(directory / "epochs.json")
    for prefix, suffix in (("order", "bin"), ("masks", "bin"), ("export", "json")):
        expected = {f"{prefix}-{i}.{suffix}" for i in range(1, result["epochs"] + 1)}
        require({path.name for path in rng.glob(f"{prefix}-*.{suffix}")} == expected,
                f"paired Python {prefix} evidence epoch coverage differs")
    for i, row in enumerate(epochs, 1):
        order_sha = plan["epoch_orders"][str(i)]
        masks_sha = row["masks_sha256"]
        require(row["order_sha256"] == order_sha and _digest(masks_sha)
                and (i != 1 or masks_sha == plan["first_epoch"]["masks_sha256"])
                and row["masks_bytes"] == masks_bytes and row["next_forward_id"] == i * batches,
                f"paired Python RNG accounting differs at epoch {i}")
        exported = read_json(rng / f"export-{i}.json")
        require(exported == dict(epoch=i, horizon=cell["horizon"], seed=cell["seed"], train_windows=windows,
                                 next_forward_id=i * batches, order_sha256=order_sha, masks_sha256=masks_sha,
                                 masks_bytes=masks_bytes), f"paired Python generator receipt differs at epoch {i}")
        _verify_order(rng / f"order-{i}.bin", order_sha, windows, i)
        _verify_masks(rng / f"masks-{i}.bin", masks_sha, full_bytes, tail_bits, i)


def _verify_rust_rng(directory, cell, result, plan, post_init):
    windows = plan["train_windows"]
    batches = (windows + BATCH - 1) // BATCH
    settlement = read_json(directory / "train-summary.json")["epochs"]
    expected_epochs = {result["best_epoch"], result["epochs"]}
    checked = set()
    for path in (directory / "checkpoints").iterdir():
        manifest = read_json(path / "manifest.json")
        state = read_json(path / "trainer-state.json")
        rng = read_json(path / "rng-state.json")
        epoch = manifest["epoch"]
        require(epoch in expected_epochs and epoch not in checked, "paired Rust checkpoint epoch coverage differs")
        checked.add(epoch)
        completed = epoch == result["epochs"]
        order_epoch = epoch if completed else epoch + 1
        # Rust rebuilds the next order before saving a nonterminal generation.
        require(state["phase"] == ("complete" if completed else "train") and state["epoch"] == order_epoch
                and state["next_batch_offset"] == (windows if completed else 0)
                and state["order_sha256"] == plan["epoch_orders"][str(order_epoch)]
                and state["epochs"] == settlement[:epoch]
                and state["next_forward_id"] == state["global_optimizer_step"] == epoch * batches,
                f"paired Rust order or boundary differs at checkpoint epoch {epoch}")
        require(rng == dict(format_version=1, sampling_policy=SAMPLING_POLICY, seed=cell["seed"],
                            post_init=post_init, next_forward_id=epoch * batches,
                            dropout_site_version=DROPOUT_SITE_VERSION)
                and manifest["training"]["rng_version"] == 1
                and manifest["training"]["dropout_site_version"] == DROPOUT_SITE_VERSION,
                f"paired Rust RNG state differs at checkpoint epoch {epoch}")
    require(checked == expected_epochs, "paired Rust checkpoint RNG evidence is incomplete")


def verify_paired_cell(engine, directory, cell, config, expected_source, rng_plan_path):
    """Validate the frozen pairing and return the formal standardized metrics."""
    directory, plan_path = Path(directory), Path(rng_plan_path).resolve()
    result = verify_cell(engine, directory, cell, config, expected_source)
    plan, plan_sha, post_init = _read_plan(plan_path, cell, expected_source)
    if engine == "python":
        _verify_python_rng(directory, cell, config, result, plan, plan_sha, plan_path)
    else:
        _verify_rust_rng(directory, cell, result, plan, post_init)
    return result
