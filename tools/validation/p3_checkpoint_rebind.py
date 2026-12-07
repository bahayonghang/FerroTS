"""Audited portability copy for volatile CUDA total-memory reporting only.

Original checkpoint metadata is never rewritten. The copy is an explicitly
labelled runtime adapter, not a claim about the historical training environment.
Native resume still validates every environment field against its current runtime.
"""
from __future__ import annotations

import copy
import ctypes
import datetime as dt
import json
import os
from pathlib import Path
import shutil
import uuid

import p3_acceptance as p3

FIELD = "gpu_memory_bytes"


def probe(info):
    """Read CUDA Driver identities without creating a context or allocating tensors."""
    cuda = ctypes.CDLL("libcuda.so.1")
    def call(name, types, *args):
        function = getattr(cuda, name)
        function.argtypes, function.restype = types, ctypes.c_int
        p3.require(function(*args) == 0, "CUDA portability probe failed: " + name)
    call("cuInit", [ctypes.c_uint], 0)
    version = ctypes.c_int()
    call("cuDriverGetVersion", [ctypes.POINTER(ctypes.c_int)], ctypes.byref(version))
    devices = []
    for index, expected in enumerate(info["approval"]["gpu_uuids"]):
        device, total = ctypes.c_int(), ctypes.c_size_t()
        identifier = (ctypes.c_ubyte * 16)()
        call("cuDeviceGet", [ctypes.POINTER(ctypes.c_int), ctypes.c_int], ctypes.byref(device), index)
        call("cuDeviceGetUuid", [ctypes.c_void_p, ctypes.c_int], ctypes.byref(identifier), device)
        call("cuDeviceTotalMem_v2", [ctypes.POINTER(ctypes.c_size_t), ctypes.c_int], ctypes.byref(total), device)
        observed = "GPU-" + str(uuid.UUID(bytes=bytes(identifier)))
        p3.require(observed == expected, "CUDA logical/physical UUID mapping changed")
        devices.append(dict(logical_index=index, uuid=observed, gpu_memory_bytes=str(total.value)))
    return dict(method="CUDA Driver cuInit/cuDeviceGet/cuDeviceGetUuid/cuDeviceTotalMem_v2",
                tensors_allocated=False, cuda_driver_api=str(version.value), devices=devices,
                utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                cuda_device_order=os.environ.get("CUDA_DEVICE_ORDER"))


def _bounded(before, after):
    p3.require(str(int(before)) == before and str(int(after)) == after, "invalid total-memory measurement")
    old, new = int(before), int(after)
    p3.require(old > 0 and new > 0, "CUDA total-memory observation must be positive")


def _check_payloads(path, manifest):
    for name, item in manifest["files"].items():
        p3.require((path / name).resolve().parent == path, "checkpoint payload escapes generation")
        p3.verify_artifacts({str(path / name): item})


def _expected(original, after, environment_record):
    expected = copy.deepcopy(original)
    expected["provenance"]["environment"][FIELD] = after
    expected["files"]["environment.json"] = environment_record
    return expected


def verify(run, suite):
    """Validate exactly the permitted metadata difference; return logical source."""
    run, suite = Path(run), Path(suite)
    p3.require(run.resolve() == run and run.parent == suite / "rust" and run.name.startswith("rebind-"),
               "portability copy outside suite")
    proof = p3.read_json(run / "checkpoint-rebind.json")
    p3.require(proof["format_version"] == 1 and proof["field"] == FIELD,
               "unsupported checkpoint portability proof")
    p3.verify_artifacts(proof["original_artifacts"])
    p3.verify_artifacts(proof["adapted_artifacts"])
    source = Path(proof["original_checkpoint"])
    p3.require(source.resolve() == source and source.parent.name == "checkpoints"
               and source.parent.parent.parent == suite / "rust" and source.parent.parent != run,
               "invalid logical checkpoint source")
    state = p3.read_json(source / "trainer-state.json")
    names = {source.name, state["best_generation"]}
    p3.require(set(proof["generations"]) == names and None not in names,
               "portability copy must contain exact last and inherited best")
    observed = proof["probe"]
    p3.require(observed["tensors_allocated"] is False and observed["method"] ==
               "CUDA Driver cuInit/cuDeviceGet/cuDeviceGetUuid/cuDeviceTotalMem_v2",
               "invalid runtime portability probe")
    originals, adapted = [], []
    for name in names:
        before = source.parent / name
        after = run / "checkpoints" / name
        p3.require(before.resolve().parent == source.parent and after.resolve().parent == run / "checkpoints",
                   "portability generation escapes checkpoint directory")
        old, new = p3.read_json(before / "manifest.json"), p3.read_json(after / "manifest.json")
        p3.require(old["format_version"] == 2 and not old["inference_only"], "portability requires training v2")
        _check_payloads(before, old)
        _check_payloads(after, new)
        index = int(old["device"].split(":")[1])
        device = observed["devices"][index]
        p3.require(device["logical_index"] == index and device["uuid"] ==
                   old["provenance"]["environment"]["gpu_uuid_and_driver"].split(",")[0]
                   and observed["cuda_driver_api"] == old["provenance"]["environment"]["cuda_driver_api"],
                   "portability probe changed physical GPU or CUDA driver API")
        measured = device[FIELD]
        _bounded(old["provenance"]["environment"][FIELD], measured)
        record = p3.artifacts([after / "environment.json"])[str(after / "environment.json")]
        p3.require(new == _expected(old, measured, record), "portability copy changed fields beyond total memory")
        environment = p3.read_json(before / "environment.json")
        p3.require(environment == old["provenance"]["environment"], "original environment payload differs")
        environment[FIELD] = measured
        p3.require(p3.read_json(after / "environment.json") == environment, "adapted environment changed other fields")
        originals += [before / "manifest.json", *[before / key for key in old["files"]]]
        adapted += [after / "manifest.json", *[after / key for key in new["files"]]]
    p3.require(p3.artifacts(originals) == proof["original_artifacts"] and
               p3.artifacts(adapted) == proof["adapted_artifacts"], "incomplete portability artifact inventory")
    return source


def prepare(suite, info, source):
    """Probe now; when necessary create an audited adapter and return its exact path."""
    suite, source = Path(suite), Path(source)
    measurement = probe(info)
    original = p3.read_json(source / "manifest.json")
    index = int(original["device"].split(":")[1])
    measured = measurement["devices"][index][FIELD]
    previous = original["provenance"]["environment"][FIELD]
    if measured == previous:
        return source
    _bounded(previous, measured)
    state = p3.read_json(source / "trainer-state.json")
    names = {source.name, state["best_generation"]}
    p3.require(None not in names, "portability copy requires an inherited best checkpoint")
    run = suite / "rust" / ("rebind-" + uuid.uuid4().hex)
    run.mkdir()
    originals, adapted = [], []
    for name in sorted(names):
        before, after = source.parent / name, run / "checkpoints" / name
        old = p3.read_json(before / "manifest.json")
        _check_payloads(before, old)
        shutil.copytree(before, after)
        environment = p3.read_json(after / "environment.json")
        _bounded(environment[FIELD], measured)
        environment[FIELD] = measured
        (after / "environment.json").write_text(json.dumps(environment, indent=2) + "\n")
        record = p3.artifacts([after / "environment.json"])[str(after / "environment.json")]
        (after / "manifest.json").write_text(json.dumps(_expected(old, measured, record), indent=2) + "\n")
        originals += [before / "manifest.json", *[before / key for key in old["files"]]]
        adapted += [after / "manifest.json", *[after / key for key in old["files"]]]
    proof = dict(format_version=1, field=FIELD, original_checkpoint=str(source),
                 generations=sorted(names), probe=measurement,
                 original_artifacts=p3.artifacts(originals), adapted_artifacts=p3.artifacts(adapted))
    # Persist payloads and directory links before publishing the discovery marker.
    # An interrupted copy without this marker is never selected for continuation.
    for path in [*run.rglob("*"), run, run.parent]:
        if path.is_file() or path.is_dir():
            descriptor = os.open(path, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
    pending = run / "checkpoint-rebind.json.tmp"
    with pending.open("x", encoding="utf-8") as stream:
        json.dump(proof, stream, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(pending, run / "checkpoint-rebind.json")
    descriptor = os.open(run, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    p3.require(verify(run, suite) == source, "portability source verification failed")
    return run / "checkpoints" / source.name
