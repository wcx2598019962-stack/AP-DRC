"""Run the frozen benchmark matrix with one transient forecast cache at a time."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from v6matrix import protocol as historical


METHODS = (
    "Base", "Damped EMA", "Offline Ridge", "RLS-FF", "V6.5 Raw",
    "V6.5 Delta-Fixed", "Shared V6", "Shared V6.5 (delta)",
)
COMPARATORS = ("Base", "Offline Ridge", "V6.5 Delta-Fixed")
RESULT_FILES = ("RESULT.json", "per_origin.npz")
RUNTIME_FIELDS = ("forecast_dtype", "frozen_forward_ms/origin", "evaluation_seconds", "task_seconds",
                  "peak_process_rss_mb", "peak_temporary_prediction_bytes", "peak_temporary_allocated_bytes")
CACHE_NAME = "temporary_forecast.npy"
DATASETS = tuple(historical.DATASETS)
GIB = 1024**3
DEFAULT_PROJECT = Path("./artifacts")
CHRONOS_MODEL = "amazon/chronos-2"
TIMESFM_MODEL = "google/timesfm-3.0-pytorch"
ELECTRICITY_FALLBACK_WIDTHS = (128, 64, 32, 16, 8, 1)


def tasks(args):
    if args.track == "A":
        return [dict(task, track="A") for task in historical.tasks()
                if task["dataset"] != "Electricity"]
    return [
        dict(track="B", dataset=dataset, backbone=model, family=family,
             horizon=horizon, seed=None, task_id=f"{dataset}__{family}__H{horizon}")
        for dataset in DATASETS
        for family, model in (("chronos", args.chronos_model), ("timesfm", args.timesfm_model))
        for horizon in historical.HORIZONS
    ]


def smoke_tasks(args):
    task_ids = ("ETTh1__DLinear__H96__s2024",) if args.track == "A" else (
        "ETTh2__timesfm__H96", "ETTh2__chronos__H96")
    planned = {task["task_id"]: task for task in tasks(args)}
    return [planned[task_id] for task_id in task_ids]


def task_directory(args, task):
    return Path(args.output_root) / f"Track{args.track}" / "tasks" / task["task_id"]


def _scratch_directory(args):
    return Path(args.scratch_root) if args.scratch_root else Path(args.output_root) / ".scratch"


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def run_fingerprint(args):
    root = Path(__file__).resolve().parents[1]
    common_modules = ("benchmark_suite", "benchmark_runner", "features", "core", "replay", "legacy")
    track_module = "benchmark_replay" if args.track == "A" else "benchmark_tsfm"
    files = [f"v65/{name}.py" for name in (*common_modules, track_module)]
    files += [f"v6matrix/{name}.py" for name in ("protocol", "backbone", "cache", "evaluation")]
    files.append("v6x/v6.py")
    common = ("track", "data_root", "device", "threads", "disk_reserve_gib")
    settings = (("source_root",) if args.track == "A" else
                ("chronos_model", "timesfm_model", "chronos_revision", "timesfm_revision",
                 "chronos_weights_dir", "timesfm_weights_dir", "origin_batch", "context_length", "model_batch",
                 "local_files_only"))
    return historical.fingerprint(dict(
        settings={key: getattr(args, key) for key in common + settings},
        source_sha256={name: historical.digest(root / name) for name in files},
        protocol=historical.VERSION,
    ))


def _sync_directory(path):
    if os.name != "nt":
        descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def atomic_write(path, write):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        write(stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    _sync_directory(path.parent)


def write_json(path, value):
    def write(stream):
        payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write((payload + "\n").encode("utf-8"))

    atomic_write(path, write)


@contextmanager
def _claim(path, *, blocking):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            if path.stat().st_size == 0:
                lock.write(b"\0")
                lock.flush()
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK if blocking else msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            flags = fcntl.LOCK_EX if blocking else fcntl.LOCK_EX | fcntl.LOCK_NB
            fcntl.flock(lock, flags)
        yield


def completed(out, fingerprint):
    """A marker may only be reused if both retained artifacts still hash correctly."""
    marker = out / "COMPLETED.json"
    if not marker.exists():
        return False
    record = historical.read_json(marker)
    if record["fingerprint"] != fingerprint:
        return False
    if set(record["sha256"]) != set(RESULT_FILES):
        raise ValueError(f"Malformed completion marker at {marker}")
    for name in RESULT_FILES:
        if not (out / name).is_file() or historical.digest(out / name) != record["sha256"][name]:
            raise ValueError(f"Completed artifact hash mismatch at {out / name}")
    return True


def validate_arrays(result, arrays):
    if set(arrays) != {"origins", "method_names", "mse", "mae", "abs_y", "count"}:
        raise ValueError("Incomplete per-origin metric arrays")
    protocol = result["protocol"]
    expected = historical.origins(protocol, "test")
    if not len(expected) or not np.array_equal(arrays["origins"], expected):
        raise ValueError("Stored test origins do not match the complete protocol")
    if tuple(arrays["method_names"]) != METHODS or set(result["methods"]) != set(METHODS):
        raise ValueError("Stored methods do not match the frozen eight-method matrix")
    for name, shape in (("mse", (len(expected), len(METHODS))), ("mae", (len(expected), len(METHODS))),
                        ("abs_y", expected.shape), ("count", expected.shape)):
        value = arrays[name]
        if value.shape != shape or not np.all(np.isfinite(value)) or np.any(value < 0):
            raise ValueError(f"Invalid per-origin values in {name}")
    weights = arrays["count"].astype(np.float64)
    if not np.all(weights == protocol["horizon"] * protocol["channels"]):
        raise ValueError("A retained origin has an incomplete target window")
    abs_y = max(float(weights @ arrays["abs_y"]), 1e-8)
    for j, name in enumerate(METHODS):
        value = result["methods"][name]
        mse = float(np.average(arrays["mse"][:, j], weights=weights))
        mae = float(np.average(arrays["mae"][:, j], weights=weights))
        wape = float(weights @ arrays["mae"][:, j]) / abs_y
        if not np.allclose([value["mse"], value["mae"], value["wape"]], [mse, mae, wape],
                           rtol=2e-10, atol=2e-12):
            raise ValueError(f"RESULT.json does not reproduce per-origin scores for {name}")


def _close_cache(cache):
    if cache is not None:
        mapping = getattr(cache.pred, "_mmap", None)
        if mapping is not None and not mapping.closed:
            mapping.close()


def _remove_cache(path):
    if path.name != CACHE_NAME or path.is_symlink() or path.parent.is_symlink():
        raise ValueError(f"Unsafe scratch path {path}")
    path.unlink(missing_ok=True)
    _sync_directory(path.parent)


def commit_task(out, scratch, result, arrays):
    path = out / RESULT_FILES[1]
    atomic_write(path, lambda stream: np.savez_compressed(stream, **arrays))
    write_json(out / RESULT_FILES[0], result)
    disk_result = historical.read_json(out / RESULT_FILES[0])
    with np.load(path, allow_pickle=False) as saved:
        validate_arrays(disk_result, saved)
    digests = {name: historical.digest(out / name) for name in RESULT_FILES}
    _remove_cache(scratch)
    write_json(out / "COMPLETED.json", dict(
        task_id=result["task"]["task_id"], fingerprint=result["fingerprint"], sha256=digests,
        protocol_version=result["protocol"]["version"], when=timestamp(),
    ))


def _abs_difference(one, two):
    return {name: {metric: abs(one[name][metric] - two[name][metric]) for metric in ("mse", "mae")}
            for name in COMPARATORS[:2]}


def _maximum(differences):
    return max(value for row in differences.values() for value in row.values())


def precision_gate(fp32, fp16, official):
    fp32_archive = _abs_difference(fp32, official)
    fp16_archive = _abs_difference(fp16, official)
    fp16_fp32 = _abs_difference(fp16, fp32)
    fp16_relative = {name: {metric: error / max(abs(fp32[name][metric]), 1e-12)
                            for metric, error in errors.items()} for name, errors in fp16_fp32.items()}
    if not _maximum(fp32_archive) < 1e-6:
        raise ValueError(f"Float32 replay differs from historical MSE/MAE at tolerance 1e-6: {fp32_archive}")
    use_fp16 = (_maximum(fp16_archive) < 1e-6 and _maximum(fp16_fp32) < 1e-5
                and _maximum(fp16_relative) < 1e-5)
    return dict(selected_dtype="float16" if use_fp16 else "float32", historical_scores=official,
                float32_scores=fp32, float16_scores=fp16, float32_vs_archive=fp32_archive,
                float16_vs_archive=fp16_archive, float16_vs_float32=fp16_fp32,
                float16_relative_vs_float32=fp16_relative,
                archive_tolerance=1e-6, float16_tolerance=1e-5)


def _pin_source(path, identity):
    if path.exists():
        if historical.read_json(path) != identity:
            raise ValueError(f"Frozen Track B input changed within this output tree: {path}")
    else:
        write_json(path, identity)


def _prepare_tsfm(args, task):
    from .benchmark_tsfm import load_dataset, load_forecaster

    family = task["family"]
    revision = getattr(args, f"{family}_revision")
    weights = getattr(args, f"{family}_weights_dir")
    series, protocol, data_metadata = load_dataset(args.data_root, task["dataset"], task["horizon"])
    forecaster = load_forecaster(weights or task["backbone"], args.device, task["horizon"], family=family,
                                 context_length=args.context_length, batch_size=args.model_batch,
                                 revision=revision, local_files_only=args.local_files_only)
    source_dir = Path(args.output_root) / "TrackB" / "sources"
    model_fields = ("model", "family", "resolved_revision", "config_sha256", "weights_sha256", "context_length",
                    "package_version", "torch_version", "transformers_version")
    _pin_source(source_dir / f"model_{family}.json", {key: forecaster.metadata.get(key) for key in model_fields})
    _pin_source(source_dir / f"data_{task['dataset']}.json", {"csv_sha256": data_metadata["csv_sha256"]})
    return series, protocol, data_metadata, forecaster


def _export(args, task, scratch, dtype, electricity=None):
    reserve = int(args.disk_reserve_gib * GIB)
    if task["track"] == "A":
        from .benchmark_replay import export

        return export(task, scratch, dtype, source_root=args.source_root, data_root=args.data_root,
                      device=args.device, disk_reserve_bytes=reserve)

    from v6matrix.cache import ArrayCache
    from .benchmark_tsfm import export_predictions

    series, protocol, data_metadata, forecaster = _prepare_tsfm(args, task)
    if task["dataset"] == "Electricity":
        if electricity is None or not electricity["passed"]:
            raise ValueError("Electricity requires a verified native or grouped feasibility decision")
        origin_batch, channel_batch = 1, electricity["channel_batch"]
    else:
        origin_batch, channel_batch = args.origin_batch, protocol["channels"]
    meta = export_predictions(series, protocol, forecaster, scratch, dtype=dtype,
                              origin_batch=origin_batch, channel_batch=channel_batch,
                              disk_reserve_bytes=reserve)
    cache = ArrayCache(series, np.load(scratch, mmap_mode="r", allow_pickle=False),
                       protocol["seq_len"], protocol["horizon"])
    cache.path = scratch
    return cache, protocol, dict(meta, dataset=data_metadata, electricity_decision=electricity,
                                 joint_inference=channel_batch == protocol["channels"])


def _legacy_scores(cache, protocol):
    from .benchmark_suite import evaluate_legacy

    losses, _, _ = evaluate_legacy(cache, protocol, offline_only=True)
    return {name: dict(zip(("mse", "mae"), np.mean(losses[name], axis=0).tolist()))
            for name in COMPARATORS[:2]}


def _peak_rss_mb():
    if os.name == "nt":
        import psutil

        return psutil.Process().memory_info().peak_wset / 2**20
    import resource

    divisor = 2**20 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / divisor


def _gain(methods):
    base = methods["Base"]
    delta = methods["Shared V6.5 (delta)"]
    return {name: 100 * (base[name] - delta[name]) / max(base[name], 1e-12)
            for name in ("mse", "mae", "wape")}


def _cache_usage(scratch):
    info = scratch.stat()
    return dict(cache_bytes=info.st_size, cache_allocated_bytes=getattr(info, "st_blocks", 0) * 512 or info.st_size)


def _trial(args, task, scratch, dtype):
    start = time.perf_counter()
    cache = None
    try:
        cache, protocol, meta = _export(args, task, scratch, dtype)
        scores = _legacy_scores(cache, protocol)
        return dict(metadata=meta, scores=scores, seconds=time.perf_counter() - start, **_cache_usage(scratch))
    finally:
        _close_cache(cache)
        _remove_cache(scratch)


def run_task(args, task, dtype, *, smoke=False):
    from .benchmark_suite import audit_causality, evaluate

    fingerprint = run_fingerprint(args)
    out = task_directory(args, task)
    out.mkdir(parents=True, exist_ok=True)
    shared = _scratch_directory(args)
    scratch = shared / CACHE_NAME
    with _claim(shared / ".cache.lock", blocking=True):
        if completed(out, fingerprint):
            return historical.read_json(out / "RESULT.json")
        if (out / "COMPLETED.json").exists():
            raise ValueError(f"Completed result has a different benchmark fingerprint at {out}")
        _remove_cache(scratch)
        start = time.perf_counter()
        cache = None
        gate = None
        precision_trials = {}
        try:
            if smoke and task["track"] == "A":
                precision_trials["float16"] = _trial(args, task, scratch, np.float16)
                started_fp32 = time.perf_counter()
                cache, protocol, metadata = _export(args, task, scratch, np.float32)
                scores = _legacy_scores(cache, protocol)
                reference = metadata["historical_metrics"]
                precision_trials["float32"] = dict(metadata=metadata, scores=scores, **_cache_usage(scratch),
                                                   seconds=time.perf_counter() - started_fp32)
                gate = precision_gate(scores, precision_trials["float16"]["scores"], reference)
                dtype = gate["selected_dtype"]
                print(json.dumps({"track": "A", "precision_gate": gate}, ensure_ascii=False), flush=True)
                if dtype == "float16":
                    _close_cache(cache)
                    cache = None
                    _remove_cache(scratch)
            if cache is None:
                decision = _verified_electricity(args, task, fingerprint) if task["dataset"] == "Electricity" else None
                cache, protocol, metadata = _export(args, task, scratch, np.dtype(dtype).type, decision)
            cache_usage = _cache_usage(scratch)
            started_evaluation = time.perf_counter()
            methods, arrays, evaluation = evaluate(cache, protocol)
            evaluation_seconds = time.perf_counter() - started_evaluation
            if smoke and task["track"] == "A":
                gate["final_vs_archive"] = _abs_difference(methods, metadata["historical_metrics"])
                if not _maximum(gate["final_vs_archive"]) < gate["archive_tolerance"]:
                    raise ValueError(f"Full-suite results disagree with the historical gate: {gate}")
            if smoke and task["track"] == "B":
                audit = audit_causality(cache, protocol)
                forward = metadata["forecast_causality"]
                scale = metadata["scale_audit"]
                if not scale["passed"] or forward["max_abs_diff"] != 0.0 or audit["max_abs_diff"] != 0.0:
                    raise ValueError(f"Track B smoke failed scale/causality: {scale}, {forward}, {audit}")
                gate = dict(selected_dtype=dtype, forecast_causality=forward, residual_causality=audit,
                            scale_audit=scale)
            if gate is not None:
                gate["v65_improvement_vs_base_pct"] = _gain(methods)
            cache_usages = [cache_usage, *precision_trials.values()]
            result = dict(
                task=task, protocol=protocol, fingerprint=fingerprint, methods=methods,
                forecast=metadata, evaluation=evaluation, smoke=gate, precision_trials=precision_trials,
                runtime=dict(
                    forecast_dtype=np.dtype(dtype).name, evaluation_seconds=evaluation_seconds,
                    task_seconds=time.perf_counter() - start, peak_process_rss_mb=_peak_rss_mb(),
                    peak_temporary_prediction_bytes=max(item["cache_bytes"] for item in cache_usages),
                    peak_temporary_allocated_bytes=max(item["cache_allocated_bytes"] for item in cache_usages),
                    **{"frozen_forward_ms/origin": metadata.get("forward_ms_per_origin",
                                                               metadata.get("frozen_forward_ms_per_origin"))},
                ),
                created=timestamp(),
            )
            validate_arrays(result, arrays)
            _close_cache(cache)
            commit_task(out, scratch, result, arrays)
            print(json.dumps(dict(task=task["task_id"], runtime=result["runtime"], smoke=gate),
                             ensure_ascii=False), flush=True)
            return result
        finally:
            _close_cache(cache)
            if scratch.exists():
                _remove_cache(scratch)


def _launch_worker(args, task, dtype, smoke, *, probe=False):
    logs = Path(args.output_root) / f"Track{args.track}" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    stage = "probe__" if probe else ""
    log = logs / f"{stage}{task['task_id']}__{time.time_ns()}.log"
    print(f"START {task['task_id']}  {log}", flush=True)
    env = os.environ.copy()
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = str(args.threads)
    env["PYTHONUNBUFFERED"] = "1"
    payload = dict(args=vars(args), task=task, dtype=dtype, smoke=smoke, probe=probe)
    with log.open("xb") as output:
        process = subprocess.run([sys.executable, "-m", "v65.benchmark_runner", "--worker"],
                                 input=json.dumps(payload).encode("utf-8"), stdout=output,
                                 stderr=subprocess.STDOUT, env=env)
    if process.returncode:
        with log.open("rb") as stream:
            stream.seek(max(0, log.stat().st_size - 8000))
            last_lines = stream.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"{task['task_id']} exited with {process.returncode}: {log}\n{last_lines}")
    return log


def _validated_smoke_task(args, task, fingerprint):
    out = task_directory(args, task)
    if not completed(out, fingerprint):
        raise ValueError("The required smoke task has no verified completion")
    result = historical.read_json(out / "RESULT.json")
    if result["smoke"] is None:
        raise ValueError("The smoke task failed to record its gate")
    return dict(task=task, fingerprint=fingerprint, selected_dtype=result["smoke"]["selected_dtype"],
                runtime=result["runtime"], checks=result["smoke"],
                result_sha256=historical.digest(out / "RESULT.json"))


def _validated_smoke(args, fingerprint):
    records = [_validated_smoke_task(args, task, fingerprint) for task in smoke_tasks(args)]
    if args.track == "A":
        return records[0]
    if any(record["selected_dtype"] != "float16" for record in records):
        raise ValueError("The two Track B smoke tasks must agree on float16 cache precision")
    return dict(track="B", fingerprint=fingerprint, selected_dtype="float16", models=records)


def electricity_decision(probe, *, max_seconds, candidate_widths=ELECTRICITY_FALLBACK_WIDTHS):
    def assess(width):
        record = probe(width)
        status = record["status"]
        if status not in {"passed", "cuda_oom", "too_slow"}:
            raise ValueError(f"Unrecognized Electricity probe result for {width} channels: {record}")
        if status == "passed" and max_seconds is not None and record["elapsed_seconds"] > max_seconds:
            return dict(record, status="too_slow")
        return record

    native = assess(321)
    fallback = []
    if native["status"] == "passed":
        return dict(passed=True, mode="joint", origin_batch=1, channel_batch=321,
                    native=native, fallback=fallback)
    for width in candidate_widths:
        record = assess(width)
        fallback.append(record)
        if record["status"] == "passed":
            return dict(passed=True, mode="grouped" if width > 1 else "univariate", origin_batch=1,
                        channel_batch=width, native=native, fallback=fallback)
    return dict(passed=False, mode="blocked", origin_batch=1, channel_batch=None, native=native, fallback=fallback)


def _probe_path(args, task):
    return Path(args.output_root) / "TrackB" / "electricity_probes" / f"{task['task_id']}.json"


def _verify_probe(record, protocol, width):
    if record["channel_batch"] != width or record["channels"] != 321:
        raise ValueError("Electricity probe changed the requested channel coverage")
    if not protocol["fit"][0] <= record["fit_origin"] < protocol["fit"][1]:
        raise ValueError("Electricity resource probe used an origin beyond the fit split")
    if record["status"] == "cuda_oom":
        return
    expected = [[first, min(first + width, 321)] for first in range(0, 321, width)]
    if (record["forecast_shape"] != [1, protocol["horizon"], 321]
            or not np.array_equal(record["channel_groups"], expected)
            or not np.isfinite(record["elapsed_seconds"]) or record["elapsed_seconds"] < 0):
        raise ValueError(f"Electricity probe did not produce a valid, complete 321-channel forecast: {record}")


def run_electricity_probe(args, task):
    from .benchmark_tsfm import electricity_probe

    shared = _scratch_directory(args)
    with _claim(shared / ".cache.lock", blocking=True):
        series, protocol, _, forecaster = _prepare_tsfm(args, task)

        def probe(width):
            record = electricity_probe(series, protocol, forecaster, max_seconds=args.electricity_max_seconds,
                                       channel_batch=None if width == 321 else width)
            _verify_probe(record, protocol, width)
            return record

        decision = electricity_decision(probe, max_seconds=args.electricity_max_seconds)
        last = decision["fallback"][-1] if decision["fallback"] else decision["native"]
        n_origins = protocol["end"] - protocol["horizon"] - protocol["seq_len"] + 1
        estimate = last["elapsed_seconds"] * n_origins if decision["passed"] else None
        record = dict(task=task, fingerprint=run_fingerprint(args), max_seconds=args.electricity_max_seconds,
                      forecast_origins=n_origins, estimated_serial_forward_seconds=estimate, decision=decision,
                      when=timestamp())
        write_json(_probe_path(args, task), record)
        print(json.dumps(record, ensure_ascii=False, indent=2), flush=True)


def _verified_electricity(args, task, fingerprint):
    path = _probe_path(args, task)
    if not path.exists():
        raise ValueError(f"Electricity single-origin resource probe is required at {path}")
    record = historical.read_json(path)
    if record["task"] != task or record["fingerprint"] != fingerprint:
        raise ValueError(f"Electricity resource probe does not match this task's fingerprint at {path}")
    decision = record["decision"]
    if not decision["passed"]:
        raise ValueError(f"Electricity remains blocked after native/grouped resource probes at {path}")
    width = decision["channel_batch"]
    status = decision["native"]["status"]
    if (width == 321 and status != "passed"
            or width in ELECTRICITY_FALLBACK_WIDTHS and (status not in {"cuda_oom", "too_slow"}
                                                        or decision["fallback"][-1]["status"] != "passed")
            or width not in (321, *ELECTRICITY_FALLBACK_WIDTHS)):
        raise ValueError(f"Electricity execution mode is unsupported by the recorded probes at {path}")
    return dict(decision, estimated_serial_forward_seconds=record["estimated_serial_forward_seconds"],
                probe_sha256=historical.digest(path))


def _probe_electricity(args, fingerprint):
    records, failures = [], []
    for task in tasks(args):
        if task["dataset"] != "Electricity":
            continue
        path = _probe_path(args, task)
        existing = historical.read_json(path) if path.exists() else None
        try:
            matches = (existing is not None and existing["fingerprint"] == fingerprint
                       and existing["max_seconds"] == args.electricity_max_seconds and existing["decision"]["passed"])
            if not matches:
                if completed(task_directory(args, task), fingerprint):
                    raise ValueError("Cannot change the recorded probe policy for a completed Electricity task")
                _launch_worker(args, task, "float16", smoke=False, probe=True)
            record = historical.read_json(path)
            records.append(record)
            _verified_electricity(args, task, fingerprint)
        except (OSError, KeyError, RuntimeError, ValueError) as error:
            failures.append(dict(task=task, error=str(error)))
            print(f"PROBE FAILED {error}", file=sys.stderr, flush=True)
    root = Path(args.output_root) / "TrackB"
    write_json(root / "ELECTRICITY_PROBES.json", dict(records=records, failures=failures, when=timestamp()))
    for record in records:
        decision = record["decision"]
        print(json.dumps(dict(task=record["task"]["task_id"], native_status=decision["native"]["status"],
                              native_seconds=decision["native"]["elapsed_seconds"],
                              native_cuda_peak_bytes=decision["native"]["cuda_peak_allocated_bytes"],
                              selected_mode=decision["mode"], channel_batch=decision["channel_batch"],
                              estimated_serial_forward_seconds=record["estimated_serial_forward_seconds"])), flush=True)
    return int(bool(failures))


def drive(args):
    from .benchmark_report import publish

    root = Path(args.output_root) / f"Track{args.track}"
    fingerprint = run_fingerprint(args)
    with _claim(root / ".runner.lock", blocking=False):
        if args.mode == "report":
            return 0 if publish(args, fingerprint) else 1
        if args.mode == "smoke":
            failures = []
            for task in smoke_tasks(args):
                try:
                    if not completed(task_directory(args, task), fingerprint):
                        _launch_worker(args, task, "float16", smoke=True)
                    if args.track == "B":
                        print(json.dumps(_validated_smoke_task(args, task, fingerprint), ensure_ascii=False), flush=True)
                except (OSError, KeyError, RuntimeError, ValueError) as error:
                    failures.append(dict(task=task, error=str(error)))
                    print(f"SMOKE FAILED {error}", file=sys.stderr, flush=True)
            if failures:
                write_json(root / "SMOKE_FAILURES.json", dict(failures=failures, when=timestamp()))
                return 1
            record = _validated_smoke(args, fingerprint)
            write_json(root / "SMOKE.json", record)
            print(json.dumps(record, ensure_ascii=False, indent=2), flush=True)
            return 0

        gate = _validated_smoke(args, fingerprint)
        if historical.read_json(root / "SMOKE.json") != gate:
            raise ValueError("The published smoke gate does not match the verified smoke task")
        if args.mode == "probe-electricity":
            return _probe_electricity(args, fingerprint)
        failures = []
        for task in tasks(args):
            out = task_directory(args, task)
            try:
                if completed(out, fingerprint):
                    print(f"SKIP verified {task['task_id']}", flush=True)
                    continue
                _launch_worker(args, task, gate["selected_dtype"], smoke=False)
                if not completed(out, fingerprint):
                    raise RuntimeError(f"Missing completion marker at {out}")
            except (OSError, KeyError, RuntimeError, ValueError) as error:
                failures.append(dict(task=task, error=str(error)))
                print(f"FAILED {error}", file=sys.stderr, flush=True)
        write_json(root / "RUN_STATUS.json", dict(fingerprint=fingerprint, failures=failures,
                                                  expected=len(tasks(args)), when=timestamp()))
        return 0 if publish(args, fingerprint) and not failures else 1


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", choices=("A", "B"), required=True)
    parser.add_argument("--mode", choices=("smoke", "probe-electricity", "full", "report"), required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--scratch-root", help="Share an existing benchmark scratch directory and its cache lock")
    parser.add_argument("--source-root", default=str(DEFAULT_PROJECT / "run_v6matrix_20261118_v1"))
    parser.add_argument("--data-root", default=str(DEFAULT_PROJECT / "data"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--disk-reserve-gib", type=float, default=4.)
    parser.add_argument("--chronos-model", choices=(CHRONOS_MODEL,), default=CHRONOS_MODEL)
    parser.add_argument("--timesfm-model", choices=(TIMESFM_MODEL,), default=TIMESFM_MODEL)
    parser.add_argument("--chronos-revision")
    parser.add_argument("--timesfm-revision")
    parser.add_argument("--chronos-weights-dir")
    parser.add_argument("--timesfm-weights-dir")
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--origin-batch", type=int, default=8)
    parser.add_argument("--model-batch", type=int, default=64)
    parser.add_argument("--electricity-max-seconds", type=float,
                        help="Opt-in single-origin time threshold for probing a full-channel fallback")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args(argv)
    if min(args.threads, args.origin_batch, args.model_batch, args.context_length) < 1:
        parser.error("Thread, origin/model batch and context parameters must be positive")
    if args.track == "B" and args.context_length != 512:
        parser.error("The frozen Track B protocol uses a 512-point context")
    if args.track == "A" and args.mode == "probe-electricity":
        parser.error("Electricity is exclusive to Track B")
    if args.electricity_max_seconds is not None and not (np.isfinite(args.electricity_max_seconds)
                                                          and args.electricity_max_seconds > 0):
        parser.error("The optional Electricity time threshold must be finite and positive")
    if not np.isfinite(args.disk_reserve_gib) or args.disk_reserve_gib < 0:
        parser.error("Disk reserve must be finite and nonnegative")
    source_root = Path(args.source_root).resolve()
    if source_root.name == "tasks":
        source_root = source_root.parent
    args.source_root = str(source_root)
    args.data_root = str(Path(args.data_root).resolve())
    args.output_root = str(Path(args.output_root).resolve())
    if args.scratch_root is not None:
        args.scratch_root = str(Path(args.scratch_root).resolve())
    for key in ("chronos_weights_dir", "timesfm_weights_dir"):
        if getattr(args, key) is not None:
            setattr(args, key, str(Path(getattr(args, key)).resolve()))
    if any(path.is_relative_to(source_root) for path in (Path(args.output_root), _scratch_directory(args))):
        parser.error("Choose output and scratch directories outside the historical replay archive")
    return args


def main():
    if sys.argv[1:] == ["--worker"]:
        job = json.load(sys.stdin)
        args = argparse.Namespace(**job["args"])
        if job["probe"]:
            run_electricity_probe(args, job["task"])
        else:
            run_task(args, job["task"], job["dtype"], smoke=job["smoke"])
        return 0
    return drive(parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
