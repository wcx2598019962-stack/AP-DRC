"""Overlap frozen TSFM inference with CPU calibration on one GPU."""
from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
import time

from v6matrix import protocol as historical

from . import benchmark_runner as runner
from .benchmark_report import publish

LANES = 2
CACHE_BUDGET = 12 * runner.GIB


def cache_sizes(args, tasks):
    ends = {"ETTh1": 14400, "ETTh2": 14400, "ETTm1": 57600, "ETTm2": 57600}
    for dataset in ("Weather", "Electricity"):
        path = Path(args.data_root) / historical.DATASETS[dataset]["path"]
        with path.open("rb") as stream:
            ends[dataset] = sum(1 for _ in stream) - 1
    return {
        task["task_id"]: (ends[task["dataset"]] - 96 - task["horizon"] + 1)
        * task["horizon"] * historical.DATASETS[task["dataset"]]["variables"] * 2 + 4096
        for task in tasks
    }


def _worker():
    job = json.load(sys.stdin)
    args = argparse.Namespace(**job["args"])
    export = runner._export
    gpu_lock = Path(args.output_root) / "TrackB" / ".gpu.lock"

    def serialize_export(*positional, **keywords):
        with runner._claim(gpu_lock, blocking=True):
            print(f"GPU EXPORT START {job['task']['task_id']}", flush=True)
            result = export(*positional, **keywords)
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"EXPORTED {job['task']['task_id']} | CPU calibration started", flush=True)
            return result

    runner._export = serialize_export
    runner.run_task(args, job["task"], job["dtype"], smoke=job["smoke"])


def _launch(args, task, dtype, lane, fingerprint, smoke):
    root = Path(args.output_root)
    scratch = root / ".scratch_b_parallel" / str(lane)
    worker_args = dict(vars(args), scratch_root=str(scratch))
    logs = root / "TrackB" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    log = logs / f"{task['task_id']}__{time.time_ns()}.log"
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = str(args.threads)
    payload = dict(args=worker_args, task=task, dtype=dtype, smoke=smoke)
    print(f"START lane={lane} {task['task_id']} {log}", flush=True)
    with log.open("xb") as output:
        proc = subprocess.run([sys.executable, "-B", "-m", __spec__.name, "--worker"],
                              input=json.dumps(payload).encode(), stdout=output, stderr=subprocess.STDOUT,
                              env=env, check=False)
    with runner._claim(scratch / ".cache.lock", blocking=True):
        runner._remove_cache(scratch / runner.CACHE_NAME)
    if proc.returncode or not runner.completed(runner.task_directory(args, task), fingerprint):
        raise RuntimeError(f"Worker status {proc.returncode}, see {log}")
    print(f"COMPLETED {task['task_id']}", flush=True)


def _run_stage(args, pending, sizes, dtype, fingerprint, failures, *, smoke=False):
    with ThreadPoolExecutor(max_workers=LANES) as executor:
        active = {}
        ready = list(pending)
        while ready or active:
            reserved = sum(cost for _, _, cost in active.values())
            occupied = {lane for _, lane, _ in active.values()}
            for lane in sorted(set(range(LANES)) - occupied):
                candidate = next((i for i, task in enumerate(ready)
                                  if sizes[task["task_id"]] + reserved <= CACHE_BUDGET), None)
                if candidate is None:
                    break
                task = ready.pop(candidate)
                cost = sizes[task["task_id"]]
                future = executor.submit(_launch, args, task, dtype, lane, fingerprint, smoke)
                active[future] = (task, lane, cost)
                reserved += cost
            if not active:
                raise ValueError("An outstanding Track B cache exceeds the staged disk budget")
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                task, _, _ = active.pop(future)
                try:
                    future.result()
                except (OSError, ValueError, RuntimeError) as error:
                    print(f"FAILED {task['task_id']} {error}", file=sys.stderr, flush=True)
                    failures.append(dict(task=task, error=str(error)))


def main():
    if sys.argv[1:] == ["--worker"]:
        _worker()
        return 0
    args = runner.parse_args()
    if args.track != "B" or args.mode not in {"smoke", "full"}:
        raise ValueError("This scheduler runs the Track B smokes or gated full matrix")
    root = Path(args.output_root)
    track = root / "TrackB"
    plan = runner.tasks(args)
    fingerprint = runner.run_fingerprint(args)
    with runner._claim(track / ".runner.lock", blocking=False):
        for lane in range(LANES):
            with runner._claim(root / ".scratch_b_parallel" / str(lane) / ".cache.lock", blocking=True):
                pass
        if args.mode == "smoke":
            pending = [task for task in runner.smoke_tasks(args)
                       if not runner.completed(runner.task_directory(args, task), fingerprint)]
            failures = []
            _run_stage(args, pending, cache_sizes(args, pending), "float16", fingerprint, failures, smoke=True)
            if failures:
                runner.write_json(track / "SMOKE_RETRY_FAILURES.json", dict(failures=failures, when=runner.timestamp()))
                return 1
            gate = runner._validated_smoke(args, fingerprint)
            runner.write_json(track / "SMOKE.json", gate)
            print(json.dumps(gate, ensure_ascii=False, indent=2), flush=True)
            return 0

        gate = runner._validated_smoke(args, fingerprint)
        if historical.read_json(track / "SMOKE.json") != gate:
            raise ValueError("Both smoke gates must be published and verified")
        for task in plan:
            if task["dataset"] == "Electricity":
                runner._verified_electricity(args, task, fingerprint)
        pending = [task for task in plan if not runner.completed(runner.task_directory(args, task), fingerprint)]
        sizes = cache_sizes(args, pending)
        failures = []
        print(f"RUN Track B pending={len(pending)} lanes={LANES} cache_limit_gib=12", flush=True)
        for electricity_stage in (False, True):
            stage = [task for task in pending if (task["dataset"] == "Electricity") == electricity_stage]
            _run_stage(args, stage, sizes, gate["selected_dtype"], fingerprint, failures)
        runner.write_json(track / "RUN_STATUS.json", dict(fingerprint=fingerprint, failures=failures,
                                                          expected=len(plan), when=runner.timestamp()))
        done = publish(args, fingerprint)
        print(f"END Track B complete={done} failures={len(failures)}", flush=True)
        return int(not done or bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
