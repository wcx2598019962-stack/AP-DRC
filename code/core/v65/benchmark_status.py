"""Summarize durable progress and project the remaining two-track run."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import median
import json
import math

from v6matrix import protocol

SG = timezone(timedelta(hours=8))
GIB = 2**30


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def finished(root, track):
    results = {}
    for marker in (root / f"Track{track}" / "tasks").glob("*/COMPLETED.json"):
        record = _read(marker.with_name("RESULT.json"))
        if _read(marker)["task_id"] != record["task"]["task_id"]:
            raise ValueError(f"Completion marker does not belong to its result: {marker}")
        results[record["task"]["task_id"]] = record
    return results


def _schedule(tasks, lanes, budget):
    """Projected finish with serial GPU export and overlapping CPU replay."""
    tasks = list(tasks)
    now = gpu_free = 0.
    running = []
    while tasks or running:
        running = [job for job in running if job[0] > now]
        reserved = sum(job[1] for job in running)
        while len(running) < lanes:
            candidate = next((i for i, job in enumerate(tasks) if job[0] + reserved <= budget), None)
            if candidate is None:
                break
            size, forward, calibrate = tasks.pop(candidate)
            gpu_free = max(now, gpu_free) + forward
            running.append((gpu_free + calibrate, size))
            reserved += size
        if not running:
            if tasks:
                raise ValueError("Task forecast exceeds the configured capacity")
            break
        now = min(end for end, _ in running)
    return now


def estimate(root):
    a, b = (finished(root, track) for track in "AB")
    observations = list(a.values()) + list(b.values())
    per_horizon = {}
    for h in protocol.HORIZONS:
        values = []
        for result in observations:
            p = result["protocol"]
            if p["horizon"] == h and p["channels"] <= 21:
                origins = p["end"] - p["seq_len"] - h + 1
                seconds = result["runtime"]["evaluation_seconds"]
                values.append(seconds / (origins * p["channels"]))
        per_horizon[h] = median(values) if values else None

    available = {h: x for h, x in per_horizon.items() if x is not None}
    if not available:
        raise ValueError("At least one completed calibration is required for an ETA")
    for h in protocol.HORIZONS:
        if per_horizon[h] is None:
            nearest = min(available, key=lambda value: abs(math.log(h / value)))
            per_horizon[h] = available[nearest] * h / nearest

    estimates = {family: _read(root / "logs" / f"trackB_eta_{family}.json")["estimated_by_dataset"]
                 for family in ("chronos", "timesfm")}
    environments = _read(root / "logs" / "trackB_environment.json")["datasets"]
    ends = {}
    for dataset, record in environments.items():
        if "runs" in record:
            ends[dataset] = record["runs"]["96"]["p"]["end"]
    if set(ends) != set(protocol.DATASETS):
        raise ValueError("Preflight protocol is incomplete")

    def workload(dataset, h):
        v = protocol.DATASETS[dataset]["variables"]
        origins = ends[dataset] - 96 - h + 1
        return origins * h * v * 2 + 4096, origins * v * per_horizon[h]

    a_pending = []
    for t in protocol.tasks():
        dataset, h = t["dataset"], t["horizon"]
        if dataset == "Electricity" or t["task_id"] in a:
            continue
        size, cpu = workload(dataset, h)
        comparable = [r["runtime"]["frozen_forward_ms/origin"] for r in a.values()
                      if r["task"]["backbone"] == t["backbone"] and r["task"]["horizon"] == h
                      and r["runtime"]["frozen_forward_ms/origin"] is not None]
        ms = median(comparable) if comparable else {"DLinear": .05, "PatchTST": .25,
                                                   "TimeXer": .25, "TimesNet": 2.0}[t["backbone"]]
        forward = ms * (ends[dataset] - 96 - h + 1) / 1000
        a_pending.append((size, forward, cpu))
    a_pending.sort(key=lambda job: job[1] + job[2], reverse=True)

    b_before_electricity, b_electricity = [], []
    for dataset in protocol.DATASETS:
        for family in ("chronos", "timesfm"):
            for h in protocol.HORIZONS:
                if f"{dataset}__{family}__H{h}" in b:
                    continue
                size, cpu = workload(dataset, h)
                seconds = estimates[family][dataset]["forward_seconds_by_horizon"][str(h)]
                if seconds is None:
                    raise ValueError(f"No native forward ETA for {dataset}/{family}/H{h}")
                purpose = b_electricity if dataset == "Electricity" else b_before_electricity
                purpose.append((size, seconds, cpu))

    a_seconds = _schedule(a_pending, 6, 5 * GIB)
    b_seconds = _schedule(b_before_electricity, 2, 12 * GIB) + _schedule(b_electricity, 2, 12 * GIB)
    now = datetime.now(SG)
    total = max(a_seconds, b_seconds)
    stamp = lambda seconds: (now + timedelta(seconds=seconds)).isoformat(timespec="minutes")
    return dict(
        at=now.isoformat(timespec="seconds"),
        TrackA=dict(completed=len(a), expected=240, remaining_hours=round(a_seconds / 3600, 1), finish=stamp(a_seconds)),
        TrackB=dict(completed=len(b), expected=48, remaining_hours=round(b_seconds / 3600, 1),
                    gpu_forward_hours=round(sum(x[1] for x in b_before_electricity + b_electricity) / 3600, 1),
                    modeled_cpu_hours=round(sum(x[2] for x in b_before_electricity + b_electricity) / 3600, 1),
                    finish=stamp(b_seconds)),
        overall_finish=stamp(total),
        broad_range=[stamp(total * .8), stamp(total * 1.4)],
        assumptions=("Uses warmed model preflights, observed CPU calibration by horizon, and parallel task limits. "
                     "First Electricity CPU timings are extrapolated and queue contention is approximate."),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(estimate(args.root), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
