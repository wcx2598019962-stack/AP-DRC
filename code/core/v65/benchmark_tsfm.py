"""Frozen multivariate TSFM inference on complete matrix origins."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from dataclasses import dataclass
from functools import lru_cache
from importlib import import_module, metadata
from inspect import getfile
import json
from math import ceil
import mmap
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter
from typing import Callable
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import numpy as np
from numpy.lib.format import open_memmap

from v6matrix import protocol as matrix


CHRONOS_2 = "amazon/chronos-2"
TIMESFM_30 = "google/timesfm-3.0-pytorch"
MODELS = (TIMESFM_30, CHRONOS_2)
MODEL_IDENTITIES = {
    "timesfm": dict(model=TIMESFM_30, revision="43046b85ec22d584a13f8098c2ed39c889e129c2",
                    weights_sha256="a7592b0a8432baee54483254e5647856911ce69e09d09a9bb65904b2d98f17da"),
    "chronos": dict(model=CHRONOS_2, revision="29ec3766d36d6f73f0696f85560a422f50e8498c",
                    weights_sha256="ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42"),
}


@dataclass
class FrozenForecaster:
    context_length: int
    metadata: dict
    predict: Callable
    cuda_peak_bytes: Callable
    cuda_reset_peak: Callable
    cuda_cleanup: Callable

    def __call__(self, windows, horizon, *, past_future_covariates=None):
        return self.predict(windows, horizon, past_future_covariates)


def load_dataset(data_root, dataset, horizon):
    """Read the public CSV using the matrix's channel order, boundaries and scaler."""
    from v6matrix.backbone import read_series

    p, _, series, _, provenance = read_series({"dataset": dataset, "horizon": horizon}, data_root)
    provenance["scaler_fit"] = p["fit"]
    provenance["scaler_mean"] = provenance.pop("mean").tolist()
    provenance["scaler_scale"] = provenance.pop("scale").tolist()
    provenance["origin_counts"] = {segment: len(matrix.origins(p, segment))
                                   for segment in ("fit", "calibration", "policy", "test")}
    return series, p, provenance


def package_version(distribution):
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None


@lru_cache(maxsize=8)
def _snapshot(model, revision, local_files_only):
    path = Path(model).expanduser()
    if path.is_dir():
        return path, revision

    from huggingface_hub import hf_hub_download

    kwargs = {"repo_id": model, "revision": revision, "local_files_only": local_files_only}
    weights = Path(hf_hub_download(filename="model.safetensors", **kwargs))
    resolved = weights.parent.name if weights.parent.parent.name == "snapshots" else revision
    config = Path(hf_hub_download(filename="config.json", **{**kwargs, "revision": resolved}))
    if config.parent != weights.parent:
        raise RuntimeError("Model configuration and weights resolved to different snapshots")
    return weights.parent, resolved


@lru_cache(maxsize=16)
def _weight_hash(path, size, modified_ns):
    return matrix.digest(path)


def _source_commit(path):
    try:
        result = subprocess.run(["git", "-C", str(path.parent), "rev-parse", "HEAD"],
                                capture_output=True, text=True, timeout=5, check=False)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def load_forecaster(model, device, horizon, *, context_length=512, batch_size=64,
                    revision=None, local_files_only=False, family=None):
    """Load pinned safetensors and expose deterministic point forecasts on the input scale."""
    if context_length < 1 or batch_size < 1 or horizon < 1:
        raise ValueError("Context, horizon and batch size must be positive")
    model = str(model)
    if family is None:
        family = next((key for key, spec in MODEL_IDENTITIES.items() if spec["model"] == model), None)
    if family not in MODEL_IDENTITIES:
        raise ValueError("Specify family='chronos' or family='timesfm' for another model path")
    spec = MODEL_IDENTITIES[family]

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Requested {device}, but CUDA is unavailable")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("high")
    source, resolved = _snapshot(model, revision or spec["revision"], local_files_only)
    weights = source / "model.safetensors"
    stat = weights.stat()
    weights_hash = _weight_hash(weights, stat.st_size, stat.st_mtime_ns)
    if weights_hash != spec["weights_sha256"]:
        raise ValueError(f"Checkpoint SHA256 differs from pinned official {spec['model']}: {weights_hash}")
    identity = dict(model=model, official_model=spec["model"], family=family, model_directory=str(source),
                    requested_revision=revision, resolved_revision=resolved,
                    context_length=context_length, batch_size=batch_size, device=str(device),
                    weight_dtype="float32", float32_matmul_precision="high",
                    inference_only=True, deterministic_algorithms=True,
                    torch_version=str(torch.__version__),
                    transformers_version=package_version("transformers"),
                    config_sha256=matrix.digest(source / "config.json"),
                    weights_sha256=weights_hash)

    if family == "chronos":
        from chronos import Chronos2Pipeline

        model_api = Chronos2Pipeline.from_pretrained(str(source), local_files_only=True,
                                                     use_safetensors=True, torch_dtype=torch.float32,
                                                     attn_implementation="sdpa")
        model_api.model.to(device).eval().requires_grad_(False)
        if context_length > model_api.model_context_length:
            raise ValueError(f"Context exceeds Chronos-2 limit {model_api.model_context_length}")
        if horizon > model_api.model_prediction_length:
            raise ValueError(f"Horizon exceeds Chronos-2 native limit {model_api.model_prediction_length}")
        median = model_api.quantiles.index(0.5)
        identity.update(package_version=package_version("chronos-forecasting"),
                        native_horizon=model_api.model_prediction_length,
                        point_forecast="0.5 quantile from official Chronos-2 pipeline",
                        cross_learning=False, attention_implementation="sdpa",
                        grouping="each item is one multivariate origin; cross-item attention disabled")

        @torch.inference_mode()
        def predict(windows, length, covariates):
            inputs = windows
            num_variates = windows.shape[1]
            if covariates is not None:
                inputs = []
                for window, values in zip(windows, covariates, strict=True):
                    inputs.append(dict(target=window,
                                       past_covariates={f"cov_{i}": v[:-length] for i, v in enumerate(values)},
                                       future_covariates={f"cov_{i}": v[-length:] for i, v in enumerate(values)}))
                num_variates += covariates[0].shape[0]
            output = model_api.predict(inputs, prediction_length=length, limit_prediction_length=True,
                                       context_length=context_length, cross_learning=False,
                                       batch_size=max(batch_size, num_variates))
            return np.stack([pred[:, median].numpy() for pred in output])

    else:
        from timesfm3 import ModelConfig, TimesFM3Evaluator

        config = ModelConfig(checkpoint_path=str(source), per_core_batch_size=batch_size,
                             device=str(device), local_files_only=True)
        model_api = TimesFM3Evaluator(config)
        model_api.model.requires_grad_(False)
        if not model_api.model.use_variate_attention:
            raise ValueError("The TimesFM 3.0 checkpoint must have native variate attention")
        if context_length > model_api.global_context:
            raise ValueError(f"Context exceeds TimesFM 3.0 limit {model_api.global_context}")
        evaluator_file = Path(getfile(TimesFM3Evaluator))
        identity.update(package_version=package_version("timesfm"),
                        source_checkout_commit=_source_commit(evaluator_file),
                        evaluator_source_sha256=matrix.digest(evaluator_file),
                        point_forecast="official TimesFM 3.0 sorted median",
                        use_symmetric_averaging=False, use_znorm=False, make_positive=False,
                        grouping="one multivariate item per origin; inherited Forecaster outside evaluator's 32-variate cap",
                        weight_license="timesfm-non-commercial-license-v1.0")

        @torch.inference_mode()
        def predict(windows, length, covariates):
            num_variates = windows.shape[1] + (covariates[0].shape[0] if covariates is not None else 0)
            # The evaluation wrapper cuts a wide input into groups of 32. The
            # underlying official forecaster is the native joint path for V=321.
            predict_batch = (model_api.predict_batch if num_variates <= 32
                             else super(TimesFM3Evaluator, model_api).predict_batch)
            output = predict_batch(contexts=list(windows), horizon=length, past_future_covariates=covariates,
                                   return_quantiles=False, use_symmetric_averaging=False, make_positive=False)
            return np.stack([item.forecast for item in output])

    def cuda_peak_bytes():
        return torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None

    def cuda_reset_peak():
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

    def cuda_cleanup():
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return FrozenForecaster(context_length, identity, predict, cuda_peak_bytes, cuda_reset_peak, cuda_cleanup)


def _predict(series, forecaster, origins, first_channel, end_channel, horizon, past_future_covariates=None):
    indices = origins[:, None] + np.arange(-forecaster.context_length, 0)
    history = series[np.maximum(indices, 0), first_channel:end_channel]
    history[indices < 0] = np.nan
    windows = np.ascontiguousarray(history.transpose(0, 2, 1))
    values = None
    if past_future_covariates is not None:
        values = []
        for t in origins:
            start = max(0, int(t)-forecaster.context_length)
            covariates = np.asarray(past_future_covariates(int(t), start, horizon), dtype=np.float32)
            if covariates.ndim != 2 or covariates.shape[0] < 1 or covariates.shape[1] != t-start+horizon:
                raise ValueError("Expected covariates in (variables, available history + forecast horizon) order")
            if not np.isfinite(covariates).all():
                raise ValueError("Known past and future covariate values must be finite")
            padding = forecaster.context_length-(int(t)-start)
            values.append(np.pad(covariates, ((0, 0), (padding, 0)), constant_values=np.nan))
        if any(row.shape != values[0].shape for row in values[1:]):
            raise ValueError("All origins in a TSFM batch must use the same covariate schema")
    outputs = np.asarray(forecaster(windows, horizon, past_future_covariates=values), dtype=np.float32)
    channels = end_channel - first_channel
    if outputs.shape != (len(origins), channels, horizon) or not np.isfinite(outputs).all():
        raise ValueError(f"Invalid TSFM prediction batch {outputs.shape} at origins {origins[0]}–{origins[-1]}")
    return outputs.transpose(0, 2, 1)


def _causality_check(series, p, forecaster, origin_batch, channel_batch, past_future_covariates):
    max_difference = 0.
    cutoffs = (p["calibration"][0], p["test"][0])
    tested_origins = []
    for cutoff in cutoffs:
        # A later item's history changes in the same model input. This detects
        # cross-origin attention that would escape a prefix-only perturbation.
        last = min(cutoff+origin_batch-1, p["end"]-p["horizon"])
        ids = np.arange(cutoff, last+1)
        tested_origins.append(ids.tolist())
        count = min(p["channels"], channel_batch)
        original = _predict(series, forecaster, ids, 0, count, p["horizon"], past_future_covariates)
        changed = np.array(series, copy=True)
        changed[cutoff:] += 1e6
        trial = _predict(changed, forecaster, ids, 0, count, p["horizon"], past_future_covariates)
        max_difference = max(max_difference, float(np.max(np.abs(original[0]-trial[0]))))
    if max_difference != 0.:
        raise ValueError(f"TSFM forecast changed after future perturbation: {max_difference}")
    return dict(max_abs_diff=max_difference, cutoffs=list(cutoffs),
                tested_origin_batches=tested_origins, channels_tested=min(p["channels"], channel_batch),
                perturbation=1e6, point_forecasts_compared_on="float32 before cache casting")


def _groups(channels, width):
    return [[start, min(start+width, channels)] for start in range(0, channels, width)]


def electricity_probe(series, p, forecaster, *, max_seconds=None, channel_batch=None):
    """Measure one real F origin with all 321 channels. Grouped runs remain explicit."""
    channels, horizon = p["channels"], p["horizon"]
    if p.get("dataset") != "Electricity" or channels != 321:
        raise ValueError("High-dimensional feasibility probe requires the 321-channel Electricity dataset")
    width = channels if channel_batch is None else channel_batch
    if not 1 <= width <= channels or (max_seconds is not None and max_seconds <= 0):
        raise ValueError("Invalid Electricity group width or latency limit")
    origin = max(p["seq_len"], p["fit"][0]+forecaster.context_length)
    if origin+horizon > p["fit"][1]:
        raise ValueError("No complete F origin with a full probe context")
    groups = _groups(channels, width)
    reset = getattr(forecaster, "cuda_reset_peak", lambda: None)
    peak = getattr(forecaster, "cuda_peak_bytes", lambda: None)
    cleanup = getattr(forecaster, "cuda_cleanup", lambda: None)
    reset()
    start = perf_counter()
    error = shape = None
    try:
        output = np.concatenate([_predict(series, forecaster, np.asarray([origin]), lo, hi, horizon)
                                 for lo, hi in groups], axis=2)
        shape = list(output.shape)
    except RuntimeError as exc:
        if type(exc).__name__ != "OutOfMemoryError" and "CUDA out of memory" not in str(exc):
            raise
        error = str(exc)
    elapsed = perf_counter()-start
    peak_bytes = peak()
    if error is not None:
        status = "cuda_oom"
        cleanup()
    elif max_seconds is not None and elapsed > max_seconds:
        status = "too_slow"
    else:
        status = "passed"
    return dict(status=status, model=forecaster.metadata, model_weights_sha256=forecaster.metadata.get("weights_sha256"),
                dataset=p["dataset"], horizon=horizon, origin_batch=1, channels=channels, channel_batch=width,
                channel_groups=groups, forecast_shape=shape, fit_origin=origin, elapsed_seconds=elapsed,
                max_seconds=max_seconds, cuda_peak_allocated_bytes=peak_bytes, error=error)


class _ScaleAudit:
    def __init__(self):
        self.pred = self.pred_squared = self.truth = self.truth_squared = 0.
        self.abs_truth = self.persistence_squared_error = 0.
        self.errors = np.zeros((2, 2))
        self.count = 0

    def add(self, forecast, cached, truth, persistence):
        y = truth.astype(np.float64)
        f = forecast.astype(np.float64)
        self.count += y.size
        self.pred += f.sum()
        self.pred_squared += np.square(f).sum()
        self.truth += y.sum()
        self.truth_squared += np.square(y).sum()
        self.abs_truth += np.abs(y).sum()
        self.persistence_squared_error += np.square(persistence-y).sum()
        for i, values in enumerate((f, cached)):
            error = values-y
            self.errors[i] += (np.square(error).sum(), np.abs(error).sum())

    def result(self, dtype):
        mp = self.pred/self.count
        mt = self.truth/self.count
        ps = np.sqrt(max(0., self.pred_squared/self.count-mp*mp))
        ts = np.sqrt(max(0., self.truth_squared/self.count-mt*mt))
        ratio = ps/max(ts, 1e-8)
        mse_ratio = self.errors[0, 0]/max(self.persistence_squared_error, 1e-8)
        raw, stored = (dict(MSE=float(sse/self.count), MAE=float(sae/self.count),
                            WAPE=float(sae/max(self.abs_truth, 1e-8)))
                       for sse, sae in self.errors)
        return dict(passed=bool(.05 <= ratio <= 20. and abs(mp-mt) <= 10*max(ts, 1e-8)),
                    population="all complete test origins, leads and channels on normalized scale",
                    forecast_mean=float(mp), target_mean=float(mt), forecast_std=float(ps), target_std=float(ts),
                    forecast_to_target_std_ratio=float(ratio), base_to_persistence_mse_ratio=float(mse_ratio),
                    float32_base=raw, cached_base=stored, cache_dtype=dtype.name,
                    absolute_metric_drift={key: abs(raw[key]-stored[key]) for key in raw})


def export_predictions(series, p, forecaster, path, *, dtype=np.float16, origin_batch=8,
                       channel_batch=None, disk_reserve_bytes=0, past_future_covariates=None):
    """Materialize disposable cache; optional covariates must be known at each origin.

    The callback takes ``(origin, context_start, horizon)`` and supplies a
    ``(covariates, origin-context_start+horizon)`` array using the origin's as-of data.
    """
    path, dtype = Path(path), np.dtype(dtype)
    first, horizon, channels = p["seq_len"], p["horizon"], p["channels"]
    last = p["end"]-horizon
    channel_batch = channels if channel_batch is None else channel_batch
    if series.shape != (p["end"], channels) or last < first:
        raise ValueError("Series and complete-origin bounds disagree with the matrix protocol")
    if origin_batch < 1 or not 1 <= channel_batch <= channels or dtype not in (np.dtype("float16"), np.dtype("float32")):
        raise ValueError("Choose positive batch sizes and float16 or float32 storage")
    if p.get("dataset") == "Electricity":
        if origin_batch != 1:
            raise ValueError("Electricity uses the single-origin GPU geometry validated by its probe")
    elif channel_batch != channels:
        raise ValueError("All target channels must be jointly forecast outside Electricity")
    groups = _groups(channels, channel_batch)
    path.parent.mkdir(parents=True, exist_ok=True)
    shape = (last-first+1, horizon, channels)
    needed = np.prod(shape, dtype=np.int64)*dtype.itemsize+4096
    if shutil.disk_usage(path.parent).free < needed+disk_reserve_bytes:
        raise OSError(f"Insufficient disk space for {needed} byte TSFM cache and reserved headroom")

    started = perf_counter()
    reset_peak = getattr(forecaster, "cuda_reset_peak", None)
    if reset_peak is not None:
        reset_peak()
    causal = _causality_check(series, p, forecaster, origin_batch, channel_batch, past_future_covariates)
    audit = _ScaleAudit()
    max_rounding = forward_seconds = 0.
    leads = np.arange(horizon)
    # Claim the task path before opening it as a memmap. A caller owns task locking.
    path.touch(exist_ok=False)
    try:
        predictions = open_memmap(path, mode="w+", dtype=dtype, shape=shape)
        try:
            bytes_since_flush = 0
            for start in range(first, last+1, origin_batch):
                end = min(start+origin_batch, last+1)
                ids = np.arange(start, end)
                for c, stop in groups:
                    t0 = perf_counter()
                    batch = _predict(series, forecaster, ids, c, stop, horizon, past_future_covariates)
                    forward_seconds += perf_counter()-t0
                    if np.max(np.abs(batch)) > np.finfo(dtype).max:
                        raise OverflowError(f"TSFM forecast exceeds {dtype.name} range at origin {start}")
                    stored = batch.astype(dtype, copy=False)
                    max_rounding = max(max_rounding, float(np.max(np.abs(batch-stored))))
                    predictions[start-first:end-first, :, c:stop] = stored
                    selected = ids >= p["test"][0]
                    if np.any(selected):
                        rows = ids[selected]
                        truth = series[rows[:, None]+leads, c:stop]
                        previous = series[rows-1, c:stop][:, None, :]
                        audit.add(batch[selected], stored[selected], truth, previous)
                bytes_since_flush += len(ids)*horizon*channels*dtype.itemsize
                if bytes_since_flush >= 256*2**20:
                    predictions.flush()
                    if hasattr(predictions._mmap, "madvise"):
                        predictions._mmap.madvise(mmap.MADV_DONTNEED)
                    bytes_since_flush = 0
            predictions.flush()
        finally:
            del predictions
    except BaseException:
        path.unlink(missing_ok=True)
        raise

    if audit.count != len(matrix.origins(p, "test"))*horizon*channels:
        path.unlink()
        raise RuntimeError("TSFM test metrics did not cover every complete origin")
    stat = path.stat()
    cuda_peak = getattr(forecaster, "cuda_peak_bytes", lambda: None)()
    return dict(model=forecaster.metadata, forecast_causality=causal, scale_audit=audit.result(dtype),
                forecast_first_origin=first, forecast_last_origin=last, forecast_origins=shape[0],
                origin_batch=origin_batch, channel_batch=channel_batch, cache_dtype=dtype.name,
                channel_groups=groups, forecast_mode="native_joint" if len(groups) == 1 else "explicit_channel_groups",
                known_past_future_covariates=past_future_covariates is not None,
                cache_bytes=stat.st_size, cache_allocated_bytes=getattr(stat, "st_blocks", ceil(stat.st_size/512))*512,
                fp16_max_abs_rounding_error=max_rounding, cuda_peak_allocated_bytes=cuda_peak,
                export_seconds=perf_counter()-started, frozen_forward_seconds=forward_seconds,
                frozen_forward_ms_per_origin=1000*forward_seconds/shape[0])


def _network_check(job):
    provider, model, kind, url = job
    result = dict(provider=provider, model=model, check=kind, host=urlsplit(url).hostname)
    try:
        headers = {"Range": "bytes=0-7"} if kind == "weights" else {}
        with urlopen(Request(url, headers=headers), timeout=8.) as response:
            result.update(status=response.status, resolved_host=urlsplit(response.geturl()).hostname)
            if kind == "weights":
                # The first eight bytes of a safetensors file encode its header length.
                prefix = response.read(8)
                result["ok"] = bool(len(prefix) == 8 and 1 < int.from_bytes(prefix, "little") <= 100_000_000)
            else:
                payload = json.load(response)
                result["ok"] = bool(payload.get("sha") or payload.get("Success") is True)
                result["revision"] = payload.get("sha")
                if "Code" in payload:
                    result["provider_code"] = payload["Code"]
    except HTTPError as exc:
        result.update(ok=False, status=exc.code, error=exc.reason)
    except (OSError, ValueError) as exc:
        result.update(ok=False, error=type(exc).__name__, detail=str(exc))
    return result


def _dataset_workloads(data_root):
    workloads = {}
    for dataset, spec in matrix.DATASETS.items():
        file = Path(data_root) / spec["path"]
        if not file.is_file():
            workloads[dataset] = {"error": f"Missing dataset file {file}"}
            continue
        with file.open("rb") as handle:
            rows = sum(1 for _ in handle)-1
        runs = {}
        for h in matrix.HORIZONS:
            p = matrix.protocol(dataset, h, rows)
            n = p["end"]-h-p["seq_len"]+1
            runs[str(h)] = dict(p=p, origins=n, channel_forecasts=n*p["channels"],
                                float16_payload_bytes=2*n*h*p["channels"],
                                test_origins=len(matrix.origins(p, "test")))
        workloads[dataset] = {"runs": runs}
    return workloads


def probe(data_root):
    """Record model packages, GPU, data geometry and actual mirror availability."""
    packages = {name: package_version(name) for name in (
        "torch", "numpy", "pandas", "scipy", "chronos-forecasting", "timesfm",
        "transformers", "huggingface-hub", "accelerate", "safetensors")}
    imports = {}
    for name, symbols in {"chronos": ("Chronos2Pipeline",), "timesfm3": ("TimesFM3Evaluator", "ModelConfig")}.items():
        try:
            module = import_module(name)
            missing = [symbol for symbol in symbols if not hasattr(module, symbol)]
            imports[name] = dict(ready=not missing, missing=missing)
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            imports[name] = dict(ready=False, error=f"{type(exc).__name__}: {exc}")

    gpu, torch_cuda = [], None
    if packages["torch"] is not None:
        import torch

        torch_cuda = torch.version.cuda
        for i in range(torch.cuda.device_count()):
            free, total = torch.cuda.mem_get_info(i)
            gpu.append(dict(index=i, name=torch.cuda.get_device_name(i), free_bytes=free, total_bytes=total))

    cached = {}
    if packages["huggingface-hub"] is not None:
        from huggingface_hub import try_to_load_from_cache

        for spec in MODEL_IDENTITIES.values():
            model = spec["model"]
            file = try_to_load_from_cache(model, "model.safetensors", revision=spec["revision"])
            cached[model] = file if isinstance(file, str) else None

    endpoints = {"huggingface": "https://huggingface.co", "hf-mirror": "https://hf-mirror.com"}
    configured = os.environ.get("HF_ENDPOINT", "").rstrip("/")
    if configured and configured not in endpoints.values() and urlsplit(configured).username is None:
        endpoints["configured-hf-endpoint"] = configured
    jobs = []
    for spec in MODEL_IDENTITIES.values():
        model, revision = spec["model"], spec["revision"]
        for label, endpoint in endpoints.items():
            jobs.append((label, model, "metadata", f"{endpoint}/api/models/{model}"))
            jobs.append((label, model, "weights", f"{endpoint}/{model}/resolve/{revision}/model.safetensors"))
        jobs.append(("modelscope", model, "metadata", f"https://modelscope.cn/api/v1/models/{model}"))
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        reachability = list(pool.map(_network_check, jobs))
    return dict(python=sys.version, packages=packages, imports=imports, gpus=gpu, torch_cuda=torch_cuda,
                expected_models=MODEL_IDENTITIES,
                cached_weights=cached, reachability=reachability, datasets=_dataset_workloads(data_root),
                free_dataset_disk_bytes=shutil.disk_usage(data_root).free if Path(data_root).exists() else None)


def measure(workloads, model, device, *, data_root=None, context_length=512, origin_batch=8,
            model_batch=64, revision=None, local_files_only=False, family=None, repeats=3,
            max_electricity_seconds=None, skip_electricity=False):
    """Time native joint batching and a separate native Electricity F-only origin."""
    if min(origin_batch, model_batch, repeats) < 1:
        raise ValueError("Measurement requires positive batch geometry and repeats")
    widths = sorted({run["p"]["channels"] for dataset, workload in workloads.items() if dataset != "Electricity"
                     for run in workload.get("runs", {}).values()})
    electricity_runs = workloads.get("Electricity", {}).get("runs", {}) if not skip_electricity else {}
    electricity = (load_dataset(data_root, "Electricity", matrix.HORIZONS[0])[0] if electricity_runs else None)
    if not widths and electricity is None:
        raise ValueError("No dataset available for the throughput projection")

    origin_ids = np.arange(context_length, context_length+origin_batch)
    timeline = np.arange(context_length+origin_batch)[:, None]
    demo = np.asarray(np.sin(timeline / 20 + np.arange(max(widths, default=1))[None, :]), dtype=np.float32)
    latencies = {}
    probes = {}
    for horizon in matrix.HORIZONS:
        forecaster = load_forecaster(model, device, horizon, context_length=context_length,
                                     batch_size=model_batch, revision=revision,
                                     local_files_only=local_files_only, family=family)
        latencies[str(horizon)] = tile_latencies = {}
        for width in widths:
            _predict(demo, forecaster, origin_ids, 0, width, horizon)
            forecaster.cuda_reset_peak()
            seconds = []
            for _ in range(repeats):
                start = perf_counter()
                _predict(demo, forecaster, origin_ids, 0, width, horizon)
                seconds.append(perf_counter()-start)
            tile_latencies[str(width)] = dict(seconds_per_tile=float(np.median(seconds)), repetitions=seconds,
                                              cuda_peak_allocated_bytes=forecaster.cuda_peak_bytes())
        if electricity is not None:
            p = electricity_runs[str(horizon)]["p"]
            probes[str(horizon)] = electricity_probe(electricity, p, forecaster, max_seconds=max_electricity_seconds)
        model_metadata = forecaster.metadata
        del forecaster

    by_dataset = {}
    for dataset, workload in workloads.items():
        if "runs" not in workload:
            by_dataset[dataset] = {"error": workload["error"]}
            continue
        runs = workload["runs"]
        if dataset == "Electricity":
            if not probes:
                by_dataset[dataset] = dict(status="not_measured")
                continue
            estimates = {h: run["origins"]*probes[h]["elapsed_seconds"]
                         if probes[h]["forecast_shape"] is not None else None for h, run in runs.items()}
        else:
            estimates = {h: ceil(run["origins"]/origin_batch)*latencies[h][str(run["p"]["channels"])]["seconds_per_tile"]
                         for h, run in runs.items()}
        by_dataset[dataset] = dict(forward_seconds_by_horizon=estimates,
                                   four_horizon_forward_seconds=sum(estimates.values()) if None not in estimates.values() else None)
    return dict(model=model_metadata, origin_batch=origin_batch, model_batch=model_batch,
                estimate_basis="median warm native joint batches; Electricity native single F-origin timing; excludes calibration and disk IO",
                measurements=latencies, electricity_native_probes=probes, estimated_by_dataset=by_dataset)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode in ("probe", "measure"):
        part = modes.add_parser(mode)
        part.add_argument("--data-root", required=True, type=Path)
    part.add_argument("--model", required=True)
    part.add_argument("--family", choices=("chronos", "timesfm"))
    part.add_argument("--device", default="cuda:0")
    part.add_argument("--revision")
    part.add_argument("--local-files-only", action="store_true")
    part.add_argument("--context-length", type=int, default=512)
    part.add_argument("--origin-batch", type=int, default=8)
    part.add_argument("--model-batch", type=int, default=64)
    part.add_argument("--repeats", type=int, default=3)
    part.add_argument("--max-electricity-seconds", type=float)
    part.add_argument("--skip-electricity", action="store_true")
    args = vars(parser.parse_args())
    mode, root = args.pop("mode"), args.pop("data_root")
    # Official model loaders may print progress on stdout. Keep CLI JSON parseable.
    with redirect_stdout(sys.stderr):
        result = probe(root) if mode == "probe" else measure(_dataset_workloads(root), data_root=root, **args)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
