"""Read-only replay of the frozen Track A supervised backbones."""
from __future__ import annotations

from contextlib import nullcontext
import mmap
import os
from pathlib import Path
import shutil
from time import perf_counter
from types import MethodType

import numpy as np
from numpy.lib.format import open_memmap

from v6matrix import cache as C, protocol as S


SOURCE_ROOT = "./artifacts/run_v6matrix"
DATA_ROOT = "./data"
REFERENCE_METHODS = ("Base", "Offline Ridge", "Shared V6")
SOURCE_FILES = ("backbone.pth", "normalized_series.npy", "RESULT.json", "BACKBONE.json",
                "CACHE.json", "PROTOCOL.json")


def archive_task(task):
    """Resolve the Track A task ID independently of runner-only fields."""
    dataset, backbone, horizon, seed = (task[k] for k in ("dataset", "backbone", "horizon", "seed"))
    if (dataset not in S.DATASETS or dataset == "Electricity" or backbone not in S.MODELS
            or horizon not in S.HORIZONS or seed not in S.SEEDS):
        raise ValueError(f"Unsupported frozen Track A task: {task}")
    return dict(dataset=dataset, backbone=backbone, horizon=horizon, seed=seed,
                task_id=f"{dataset}__{backbone}__H{horizon}__s{seed}")


def _verified_archive(source_root, task):
    source = S.task_dir(source_root, task)
    receipt = S.read_json(source / "COMPLETED.json")
    if receipt["task"] != task or receipt["protocol_version"] != S.VERSION:
        raise ValueError(f"Historical completion identity mismatch: {source}")
    for name in SOURCE_FILES:
        if S.digest(source / name) != receipt["hashes"][name]:
            raise ValueError(f"Historical artifact hash mismatch: {source / name}")

    reference = S.read_json(source / "RESULT.json")
    manifest = S.read_json(source / "CACHE.json")
    protocol = S.read_json(source / "PROTOCOL.json")
    backbone = S.read_json(source / "BACKBONE.json")
    config = S.protocol(task["dataset"], task["horizon"], protocol["rows"])
    shape = [config["end"] - config["seq_len"] - config["horizon"] + 1,
             config["horizon"], config["channels"]]
    if (reference["task"] != task or reference["protocol_version"] != S.VERSION
            or reference["protocol"] != protocol or protocol != config
            or reference["backbone"] != backbone or backbone["protocol_version"] != S.VERSION
            or reference["cache"] != manifest or manifest["protocol_version"] != S.VERSION
            or manifest["seq_len"] != config["seq_len"] or manifest["horizon"] != config["horizon"]
            or manifest["shape"] != shape
            or manifest["origins"] != [config["seq_len"], config["end"] - config["horizon"] + 1]
            or manifest["backbone_sha256"] != receipt["hashes"]["backbone.pth"]
            or backbone["checkpoint_sha256"] != receipt["hashes"]["backbone.pth"]
            or backbone["scaler_fit"] != config["fit"]
            or backbone["test_access_during_training"] != 0):
        raise ValueError(f"Frozen checkpoint, scaler or cache provenance mismatch: {source}")
    data = np.load(source / "normalized_series.npy", allow_pickle=False)
    if data.shape != (protocol["end"], protocol["channels"]) or data.dtype != np.float32:
        raise ValueError(f"Unexpected historical normalized series shape or dtype: {source}")
    return source, receipt, reference, protocol, data


def _timestamp_features(task, protocol, data_root, reference):
    """Recover known calendar covariates from the exact frozen source CSV."""
    import pandas as pd
    from v6matrix import backbone as B

    path = Path(data_root) / S.DATASETS[task["dataset"]]["path"]
    if S.digest(path) != reference["backbone"]["data_sha256"]:
        raise ValueError(f"Input CSV differs from the frozen checkpoint record: {path}")
    dates = pd.to_datetime(pd.read_csv(path, usecols=["date"], nrows=protocol["end"])["date"])
    if len(dates) != protocol["end"] or dates.isna().any():
        raise ValueError(f"Missing or invalid timestamps in archived CSV: {path}")
    B.vendor_path()
    from utils.timefeatures import time_features

    return time_features(pd.DatetimeIndex(dates), freq=protocol["freq"]).T.astype(np.float32)


def _release_cache_pages(cache, path):
    cache.flush()
    mapping = cache._mmap
    if hasattr(mapping, "madvise"):
        mapping.madvise(mmap.MADV_DONTNEED)
    if hasattr(os, "posix_fadvise"):
        with path.open("rb") as handle:
            os.posix_fadvise(handle.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def _forecast(model, torch, device, data, stamps, origins, protocol):
    """Build every encoder/decoder solely from history and known timestamps."""
    context = origins[:, None] + np.arange(-protocol["seq_len"], 0)
    decoder = origins[:, None] + np.arange(-protocol["label_len"], protocol["horizon"])
    x = torch.from_numpy(data[context]).to(device)
    x_mark = torch.from_numpy(stamps[context]).to(device)
    y_mark = torch.from_numpy(stamps[decoder]).to(device)
    past = x[:, -protocol["label_len"]:]
    zeros = x.new_zeros((len(x), protocol["horizon"], protocol["channels"]))
    prediction = model(x, x_mark, torch.cat((past, zeros), dim=1), y_mark)
    if isinstance(prediction, tuple):
        prediction = prediction[0]
    prediction = prediction[:, -protocol["horizon"]:]
    expected_shape = (len(x), protocol["horizon"], protocol["channels"])
    if tuple(prediction.shape) != expected_shape:
        raise ValueError(f"Unexpected backbone output shape: {prediction.shape} != {expected_shape}")
    return prediction.cpu().numpy()


def _timesnet_originwise(block, x):
    """Preserve TimesBlock convolutions while choosing periods per origin."""
    import torch

    batch, steps, channels = x.shape
    amplitude = torch.fft.rfft(x, dim=1).abs().mean(-1)
    scores = amplitude.clone()
    scores[:, 0] = -torch.inf
    frequencies = torch.topk(scores, block.k, dim=1).indices
    periods = steps // frequencies
    weights = amplitude.gather(1, frequencies).softmax(dim=1)
    responses = x.new_empty((batch, block.k, steps, channels))
    for period in periods.unique().tolist():
        padding = -steps % period
        padded = torch.nn.functional.pad(x, (0, 0, 0, padding))
        # Keep every convolution's batch shape independent of the other origins'
        # routes so that their periods cannot change the numerics of this origin.
        grid = padded.reshape(batch, -1, period, channels).permute(0, 3, 1, 2).contiguous()
        output = block.conv(grid).permute(0, 2, 3, 1).reshape(batch, steps + padding, channels)
        rows, ranks = torch.where(periods == period)
        responses[rows, ranks] = output[rows, :steps]
    responses = responses.permute(0, 2, 3, 1)
    return x + torch.sum(responses * weights[:, None, None, :], dim=-1)


def _use_originwise_timesnet(model):
    for block in model.model:
        block.forward = MethodType(_timesnet_originwise, block)


def export(task, forecast_path, dtype, *, source_root=SOURCE_ROOT, data_root=DATA_ROOT,
           device="cuda:0", disk_reserve_bytes=4 * 2**30):
    """Export one temporary cache from verified archive weights and normalized inputs."""
    import torch
    from v6matrix import backbone as B

    started = perf_counter()
    task = archive_task(task)
    forecast_path = Path(forecast_path).resolve()
    if Path(source_root).resolve() in (forecast_path, *forecast_path.parents):
        raise ValueError("Track A replay scratch must be outside the frozen source tree")
    if forecast_path.exists():
        raise FileExistsError(f"Scratch prediction path already exists: {forecast_path}")
    dtype = np.dtype(dtype)
    if dtype not in (np.dtype(np.float16), np.dtype(np.float32)):
        raise ValueError(f"Unsupported scratch prediction dtype: {dtype}")
    source, receipt, reference, protocol, data = _verified_archive(source_root, task)
    shape = tuple(reference["cache"]["shape"])
    projected = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize + 4096
    free = shutil.disk_usage(forecast_path.parent).free
    if free < projected + int(disk_reserve_bytes):
        raise OSError(f"Track A scratch needs {projected} bytes plus {disk_reserve_bytes} reserve, "
                      f"but only {free} bytes are available: {forecast_path.parent}")
    stamps = _timestamp_features(task, protocol, data_root, reference)
    args, args_meta = B.arguments(task, protocol)
    archived_args = source / "ARGS.json"
    if archived_args.exists() and S.read_json(archived_args) != dict(arguments=vars(args), source=args_meta):
        raise ValueError(f"Replay architecture arguments differ from the historical run: {archived_args}")
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Track A CUDA replay was requested, but CUDA is not available")
    B.seed_all(task["seed"])
    model = B.build(args, device)
    state = torch.load(source / "backbone.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    del state
    model.eval()
    model.requires_grad_(False)

    # Vendor TimesNet pools FFT amplitudes across ordered origins. Keep the
    # checkpoint layers and change only period routing to match solo inference.
    originwise_fft = task["backbone"] == "TimesNet"
    original_batch_size = int(args.batch_size)
    batch_size = min(original_batch_size, 32) if originwise_fft else original_batch_size
    precision = torch.get_float32_matmul_precision()
    backend = nullcontext()
    if originwise_fft:
        _use_originwise_timesnet(model)
        backend = torch.backends.cudnn.flags(enabled=torch.backends.cudnn.enabled,
                                             deterministic=True, allow_tf32=False)
    first = protocol["seq_len"]
    cache = open_memmap(forecast_path, mode="w+", dtype=dtype, shape=shape)
    try:
        forward_started = perf_counter()
        if originwise_fft:
            torch.set_float32_matmul_precision("highest")
        with backend, torch.no_grad():
            for lo in range(0, shape[0], batch_size):
                hi = min(lo + batch_size, shape[0])
                pred = _forecast(model, torch, device, data, stamps, np.arange(first + lo, first + hi),
                                 protocol).astype(dtype, copy=False)
                if not np.isfinite(pred).all():
                    raise ValueError(f"Nonfinite prediction after cache casting: {task['task_id']} at {first + lo}")
                cache[lo:hi] = pred
                if hi % 1024 < batch_size:
                    _release_cache_pages(cache, forecast_path)
        _release_cache_pages(cache, forecast_path)
        forward_seconds = perf_counter() - forward_started
    finally:
        cache._mmap.close()
        del model
        if originwise_fft:
            torch.set_float32_matmul_precision(precision)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    historical_sha = reference["cache"]["sha256"]
    cache_sha = S.digest(forecast_path)
    result = C.ArrayCache(data, np.load(forecast_path, mmap_mode="r", allow_pickle=False), first,
                          protocol["horizon"])
    result.path = forecast_path
    metadata = dict(
        source="frozen checkpoint forward pass",
        backbone_sha256=receipt["hashes"]["backbone.pth"],
        normalized_series_sha256=receipt["hashes"]["normalized_series.npy"],
        historical_result_sha256=receipt["hashes"]["RESULT.json"],
        historical_cache_sha256=historical_sha,
        predictions_sha256=cache_sha,
        historical_cache_byte_match=dtype == np.dtype(np.float32) and cache_sha == historical_sha,
        historical_comparator_causal=not originwise_fft,
        historical_metrics={name: {k: float(reference["methods"][name][k]) for k in ("mse", "mae")}
                            for name in REFERENCE_METHODS},
        forecast_dtype=dtype.name,
        context_length=first,
        batch_size=batch_size,
        historical_batch_size=original_batch_size,
        batch_policy=("independent FFT periods per origin; frozen convolution weights; TF32 disabled"
                      if originwise_fft else "frozen archive batch size"),
        temporary_cache_bytes=forecast_path.stat().st_size,
        forward_seconds=forward_seconds,
        forward_ms_per_origin=1000 * forward_seconds / shape[0],
        export_wall_seconds=perf_counter() - started,
        training_steps=0,
    )
    return result, protocol, metadata
