from __future__ import annotations
from pathlib import Path
import shutil

import numpy as np
from v6matrix import protocol as S


class ArrayCache:
    def __init__(self,data,predictions,length,horizon):
        self.data,self.pred=data,predictions
        self.L,self.H=int(length),int(horizon)
        if predictions.shape!=(len(data)-length-horizon+1,horizon,data.shape[1]):raise ValueError('Incomplete prediction cache')

    def base(self,origin):
        i=int(origin)-self.L
        if i<0 or i>=len(self.pred):raise IndexError('Origin outside complete cache range')
        return np.asarray(self.pred[i])

    def residual(self,origin,now):
        if int(origin)+self.H>int(now):raise ValueError('Attempted immature label access')
        return self.data[origin:origin+self.H].astype(np.float64)-self.base(origin).astype(np.float64)

    def release_pages(self):
        mm=getattr(self.pred,'_mmap',None)
        if mm is not None and hasattr(mm,'madvise'):
            import mmap
            mm.madvise(mmap.MADV_DONTNEED)
            if getattr(self,'path',None):
                import os
                if hasattr(os,'posix_fadvise'):
                    with self.path.open('rb') as f:os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)


def system_cache_dir(out, config):
    scratch = config.get("system_cache_root")
    if not scratch:
        return None
    parts = out.relative_to(Path(config["root"]) / "tasks").parts
    if len(parts) != 4 or parts[0] != "Electricity" or parts[2] != "H720":
        return None
    folder = Path(scratch).joinpath(*parts)
    if folder.resolve() != folder:
        raise RuntimeError("System cache directory must be an absolute path without symlinks")
    return folder


class CacheDestination:
    def __init__(self, out, config):
        self.local = out / "prediction_cache.npy"
        self.scratch = system_cache_dir(out, config)
        self.path = self.local

    def available_gib(self, required_gib):
        if self.scratch is not None:
            scratch_root = self.scratch.parents[3]
            scratch_root.mkdir(mode=0o700, exist_ok=True)
            system_free = shutil.disk_usage(scratch_root).free / 2**30
            if system_free >= required_gib:
                self.path = self.scratch / self.local.name
                return system_free
        self.path = self.local
        return shutil.disk_usage(self.local.parent).free / 2**30

    def existing(self):
        manifest = self.local.parent / "CACHE.json"
        if manifest.exists() and S.read_json(manifest).get("storage") == "system":
            if self.scratch is None:
                raise RuntimeError("System prediction cache requires its configured scratch directory")
            return self.scratch / self.local.name
        return self.local

    def clear_incomplete_scratch(self):
        if self.scratch is None:
            return
        # The worker holds the task claim. A retry can release its own unpublished files.
        for name in ("prediction_cache.partial.npy", self.local.name):
            path = self.scratch / name
            if path.is_symlink():
                raise RuntimeError("Unexpected symlink in system prediction cache")
            path.unlink(missing_ok=True)


def load(out,data,path=None):
    manifest=S.read_json(out/'CACHE.json')
    if path is None:path=out/'prediction_cache.npy'
    if not path.exists() or S.digest(path)!=manifest['sha256']:raise ValueError('Prediction cache hash mismatch')
    pred=np.load(path,mmap_mode='r')
    result=ArrayCache(data,pred,manifest['seq_len'],manifest['horizon']);result.path=path
    return result
