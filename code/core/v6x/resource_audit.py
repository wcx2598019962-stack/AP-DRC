"""Append-only, per-attempt resource records; no CUDA use in the sampler thread."""
from __future__ import annotations
import contextlib
import datetime
import json
import os
import sys
import threading
import time
import uuid
from pathlib import Path

_ACTIVE = None


def host_sample(pid=None):
    pid=pid or os.getpid()
    result={}
    try:
        for line in Path(f'/proc/{pid}/status').read_text().splitlines():
            if line.startswith(('VmRSS:', 'VmHWM:')):
                key='rss_gib' if line.startswith('VmRSS:') else 'lifetime_peak_rss_gib'
                result[key]=int(line.split()[1])/2**20
    except (FileNotFoundError,PermissionError):
        pass
    try:result['cgroup_used_gib']=int(Path('/sys/fs/cgroup/memory.current').read_text())/2**30
    except (FileNotFoundError,ValueError):pass
    return result


def cuda_peaks(reset=False):
    torch=sys.modules.get('torch')
    if torch is None or not torch.cuda.is_initialized():return {}
    torch.cuda.synchronize()
    data=dict(cuda_allocated_peak_gib=torch.cuda.max_memory_allocated()/2**30,
              cuda_reserved_peak_gib=torch.cuda.max_memory_reserved()/2**30)
    if reset:torch.cuda.reset_peak_memory_stats()
    return data


class Tee:
    def __init__(self, original, log, lock):self.original,self.log,self.lock=original,log,lock
    def write(self,value):
        with self.lock:self.log.write(value);self.log.flush()
        return self.original.write(value)
    def flush(self):self.original.flush();self.log.flush()
    def __getattr__(self,key):return getattr(self.original,key)


class ResourceAudit:
    def __init__(self, root, label, interval=1.0):
        stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
        self.directory=Path(root)/'attempt_logs'/f'{stamp}_{os.getpid()}_{uuid.uuid4().hex[:8]}'
        self.label,self.interval=label,interval
        self.stop=threading.Event();self.lock=threading.RLock()
        self.stages={};self.current=None;self.max_rss=0.;self.max_hwm=0.;self.cuda_max={}

    def event(self,kind,**data):
        with self.lock:
            self.events.write(json.dumps(dict(time=time.time(),event=kind,**data),allow_nan=False)+'\n')
            self.events.flush()

    def sample(self):
        data=host_sample()
        with self.lock:
            self.max_rss=max(self.max_rss,data.get('rss_gib',0))
            self.max_hwm=max(self.max_hwm,data.get('lifetime_peak_rss_gib',0))
            if self.current is not None:
                d=self.stages[self.current]
                d['sampled_peak_rss_gib']=max(d['sampled_peak_rss_gib'],data.get('rss_gib',0))
            self.event('resource_sample',stage=self.current,**data)

    def sampler(self):
        while not self.stop.wait(self.interval):self.sample()

    def __enter__(self):
        global _ACTIVE
        self.previous=_ACTIVE;_ACTIVE=self
        self.directory.mkdir(parents=True,exist_ok=False)
        self.console=(self.directory/'console.log').open('x',encoding='utf-8')
        self.events=(self.directory/'resources.jsonl').open('x',encoding='utf-8')
        self.redirect=contextlib.ExitStack()
        self.redirect.enter_context(contextlib.redirect_stdout(Tee(sys.stdout,self.console,self.lock)))
        self.redirect.enter_context(contextlib.redirect_stderr(Tee(sys.stderr,self.console,self.lock)))
        self.started=time.perf_counter();self.started_unix=time.time()
        self.event('attempt_start',pid=os.getpid(),label=self.label,sample_interval_seconds=self.interval)
        self.sample();self.thread=threading.Thread(target=self.sampler,daemon=True);self.thread.start()
        return self

    def start_stage(self,name):
        if self.current is not None:self.end_stage()
        if name in self.stages:raise ValueError('Duplicate stage name')
        cuda_peaks(reset=True)
        self.current=name
        self.stages[name]=dict(started_unix=time.time(),sampled_peak_rss_gib=0.,_clock=time.perf_counter())
        self.event('stage_start',stage=name);self.sample()

    def end_stage(self):
        if self.current is None:return
        self.sample();name=self.current;d=self.stages[name]
        d.update(cuda_peaks())
        d['wall_seconds']=time.perf_counter()-d.pop('_clock')
        d['process_lifetime_peak_rss_gib_at_end']=host_sample().get('lifetime_peak_rss_gib')
        for k,v in d.items():
            if k.startswith('cuda_'):self.cuda_max[k]=max(self.cuda_max.get(k,0),v)
        self.event('stage_end',stage=name,measurement=d)
        self.current=None

    @contextlib.contextmanager
    def stage(self,name):
        self.start_stage(name)
        try:yield
        finally:self.end_stage()

    def __exit__(self,typ,value,tb):
        global _ACTIVE
        try:
            self.end_stage();self.stop.set();self.thread.join(timeout=3);self.sample()
            self.summary=dict(label=self.label,pid=os.getpid(),started_unix=self.started_unix,
                wall_seconds=time.perf_counter()-self.started,status='ok' if typ is None else 'error',
                error=None if value is None else repr(value),process_lifetime_peak_rss_gib=self.max_hwm,
                sampled_peak_rss_gib=self.max_rss,sample_interval_seconds=self.interval,
                host_peak_scope='fresh worker lifetime; per-stage RSS peaks are sampled lower bounds',
                gpu_peak_scope='PyTorch allocator peaks, synchronized and reset at stage boundaries',
                stages=self.stages,**self.cuda_max)
            with (self.directory/'summary.json').open('x',encoding='utf-8') as f:json.dump(self.summary,f,indent=2)
            self.event('attempt_end',status=self.summary['status'])
        finally:
            _ACTIVE=self.previous;self.redirect.close();self.console.close();self.events.close()
        return False


def audited_call(name,fn,*args,**kwargs):
    if _ACTIVE is None:return fn(*args,**kwargs)
    with _ACTIVE.stage(name):return fn(*args,**kwargs)
