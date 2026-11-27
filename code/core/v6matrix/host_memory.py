"""Host-memory leases and nonblocking cache-space admission; no model math."""
from pathlib import Path
import os
import shutil
import time
import psutil
from v6matrix import protocol as S


class HostMemoryLease:
    def __init__(self,config,event=lambda *a,**k:None):
        self.config,self.event=config,event;self.enabled=config.get('stage_memory_admission',False)
        self.amount=0.;self.guard=None
        if self.enabled:
            root=Path(config['root']);self.directory=root/'host_memory_leases';self.directory.mkdir(exist_ok=True)
            self.guard=(root/'HOST_MEMORY.lock').open('a+')
            self.pid=os.getpid();self.created=psutil.Process().create_time()
            self.path=self.directory/f'{self.pid}_{int(self.created*1e6)}.json'

    def reserve(self,amount,phase):
        if not self.enabled:return
        import fcntl
        last_notice=0.
        while True:
            granted=False;total=0.
            fcntl.flock(self.guard,fcntl.LOCK_EX)
            try:
                for path in self.directory.glob('*.json'):
                    rec=S.read_json(path)
                    try:
                        p=psutil.Process(rec['pid'])
                        alive=abs(p.create_time()-rec['created'])<.01 and p.status()!=psutil.STATUS_ZOMBIE
                    except psutil.NoSuchProcess:alive=False
                    if not alive:path.unlink();continue
                    if path!=self.path:total+=rec['reserved_gib']
                if total+amount+self.config.get('gpu_workspace_reserve_gib',0.)<=self.config['memory_budget_gib']:
                    S.write_json(self.path,dict(pid=self.pid,created=self.created,reserved_gib=amount,phase=phase,when=time.time()))
                    self.amount=amount;granted=True
            finally:fcntl.flock(self.guard,fcntl.LOCK_UN)
            if granted:
                self.event('host_memory_reserved',phase=phase,reserved_gib=amount,total_task_reserved_gib=total+amount,
                    gpu_workspace_gib=self.config.get('gpu_workspace_reserve_gib',0.),budget_gib=self.config['memory_budget_gib'])
                return
            if time.time()-last_notice>=60:
                self.event('waiting_host_memory',phase=phase,requested_gib=amount,total_other_task_reserved_gib=total);last_notice=time.time()
            time.sleep(.5)

    def __enter__(self):
        self.reserve(float(self.config.get('waiting_host_memory_gib',2.)),'training_or_waiting')
        return self

    def __exit__(self,*args):
        if self.guard is None:return
        import fcntl
        fcntl.flock(self.guard,fcntl.LOCK_EX)
        try:
            if self.path.exists():self.path.unlink()
        finally:fcntl.flock(self.guard,fcntl.LOCK_UN);self.guard.close()
        self.event('host_memory_released',reserved_gib=self.amount)


def acquire_cache_writer(lock,root,required_gib,*,free_gib=None,on_wait=lambda:None,poll=1.):
    """Retain the writer lock only when this cache fits with the disk reserve."""
    import fcntl
    free_gib=free_gib or (lambda:shutil.disk_usage(root).free/2**30)
    while True:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:time.sleep(poll);continue
        if free_gib()>=required_gib:return
        fcntl.flock(lock,fcntl.LOCK_UN)
        on_wait();time.sleep(poll)
