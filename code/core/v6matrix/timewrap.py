"""Single-child wall-clock and kernel RSS recording, without GNU time dependency."""
import json
import subprocess
import sys
import time
from pathlib import Path


def main():
    import resource
    output=Path(sys.argv[1]);command=sys.argv[2:]
    started=time.perf_counter();child=subprocess.Popen(command);code=child.wait()
    elapsed=time.perf_counter()-started;usage=resource.getrusage(resource.RUSAGE_CHILDREN)
    with output.open('x',encoding='utf-8') as f:
        f.write('Measurement: Python resource.getrusage(RUSAGE_CHILDREN), single worker child\n')
        f.write(f'Elapsed (wall clock) time (seconds): {elapsed:.6f}\n')
        f.write(f'Maximum resident set size (kbytes): {usage.ru_maxrss}\n')
        f.write(f'User time (seconds): {usage.ru_utime:.6f}\nSystem time (seconds): {usage.ru_stime:.6f}\nExit status: {code}\n')
    raise SystemExit(code if code>=0 else 128-code)


if __name__=='__main__':main()
