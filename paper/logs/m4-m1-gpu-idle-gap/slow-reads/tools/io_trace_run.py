"""Runs an engine script unchanged and records every os.preadv call it makes.

  IO_TRACE_OUT=reads.txt python io_trace_run.py scripts/qwen_slab_engine.py single <slab> ...

One line per call: start and end (wall clock, s), bytes returned, thread id, file offset.
"""
import atexit
import os
import runpy
import sys
import threading
import time

OUT = os.environ["IO_TRACE_OUT"]
_real = os.preadv
_log = []


def _preadv(fd, bufs, off):
    t0 = time.time()
    n = _real(fd, bufs, off)
    _log.append((t0, time.time(), n, threading.get_ident(), off))
    return n


def _dump():
    with open(OUT, "w") as f:
        for r in _log:
            f.write("%.6f %.6f %d %d %d\n" % r)


os.preadv = _preadv
open(OUT + ".pid", "w").write(str(os.getpid()))
atexit.register(_dump)
script = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
