"""A helper process for the pacing tests: `sleep [us]` only sleeps (20 microseconds at a time by default), `spin` never sleeps.
On SIGTERM it prints where it ran: CPU seconds and cycles on performance and on efficiency cores, and its wakes."""
import ctypes
import json
import signal
import sys
import time


class Counts(ctypes.Structure):
    _fields_ = [("instructions", ctypes.c_uint64), ("cycles", ctypes.c_uint64), ("user", ctypes.c_uint64), ("system", ctypes.c_uint64)]


class Timebase(ctypes.Structure):
    _fields_ = [("numer", ctypes.c_uint32), ("denom", ctypes.c_uint32)]


_lib = ctypes.CDLL("/usr/lib/system/libsystem_kernel.dylib")
_tb = Timebase()
_lib.mach_timebase_info(ctypes.byref(_tb))


def core_counts():
    buf = (Counts * 2)()
    _lib.thread_selfcounts(4, ctypes.byref(buf), ctypes.sizeof(buf))  # per performance level: P, E
    return [(b.cycles, (b.user + b.system) * _tb.numer / _tb.denom / 1e9) for b in buf]


mode, out = sys.argv[1], sys.argv[2]
nap = float(sys.argv[3]) * 1e-6 if len(sys.argv) > 3 else 20e-6
stop = [False]
signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__(0, True))
t0, c0, n = time.time(), core_counts(), 0
while not stop[0]:
    if mode == "sleep":
        time.sleep(nap)
    n += 1
c1, t1 = core_counts(), time.time()
p, e = [(b[0] - a[0], b[1] - a[1]) for a, b in zip(c0, c1)]
with open(out, "a") as f:
    f.write(json.dumps(dict(kind="helper", mode=mode, sleep_us=round(nap * 1e6) if mode == "sleep" else None, t_start=t0, t_end=t1, loops=n, loops_per_s=round(n / (t1 - t0)),
                            p_cpu_s=round(p[1], 3), e_cpu_s=round(e[1], 4), p_ghz=round(p[0] / p[1] / 1e9, 3) if p[1] > 1e-3 else None,
                            e_ghz=round(e[0] / e[1] / 1e9, 3) if e[1] > 1e-3 else None, cpu_share=round((p[1] + e[1]) / (t1 - t0), 3))) + "\n")
