"""Once a second: disk bytes read and written by every process since the last sample (proc_pid_rusage, no root).

One JSON line per sample with the processes that moved at least 1 MB, largest first, and how many could not be read.
"""
import ctypes as C
import json
import sys
import time

lib = C.CDLL("/usr/lib/libproc.dylib")


class RUsageV2(C.Structure):
    _fields_ = [("ri_uuid", C.c_uint8 * 16)] + [(n, C.c_uint64) for n in (
        "ri_user_time", "ri_system_time", "ri_pkg_idle_wkups", "ri_interrupt_wkups", "ri_pageins", "ri_wired_size",
        "ri_resident_size", "ri_phys_footprint", "ri_proc_start_abstime", "ri_proc_exit_abstime",
        "ri_child_user_time", "ri_child_system_time", "ri_child_pkg_idle_wkups", "ri_child_interrupt_wkups",
        "ri_child_pageins", "ri_child_elapsed_abstime", "ri_diskio_bytesread", "ri_diskio_byteswritten")]


def snapshot():
    n = lib.proc_listallpids(None, 0)
    pids = (C.c_int * (n + 64))()
    n = lib.proc_listallpids(pids, C.sizeof(pids))
    out, denied = {}, 0
    name = C.create_string_buffer(256)
    for pid in pids[:n]:
        ru = RUsageV2()
        if lib.proc_pid_rusage(pid, 2, C.byref(ru)) != 0:
            denied += 1
            continue
        lib.proc_name(pid, name, 256)
        out[pid] = (name.value.decode(errors="replace"), ru.ri_diskio_bytesread, ru.ri_diskio_byteswritten, ru.ri_pageins)
    return out, denied


period = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
prev, _ = snapshot()
while True:
    time.sleep(period)
    t = time.time()
    cur, denied = snapshot()
    moved = []
    for pid, (nm, r, w, pg) in cur.items():
        if pid in prev:
            dr, dw, dp = r - prev[pid][1], w - prev[pid][2], pg - prev[pid][3]
            if dr + dw >= 1 << 20 or dp >= 256:
                moved.append([nm, pid, dr, dw, dp])
    moved.sort(key=lambda x: -(x[2] + x[3]))
    print(json.dumps({"t": round(t, 3), "took": round(time.time() - t, 3), "n": len(cur), "denied": denied, "moved": moved[:12]}), flush=True)
    prev = cur
