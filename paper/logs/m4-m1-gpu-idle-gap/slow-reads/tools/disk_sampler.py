"""Samples the block-storage counters of every drive (IOBlockStorageDriver statistics, no root) twice a second.

One JSON line per sample: wall clock and, per driver, bytes and operations read and written and the time spent in them.
"""
import json
import re
import subprocess
import sys
import time

KEYS = ("Bytes (Read)", "Bytes (Write)", "Operations (Read)", "Operations (Write)", "Total Time (Read)", "Total Time (Write)",
        "Latency Time (Read)", "Latency Time (Write)", "Retries (Read)", "Errors (Read)")
period = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
while True:
    t = time.time()
    out = subprocess.run(["ioreg", "-c", "IOBlockStorageDriver", "-r", "-w0", "-d1"], capture_output=True, text=True).stdout
    drivers = []
    for m in re.finditer(r'"Statistics" = \{([^}]*)\}', out):
        drivers.append({k: int(v) for k, v in re.findall(r'"([^"]+)"=(\d+)', m.group(1)) if k in KEYS})
    print(json.dumps({"t": round(t, 3), "took": round(time.time() - t, 3), "drivers": drivers}), flush=True)
    time.sleep(max(0.0, period - (time.time() - t)))
