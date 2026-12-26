"""Reads files the way the streamed engine reads expert records, with no model and no GPU work.

  python ssd_read_probe.py --seconds 240 --threads 8 --out reads.txt FILE [FILE ...]

Each thread does one preadv of --size bytes (default 2,654,208, one Qwen3-30B expert record) at a random
record-aligned offset of a random file, on an F_NOCACHE descriptor, back to back. --duty 0.7 keeps reads in
flight for that share of every second. One line per call goes to --out: start, end (wall clock, s), bytes,
thread, offset, file index. Prints one summary line per second.
"""
import argparse
import fcntl
import os
import random
import threading
import time
from statistics import median

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+")
ap.add_argument("--seconds", type=float, default=240)
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--size", type=int, default=2654208)
ap.add_argument("--duty", type=float, default=1.0)
ap.add_argument("--span-gib", type=float, default=0, help="use only the first this many GiB of every file (0 = all)")
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--out", required=True)
a = ap.parse_args()

fds, spans = [], []
for p in a.files:
    fd = os.open(p, os.O_RDONLY)
    fcntl.fcntl(fd, 48, 1)  # F_NOCACHE
    n = os.fstat(fd).st_size
    if a.span_gib:
        n = min(n, int(a.span_gib * (1 << 30)))
    fds.append(fd)
    spans.append(n // a.size)
log, stop = [], time.time() + a.seconds


def worker(i):
    rng = random.Random(a.seed * 1000 + i)
    buf = bytearray(a.size)
    mine = []
    while True:
        now = time.time()
        if now >= stop:
            break
        if a.duty < 1.0 and (now % 1.0) >= a.duty:
            time.sleep(0.002)
            continue
        f = rng.randrange(len(fds))
        off = rng.randrange(spans[f]) * a.size
        t0 = time.time()
        n = os.preadv(fds[f], [buf], off)
        mine.append((t0, time.time(), n, i, off, f))
    log.extend(mine)


threads = [threading.Thread(target=worker, args=(i,)) for i in range(a.threads)]
t_start = time.time()
for t in threads:
    t.start()
for t in threads:
    t.join()
log.sort()
with open(a.out, "w") as f:
    for r in log:
        f.write("%.6f %.6f %d %d %d %d\n" % r)
sec = {}
for r in log:
    sec.setdefault(int(r[1] - t_start), []).append(r)
for s in sorted(sec):
    lat = sorted((r[1] - r[0]) * 1e3 for r in sec[s])
    print(f"{s:4d} s  {len(lat):5d} calls  median {median(lat):6.2f} ms  p90 {lat[int(.9 * len(lat))]:6.2f} ms  {sum(r[2] for r in sec[s]) / 1e9:5.2f} GB/s")
