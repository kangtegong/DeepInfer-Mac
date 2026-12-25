"""Regime 2 of scripts/bench_keepwarm_vs_slack.py with more cycles. The upstream function is called unchanged.

    python kw_long.py <repo> <out.json> <cycles>
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

root, out, cycles = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
sys.argv = sys.argv[:1]  # the upstream modules read sys.argv at import
spec = importlib.util.spec_from_file_location("bench_keepwarm_vs_slack", root / "scripts" / "bench_keepwarm_vs_slack.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)

start = time.perf_counter()
result = bench.run_sustained_fanless_stage_regime(cycles=cycles)
out.write_text(json.dumps({"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "cycles": cycles,
                           "elapsed_s": round(time.perf_counter() - start, 2),
                           "regime2_sustained_stage": result}, indent=2) + "\n")
print(f"saved {out.name} ({time.perf_counter() - start:.0f} s)", flush=True)
