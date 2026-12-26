"""Tables of the DeepSeek-V4.1-Flash decode runs: python tables.py > tables.md (reads the *.jsonl and *.soc.jsonl.gz here)."""
import gzip
import json
from pathlib import Path

HERE = Path(__file__).parent
IDLE = ("OFF", "IDLE", "DOWN")
# chain -> Mac, layers, tokens decoded per pass, cache GiB
CHAINS = {
    "m1a": ("M1", "0–2", 16, 8), "m1b": ("M1", "0–2", 64, 8), "m1c": ("M1", "0–2", 64, 4),
    "d7": ("M4", "0–9", 16, 8),
}
ARM = {"plain": "none", "tick": "`tick` of this PR", "sleep": "a second process that sleeps 20 µs at a time"}


def load_soc(tag):
    soc, hz = [], []
    for line in gzip.open(HERE / f"{tag}.soc.jsonl.gz", "rt"):
        d = json.loads(line)
        if "meta" in d:
            hz = d["dvfs_raw"]["GPU"]
        elif "GPUPH" in d:
            soc.append(d)
    return soc, hz


def window(soc, hz, t0, t1):
    g = [x for x in soc if t0 <= x["t"] <= t1]
    tot = sum(x["dt"] for x in g) or 1e-9
    res = {}
    for x in g:
        for k, v in x["GPUPH"]["res"].items():
            res[k] = res.get(k, 0) + v * x["dt"] / tot
    on = {k: v for k, v in res.items() if k not in IDLE}
    son = sum(on.values()) or 1e-9
    w = lambda key: sum(x.get(key, 0) * x["dt"] for x in g) / tot
    return dict(mhz=sum(hz[min(len(hz) - 1, int(k[1:]))] / 1e6 * v for k, v in on.items()) / son, w_gpu=w("W_GPU"), w_p=w("W_PCPU"), w_e=w("W_ECPU"),
                e_busy=sum(x["ECPU"]["active"] * x["dt"] for x in g) / tot)


def runs(tag):
    out, cur = [], None
    for line in (HERE / f"{tag}.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["kind"] == "setup":
            cur = dict(setup=r, passes=[])
            out.append(cur)
        elif r["kind"] == "pass":
            cur["passes"].append(r)
    return out


rng = lambda xs, f="{:.1f}": "–" if not xs else f.format(xs[0]) if min(xs) == max(xs) else f"{f.format(min(xs))}–{f.format(max(xs))}"
print("# DeepSeek-V4.1-Flash on the real weights: batch-1 decode with and without the helper\n")
print("Printed by `tables.py` from the files in this folder (December 27). Engine `cfabcb3`, not changed: `ds_layers.py` builds the first layers as "
      "`scripts/real_check.py` does and, for `tick`, routes the model module's `np.array` through `KeepWarm(tick=True).array` of this PR "
      "(`cpu_warm.py` here is the file of the PR). Each run decodes the first tokens of one fixed text after a 22-token prompt, several passes in a row; "
      "the first pass fills the expert cache. `m1ds.sh` ran the M1 chains (`m1a`: `TOKENS=16 PASSES=6 CACHE=8`, `m1b`: `CACHE=8`, `m1c`: defaults) and "
      "`d7.sh` the M4 chain. `ds_layers.py` is the script as of the last run of December 27; its `--keep-warm always` choice was added after these "
      "chains and is used only in #39's log.\n")

summary = {}
for tag, (mac, layers, tokens, cache) in CHAINS.items():
    if not (HERE / f"{tag}.jsonl").exists():
        continue
    soc, hz = load_soc(tag)
    print(f"## `{tag}`: {mac}, layers {layers}, {tokens} tokens per pass, {cache} GiB expert cache\n")
    print("| run | helper | speculative reads | pass | routed experts read from SSD / all | ms per token | compute thread: CPU ms per token on P cores | on E cores | GHz on P cores | GHz on E cores | "
          "waits for Metal per token | median wait, ms | GPU MHz | P cluster W | E cluster W | E cores busy | picks (sha) |")
    print("|---:|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for i, run in enumerate(runs(tag)):
        arm, _, spec = run["setup"]["arm"].partition(":")
        for r in run["passes"]:
            g = window(soc, hz, r["t_start"], r["t_end"])
            n = tokens
            read = r["experts_missed"]
            print(f"| {i} | {ARM[arm]} | {'off' if spec == 'spec0' else 'on'} | {r['index']} | {read} / {read + r['experts_hit']} | {r['ms_per_token']:.2f} | "
                  f"{1e3 * r['p_cpu_s'] / n:.2f} | {1e3 * r['e_cpu_s'] / n:.2f} | {r['p_ghz'] if r['p_ghz'] else '–'} | {r['e_ghz'] if r['e_ghz'] else '–'} | "
                  f"{r['waits_per_token']:.0f} | {r['wait_median_ms']:.2f} | {g['mhz']:.0f} | {g['w_p']:.2f} | {g['w_e']:.2f} | {g['e_busy']:.2f} | {r['picks_sha']} |")
            state = "first pass" if r["index"] == 0 else "later passes"
            summary.setdefault((tag, spec == "spec0", state, arm), []).append((i, r, g))
    print()

print("## Summary\n")
print("| Mac, layers | tokens per pass, cache | speculative reads | passes | routed experts read from SSD | helper | runs | ms per token | CPU ms per token on P / E cores | GHz on P cores | median wait for Metal, ms | GPU MHz |")
print("|---|---|---|---|---|---|---:|---|---|---|---|---|")
for (tag, spec0, state, arm), rows in summary.items():
    mac, layers, tokens, cache = CHAINS[tag]
    share = [100 * r["experts_missed"] / (r["experts_missed"] + r["experts_hit"]) for _, r, _ in rows]
    ghz = [r["p_ghz"] for _, r, _ in rows if r["p_ghz"] and r["p_cpu_s"] > r["e_cpu_s"]]
    print(f"| {mac}, {layers} | {tokens}, {cache} GiB | {'off' if spec0 else 'on'} | {state} | {rng(share, '{:.0f}')} % | {ARM[arm]} | {len({i for i, _, _ in rows})} | "
          f"{rng([r['ms_per_token'] for _, r, _ in rows])} | {rng([1e3 * r['p_cpu_s'] / tokens for _, r, _ in rows])} / {rng([1e3 * r['e_cpu_s'] / tokens for _, r, _ in rows])} | "
          f"{rng(ghz, '{:.2f}') if ghz else 'on the E cores'} | {rng([r['wait_median_ms'] for _, r, _ in rows], '{:.2f}')} | {rng([g['mhz'] for _, _, g in rows], '{:.0f}')} |")

helpers = [(f.name.split(".")[0], json.loads(line)) for f in sorted(HERE.glob("*.helpers.jsonl")) for line in f.read_text().splitlines()]
if helpers:
    print("\n## The second process (`ext_helper2.py sleep`)\n")
    print("| chain | wakes per second | share of one core | its CPU time on P / E cores, s | GHz on P cores |")
    print("|---|---:|---:|---|---:|")
    for tag, h in helpers:
        print(f"| `{tag}` | {h['loops_per_s']:,} | {100 * h['cpu_share']:.1f} % | {h['p_cpu_s']:.2f} / {h['e_cpu_s']:.2f} | {h['p_ghz']:.2f} |")
