#!/usr/bin/env python3
"""Replay the slot rules of `RollingKVState.rebind` over the logged runs:  python slot_replay.py [repeat.jsonl]

No model. For each run it takes the order in which requests arrived and ended (client side) and the logged
`kept + arriving` of every rebind, applies the rules of `rebind` (compact when the time capacity changes, when the
rows do not fit, when fewer than a third of the row capacity is used, or when the occupied slots form more than four
runs and `_q8_keep_holes_ok` says no; arrivals fill free slots from the lowest; a compaction keeps slot order and
appends arrivals), and checks every rebind against the log: row capacity after it, whether the guard was asked and
what it answered, and whether anything was copied. It prints, per exchange, the number of runs the occupied slots
form once its four rows have left.
"""
import json
import sys
from pathlib import Path


def n_runs(slots):
    s = sorted(slots)
    return (1 + sum(b != a + 1 for a, b in zip(s, s[1:]))) if s else 0


def replay(r):
    keep = bool(r["keep_holes"])
    arrivals = sorted(r["requests"], key=lambda q: (q["arrival_s"], q["request"]))
    departures = sorted(r["requests"], key=lambda q: (q["end_s"], q["request"]))
    slot, capacity, time_cap = {}, 0, 0           # request -> physical slot
    rows, log, checks = [], [], []
    for b in r["rebinds"]:
        if b["time_capacity"][0] != time_cap and slot:            # the time capacity grew between rebinds (`pos`):
            order = sorted(slot, key=slot.get)                    # every row is copied into an arena of exactly the live rows
            slot, capacity = {q: i for i, q in enumerate(order)}, len(order)
        leave = len(slot) - b["kept"]
        gone = [q["request"] for q in departures if q["request"] in slot][:leave]
        kept = [q for q in sorted(slot, key=slot.get) if q not in gone]
        new = [q["request"] for q in arrivals if q["request"] not in slot and q["request"] not in rows][:b["arriving"]]
        rows += new
        count = len(kept) + len(new)
        compact = b["time_capacity"][0] != b["time_capacity"][1] or count > capacity or count * 3 < capacity
        assigned, asked, runs = {q: slot[q] for q in kept}, [], None
        if not compact:
            free = iter(j for j in range(capacity) if j not in set(assigned.values()))
            assigned.update((q, next(free)) for q in new)
            runs = n_runs(assigned.values())
            if runs > 4:
                asked = [keep and not new and capacity > len(kept) and len(kept) * 4 >= capacity * 3]
                compact = not asked[0]
        if compact:
            assigned = {q: i for i, q in enumerate(kept + new)}
            capacity = count
        checks.append(capacity == b["row_capacity"][1] and asked == b["guard"] and (b["copied_bytes"] > 0) == (compact and bool(kept)))
        log.append(dict(kept=len(kept), arriving=len(new), runs=runs if runs is not None else n_runs(slot[q] for q in kept),
                        compact=compact, asked=asked, holes=sorted(set(range(b["row_capacity"][0])) - {slot[q] for q in kept}) if not new else None))
        slot, time_cap = assigned, b["time_capacity"][1]
    return log, checks


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("repeat.jsonl")
    runs = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    print("Runs of occupied slots after the four rows of an exchange have left (free slots), then what `rebind` did.\n")
    for i, r in enumerate(runs, 1):
        log, checks = replay(r)
        print(f"run {i}, DEEPINFER_Q8_KEEP_HOLES={'1' if r['keep_holes'] else 'unset'}: "
              f"{sum(checks)} of {len(checks)} rebinds match the log (row capacity, guard, copied or not)")
        exchange, arrived = 0, True
        for b in log[2:]:
            if b["arriving"]:
                arrived = True
                continue
            if b["kept"] % 4:                                     # one row of the first exchange leaves a step early
                continue
            if arrived or exchange > r["exchanges"]:
                exchange, arrived = exchange + 1, False
                name = f"exchange {exchange}" if exchange <= r["exchanges"] else f"drain to {b['kept']}"
                did = "compacted" if b["compact"] else ("guard yes, holes kept" if b["asked"] else "no compaction, guard not asked")
                print(f"  {name:12s} {b['runs']} run{'s' if b['runs'] > 1 else ''}, free slots {b['holes']}: {did}")
        print()
