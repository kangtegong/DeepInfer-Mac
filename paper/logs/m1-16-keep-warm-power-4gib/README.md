# M1 16 GiB: whole-board power at a 4 GiB expert cache with `DEEPINFER_KEEP_WARM` unset, `1` and `spin`

MacBook Pro 13" (MacBookPro17,1), Apple M1 (4P+4E, 8-core GPU), 16 GiB, internal 1 TB SSD, macOS 15.6.1, MLX 0.33.0.
The code is the branch of PR #33 (`e7f636a`, on `cfabcb3`). AC power, lid open with display sleep off, launched over ssh,
2026-12-25 21:11 to 22:16. This chassis has a fan.

The method, the scripts and the file layout are those of
[`m1-16gb-keep-warm-power-e7f636a`](../m1-16gb-keep-warm-power-e7f636a/), which ran the same protocol at 9 GiB.
The only change is `cache 4`. Pass 1 runs off, read, spin; pass 2 runs spin, read, off.

## Result

| arm | decode tok/s | board W | J per token |
|---|---:|---:|---:|
| unset | 7.19 | 11.55 | 1.70 |
| `1` (reads) | 7.61 (+6%) | 13.44 (+16%) | 1.88 (+11%) |
| `spin` | 7.58 (+5%) | 14.82 (+28%) | 2.08 (+22%) |

At 4 GiB the option buys 6% of decode speed for 11% more energy per token. At 9 GiB it bought 69% for 7%
(the other bundle). The compute thread already runs at 2.5 to 2.6 GHz here with the option unset, against
1.3 GHz at 9 GiB, so there is little clock left to recover. `tables.md` has every arm, the one-minute power
readings and the checks.

## What is not controlled

- Whole-board power includes the display and everything else macOS was doing. `spotlightknowledged` used about one
  core through the first two arms of pass 1. `mediaanalysisd` used 1.3 to 1.8 cores through the last arm of pass 1
  and all of pass 2. `background.tsv` and the last table of `tables.md` give both per arm. The two `off` arms, one
  beside each daemon, agree within 1% in tok/s and 3% in watts.
- A macOS permission dialog was on this Mac's screen from about 22:04, in the last two minutes of the pass 2 `read`
  arm, until it was dismissed. A command of mine that asked which app was frontmost caused it. That arm's
  one-minute readings are 14.6, 14.6, 13.1 and 13.6 W, and its tok/s equals pass 1's within 0.3%.
- Swap in use fell by 24 MB during the pass 2 `read` arm and did not grow in any arm.
- One machine, one request shape (256 tokens, expert cache kept across requests). The PMU figure is a one-minute
  mean, so power during the first token and during decode is not separated. Fan speed is not recorded.
- `p1.log` and `p2.log` name the busiest process at each step only when it is one of the two daemons above;
  anything else is written as `other`.
