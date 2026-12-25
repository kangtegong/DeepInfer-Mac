# M1 16 GiB: long prompts, part 2

Commit `cfabcb3`, Qwen3-30B-A3B slab, MLX 0.33.0, macOS 15.6.1, MacBook Pro M1 (MacBookPro17,1) 16 GiB, AC power.
Every row is one `tools/entry_mac_context.py` run in a fresh process: one request (three in `again-20261225/`), shared-document copy task, query 0, 64 new tokens.
`Backend.generate` sends BF16 down the direct path (whole prompt in one chunk) and Q8 through the rolling worker;
`--rolling` sends the request straight through `RollingBatch`, as the HTTP server does.

    ctx-20261224/        the rows at the 4 GiB default (also in the archive attached to the previous comment)
    ctx32-20261225/      other cache sizes, through Backend.generate
                         grid.jsonl   34,786 tokens: BF16 at 3 and 2 GiB, Q8 at 3 and 2 GiB
                         edge.jsonl   34,786 tokens: BF16 at 2.5 GiB, Q8 at 3.5 GiB
                         pred.jsonl   the four predicted configurations: 16,866 tokens at 6 and 6.5 GiB, 8,266 at 7.5 and 8.5 GiB
                         rep.jsonl    repeats at 34,786 tokens: Q8 3.5, BF16 2.5, Q8 3, BF16 3
                         base.jsonl   4 GiB baselines at 8,266 and 16,866 tokens in the same session
                         make_tables.py  every Backend.generate run, and the linear fits  -> tables.md
                         tally.py        swap and compression by prefill peak, every single-request run with the default wired limit -> tally.md
                         ctxcache.sh, ctxcache2.sh   the scripts that launched the runs
    rolling-20261225/    BF16 through the worker at 8,266 tokens: 256, 2048, 2048, 256
                         make_tables.py  the table by path and prefill chunk               -> tables.md
    rolling34-20261225/  BF16 through the worker at 34,786 tokens, 2,048-token chunks, cache 3 GiB
    again-20261225/      the 8,266-token BF16 request three times in one process (`--again 2`) at 7.5 and 4 GiB; `attempt` numbers them
    wired-20261225/      MLX wired limit off/on: one 8,266-token prefill (A-*) and short-prompt decode at 9 GiB (B-*)
                         make_tables.py -> tables.md, wired.sh launched it
                         the B runs use the keep-warm branch of #33 (`--keep-warm read` needs it); the A runs use `cfabcb3`
    tools/               entry_mac_context.py (imports entry_mac_sweep.py), entry_mac_sweep.py
                         http_chunks_check.py  a lone prompt over HTTP on the test fixture: prefilled as [256], [49] at both KV precisions

`*.log` lines carry the time, `sysctl vm.swapusage`, load average and power source around each run.
macOS's `mediaanalysisd` was running at background priority during all of these runs (about 0.9 of a core on average).
