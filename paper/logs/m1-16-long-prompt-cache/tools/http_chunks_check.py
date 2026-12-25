"""Does a lone prompt sent over HTTP to a streamed (non-resident) Qwen app get prefilled in 256-token chunks
at both KV precisions? Uses the synthetic model of tests/test_qwen_online.py, so it needs no weights.

    python -m pytest -q -s paper/logs/m1-16-long-prompt-cache/tools/http_chunks_check.py
"""
import asyncio
import importlib.util
import sys
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
spec = importlib.util.spec_from_file_location("upstream_online", ROOT / "tests" / "test_qwen_online.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
tokenized_slab, create_qwen_app, qwen = mod.tokenized_slab, mod.create_qwen_app, mod.qwen


@pytest.mark.parametrize("kv_bits", [16, 8])
def test_lone_prompt_over_http(tokenized_slab, monkeypatch, kv_bits):
    chunks, stage = [], qwen.prefill_stage_batch

    def record(model, h, lengths, **kwargs):
        chunks.append(list(lengths))
        return stage(model, h, lengths, **kwargs)

    monkeypatch.setattr(qwen, "prefill_stage_batch", record)
    app = create_qwen_app(tokenized_slab, 262144 / 2**30, kv_bits=kv_bits)

    async def run():
        async with app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.post("/v1/chat/completions", json={
                "messages": [dict(role="user", content="29 " * 300)], "max_tokens": 3})
            response.raise_for_status()
            return response.json()["choices"][0], (await client.get("/stats")).json()

    choice, stats = asyncio.run(run())
    print(f"\nkv_bits={kv_bits} resident={stats['resident']} prefill chunks={chunks} reply={choice['message']['content']!r}")
    assert not stats["resident"]
    assert chunks == [[256], [49]]
