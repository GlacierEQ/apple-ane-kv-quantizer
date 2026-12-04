#!/usr/bin/env python3
"""Executable real-tensor KV-cache quantization & attention fidelity benchmark CLI.

Measures real bit-packed INT4/INT8 and Hybrid Attention-Sink KV-cache buffers
against exact full-precision scaled dot-product attention on synthetic sequences
containing realistic attention-sink outliers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from apple_ane_kv_quantizer.tensor_quant import (  # noqa: E402
    HybridKVCache,
    measure_fidelity,
    scaled_dot_product_attention,
)


def _generate_synthetic_kv_sequence(
    seq_len: int,
    head_dim: int,
    seed: int,
    sink_tokens: int,
) -> tuple[list[float], list[list[float]], list[list[float]]]:
    rng = random.Random(seed)
    query = [rng.gauss(0.0, 1.0) for _ in range(head_dim)]
    keys: list[list[float]] = []
    values: list[list[float]] = []
    for pos in range(seq_len):
        # First sink_tokens mimic heavy-tailed attention-sink activations observed in LLMs.
        scale = 6.0 if pos < sink_tokens else 1.0
        k = [rng.gauss(0.0, scale) for _ in range(head_dim)]
        v = [rng.gauss(0.0, 1.0) for _ in range(head_dim)]
        keys.append(k)
        values.append(v)
    return query, keys, values


def run_benchmark(
    *,
    seq_len: int = 256,
    head_dim: int = 128,
    group_size: int = 32,
    sink_tokens: int = 4,
    hot_window: int = 16,
    seed: int = 42,
) -> dict:
    query, keys, values = _generate_synthetic_kv_sequence(
        seq_len=seq_len, head_dim=head_dim, seed=seed, sink_tokens=sink_tokens
    )
    ref_t0 = time.perf_counter()
    ref_out = scaled_dot_product_attention(query, keys, values)
    ref_ms = round((time.perf_counter() - ref_t0) * 1000.0, 3)

    configs = [
        ("uniform_int8", {"cold_bits": 8, "sink_tokens": 0, "hot_window": 0}),
        ("uniform_int4", {"cold_bits": 4, "sink_tokens": 0, "hot_window": 0}),
        (
            "hybrid_sink_hot_int4",
            {"cold_bits": 4, "sink_tokens": sink_tokens, "hot_window": hot_window},
        ),
    ]

    results = {}
    for label, kw in configs:
        t0 = time.perf_counter()
        cache = HybridKVCache(head_dim=head_dim, group_size=group_size, **kw)
        for k, v in zip(keys, values, strict=True):
            cache.append(k, v)
        pack_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        attn_out = cache.attend(query)
        attend_ms = (time.perf_counter() - t1) * 1000.0

        fidelity = measure_fidelity(ref_out, attn_out)
        mem = cache.memory_stats()
        results[label] = {
            "memory": mem,
            "attention_fidelity": {
                "cosine_similarity": round(fidelity.cosine_similarity, 6),
                "snr_db": round(fidelity.snr_db, 3),
                "mse": round(fidelity.mse, 8),
                "max_abs_error": round(fidelity.max_abs_error, 6),
            },
            "timing": {
                "pack_ms": round(pack_ms, 3),
                "attend_ms": round(attend_ms, 3),
                "pack_tokens_per_sec": round(seq_len / max(pack_ms / 1000.0, 1e-9), 1),
            },
        }

    payload = {
        "schema": "glaciereq.kv-tensor-benchmark.v1",
        "evidence_state": "REAL_CPU_TENSOR_QUANTIZATION_NOT_ANE_HARDWARE",
        "parameters": {
            "seq_len": seq_len,
            "head_dim": head_dim,
            "group_size": group_size,
            "sink_tokens": sink_tokens,
            "hot_window": hot_window,
            "seed": seed,
        },
        "reference_attention_ms": ref_ms,
        "strategies": results,
    }
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark real bit-packed INT4/INT8 and Hybrid KV-cache quantization."
    )
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--group-size", type=int, default=32)
    parser.add_argument("--sink-tokens", type=int, default=4)
    parser.add_argument("--hot-window", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--metric-only",
        action="store_true",
        help="Print only hybrid_sink_hot_int4 pack_ms for mechanical optimize loops.",
    )
    args = parser.parse_args(argv)

    report = run_benchmark(
        seq_len=args.seq_len,
        head_dim=args.head_dim,
        group_size=args.group_size,
        sink_tokens=args.sink_tokens,
        hot_window=args.hot_window,
        seed=args.seed,
    )
    if args.metric_only:
        print(report["strategies"]["hybrid_sink_hot_int4"]["timing"]["pack_ms"])
        return 0

    rendered = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
        digest = hashlib.sha256(rendered.encode("utf-8")).hexdigest()
        print(json.dumps({"output": str(args.output), "sha256": digest}))
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
