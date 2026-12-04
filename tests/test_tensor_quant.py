"""Tests for real bit-packed INT4/INT8 KV-cache quantization and HybridKVCache."""

from __future__ import annotations

import math
import random
import unittest

from apple_ane_kv_quantizer import (
    HybridKVCache,
    KVCacheConfig,
    QuantizationPlanner,
    dequantize_vector,
    measure_fidelity,
    quantize_vector,
    scaled_dot_product_attention,
)


class TestRealTensorQuantization(unittest.TestCase):
    def test_int4_packs_two_nibbles_per_byte_with_real_compression(self) -> None:
        rng = random.Random(7)
        vec = [rng.gauss(0.0, 1.0) for _ in range(128)]
        q = quantize_vector(vec, bits=4, group_size=32)
        self.assertEqual(len(q.packed_data), 64)  # 128 values -> 64 packed bytes
        self.assertEqual(len(q.scales), 4)
        self.assertEqual(len(q.zero_points), 4)
        self.assertGreater(q.compression_ratio, 3.0)

        restored = dequantize_vector(q)
        fidelity = measure_fidelity(vec, restored)
        self.assertGreater(fidelity.cosine_similarity, 0.99)
        self.assertGreater(fidelity.snr_db, 18.0)

    def test_int8_roundtrip_achieves_high_snr(self) -> None:
        rng = random.Random(11)
        vec = [rng.gauss(0.0, 2.0) for _ in range(128)]
        q = quantize_vector(vec, bits=8, group_size=32)
        self.assertEqual(len(q.packed_data), 128)
        restored = dequantize_vector(q)
        fidelity = measure_fidelity(vec, restored)
        self.assertGreater(fidelity.cosine_similarity, 0.9999)
        self.assertGreater(fidelity.snr_db, 40.0)

    def test_odd_length_int4_roundtrip_and_constant_vector(self) -> None:
        vec = [1.5, 1.5, 1.5, 1.5, 1.5]
        q = quantize_vector(vec, bits=4, group_size=4)
        self.assertEqual(len(q.packed_data), 3)  # ceil(5 / 2)
        restored = dequantize_vector(q)
        self.assertEqual(restored, vec)

    def test_fail_closed_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            quantize_vector([], bits=4)
        with self.assertRaises(ValueError):
            quantize_vector([1.0, math.nan], bits=4)
        with self.assertRaises(ValueError):
            quantize_vector([1.0, 2.0], bits=3)

    def test_hybrid_cache_attention_fidelity_and_memory_savings(self) -> None:
        rng = random.Random(42)
        head_dim = 64
        seq_len = 96
        sink_tokens = 4
        query = [rng.gauss(0.0, 1.0) for _ in range(head_dim)]
        keys = [
            [rng.gauss(0.0, 6.0 if i < sink_tokens else 1.0) for _ in range(head_dim)]
            for i in range(seq_len)
        ]
        vals = [[rng.gauss(0.0, 1.0) for _ in range(head_dim)] for _ in range(seq_len)]

        ref = scaled_dot_product_attention(query, keys, vals)

        hybrid = HybridKVCache(
            head_dim=head_dim,
            cold_bits=4,
            group_size=32,
            sink_tokens=sink_tokens,
            hot_window=12,
        )
        uniform4 = HybridKVCache(
            head_dim=head_dim,
            cold_bits=4,
            group_size=32,
            sink_tokens=0,
            hot_window=0,
        )
        for k, v in zip(keys, vals, strict=True):
            hybrid.append(k, v)
            uniform4.append(k, v)

        h_out = hybrid.attend(query)
        u_out = uniform4.attend(query)

        h_fid = measure_fidelity(ref, h_out)
        u_fid = measure_fidelity(ref, u_out)
        h_mem = hybrid.memory_stats()

        self.assertEqual(h_mem["total_tokens"], seq_len)
        self.assertEqual(h_mem["sink_tokens"], sink_tokens)
        self.assertEqual(h_mem["hot_tokens"], 12)
        self.assertEqual(h_mem["cold_tokens"], seq_len - sink_tokens - 12)
        self.assertGreater(h_mem["memory_savings_pct"], 50.0)
        self.assertGreater(h_fid.cosine_similarity, 0.995)
        self.assertGreaterEqual(h_fid.cosine_similarity, u_fid.cosine_similarity)

    def test_quantization_planner_does_not_truncate_int4_to_zero(self) -> None:
        """Regression test for int(0.5) == 0 truncation bug in QuantizationPlanner.plan."""
        cfg = KVCacheConfig(num_layers=80, num_heads=64, head_dim=128, max_seq_len=32768)
        # int4 requires 2 * 80 * 64 * 128 * 0.5 * 32768 bytes = 20 GiB; 8 GiB must return None!
        self.assertIsNone(QuantizationPlanner.plan(cfg, target_gb=8.0))
        self.assertEqual(QuantizationPlanner.plan(cfg, target_gb=21.0), "int4")
        self.assertEqual(QuantizationPlanner.plan(cfg, target_gb=41.0), "int8")
        self.assertEqual(QuantizationPlanner.plan(cfg, target_gb=81.0), "fp16")


if __name__ == "__main__":
    unittest.main()
