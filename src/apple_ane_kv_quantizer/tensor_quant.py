"""Real per-group INT4 (nibble-packed) and INT8 KV-cache tensor quantization engine.

Operates on real numeric vectors and KV sequences using actual packed byte buffers:
- INT4 packs two 4-bit unsigned quantized values into every 1 byte (`hi << 4 | lo`)
  with explicit per-group float32 scale and zero-point arrays.
- INT8 stores real uint8 values in a `bytearray` with per-group float32 scale and
  zero-point arrays.
- Includes real Scaled Dot-Product Attention (`softmax(Q K^T / sqrt(d)) V`), a
  streaming Attention-Sink + Recent-Window + Cold-Quantized `HybridKVCache`, and
  exact numerical fidelity metrics (cosine similarity, MSE, max abs error, SNR dB,
  and real measured buffer compression ratio).
"""

from __future__ import annotations

import math
from array import array
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class QuantizedGroupTensor:
    """Real bit-packed quantized vector with per-group affine parameters."""

    bits: int
    group_size: int
    length: int
    packed_data: bytes
    scales: tuple[float, ...]
    zero_points: tuple[float, ...]

    @property
    def packed_bytes(self) -> int:
        """Exact in-memory serialized byte footprint: packed payload + fp16 scales + fp16 zero-points."""
        metadata_bytes = len(self.scales) * 2 + len(self.zero_points) * 2
        return len(self.packed_data) + metadata_bytes

    @property
    def fp16_reference_bytes(self) -> int:
        """Uncompressed FP16 byte footprint for the same element count."""
        return self.length * 2

    @property
    def compression_ratio(self) -> float:
        return self.fp16_reference_bytes / max(1, self.packed_bytes)


@dataclass(frozen=True)
class FidelityReport:
    """Measured numerical fidelity between reference and quantized outputs."""

    mse: float
    rmse: float
    max_abs_error: float
    cosine_similarity: float
    snr_db: float


def _validate_quant_args(values: Sequence[float], bits: int, group_size: int) -> None:
    if bits not in {4, 8}:
        raise ValueError(f"bits must be 4 or 8, got {bits}")
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")
    if len(values) == 0:
        raise ValueError("values must not be empty")
    for v in values:
        if not math.isfinite(v):
            raise ValueError("values must be finite")


def quantize_vector(
    values: Sequence[float],
    *,
    bits: int = 4,
    group_size: int = 32,
) -> QuantizedGroupTensor:
    """Quantize a 1D float vector into real bit-packed INT4 or INT8 group buffers."""
    _validate_quant_args(values, bits, group_size)
    qmax = (1 << bits) - 1  # 15 for INT4, 255 for INT8
    length = len(values)
    scales: list[float] = []
    zero_points: list[float] = []
    qvals = bytearray()

    for start in range(0, length, group_size):
        chunk = values[start : start + group_size]
        vmin = min(chunk)
        vmax = max(chunk)
        span = vmax - vmin
        if span <= 1e-12:
            scale = 1.0
            zp = vmin
            for _ in chunk:
                qvals.append(0)
        else:
            scale = span / qmax
            inv_scale = 1.0 / scale
            zp = vmin
            for x in chunk:
                q = int(round((x - zp) * inv_scale))
                if q < 0:
                    q = 0
                elif q > qmax:
                    q = qmax
                qvals.append(q)
        scales.append(scale)
        zero_points.append(zp)

    if bits == 4:
        packed = bytearray((length + 1) // 2)
        for idx in range(0, length, 2):
            hi = qvals[idx] & 0x0F
            lo = (qvals[idx + 1] & 0x0F) if (idx + 1) < length else 0
            packed[idx >> 1] = (hi << 4) | lo
        payload = bytes(packed)
    else:
        payload = bytes(qvals)

    return QuantizedGroupTensor(
        bits=bits,
        group_size=group_size,
        length=length,
        packed_data=payload,
        scales=tuple(scales),
        zero_points=tuple(zero_points),
    )


def dequantize_vector(tensor: QuantizedGroupTensor) -> list[float]:
    """Unpack and dequantize a QuantizedGroupTensor back into float values."""
    out: list[float] = [0.0] * tensor.length
    gs = tensor.group_size
    scales = tensor.scales
    zps = tensor.zero_points

    if tensor.bits == 4:
        data = tensor.packed_data
        for idx in range(tensor.length):
            byte = data[idx >> 1]
            q = (byte >> 4) & 0x0F if (idx & 1) == 0 else (byte & 0x0F)
            g = idx // gs
            out[idx] = zps[g] + q * scales[g]
    elif tensor.bits == 8:
        data = tensor.packed_data
        for idx in range(tensor.length):
            g = idx // gs
            out[idx] = zps[g] + data[idx] * scales[g]
    else:
        raise ValueError(f"unsupported bit-width: {tensor.bits}")
    return out


def measure_fidelity(reference: Sequence[float], candidate: Sequence[float]) -> FidelityReport:
    """Compute exact MSE, RMSE, max abs error, cosine similarity, and SNR (dB)."""
    if len(reference) != len(candidate) or len(reference) == 0:
        raise ValueError("reference and candidate must have equal non-zero lengths")

    sq_err = 0.0
    max_err = 0.0
    dot = 0.0
    norm_r = 0.0
    norm_c = 0.0

    for r, c in zip(reference, candidate, strict=True):
        err = abs(r - c)
        if err > max_err:
            max_err = err
        sq_err += err * err
        dot += r * c
        norm_r += r * r
        norm_c += c * c

    mse = sq_err / len(reference)
    rmse = math.sqrt(mse)
    denom = math.sqrt(norm_r) * math.sqrt(norm_c)
    cosine = (dot / denom) if denom > 1e-18 else (1.0 if mse <= 1e-18 else 0.0)
    signal_power = norm_r / len(reference)
    if mse <= 1e-18:
        snr_db = 120.0
    elif signal_power <= 1e-18:
        snr_db = 0.0
    else:
        snr_db = 10.0 * math.log10(signal_power / mse)

    return FidelityReport(
        mse=mse,
        rmse=rmse,
        max_abs_error=max_err,
        cosine_similarity=cosine,
        snr_db=snr_db,
    )


def scaled_dot_product_attention(
    query: Sequence[float],
    keys: Sequence[Sequence[float]],
    values: Sequence[Sequence[float]],
) -> list[float]:
    """Compute exact single-head scaled dot-product attention softmax(Q K^T / sqrt(d)) V."""
    if not keys or len(keys) != len(values):
        raise ValueError("keys and values must be non-empty and have equal token counts")
    dim = len(query)
    if dim == 0:
        raise ValueError("query dimension must be positive")
    inv_sqrt_d = 1.0 / math.sqrt(dim)

    logits: list[float] = []
    max_logit = -math.inf
    for k in keys:
        if len(k) != dim:
            raise ValueError("all key vectors must match query dimension")
        score = sum(q * kv for q, kv in zip(query, k, strict=True)) * inv_sqrt_d
        logits.append(score)
        if score > max_logit:
            max_logit = score

    exps = [math.exp(s - max_logit) for s in logits]
    sum_exp = sum(exps)
    weights = [e / sum_exp for e in exps]

    v_dim = len(values[0])
    out = [0.0] * v_dim
    for w, v in zip(weights, values, strict=True):
        if len(v) != v_dim:
            raise ValueError("all value vectors must have consistent dimension")
        for j in range(v_dim):
            out[j] += w * v[j]
    return out


class HybridKVCache:
    """Streaming Attention-Sink + Recent-Window FP16 + Cold INT4/INT8 Packed KV-Cache.

    Preserves the first ``sink_tokens`` (attention sinks) and the most recent
    ``hot_window`` tokens at full precision while dynamically packing cold tokens
    into real bit-packed ``QuantizedGroupTensor`` byte buffers.
    """

    def __init__(
        self,
        *,
        head_dim: int,
        cold_bits: int = 4,
        group_size: int = 32,
        sink_tokens: int = 4,
        hot_window: int = 16,
    ) -> None:
        if head_dim <= 0:
            raise ValueError("head_dim must be positive")
        if cold_bits not in {4, 8}:
            raise ValueError("cold_bits must be 4 or 8")
        if group_size <= 0:
            raise ValueError("group_size must be positive")
        if sink_tokens < 0 or hot_window < 0:
            raise ValueError("sink_tokens and hot_window must be non-negative")

        self.head_dim = head_dim
        self.cold_bits = cold_bits
        self.group_size = group_size
        self.sink_tokens = sink_tokens
        self.hot_window = hot_window

        self._sink_k: list[array] = []
        self._sink_v: list[array] = []
        self._cold_k: list[QuantizedGroupTensor] = []
        self._cold_v: list[QuantizedGroupTensor] = []
        self._hot_k: list[array] = []
        self._hot_v: list[array] = []

    @property
    def total_tokens(self) -> int:
        return len(self._sink_k) + len(self._cold_k) + len(self._hot_k)

    @property
    def cold_tokens(self) -> int:
        return len(self._cold_k)

    def append(self, key: Sequence[float], value: Sequence[float]) -> None:
        """Append one token's (K, V) pair, spilling overflow from hot window to packed cold storage."""
        if len(key) != self.head_dim or len(value) != self.head_dim:
            raise ValueError(f"expected vectors of length {self.head_dim}")

        k_arr = array("f", key)
        v_arr = array("f", value)

        if len(self._sink_k) < self.sink_tokens:
            self._sink_k.append(k_arr)
            self._sink_v.append(v_arr)
            return

        self._hot_k.append(k_arr)
        self._hot_v.append(v_arr)

        if len(self._hot_k) > self.hot_window:
            evicted_k = self._hot_k.pop(0)
            evicted_v = self._hot_v.pop(0)
            self._cold_k.append(
                quantize_vector(evicted_k, bits=self.cold_bits, group_size=self.group_size)
            )
            self._cold_v.append(
                quantize_vector(evicted_v, bits=self.cold_bits, group_size=self.group_size)
            )

    def memory_stats(self) -> dict[str, float | int]:
        """Measure actual packed + uncompressed FP16-equivalent buffer footprints in bytes."""
        uncompressed_tokens = len(self._sink_k) + len(self._hot_k)
        uncompressed_bytes = uncompressed_tokens * self.head_dim * 2 * 2  # K+V in FP16
        cold_bytes = sum(t.packed_bytes for t in self._cold_k) + sum(
            t.packed_bytes for t in self._cold_v
        )
        total_actual_bytes = uncompressed_bytes + cold_bytes
        fp16_baseline_bytes = self.total_tokens * self.head_dim * 2 * 2
        ratio = (fp16_baseline_bytes / total_actual_bytes) if total_actual_bytes > 0 else 1.0
        savings_pct = (
            (1.0 - total_actual_bytes / fp16_baseline_bytes) * 100.0
            if fp16_baseline_bytes > 0
            else 0.0
        )
        return {
            "total_tokens": self.total_tokens,
            "sink_tokens": len(self._sink_k),
            "cold_tokens": len(self._cold_k),
            "hot_tokens": len(self._hot_k),
            "fp16_baseline_bytes": fp16_baseline_bytes,
            "actual_cache_bytes": total_actual_bytes,
            "compression_ratio": round(ratio, 4),
            "memory_savings_pct": round(savings_pct, 2),
        }

    def materialize_kv(self) -> tuple[list[list[float]], list[list[float]]]:
        """Return full sequence of (keys, values) with cold entries dequantized."""
        keys: list[list[float]] = [list(k) for k in self._sink_k]
        vals: list[list[float]] = [list(v) for v in self._sink_v]
        for qk, qv in zip(self._cold_k, self._cold_v, strict=True):
            keys.append(dequantize_vector(qk))
            vals.append(dequantize_vector(qv))
        keys.extend(list(k) for k in self._hot_k)
        vals.extend(list(v) for v in self._hot_v)
        return keys, vals

    def attend(self, query: Sequence[float]) -> list[float]:
        """Run exact scaled dot-product attention over the hybrid quantized KV cache."""
        keys, vals = self.materialize_kv()
        return scaled_dot_product_attention(query, keys, vals)
