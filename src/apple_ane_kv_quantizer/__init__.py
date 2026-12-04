"""Apple-Silicon KV-cache quantization, real bit-packed hybrid cache, and frontier planning."""

from .core import KVCacheConfig, QuantizationPlanner, ReasoningBudget
from .estimator import AppleANEKVQuantizer
from .tensor_quant import (
    FidelityReport,
    HybridKVCache,
    QuantizedGroupTensor,
    dequantize_vector,
    measure_fidelity,
    quantize_vector,
    scaled_dot_product_attention,
)

__version__ = "2.0.0"

__all__ = [
    "AppleANEKVQuantizer",
    "FidelityReport",
    "HybridKVCache",
    "KVCacheConfig",
    "QuantizationPlanner",
    "QuantizedGroupTensor",
    "ReasoningBudget",
    "__version__",
    "dequantize_vector",
    "measure_fidelity",
    "quantize_vector",
    "scaled_dot_product_attention",
]
