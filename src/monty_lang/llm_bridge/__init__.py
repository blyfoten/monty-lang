"""Pluggable LLM & semantic-to-reference-frame projection bridge."""

from monty_lang.llm_bridge.client import (
    BridgeStats,
    LLMBridge,
    LocalGenerationUnavailableError,
)
from monty_lang.llm_bridge.config import (
    LOCAL_BACKENDS,
    OFFLINE_BACKENDS,
    LLMBridgeConfig,
    is_local_backend,
    is_offline_backend,
)
from monty_lang.llm_bridge.local_encoder import (
    LocalEncoder,
    LocalEncoderUnavailableError,
    LocalONNXEncoder,
    WordSDRSemanticFoldingEncoder,
    benchmark_encoder,
    get_local_encoder,
)
from monty_lang.llm_bridge.projection import (
    SemanticPoint,
    SemanticReferenceFrameProjector,
    build_pose_vectors,
    compute_kwta_sdr,
)

__all__ = [
    "LOCAL_BACKENDS",
    "OFFLINE_BACKENDS",
    "BridgeStats",
    "LLMBridge",
    "LLMBridgeConfig",
    "LocalEncoder",
    "LocalEncoderUnavailableError",
    "LocalGenerationUnavailableError",
    "LocalONNXEncoder",
    "SemanticPoint",
    "SemanticReferenceFrameProjector",
    "WordSDRSemanticFoldingEncoder",
    "benchmark_encoder",
    "build_pose_vectors",
    "compute_kwta_sdr",
    "get_local_encoder",
    "is_local_backend",
    "is_offline_backend",
]
