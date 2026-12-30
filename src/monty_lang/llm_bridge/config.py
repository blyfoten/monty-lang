"""Configuration models for the pluggable LLM & embedding bridge."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from monty_lang.llm_bridge.local_encoder import word_sdr_digest

BackendName = Literal[
    "vertex", "gemini", "openai_compat", "mock", "local", "local_sdr", "local_onnx"
]

#: In-process text encoders. They embed for real but have no text generator at all.
LOCAL_BACKENDS: frozenset[str] = frozenset({"local", "local_sdr", "local_onnx"})

#: Backends that never open a network connection and never consult an LLM.
OFFLINE_BACKENDS: frozenset[str] = LOCAL_BACKENDS | {"mock"}

LOCAL_SDR_MODEL_NAME = "word_sdr_semantic_folding"


def default_word_sdr_path() -> Path:
    """Where ``monty-lang fit-encoder`` keeps the fitted Word-SDR model."""
    cache = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(cache) / "monty-lang" / "word_sdr.npz"


def _discover_word_sdr_model() -> str | None:
    chosen = os.environ.get("MONTY_WORD_SDR_MODEL")
    if chosen is not None:
        return None if chosen.strip().lower() in ("", "none") else chosen
    default = default_word_sdr_path()
    return str(default) if default.is_file() else None


def is_local_backend(backend: str) -> bool:
    """True for the in-process encoder backends (``local``, ``local_sdr``, ``local_onnx``)."""
    return backend in LOCAL_BACKENDS


def is_offline_backend(backend: str) -> bool:
    """True when ``backend`` runs with zero network access and zero LLM calls."""
    return backend in OFFLINE_BACKENDS


def load_dotenv_if_present(start_dir: Path | None = None) -> None:
    """Load key=value pairs from a local ``.env`` file without overriding real env vars."""
    candidates: list[Path] = []
    base = (start_dir or Path.cwd()).resolve()
    candidates.extend([base / ".env", *[(p / ".env") for p in base.parents[:3]]])
    # Also check package repo root when invoked from another working directory
    repo_root = Path(__file__).resolve().parents[3]
    if (repo_root / ".env") not in candidates:
        candidates.append(repo_root / ".env")

    for env_path in candidates:
        if not env_path.is_file():
            continue
        try:
            for raw_line in env_path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                if line.startswith("export "):
                    line = line[7:].strip()
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip().strip('"').strip("'")
                if key:
                    os.environ.setdefault(key, val)
        except OSError:
            pass
        break


def default_gcp_project() -> str:
    """Resolve the default GCP project ID from ``.env`` / environment variables."""
    load_dotenv_if_present()
    return os.environ.get("GOOGLE_CLOUD_PROJECT") or os.environ.get("GCP_PROJECT", "")


load_dotenv_if_present()


# Single source of truth for the default Tutor / Chat LLM model name (override via MONTY_CHAT_MODEL).
DEFAULT_CHAT_MODEL: str = "gemini-3.1-flash-lite"


def default_chat_model() -> str:
    """Return the configured default Tutor/Chat model name."""
    return os.environ.get("MONTY_CHAT_MODEL", DEFAULT_CHAT_MODEL)


class LLMBridgeConfig(BaseModel):
    """Configures which LLM & embedding backend Monty talks to.

    Supported backends:
      - ``vertex``: Google Cloud Vertex AI via ``google-genai`` (ADC / service account).
        Works immediately on GCP CPU VMs with zero GPU quota required.
      - ``gemini``: Gemini Developer API via ``google-genai`` (``GEMINI_API_KEY``).
      - ``openai_compat``: Any OpenAI-compatible server (drop-in for local vLLM / SGLang
        once GPU quotas are approved, e.g. ``http://localhost:8000/v1``).
      - ``mock``: Deterministic offline backend for fast unit tests and CI.
      - ``local`` (alias ``local_sdr``, normalized to ``local``): in-process Word-SDR
        Semantic Folding encoder. Embedding-only, zero network access. Loads the model written
        by ``monty-lang fit-encoder`` from ``word_sdr_model`` / ``MONTY_WORD_SDR_MODEL``.
      - ``local_onnx``: in-process ONNX Runtime embedding model read from
        ``local_onnx_model`` / ``MONTY_LOCAL_ONNX_MODEL``. Embedding-only.
    """

    backend: BackendName = Field(
        default_factory=lambda: os.environ.get("MONTY_LLM_BACKEND", "vertex"),  # type: ignore[arg-type]
    )

    # Vertex AI / Gemini settings (read automatically from .env / GOOGLE_CLOUD_PROJECT)
    project: str = Field(default_factory=default_gcp_project)
    location: str = Field(
        default_factory=lambda: os.environ.get("GOOGLE_CLOUD_LOCATION", "global"),
    )
    api_key: str | None = Field(
        default_factory=lambda: os.environ.get("GEMINI_API_KEY")
        or os.environ.get("OPENAI_API_KEY"),
    )

    # OpenAI-compatible / vLLM settings
    base_url: str = Field(
        default_factory=lambda: os.environ.get(
            "MONTY_LLM_BASE_URL", "http://localhost:8000/v1"
        ),
    )
    embedding_base_url: str | None = Field(
        default_factory=lambda: os.environ.get("MONTY_EMBEDDING_BASE_URL"),
    )

    # Model identifiers
    chat_model: str = Field(
        default_factory=default_chat_model,
    )
    embedding_model: str = Field(
        default_factory=lambda: os.environ.get(
            "MONTY_EMBEDDING_MODEL", "gemini-embedding-2"
        ),
    )
    embedding_dim: int = 64

    # Fitted Word-SDR model (``local`` backend only). ``None`` means spelling-only, no semantics.
    word_sdr_model: str | None = Field(default_factory=_discover_word_sdr_model)

    # Local ONNX encoder settings (``local_onnx`` backend only)
    local_onnx_model: str | None = Field(
        default_factory=lambda: os.environ.get("MONTY_LOCAL_ONNX_MODEL"),
    )
    local_onnx_tokenizer: str | None = Field(
        default_factory=lambda: os.environ.get("MONTY_LOCAL_ONNX_TOKENIZER"),
    )
    # Opt-in: silently swapping encoders would change the embedding space under a saved brain.
    local_onnx_fallback: bool = Field(
        default_factory=lambda: os.environ.get("MONTY_LOCAL_ONNX_FALLBACK", "").lower()
        in {"1", "true", "yes"},
    )

    # Generation defaults
    temperature: float = 0.2
    max_output_tokens: int = 512
    seed: int = 42

    @model_validator(mode="after")
    def _fill_env_defaults(self) -> LLMBridgeConfig:
        if not self.project.strip():
            self.project = default_gcp_project()
        if self.backend == "local_sdr":
            self.backend = "local"
        # Below ~128 dims, random-projection noise rivals the encoder's real similarities.
        if self.is_local and "embedding_dim" not in self.model_fields_set:
            self.embedding_dim = 256
        # Report the encoder that really runs, not the cloud default model name.
        if self.backend == "local":
            self.embedding_model = LOCAL_SDR_MODEL_NAME
            if self.word_sdr_model:
                # Differently fitted encoders are different vector spaces, so name the fit.
                digest = word_sdr_digest(self.word_sdr_model)
                self.embedding_model += f"+{digest}"
        elif self.backend == "local_onnx":
            stem = Path(self.local_onnx_model).stem if self.local_onnx_model else "unconfigured"
            self.embedding_model = f"onnx:{stem}"
        return self

    @property
    def is_local(self) -> bool:
        """True when embeddings come from an in-process encoder (embedding-only backend)."""
        return is_local_backend(self.backend)

    @property
    def is_offline(self) -> bool:
        """True when this backend makes no network calls and no LLM calls."""
        return is_offline_backend(self.backend)
