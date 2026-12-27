"""Configuration models for the pluggable LLM & embedding bridge."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator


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


class LLMBridgeConfig(BaseModel):
    """Configures which LLM & embedding backend Monty talks to.

    Supported backends:
      - ``vertex``: Google Cloud Vertex AI via ``google-genai`` (ADC / service account).
        Works immediately on GCP CPU VMs with zero GPU quota required.
      - ``gemini``: Gemini Developer API via ``google-genai`` (``GEMINI_API_KEY``).
      - ``openai_compat``: Any OpenAI-compatible server (drop-in for local vLLM / SGLang
        once GPU quotas are approved, e.g. ``http://localhost:8000/v1``).
      - ``mock``: Deterministic offline backend for fast unit tests and CI.
    """

    backend: Literal["vertex", "gemini", "openai_compat", "mock"] = Field(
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
        default_factory=lambda: os.environ.get("MONTY_CHAT_MODEL", "gemini-helium"),
    )
    embedding_model: str = Field(
        default_factory=lambda: os.environ.get(
            "MONTY_EMBEDDING_MODEL", "gemini-embedding-2"
        ),
    )
    embedding_dim: int = 64

    # Generation defaults
    temperature: float = 0.2
    max_output_tokens: int = 512
    seed: int = 42

    @model_validator(mode="after")
    def _fill_env_defaults(self) -> LLMBridgeConfig:
        if not self.project.strip():
            self.project = default_gcp_project()
        return self
