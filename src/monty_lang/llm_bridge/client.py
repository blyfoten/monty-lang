"""Pluggable LLM & Embedding Bridge for Monty language experiments.

Supports:
  - ``vertex``: Google Cloud Vertex AI via ``google-genai`` (ADC / service account)
  - ``gemini``: Gemini Developer API via ``google-genai``
  - ``openai_compat``: Local vLLM / SGLang / Ollama OpenAI-compatible HTTP server
  - ``mock``: Deterministic offline semantic mock for fast tests and ablations
  - ``local`` / ``local_onnx``: In-process encoders; embedding-only, zero network access
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, TypeVar

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel

from monty_lang.llm_bridge.config import LLMBridgeConfig
from monty_lang.llm_bridge.local_encoder import (
    LocalEncoder,
    LocalEncoderUnavailableError,
    LocalONNXEncoder,
    WordSDRSemanticFoldingEncoder,
)

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


# About 200 MB at 256 dimensions; long-running sessions must not grow without limit.
_MAX_CACHED_EMBEDDINGS = 100_000


class LocalGenerationUnavailableError(RuntimeError):
    """Raised when text generation is requested from an embedding-only local backend."""


@dataclass
class BridgeStats:
    """Tracks API calls and latency for cost & performance profiling."""

    chat_calls: int = 0
    embed_calls: int = 0
    embedded_texts: int = 0
    total_chat_seconds: float = 0.0
    total_embed_seconds: float = 0.0
    # Remote requests issued (vertex / gemini / openai_compat); always 0 on offline backends.
    remote_calls: int = 0
    errors: list[str] = field(default_factory=list)


def _strip_json_fences(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\n?", "", cleaned)
        cleaned = re.sub(r"\n?```$", "", cleaned)
    return cleaned.strip()


def _deterministic_token_vector(token: str, dim: int, seed: int) -> npt.NDArray[np.float64]:
    digest = hashlib.blake2b(f"{seed}:{token}".encode(), digest_size=16).digest()
    tok_seed = int.from_bytes(digest[:8], "little")
    rng = np.random.default_rng(tok_seed)
    return rng.standard_normal(dim).astype(np.float64)


class LLMBridge:
    """Unified interface connecting Monty to Vertex AI, Gemini API, local vLLM, or mock."""

    def __init__(self, config: LLMBridgeConfig | None = None) -> None:
        self.config = config or LLMBridgeConfig()
        self.stats = BridgeStats()
        self._genai_client: Any = None
        self._openai_client: Any = None
        self._embed_openai_client: Any = None
        self._local_encoder: LocalEncoder | None = None
        self._embed_cache: dict[str, npt.NDArray[np.float64]] = {}

        if self.config.backend in ("vertex", "gemini"):
            self._init_genai()
        elif self.config.backend == "openai_compat":
            self._init_openai_compat()
        elif self.config.is_local:
            self._init_local_encoder()

    @property
    def is_offline(self) -> bool:
        """True when this bridge can never reach the network or an LLM."""
        return self.config.is_offline

    @property
    def local_encoder(self) -> LocalEncoder | None:
        """The in-process encoder on ``local`` / ``local_onnx`` backends, else ``None``."""
        return self._local_encoder

    def _init_local_encoder(self) -> None:
        """Load the in-process encoder up front so problems surface here, not mid-chat."""
        if self.config.backend == "local_onnx":
            onnx = LocalONNXEncoder(
                self.config.local_onnx_model,
                self.config.local_onnx_tokenizer,
                seed=self.config.seed,
            )
            try:
                onnx.ensure_ready()
            except LocalEncoderUnavailableError as exc:
                if not self.config.local_onnx_fallback:
                    raise
                logger.warning(
                    "local_onnx unavailable (%s); falling back to the Word-SDR encoder.", exc
                )
                # Become a plain ``local`` bridge so reports and saved brains name the real space.
                self.config = LLMBridgeConfig.model_validate(
                    {**self.config.model_dump(), "backend": "local"}
                )
            else:
                self._local_encoder = onnx
        if self._local_encoder is None:
            model = self.config.word_sdr_model
            self._local_encoder = (
                WordSDRSemanticFoldingEncoder.load(model)
                if model
                else WordSDRSemanticFoldingEncoder(seed=self.config.seed)
            )
        # Build the projection matrix now; otherwise the first query pays for it.
        self._local_encoder.encode(["warm up"], self.config.embedding_dim)

    def _init_genai(self) -> None:
        from google import genai

        if self.config.backend == "vertex":
            self._genai_client = genai.Client(
                enterprise=True,
                project=self.config.project,
                location=self.config.location,
            )
        else:
            self._genai_client = genai.Client(api_key=self.config.api_key)

    def _init_openai_compat(self) -> None:
        from openai import OpenAI

        api_key = self.config.api_key or "EMPTY"
        self._openai_client = OpenAI(base_url=self.config.base_url, api_key=api_key)
        embed_url = self.config.embedding_base_url or self.config.base_url
        self._embed_openai_client = OpenAI(base_url=embed_url, api_key=api_key)

    def generate_text(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        temperature: float | None = None,
    ) -> str:
        """Generate a short text response from the configured LLM backend.

        Raises :class:`LocalGenerationUnavailableError` on local backends, which have no
        generator: inventing mock text there could be mistaken for a real answer.
        """
        if self.config.is_local:
            raise LocalGenerationUnavailableError(
                f"The '{self.config.backend}' backend is embedding-only and has no LLM. "
                "Use RAW MONTY (0 LLM) mode, or pick vertex, gemini, or openai_compat "
                "for text generation."
            )
        t0 = time.perf_counter()
        temp = self.config.temperature if temperature is None else temperature

        if self.config.backend == "mock":
            out = self._mock_generate(prompt, system_instruction=system_instruction)
        elif self.config.backend in ("vertex", "gemini"):
            out = self._genai_generate(
                prompt, system_instruction=system_instruction, temperature=temp
            )
        elif self.config.backend == "openai_compat":
            out = self._openai_generate(
                prompt, system_instruction=system_instruction, temperature=temp
            )
        else:
            raise ValueError(f"Unsupported backend: {self.config.backend}")

        self.stats.chat_calls += 1
        self.stats.remote_calls += int(not self.config.is_offline)
        self.stats.total_chat_seconds += time.perf_counter() - t0
        return out.strip()

    def generate_json(
        self,
        prompt: str,
        schema_model: type[T],
        *,
        system_instruction: str | None = None,
        temperature: float | None = None,
    ) -> T:
        """Generate and validate structured JSON conforming to ``schema_model``."""
        schema_json = json.dumps(schema_model.model_json_schema(), indent=2)
        sys_prompt = (
            (system_instruction or "You are a precise linguistic environment simulator.")
            + "\nReturn ONLY valid JSON matching this JSON Schema (no markdown fences):\n"
            + schema_json
        )
        raw = self.generate_text(
            prompt, system_instruction=sys_prompt, temperature=temperature
        )
        cleaned = _strip_json_fences(raw)
        return schema_model.model_validate_json(cleaned)

    def embed(
        self,
        texts: list[str],
        *,
        dim: int | None = None,
        cache: bool = True,
    ) -> npt.NDArray[np.float64]:
        """Compute L2-normalized embeddings of shape ``(len(texts), dim)``.

        Pass ``cache=False`` for bulk work whose texts will not be embedded again.
        """
        if not texts:
            target_dim = dim or self.config.embedding_dim
            return np.zeros((0, target_dim), dtype=np.float64)

        target_dim = dim or self.config.embedding_dim
        missing_idx: list[int] = []
        missing_texts: list[str] = []
        results: list[npt.NDArray[np.float64] | None] = [None] * len(texts)

        for i, text in enumerate(texts):
            cache_key = f"{self.config.backend}:{self.config.embedding_model}:{target_dim}:{text}"
            cached = self._embed_cache.get(cache_key)
            if cached is not None:
                results[i] = cached
            else:
                missing_idx.append(i)
                missing_texts.append(text)

        if missing_texts:
            t0 = time.perf_counter()
            if self.config.backend == "mock":
                vecs = self._mock_embed(missing_texts, target_dim)
            elif self.config.backend in ("vertex", "gemini"):
                vecs = self._genai_embed(missing_texts, target_dim)
            elif self.config.backend == "openai_compat":
                vecs = self._openai_embed(missing_texts, target_dim)
            elif self._local_encoder is not None:
                vecs = self._local_encoder.encode(missing_texts, target_dim)
            else:
                raise ValueError(f"Unsupported backend: {self.config.backend}")

            self.stats.embed_calls += 1
            self.stats.remote_calls += int(not self.config.is_offline)
            self.stats.embedded_texts += len(missing_texts)
            self.stats.total_embed_seconds += time.perf_counter() - t0

            for idx, text, vec in zip(missing_idx, missing_texts, vecs, strict=True):
                norm = float(np.linalg.norm(vec))
                unit = (vec / norm) if norm > 1e-8 else vec
                cache_key = (
                    f"{self.config.backend}:{self.config.embedding_model}:{target_dim}:{text}"
                )
                if cache:
                    while len(self._embed_cache) >= _MAX_CACHED_EMBEDDINGS:
                        # Oldest first; tolerate another thread evicting the same key.
                        self._embed_cache.pop(next(iter(self._embed_cache), ""), None)
                    self._embed_cache[cache_key] = unit
                results[idx] = unit

        return np.vstack([v for v in results if v is not None]).astype(np.float64)

    def _genai_generate(
        self,
        prompt: str,
        *,
        system_instruction: str | None,
        temperature: float,
    ) -> str:
        from google.genai import types

        try:
            kwargs: dict[str, Any] = {
                "model": self.config.chat_model,
                "input": prompt,
                "store": False,
                "generation_config": {
                    "temperature": temperature,
                    "thinking_level": "minimal",
                },
            }
            if system_instruction:
                kwargs["system_instruction"] = system_instruction
            interaction = self._genai_client.interactions.create(**kwargs)
            if interaction.output_text and interaction.output_text.strip():
                return str(interaction.output_text)
        except Exception as exc:  # noqa: BLE001
            # Fallback to models.generate_content for endpoints where Interactions
            # is not enabled or does not accept the configuration.
            logger.debug("Interactions API unavailable (%s); falling back to generate_content.", exc)

        cfg = types.GenerateContentConfig(
            temperature=temperature,
            system_instruction=system_instruction,
            thinking_config=types.ThinkingConfig(
                thinking_level=types.ThinkingLevel.MINIMAL
            ),
        )
        resp = self._genai_client.models.generate_content(
            model=self.config.chat_model,
            contents=prompt,
            config=cfg,
        )
        return str(resp.text or "")

    def _genai_embed(self, texts: list[str], dim: int) -> npt.NDArray[np.float64]:
        from google.genai import types

        # Wrap each text in its own Content object so multimodal embedding models
        # (like gemini-embedding-2) return one embedding per item rather than
        # fusing a list[str] into a single multi-part embedding.
        batched_contents = [
            types.Content(parts=[types.Part.from_text(text=(t.strip() or "empty"))])
            for t in texts
        ]
        resp = self._genai_client.models.embed_content(
            model=self.config.embedding_model,
            contents=batched_contents,
            config=types.EmbedContentConfig(output_dimensionality=dim),
        )
        vectors = [np.asarray(e.values, dtype=np.float64) for e in resp.embeddings]
        return np.vstack(vectors)

    def _openai_generate(
        self,
        prompt: str,
        *,
        system_instruction: str | None,
        temperature: float,
    ) -> str:
        messages: list[dict[str, str]] = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        messages.append({"role": "user", "content": prompt})

        resp = self._openai_client.chat.completions.create(
            model=self.config.chat_model,
            messages=messages,
            temperature=temperature,
            max_tokens=self.config.max_output_tokens,
        )
        return str(resp.choices[0].message.content or "")

    def _openai_embed(self, texts: list[str], dim: int) -> npt.NDArray[np.float64]:
        resp = self._embed_openai_client.embeddings.create(
            model=self.config.embedding_model,
            input=texts,
        )
        vecs = []
        for item in resp.data:
            v = np.asarray(item.embedding, dtype=np.float64)
            if v.shape[0] > dim:
                v = v[:dim]
            elif v.shape[0] < dim:
                v = np.pad(v, (0, dim - v.shape[0]))
            vecs.append(v)
        return np.vstack(vecs)

    def _mock_embed(self, texts: list[str], dim: int) -> npt.NDArray[np.float64]:
        """Content-word + character-trigram random projection preserving lexical overlap."""
        stopwords = {
            "a", "an", "the", "is", "are", "was", "were", "be", "to", "of", "in",
            "on", "at", "by", "for", "with", "from", "that", "this", "it", "its",
            "and", "or", "as", "into", "when", "after", "once", "both", "two",
        }
        out = np.zeros((len(texts), dim), dtype=np.float64)
        for i, text in enumerate(texts):
            raw_words = re.findall(r"[a-z0-9]+", text.lower())
            words = [w for w in raw_words if w not in stopwords and len(w) > 1]
            if not words:
                words = raw_words or ["empty"]
            acc = np.zeros(dim, dtype=np.float64)
            for w in words:
                acc += 2.5 * _deterministic_token_vector(f"w:{w}", dim, self.config.seed)
                stem = w[:4]
                acc += 1.0 * _deterministic_token_vector(f"s:{stem}", dim, self.config.seed)
                for j in range(max(0, len(w) - 2)):
                    tri = w[j : j + 3]
                    acc += 0.25 * _deterministic_token_vector(
                        f"t:{tri}", dim, self.config.seed
                    )
            norm = float(np.linalg.norm(acc))
            out[i] = (acc / norm) if norm > 1e-8 else acc
        return out

    def _mock_generate(self, prompt: str, *, system_instruction: str | None) -> str:
        """Simple deterministic mock responder for offline smoke tests."""
        del system_instruction
        return f"Observed linguistic state for: {prompt[:120]}"
