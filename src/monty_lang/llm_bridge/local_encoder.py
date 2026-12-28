"""Pluggable 100% local offline text encoders for Monty-Lang.

Provides zero-network embedding computation so RAW MONTY (0-LLM mode) and offline
experiments can run without Vertex AI, OpenAI, or any external API calls.

Encoders included:
  - ``WordSDRSemanticFoldingEncoder``: Pure NumPy + stdlib Semantic Folding
    encoder inspired by Numenta / Cortical.io SDRs. Assigns deterministic sparse
    binary fingerprints in a large SDR space (default 2048 bits, ~1.5% active)
    to lexical features (words, stems, boundary character n-grams, word
    bigrams), folds semantic context via optional corpus co-occurrence
    (``fit``) plus a modest built-in semantic context lexicon, and projects the
    sparse SDR into any requested dense dimension via a deterministic seeded
    random projection.
  - ``LocalONNXEncoder``: Optional adapter for local ONNX Runtime embedding
    models (e.g. MiniLM / BGE / E5 exported via Optimum). Imports
    ``onnxruntime`` and ``tokenizers`` lazily so core Monty-Lang stays free of
    heavy runtime dependencies.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import time
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

__all__ = [
    "LocalEncoder",
    "LocalEncoderUnavailableError",
    "LocalONNXEncoder",
    "WordSDRSemanticFoldingEncoder",
    "benchmark_encoder",
    "get_local_encoder",
]


class LocalEncoderUnavailableError(RuntimeError):
    """Raised when an optional local encoder backend or model file is unavailable."""


@runtime_checkable
class LocalEncoder(Protocol):
    """Minimal protocol for pluggable offline local text encoders."""

    name: str

    def encode(self, texts: list[str], dim: int) -> npt.NDArray[np.float64]:
        """Encode ``texts`` into an L2-normalized ``float64`` array of shape ``(len(texts), dim)``.

        Empty or punctuation-only texts may return a zero vector row, and must
        never produce ``NaN`` or ``Inf`` values. Implementations must be
        deterministic across Python processes.
        """
        ...


# ---------------------------------------------------------------------------
# Deterministic cross-process hashing utilities (never uses Python's hash())
# ---------------------------------------------------------------------------


def _blake2b_seed_int(key: str) -> int:
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=16).digest()
    return int.from_bytes(digest[:8], "little")


def _feature_sdr_indices(
    feature: str,
    sdr_size: int,
    active_bits: int,
    seed: int,
) -> npt.NDArray[np.intp]:
    """Deterministically map a feature string to ``active_bits`` unique SDR indices.

    Uses ``hashlib.blake2b`` exclusively so fingerprints are identical across
    processes, Python runs, and platforms.
    """
    selected: dict[int, None] = {}  # insertion-ordered set
    counter = 0
    dtype = np.dtype("<u2") if sdr_size <= 65535 else np.dtype("<u4")
    prefix = f"{seed}:{feature}".encode()

    while len(selected) < active_bits:
        payload = prefix if counter == 0 else prefix + f":{counter}".encode()
        digest = hashlib.blake2b(payload, digest_size=64).digest()
        selected.update(dict.fromkeys((np.frombuffer(digest, dtype=dtype) % sdr_size).tolist()))
        counter += 1

    return np.asarray(list(selected)[:active_bits], dtype=np.intp)


def _seeded_projection_matrix(
    input_dim: int,
    output_dim: int,
    seed: int,
    tag: str,
) -> npt.NDArray[np.float64]:
    """Build a deterministic Johnson-Lindenstrauss Gaussian projection matrix."""
    rng_seed = _blake2b_seed_int(f"{tag}:{seed}:{input_dim}:{output_dim}")
    rng = np.random.default_rng(rng_seed)
    scale = 1.0 / math.sqrt(float(output_dim))
    return (rng.standard_normal((input_dim, output_dim)) * scale).astype(np.float64)


def _l2_normalize_rows(mat: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """L2-normalize each row of ``mat``, preserving zero rows without NaN."""
    if mat.size == 0:
        return mat.astype(np.float64, copy=False)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    normalized = np.where(norms > 1e-12, mat / safe_norms, 0.0)
    return normalized.astype(np.float64, copy=False)


# ---------------------------------------------------------------------------
# Tokenization, light morphological stemming, and modest semantic context table
# ---------------------------------------------------------------------------

_CAMEL_RE = re.compile(r"([a-z0-9])([A-Z])")
_TOKEN_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)
# "doesn't" -> "doesnt" (a negation word); "motor's" -> "motor"
_NT_CONTRACTION_RE = re.compile(r"n['\u2019]t\b", flags=re.IGNORECASE)
_CLITIC_RE = re.compile(r"(?<=\w)['\u2019](?:s|re|ve|ll|d|m)\b", flags=re.IGNORECASE)
_ASCII_ALPHA_RE = re.compile(r"^[a-z]+$")

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "to", "of", "in", "on", "at", "by", "for", "with", "from", "that",
        "this", "these", "those", "it", "its", "and", "or", "as", "into",
        "onto", "upon", "about", "than", "then", "so", "if", "when", "while",
        "after", "before", "once", "both", "each", "every", "some", "any",
        "such", "very", "too", "just", "also", "can", "could", "may", "might",
        "will", "would", "shall", "should", "do", "does", "did", "have", "has",
        "had", "their", "there", "here", "where", "which", "who", "whom",
        "whose", "what", "how", "we", "they", "he", "she", "you", "i", "us",
        "them", "his", "her", "our", "your", "my",
    }
)

_NEGATION_WORDS: frozenset[str] = frozenset(
    {
        "not", "no", "never", "none", "neither", "nor", "without", "zero",
        "cannot", "cant", "dont", "doesnt", "didnt", "wont", "wouldnt",
        "isnt", "arent", "wasnt", "werent", "havent", "hasnt", "hadnt",
        "couldnt", "shouldnt", "mustnt", "neednt", "aint",
    }
)

_IRREGULAR_LEMMAS: dict[str, str] = {
    "rose": "rise",
    "risen": "rise",
    "fell": "fall",
    "fallen": "fall",
    "grew": "grow",
    "grown": "grow",
    "shrank": "shrink",
    "shrunk": "shrink",
    "sank": "sink",
    "sunk": "sink",
    "led": "lead",
    "drove": "drive",
    "driven": "drive",
    "ran": "run",
    "spun": "spin",
    "blew": "blow",
    "blown": "blow",
    "froze": "freeze",
    "frozen": "freeze",
    "broke": "break",
    "broken": "break",
    "built": "build",
    "held": "hold",
    "kept": "keep",
    "made": "make",
    "took": "take",
    "taken": "take",
    "gave": "give",
    "given": "give",
    "went": "go",
    "gone": "go",
    "came": "come",
    "began": "begin",
    "begun": "begin",
    "drew": "draw",
    "drawn": "draw",
    "flew": "fly",
    "flown": "fly",
    "swollen": "swell",
    "lit": "light",
    "hotter": "hot",
    "hottest": "hot",
    "colder": "cold",
    "coldest": "cold",
    "faster": "fast",
    "fastest": "fast",
    "slower": "slow",
    "slowest": "slow",
    "bigger": "big",
    "biggest": "big",
    "larger": "large",
    "largest": "large",
    "smaller": "small",
    "smallest": "small",
    "higher": "high",
    "highest": "high",
    "lower": "low",
    "lowest": "low",
    "stronger": "strong",
    "strongest": "strong",
    "weaker": "weak",
    "weakest": "weak",
    "warmer": "warm",
    "warmest": "warm",
    "cooler": "cool",
    "coolest": "cool",
    "quicker": "quick",
    "quickest": "quick",
    "greater": "great",
    "greatest": "great",
    "lesser": "less",
    "better": "good",
    "best": "good",
    "worse": "bad",
    "worst": "bad",
}

_DOUBLE_CONSONANTS_DEDUP = frozenset({"b", "d", "g", "m", "n", "p", "r", "t"})


def _light_stem(word: str) -> str:
    """Light, deterministic English suffix stripper with irregular lemma lookup."""
    w = _IRREGULAR_LEMMAS.get(word, word)
    if len(w) <= 3 or not _ASCII_ALPHA_RE.match(w):
        return w

    # 1. Plural / 3rd-person singular -s / -es / -ies
    if w.endswith("ies") and len(w) > 4:
        w = w[:-3] + "y"
    elif w.endswith(("sses", "xes", "zes", "ches", "shes")) and len(w) > 4:
        w = w[:-2]
    elif w.endswith("s") and not w.endswith(("ss", "us", "is")) and len(w) > 3:
        w = w[:-1]

    # 2. Derivational & inflectional suffixes
    if w.endswith("ily") and len(w) > 5:
        w = w[:-3] + "y"
    elif w.endswith("ly") and len(w) > 4:
        w = w[:-2]

    if w.endswith("ied") and len(w) > 4:
        w = w[:-3] + "y"
    elif w.endswith("ing") and len(w) > 5:
        base = w[:-3]
        if len(base) >= 3 and base[-1] == base[-2] and base[-1] in _DOUBLE_CONSONANTS_DEDUP:
            base = base[:-1]
        w = base
    elif w.endswith("ed") and len(w) > 4:
        base = w[:-2]
        if len(base) >= 3 and base[-1] == base[-2] and base[-1] in _DOUBLE_CONSONANTS_DEDUP:
            base = base[:-1]
        w = base

    # 3. Nominalization / adjectival suffixes (-tion/-sion -> strip -ion; -ment, -ness, etc.)
    if w.endswith(("tion", "sion")) and len(w) > 5:
        w = w[:-3]
    elif w.endswith(("ment", "ness", "able", "ible")) and len(w) > 6:
        w = w[:-4]
    elif w.endswith(("ity", "ive", "ous", "ful", "est")) and len(w) > 5:
        w = w[:-3]
    elif w.endswith(("iz", "is")) and len(w) > 5:
        w = w[:-2]
    elif w.endswith("er") and len(w) > 5:
        base = w[:-2]
        if len(base) >= 3 and base[-1] == base[-2] and base[-1] in _DOUBLE_CONSONANTS_DEDUP:
            base = base[:-1]
        w = base

    # 4. Trailing silent -e normalization (so rotate/rotating/rotation -> rotat)
    if w.endswith("e") and len(w) > 3 and not w.endswith(("ee", "oe", "ye")):
        w = w[:-1]

    return w


# Modest general + Monty-Lang domain semantic context groups.
# Each group acts as a shared semantic context SDR folded into its member stems,
# analogous to Cortical.io's shared semantic context tiles.
_BUILTIN_SEMANTIC_CONTEXTS: dict[str, tuple[str, ...]] = {
    "upward_change": (
        "increase", "rise", "grow", "climb", "surge", "elevate", "escalate",
        "boost", "expand", "amplify", "heighten", "raise", "gain", "swell",
        "upward", "spike", "ascend", "accelerate", "strengthen",
    ),
    "downward_change": (
        "decrease", "drop", "fall", "decline", "reduce", "shrink", "lower",
        "dim", "dip", "plunge", "contract", "weaken", "suppress", "dampen",
        "diminish", "sink", "downward", "descend", "decelerate", "fade",
    ),
    "causality": (
        "cause", "trigger", "produce", "induce", "drive", "lead", "generate",
        "create", "yield", "result", "provoke", "initiate", "effect",
        "outcome", "consequence", "reason", "origin", "because", "therefore",
    ),
    "thermal_heat": (
        "temperature", "heat", "thermal", "warm", "hot", "boil", "scald",
        "steam", "melt", "burn", "furnace", "flame", "degree", "thermos",
        "piping", "fever", "simmer", "bake",
    ),
    "thermal_cold": (
        "cold", "cool", "chill", "freeze", "ice", "frost", "arctic", "glacial",
        "frigid", "quench", "chilly", "winter", "snow", "subzero",
    ),
    "rotation_spin": (
        "rotate", "spin", "turn", "revolve", "whirl", "turbine", "auger",
        "vane", "rotor", "shaft", "axle", "wheel", "gear", "spiral", "screw",
        "torque", "rpm",
    ),
    "speed_fast": (
        "fast", "quick", "rapid", "swift", "brisk", "speed", "velocity",
        "rate", "pace", "haste", "hurry", "instant", "immediately", "sudden",
        "sharp", "steep",
    ),
    "speed_slow": (
        "slow", "sluggish", "gradual", "steady", "crawl", "delay", "lag",
        "gentle", "calm", "idle", "pause",
    ),
    "size_large": (
        "big", "large", "huge", "vast", "massive", "great", "heavy", "broad",
        "wide", "major", "high", "strong", "intense", "deep", "thick", "dense",
        "tall", "enormous", "giant",
    ),
    "size_small": (
        "small", "tiny", "little", "minor", "slight", "narrow", "light", "low",
        "weak", "mild", "faint", "thin", "shallow", "short", "sparse", "mini",
    ),
    "pressure_force": (
        "pressure", "force", "stress", "tension", "compress", "squeeze",
        "push", "thrust", "hydraulic", "pneumatic", "pulse", "load", "strain",
        "pump", "suction", "vacuum",
    ),
    "fluid_flow": (
        "flow", "stream", "fluid", "liquid", "water", "broth", "soup", "tea",
        "beverage", "drink", "current", "conduit", "pipe", "channel", "drain",
        "tank", "vessel", "bowl", "basin", "reservoir", "pour", "flood",
        "tidal", "marine", "ocean", "sea", "salinity", "salt",
    ),
    "air_weather": (
        "wind", "air", "gust", "gale", "breeze", "mist", "fog", "vapor", "gas",
        "atmosphere", "weather", "coastal", "storm", "squall", "rain",
        "moisture", "humidity", "damp",
    ),
    "acoustic_sound": (
        "sound", "hum", "tone", "acoustic", "horn", "foghorn", "beacon",
        "chime", "echo", "resonate", "noise", "loud", "bass", "whistle",
        "alarm", "warning", "hear", "audio",
    ),
    "silence_quiet": (
        "silent", "quiet", "mute", "hush", "still", "inaudible", "whisper",
    ),
    "light_optics": (
        "light", "glow", "lumen", "bright", "shine", "beam", "lens", "mirror",
        "optic", "laser", "visible", "lamp", "lighthouse", "solar", "flash",
        "radiant", "illuminate",
    ),
    "dark_obscure": (
        "dark", "shadow", "obscure", "invisible", "blind", "murky", "cloudy",
    ),
    "biology_ecology": (
        "plant", "moss", "kelp", "bloom", "blossom", "orchard", "fruit",
        "apple", "pear", "cherry", "tree", "bee", "beehive", "hive", "honey",
        "pollinate", "crop", "harvest", "farm", "soil", "biofilm", "colony",
        "insect", "growth", "cultivate", "marine", "greenhouse",
    ),
    "mechanical_parts": (
        "part", "component", "wall", "chamber", "valve", "gate", "handle",
        "grip", "blade", "coil", "sensor", "switch", "frame", "housing",
        "baffle", "intake", "spout", "jacket", "lining", "reed", "motor",
        "engine", "machine", "device", "instrument",
    ),
    "materials": (
        "metal", "brass", "bronze", "steel", "copper", "iron", "ceramic",
        "clay", "earthenware", "glass", "wood", "cedar", "stone", "rock",
        "sand", "plastic", "silicon", "fiber", "electric", "battery",
    ),
    "containment_block": (
        "block", "stop", "halt", "shut", "close", "seal", "trap", "hold",
        "contain", "isolate", "quarantine", "prevent", "inhibit", "barrier",
        "shield", "lock", "clamp", "ban",
    ),
    "opening_transfer": (
        "open", "release", "vent", "discharge", "emit", "allow", "enable",
        "pass", "transfer", "transmit", "deliver", "send", "move", "carry",
        "conduct", "absorb",
    ),
    "finance_exchange": (
        "pact", "treaty", "contract", "agreement", "loan", "credit", "debt",
        "bond", "mortgage", "share", "cooperative", "mutual", "trade", "swap",
        "exchange", "payment", "fee", "cash", "money", "capital", "interest",
        "principal", "borrow", "lend", "investor", "insurer", "escrow",
        "collateral", "asset", "property", "price", "tariff", "split", "divide",
    ),
    "navigation_motion": (
        "travel", "steer", "navigate", "ship", "boat", "trawler", "reef",
        "cliff", "path", "route", "trajectory", "offshore", "harbor", "port",
        "chase", "pursue", "run", "walk", "fly", "climb",
    ),
    "cognition_language": (
        "concept", "idea", "schema", "memory", "knowledge", "learn", "infer",
        "reason", "predict", "question", "answer", "explain", "define",
        "contrast", "contradict", "rumor", "verify", "proof", "model",
        "language", "word", "sentence", "meaning", "semantic",
    ),
    "spatial_upper": (
        "top", "rooftop", "upper", "above", "over", "peak", "summit", "overhead",
    ),
    "spatial_lower": (
        "bottom", "lower", "seabed", "under", "beneath", "underground", "floor",
        "base", "below",
    ),
    "time_duration": (
        "time", "second", "minute", "hour", "day", "month", "year", "season",
        "spring", "autumn", "summer", "winter", "early", "late", "brief",
        "periodic", "schedule", "continuous", "long", "short",
    ),
}

# Bipolar semantic axes linking antonymous concept groups so opposites repel
# rather than accidentally collapsing under shared context words.
_CONCEPT_POLARITY: dict[str, tuple[str, float]] = {
    "upward_change": ("change_dir", 1.0),
    "downward_change": ("change_dir", -1.0),
    "thermal_heat": ("thermal_dir", 1.0),
    "thermal_cold": ("thermal_dir", -1.0),
    "speed_fast": ("speed_dir", 1.0),
    "speed_slow": ("speed_dir", -1.0),
    "size_large": ("size_dir", 1.0),
    "size_small": ("size_dir", -1.0),
    "acoustic_sound": ("sound_dir", 1.0),
    "silence_quiet": ("sound_dir", -1.0),
    "light_optics": ("light_dir", 1.0),
    "dark_obscure": ("light_dir", -1.0),
    "opening_transfer": ("gate_dir", 1.0),
    "containment_block": ("gate_dir", -1.0),
    "spatial_upper": ("vertical_dir", 1.0),
    "spatial_lower": ("vertical_dir", -1.0),
}


def _build_stem_to_concepts() -> dict[str, tuple[str, ...]]:
    mapping: dict[str, list[str]] = defaultdict(list)
    for concept_name, words in _BUILTIN_SEMANTIC_CONTEXTS.items():
        for word in words:
            stem = _light_stem(word)
            if concept_name not in mapping[stem]:
                mapping[stem].append(concept_name)
            if concept_name not in mapping[word]:
                mapping[word].append(concept_name)
    return {k: tuple(v) for k, v in mapping.items()}


_STEM_TO_CONCEPTS: dict[str, tuple[str, ...]] = _build_stem_to_concepts()


def _tokenize(text: str, max_tokens: int) -> list[str]:
    """Normalize unicode, split snake_case/camelCase/punctuation, return lowercased tokens."""
    if not text:
        return []
    norm = unicodedata.normalize("NFKC", text)
    # Cap raw scan length gently for extreme inputs while keeping max_tokens headroom
    if len(norm) > max_tokens * 24:
        norm = norm[: max_tokens * 24]
    norm = _NT_CONTRACTION_RE.sub("nt", norm)
    norm = _CLITIC_RE.sub("", norm)
    norm = _CAMEL_RE.sub(r"\1 \2", norm)
    tokens = _TOKEN_RE.findall(norm.lower())
    if len(tokens) > max_tokens:
        tokens = tokens[:max_tokens]
    return tokens


def _char_ngrams(word: str, min_n: int, max_n: int) -> list[str]:
    padded = f"<{word}>"
    length = len(padded)
    grams: list[str] = []
    for n in range(min_n, max_n + 1):
        if length < n:
            continue
        for i in range(length - n + 1):
            grams.append(padded[i : i + n])
    return grams


# ---------------------------------------------------------------------------
# WordSDRSemanticFoldingEncoder
# ---------------------------------------------------------------------------


class WordSDRSemanticFoldingEncoder:
    """Biologically inspired Semantic Folding SDR encoder (pure NumPy + stdlib).

    How it works:
      1. **Sparse SDR Space**: Every lexical feature (word, stem, boundary
         character 3–5-grams, word bigrams) and every semantic context group is
         mapped deterministically (via ``hashlib.blake2b``) to ``active_bits``
         active bit positions inside a large sparse binary space of width
         ``sdr_size`` (default 2048 bits, ~1.56% sparsity).
      2. **Semantic Folding**:
         - Built-in general/domain semantic context groups fold shared context
           bits into synonyms and paraphrases (e.g. ``temperature``/``heat``,
           ``increase``/``rise``, ``decrease``/``drop``).
         - Calling :meth:`fit` on a corpus folds sliding-window co-occurrence
           contexts for every observed stem and sparsifies via k-WTA, so new
           domain words used in similar contexts acquire overlapping SDRs.
      3. **Dense Projection**: Projects the real-valued, sublinear-TF /
         IDF-weighted sparse SDR to any requested dense ``dim`` via a
         deterministic seeded Gaussian random projection (column-centered, which
         cancels chance bit collisions between unrelated texts), then L2-normalizes.
         Per-token sparse SDRs are cached, and each text is projected only once, so
         even a query made of never-seen words stays within a few milliseconds.
    """

    name: str = "word_sdr_semantic_folding"

    def __init__(
        self,
        *,
        sdr_size: int = 2048,
        active_bits: int = 32,
        seed: int = 42,
        ngram_range: tuple[int, int] = (3, 5),
        use_bigrams: bool = True,
        use_builtin_semantics: bool = True,
        window_size: int = 4,
        folded_active_bits: int = 48,
        max_tokens: int = 2048,
        max_cache_entries: int = 10_000,
        corpus: Sequence[str] | None = None,
    ) -> None:
        if sdr_size < 64:
            raise ValueError(f"sdr_size must be >= 64, got {sdr_size}")
        if not (1 <= active_bits < sdr_size):
            raise ValueError(
                f"active_bits must satisfy 1 <= active_bits < sdr_size, "
                f"got active_bits={active_bits}, sdr_size={sdr_size}"
            )
        if ngram_range[0] < 1 or ngram_range[1] < ngram_range[0]:
            raise ValueError(f"Invalid ngram_range: {ngram_range}")

        self.sdr_size = sdr_size
        self.active_bits = active_bits
        self.seed = seed
        self.ngram_range = ngram_range
        self.use_bigrams = use_bigrams
        self.use_builtin_semantics = use_builtin_semantics
        self.window_size = window_size
        self.folded_active_bits = min(folded_active_bits, sdr_size - 1)
        self.max_tokens = max_tokens
        self.max_cache_entries = max_cache_entries

        # Corpus-fitted semantic folding state
        self._folded_sdrs: dict[str, npt.NDArray[np.intp]] = {}
        self._idf: dict[str, float] = {}
        self._default_oov_idf: float = 1.0
        self._num_fitted_docs: int = 0

        # Lazy caches
        self._feature_idx_cache: dict[str, npt.NDArray[np.intp]] = {}
        self._proj_cache: dict[int, npt.NDArray[np.float64]] = {}
        self._token_sdr_cache: dict[
            tuple[str, bool], tuple[npt.NDArray[np.uint32], npt.NDArray[np.float64]]
        ] = {}

        if corpus:
            self.fit(corpus)

    # -- Corpus co-occurrence semantic folding --

    def fit(self, corpus: Sequence[str]) -> WordSDRSemanticFoldingEncoder:
        """Fit context co-occurrence SDR fingerprints and IDF weights from a corpus.

        For each content stem observed in ``corpus``, accumulates the sparse
        fingerprints of neighboring stems within ``+/- window_size`` tokens
        (distance- and IDF-weighted), then applies k-Winner-Take-All (k-WTA)
        sparsification to obtain a binary folded SDR of ``folded_active_bits``
        active positions. Words appearing in similar contexts acquire
        overlapping SDRs.
        """
        doc_stems: list[list[str]] = []
        df: Counter[str] = Counter()

        for text in corpus:
            tokens = _tokenize(text, self.max_tokens)
            stems = [
                _light_stem(t)
                for t in tokens
                if t not in _STOPWORDS and t not in _NEGATION_WORDS and len(t) > 1
            ]
            if not stems:
                continue
            doc_stems.append(stems)
            for s in set(stems):
                df[s] += 1

        n_docs = len(doc_stems)
        self._num_fitted_docs = n_docs
        if n_docs == 0:
            self._folded_sdrs.clear()
            self._idf.clear()
            self._default_oov_idf = 1.0
            self._token_sdr_cache.clear()
            return self

        self._idf = {
            stem: math.log((1.0 + n_docs) / (1.0 + count)) + 1.0
            for stem, count in df.items()
        }
        self._default_oov_idf = min(math.log(1.0 + n_docs) + 1.0, 3.5)

        # Accumulate weighted co-occurrence context vectors in SDR space
        accum: dict[str, npt.NDArray[np.float64]] = {}
        ctx_indices: dict[str, npt.NDArray[np.intp]] = {}

        for stem in df:
            ctx_indices[stem] = self._get_feature_indices(f"cctx:{stem}")

        win = max(1, self.window_size)
        for stems in doc_stems:
            n_tok = len(stems)
            if n_tok < 2:
                continue
            for i, target in enumerate(stems):
                acc = accum.get(target)
                if acc is None:
                    acc = np.zeros(self.sdr_size, dtype=np.float64)
                    accum[target] = acc
                left = max(0, i - win)
                right = min(n_tok, i + win + 1)
                for j in range(left, right):
                    if j == i:
                        continue
                    neighbor = stems[j]
                    if neighbor == target:
                        continue
                    dist_w = 1.0 / float(abs(i - j))
                    weight = dist_w * self._idf.get(neighbor, 1.0)
                    acc[ctx_indices[neighbor]] += weight

        # k-WTA sparsification -> compact binary folded SDR indices per stem
        k = self.folded_active_bits
        folded: dict[str, npt.NDArray[np.intp]] = {}
        for stem, acc in accum.items():
            nnz = int(np.count_nonzero(acc > 0.0))
            if nnz == 0:
                continue
            k_eff = min(k, nnz)
            # Deterministic tie-breaking via tiny stable index ramp
            scores = acc + np.arange(self.sdr_size, dtype=np.float64) * 1e-12
            top_idx = np.argpartition(scores, -k_eff)[-k_eff:]
            folded[stem] = np.sort(top_idx).astype(np.intp)

        self._folded_sdrs = folded
        self._token_sdr_cache.clear()
        return self

    # -- Core SDR & projection helpers --

    def _get_feature_indices(self, feature: str) -> npt.NDArray[np.intp]:
        idx = self._feature_idx_cache.get(feature)
        if idx is None:
            if len(self._feature_idx_cache) >= self.max_cache_entries * 2:
                self._feature_idx_cache.clear()
            idx = _feature_sdr_indices(
                feature, self.sdr_size, self.active_bits, self.seed
            )
            self._feature_idx_cache[feature] = idx
        return idx

    def _get_projection(self, dim: int) -> npt.NDArray[np.float64]:
        proj = self._proj_cache.get(dim)
        if proj is None:
            proj = _seeded_projection_matrix(
                self.sdr_size, dim, self.seed, tag="sdr_proj"
            )
            # Centering the projection equals mean-centering every SDR. Fingerprints are
            # non-negative, so chance bit collisions otherwise give long unrelated texts a
            # cosine of ~0.5.
            proj -= proj.mean(axis=0, keepdims=True)
            self._proj_cache[dim] = proj
        return proj

    def _token_sdr_terms(
        self, word: str, negated: bool
    ) -> list[tuple[npt.NDArray[np.intp], float]]:
        """Return ``(sdr_bit_indices, scalar_weight)`` components for one word token."""
        stem = _light_stem(word)
        inv_sqrt_k = 1.0 / math.sqrt(float(self.active_bits))
        neg_scale = 0.25 if negated else 1.0

        terms: list[tuple[npt.NDArray[np.intp], float]] = [
            (self._get_feature_indices(f"w:{word}"), 1.0 * neg_scale * inv_sqrt_k),
            (self._get_feature_indices(f"s:{stem}"), 1.45 * neg_scale * inv_sqrt_k),
        ]

        if negated:
            terms.append(
                (self._get_feature_indices(f"neg:{stem}"), 2.0 * inv_sqrt_k)
            )

        # Boundary character n-grams for morphological & typo robustness
        ngrams = _char_ngrams(word, self.ngram_range[0], self.ngram_range[1])
        if ngrams:
            ng_weight = (0.95 * neg_scale * inv_sqrt_k) / math.sqrt(float(len(ngrams)))
            for ng in ngrams:
                terms.append((self._get_feature_indices(f"g:{ng}"), ng_weight))

        # Built-in semantic context folding + bipolar opposition axes
        if self.use_builtin_semantics:
            concepts = _STEM_TO_CONCEPTS.get(stem) or _STEM_TO_CONCEPTS.get(word)
            if concepts:
                ctx_prefix = "neg_ctx" if negated else "ctx"
                ctx_weight = (2.6 * inv_sqrt_k) / math.sqrt(float(len(concepts)))
                seen_axes: set[str] = set()
                for concept in concepts:
                    terms.append(
                        (
                            self._get_feature_indices(f"{ctx_prefix}:{concept}"),
                            ctx_weight,
                        )
                    )
                    pol = _CONCEPT_POLARITY.get(concept)
                    if pol is not None:
                        axis, sign = pol
                        if axis not in seen_axes:
                            seen_axes.add(axis)
                            signed = -sign if negated else sign
                            terms.append(
                                (
                                    self._get_feature_indices(f"pol:{axis}"),
                                    1.4 * signed * inv_sqrt_k,
                                )
                            )

        # Corpus co-occurrence folded SDR (from fit())
        folded_idx = self._folded_sdrs.get(stem)
        if folded_idx is not None and folded_idx.size > 0:
            inv_sqrt_f = 1.0 / math.sqrt(float(folded_idx.size))
            terms.append((folded_idx, 2.5 * neg_scale * inv_sqrt_f))

        return terms

    def _get_token_sdr(
        self, word: str, negated: bool
    ) -> tuple[npt.NDArray[np.uint32], npt.NDArray[np.float64]]:
        """Return the token's cached sparse SDR as ``(bit_indices, weights)``."""
        key = (word, negated)
        cached = self._token_sdr_cache.get(key)
        if cached is not None:
            return cached

        terms = self._token_sdr_terms(word, negated)
        dense = np.bincount(
            np.concatenate([idx for idx, _ in terms]),
            weights=np.repeat([w for _, w in terms], [idx.size for idx, _ in terms]),
            minlength=self.sdr_size,
        )
        bits = np.flatnonzero(dense).astype(np.uint32)
        if len(self._token_sdr_cache) >= self.max_cache_entries:
            self._token_sdr_cache.clear()
        result = (bits, dense[bits])
        self._token_sdr_cache[key] = result
        return result

    def _extract_content_sequence(self, text: str) -> list[tuple[str, bool]]:
        """Extract ``(token, is_negated)`` content pairs from ``text``."""
        raw_tokens = _tokenize(text, self.max_tokens)
        if not raw_tokens:
            return []

        content: list[tuple[str, bool]] = []
        neg_remaining = 0
        for tok in raw_tokens:
            if tok in _NEGATION_WORDS:
                neg_remaining = 2
                continue
            if tok in _STOPWORDS:
                continue
            is_neg = neg_remaining > 0
            if neg_remaining > 0:
                neg_remaining -= 1
            content.append((tok, is_neg))

        # Fallback if the text consisted solely of stopwords / negation words
        if not content:
            return [(tok, False) for tok in raw_tokens]
        return content

    def _stem_idf(self, stem: str) -> float:
        if not self._idf:
            return 1.0
        return self._idf.get(stem, self._default_oov_idf)

    # -- Public encoding API --

    def encode_sdr(
        self, text: str, *, binarize_k: int | None = None
    ) -> npt.NDArray[np.float64]:
        """Compute the underlying ``(sdr_size,)`` sparse SDR for a single text.

        By default returns the real-valued TF/IDF-weighted sparse SDR (whose
        linear projection equals the unnormalized dense embedding). Pass
        ``binarize_k`` to apply k-Winner-Take-All binarization to top-``k`` bits.
        """
        sdr = np.zeros(self.sdr_size, dtype=np.float64)
        content = self._extract_content_sequence(text)
        if not content:
            return sdr

        counts: Counter[tuple[str, bool]] = Counter(content)
        for (word, negated), count in counts.items():
            tf = 1.0 + math.log(float(count))
            idf = self._stem_idf(_light_stem(word))
            scale = tf * idf
            bits, weights = self._get_token_sdr(word, negated)
            sdr[bits] += scale * weights

        if self.use_bigrams and len(content) >= 2:
            inv_sqrt_k = 1.0 / math.sqrt(float(self.active_bits))
            labeled = [
                (f"not_{_light_stem(w)}" if neg else _light_stem(w))
                for w, neg in content
            ]
            bi_counts: Counter[str] = Counter(
                f"{labeled[i]}_{labeled[i + 1]}" for i in range(len(labeled) - 1)
            )
            for bg, count in bi_counts.items():
                tf = 1.0 + math.log(float(count))
                idx = self._get_feature_indices(f"bi:{bg}")
                sdr[idx] += tf * 0.65 * inv_sqrt_k

        if binarize_k is not None:
            # Never activate bits the text did not excite, even when k exceeds the support.
            k = min(max(1, binarize_k), int(np.count_nonzero(sdr > 0.0)))
            out = np.zeros(self.sdr_size, dtype=np.float64)
            if k > 0:
                scores = sdr + np.arange(self.sdr_size, dtype=np.float64) * 1e-12
                top = np.argpartition(scores, -k)[-k:]
                out[top] = 1.0
            return out

        return sdr

    def encode(self, texts: list[str], dim: int) -> npt.NDArray[np.float64]:
        """Encode ``texts`` into L2-normalized ``float64`` vectors of shape ``(len(texts), dim)``."""
        if dim <= 0:
            raise ValueError(f"dim must be a positive integer, got {dim}")
        if not texts:
            return np.zeros((0, dim), dtype=np.float64)

        proj = self._get_projection(dim)
        out = np.zeros((len(texts), dim), dtype=np.float64)
        for row, text in enumerate(texts):
            # einsum rather than ``@``: threaded BLAS stalls for milliseconds on a busy CPU.
            out[row] = np.einsum("i,ij->j", self.encode_sdr(text), proj)

        return _l2_normalize_rows(out)


# ---------------------------------------------------------------------------
# LocalONNXEncoder (optional local ONNX Runtime adapter with lazy imports)
# ---------------------------------------------------------------------------


class LocalONNXEncoder:
    """Optional local ONNX Runtime embedding adapter (zero network calls).

    Imports ``onnxruntime`` (and ``tokenizers`` when using a HuggingFace
    ``tokenizer.json``) lazily inside encoding methods so core Monty-Lang does
    not require ONNX dependencies at import time.

    Dimension adaptation (when model native dim ``D_native != dim``):
      - ``dim_strategy="project"`` (default): applies a deterministic
        ``blake2b``-seeded Gaussian Johnson-Lindenstrauss projection of shape
        ``(D_native, dim)`` followed by L2 normalization, preserving relative
        cosine similarities for both reduction and expansion.
      - ``dim_strategy="truncate"``: Matryoshka-style prefix slice
        ``vec[:dim]`` when ``D_native > dim`` or right zero-padding when
        ``D_native < dim``, followed by L2 normalization.
    """

    name: str = "local_onnx"

    def __init__(
        self,
        model_path: str | Path | None = None,
        tokenizer_path: str | Path | None = None,
        *,
        providers: Sequence[str] | None = None,
        max_length: int = 256,
        seed: int = 42,
        dim_strategy: Literal["project", "truncate"] = "project",
        tokenizer: Callable[[list[str]], dict[str, npt.NDArray[np.int64]]] | None = None,
    ) -> None:
        env_model = os.environ.get("MONTY_LOCAL_ONNX_MODEL")
        env_tok = os.environ.get("MONTY_LOCAL_ONNX_TOKENIZER")

        raw_model = model_path if model_path is not None else env_model
        raw_tok = tokenizer_path if tokenizer_path is not None else env_tok

        self.model_path: Path | None = Path(raw_model) if raw_model else None
        self.tokenizer_path: Path | None = Path(raw_tok) if raw_tok else None
        self.providers: list[str] = (
            list(providers) if providers is not None else ["CPUExecutionProvider"]
        )
        self.max_length = max_length
        self.seed = seed
        if dim_strategy not in ("project", "truncate"):
            raise ValueError(
                f"dim_strategy must be 'project' or 'truncate', got {dim_strategy!r}"
            )
        self.dim_strategy: Literal["project", "truncate"] = dim_strategy
        self._custom_tokenizer = tokenizer

        self._session: Any = None
        self._input_names: set[str] = set()
        self._hf_tokenizer: Any = None
        self._proj_cache: dict[tuple[int, int], npt.NDArray[np.float64]] = {}

    def _ensure_session(self) -> Any:
        if self._session is not None:
            return self._session

        try:
            import onnxruntime as ort  # type: ignore[import-not-found]
        except ImportError as exc:
            raise LocalEncoderUnavailableError(
                "LocalONNXEncoder requires 'onnxruntime' (not installed). "
                "Install it with `pip install onnxruntime tokenizers` and set "
                "MONTY_LOCAL_ONNX_MODEL=/path/to/model.onnx (or pass model_path=...)."
            ) from exc

        if self.model_path is None:
            raise LocalEncoderUnavailableError(
                "No ONNX model path configured for LocalONNXEncoder. "
                "Pass `model_path='/path/to/model.onnx'` or set the "
                "MONTY_LOCAL_ONNX_MODEL environment variable."
            )
        if not self.model_path.is_file():
            raise LocalEncoderUnavailableError(
                f"ONNX model file not found at '{self.model_path}'. "
                "Export or download a local ONNX embedding model and point "
                "model_path or MONTY_LOCAL_ONNX_MODEL to it."
            )

        try:
            self._session = ort.InferenceSession(
                str(self.model_path), providers=self.providers
            )
        except Exception as exc:  # onnxruntime raises its own pybind exception types
            raise LocalEncoderUnavailableError(
                f"Could not load ONNX model '{self.model_path}': {exc}"
            ) from exc
        self._input_names = {inp.name for inp in self._session.get_inputs()}
        return self._session

    def ensure_ready(self) -> None:
        """Load the model and tokenizer now, raising ``LocalEncoderUnavailableError`` if absent."""
        self._ensure_session()
        if self._custom_tokenizer is None:
            self._ensure_tokenizer()

    def _resolve_tokenizer_path(self) -> Path | None:
        if self.tokenizer_path is not None:
            return self.tokenizer_path
        if self.model_path is not None:
            sibling = self.model_path.parent / "tokenizer.json"
            if sibling.is_file():
                return sibling
        return None

    def _ensure_tokenizer(self) -> Any:
        if self._hf_tokenizer is None:
            try:
                from tokenizers import Tokenizer  # type: ignore[import-not-found]
            except ImportError as exc:
                raise LocalEncoderUnavailableError(
                    "LocalONNXEncoder requires 'tokenizers' to load tokenizer.json. "
                    "Install it with `pip install tokenizers` (or pass a custom "
                    "`tokenizer` callable)."
                ) from exc

            tok_path = self._resolve_tokenizer_path()
            if tok_path is None or not tok_path.is_file():
                raise LocalEncoderUnavailableError(
                    "No tokenizer.json found for LocalONNXEncoder. "
                    "Pass `tokenizer_path='/path/to/tokenizer.json'`, place "
                    "tokenizer.json next to the ONNX model, or set "
                    "MONTY_LOCAL_ONNX_TOKENIZER."
                )

            tok = Tokenizer.from_file(str(tok_path))
            tok.enable_truncation(max_length=self.max_length)
            tok.enable_padding(length=None)
            self._hf_tokenizer = tok
        return self._hf_tokenizer

    def _tokenize_batch(self, texts: list[str]) -> dict[str, npt.NDArray[np.int64]]:
        if self._custom_tokenizer is not None:
            return self._custom_tokenizer(texts)

        encodings = self._ensure_tokenizer().encode_batch(texts)
        input_ids = np.asarray([enc.ids for enc in encodings], dtype=np.int64)
        attention_mask = np.asarray(
            [enc.attention_mask for enc in encodings], dtype=np.int64
        )
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": np.zeros_like(input_ids, dtype=np.int64),
        }

    def _adapt_dim(
        self, vectors: npt.NDArray[np.float64], target_dim: int
    ) -> npt.NDArray[np.float64]:
        native_dim = vectors.shape[1]
        if native_dim == target_dim:
            return vectors

        if self.dim_strategy == "truncate":
            if native_dim > target_dim:
                return vectors[:, :target_dim]
            pad_width = target_dim - native_dim
            return np.pad(vectors, ((0, 0), (0, pad_width)), mode="constant")

        key = (native_dim, target_dim)
        proj = self._proj_cache.get(key)
        if proj is None:
            proj = _seeded_projection_matrix(
                native_dim, target_dim, self.seed, tag="onnx_dim_proj"
            )
            self._proj_cache[key] = proj
        return vectors @ proj

    def encode(self, texts: list[str], dim: int) -> npt.NDArray[np.float64]:
        """Encode ``texts`` with the local ONNX model, mean-pooled and L2-normalized."""
        if dim <= 0:
            raise ValueError(f"dim must be a positive integer, got {dim}")
        if not texts:
            return np.zeros((0, dim), dtype=np.float64)

        session = self._ensure_session()

        non_empty_indices = [i for i, t in enumerate(texts) if t and t.strip()]
        out = np.zeros((len(texts), dim), dtype=np.float64)
        if not non_empty_indices:
            return out

        non_empty_texts = [texts[i] for i in non_empty_indices]
        batch = self._tokenize_batch(non_empty_texts)

        ort_inputs: dict[str, Any] = {}
        for name in self._input_names:
            if name in batch:
                ort_inputs[name] = np.asarray(batch[name], dtype=np.int64)
            elif name == "token_type_ids" and "input_ids" in batch:
                ort_inputs[name] = np.zeros_like(batch["input_ids"], dtype=np.int64)

        raw_outputs = session.run(None, ort_inputs)
        first = np.asarray(raw_outputs[0], dtype=np.float64)

        if first.ndim == 3:
            # Standard token-level hidden states: (batch, seq_len, hidden_dim) -> masked mean pool
            mask = np.asarray(
                batch.get("attention_mask", np.ones(first.shape[:2], dtype=np.int64)),
                dtype=np.float64,
            )[..., None]
            summed = (first * mask).sum(axis=1)
            counts = np.maximum(mask.sum(axis=1), 1e-12)
            pooled = summed / counts
        elif first.ndim == 2:
            pooled = first
        else:
            raise LocalEncoderUnavailableError(
                f"Unexpected ONNX output tensor shape {first.shape}; "
                "expected 2D (batch, dim) or 3D (batch, seq_len, dim)."
            )

        adapted = self._adapt_dim(pooled, dim)
        normalized = _l2_normalize_rows(adapted)
        for out_row, vec in zip(non_empty_indices, normalized, strict=True):
            out[out_row] = vec
        return out


# ---------------------------------------------------------------------------
# Factory & latency benchmark helper
# ---------------------------------------------------------------------------

_SDR_ALIASES = frozenset({"sdr", "local", "local_sdr", "semantic_folding"})
_ONNX_ALIASES = frozenset({"onnx", "local_onnx"})


def get_local_encoder(kind: str = "sdr", **kwargs: Any) -> LocalEncoder:
    """Instantiate a local offline encoder by short name.

    Supported ``kind`` values (case-insensitive):
      - ``"sdr"``, ``"local"``, ``"local_sdr"``, ``"semantic_folding"`` ->
        :class:`WordSDRSemanticFoldingEncoder`
      - ``"onnx"``, ``"local_onnx"`` -> :class:`LocalONNXEncoder`
    """
    normalized = kind.strip().lower()
    if normalized in _SDR_ALIASES:
        return WordSDRSemanticFoldingEncoder(**kwargs)
    if normalized in _ONNX_ALIASES:
        return LocalONNXEncoder(**kwargs)
    supported = sorted(_SDR_ALIASES | _ONNX_ALIASES)
    raise ValueError(
        f"Unknown local encoder kind {kind!r}. Supported kinds: {', '.join(supported)}"
    )


def benchmark_encoder(
    encoder: LocalEncoder,
    texts: Sequence[str] | None = None,
    dim: int = 256,
    repeats: int = 100,
    *,
    warmup: int = 10,
) -> dict[str, float]:
    """Measure per-query CPU encoding latency (in milliseconds) after warm-up."""
    if repeats <= 0:
        raise ValueError(f"repeats must be positive, got {repeats}")

    samples = list(texts) if texts else [
        "the temperature increased rapidly",
        "the heat rose inside the ceramic vessel",
        "auger rotation speed drops pressure",
        "rotating auger speed reduces hydraulic pressure",
        "coastal wind drives the brass foghorn beacon",
    ]

    for i in range(max(0, warmup)):
        encoder.encode([samples[i % len(samples)]], dim)

    latencies_ms: list[float] = []
    for i in range(repeats):
        query = samples[i % len(samples)]
        t0 = time.perf_counter()
        encoder.encode([query], dim)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return {
        "mean_ms": mean_ms,
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
        "queries_per_sec": (1000.0 / mean_ms) if mean_ms > 0.0 else float("inf"),
    }
