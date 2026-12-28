"""Offline unit tests for pluggable local text encoders (SDR Semantic Folding & ONNX)."""

from __future__ import annotations

import builtins
import json
import os
import subprocess
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from monty_lang.llm_bridge.local_encoder import (
    LocalEncoder,
    LocalEncoderUnavailableError,
    LocalONNXEncoder,
    WordSDRSemanticFoldingEncoder,
    benchmark_encoder,
    get_local_encoder,
)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))


# ---------------------------------------------------------------------------
# Protocol, shape, dtype, normalization, edge cases
# ---------------------------------------------------------------------------


def test_protocol_and_basic_contract() -> None:
    enc = WordSDRSemanticFoldingEncoder()
    assert isinstance(enc, LocalEncoder)
    assert enc.name == "word_sdr_semantic_folding"

    texts = ["the temperature increased", "pressure drops", ""]
    vecs = enc.encode(texts, dim=256)

    assert vecs.shape == (3, 256)
    assert vecs.dtype == np.float64
    assert np.all(np.isfinite(vecs))

    # Non-empty rows are L2-normalized; empty row is zero vector (no NaN)
    assert np.isclose(np.linalg.norm(vecs[0]), 1.0, atol=1e-9)
    assert np.isclose(np.linalg.norm(vecs[1]), 1.0, atol=1e-9)
    assert np.allclose(vecs[2], 0.0)

    # Empty list returns shape (0, dim)
    empty = enc.encode([], dim=128)
    assert empty.shape == (0, 128)
    assert empty.dtype == np.float64

    with pytest.raises(ValueError, match="positive integer"):
        enc.encode(["hello"], dim=0)


def test_edge_cases_unicode_punctuation_underscores_and_long_text() -> None:
    enc = WordSDRSemanticFoldingEncoder()

    # Underscores in concept IDs behave like spaces
    v_id, v_space = enc.encode(["tank_temperature", "tank temperature"], dim=256)
    assert _cosine(v_id, v_space) > 0.999999

    # CamelCase identifiers also split cleanly
    v_camel = enc.encode(["tankTemperature"], dim=256)[0]
    assert _cosine(v_camel, v_space) > 0.999999

    # Punctuation-only / whitespace-only -> zero vector, no NaN
    punct = enc.encode(["   ", "!!! ??? --- ___", "\t\n"], dim=64)
    assert punct.shape == (3, 64)
    assert np.all(np.isfinite(punct))
    assert np.allclose(punct, 0.0)

    # Unicode texts (Latin accents, CJK, Greek, emoji mixed with words)
    uni = enc.encode(["café naïve résumé", "温度上昇 圧力", "αβγ temperature 🌡️"], dim=128)
    assert uni.shape == (3, 128)
    assert np.all(np.isfinite(uni))
    for i in range(3):
        assert np.isclose(np.linalg.norm(uni[i]), 1.0, atol=1e-9)

    # Stopword-only input still produces a valid unit vector (no crash/NaN)
    sw = enc.encode(["the of and to"], dim=64)
    assert np.all(np.isfinite(sw))
    assert np.isclose(np.linalg.norm(sw[0]), 1.0, atol=1e-9)

    # Very long text (50,000+ chars) stays finite, fast, and L2-normalized
    long_text = " ".join(["the pressure in the hydraulic conduit rises steadily"] * 1500)
    t0 = time.perf_counter()
    long_vec = enc.encode([long_text], dim=256)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert long_vec.shape == (1, 256)
    assert np.all(np.isfinite(long_vec))
    assert np.isclose(np.linalg.norm(long_vec[0]), 1.0, atol=1e-9)
    assert elapsed_ms < 250.0


# ---------------------------------------------------------------------------
# Determinism (in-process and across subprocesses with different hash seeds)
# ---------------------------------------------------------------------------


def test_determinism_in_process_and_across_subprocesses() -> None:
    enc_a = WordSDRSemanticFoldingEncoder(seed=123)
    enc_b = WordSDRSemanticFoldingEncoder(seed=123)
    sample = "auger rotation speed reduces kelp_salinity"

    va = enc_a.encode([sample], dim=128)[0]
    vb = enc_b.encode([sample], dim=128)[0]
    assert np.array_equal(va, vb)

    # Subprocess determinism under two distinct PYTHONHASHSEED values
    script = (
        "import json; "
        "from monty_lang.llm_bridge.local_encoder import WordSDRSemanticFoldingEncoder; "
        "v = WordSDRSemanticFoldingEncoder(seed=123).encode("
        "['auger rotation speed reduces kelp_salinity'], dim=128)[0]; "
        "print(json.dumps(v.tolist()))"
    )
    outputs: list[np.ndarray] = []
    for hash_seed in ("1", "987654321"):
        env = dict(os.environ)
        env["PYTHONHASHSEED"] = hash_seed
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=True,
            env=env,
        )
        outputs.append(np.asarray(json.loads(proc.stdout), dtype=np.float64))

    assert np.allclose(outputs[0], outputs[1], atol=1e-12)
    assert np.allclose(va, outputs[0], atol=1e-12)


# ---------------------------------------------------------------------------
# Semantic similarity, morphology, negation, and corpus Semantic Folding
# ---------------------------------------------------------------------------


def _similarity(enc: WordSDRSemanticFoldingEncoder, a: str, b: str) -> float:
    return _cosine(*enc.encode([a, b], dim=256))


def test_without_a_corpus_only_word_forms_are_similar() -> None:
    """No synonym knowledge is built in: it has to be learned by ``fit``."""
    enc = WordSDRSemanticFoldingEncoder()
    assert not enc.is_fitted
    assert _similarity(enc, "auger rotation speed", "rotating auger speed") > 0.7
    for a, b in (("the temperature increased", "the heat rose"), ("fast", "rapid"), ("bowl", "vessel")):
        assert abs(_similarity(enc, a, b)) < 0.2


# Ordinary sentences in which the paired words share contexts but never appear together.
_WEATHER = [
    "the {} of the oven went up during baking", "a thermometer measures the {} of the water",
    "summer brings high {} to the desert", "the {} of the engine must stay low",
    "ice melts when the {} goes up", "warm clothes protect against low {}",
]
_SPEEDY = [
    "a {} runner won the race", "the {} train arrived early", "a {} car passed the slow truck",
    "she gave a {} answer to the question", "the {} river carried the boat away",
    "a {} pulse can be a sign of stress",
]
_OTHER = [
    "the painter sold a portrait to the museum", "farmers sell honey at the village market",
    "the violin concerto ended with applause", "a treaty was signed by both governments",
    "bread and cheese were served at lunch", "the poet wrote verses about autumn",
]


def _corpus() -> list[str]:
    pairs = ((_WEATHER, ("temperature", "heat")), (_SPEEDY, ("fast", "rapid")))
    return [t.format(w) for frames, words in pairs for w in words for t in frames] * 2 + _OTHER * 2


def test_fit_learns_synonyms_from_running_text_alone() -> None:
    enc = WordSDRSemanticFoldingEncoder().fit(_corpus())
    assert enc.is_fitted
    for a, b, other in (("temperature", "heat", "violin"), ("fast", "rapid", "treaty")):
        assert _similarity(enc, a, b) > 0.5
        assert _similarity(enc, a, b) > _similarity(enc, a, other) + 0.3


def test_a_fitted_model_survives_saving_and_names_its_space(tmp_path: Path) -> None:
    from monty_lang.llm_bridge import LLMBridge, LLMBridgeConfig
    from monty_lang.storage import EncoderMetadata, IncompatibleVectorSpaceError

    enc = WordSDRSemanticFoldingEncoder().fit(_corpus())
    model = tmp_path / "words.npz"
    digest = enc.save(model)
    again = WordSDRSemanticFoldingEncoder.load(model)
    texts = ["the temperature of the rapid river", "unseen zorblax words", ""]
    assert np.array_equal(again.encode(texts, dim=256), enc.encode(texts, dim=256))
    assert again.fit_summary == enc.fit_summary

    fitted = LLMBridge(LLMBridgeConfig(backend="local", word_sdr_model=str(model)))
    plain = LLMBridge(LLMBridgeConfig(backend="local"))
    assert digest[:8] in fitted.config.embedding_model
    assert np.allclose(fitted.embed(texts), enc.encode(texts, dim=256))
    spaces = [EncoderMetadata.from_bridge_config(b.config) for b in (fitted, plain)]
    with pytest.raises(IncompatibleVectorSpaceError):  # vectors from the two are not comparable
        spaces[0].require_same_space(spaces[1])


def test_fit_encoder_reads_wordnet_glosses_but_not_its_relations(tmp_path: Path) -> None:
    from monty_lang.pipelines.encoder_fit import fit_encoder, iter_texts

    entry = "00001740 03 n 02 entity 0 thing 0 001 ~ 00001930 n 0000 | that which exists  \n"
    folder = tmp_path / "dict"
    folder.mkdir()
    for part in ("noun", "verb", "adj", "adv"):
        (folder / f"data.{part}").write_text("  1 license text | ignored\n" + entry, encoding="utf-8")
    assert list(iter_texts(folder)) == ["entity that which exists", "thing that which exists"] * 4

    text = tmp_path / "corpus.txt"
    text.write_text("\n".join(_corpus()), encoding="utf-8")
    encoder, digest = fit_encoder(text, tmp_path / "model.npz")
    assert encoder.is_fitted and digest and (tmp_path / "model.npz").exists()


def test_negation_changes_the_encoding() -> None:
    enc = WordSDRSemanticFoldingEncoder()
    plain, negated = "the temperature did increase", "the temperature did not increase"
    assert _similarity(enc, plain, negated) < 0.9


def test_corpus_fit_semantic_folding_learns_novel_synonyms() -> None:
    # Invented domain words with zero lexical overlap
    enc = WordSDRSemanticFoldingEncoder()
    before_a, before_b, _ = enc.encode(
        ["zorblax", "flibber", "quuxmorn"], dim=256
    )
    sim_before = _cosine(before_a, before_b)

    corpus = [
        "engineers inspect the zorblax beside the turbine chamber valve",
        "engineers inspect the flibber beside the turbine chamber valve",
        "the zorblax regulates hydraulic pressure inside the seabed conduit",
        "the flibber regulates hydraulic pressure inside the seabed conduit",
        "calibrating the zorblax stabilizes turbine chamber flow",
        "calibrating the flibber stabilizes turbine chamber flow",
        "orchard farmers trade quuxmorn jars after autumn honey harvest",
        "local growers pack quuxmorn crates during spring blossom market",
    ]
    returned = enc.fit(corpus)
    assert returned is enc

    after_a, after_b, after_c = enc.encode(
        ["zorblax", "flibber", "quuxmorn"], dim=256
    )
    sim_after = _cosine(after_a, after_b)
    sim_unrelated = _cosine(after_a, after_c)

    assert sim_after > sim_before + 0.25
    assert sim_after > sim_unrelated + 0.25


def test_encode_sdr_matches_dense_projection_and_binarization() -> None:
    enc = WordSDRSemanticFoldingEncoder(sdr_size=2048, active_bits=32, seed=7)
    text = "rotating auger speed drops pressure"

    sdr = enc.encode_sdr(text)
    assert sdr.shape == (2048,)
    assert np.count_nonzero(sdr) > 0

    dense = enc.encode([text], dim=128)[0]
    proj = enc._get_projection(128)
    expected = sdr @ proj
    expected /= np.linalg.norm(expected)
    assert np.allclose(dense, expected, atol=1e-12)

    bin_sdr = enc.encode_sdr(text, binarize_k=40)
    assert bin_sdr.shape == (2048,)
    assert int(np.count_nonzero(bin_sdr)) == 40
    assert set(np.unique(bin_sdr).tolist()) == {0.0, 1.0}


# ---------------------------------------------------------------------------
# Latency & benchmark helper
# ---------------------------------------------------------------------------


def test_latency_under_5ms_median_per_query() -> None:
    enc = WordSDRSemanticFoldingEncoder()
    queries = [
        "the temperature increased rapidly",
        "the heat rose inside the vessel",
        "auger rotation speed drops pressure",
        "rotating auger speed reduces pressure",
        "coastal wind drives the brass foghorn",
    ]

    # Warm up caches first
    for q in queries:
        enc.encode([q], dim=256)

    times_ms: list[float] = []
    for i in range(150):
        q = queries[i % len(queries)]
        t0 = time.perf_counter()
        vec = enc.encode([q], dim=256)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        assert vec.shape == (1, 256)

    median_ms = float(np.median(times_ms))
    assert median_ms < 5.0, f"Median query latency too high: {median_ms:.3f} ms"

    stats = benchmark_encoder(enc, queries, dim=256, repeats=60, warmup=5)
    assert stats["median_ms"] < 5.0
    assert stats["queries_per_sec"] > 200.0
    assert set(stats.keys()) == {
        "mean_ms",
        "median_ms",
        "p95_ms",
        "min_ms",
        "max_ms",
        "queries_per_sec",
    }


# ---------------------------------------------------------------------------
# LocalONNXEncoder (lazy import, error handling, mocked inference)
# ---------------------------------------------------------------------------


def test_onnx_module_not_imported_eagerly() -> None:
    # Importing local_encoder must never pull in onnxruntime
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import monty_lang.llm_bridge.local_encoder; "
                "assert 'onnxruntime' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0


def test_onnx_raises_when_onnxruntime_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def _blocked_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "onnxruntime" or name.startswith("onnxruntime."):
            raise ImportError("Simulated missing onnxruntime")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "onnxruntime", raising=False)
    monkeypatch.setattr(builtins, "__import__", _blocked_import)

    enc = LocalONNXEncoder(model_path="/nonexistent/model.onnx")
    assert isinstance(enc, LocalEncoder)
    with pytest.raises(LocalEncoderUnavailableError, match="onnxruntime"):
        enc.encode(["hello world"], dim=128)


def test_onnx_raises_when_model_path_missing_or_not_found(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_ort = types.ModuleType("onnxruntime")
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.delenv("MONTY_LOCAL_ONNX_MODEL", raising=False)

    enc_no_path = LocalONNXEncoder()
    with pytest.raises(LocalEncoderUnavailableError, match="MONTY_LOCAL_ONNX_MODEL"):
        enc_no_path.encode(["hello"], dim=64)

    missing_file = tmp_path / "does_not_exist.onnx"
    enc_missing = LocalONNXEncoder(model_path=missing_file)
    with pytest.raises(LocalEncoderUnavailableError, match="not found"):
        enc_missing.encode(["hello"], dim=64)


def test_onnx_mocked_mean_pooling_dim_adaptation_and_env_vars(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    model_file = tmp_path / "embed.onnx"
    model_file.write_bytes(b"fake-onnx-bytes")
    monkeypatch.setenv("MONTY_LOCAL_ONNX_MODEL", str(model_file))

    class _FakeInput:
        def __init__(self, name: str) -> None:
            self.name = name

    class _FakeSession:
        def __init__(self, path: str, providers: list[str]) -> None:
            assert path == str(model_file)
            assert providers == ["CPUExecutionProvider"]

        def get_inputs(self) -> list[_FakeInput]:
            return [_FakeInput("input_ids"), _FakeInput("attention_mask")]

        def run(
            self, output_names: Any, feed: dict[str, np.ndarray]
        ) -> list[np.ndarray]:
            del output_names
            ids = feed["input_ids"]  # (B, S)
            batch, seq = ids.shape
            hidden = np.zeros((batch, seq, 16), dtype=np.float32)
            for b in range(batch):
                for s in range(seq):
                    tok_id = int(ids[b, s])
                    if tok_id > 0:
                        hidden[b, s, tok_id % 16] = float(tok_id)
                        hidden[b, s, (tok_id + 3) % 16] = 1.0
            return [hidden]

    fake_ort = types.ModuleType("onnxruntime")
    fake_ort.InferenceSession = _FakeSession  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    def _simple_tok(texts: list[str]) -> dict[str, np.ndarray]:
        seqs = [[(ord(ch) % 11) + 1 for ch in t[:6]] for t in texts]
        max_len = max(len(s) for s in seqs)
        ids = np.zeros((len(seqs), max_len), dtype=np.int64)
        mask = np.zeros((len(seqs), max_len), dtype=np.int64)
        for i, seq in enumerate(seqs):
            ids[i, : len(seq)] = seq
            mask[i, : len(seq)] = 1
        return {"input_ids": ids, "attention_mask": mask}

    # Projection reduction (16 -> 8) + empty text handling
    enc_proj = LocalONNXEncoder(tokenizer=_simple_tok, dim_strategy="project", seed=9)
    out = enc_proj.encode(["alpha", "", "alpha"], dim=8)
    assert out.shape == (3, 8)
    assert out.dtype == np.float64
    assert np.isclose(np.linalg.norm(out[0]), 1.0, atol=1e-9)
    assert np.allclose(out[1], 0.0)
    assert np.allclose(out[0], out[2], atol=1e-12)

    # Truncate/pad expansion (16 -> 24)
    enc_trunc = LocalONNXEncoder(tokenizer=_simple_tok, dim_strategy="truncate")
    out_exp = enc_trunc.encode(["alpha"], dim=24)
    assert out_exp.shape == (1, 24)
    assert np.isclose(np.linalg.norm(out_exp[0]), 1.0, atol=1e-9)
    assert np.allclose(out_exp[0, 16:], 0.0)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def test_get_local_encoder_factory_names() -> None:
    for alias in ("sdr", "local", "local_sdr", "SDR", "  Local_SDR  "):
        enc = get_local_encoder(alias)
        assert isinstance(enc, WordSDRSemanticFoldingEncoder)

    for alias in ("onnx", "local_onnx", "ONNX"):
        enc = get_local_encoder(alias)
        assert isinstance(enc, LocalONNXEncoder)

    with pytest.raises(ValueError, match="Unknown local encoder kind"):
        get_local_encoder("unknown_backend")


# ---------------------------------------------------------------------------
# Regressions found while integrating the encoder into LLMBridge
# ---------------------------------------------------------------------------


def test_contractions_count_as_negation() -> None:
    enc = WordSDRSemanticFoldingEncoder()
    plain, straight, curly, expanded = enc.encode(
        [
            "the auger does spin",
            "the auger doesn't spin",
            "the auger doesn\u2019t spin",
            "the auger does not spin",
        ],
        dim=256,
    )
    assert np.array_equal(straight, curly)
    assert _cosine(straight, expanded) > 0.999999
    assert _cosine(straight, plain) < 0.9
    possessive, bare = enc.encode(["the motor's torque", "the motor torque"], dim=256)
    assert np.array_equal(possessive, bare)


def test_long_unrelated_texts_have_near_zero_similarity() -> None:
    enc = WordSDRSemanticFoldingEncoder()
    texts = [
        "Baroque oil painting brushwork and renaissance poetry aesthetics",
        "motor cortex, spinal cord, hand nerve, hand muscle, foot nerve, foot muscle",
        "cache hit, cpu read latency, web page latency",
        "the rules of chess and football tournaments explained for beginners",
    ]
    vecs = enc.encode(texts, dim=768)
    off_diagonal = (vecs @ vecs.T)[~np.eye(len(texts), dtype=bool)]
    assert np.abs(off_diagonal).max() < 0.2


def test_binarize_never_activates_silent_bits() -> None:
    enc = WordSDRSemanticFoldingEncoder()
    support = enc.encode_sdr("ox") > 0
    binary = enc.encode_sdr("ox", binarize_k=2000)
    assert np.array_equal(binary > 0, support)
    assert not enc.encode_sdr("", binarize_k=40).any()
