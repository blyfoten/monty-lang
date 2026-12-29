"""Learned Cortical Grammar Reader & Multi-Paragraph Stateful Reading Engine.

Reads multi-sentence / multi-paragraph English text with **zero LLM calls**, **zero
hand-written regex grammar trees**, **zero domain synonym dictionaries**, and **zero
external databases (no SQLite)**.

Architecture (100% aligned with Monty's cortical column & Stage 3 SDR stack):

1. **Four Learned Sparse-SDR Cortical Columns** trained directly from Universal
   Dependencies CoNLL-U treebanks (e.g. ``UD_English-EWT``, 12,544 real sentences):
   - ``pos_column``: Morphosyntactic word class (UPOS) from surface + ±2 context SDRs.
   - ``pred_column``: Clause predicate & voice detector (``PRED_ACTIVE``,
     ``PRED_PASSIVE``, ``NONE``) using learned UPOS + auxiliary/participle context.
   - ``role_column``: Predicate-relative semantic role classifier (``AGENT``,
     ``PATIENT``, ``OBLIQUE``, ``NEGATION``, ``CLAUSE_LINK``, ``NONE``). Unifies
     active and passive clauses natively from UD gold labels (``nsubj`` +
     ``obl:agent`` -> ``AGENT``; ``obj`` + ``iobj`` + ``nsubj:pass`` -> ``PATIENT``;
     ``Polarity=Neg`` / ``PronType=Neg`` -> ``NEGATION``).
   - ``span_column``: Learned nominal-phrase head attachment (``ATTACH_HEAD`` vs
     ``NO_ATTACH``) trained from UD ``compound``/``flat``/``amod``/``nummod``/
     ``nmod:desc``/``nmod:poss`` relations.

2. **Decaying Cortical Reading STM (``ReadingSTM``)**:
   Tracks active entities across sentences and paragraphs with role-weighted salience
   decay and grammatical-class compatibility (``PROPN``/``AGENT`` vs ``NOUN``/inanimate
   vs plural) to resolve cross-sentence pronouns (``she``, ``he``, ``it``, ``they``,
   ``her``, ``him``, ``its``, ``their``) transparently.

3. **Native Stage 3 65,536-bit SDR Event Frame Binding**:
   Every extracted clause is bound into a sparse binary event SDR via
   :class:`monty_lang.storage.role_binding.RolePermutationTable` (``AGENT``, ``ACTION``,
   ``PATIENT``, ``OBLIQUE``, ``POLARITY``, ``CLAUSE_LINK``), so role swaps
   (``"dog bit man"`` vs ``"man bit dog"``) are orthogonal while active/passive
   paraphrases share identical bound role SDRs.
"""

from __future__ import annotations

import json
import math
import time
import zlib
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy import sparse
from scipy.special import softmax

from monty_lang.storage.role_binding import DEFAULT_SDR_BITS, RolePermutationTable

# ---------------------------------------------------------------------------
# Role IDs for Stage 3 RolePermutationTable binding
# ---------------------------------------------------------------------------

ROLE_ID_AGENT = 1
ROLE_ID_ACTION = 2
ROLE_ID_PATIENT = 3
ROLE_ID_OBLIQUE = 4
ROLE_ID_POLARITY = 5
ROLE_ID_CLAUSE_LINK = 6

ROLE_NAME_TO_ID: dict[str, int] = {
    "AGENT": ROLE_ID_AGENT,
    "ACTION": ROLE_ID_ACTION,
    "PATIENT": ROLE_ID_PATIENT,
    "OBLIQUE": ROLE_ID_OBLIQUE,
    "POLARITY": ROLE_ID_POLARITY,
    "CLAUSE_LINK": ROLE_ID_CLAUSE_LINK,
}

# Canonical UPOS label set learned from UD CoNLL-U
UPOS_LABELS: tuple[str, ...] = (
    "ADJ",
    "ADP",
    "ADV",
    "AUX",
    "CCONJ",
    "DET",
    "NOUN",
    "NUM",
    "OTHER",
    "PART",
    "PRON",
    "PROPN",
    "PUNCT",
    "SCONJ",
    "VERB",
)
_UPOS_SET = frozenset(UPOS_LABELS)

PRED_LABELS: tuple[str, ...] = ("NONE", "PRED_ACTIVE", "PRED_PASSIVE")
ROLE_LABELS: tuple[str, ...] = (
    "NONE",
    "AGENT",
    "PATIENT",
    "OBLIQUE",
    "NEGATION",
    "CLAUSE_LINK",
)
SPAN_LABELS: tuple[str, ...] = ("NO_ATTACH", "ATTACH_HEAD")

_LOCAL_NP_DEPRELS = frozenset(
    {"compound", "flat", "flat:foreign", "amod", "nummod", "nmod:desc", "nmod:poss"}
)
_CLAUSE_PUNCT = frozenset({",", ";", ":", "-", "--", "—", "(", ")", '"', "'", "``", "''"})
_SENTENCE_END_PUNCT = frozenset({".", "!", "?"})
_ANIMATE_SG_PRON = frozenset({"he", "him", "his", "himself", "she", "her", "hers", "herself"})
_FEM_PRON = frozenset({"she", "her", "hers", "herself"})
_MASC_PRON = frozenset({"he", "him", "his", "himself"})
_NEUTER_PRON = frozenset({"it", "its", "itself"})
_PLURAL_PRON = frozenset({"they", "them", "their", "theirs", "themselves"})
_WH_WORDS = frozenset({"who", "whom", "whose", "what", "which", "where", "when", "why", "how"})
_RESOLVABLE_PRON = _ANIMATE_SG_PRON | _NEUTER_PRON | _PLURAL_PRON
_LEADING_ARTICLES = frozenset({"the", "a", "an"})
_NON_HEAD_PRONOUNS = frozenset({"there", "here"})
_DEFAULT_MODEL_PATHS = (
    Path("runs/encoders/cortical_reader_ud_ewt.npz"),
    Path.home() / ".cache" / "monty-lang" / "cortical_reader_ud_ewt.npz",
)


# ---------------------------------------------------------------------------
# CoNLL-U Data Structures & Parser (UD_English-EWT)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UDToken:
    """Single token row from a Universal Dependencies CoNLL-U file."""

    id: int  # 1-based token index in sentence
    form: str
    lemma: str
    upos: str
    feats: str
    head: int  # 0 for root, else 1-based head token id
    deprel: str


@dataclass(frozen=True)
class UDSentence:
    """Parsed CoNLL-U sentence."""

    sent_id: str
    text: str
    tokens: tuple[UDToken, ...]


def load_conllu(path: str | Path, *, max_sentences: int | None = None) -> list[UDSentence]:
    """Parse a Universal Dependencies ``.conllu`` file cleanly.

    Skips multi-word token ranges (``1-2``) and empty ellipsis nodes (``3.1``).
    """
    p = Path(path)
    sentences: list[UDSentence] = []
    cur_tokens: list[UDToken] = []
    sent_id = ""
    sent_text = ""

    with p.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                if cur_tokens:
                    sentences.append(UDSentence(sent_id=sent_id, text=sent_text, tokens=tuple(cur_tokens)))
                    cur_tokens = []
                    sent_id = ""
                    sent_text = ""
                    if max_sentences is not None and len(sentences) >= max_sentences:
                        break
                continue
            if line.startswith("#"):
                if line.startswith("# sent_id ="):
                    sent_id = line.split("=", 1)[1].strip()
                elif line.startswith("# text ="):
                    sent_text = line.split("=", 1)[1].strip()
                continue
            parts = line.split("\t")
            if len(parts) < 8:
                continue
            tid = parts[0]
            if "-" in tid or "." in tid:
                continue
            try:
                idx = int(tid)
                head = int(parts[6]) if parts[6] != "_" else 0
            except ValueError:
                continue
            upos = parts[3] if parts[3] in _UPOS_SET else "OTHER"
            cur_tokens.append(
                UDToken(
                    id=idx,
                    form=parts[1],
                    lemma=parts[2],
                    upos=upos,
                    feats=parts[5],
                    head=head,
                    deprel=parts[7],
                )
            )
    if cur_tokens and (max_sentences is None or len(sentences) < max_sentences):
        sentences.append(UDSentence(sent_id=sent_id, text=sent_text, tokens=tuple(cur_tokens)))
    return sentences


# ---------------------------------------------------------------------------
# Lightweight UD-Compatible Sentence & Word Tokenizer (Zero Regex Grammar)
# ---------------------------------------------------------------------------


def _split_contraction(word: str) -> list[str]:
    """Split standard English contractions to align with UD_English-EWT tokens."""
    low = word.lower()
    if len(word) > 3 and (low.endswith(("n't", "n’t"))):
        stem = word[:-3]
        if stem.lower() == "ca":
            return [stem, "n't"]
        if stem.lower() == "wo":
            return [stem, "n't"]
        return [stem, "n't"]
    for suf in ("'s", "’s", "'re", "’re", "'ve", "’ve", "'ll", "’ll", "'d", "’d", "'m", "’m"):
        if len(word) > len(suf) and low.endswith(suf):
            return [word[: -len(suf)], "'" + suf[1:]]
    return [word]


def tokenize_sentence(text: str) -> list[str]:
    """Tokenize a single sentence into surface tokens matching UD conventions."""
    tokens: list[str] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
            continue
        if ch.isalnum():
            start = i
            i += 1
            while i < n:
                c = text[i]
                if c.isalnum() or c in "'’" and i + 1 < n and text[i + 1].isalpha():
                    i += 1
                elif c in ".," and i + 1 < n and text[i + 1].isdigit() and text[start:i].replace(",", "").replace(".", "").isdigit():
                    # Decimal or thousands-separated number like 3.14 or 1,750,000
                    i += 1
                elif c == "." and (i - start) <= 3 and text[start:i].isalpha() and text[start].isupper():
                    # Honorific / initial like Dr. or M.
                    i += 1
                    break
                else:
                    break
            raw = text[start:i]
            tokens.extend(_split_contraction(raw))
        else:
            tokens.append(ch)
            i += 1
    return tokens


def split_paragraphs_and_sentences(text: str) -> list[tuple[int, str]]:
    """Split multi-paragraph text into ``(paragraph_idx, sentence_text)`` pairs."""
    out: list[tuple[int, str]] = []
    raw_paras = [p.strip() for p in text.replace("\r\n", "\n").split("\n\n") if p.strip()]
    if not raw_paras:
        raw_paras = [line.strip() for line in text.splitlines() if line.strip()]
    for p_idx, para in enumerate(raw_paras):
        # Collapse internal single newlines inside a paragraph
        clean = " ".join(para.split())
        if not clean:
            continue
        toks = tokenize_sentence(clean)
        buf: list[str] = []
        for tok in toks:
            buf.append(tok)
            if tok in _SENTENCE_END_PUNCT:
                out.append((p_idx, _detokenize(buf)))
                buf = []
        if buf:
            out.append((p_idx, _detokenize(buf)))
    return out


def _detokenize(tokens: Sequence[str]) -> str:
    parts: list[str] = []
    for tok in tokens:
        if not parts:
            parts.append(tok)
        elif tok in {".", ",", ";", ":", "!", "?", ")", "]", "n't"} or tok.startswith("'") or parts[-1] in {"(", "["}:
            parts[-1] = parts[-1] + tok
        else:
            parts.append(tok)
    return " ".join(parts)


# ---------------------------------------------------------------------------
# Sparse Binary SDR Feature Hashing & Cortical SDR Column
# ---------------------------------------------------------------------------


def _word_shape(word: str) -> str:
    if not word:
        return "E"
    if all(not c.isalnum() for c in word):
        return "P"
    if word.isdigit():
        return "D4" if len(word) == 4 else "D"
    if any(c.isdigit() for c in word):
        return "AD"
    if word.isupper() and len(word) > 1:
        return "ALLCAP"
    if word[0].isupper():
        return "TITLE"
    if word.islower():
        return "LOW"
    return "MIX"


def _simple_stem(word: str) -> str:
    """Lightweight morphological stemmer for SDR concept overlap & matching."""
    w = word.lower().strip(".,;:!?\"'()[]{}")
    if len(w) <= 3:
        return w
    for suf in ("ingly", "edly", "ation", "ition", "ment", "ness", "ing", "ied", "ies", "ed", "es", "ly", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            base = w[: -len(suf)]
            if suf in ("ied", "ies"):
                return base + "y"
            if suf in ("ing", "ed") and len(base) >= 2 and base[-1] == base[-2]:
                return base[:-1]
            if base.endswith("e") and len(base) >= 4 and not base.endswith(("ee", "ye", "oe")):
                return base[:-1]
            return base
    if w.endswith("e") and len(w) >= 4 and not w.endswith(("ee", "ye", "oe")):
        return w[:-1]
    return w


def encode_phrase_sdr(
    phrase: str,
    *,
    sdr_bits: int = DEFAULT_SDR_BITS,
    k_bits: int = 64,
) -> npt.NDArray[np.uint16]:
    """Deterministically encode an entity/action phrase into a sparse 65,536-bit SDR.

    Combines whole-phrase bits with constituent content-word stem bits so exact matches
    have containment ``1.0``, partial phrase overlap (e.g. ``"radium isolation process"``
    vs ``"radium"``) shares structured bits, and unrelated phrases are orthogonal.
    """
    clean = " ".join(phrase.lower().split()).strip()
    if not clean:
        return np.empty(0, dtype=np.uint16)
    words = [w for w in tokenize_sentence(clean) if any(c.isalnum() for c in w)]
    content = [_simple_stem(w) for w in words if w not in _LEADING_ARTICLES] or [_simple_stem(clean)]

    bits: set[int] = set()
    # Half bits from normalized phrase identity, half from constituent word stems
    n_phrase = max(16, k_bits // 2)
    i = 0
    while len(bits) < n_phrase:
        h = zlib.crc32(f"phr|{i}|{clean}".encode()) % sdr_bits
        bits.add(h)
        i += 1
    per_word = max(8, (k_bits - len(bits)) // max(1, len(content)))
    for w in content:
        j = 0
        added = 0
        while added < per_word and len(bits) < k_bits:
            h = zlib.crc32(f"wrd|{j}|{w}".encode()) % sdr_bits
            if h not in bits:
                bits.add(h)
                added += 1
            j += 1
    # Top up deterministically to exact k_bits
    while len(bits) < k_bits:
        h = zlib.crc32(f"pad|{i}|{clean}".encode()) % sdr_bits
        bits.add(h)
        i += 1
    return np.array(sorted(bits), dtype=np.uint16)


def _hash_features(features: Sequence[str], sdr_bits: int, bits_per_feat: int) -> list[int]:
    if bits_per_feat == 1:
        return [zlib.crc32(f.encode("utf-8")) % sdr_bits for f in features]
    out: list[int] = []
    for f in features:
        b = f.encode("utf-8")
        h1 = zlib.crc32(b)
        out.append(h1 % sdr_bits)
        for k in range(1, bits_per_feat):
            h_k = zlib.crc32(b, (h1 + k * 0x9E3779B9) & 0xFFFFFFFF)
            out.append(h_k % sdr_bits)
    return out


class CorticalSDRColumn:
    """Sparse hashed SDR cortical column trained via class-balanced mini-batch Adam.

    Stores learned synaptic permanences in ``float32`` of shape ``(sdr_bits, n_classes)``.
    Inference sums only the active SDR bits (microseconds per prediction) and outputs
    calibrated softmax probabilities.
    """

    def __init__(
        self,
        labels: Sequence[str],
        *,
        sdr_bits: int = DEFAULT_SDR_BITS,
        bits_per_feat: int = 2,
        permanences: npt.NDArray[np.float32] | None = None,
        bias: npt.NDArray[np.float32] | None = None,
    ) -> None:
        self.labels = tuple(labels)
        self.label_to_idx = {lbl: idx for idx, lbl in enumerate(self.labels)}
        self.sdr_bits = int(sdr_bits)
        self.bits_per_feat = int(bits_per_feat)
        n_classes = len(self.labels)
        if permanences is not None:
            self.permanences = np.asarray(permanences, dtype=np.float32)
        else:
            self.permanences = np.zeros((self.sdr_bits, n_classes), dtype=np.float32)
        if bias is not None:
            self.bias = np.asarray(bias, dtype=np.float32)
        else:
            self.bias = np.zeros(n_classes, dtype=np.float32)

    def fit(
        self,
        feature_lists: Sequence[list[str]],
        gold_labels: Sequence[str],
        *,
        sample_weights: Sequence[float] | None = None,
        epochs: int = 10,
        batch_size: int = 1024,
        lr: float = 0.08,
        l2: float = 2e-5,
        balance_power: float = 0.45,
        seed: int = 42,
    ) -> dict[str, float]:
        """Train synaptic permanences on sparse hashed SDR inputs."""
        n = len(feature_lists)
        if n == 0:
            return {"samples": 0.0, "train_acc": 0.0}
        n_classes = len(self.labels)
        y = np.array([self.label_to_idx[lbl] for lbl in gold_labels], dtype=np.int32)

        # Build CSR matrix of sparse active bits
        indptr = np.empty(n + 1, dtype=np.int64)
        indptr[0] = 0
        col_chunks: list[list[int]] = []
        total_nnz = 0
        for i, feats in enumerate(feature_lists):
            cols = _hash_features(feats, self.sdr_bits, self.bits_per_feat)
            col_chunks.append(cols)
            total_nnz += len(cols)
            indptr[i + 1] = total_nnz

        indices = np.empty(total_nnz, dtype=np.int32)
        pos = 0
        for cols in col_chunks:
            ln = len(cols)
            indices[pos : pos + ln] = cols
            pos += ln
        data = np.ones(total_nnz, dtype=np.float32)
        x_mat = sparse.csr_matrix((data, indices, indptr), shape=(n, self.sdr_bits), dtype=np.float32)
        x_mat.sum_duplicates()
        # Binary SDR clamp (each bit is 0 or 1)
        x_mat.data[:] = 1.0

        # Inverse-frequency class weighting (smooth power so rare roles learn crisply)
        counts = np.bincount(y, minlength=n_classes).astype(np.float32)
        counts = np.maximum(counts, 1.0)
        class_w = (float(n) / (float(n_classes) * counts)) ** float(balance_power)
        class_w = np.clip(class_w, 0.25, 8.0)
        weights = class_w[y]
        if sample_weights is not None:
            weights = weights * np.asarray(sample_weights, dtype=np.float32)
        weights = weights / float(weights.mean())

        # Mini-batch Adam over dense (sdr_bits, n_classes) float32 permanence matrix
        w = self.permanences
        b = self.bias
        w.fill(0.0)
        b.fill(0.0)
        m_w = np.zeros_like(w)
        v_w = np.zeros_like(w)
        m_b = np.zeros_like(b)
        v_b = np.zeros_like(b)
        beta1, beta2, eps = np.float32(0.9), np.float32(0.999), np.float32(1e-7)

        rng = np.random.default_rng(seed)
        step = 0
        for epoch in range(epochs):
            order = rng.permutation(n)
            # Cosine LR decay across epochs
            lr_t = np.float32(lr * (0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * epoch / max(1, epochs)))))
            for start in range(0, n, batch_size):
                idx = order[start : start + batch_size]
                xb = x_mat[idx]
                yb = y[idx]
                wb = weights[idx]
                bsz = float(len(idx))

                logits = np.asarray(xb @ w, dtype=np.float32) + b
                # Numerically stable softmax
                logits -= logits.max(axis=1, keepdims=True)
                exp_l = np.exp(logits)
                probs = exp_l / exp_l.sum(axis=1, keepdims=True)

                grad_logits = probs
                grad_logits[np.arange(len(idx)), yb] -= 1.0
                grad_logits *= (wb / bsz)[:, None]

                # Sparse gradient only touches active bits in this mini-batch!
                grad_b = grad_logits.sum(axis=0, dtype=np.float32)
                active_cols = np.unique(xb.indices)
                xb_sub = xb[:, active_cols]
                grad_w_sub = np.asarray(xb_sub.T @ grad_logits, dtype=np.float32) + np.float32(l2) * w[active_cols]

                step += 1
                bc1 = np.float32(1.0 - float(beta1) ** step)
                bc2 = np.float32(1.0 - float(beta2) ** step)

                m_b = beta1 * m_b + (np.float32(1.0) - beta1) * grad_b
                v_b = beta2 * v_b + (np.float32(1.0) - beta2) * (grad_b * grad_b)
                b -= lr_t * (m_b / bc1) / (np.sqrt(v_b / bc2) + eps)

                mw_sub = beta1 * m_w[active_cols] + (np.float32(1.0) - beta1) * grad_w_sub
                vw_sub = beta2 * v_w[active_cols] + (np.float32(1.0) - beta2) * (grad_w_sub * grad_w_sub)
                m_w[active_cols] = mw_sub
                v_w[active_cols] = vw_sub
                w[active_cols] -= lr_t * (mw_sub / bc1) / (np.sqrt(vw_sub / bc2) + eps)

        # Quick training accuracy check on up to 20k samples
        eval_n = min(n, 20_000)
        eval_logits = np.asarray(x_mat[:eval_n] @ w, dtype=np.float32) + b
        train_acc = float((eval_logits.argmax(axis=1) == y[:eval_n]).mean())
        return {"samples": float(n), "train_acc": round(train_acc, 4)}

    def predict_probs(self, features: Sequence[str]) -> npt.NDArray[np.float64]:
        """Return calibrated softmax class probabilities for one feature set."""
        cols = np.unique(_hash_features(features, self.sdr_bits, self.bits_per_feat))
        logits = self.bias.astype(np.float64).copy()
        if cols.size > 0:
            logits += self.permanences[cols].sum(axis=0, dtype=np.float64)
        return np.asarray(softmax(logits), dtype=np.float64)

    def predict(self, features: Sequence[str]) -> tuple[str, float]:
        """Return ``(best_label, confidence)``."""
        probs = self.predict_probs(features)
        best = int(probs.argmax())
        return self.labels[best], float(probs[best])


# ---------------------------------------------------------------------------
# Feature Extractors (Zero Hand-Written Grammar Rules or Domain Lexicons)
# ---------------------------------------------------------------------------


def _tok_at(seq: Sequence[str], idx: int, default: str) -> str:
    if 0 <= idx < len(seq):
        return seq[idx]
    return default


def extract_pos_features(forms: Sequence[str], i: int) -> list[str]:
    """Surface + morphology + ±2 local context features for Column 1 (UPOS)."""
    f0 = forms[i]
    w0 = f0.lower()
    sh0 = _word_shape(f0)
    f_m1 = _tok_at(forms, i - 1, "^1")
    f_m2 = _tok_at(forms, i - 2, "^2")
    f_p1 = _tok_at(forms, i + 1, "$1")
    f_p2 = _tok_at(forms, i + 2, "$2")
    w_m1, w_m2 = f_m1.lower(), f_m2.lower()
    w_p1, w_p2 = f_p1.lower(), f_p2.lower()

    feats = [
        f"w0={w0}",
        f"sh0={sh0}",
        f"bos={int(i == 0)}",
        f"eos={int(i == len(forms) - 1)}",
        f"p1={w0[:1]}",
        f"p2={w0[:2]}",
        f"p3={w0[:3]}",
        f"s1={w0[-1:]}",
        f"s2={w0[-2:]}",
        f"s3={w0[-3:]}",
        f"s4={w0[-4:]}",
        f"wm1={w_m1}",
        f"wm2={w_m2}",
        f"wp1={w_p1}",
        f"wp2={w_p2}",
        f"shm1={_word_shape(f_m1)}",
        f"shp1={_word_shape(f_p1)}",
        f"s3m1={w_m1[-3:]}",
        f"s3p1={w_p1[-3:]}",
        f"bg_l={w_m1}|{w0}",
        f"bg_r={w0}|{w_p1}",
        f"bg_sr={w_m1}|{w_p1}",
        f"s3bg_l={w_m1[-3:]}|{w0[-3:]}",
        f"s3bg_r={w0[-3:]}|{w_p1[-3:]}",
        f"cap_ctx={sh0}|{int(i == 0)}|{_word_shape(f_m1)}",
    ]
    if f0[0].isupper() and i > 0:
        feats.append("mid_cap=1")
    if "-" in f0:
        feats.append("has_hyphen=1")
    return feats


def extract_pred_features(forms: Sequence[str], upos: Sequence[str], i: int) -> list[str]:
    """Predicate & Voice features for Column 2 (``NONE``, ``PRED_ACTIVE``, ``PRED_PASSIVE``)."""
    f0 = forms[i]
    w0 = f0.lower()
    u0 = upos[i]
    um2 = _tok_at(upos, i - 2, "^2")
    um1 = _tok_at(upos, i - 1, "^1")
    up1 = _tok_at(upos, i + 1, "$1")
    up2 = _tok_at(upos, i + 2, "$2")
    wm1 = _tok_at(forms, i - 1, "^1").lower()
    wp1 = _tok_at(forms, i + 1, "$1").lower()
    wp2 = _tok_at(forms, i + 2, "$2").lower()

    feats = [
        f"u0={u0}",
        f"w0={w0}",
        f"s2={w0[-2:]}",
        f"s3={w0[-3:]}",
        f"s4={w0[-4:]}",
        f"sh0={_word_shape(f0)}",
        f"u0_s2={u0}|{w0[-2:]}",
        f"u0_s3={u0}|{w0[-3:]}",
        f"um1={um1}",
        f"um2={um2}",
        f"up1={up1}",
        f"up2={up2}",
        f"wm1={wm1}",
        f"wp1={wp1}",
        f"u_tri_l={um2}|{um1}|{u0}",
        f"u_tri_c={um1}|{u0}|{up1}",
        f"u_tri_r={u0}|{up1}|{up2}",
        f"wm1_u0={wm1}|{u0}",
        f"u0_wp1={u0}|{wp1}",
        f"wm1_s2={wm1}|{w0[-2:]}",
        f"wm1_s3={wm1}|{w0[-3:]}",
        f"wp1_wp2={wp1}|{wp2}",
    ]

    # Scan up to 4 tokens left (within clause) for learned AUX / PART cues (e.g. passive aux + participle)
    aux_found = False
    for k in range(1, 5):
        j = i - k
        if j < 0:
            break
        if upos[j] == "PUNCT" and forms[j] in _CLAUSE_PUNCT:
            break
        if upos[j] == "AUX":
            aux_found = True
            wj = forms[j].lower()
            feats.append(f"aux_l={wj}")
            feats.append(f"aux_l_d={wj}|{k}")
            feats.append(f"aux_l_s2={wj}|{w0[-2:]}")
            feats.append(f"aux_l_s3={wj}|{w0[-3:]}")
            feats.append(f"aux_l_u0={wj}|{u0}")
    feats.append(f"has_aux_l={int(aux_found)}|{u0}")

    # Scan up to 3 tokens right for learned ADP cues (e.g. "by" after passive verb)
    for k in range(1, 4):
        j = i + k
        if j >= len(forms):
            break
        if upos[j] == "PUNCT":
            break
        if upos[j] == "ADP":
            wj = forms[j].lower()
            feats.append(f"adp_r={wj}")
            feats.append(f"adp_r_u0={wj}|{u0}|{w0[-2:]}")
            break

    return feats


def _dist_bucket(dist: int) -> str:
    ad = abs(dist)
    if ad <= 3:
        return str(ad)
    if ad <= 5:
        return "4_5"
    if ad <= 9:
        return "6_9"
    return "10p"


def _nearest_left_prep(forms: Sequence[str], upos: Sequence[str], i: int) -> tuple[str, int]:
    """Find the closest governing ADP to the left of token i within the same noun phrase."""
    for k in range(1, 5):
        j = i - k
        if j < 0:
            break
        uj = upos[j]
        if uj == "ADP":
            return forms[j].lower(), k
        if uj in {"VERB", "PUNCT", "SCONJ", "CCONJ"}:
            break
    return "NONE", 0


def extract_role_features(
    forms: Sequence[str],
    upos: Sequence[str],
    pred_labels: Sequence[str],
    p: int,
    i: int,
) -> list[str]:
    """Predicate-relative semantic role features for Column 3."""
    voice = pred_labels[p]
    side = "L" if i < p else "R"
    dist = abs(i - p)
    db = _dist_bucket(dist)

    f0 = forms[i]
    w0 = f0.lower()
    u0 = upos[i]
    um1 = _tok_at(upos, i - 1, "^1")
    up1 = _tok_at(upos, i + 1, "$1")
    wm1 = _tok_at(forms, i - 1, "^1").lower()
    wp1 = _tok_at(forms, i + 1, "$1").lower()

    pw = forms[p].lower()
    pu = upos[p]

    lo, hi = (i + 1, p) if i < p else (p + 1, i)
    punct_between = 0
    verb_between = 0
    pred_between = 0
    np_between = 0
    sconj_between = 0
    cconj_between = 0
    adp_between = 0
    for k in range(lo, hi):
        uk = upos[k]
        if uk == "PUNCT" and forms[k] in _CLAUSE_PUNCT:
            punct_between += 1
        elif uk == "VERB":
            verb_between += 1
        elif uk in {"NOUN", "PROPN", "PRON"}:
            np_between += 1
        elif uk == "SCONJ":
            sconj_between += 1
        elif uk == "CCONJ":
            cconj_between += 1
        elif uk == "ADP":
            adp_between += 1
        if pred_labels[k] != "NONE":
            pred_between += 1

    prep, prep_dist = _nearest_left_prep(forms, upos, i)
    has_prep = int(prep != "NONE")
    # Is i the head-most nominal token (not immediately followed by another NOUN/PROPN)?
    right_is_nom = int(up1 in {"NOUN", "PROPN"})
    left_is_nom = int(um1 in {"NOUN", "PROPN"})

    # Level-2 Clause-Chunk Compression: collapse parenthetical/appositive comma or paren spans
    # and contiguous nominal/prep chunks between i and p_idx so long-range Wikipedia clauses
    # (e.g. "The Eiffel Tower, built by Gustave Eiffel in 1889, is 330 metres tall.") become local!
    comma_between = sum(1 for k in range(lo, hi) if forms[k] == ",")
    paren_depth = 0
    in_appositive = 0
    l2_chunks = 0
    prev_chunk_kind = ""
    closed_appositive = int(comma_between >= 2 and comma_between % 2 == 0)
    k = lo
    while k < hi:
        fk = forms[k]
        uk = upos[k]
        if fk in {"(", "["}:
            paren_depth += 1
            k += 1
            continue
        if fk in {")", "]"}:
            paren_depth = max(0, paren_depth - 1)
            k += 1
            continue
        if paren_depth > 0:
            k += 1
            continue
        if closed_appositive and fk == ",":
            in_appositive = 1 - in_appositive
            if in_appositive == 0:
                l2_chunks += 1
                prev_chunk_kind = "APPOS"
            k += 1
            continue
        if in_appositive:
            k += 1
            continue
        if uk in {"DET", "ADJ", "NOUN", "PROPN", "NUM"}:
            ck = "NP"
        elif uk in {"ADP"}:
            ck = "PP"
        elif uk in {"VERB", "AUX", "ADV", "PART"}:
            ck = "VP"
        else:
            ck = uk
        if ck != prev_chunk_kind:
            l2_chunks += 1
            prev_chunk_kind = ck
        k += 1
    l2_cd = min(l2_chunks, 4)

    pb = min(punct_between, 2)
    vb = min(verb_between, 2)
    prb = min(pred_between, 2)
    npb = min(np_between, 2)

    feats = [
        f"v={voice}",
        f"side={side}",
        f"v_side={voice}|{side}",
        f"v_side_db={voice}|{side}|{db}",
        f"u0={u0}",
        f"w0={w0}",
        f"s3={w0[-3:]}",
        f"sh0={_word_shape(f0)}",
        f"u0_side={u0}|{side}",
        f"v_side_u0={voice}|{side}|{u0}",
        f"v_side_u0_db={voice}|{side}|{u0}|{db}",
        f"um1_u0={um1}|{u0}",
        f"u0_up1={u0}|{up1}",
        f"wm1_u0={wm1}|{u0}",
        f"u0_wp1={u0}|{wp1}",
        f"r_nom={right_is_nom}|{u0}|{side}",
        f"l_nom={left_is_nom}|{u0}|{side}",
        f"prep={prep}",
        f"prep_d={prep}|{prep_dist}",
        f"prep_u0={prep}|{u0}|{side}",
        f"hp_u0={has_prep}|{u0}|{side}|pb{pb}|prb{prb}",
        f"v_side_prep={voice}|{side}|{prep}",
        f"v_side_hasprep={voice}|{side}|{has_prep}|{u0}",
        f"v_side_prep_u0={voice}|{side}|{prep}|{u0}",
        f"pb={pb}|{side}",
        f"vb={vb}|{side}",
        f"prb={prb}|{side}",
        f"npb={npb}|{side}|{voice}",
        f"v_side_clean={voice}|{side}|{u0}|pb{pb}|prb{prb}|hp{has_prep}",
        f"v_side_np={voice}|{side}|{u0}|np{npb}|rn{right_is_nom}|hp{has_prep}",
        f"l2_cd={l2_cd}|{side}|{u0}",
        f"l2_app={closed_appositive}|{side}|{u0}|l2={l2_cd}",
        f"v_side_u0_l2={voice}|{side}|{u0}|l2={l2_cd}|app={closed_appositive}|hp={has_prep}",
        f"sconj_b={int(sconj_between > 0)}|{side}",
        f"cconj_b={int(cconj_between > 0)}|{side}",
        f"adp_b={int(adp_between > 0)}|{side}|{u0}",
        f"pu={pu}",
        f"pw={pw}",
        f"v_pu={voice}|{pu}|{side}|{u0}",
        f"w0_side_prb={w0}|{side}|{prb}",
    ]
    return feats


def extract_span_features(
    forms: Sequence[str],
    upos: Sequence[str],
    h: int,
    j: int,
) -> list[str]:
    """Local nominal-phrase modifier attachment features for Column 4."""
    diff = j - h
    side = "L" if diff < 0 else "R"
    ad = abs(diff)
    fj, fh = forms[j], forms[h]
    wj, wh = fj.lower(), fh.lower()
    uj, uh = upos[j], upos[h]
    # Check whether any non-nominal barrier sits between j and h
    lo, hi = (j + 1, h) if j < h else (h + 1, j)
    barrier = 0
    for k in range(lo, hi):
        if upos[k] in {"VERB", "AUX", "ADP", "PUNCT", "SCONJ", "CCONJ"}:
            barrier = 1
            break
    return [
        f"side={side}",
        f"d={ad}",
        f"side_d={side}|{ad}",
        f"uj={uj}",
        f"uh={uh}",
        f"uj_uh={uj}|{uh}",
        f"uj_uh_side={uj}|{uh}|{side}",
        f"uj_uh_side_d={uj}|{uh}|{side}|{ad}",
        f"bar={barrier}|{side}|{uj}",
        f"wj={wj}",
        f"shj_shh={_word_shape(fj)}|{_word_shape(fh)}|{side}",
        f"s3j={wj[-3:]}|{uj}",
        f"wh_uj={wh}|{uj}|{side}",
    ]


# ---------------------------------------------------------------------------
# Gold Label Extraction Directly from UD CoNLL-U Annotations
# ---------------------------------------------------------------------------


def extract_gold_predicates(sent: UDSentence) -> list[str]:
    """Derive gold ``NONE`` / ``PRED_ACTIVE`` / ``PRED_PASSIVE`` labels from UD."""
    toks = sent.tokens
    children: dict[int, list[UDToken]] = {t.id: [] for t in toks}
    for t in toks:
        if t.head in children:
            children[t.head].append(t)

    labels: list[str] = []
    for t in toks:
        ch = children[t.id]
        ch_rels = {c.deprel for c in ch}
        is_verb_pred = (
            t.upos == "VERB"
            and t.deprel not in {"amod", "compound", "fixed", "flat"}
            and (
                t.deprel == "root"
                or bool(ch_rels & {"nsubj", "nsubj:pass", "obj", "iobj", "obl", "obl:agent", "ccomp", "xcomp", "advcl"})
                or t.deprel in {"advcl", "ccomp", "xcomp", "conj", "acl:relcl", "parataxis"}
            )
        )
        is_cop_pred = t.deprel == "root" and "cop" in ch_rels and "nsubj" in ch_rels
        if not (is_verb_pred or is_cop_pred):
            labels.append("NONE")
            continue
        is_passive = "Voice=Pass" in t.feats or bool(ch_rels & {"aux:pass", "nsubj:pass", "obl:agent"})
        labels.append("PRED_PASSIVE" if is_passive else "PRED_ACTIVE")
    return labels


def extract_gold_roles(sent: UDSentence, p_idx: int) -> dict[int, str]:
    """Derive gold semantic roles for all tokens relative to predicate index ``p_idx``."""
    toks = sent.tokens
    pred_id = toks[p_idx].id
    roles: dict[int, str] = {}
    for i, t in enumerate(toks):
        if i == p_idx:
            continue
        if t.head != pred_id:
            continue
        rel = t.deprel
        if rel in {"nsubj", "nsubj:outer", "obl:agent"}:
            roles[i] = "AGENT"
        elif rel in {"obj", "iobj", "nsubj:pass"}:
            roles[i] = "PATIENT"
        elif rel in {"obl", "obl:tmod", "obl:npmod", "obl:unmarked"}:
            roles[i] = "OBLIQUE"
        elif "Polarity=Neg" in t.feats or ("PronType=Neg" in t.feats and rel == "advmod"):
            roles[i] = "NEGATION"
        elif rel == "mark":
            roles[i] = "CLAUSE_LINK"
    return roles


def _is_local_np_descendant(toks_by_id: dict[int, UDToken], tok: UDToken, head_id: int) -> bool:
    """Return True if ``tok`` attaches to ``head_id`` strictly via local nominal modifier edges."""
    cur = tok
    for _ in range(4):
        if cur.deprel not in _LOCAL_NP_DEPRELS:
            return False
        if cur.head == head_id:
            return True
        nxt = toks_by_id.get(cur.head)
        if nxt is None:
            return False
        cur = nxt
    return False


# ---------------------------------------------------------------------------
# CorticalGrammarModel: 4-Column Learned Grammar Model + Persist/Load
# ---------------------------------------------------------------------------


@dataclass
class ClauseAnalysis:
    """Parsed clause produced by :class:`CorticalGrammarModel`."""

    predicate_idx: int
    predicate: str
    predicate_stem: str
    voice: str  # "PRED_ACTIVE" or "PRED_PASSIVE"
    voice_confidence: float
    agent_idx: int | None = None
    agent_span: str = ""
    agent_upos: str = ""
    patient_idx: int | None = None
    patient_span: str = ""
    patient_upos: str = ""
    obliques: list[tuple[str, str]] = field(default_factory=list)  # (prep, span)
    negated: bool = False
    negation_token: str = ""
    clause_link: str = ""
    is_copular: bool = False
    copular_aux: str = ""


def _compute_lemma_script(form: str, lemma: str) -> str:
    """Compact suffix edit-script ``DROP<k>+<add>`` mapping surface ``form`` -> ``lemma``."""
    f = form.lower()
    lem = lemma.lower()
    if f == lem:
        return "DROP0+"
    lcp = 0
    lim = min(len(f), len(lem))
    while lcp < lim and f[lcp] == lem[lcp]:
        lcp += 1
    drop = len(f) - lcp
    add = lem[lcp:]
    if drop <= 4 and len(add) <= 3:
        return f"DROP{drop}+{add}"
    return "IRREG"


def _apply_lemma_script(form: str, script: str) -> str:
    f = form.lower()
    if not script.startswith("DROP") or "+" not in script:
        return f
    head, add = script.split("+", 1)
    try:
        drop = int(head[4:])
    except ValueError:
        return f
    base = f[:-drop] if 0 < drop < len(f) else f
    return base + add


def _lemma_features(form: str, upos: str) -> list[str]:
    w = form.lower()
    # Detect doubled consonant before -ing/-ed (e.g. starring -> star, stopped -> stop)
    dbl_ing = int(len(w) >= 6 and w.endswith("ing") and w[-4] == w[-5])
    dbl_ed = int(len(w) >= 5 and w.endswith("ed") and w[-3] == w[-4])
    return [
        f"u={upos}",
        f"w={w}",
        f"s1={w[-1:]}|{upos}",
        f"s2={w[-2:]}|{upos}",
        f"s3={w[-3:]}|{upos}",
        f"s4={w[-4:]}|{upos}",
        f"s5={w[-5:]}|{upos}",
        f"p2={w[:2]}|{upos}",
        f"dbl={dbl_ing}|{dbl_ed}|{upos}",
        f"len={min(len(w), 12)}|{upos}",
    ]


class CorticalGrammarModel:
    """Multi-column sparse-SDR cortical grammar reader trained on UD CoNLL-U + offline tutor."""

    def __init__(
        self,
        *,
        sdr_bits: int = DEFAULT_SDR_BITS,
        bits_per_feat: int = 2,
        pos_column: CorticalSDRColumn | None = None,
        pred_column: CorticalSDRColumn | None = None,
        role_column: CorticalSDRColumn | None = None,
        span_column: CorticalSDRColumn | None = None,
        lemma_column: CorticalSDRColumn | None = None,
        lemma_map: dict[str, str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.sdr_bits = int(sdr_bits)
        self.bits_per_feat = int(bits_per_feat)
        self.pos_column = pos_column or CorticalSDRColumn(UPOS_LABELS, sdr_bits=sdr_bits, bits_per_feat=bits_per_feat)
        self.pred_column = pred_column or CorticalSDRColumn(PRED_LABELS, sdr_bits=sdr_bits, bits_per_feat=bits_per_feat)
        self.role_column = role_column or CorticalSDRColumn(ROLE_LABELS, sdr_bits=sdr_bits, bits_per_feat=bits_per_feat)
        self.span_column = span_column or CorticalSDRColumn(SPAN_LABELS, sdr_bits=sdr_bits, bits_per_feat=bits_per_feat)
        self.lemma_column = lemma_column
        # Maps "form_lower|UPOS" -> base lemma learned directly from UD train & tutor examples
        self.lemma_map: dict[str, str] = dict(lemma_map or {})
        self.metadata: dict[str, Any] = dict(metadata or {})

    def lemmatize(self, form: str, upos: str = "VERB") -> str:
        """Return base English lemma via Column 5 (UD-learned sparse SDR + observed irregulars)."""
        w = form.lower().strip(".,;:!?\"'()[]{}")
        if not w:
            return w
        key = f"{w}|{upos}"
        if key in self.lemma_map:
            return self.lemma_map[key]
        if f"{w}|ANY" in self.lemma_map:
            return self.lemma_map[f"{w}|ANY"]
        if self.lemma_column is not None:
            script, _ = self.lemma_column.predict(_lemma_features(w, upos))
            out = _apply_lemma_script(w, script)
            if out:
                return out
        return _simple_stem(w)

    def train_from_conllu(
        self,
        sentences: Sequence[UDSentence],
        *,
        tutor_aligned: Sequence[dict[str, Any]] | None = None,
        tutor_weight: float = 2.4,
        epochs: int = 8,
        batch_size: int = 1024,
        role_window: int = 20,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Train cortical SDR columns from gold UD CoNLL-U sentences + optional offline tutor examples."""
        t0 = time.perf_counter()

        # 1. Column 1: UPOS
        pos_feats: list[list[str]] = []
        pos_gold: list[str] = []
        for sent in sentences:
            forms = [t.form for t in sent.tokens]
            for i, tok in enumerate(sent.tokens):
                pos_feats.append(extract_pos_features(forms, i))
                pos_gold.append(tok.upos)
        pos_stats = self.pos_column.fit(
            pos_feats,
            pos_gold,
            epochs=epochs,
            batch_size=batch_size,
            lr=0.06,
            l2=2.0e-4,
            balance_power=0.25,
            seed=seed,
        )

        # 2. Column 2: Predicate & Voice (UD + Tutor-annotated Wikipedia clauses & copular attributes)
        pred_feats: list[list[str]] = []
        pred_gold: list[str] = []
        pred_weights: list[float] = []
        for sent in sentences:
            forms = [t.form for t in sent.tokens]
            upos = [t.upos for t in sent.tokens]
            g_preds = extract_gold_predicates(sent)
            for i, lbl in enumerate(g_preds):
                pred_feats.append(extract_pred_features(forms, upos, i))
                pred_gold.append(lbl)
                pred_weights.append(1.6 if lbl == "PRED_PASSIVE" else 1.0)

        # Precompute predicted UPOS once for aligned tutor Wikipedia sentences
        tutor_parsed: list[tuple[list[str], list[str], list[str], list[dict[str, Any]]]] = []
        if tutor_aligned:
            for rec in tutor_aligned:
                t_forms = list(rec["forms"])
                t_upos = self.predict_upos(t_forms)
                t_preds = ["NONE"] * len(t_forms)
                for pr in rec["predicates"]:
                    pi = int(pr["pred_idx"])
                    if 0 <= pi < len(t_forms):
                        t_preds[pi] = str(pr.get("voice", "PRED_ACTIVE"))
                tutor_parsed.append((t_forms, t_upos, t_preds, list(rec["predicates"])))
                for i, lbl in enumerate(t_preds):
                    if lbl != "NONE" or t_upos[i] in {"VERB", "ADJ", "NOUN"}:
                        pred_feats.append(extract_pred_features(t_forms, t_upos, i))
                        pred_gold.append(lbl)
                        pred_weights.append(tutor_weight if lbl != "NONE" else 0.7)

        pred_stats = self.pred_column.fit(
            pred_feats,
            pred_gold,
            sample_weights=pred_weights,
            epochs=epochs,
            batch_size=batch_size,
            lr=0.06,
            l2=2.5e-4,
            balance_power=0.35,
            seed=seed + 1,
        )

        # 3. Column 3: Predicate-Relative Semantic Roles (with Level-2 chunk compression + tutor examples)
        role_feats: list[list[str]] = []
        role_gold: list[str] = []
        role_weights: list[float] = []
        for sent in sentences:
            forms = [t.form for t in sent.tokens]
            upos = [t.upos for t in sent.tokens]
            g_preds = extract_gold_predicates(sent)
            n_tok = len(forms)
            for p_idx, p_lbl in enumerate(g_preds):
                if p_lbl == "NONE":
                    continue
                g_roles = extract_gold_roles(sent, p_idx)
                is_pass = p_lbl == "PRED_PASSIVE"
                lo = max(0, p_idx - role_window)
                hi = min(n_tok, p_idx + role_window + 1)
                for i in range(lo, hi):
                    if i == p_idx:
                        continue
                    r_lbl = g_roles.get(i, "NONE")
                    if upos[i] == "PUNCT" and r_lbl == "NONE":
                        continue
                    role_feats.append(extract_role_features(forms, upos, g_preds, p_idx, i))
                    role_gold.append(r_lbl)
                    w = 2.0 if is_pass else 1.0
                    if is_pass and r_lbl in {"AGENT", "PATIENT"}:
                        w = 3.2
                    elif r_lbl == "NEGATION":
                        w = 2.0
                    role_weights.append(w)

        for t_forms, t_upos, t_preds, prec_list in tutor_parsed:
            n_tok = len(t_forms)
            for pr in prec_list:
                p_idx = int(pr["pred_idx"])
                if not (0 <= p_idx < n_tok):
                    continue
                g_roles_t: dict[int, str] = {}
                s_rng = pr.get("subject_range")
                o_rng = pr.get("object_range")
                ob_rng = pr.get("oblique_range")
                if s_rng is not None:
                    g_roles_t[int(s_rng[1])] = "AGENT"
                if o_rng is not None:
                    o_head = int(o_rng[1])
                    if o_head != p_idx and o_head not in g_roles_t:
                        g_roles_t[o_head] = "PATIENT"
                if ob_rng is not None:
                    ob_head = int(ob_rng[1])
                    if ob_head != p_idx and ob_head not in g_roles_t:
                        g_roles_t[ob_head] = "OBLIQUE"
                lo = max(0, p_idx - role_window)
                hi = min(n_tok, p_idx + role_window + 1)
                for i in range(lo, hi):
                    if i == p_idx or t_upos[i] == "PUNCT":
                        continue
                    r_lbl = g_roles_t.get(i, "NONE")
                    role_feats.append(extract_role_features(t_forms, t_upos, t_preds, p_idx, i))
                    role_gold.append(r_lbl)
                    role_weights.append(tutor_weight if r_lbl != "NONE" else 0.75)

        role_stats = self.role_column.fit(
            role_feats,
            role_gold,
            sample_weights=role_weights,
            epochs=epochs,
            batch_size=batch_size,
            lr=0.06,
            l2=2.5e-4,
            balance_power=0.35,
            seed=seed + 2,
        )

        # 4. Column 4: Learned Nominal-Phrase Span Attachment (UD + Tutor multi-word Wikipedia spans)
        span_feats: list[list[str]] = []
        span_gold: list[str] = []
        for sent in sentences:
            forms = [t.form for t in sent.tokens]
            upos = [t.upos for t in sent.tokens]
            by_id = {t.id: t for t in sent.tokens}
            n_tok = len(forms)
            for h, h_tok in enumerate(sent.tokens):
                if h_tok.upos not in {"NOUN", "PROPN", "NUM"}:
                    continue
                for j in range(max(0, h - 3), min(n_tok, h + 3)):
                    if j == h:
                        continue
                    if upos[j] in {"PUNCT", "VERB", "AUX", "SCONJ", "CCONJ"}:
                        continue
                    attached = _is_local_np_descendant(by_id, sent.tokens[j], h_tok.id)
                    span_feats.append(extract_span_features(forms, upos, h, j))
                    span_gold.append("ATTACH_HEAD" if attached else "NO_ATTACH")

        for t_forms, t_upos, _, prec_list in tutor_parsed:
            n_tok = len(t_forms)
            for pr in prec_list:
                for rng in (pr.get("subject_range"), pr.get("object_range"), pr.get("oblique_range")):
                    if rng is None:
                        continue
                    lo_r, hi_r = int(rng[0]), int(rng[1])
                    if not (0 <= lo_r <= hi_r < n_tok):
                        continue
                    h = hi_r
                    for j in range(max(0, h - 3), min(n_tok, h + 3)):
                        if j == h or t_upos[j] in {"PUNCT", "VERB", "AUX", "SCONJ", "CCONJ"}:
                            continue
                        span_feats.append(extract_span_features(t_forms, t_upos, h, j))
                        span_gold.append("ATTACH_HEAD" if lo_r <= j <= hi_r else "NO_ATTACH")

        span_stats = self.span_column.fit(
            span_feats,
            span_gold,
            epochs=max(5, epochs - 2),
            batch_size=batch_size,
            lr=0.06,
            l2=2.0e-4,
            balance_power=0.30,
            seed=seed + 3,
        )

        # 5. Column 5: UD-Learned Sparse-SDR Lemmatizer (zero hand-written irregular lists!)
        raw_lemma: list[tuple[list[str], str]] = []
        lemma_counts: dict[str, Counter[str]] = defaultdict(Counter)
        for sent in sentences:
            for t in sent.tokens:
                if t.upos not in {"VERB", "AUX", "NOUN", "ADJ"}:
                    continue
                if not (t.form.isalpha() and t.lemma.isalpha()):
                    continue
                fl, ll = t.form.lower(), t.lemma.lower()
                lemma_counts[f"{fl}|{t.upos}"][ll] += 1
                lemma_counts[f"{fl}|ANY"][ll] += 1
                sc = _compute_lemma_script(fl, ll)
                if sc != "IRREG":
                    raw_lemma.append((_lemma_features(fl, t.upos), sc))

        for t_forms, t_upos, _, prec_list in tutor_parsed:
            for pr in prec_list:
                pi = int(pr["pred_idx"])
                al = str(pr.get("action_lemma", "")).strip().lower()
                if 0 <= pi < len(t_forms) and al.isalpha() and t_forms[pi].isalpha():
                    fl = t_forms[pi].lower()
                    lemma_counts[f"{fl}|{t_upos[pi]}"][al] += 2
                    lemma_counts[f"{fl}|ANY"][al] += 2

        top_lscripts = {s for s, _ in Counter(lbl for _, lbl in raw_lemma).most_common(40)} or {"DROP0+"}
        self.lemma_column = CorticalSDRColumn(
            sorted(top_lscripts), sdr_bits=min(self.sdr_bits, 16_384), bits_per_feat=2
        )
        lemma_stats = self.lemma_column.fit(
            [f for f, s in raw_lemma if s in top_lscripts],
            [s for _, s in raw_lemma if s in top_lscripts],
            epochs=max(5, epochs - 2),
            batch_size=batch_size,
            lr=0.06,
            l2=2.0e-4,
            balance_power=0.30,
            seed=seed + 4,
        )
        # Keep observed (form, upos) -> lemma pairs from UD + tutor (handles all irregulars & rare verbs)
        self.lemma_map = {
            k: cnt.most_common(1)[0][0]
            for k, cnt in lemma_counts.items()
            if sum(cnt.values()) >= 1
        }

        elapsed = time.perf_counter() - t0
        self.metadata = {
            "train_sentences": len(sentences),
            "tutor_sentences": len(tutor_parsed),
            "sdr_bits": self.sdr_bits,
            "bits_per_feat": self.bits_per_feat,
            "epochs": epochs,
            "elapsed_seconds": round(elapsed, 2),
            "num_lemma_entries": len(self.lemma_map),
            "pos_stats": pos_stats,
            "pred_stats": pred_stats,
            "role_stats": role_stats,
            "span_stats": span_stats,
            "lemma_stats": lemma_stats,
        }
        return self.metadata

    # -- Inference ---------------------------------------------------------

    def predict_upos(self, forms: Sequence[str]) -> list[str]:
        return [self.pos_column.predict(extract_pos_features(forms, i))[0] for i in range(len(forms))]

    def predict_predicates(self, forms: Sequence[str], upos: Sequence[str]) -> list[tuple[str, float]]:
        return [self.pred_column.predict(extract_pred_features(forms, upos, i)) for i in range(len(forms))]

    def expand_span(self, forms: Sequence[str], upos: Sequence[str], head_idx: int) -> str:
        """Expand a predicted head token into its contiguous noun-phrase span via Column 4."""
        if upos[head_idx] == "PRON":
            return forms[head_idx]
        n = len(forms)
        left = head_idx
        for j in range(head_idx - 1, max(-1, head_idx - 4), -1):
            if upos[j] in {"PUNCT", "VERB", "AUX", "ADP", "SCONJ", "CCONJ", "DET"}:
                break
            lbl, prob = self.span_column.predict(extract_span_features(forms, upos, head_idx, j))
            if lbl == "ATTACH_HEAD" and prob >= 0.50:
                left = j
            else:
                break
        right = head_idx
        for j in range(head_idx + 1, min(n, head_idx + 3)):
            if upos[j] in {"PUNCT", "VERB", "AUX", "ADP", "SCONJ", "CCONJ", "DET"}:
                break
            lbl, prob = self.span_column.predict(extract_span_features(forms, upos, head_idx, j))
            if lbl == "ATTACH_HEAD" and prob >= 0.48:
                right = j
            else:
                break
        span_toks = list(forms[left : right + 1])
        # Strip leading articles if any slipped in
        while len(span_toks) > 1 and span_toks[0].lower() in _LEADING_ARTICLES:
            span_toks = span_toks[1:]
        return _detokenize(span_toks)

    def parse_sentence(self, text: str, *, role_window: int = 20) -> tuple[list[str], list[str], list[ClauseAnalysis]]:
        """Run all learned cortical columns on a sentence and return extracted clauses."""
        forms = tokenize_sentence(text)
        if not forms:
            return [], [], []
        return self.parse_tokens(forms, role_window=role_window)

    def parse_tokens(
        self,
        forms: Sequence[str],
        *,
        role_window: int = 20,
    ) -> tuple[list[str], list[str], list[ClauseAnalysis]]:
        """Run all 4 learned cortical columns on pre-tokenized words."""
        forms_list = list(forms)
        upos = self.predict_upos(forms_list)
        pred_out = self.predict_predicates(forms_list, upos)
        pred_labels = [lbl for lbl, _ in pred_out]
        n = len(forms_list)

        # Fallback: if no predicate fired on a non-trivial sentence, pick the highest-prob
        # VERB or AUX-adjacent content token (helps very short headlines/questions).
        pred_indices = [i for i, lbl in enumerate(pred_labels) if lbl != "NONE"]
        if not pred_indices:
            best_i = -1
            best_p = 0.0
            best_lbl = "PRED_ACTIVE"
            for i in range(n):
                if upos[i] not in {"VERB", "ADJ", "NOUN"}:
                    continue
                probs = self.pred_column.predict_probs(extract_pred_features(forms_list, upos, i))
                p_act = float(probs[self.pred_column.label_to_idx["PRED_ACTIVE"]])
                p_pas = float(probs[self.pred_column.label_to_idx["PRED_PASSIVE"]])
                p_tot = p_act + p_pas
                if p_tot > best_p:
                    best_p = p_tot
                    best_i = i
                    best_lbl = "PRED_PASSIVE" if p_pas > p_act else "PRED_ACTIVE"
            if best_i >= 0 and best_p >= 0.20:
                pred_labels[best_i] = best_lbl
                pred_out[best_i] = (best_lbl, best_p)
                pred_indices = [best_i]

        idx_agent = self.role_column.label_to_idx["AGENT"]
        idx_patient = self.role_column.label_to_idx["PATIENT"]
        idx_oblique = self.role_column.label_to_idx["OBLIQUE"]
        idx_neg = self.role_column.label_to_idx["NEGATION"]
        idx_link = self.role_column.label_to_idx["CLAUSE_LINK"]

        clauses: list[ClauseAnalysis] = []
        for p_idx in pred_indices:
            voice, v_conf = pred_out[p_idx]
            lo = max(0, p_idx - role_window)
            hi = min(n, p_idx + role_window + 1)

            best_agent: tuple[int, float] | None = None
            best_patient: tuple[int, float] | None = None
            oblique_hits: list[tuple[int, float, str]] = []
            neg_hit: tuple[int, float] | None = None
            link_hit: tuple[int, float] | None = None

            for i in range(lo, hi):
                if i == p_idx or upos[i] == "PUNCT":
                    continue
                probs = self.role_column.predict_probs(extract_role_features(forms_list, upos, pred_labels, p_idx, i))
                best_c = int(probs.argmax())
                lbl = self.role_column.labels[best_c]
                prob = float(probs[best_c])
                low_i = forms_list[i].lower()

                if lbl == "AGENT" and low_i not in _NON_HEAD_PRONOUNS and prob >= 0.35:
                    if best_agent is None or prob > best_agent[1]:
                        best_agent = (i, prob)
                elif lbl == "PATIENT" and low_i not in _NON_HEAD_PRONOUNS and prob >= 0.35:
                    if best_patient is None or prob > best_patient[1]:
                        best_patient = (i, prob)
                elif lbl == "OBLIQUE" and prob >= 0.36:
                    prep, _ = _nearest_left_prep(forms_list, upos, i)
                    oblique_hits.append((i, prob, "" if prep == "NONE" else prep))
                elif lbl == "NEGATION" and prob >= 0.45:
                    if neg_hit is None or prob > neg_hit[1]:
                        neg_hit = (i, prob)
                elif lbl == "CLAUSE_LINK" and prob >= 0.45:
                    if link_hit is None or prob > link_hit[1]:
                        link_hit = (i, prob)
                else:
                    # Secondary threshold check for NEGATION & AGENT when NONE barely won
                    if float(probs[idx_neg]) >= 0.42 and (neg_hit is None or float(probs[idx_neg]) > neg_hit[1]):
                        neg_hit = (i, float(probs[idx_neg]))
                    if (
                        best_agent is None
                        and low_i not in _NON_HEAD_PRONOUNS
                        and upos[i] in {"NOUN", "PROPN", "PRON"}
                        and float(probs[idx_agent]) >= 0.32
                    ):
                        best_agent = (i, float(probs[idx_agent]))
                    if (
                        best_patient is None
                        and low_i not in _NON_HEAD_PRONOUNS
                        and upos[i] in {"NOUN", "PROPN", "PRON"}
                        and float(probs[idx_patient]) >= 0.32
                    ):
                        best_patient = (i, float(probs[idx_patient]))
                    if float(probs[idx_link]) >= 0.50 and link_hit is None and upos[i] == "SCONJ":
                        link_hit = (i, float(probs[idx_link]))
                    if float(probs[idx_oblique]) >= 0.35 and upos[i] in {"NOUN", "PROPN", "NUM"}:
                        prep, _ = _nearest_left_prep(forms_list, upos, i)
                        if prep != "NONE":
                            oblique_hits.append((i, float(probs[idx_oblique]), prep))

            # Avoid assigning the exact same head token to both AGENT and PATIENT
            if best_agent is not None and best_patient is not None and best_agent[0] == best_patient[0]:
                if best_agent[1] >= best_patient[1]:
                    best_patient = None
                else:
                    best_agent = None

            # Copular detection (predicate is NOUN/ADJ/PROPN preceded by AUX)
            is_copular = False
            cop_aux = ""
            if upos[p_idx] in {"NOUN", "ADJ", "PROPN"}:
                for k in range(max(0, p_idx - 4), p_idx):
                    if upos[k] == "AUX":
                        is_copular = True
                        cop_aux = forms_list[k].lower()
                        break

            # Build clean spans using Column 4
            agent_span = self.expand_span(forms_list, upos, best_agent[0]) if best_agent is not None else ""
            patient_span = self.expand_span(forms_list, upos, best_patient[0]) if best_patient is not None else ""
            if is_copular and not patient_span:
                # For quantitative copular ADJ predicates ("is 330 metres tall"), grab left measure phrase
                if upos[p_idx] == "ADJ" and p_idx >= 2 and upos[p_idx - 1] in {"NOUN", "NUM"}:
                    m_span = self.expand_span(forms_list, upos, p_idx - 1)
                    if m_span and any(ch.isdigit() for ch in m_span):
                        patient_span = m_span
                if not patient_span:
                    patient_span = self.expand_span(forms_list, upos, p_idx)

            # Deduplicate obliques (skip any token already inside agent/patient span)
            used_heads = {
                x[0] for x in (best_agent, best_patient) if x is not None
            }
            obliques: list[tuple[str, str]] = []
            seen_ob_spans: set[str] = set()
            for o_idx, _, prep in sorted(oblique_hits, key=lambda item: item[0]):
                if o_idx in used_heads:
                    continue
                ospan = self.expand_span(forms_list, upos, o_idx)
                key = f"{prep}|{ospan.lower()}"
                if ospan and key not in seen_ob_spans:
                    seen_ob_spans.add(key)
                    obliques.append((prep, ospan))

            pred_form = forms_list[p_idx]
            pred_lemma = self.lemmatize(pred_form, upos[p_idx])
            clauses.append(
                ClauseAnalysis(
                    predicate_idx=p_idx,
                    predicate=pred_form,
                    predicate_stem=pred_lemma,
                    voice=voice,
                    voice_confidence=round(v_conf, 4),
                    agent_idx=best_agent[0] if best_agent is not None else None,
                    agent_span=agent_span,
                    agent_upos=upos[best_agent[0]] if best_agent is not None else "",
                    patient_idx=best_patient[0] if best_patient is not None else None,
                    patient_span=patient_span,
                    patient_upos=upos[best_patient[0]] if best_patient is not None else "",
                    obliques=obliques,
                    negated=neg_hit is not None,
                    negation_token=forms_list[neg_hit[0]] if neg_hit is not None else "",
                    clause_link=forms_list[link_hit[0]].lower() if link_hit is not None else "",
                    is_copular=is_copular,
                    copular_aux=cop_aux,
                )
            )
        return forms_list, upos, clauses

    # -- Evaluation on Held-Out Gold UD Split ------------------------------

    def evaluate_conllu(self, sentences: Sequence[UDSentence]) -> dict[str, Any]:
        """Evaluate all 4 learned cortical columns strictly on held-out UD CoNLL-U sentences."""
        pos_correct = 0
        pos_total = 0

        pred_tp: Counter[str] = Counter()
        pred_fp: Counter[str] = Counter()
        pred_fn: Counter[str] = Counter()

        role_tp: Counter[str] = Counter()
        role_fp: Counter[str] = Counter()
        role_fn: Counter[str] = Counter()

        span_tp = 0
        span_fp = 0
        span_fn = 0

        for sent in sentences:
            forms = [t.form for t in sent.tokens]
            gold_upos = [t.upos for t in sent.tokens]
            pred_upos = self.predict_upos(forms)

            for g, p in zip(gold_upos, pred_upos):
                pos_total += 1
                if g == p:
                    pos_correct += 1

            gold_preds = extract_gold_predicates(sent)
            # Use *predicted* UPOS (end-to-end realistic evaluation, zero gold leakage!)
            pred_preds = [lbl for lbl, _ in self.predict_predicates(forms, pred_upos)]
            for g, p in zip(gold_preds, pred_preds):
                if g == p:
                    if g != "NONE":
                        pred_tp[g] += 1
                else:
                    if p != "NONE":
                        pred_fp[p] += 1
                    if g != "NONE":
                        pred_fn[g] += 1

            # Evaluate role column on gold predicates using predicted UPOS & predicted voice
            n_tok = len(forms)
            for p_idx, g_plbl in enumerate(gold_preds):
                if g_plbl == "NONE":
                    continue
                g_roles = extract_gold_roles(sent, p_idx)
                eff_preds = list(pred_preds)
                if eff_preds[p_idx] == "NONE":
                    eff_preds[p_idx] = g_plbl
                lo = max(0, p_idx - 14)
                hi = min(n_tok, p_idx + 15)
                for i in range(lo, hi):
                    if i == p_idx or pred_upos[i] == "PUNCT":
                        continue
                    g_r = g_roles.get(i, "NONE")
                    p_r, _ = self.role_column.predict(extract_role_features(forms, pred_upos, eff_preds, p_idx, i))
                    if g_r == p_r:
                        if g_r != "NONE":
                            role_tp[g_r] += 1
                    else:
                        if p_r != "NONE":
                            role_fp[p_r] += 1
                        if g_r != "NONE":
                            role_fn[g_r] += 1

            # Evaluate span attachment column
            by_id = {t.id: t for t in sent.tokens}
            for h, h_tok in enumerate(sent.tokens):
                if h_tok.upos not in {"NOUN", "PROPN", "NUM"}:
                    continue
                for j in range(max(0, h - 3), min(n_tok, h + 3)):
                    if j == h or pred_upos[j] in {"PUNCT", "VERB", "AUX", "SCONJ", "CCONJ"}:
                        continue
                    g_att = _is_local_np_descendant(by_id, sent.tokens[j], h_tok.id)
                    p_lbl, _ = self.span_column.predict(extract_span_features(forms, pred_upos, h, j))
                    p_att = p_lbl == "ATTACH_HEAD"
                    if g_att and p_att:
                        span_tp += 1
                    elif p_att and not g_att:
                        span_fp += 1
                    elif g_att and not p_att:
                        span_fn += 1

        def _prf(tp: int, fp: int, fn: int) -> dict[str, float]:
            prec = tp / max(1, tp + fp)
            rec = tp / max(1, tp + fn)
            f1 = (2 * prec * rec) / max(1e-9, prec + rec)
            return {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4), "support": float(tp + fn)}

        pred_metrics = {
            lbl: _prf(pred_tp[lbl], pred_fp[lbl], pred_fn[lbl])
            for lbl in ("PRED_ACTIVE", "PRED_PASSIVE")
        }
        pred_all = _prf(
            pred_tp["PRED_ACTIVE"] + pred_tp["PRED_PASSIVE"],
            pred_fp["PRED_ACTIVE"] + pred_fp["PRED_PASSIVE"],
            pred_fn["PRED_ACTIVE"] + pred_fn["PRED_PASSIVE"],
        )

        role_metrics = {
            lbl: _prf(role_tp[lbl], role_fp[lbl], role_fn[lbl])
            for lbl in ("AGENT", "PATIENT", "OBLIQUE", "NEGATION", "CLAUSE_LINK")
        }
        role_micro = _prf(sum(role_tp.values()), sum(role_fp.values()), sum(role_fn.values()))

        return {
            "sentences": len(sentences),
            "tokens": pos_total,
            "upos_accuracy": round(pos_correct / max(1, pos_total), 4),
            "predicate_micro": pred_all,
            "predicate_by_voice": pred_metrics,
            "role_micro": role_micro,
            "role_by_label": role_metrics,
            "span_attachment": _prf(span_tp, span_fp, span_fn),
        }

    # -- Persistence (.npz) ------------------------------------------------

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, Any] = {
            "pos_w": self.pos_column.permanences,
            "pos_b": self.pos_column.bias,
            "pred_w": self.pred_column.permanences,
            "pred_b": self.pred_column.bias,
            "role_w": self.role_column.permanences,
            "role_b": self.role_column.bias,
            "span_w": self.span_column.permanences,
            "span_b": self.span_column.bias,
        }
        meta_obj: dict[str, Any] = {
            "sdr_bits": self.sdr_bits,
            "bits_per_feat": self.bits_per_feat,
            "lemma_map": self.lemma_map,
            "metadata": self.metadata,
        }
        if self.lemma_column is not None:
            arrays["lemma_w"] = self.lemma_column.permanences
            arrays["lemma_b"] = self.lemma_column.bias
            meta_obj["lemma_labels"] = list(self.lemma_column.labels)
        arrays["meta"] = np.array([json.dumps(meta_obj)])
        np.savez_compressed(p, **arrays)
        return p

    @classmethod
    def load(cls, path: str | Path) -> CorticalGrammarModel:
        p = Path(path)
        with np.load(p, allow_pickle=False) as data:
            cfg = json.loads(str(data["meta"][0]))
            sdr_bits = int(cfg["sdr_bits"])
            bits_per_feat = int(cfg["bits_per_feat"])
            lemma_col = (
                CorticalSDRColumn(
                    cfg["lemma_labels"],
                    sdr_bits=int(data["lemma_w"].shape[0]),
                    bits_per_feat=bits_per_feat,
                    permanences=data["lemma_w"],
                    bias=data["lemma_b"],
                )
                if "lemma_w" in data and "lemma_labels" in cfg
                else None
            )
            return cls(
                sdr_bits=sdr_bits,
                bits_per_feat=bits_per_feat,
                pos_column=CorticalSDRColumn(
                    UPOS_LABELS,
                    sdr_bits=sdr_bits,
                    bits_per_feat=bits_per_feat,
                    permanences=data["pos_w"],
                    bias=data["pos_b"],
                ),
                pred_column=CorticalSDRColumn(
                    PRED_LABELS,
                    sdr_bits=sdr_bits,
                    bits_per_feat=bits_per_feat,
                    permanences=data["pred_w"],
                    bias=data["pred_b"],
                ),
                role_column=CorticalSDRColumn(
                    ROLE_LABELS,
                    sdr_bits=sdr_bits,
                    bits_per_feat=bits_per_feat,
                    permanences=data["role_w"],
                    bias=data["role_b"],
                ),
                span_column=CorticalSDRColumn(
                    SPAN_LABELS,
                    sdr_bits=sdr_bits,
                    bits_per_feat=bits_per_feat,
                    permanences=data["span_w"],
                    bias=data["span_b"],
                ),
                lemma_column=lemma_col,
                lemma_map=cfg.get("lemma_map", {}),
                metadata=cfg.get("metadata", {}),
            )

    @classmethod
    def discover_default(cls) -> Path | None:
        for cand in _DEFAULT_MODEL_PATHS:
            if cand.exists():
                return cand
        return None


# ---------------------------------------------------------------------------
# Level-2 Sparse Character 3-Gram SDR Orthographic Grounding (0 Rules)
# ---------------------------------------------------------------------------


class OrthographicSDRIndex:
    """Noise-tolerant sparse character 3-gram SDR column over stored concept labels.

    Allows cortical mention grounding to recognize slight spelling, punctuation, or
    plural variations (e.g. ``"JK rowlings"`` -> ``"j_k_rowling"``) in ~15 ms across
    280k+ concepts using pure sparse SDR overlap — zero hand-written spelling rules.
    """

    def __init__(self, labels: Sequence[str], *, sdr_bits: int = 16_384) -> None:
        self.labels = tuple(labels)
        self.sdr_bits = int(sdr_bits)
        n = len(self.labels)
        if n == 0:
            self._mat = sparse.csr_matrix((0, self.sdr_bits), dtype=np.float32)
            return

        indptr = np.empty(n + 1, dtype=np.int64)
        indptr[0] = 0
        chunks: list[list[int]] = []
        total_nnz = 0
        for i, lbl in enumerate(self.labels):
            cols = self._encode_bits(lbl)
            chunks.append(cols)
            total_nnz += len(cols)
            indptr[i + 1] = total_nnz

        indices = np.empty(total_nnz, dtype=np.int32)
        pos = 0
        for cols in chunks:
            ln = len(cols)
            indices[pos : pos + ln] = cols
            pos += ln
        lengths = np.maximum(1.0, np.diff(indptr).astype(np.float32))
        data = np.repeat(1.0 / np.sqrt(lengths), np.diff(indptr))
        self._mat = sparse.csr_matrix((data, indices, indptr), shape=(n, self.sdr_bits), dtype=np.float32)

    def _encode_bits(self, text: str) -> list[int]:
        clean = "".join(ch for ch in text.lower() if ch.isalnum())
        if not clean:
            return []
        if len(clean) < 3:
            return [zlib.crc32(clean.encode()) % self.sdr_bits]
        padded = f"^{clean}$"
        return sorted({zlib.crc32(padded[i : i + 3].encode()) % self.sdr_bits for i in range(len(padded) - 2)})

    def match(
        self,
        phrase: str,
        *,
        min_score: float = 0.78,
        min_margin: float = 0.06,
        min_chars: int = 4,
    ) -> tuple[str, float] | None:
        """Return ``(concept_id, score)`` if ``phrase`` clearly matches one stored label."""
        if not self.labels:
            return None
        clean = "".join(ch for ch in phrase.lower() if ch.isalnum())
        if len(clean) < min_chars:
            return None
        bits = self._encode_bits(clean)
        if not bits:
            return None
        qv = np.zeros(self.sdr_bits, dtype=np.float32)
        qv[bits] = 1.0 / math.sqrt(len(bits))
        scores = np.asarray(self._mat @ qv, dtype=np.float32)
        if scores.size == 0:
            return None
        if scores.size == 1:
            sc0 = float(scores[0])
            return (self.labels[0], round(sc0, 4)) if sc0 >= min_score else None
        top2 = np.argpartition(scores, -2)[-2:]
        top2 = top2[np.argsort(-scores[top2])]
        best_i, second_i = int(top2[0]), int(top2[1])
        best_sc, second_sc = float(scores[best_i]), float(scores[second_i])
        if best_sc < min_score:
            return None
        if best_sc < 0.96 and (best_sc - second_sc) < min_margin:
            return None
        return self.labels[best_i], round(best_sc, 4)


# ---------------------------------------------------------------------------
# Decaying Cortical Reading STM & Multi-Paragraph Stage 3 Event Frames
# ---------------------------------------------------------------------------


@dataclass
class PronounResolution:
    """Transparent record of a cross-sentence pronoun resolved from ReadingSTM."""

    sentence_idx: int
    role: str
    pronoun: str
    resolved_to: str
    salience: float


@dataclass
class _STMEntity:
    canonical: str
    upos: str  # PROPN, NOUN, NUM
    salience: float
    last_role: str  # AGENT, PATIENT, OBLIQUE
    last_sentence: int
    is_plural: bool = False
    gender_hint: str = ""  # "", "fem", "masc", "neut"


class ReadingSTM:
    """Decaying cortical working memory for cross-sentence entity & pronoun tracking."""

    def __init__(self, *, decay: float = 0.78) -> None:
        self.decay = float(decay)
        self.entities: dict[str, _STMEntity] = {}

    def step_sentence(self) -> None:
        for ent in self.entities.values():
            ent.salience *= self.decay

    def observe(
        self,
        span: str,
        *,
        upos: str,
        role: str,
        sentence_idx: int,
    ) -> None:
        clean = span.strip()
        if not clean:
            return
        low = clean.lower()
        if low in _RESOLVABLE_PRON or low in _WH_WORDS or low in _NON_HEAD_PRONOUNS:
            return
        role_boost = {"AGENT": 1.0, "PATIENT": 0.72, "OBLIQUE": 0.48}.get(role, 0.5)
        is_plural = low.endswith("s") and not low.endswith("ss") and upos == "NOUN"
        existing = self.entities.get(low)
        has_digit = any(ch.isdigit() for ch in clean)
        inanimate_oblique = role == "OBLIQUE" or has_digit
        if existing is not None:
            existing.salience = min(2.0, existing.salience + role_boost)
            existing.last_role = role
            existing.last_sentence = sentence_idx
            if upos == "PROPN" and not inanimate_oblique:
                existing.upos = "PROPN"
        else:
            self.entities[low] = _STMEntity(
                canonical=clean,
                upos=upos or "NOUN",
                salience=role_boost,
                last_role=role,
                last_sentence=sentence_idx,
                is_plural=is_plural,
                gender_hint="neut" if inanimate_oblique else "",
            )

    def resolve_pronoun(
        self,
        pronoun: str,
        *,
        role: str,
        sentence_idx: int,
        exclude: str = "",
    ) -> tuple[str, float] | None:
        low = pronoun.lower()
        if low not in _RESOLVABLE_PRON or not self.entities:
            return None
        excl_low = exclude.strip().lower()
        want_fem = low in _FEM_PRON
        want_masc = low in _MASC_PRON
        want_neut = low in _NEUTER_PRON
        want_plur = low in _PLURAL_PRON

        best: tuple[_STMEntity, float] | None = None
        for key, ent in self.entities.items():
            if key == excl_low:
                continue
            score = ent.salience
            # Recency bias
            age = max(0, sentence_idx - ent.last_sentence)
            if age == 0:
                score *= 1.10
            elif age == 1:
                score *= 1.05

            if want_neut:
                # Possessive-prefixed attributes ("its atomic number", "his father") are sub-attributes,
                # never preferred over the discourse topic entity ("Radium") as the antecedent of "it".
                first_w = ent.canonical.split()[0].lower() if ent.canonical.split() else ""
                if first_w in {"its", "his", "her", "their", "my", "our"}:
                    score *= 0.30
                # Neuter "it" prefers singular nouns & neuter discourse topics (e.g. capitalized "Radium", "Paris")
                if ent.upos == "NOUN" and not ent.is_plural:
                    score *= 1.60
                elif ent.upos == "PROPN":
                    # Only penalize PROPN when it looks like a multi-word person/animate name
                    n_cap = sum(1 for w in ent.canonical.split() if w and w[0].isupper())
                    if ent.gender_hint in {"fem", "masc"} or (n_cap >= 2 and ent.salience < 1.3):
                        score *= 0.45
                    else:
                        score *= 1.15
                if ent.gender_hint in {"fem", "masc"}:
                    score *= 0.15
                elif ent.gender_hint == "neut":
                    score *= 1.4
            elif want_plur:
                if ent.is_plural:
                    score *= 2.0
                else:
                    score *= 0.6
            else:
                # Animate singular ("he"/"she"/"him"/"her") strongly favors PROPN / AGENT over lowercase NOUN patients
                if ent.upos == "PROPN":
                    score *= 1.85
                elif ent.last_role == "AGENT":
                    score *= 1.35
                else:
                    score *= 0.55
                if ent.last_role == "AGENT":
                    score *= 1.30
                if ent.last_role == "OBLIQUE":
                    score *= 0.45
                if want_fem and ent.gender_hint == "fem":
                    score *= 1.7
                elif want_fem and ent.gender_hint in {"masc", "neut"}:
                    score *= 0.15
                elif want_masc and ent.gender_hint == "masc":
                    score *= 1.7
                elif want_masc and ent.gender_hint in {"fem", "neut"}:
                    score *= 0.15
                if ent.is_plural:
                    score *= 0.35

            if best is None or score > best[1]:
                best = (ent, score)

        if best is None:
            return None
        chosen, sc = best
        # Remember bound gender/class consistency for subsequent sentences
        if want_fem and not chosen.gender_hint:
            chosen.gender_hint = "fem"
        elif want_masc and not chosen.gender_hint:
            chosen.gender_hint = "masc"
        elif want_neut and not chosen.gender_hint:
            chosen.gender_hint = "neut"
        chosen.salience = min(2.0, chosen.salience + 0.35)
        return chosen.canonical, round(float(sc), 4)


@dataclass
class ReadEventFrame:
    """One extracted clause bound natively into a Stage 3 65,536-bit Event SDR."""

    event_id: int
    paragraph_idx: int
    sentence_idx: int
    sentence: str
    agent: str
    action: str
    action_stem: str
    patient: str
    obliques: list[tuple[str, str]]
    voice: str
    polarity: int  # +1 affirmed, -1 negated
    negation_token: str
    clause_link: str
    pronoun_resolutions: list[PronounResolution]
    event_sdr: npt.NDArray[np.uint16]
    sdr_roundtrip_verified: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "paragraph_idx": self.paragraph_idx,
            "sentence_idx": self.sentence_idx,
            "sentence": self.sentence,
            "agent": self.agent,
            "action": self.action,
            "patient": self.patient,
            "obliques": [f"{p} {s}".strip() for p, s in self.obliques],
            "voice": "passive" if self.voice == "PRED_PASSIVE" else "active",
            "polarity": self.polarity,
            "polarity_label": "NEGATED" if self.polarity < 0 else "AFFIRMED",
            "negation_token": self.negation_token,
            "clause_link": self.clause_link,
            "pronoun_resolutions": [
                {
                    "pronoun": r.pronoun,
                    "resolved_to": r.resolved_to,
                    "role": r.role,
                    "salience": r.salience,
                }
                for r in self.pronoun_resolutions
            ],
            "sdr_active_bits": int(self.event_sdr.size),
            "sdr_roundtrip_verified": self.sdr_roundtrip_verified,
        }


@dataclass
class ReadingAnswer:
    """0-LLM reading comprehension answer grounded in Stage 3 EventFrames."""

    question: str
    answer: str
    query_type: str  # AGENT, PATIENT, OBLIQUE, POLARITY, TEMPORAL_AFTER, TEMPORAL_BEFORE
    confidence: float
    matched_event_id: int | None
    matched_sentence: str
    sdr_containment: float
    polarity: int
    reasoning_trace: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "query_type": self.query_type,
            "confidence": round(self.confidence, 4),
            "matched_event_id": self.matched_event_id,
            "matched_sentence": self.matched_sentence,
            "sdr_containment": round(self.sdr_containment, 4),
            "polarity": self.polarity,
            "reasoning_trace": self.reasoning_trace,
        }


class CorticalReadingSession:
    """Stateful multi-paragraph reading session binding clauses into Stage 3 SDR EventFrames."""

    def __init__(
        self,
        grammar: CorticalGrammarModel,
        *,
        role_table: RolePermutationTable | None = None,
    ) -> None:
        self.grammar = grammar
        self.role_table = role_table or RolePermutationTable.in_memory(sdr_bits=DEFAULT_SDR_BITS)
        self.stm = ReadingSTM()
        self.events: list[ReadEventFrame] = []
        self.entity_sdrs: dict[str, npt.NDArray[np.uint16]] = {}
        self.action_sdrs: dict[str, npt.NDArray[np.uint16]] = {}
        self._sentence_count = 0

    def _register_entity_sdr(self, text: str) -> npt.NDArray[np.uint16]:
        clean = text.strip()
        if not clean:
            return np.empty(0, dtype=np.uint16)
        if clean not in self.entity_sdrs:
            self.entity_sdrs[clean] = encode_phrase_sdr(clean, sdr_bits=self.role_table.sdr_bits)
        return self.entity_sdrs[clean]

    def _register_action_sdr(self, stem: str) -> npt.NDArray[np.uint16]:
        clean = stem.strip().lower()
        if not clean:
            return np.empty(0, dtype=np.uint16)
        if clean not in self.action_sdrs:
            self.action_sdrs[clean] = encode_phrase_sdr(clean, sdr_bits=self.role_table.sdr_bits)
        return self.action_sdrs[clean]

    def read_passage(self, text: str) -> list[ReadEventFrame]:
        """Read a multi-sentence / multi-paragraph passage into Stage 3 EventFrames (0 LLM)."""
        new_events: list[ReadEventFrame] = []
        sent_pairs = split_paragraphs_and_sentences(text)
        for p_idx, sent_text in sent_pairs:
            s_idx = self._sentence_count
            self._sentence_count += 1
            self.stm.step_sentence()

            _, _, clauses = self.grammar.parse_sentence(sent_text)
            is_question = sent_text.strip().endswith("?")
            sent_subject = ""
            prev_nominal = ""
            _rel_pron = {"who", "whom", "which", "that"}
            for cl_idx, cl in enumerate(clauses):
                resolutions: list[PronounResolution] = []

                agent = cl.agent_span
                patient = cl.patient_span

                # 1. Resolve relative pronouns ("who"/"which"/"that") in declarative clauses
                # back to the current sentence's subject / preceding nominal antecedent.
                if not is_question and agent and agent.lower() in _rel_pron:
                    rel_ant = sent_subject or prev_nominal
                    if rel_ant:
                        resolutions.append(PronounResolution(s_idx, "AGENT", agent, rel_ant, 1.0))
                        agent = rel_ant

                # 2. Resolve personal AGENT pronoun from decaying cortical STM
                if agent and agent.lower() in _RESOLVABLE_PRON:
                    res = self.stm.resolve_pronoun(agent, role="AGENT", sentence_idx=s_idx)
                    if res is not None:
                        resolutions.append(PronounResolution(s_idx, "AGENT", agent, res[0], res[1]))
                        agent = res[0]
                elif agent and agent.lower() not in _rel_pron:
                    self.stm.observe(agent, upos=cl.agent_upos or "NOUN", role="AGENT", sentence_idx=s_idx)
                elif not agent and not is_question and cl.voice != "PRED_PASSIVE":
                    # 3. Inherit sentence subject across coordinated / participial clauses
                    # ("He is famous..., and is known for inventing typography")
                    if cl_idx > 0 and sent_subject:
                        agent = sent_subject
                    elif cl_idx == 0 and self.stm.entities:
                        top_ent = max(self.stm.entities.values(), key=lambda e: e.salience)
                        if top_ent.salience >= 1.2:
                            agent = top_ent.canonical

                if agent and agent.lower() not in _RESOLVABLE_PRON and agent.lower() not in _rel_pron:
                    if not sent_subject:
                        sent_subject = agent
                    prev_nominal = agent

                # Resolve relative or personal PATIENT pronoun
                if not is_question and patient and patient.lower() in _rel_pron:
                    rel_ant = sent_subject if (sent_subject and sent_subject.lower() != agent.lower()) else prev_nominal
                    if rel_ant and rel_ant.lower() != agent.lower():
                        resolutions.append(PronounResolution(s_idx, "PATIENT", patient, rel_ant, 1.0))
                        patient = rel_ant
                if patient and patient.lower() in _RESOLVABLE_PRON:
                    res = self.stm.resolve_pronoun(patient, role="PATIENT", sentence_idx=s_idx, exclude=agent)
                    if res is not None:
                        resolutions.append(PronounResolution(s_idx, "PATIENT", patient, res[0], res[1]))
                        patient = res[0]
                elif patient and patient.lower() not in _rel_pron:
                    self.stm.observe(patient, upos=cl.patient_upos or "NOUN", role="PATIENT", sentence_idx=s_idx)
                    prev_nominal = patient

                # Resolve oblique pronouns & observe oblique entities
                resolved_obliques: list[tuple[str, str]] = []
                for prep, ospan in cl.obliques:
                    if ospan.lower() in _RESOLVABLE_PRON:
                        res = self.stm.resolve_pronoun(ospan, role="OBLIQUE", sentence_idx=s_idx, exclude=agent)
                        if res is not None:
                            resolutions.append(PronounResolution(s_idx, "OBLIQUE", ospan, res[0], res[1]))
                            ospan = res[0]
                    else:
                        self.stm.observe(ospan, upos="NOUN", role="OBLIQUE", sentence_idx=s_idx)
                    resolved_obliques.append((prep, ospan))

                polarity = -1 if cl.negated else 1
                pol_token = "NEGATED" if polarity < 0 else "AFFIRMED"

                # Bind every role natively into a Stage 3 65,536-bit permutation SDR
                fillers: list[tuple[int, npt.NDArray[np.uint16]]] = [
                    (ROLE_ID_ACTION, self._register_action_sdr(cl.predicate_stem)),
                    (ROLE_ID_POLARITY, encode_phrase_sdr(pol_token, sdr_bits=self.role_table.sdr_bits)),
                ]
                if agent:
                    fillers.append((ROLE_ID_AGENT, self._register_entity_sdr(agent)))
                if patient:
                    fillers.append((ROLE_ID_PATIENT, self._register_entity_sdr(patient)))
                if resolved_obliques:
                    ob_str = " ".join(f"{p} {s}".strip() for p, s in resolved_obliques)
                    fillers.append((ROLE_ID_OBLIQUE, self._register_entity_sdr(ob_str)))
                if cl.clause_link:
                    fillers.append((ROLE_ID_CLAUSE_LINK, encode_phrase_sdr(cl.clause_link, sdr_bits=self.role_table.sdr_bits)))

                event_sdr = self.role_table.compose_event_sdr(fillers)

                # Self-verify exact SDR unbinding round-trip for AGENT / PATIENT
                verified = True
                if agent and agent in self.entity_sdrs:
                    ub_ag = self.role_table.unbind(ROLE_ID_AGENT, event_sdr)
                    if self.role_table.containment(self.entity_sdrs[agent], ub_ag) < 0.99:
                        verified = False
                if patient and patient in self.entity_sdrs:
                    ub_pt = self.role_table.unbind(ROLE_ID_PATIENT, event_sdr)
                    if self.role_table.containment(self.entity_sdrs[patient], ub_pt) < 0.99:
                        verified = False

                ev = ReadEventFrame(
                    event_id=len(self.events),
                    paragraph_idx=p_idx,
                    sentence_idx=s_idx,
                    sentence=sent_text,
                    agent=agent,
                    action=cl.predicate,
                    action_stem=cl.predicate_stem,
                    patient=patient,
                    obliques=resolved_obliques,
                    voice=cl.voice,
                    polarity=polarity,
                    negation_token=cl.negation_token,
                    clause_link=cl.clause_link,
                    pronoun_resolutions=resolutions,
                    event_sdr=event_sdr,
                    sdr_roundtrip_verified=verified,
                )
                self.events.append(ev)
                new_events.append(ev)
        return new_events

    # -- 0-LLM Reading Comprehension QA over Stage 3 EventFrames -----------

    def _entity_match_score(self, query_span: str, target_span: str) -> float:
        if not query_span or not target_span:
            return 0.0
        q_s = encode_phrase_sdr(query_span, sdr_bits=self.role_table.sdr_bits)
        t_s = encode_phrase_sdr(target_span, sdr_bits=self.role_table.sdr_bits)
        c1 = self.role_table.containment(q_s, t_s)
        c2 = self.role_table.containment(t_s, q_s)
        return max(c1, c2)

    def _action_match_score(self, q_stem: str, ev: ReadEventFrame) -> float:
        if not q_stem or not ev.action_stem:
            return 0.0
        if q_stem == ev.action_stem:
            return 1.0
        if q_stem in ev.action_stem or ev.action_stem in q_stem:
            return 0.85
        q_sdr = encode_phrase_sdr(q_stem, sdr_bits=self.role_table.sdr_bits)
        e_sdr = encode_phrase_sdr(ev.action_stem, sdr_bits=self.role_table.sdr_bits)
        return self.role_table.containment(q_sdr, e_sdr)

    def answer_question(self, question: str) -> ReadingAnswer:
        """Answer a comprehension question strictly from Stage 3 EventFrames (0 LLM)."""
        if not self.events:
            return ReadingAnswer(
                question=question,
                answer="No passage has been read into working memory yet.",
                query_type="EMPTY",
                confidence=0.0,
                matched_event_id=None,
                matched_sentence="",
                sdr_containment=0.0,
                polarity=0,
                reasoning_trace="Session has 0 EventFrames.",
            )

        q_forms, q_upos, q_clauses = self.grammar.parse_sentence(question)
        q_low = [w.lower() for w in q_forms]
        first = q_low[0] if q_low else ""

        # 1. Temporal sequence question ("What happened after/before <clause>?")
        if ("after" in q_low or "before" in q_low) and ("happened" in q_low or "happen" in q_low or "next" in q_low):
            direction = 1 if "after" in q_low else -1
            marker_idx = q_low.index("after") if direction == 1 else q_low.index("before")
            ref_text = _detokenize(q_forms[marker_idx + 1 :]).rstrip("?.!")
            _, _, ref_clauses = self.grammar.parse_sentence(ref_text)
            ref_cl = ref_clauses[0] if ref_clauses else None
            best_ev: ReadEventFrame | None = None
            best_sc = -1.0
            for ev in self.events:
                sc = 0.0
                if ref_cl is not None:
                    sc += 1.5 * self._action_match_score(ref_cl.predicate_stem, ev)
                    if ref_cl.agent_span:
                        sc += 1.2 * self._entity_match_score(ref_cl.agent_span, ev.agent)
                    if ref_cl.patient_span:
                        sc += 1.2 * self._entity_match_score(ref_cl.patient_span, ev.patient)
                else:
                    sc = self._entity_match_score(ref_text, ev.sentence)
                if sc > best_sc:
                    best_sc = sc
                    best_ev = ev
            if best_ev is not None and best_sc > 0.4:
                # Advance to the next/previous distinct sentence in temporal order
                target_sent = best_ev.sentence_idx + direction
                nxt = next((e for e in self.events if e.sentence_idx == target_sent), None)
                if nxt is not None:
                    qtype = "TEMPORAL_AFTER" if direction == 1 else "TEMPORAL_BEFORE"
                    return ReadingAnswer(
                        question=question,
                        answer=nxt.sentence,
                        query_type=qtype,
                        confidence=min(1.0, best_sc / 2.5),
                        matched_event_id=nxt.event_id,
                        matched_sentence=nxt.sentence,
                        sdr_containment=round(min(1.0, best_sc / 2.5), 4),
                        polarity=nxt.polarity,
                        reasoning_trace=(
                            f"Anchor Event#{best_ev.event_id} ('{best_ev.sentence}') -> "
                            f"{'next' if direction == 1 else 'previous'} Event#{nxt.event_id}"
                        ),
                    )

        # Pick the question clause whose predicate best aligns with the session's events
        # (avoids picking sentence-initial "Did"/"Was" when a main verb follows).
        known_stems = {ev.action_stem for ev in self.events if ev.action_stem}
        q_cl = None
        if q_clauses:
            q_cl = max(
                q_clauses,
                key=lambda cl: max((self._action_match_score(cl.predicate_stem, ev) for ev in self.events), default=0.0),
            )
        q_stem = q_cl.predicate_stem if q_cl else ""
        q_agent = q_cl.agent_span if q_cl else ""
        q_patient = q_cl.patient_span if q_cl else ""
        if q_cl is None or (q_stem not in known_stems and not any(self._action_match_score(q_stem, ev) >= 0.8 for ev in self.events)):
            for idx_w, tok_w in enumerate(q_forms):
                st = _simple_stem(tok_w)
                if st in known_stems and q_upos[idx_w] not in {"AUX", "DET", "ADP", "PUNCT"}:
                    q_stem = st
                    left_ent = [
                        q_forms[j]
                        for j in range(idx_w)
                        if q_upos[j] in {"PROPN", "NOUN"} and q_forms[j].lower() not in _WH_WORDS
                    ]
                    right_ent = [
                        q_forms[j]
                        for j in range(idx_w + 1, len(q_forms))
                        if q_upos[j] in {"PROPN", "NOUN"} and q_forms[j].lower() not in _WH_WORDS
                    ]
                    if left_ent and not q_agent:
                        q_agent = " ".join(left_ent)
                    if right_ent and not q_patient:
                        q_patient = " ".join(right_ent)
                    break

        # 2. Detect query type using learned UPOS & parsed grammatical slots
        is_polar = (
            bool(q_upos)
            and (
                q_upos[0] == "AUX"
                or (
                    first in {"did", "do", "does", "was", "were", "is", "are", "has", "have", "had", "can", "could", "will", "would"}
                    and len(q_forms) > 2
                )
            )
        )
        if is_polar:
            query_type = "POLARITY"
        elif first in {"where", "when"}:
            query_type = "OBLIQUE"
        elif first in {"who", "whom"}:
            # If the parsed AGENT is the wh-word (e.g. "Who discovered radium?" or
            # "Who was chased by the wolf?" -> passive PATIENT!), check which slot holds wh!
            if q_cl is not None and q_cl.patient_span.lower() in {"who", "whom"}:
                query_type = "PATIENT"
            elif q_cl is not None and q_cl.agent_span.lower() in {"who", "whom"}:
                query_type = "AGENT"
            elif q_cl is not None and q_cl.voice == "PRED_PASSIVE":
                query_type = "PATIENT"
            elif len(q_upos) > 1 and q_upos[1] == "AUX":
                # "Who did X verb?" -> querying PATIENT
                query_type = "PATIENT"
            else:
                query_type = "AGENT"
        elif first in {"what", "which"}:
            if q_cl is not None and q_cl.patient_span.lower() in {"what", "which"}:
                query_type = "PATIENT"
            elif q_cl is not None and q_cl.agent_span.lower() in {"what", "which"}:
                query_type = "AGENT"
            elif (q_cl is not None and q_cl.voice == "PRED_PASSIVE") or (len(q_upos) > 1 and q_upos[1] == "AUX"):
                query_type = "PATIENT"
            else:
                query_type = "AGENT"
        else:
            query_type = "PATIENT"

        # Clean wh-word out of constraint fillers
        if q_agent.lower() in _WH_WORDS:
            q_agent = ""
        if q_patient.lower() in _WH_WORDS:
            q_patient = ""

        # Score every Stage 3 EventFrame using role-bound SDR unbinding + action match
        best_ev = None
        best_score = -1.0
        best_containment = 0.0

        for ev in self.events:
            score = 0.0
            act_sc = self._action_match_score(q_stem, ev)
            score += 2.2 * act_sc

            # Unbind AGENT & PATIENT directly from the 65,536-bit Stage 3 event_sdr!
            if q_agent:
                q_ag_sdr = encode_phrase_sdr(q_agent, sdr_bits=self.role_table.sdr_bits)
                ub_ag = self.role_table.unbind(ROLE_ID_AGENT, ev.event_sdr)
                ag_sdr_sc = self.role_table.containment(q_ag_sdr, ub_ag)
                ag_txt_sc = self._entity_match_score(q_agent, ev.agent)
                score += 2.4 * max(ag_sdr_sc, ag_txt_sc)
                # Penalize role-swapped event when querying a specific AGENT!
                if ag_sdr_sc < 0.25 and self._entity_match_score(q_agent, ev.patient) > 0.7:
                    score -= 1.5

            if q_patient:
                q_pt_sdr = encode_phrase_sdr(q_patient, sdr_bits=self.role_table.sdr_bits)
                ub_pt = self.role_table.unbind(ROLE_ID_PATIENT, ev.event_sdr)
                pt_sdr_sc = self.role_table.containment(q_pt_sdr, ub_pt)
                pt_txt_sc = self._entity_match_score(q_patient, ev.patient)
                score += 2.4 * max(pt_sdr_sc, pt_txt_sc)
                if pt_sdr_sc < 0.25 and self._entity_match_score(q_patient, ev.agent) > 0.7:
                    score -= 1.5

            # Prefer events that actually populate the queried role
            if query_type == "AGENT" and ev.agent or query_type == "PATIENT" and ev.patient:
                score += 0.35
            elif query_type == "OBLIQUE" and ev.obliques:
                score += 0.45

            # For non-polar WH questions, slightly prefer affirmed facts when otherwise tied
            if query_type != "POLARITY" and ev.polarity < 0:
                score -= 0.15

            if score > best_score:
                best_score = score
                best_ev = ev
                # Compute exact Stage 3 SDR containment for the retrieved target role
                if query_type == "AGENT" and ev.agent in self.entity_sdrs:
                    best_containment = self.role_table.containment(
                        self.entity_sdrs[ev.agent],
                        self.role_table.unbind(ROLE_ID_AGENT, ev.event_sdr),
                    )
                elif query_type == "PATIENT" and ev.patient in self.entity_sdrs:
                    best_containment = self.role_table.containment(
                        self.entity_sdrs[ev.patient],
                        self.role_table.unbind(ROLE_ID_PATIENT, ev.event_sdr),
                    )
                else:
                    best_containment = max(0.0, min(1.0, act_sc))

        if best_ev is None or best_score < 0.8:
            return ReadingAnswer(
                question=question,
                answer="Not stated in the read passage.",
                query_type=query_type,
                confidence=0.0,
                matched_event_id=None,
                matched_sentence="",
                sdr_containment=0.0,
                polarity=0,
                reasoning_trace="No Stage 3 EventFrame matched the queried predicate and role fillers.",
            )

        # Format grounded answer
        if query_type == "POLARITY":
            if best_ev.polarity < 0:
                ans = f"No — the passage states {best_ev.agent} did not {best_ev.action} {best_ev.patient}.".strip()
            else:
                ans = f"Yes — {best_ev.sentence}"
        elif query_type == "AGENT":
            ans = best_ev.agent or "Unknown agent in clause."
        elif query_type == "PATIENT":
            ans = best_ev.patient or "Unknown patient in clause."
        elif query_type == "OBLIQUE":
            # Choose temporal vs spatial oblique if multiple exist
            chosen = ""
            if first == "when":
                for p, s in best_ev.obliques:
                    if any(ch.isdigit() for ch in s):
                        chosen = f"{p} {s}".strip()
                        break
            if not chosen and best_ev.obliques:
                chosen = " ; ".join(f"{p} {s}".strip() for p, s in best_ev.obliques)
            ans = chosen or "Not specified in clause."
        else:
            ans = best_ev.sentence

        pron_note = ""
        if best_ev.pronoun_resolutions:
            links = ", ".join(f"'{r.pronoun}'->{r.resolved_to}" for r in best_ev.pronoun_resolutions)
            pron_note = f" | STM pronouns: {links}"
        trace = (
            f"Stage 3 Event#{best_ev.event_id} ({'passive' if best_ev.voice == 'PRED_PASSIVE' else 'active'}, "
            f"{'NEGATED' if best_ev.polarity < 0 else 'AFFIRMED'}): "
            f"AGENT={best_ev.agent or '-'}, ACTION={best_ev.action}, PATIENT={best_ev.patient or '-'}"
            f"{pron_note} | 65k-SDR containment={best_containment:.2f}"
        )
        return ReadingAnswer(
            question=question,
            answer=ans,
            query_type=query_type,
            confidence=min(1.0, max(0.0, best_score / 4.5)),
            matched_event_id=best_ev.event_id,
            matched_sentence=best_ev.sentence,
            sdr_containment=best_containment,
            polarity=best_ev.polarity,
            reasoning_trace=trace,
        )
