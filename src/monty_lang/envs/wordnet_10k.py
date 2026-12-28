"""Real-World 10,000+ Concept Brain Builder (Open English WordNet 2024 + Monty Curriculum).

Builds a chat-ready brain directory combining:
  1. Up to **9,500+ real English concepts** extracted directly from **Open English
     WordNet 2024** (definitions, usage examples, hypernym categories, meronym
     parts, and domain tags — zero synthetic filler!).
  2. Our curated **500-concept technical/scientific curriculum** (including the
     64 confusable-concept benchmark bank & 32 invented Truth-Serum concepts).
  3. **6 exact SymPy mechanical/math laws** with daytime + action-conditioned
     REM tactile surface normals (both ``scale_up`` and ``scale_down``!).
  4. NREM sleep, which centers every role and merges the hot delta into the mapped base.
"""

from __future__ import annotations

import gzip
import json
import re
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from monty_lang.envs.brain_builder import bank_recall, disk_mb, teach_items, teach_laws
from monty_lang.envs.concept_bank_64 import CONCEPT_BANK_64, STRESS_ROLES
from monty_lang.envs.curriculum_500 import EXTRA_NOVEL_TRUTH_SERUM
from monty_lang.envs.sympy_verifier import MECHANICAL_MATH_LAWS
from monty_lang.learning.cortical_brain import CorticalBrain
from monty_lang.learning.sleep import REM_DREAM_SCENARIOS
from monty_lang.llm_bridge.client import LLMBridge
from monty_lang.naming import slugify as _slugify

# High-value everyday, scientific, engineering, and conceptual WordNet domains
_PRIORITY_LEXFILES = {
    "noun.artifact",
    "noun.phenomenon",
    "noun.process",
    "noun.substance",
    "noun.cognition",
    "noun.animal",
    "noun.plant",
    "noun.body",
    "noun.food",
    "noun.object",
    "noun.act",
    "noun.state",
    "noun.event",
    "noun.attribute",
    "noun.communication",
    "noun.possession",
    "noun.location",
    "noun.group",
    "noun.quantity",
    "noun.time",
    "verb.change",
    "verb.motion",
    "verb.creation",
    "verb.cognition",
    "verb.perception",
}


@dataclass
class Real10kBuildReport:
    output_path: str
    total_concepts: int
    wordnet_concepts: int
    curriculum_concepts: int
    novel_concepts: int
    sympy_laws: int
    domains_count: int
    embedding_dim: int
    subspace_dim: int
    num_lms: int
    sdr_size: int
    sdr_k: int
    nrem_sleep_sec: float
    nrem_roles_centered: int
    nrem_planes_built: int
    eval_64_recall_4step: float
    eval_64_margin: float
    mean_query_ms: float
    pruning_pct: float
    ram_mb: float
    disk_mb: float
    build_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_wordnet_concepts(
    xml_gz_path: str | Path,
    *,
    limit: int = 9500,
    exclude_names: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Parse Open English WordNet 2024 XML.gz into clean structured concept cards."""
    skip = set(exclude_names or set())
    with gzip.open(Path(xml_gz_path), "rb") as f:
        root = ET.parse(f).getroot()

    lex = root.find("Lexicon")
    if lex is None:
        raise ValueError(f"Invalid WordNet XML: missing <Lexicon> in {xml_gz_path}")

    # 1) Map synset_id -> ordered list of English lemmas
    synset_lemmas: dict[str, list[str]] = {}
    for entry in lex.findall("LexicalEntry"):
        lemma_el = entry.find("Lemma")
        if lemma_el is None:
            continue
        word = (lemma_el.attrib.get("writtenForm") or "").strip()
        if not word:
            continue
        for sense in entry.findall("Sense"):
            sid = sense.attrib.get("synset")
            if sid:
                synset_lemmas.setdefault(sid, []).append(word)

    # 2) Index all synsets (definition, examples, lexfile, relations)
    syn_info: dict[str, dict[str, Any]] = {}
    for s in lex.findall("Synset"):
        sid = s.attrib.get("id", "")
        pos = s.attrib.get("partOfSpeech", "")
        lexfile = s.attrib.get("lexfile", "general")
        defn = (s.findtext("Definition") or "").strip()
        examples = [(e.text or "").strip() for e in s.findall("Example") if e.text]
        rels: dict[str, list[str]] = {}
        for r in s.findall("SynsetRelation"):
            rt = r.attrib.get("relType", "")
            tgt = r.attrib.get("target", "")
            if rt and tgt:
                rels.setdefault(rt, []).append(tgt)
        syn_info[sid] = {
            "pos": pos,
            "lexfile": lexfile,
            "defn": defn,
            "examples": examples,
            "rels": rels,
        }

    def _primary_name(sid: str) -> str:
        lms = synset_lemmas.get(sid) or []
        return lms[0] if lms else ""

    # 3) Score & select the richest, clearest real-world English concepts!
    scored: list[tuple[float, str, dict[str, Any]]] = []
    for sid, info in syn_info.items():
        if info["pos"] not in {"n", "v"}:
            continue
        defn = info["defn"]
        if len(defn) < 25 or len(defn) > 260:
            continue
        lemmas = synset_lemmas.get(sid) or []
        if not lemmas:
            continue
        # Pick cleanest common English lemma (avoid uppercase proper nouns / genus names if possible)
        chosen = None
        for lm in lemmas:
            if re.match(r"^[a-z][a-z0-9 \-]{2,28}$", lm):
                chosen = lm
                break
        if chosen is None:
            continue
        slug = _slugify(chosen)
        if not slug or slug in skip or len(slug) < 3:
            continue

        rels = info["rels"]
        n_parts = len(rels.get("mero_part", [])) + len(rels.get("holo_part", []))
        n_hyp = len(rels.get("hypernym", []))
        n_sub = len(rels.get("hyponym", []))
        n_ex = len(info["examples"])
        in_prio = info["lexfile"] in _PRIORITY_LEXFILES

        # Richness score prioritizes concrete, well-connected, everyday & scientific concepts
        score = (
            (3.0 if in_prio else 0.0)
            + (2.0 if info["pos"] == "n" else 0.5)
            + min(n_parts, 4) * 1.5
            + min(n_sub, 8) * 0.45
            + min(n_hyp, 2) * 0.8
            + min(n_ex, 2) * 1.2
            + (1.0 if " " not in chosen else 0.0)
            - (0.015 * max(0, len(chosen) - 14))
        )
        scored.append((score, slug, {"sid": sid, "label": chosen, **info}))

    scored.sort(key=lambda x: x[0], reverse=True)

    concepts: list[dict[str, Any]] = []
    seen = set(skip)
    for _sc, slug, item in scored:
        if slug in seen:
            continue
        seen.add(slug)

        rels = item["rels"]
        hyper_names = [_primary_name(t) for t in rels.get("hypernym", [])[:3]]
        part_names = [_primary_name(t) for t in rels.get("mero_part", [])[:5]]
        whole_names = [_primary_name(t) for t in rels.get("holo_part", [])[:3]]
        sub_names = [_primary_name(t) for t in rels.get("hyponym", [])[:4]]
        topic_names = [_primary_name(t) for t in rels.get("domain_topic", [])[:2]]

        hyper_names = [x for x in hyper_names if x]
        part_names = [x for x in part_names if x]
        whole_names = [x for x in whole_names if x]
        sub_names = [x for x in sub_names if x]
        topic_names = [x for x in topic_names if x]

        dom = item["lexfile"].replace("noun.", "").replace("verb.", "action_")
        define_txt = f"{item['label']}: {item['defn']}"
        if item["examples"]:
            define_txt = f"{define_txt} (e.g., \"{item['examples'][0]}\")"

        rel_parts: list[str] = []
        if hyper_names:
            rel_parts.append(f"Kind of: {', '.join(hyper_names)}.")
        if part_names:
            rel_parts.append(f"Parts: {', '.join(part_names)}.")
        if whole_names:
            rel_parts.append(f"Part of: {', '.join(whole_names)}.")
        if sub_names:
            rel_parts.append(f"Types/examples: {', '.join(sub_names)}.")
        if topic_names:
            rel_parts.append(f"Domain: {', '.join(topic_names)}.")
        parts_txt = " ".join(rel_parts) if rel_parts else f"Category: {dom}. {item['defn']}"

        concepts.append(
            {
                "name": slug,
                "family": f"wn_{dom}",
                "is_novel": False,
                "define": define_txt,
                "parts": parts_txt,
            }
        )
        if len(concepts) >= limit:
            break

    return concepts


def _embed_all_parallel(
    bridge: LLMBridge,
    texts: list[str],
    *,
    batch_size: int = 96,
    max_workers: int = 6,
) -> dict[str, npt.NDArray[np.float32]]:
    """Fast parallel batched embeddings (returns text -> float32 vector)."""
    unique = list(dict.fromkeys(texts))
    chunks = [unique[i : i + batch_size] for i in range(0, len(unique), batch_size)]
    vec_map: dict[str, npt.NDArray[np.float32]] = {}

    if bridge.config.is_offline or len(chunks) <= 2:
        for ch in chunks:
            vecs = bridge.embed(ch)
            for t, v in zip(ch, vecs, strict=True):
                vec_map[t] = np.asarray(v, dtype=np.float32)
        return vec_map

    def _run_chunk(ch: list[str]) -> list[tuple[str, npt.NDArray[np.float32]]]:
        vecs = bridge.embed(ch)
        return [(t, np.asarray(v, dtype=np.float32)) for t, v in zip(ch, vecs, strict=True)]

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_run_chunk, ch) for ch in chunks]
        for fut in as_completed(futs):
            for t, v in fut.result():
                vec_map[t] = v
    return vec_map


def build_real_10k_monty_brain(
    bridge: LLMBridge,
    *,
    wordnet_xml_gz: str | Path = Path("runs/corpora/english-wordnet-2024.xml.gz"),
    curriculum_json: str | Path = Path("runs/brains/monty_500_brain.concepts.json"),
    target_total: int = 10000,
    output_path: str | Path = Path("runs/brains/monty_10k_real_brain"),
    num_lms: int = 3,
    subspace_dim: int = 128,
    sdr_size: int = 2048,
    sdr_k: int = 24,
    candidate_k: int = 256,
    seed: int = 42,
    max_workers: int = 6,
) -> Real10kBuildReport:
    """Build a chat-ready 10,000+ real-world concept Monty brain directory."""
    t0 = time.perf_counter()
    out_dir = Path(output_path)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    sub_d = min(subspace_dim, bridge.config.embedding_dim)

    # 1. Load existing 500-concept curriculum (64 bank + 32 novel truth-serum + 16 STEM domains)
    curr_items: list[dict[str, Any]] = []
    seen: set[str] = set()
    for c in CONCEPT_BANK_64:
        seen.add(c.name)
        curr_items.append(
            {
                "name": c.name,
                "family": c.family,
                "is_novel": c.family == "novel",
                "define": c.train["define"],
                "parts": c.train["parts"],
                "cause": c.train["cause"],
                "effect": c.train["effect"],
            }
        )
    for nov in EXTRA_NOVEL_TRUTH_SERUM:
        if nov["name"] not in seen:
            seen.add(nov["name"])
            curr_items.append({**nov, "is_novel": True})

    c_json = Path(curriculum_json)
    if c_json.exists():
        loaded = json.loads(c_json.read_text(encoding="utf-8"))
        for item in loaded:
            nm = _slugify(str(item.get("name", "")))
            if nm and nm not in seen and item.get("define"):
                seen.add(nm)
                curr_items.append(
                    {
                        "name": nm,
                        "family": str(item.get("family", "stem")),
                        "is_novel": bool(item.get("is_novel", False)),
                        "define": str(item["define"]),
                        "parts": str(item.get("parts") or item["define"]),
                        "cause": str(item.get("cause") or ""),
                        "effect": str(item.get("effect") or ""),
                    }
                )

    for law_id in MECHANICAL_MATH_LAWS:
        seen.add(law_id)

    # 2. Extract real-world English concepts from Open English WordNet 2024!
    wn_needed = max(0, target_total - len(curr_items) - len(MECHANICAL_MATH_LAWS))
    wn_items: list[dict[str, Any]] = []
    if wn_needed > 0 and Path(wordnet_xml_gz).exists():
        wn_items = extract_wordnet_concepts(
            wordnet_xml_gz, limit=wn_needed, exclude_names=seen
        )

    # 3. Collect ALL texts to embed cleanly in fast parallel batches (0 LLM chat calls!)
    all_texts: list[str] = []
    for item in curr_items:
        all_texts.append(item["define"])
        all_texts.append(item["parts"])
        if item.get("cause"):
            all_texts.append(item["cause"])
        if item.get("effect"):
            all_texts.append(item["effect"])
    for item in wn_items:
        all_texts.append(item["define"])
        all_texts.append(item["parts"])
    for c in CONCEPT_BANK_64:
        all_texts.extend(c.eval[r] for r in STRESS_ROLES)
    for law_id, law in MECHANICAL_MATH_LAWS.items():
        all_texts.extend(
            [
                law.initial_define,
                law.initial_misconception,
                law.true_perturbation,
                law.true_boundary,
            ]
        )
        for _slot, t_dream, f_dream in REM_DREAM_SCENARIOS.get(law_id, []):
            all_texts.extend([t_dream, f_dream])

    vec_map = _embed_all_parallel(bridge, all_texts, batch_size=96, max_workers=max_workers)

    # 4. Teach, sleep, and test in a scratch brain; the output appears only once it is complete
    brain = CorticalBrain(
        bridge,
        num_lms=num_lms,
        subspace_dim=sub_d,
        sdr_size=sdr_size,
        sdr_k=sdr_k,
        candidate_k=candidate_k,
        seed=seed,
    )
    try:
        teach_items(brain, [*curr_items, *wn_items], vec_map)
        teach_laws(brain)
        centered, planes_built, nrem_sec = brain.run_sparse_nrem(
            top_k_siblings=1, neighbor_pool=96, min_collision_sim=0.35
        )
        recall = bank_recall(brain, vec_map)
        brain.save(out_dir)
        return Real10kBuildReport(
            output_path=str(out_dir),
            total_concepts=brain.num_concepts,
            wordnet_concepts=len(wn_items),
            curriculum_concepts=len(curr_items),
            novel_concepts=brain.store.count("novel"),
            sympy_laws=len(MECHANICAL_MATH_LAWS),
            domains_count=len(brain.store.families()),
            embedding_dim=bridge.config.embedding_dim,
            subspace_dim=sub_d,
            num_lms=num_lms,
            sdr_size=sdr_size,
            sdr_k=sdr_k,
            nrem_sleep_sec=nrem_sec,
            nrem_roles_centered=centered,
            nrem_planes_built=planes_built,
            eval_64_recall_4step=recall.accuracy,
            eval_64_margin=recall.margin,
            mean_query_ms=recall.ms_per_concept,
            pruning_pct=recall.pruning_pct,
            ram_mb=brain.memory_mb(),
            disk_mb=disk_mb(out_dir),
            build_seconds=round(time.perf_counter() - t0, 2),
        )
    finally:
        brain.close()
