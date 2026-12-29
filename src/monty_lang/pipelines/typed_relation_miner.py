"""Wikipedia-native 0-LLM typed relation extraction and endpoint-pair induction (Stage 2).

Implements Astra Sections 8.3-8.5 without any LLM or hand-written semantic relation dictionary:
  1. Infobox weak supervision: parses MediaWiki {{Infobox ...}} key-value pairs into grounded
     (subject, infobox_key, object) observations.
  2. Surface construction mining: extracts recurring lexical bridges between grounded linked
     entities ([X] <tokens> [Y]) in article sentences.
  3. Endpoint-pair clustering: aligns surface constructions (in both forward and reversed
     endpoint order) to infobox seed relations and clusters remaining high-support constructions
     into latent induced relation IDs, guarded by a functional-conflict penalty.
"""

from __future__ import annotations

import html
import itertools
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from monty_lang.storage.cortical_store import CorticalStore

_MAX_INFOBOX_SCAN = 24_000
_MAX_BODY_SCAN = 8_000

_INFOBOX_NOISE_KEYS = frozenset({
    "image", "images", "image_name", "image_file", "image_size", "image_caption",
    "image_alt", "image_skyline", "image_map", "image_flag", "image_seal", "image_shield",
    "caption", "alt", "logo", "logo_size", "logo_caption", "map", "map_caption",
    "map_size", "pushpin_map", "pushpin_label", "pushpin_map_caption",
    "website", "url", "homepage", "footnotes", "references", "ref", "signature",
    "name", "native_name", "other_name", "other_names", "title", "official_name",
    "common_name", "short_name", "nickname", "width", "height", "px", "color",
    "bgcolor", "align", "style", "coordinates", "coord", "latd", "longd",
    "iso_code", "postal_code", "area_code", "issn", "isbn", "oclc", "doi", "pmid",
    "imdb_id", "commons", "wikisource", "portal", "flag", "seal", "shield",
    "coat_of_arms", "motto", "anthem", "utc_offset", "timezone", "time_zone",
    "population_as_of", "population_note", "area_footnotes", "elevation_footnotes",
    "subdivision_type", "leader_title", "established_title", "blank_name",
    "blank_info", "module", "embed", "child", "misc", "notes", "note",
})

_INFOBOX_NOISE_PREFIXES = (
    "image_", "img_", "map_", "pushpin_", "logo_", "flag_", "coat_", "seal_",
    "shield_", "photo_", "caption_", "alt_", "header", "label", "data", "blank_",
    "module", "embed", "below", "above", "footnote", "ref_", "coord", "lat", "long",
    "utc_", "iso_", "postal_", "area_code", "website", "url_", "signature",
)

_BARE_BRIDGE_STOPS = frozenset({
    "and", "or", "the", "a", "an", "in", "of", "to", "for", "with", "on", "at",
    "by", "from", "as", "is", "was", "are", "were", "be", "been", "also", "then",
    "but", "that", "which", "who", "its", "his", "her", "their", "this", "these",
})

_SKIP_LINK_PREFIXES = frozenset({
    "file", "image", "media", "wikipedia", "wp", "help", "template", "portal", "special",
    "user", "user talk", "talk", "mediawiki", "module", "draft", "timedtext", "book",
    "wiktionary", "wikt", "commons", "meta", "wikidata", "d", "q", "s", "b", "v", "n",
    "voy", "species", "incubator", "mw", "c", "m", "category",
})
_LANGUAGE_PREFIX = re.compile(r"^[a-z]{2,3}(?:-[a-z0-9]+)*$")
_WORD_RE = re.compile(r"[a-z]+")
_REF_RE = re.compile(r"<ref\b[^>]*/>|<ref\b[^>]*>.*?(?:</ref>|\Z)", flags=re.IGNORECASE | re.DOTALL)
_COMMENT_RE = re.compile(r"<!--.*?(?:-->|\Z)", flags=re.DOTALL)
_TAG_RE = re.compile(r"<[^>]+>")
_INFOBOX_START_RE = re.compile(r"\{\{\s*infobox\b", flags=re.IGNORECASE)
_SENT_SPLIT_RE = re.compile(r"(?:\.[ \t\n]+|\n{2,}|;[ \t]+)")


def _clean_article_link(body: str) -> str | None:
    """Extract normalized target article title from [[body]], or None if non-article."""
    target = body.split("|", 1)[0].strip().lstrip(":").strip()
    if not target or target.startswith("#"):
        return None
    target = target.split("#", 1)[0].strip()
    if ":" in target:
        prefix, _ = target.split(":", 1)
        key = re.sub(r"[\s_]+", " ", prefix.strip().lower())
        if key in _SKIP_LINK_PREFIXES or _LANGUAGE_PREFIX.match(key):
            return None
    target = re.sub(r"[\s_]+", " ", html.unescape(target)).strip()
    if not target or not re.search(r"[^\W_]", target):
        return None
    return target


def _iter_link_spans(text: str) -> list[tuple[int, int, str]]:
    """Return [(start, end, target_title), ...] for top-level article [[links]]."""
    out: list[tuple[int, int, str]] = []
    depth = 0
    start = 0
    for m in re.finditer(r"\[\[|\]\]", text):
        if m.group() == "[[":
            if depth == 0:
                start = m.start()
            depth += 1
        elif depth:
            depth -= 1
            if depth == 0:
                body = text[start + 2 : m.start()]
                target = _clean_article_link(body)
                if target is not None:
                    out.append((start, m.end(), target))
    return out


def _normalize_infobox_key(raw: str) -> str | None:
    key = html.unescape(raw).strip().lower()
    key = re.sub(r"[\s\-]+", "_", key)
    key = re.sub(r"[^a-z0-9_]", "", key)
    key = re.sub(r"_+", "_", key).strip("_")
    # Strip trailing numeric slot suffixes (e.g., leader_name1 -> leader_name)
    key = re.sub(r"_?\d+$", "", key).strip("_")
    if len(key) < 2 or len(key) > 40:
        return None
    if key in _INFOBOX_NOISE_KEYS or key.startswith(_INFOBOX_NOISE_PREFIXES):
        return None
    return key


def _split_top_level_pipes(block: str) -> list[str]:
    """Split template body on top-level | characters (ignoring nested {{...}} and [[...]])."""
    parts: list[str] = []
    brace_depth = 0
    bracket_depth = 0
    start = 0
    i = 0
    n = len(block)
    while i < n:
        two = block[i : i + 2]
        if two == "{{":
            brace_depth += 1
            i += 2
            continue
        if two == "}}":
            if brace_depth > 0:
                brace_depth -= 1
            i += 2
            continue
        if two == "[[":
            bracket_depth += 1
            i += 2
            continue
        if two == "]]":
            if bracket_depth > 0:
                bracket_depth -= 1
            i += 2
            continue
        if block[i] == "|" and brace_depth == 0 and bracket_depth == 0:
            parts.append(block[start:i])
            start = i + 1
        i += 1
    parts.append(block[start:])
    return parts


def extract_infobox_relations(
    wikitext: str, *, max_edges: int = 40
) -> list[tuple[str, str]]:
    """Extract [(normalized_key, target_title), ...] from {{Infobox ...}} templates."""
    text = wikitext[:_MAX_INFOBOX_SCAN] if len(wikitext) > _MAX_INFOBOX_SCAN else wikitext
    text = _COMMENT_RE.sub("", text)
    seen: set[tuple[str, str]] = set()
    results: list[tuple[str, str]] = []

    pos = 0
    while True:
        m = _INFOBOX_START_RE.search(text, pos)
        if m is None:
            break
        # Scan balanced {{ ... }}
        depth = 0
        i = m.start()
        n = len(text)
        end = -1
        while i < n:
            two = text[i : i + 2]
            if two == "{{":
                depth += 1
                i += 2
                continue
            if two == "}}":
                depth -= 1
                i += 2
                if depth == 0:
                    end = i - 2
                    break
                continue
            i += 1
        if end < 0:
            break
        body = text[m.start() + 2 : end]
        pos = end + 2

        for field_str in _split_top_level_pipes(body)[1:]:
            if "=" not in field_str:
                continue
            raw_key, raw_val = field_str.split("=", 1)
            norm_key = _normalize_infobox_key(raw_key)
            if norm_key is None:
                continue
            val = _REF_RE.sub("", raw_val)
            for _, _, target in _iter_link_spans(val):
                dedup = (norm_key, target.casefold())
                if dedup in seen:
                    continue
                seen.add(dedup)
                results.append((norm_key, target))
                if len(results) >= max_edges:
                    return results
    return results


def _strip_balanced_blocks(text: str, opening: str, closing: str) -> str:
    out: list[str] = []
    depth = 0
    i = 0
    n = len(text)
    o_len, c_len = len(opening), len(closing)
    while i < n:
        if text[i : i + o_len] == opening:
            depth += 1
            i += o_len
        elif depth and text[i : i + c_len] == closing:
            depth -= 1
            i += c_len
        else:
            if depth == 0:
                out.append(text[i])
            i += 1
    return "".join(out)


def extract_surface_constructions(
    wikitext: str,
    subject_title: str,
    *,
    max_constructions: int = 30,
) -> list[tuple[str, str, str]]:
    """Extract [(source_title, pattern, target_title), ...] between linked entities in text.

    Captures both [[X]] <tokens> [[Y]] and article-subject lead sentences where the article title
    appears unlinked as subject followed by <tokens> [[Y]].
    """
    text = wikitext[:_MAX_BODY_SCAN] if len(wikitext) > _MAX_BODY_SCAN else wikitext
    text = _COMMENT_RE.sub(" ", text)
    text = _REF_RE.sub(" ", text)
    text = _strip_balanced_blocks(text, "{{", "}}")
    text = _strip_balanced_blocks(text, "{|", "|}")
    text = _TAG_RE.sub(" ", text)
    text = html.unescape(text)

    base_title = re.sub(r"\s*\([^)]*\)$", "", subject_title).strip()
    base_title_low = base_title.casefold()

    seen: set[tuple[str, str, str]] = set()
    results: list[tuple[str, str, str]] = []

    for sent in _SENT_SPLIT_RE.split(text):
        sent = sent.strip()
        if len(sent) < 10 or sent.startswith(("=", "*", "|", "!")):
            continue
        spans = _iter_link_spans(sent)
        if not spans:
            continue

        # Ground unlinked article title at sentence start as [X] = subject_title
        clean_head = sent[: spans[0][0]].replace("'''", "").replace("''", "").strip()
        clean_head_low = clean_head.casefold()
        if base_title_low and clean_head_low.startswith((base_title_low, "the " + base_title_low)):
            idx = sent.casefold().find(base_title_low)
            if idx >= 0 and idx + len(base_title_low) <= spans[0][0]:
                spans = [(idx, idx + len(base_title_low), subject_title), *spans]

        for (_, end1, src_title), (start2, _, dst_title) in itertools.pairwise(spans):
            if src_title.casefold() == dst_title.casefold():
                continue
            between = sent[end1:start2]
            if not between or len(between) > 64:
                continue
            if any(ch in between for ch in (".", ";", ":", "(", ")", "\n", "|", "=")):
                continue
            # Strip bold/italic markup
            between_clean = between.replace("'''", " ").replace("''", " ")
            words = _WORD_RE.findall(between_clean.lower())
            if not (1 <= len(words) <= 5):
                continue
            if len(words) == 1 and words[0] in _BARE_BRIDGE_STOPS:
                continue
            if all(w in _BARE_BRIDGE_STOPS for w in words):
                continue
            pattern = " ".join(words)
            key = (src_title.casefold(), pattern, dst_title.casefold())
            if key in seen:
                continue
            seen.add(key)
            results.append((src_title, pattern, dst_title))
            if len(results) >= max_constructions:
                return results
    return results


@dataclass
class TypedConsolidationReport:
    """Summary of Stage 2 typed relation consolidation & endpoint-pair induction."""

    observations_read: int = 0
    observations_resolved: int = 0
    observations_unresolved: int = 0
    infobox_relations: int = 0
    induced_relations: int = 0
    constructions_aligned_fwd: int = 0
    constructions_aligned_inv: int = 0
    typed_synapses_written: int = 0
    example_alignments: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "observations_read": self.observations_read,
            "observations_resolved": self.observations_resolved,
            "observations_unresolved": self.observations_unresolved,
            "infobox_relations": self.infobox_relations,
            "induced_relations": self.induced_relations,
            "constructions_aligned_fwd": self.constructions_aligned_fwd,
            "constructions_aligned_inv": self.constructions_aligned_inv,
            "typed_synapses_written": self.typed_synapses_written,
            "example_alignments": self.example_alignments,
        }


def _pair_cosine(a: dict[tuple[str, str], int], b: dict[tuple[str, str], int]) -> tuple[float, int]:
    """Cosine similarity and shared pair count between two sparse endpoint-pair vectors."""
    if not a or not b:
        return 0.0, 0
    small, large = (a, b) if len(a) <= len(b) else (b, a)
    dot = 0.0
    shared = 0
    for pair, cnt in small.items():
        other = large.get(pair)
        if other:
            dot += cnt * other
            shared += 1
    if shared == 0:
        return 0.0, 0
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0, 0
    return dot / (norm_a * norm_b), shared


def _conflict_rate(
    src_pairs: dict[tuple[str, str], int],
    target_by_subj: dict[str, set[str]],
    *,
    reversed_src: bool = False,
) -> float:
    """Fraction of shared subjects where src assigns a different object than target."""
    shared_subjs = 0
    conflicts = 0
    for x, y in src_pairs:
        subj, obj = (y, x) if reversed_src else (x, y)
        expected = target_by_subj.get(subj)
        if expected is None:
            continue
        shared_subjs += 1
        if obj not in expected:
            conflicts += 1
    return (conflicts / shared_subjs) if shared_subjs >= 5 else 0.0


def consolidate_typed_relations(
    store: CorticalStore,
    spool: Path,
    *,
    min_infobox_support: int = 5,
    min_construction_support: int = 5,
    min_induced_support: int = 15,
    min_shared_pairs: int = 3,
    align_threshold: float = 0.08,
    induced_cluster_threshold: float = 0.22,
    max_infobox_relations: int = 512,
    max_induced_relations: int = 256,
) -> TypedConsolidationReport:
    """Resolve spooled typed observations, cluster constructions, and write typed synapses."""
    report = TypedConsolidationReport()
    if not spool.is_file():
        return report

    cache: dict[str, str | None] = {}

    def resolve(slug: str) -> str | None:
        if slug not in cache:
            if store.id_of(slug) is not None:
                cache[slug] = slug
            else:
                cache[slug] = store.resolve_alias(slug)
        return cache[slug]

    infobox_pairs: dict[str, dict[tuple[str, str], int]] = defaultdict(lambda: defaultdict(int))
    constr_pairs: dict[str, dict[tuple[str, str], int]] = defaultdict(lambda: defaultdict(int))

    with spool.open(encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 4:
                continue
            report.observations_read += 1
            channel, src_slug, rel_raw, dst_slug = parts
            src = resolve(src_slug)
            dst = resolve(dst_slug)
            if src is None or dst is None or src == dst:
                report.observations_unresolved += 1
                continue
            report.observations_resolved += 1
            if channel == "infobox":
                infobox_pairs[rel_raw][(src, dst)] += 1
            elif channel == "constr":
                constr_pairs[rel_raw][(src, dst)] += 1

    # Filter to supported infobox seed relations
    ranked_infobox = sorted(
        ((k, v) for k, v in infobox_pairs.items() if len(v) >= min_infobox_support),
        key=lambda kv: -len(kv[1]),
    )[:max_infobox_relations]
    seed_pairs: dict[str, dict[tuple[str, str], int]] = {k: dict(v) for k, v in ranked_infobox}

    # Build subject->objects index and inverted pair index for fast alignment
    seed_by_subj: dict[str, dict[str, set[str]]] = {}
    seed_functional: dict[str, bool] = {}
    pair_to_seeds: dict[tuple[str, str], list[str]] = defaultdict(list)
    rev_pair_to_seeds: dict[tuple[str, str], list[str]] = defaultdict(list)

    for key, pairs in seed_pairs.items():
        by_subj: dict[str, set[str]] = defaultdict(set)
        for x, y in pairs:
            by_subj[x].add(y)
            pair_to_seeds[(x, y)].append(key)
            rev_pair_to_seeds[(y, x)].append(key)
        seed_by_subj[key] = by_subj
        mean_out = len(pairs) / max(1, len(by_subj))
        seed_functional[key] = mean_out <= 1.6

    # Filter constructions by minimum support
    kept_constrs = {
        pat: dict(pairs)
        for pat, pairs in constr_pairs.items()
        if len(pairs) >= min_construction_support
    }

    # Align surface constructions to infobox seed relations (forward & reversed)
    seed_constructions: dict[str, list[str]] = defaultdict(list)
    seed_inv_constructions: dict[str, list[str]] = defaultdict(list)
    aligned_edges: dict[str, dict[tuple[str, str], int]] = {
        k: dict(v) for k, v in seed_pairs.items()
    }
    corroborated: set[tuple[str, str, str]] = set()
    unaligned_constrs: dict[str, dict[tuple[str, str], int]] = {}
    alignment_examples: list[tuple[float, dict[str, Any]]] = []

    for pat, pairs in kept_constrs.items():
        fwd_hits: Counter[str] = Counter()
        inv_hits: Counter[str] = Counter()
        for pair in pairs:
            for k in pair_to_seeds.get(pair, ()):
                fwd_hits[k] += 1
            for k in rev_pair_to_seeds.get(pair, ()):
                inv_hits[k] += 1

        best_key: str | None = None
        best_orient = "fwd"
        best_score = 0.0
        best_shared = 0

        for key, shared in fwd_hits.items():
            if shared < min_shared_pairs:
                continue
            cos, sh = _pair_cosine(pairs, seed_pairs[key])
            penalty = (
                0.35 * _conflict_rate(pairs, seed_by_subj[key], reversed_src=False)
                if seed_functional[key]
                else 0.0
            )
            score = cos - penalty
            if score > best_score:
                best_score, best_key, best_orient, best_shared = score, key, "fwd", sh

        if inv_hits:
            rev_pairs = {(y, x): c for (x, y), c in pairs.items()}
            for key, shared in inv_hits.items():
                if shared < min_shared_pairs:
                    continue
                cos, sh = _pair_cosine(rev_pairs, seed_pairs[key])
                penalty = (
                    0.35 * _conflict_rate(pairs, seed_by_subj[key], reversed_src=True)
                    if seed_functional[key]
                    else 0.0
                )
                score = cos - penalty
                if score > best_score:
                    best_score, best_key, best_orient, best_shared = score, key, "inv", sh

        if best_key is not None and best_score >= align_threshold:
            target_map = aligned_edges[best_key]
            if best_orient == "fwd":
                seed_constructions[best_key].append(pat)
                report.constructions_aligned_fwd += 1
                for (x, y), c in pairs.items():
                    if (x, y) in seed_pairs[best_key]:
                        corroborated.add((best_key, x, y))
                    target_map[(x, y)] = target_map.get((x, y), 0) + c
            else:
                seed_inv_constructions[best_key].append(pat)
                report.constructions_aligned_inv += 1
                for (x, y), c in pairs.items():
                    if (y, x) in seed_pairs[best_key]:
                        corroborated.add((best_key, y, x))
                    target_map[(y, x)] = target_map.get((y, x), 0) + c
            alignment_examples.append((
                best_score,
                {
                    "construction": pat,
                    "relation": best_key,
                    "orientation": best_orient,
                    "score": round(best_score, 4),
                    "shared_pairs": best_shared,
                    "construction_pairs": len(pairs),
                },
            ))
        elif len(pairs) >= min_induced_support:
            unaligned_constrs[pat] = pairs

    # Cluster remaining high-support constructions into latent induced relations
    induced_clusters: list[dict[str, Any]] = []
    pair_to_cluster: dict[tuple[str, str], list[int]] = defaultdict(list)
    rev_pair_to_cluster: dict[tuple[str, str], list[int]] = defaultdict(list)

    def add_to_cluster(cid: int, new_pairs: dict[tuple[str, str], int]) -> None:
        """Merge pairs into a cluster, keeping both lookup indices complete."""
        known = induced_clusters[cid]["pairs"]
        for (x, y), c in new_pairs.items():
            if (x, y) not in known:
                pair_to_cluster[(x, y)].append(cid)
                rev_pair_to_cluster[(y, x)].append(cid)
            known[(x, y)] = known.get((x, y), 0) + c

    # Ties are broken by name, so the result does not depend on the order of the observations.
    for pat, pairs in sorted(unaligned_constrs.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        rev_pairs = {(y, x): c for (x, y), c in pairs.items()}
        fwd_c: Counter[int] = Counter()
        inv_c: Counter[int] = Counter()
        for pair in pairs:
            for cid in pair_to_cluster.get(pair, ()):
                fwd_c[cid] += 1
            for cid in rev_pair_to_cluster.get(pair, ()):
                inv_c[cid] += 1
        best_cid: int | None = None
        best_orient = "fwd"
        best_score = 0.0
        for cid, shared in sorted(fwd_c.items()):
            if shared < min_shared_pairs:
                continue
            cos, _ = _pair_cosine(pairs, induced_clusters[cid]["pairs"])
            if cos > best_score:
                best_score, best_cid, best_orient = cos, cid, "fwd"
        for cid, shared in sorted(inv_c.items()):
            if shared < min_shared_pairs:
                continue
            cos, _ = _pair_cosine(rev_pairs, induced_clusters[cid]["pairs"])
            if cos > best_score:
                best_score, best_cid, best_orient = cos, cid, "inv"
        if best_cid is not None and best_score >= induced_cluster_threshold:
            if best_orient == "fwd":
                induced_clusters[best_cid]["constructions"].append(pat)
                add_to_cluster(best_cid, pairs)
            else:
                induced_clusters[best_cid]["inverse_constructions"].append(pat)
                add_to_cluster(best_cid, rev_pairs)
        elif len(induced_clusters) < max_induced_relations:
            cid = len(induced_clusters)
            induced_clusters.append({
                "label": f"induced:{pat.replace(' ', '_')}",
                "pairs": {},
                "constructions": [pat],
                "inverse_constructions": [],
            })
            add_to_cluster(cid, pairs)

    # Register relations and write consolidated typed synapses into store
    edges_to_write: list[tuple[str, int, str, float, int]] = []

    for key, pairs in aligned_edges.items():
        constrs = seed_constructions.get(key, [])
        inv_constrs = seed_inv_constructions.get(key, [])
        source_kind = "hybrid" if (constrs or inv_constrs) else "infobox"
        rid = store.register_typed_relation(
            key,
            source=source_kind,
            support=len(pairs),
            constructions=constrs[:32],
            inverse_constructions=inv_constrs[:32],
        )
        report.infobox_relations += 1
        seed_set = seed_pairs[key]
        for (x, y), sup in pairs.items():
            in_seed = (x, y) in seed_set
            if in_seed:
                bonus = 0.05 if (key, x, y) in corroborated else 0.0
                weight = min(0.99, 0.85 + 0.04 * math.log1p(sup) + bonus)
            else:
                weight = min(0.90, 0.65 + 0.08 * math.log1p(sup))
            edges_to_write.append((x, rid, y, weight, sup))

    for cl in induced_clusters:
        pairs = cl["pairs"]
        rid = store.register_typed_relation(
            cl["label"],
            source="induced",
            support=len(pairs),
            constructions=cl["constructions"][:32],
            inverse_constructions=cl["inverse_constructions"][:32],
        )
        report.induced_relations += 1
        for (x, y), sup in pairs.items():
            weight = min(0.88, 0.60 + 0.08 * math.log1p(sup))
            edges_to_write.append((x, rid, y, weight, sup))

    report.typed_synapses_written = store.add_typed_synapses(edges_to_write)
    alignment_examples.sort(key=lambda kv: (-kv[0], -kv[1]["shared_pairs"]))
    report.example_alignments = [item for _, item in alignment_examples[:25]]
    spool.unlink(missing_ok=True)
    return report
