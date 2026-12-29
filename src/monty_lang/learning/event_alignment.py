"""Stage 3 Component C: 0-LLM Surface-to-Frame Alignment Consolidation.

Induces latent EventFrame clusters and probabilistic (surface_slot -> frame_slot)
Alignment tables purely from shared grounded participant co-occurrence across
surface constructions — zero LLMs, zero hand-coded verb-pair dictionaries.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from monty_lang.storage.event_frames import (
    ALIGNMENT_DTYPE,
    BINDING_DTYPE,
    CONSTRUCTION_DTYPE,
    EVENT_FRAME_DTYPE,
    EVENT_INSTANCE_DTYPE,
    SPAN_DTYPE,
    U32_DTYPE,
    EventFrameStore,
    _pack_postings,
    _SymbolIndex,
)


@dataclass(frozen=True, slots=True)
class SurfaceMention:
    """One grounded surface observation of an event construction."""

    pattern: str
    slot_entities: tuple[str, ...]
    evidence_id: str = ""
    time_id: str = ""
    place_id: str = ""
    event_group: str = ""


def extract_surface_mention(
    text: str,
    entity_spans: Sequence[tuple[int, int, str]],
    *,
    evidence_id: str = "",
    time_id: str = "",
    place_id: str = "",
    event_group: str = "",
) -> SurfaceMention:
    """Replace grounded character spans with positional [0], [1], ... slots (0 regex trees)."""
    ordered = sorted(entity_spans, key=lambda item: (item[0], item[1]))
    parts: list[str] = []
    entities: list[str] = []
    cursor = 0
    for idx, (start, end, ent_id) in enumerate(ordered):
        if start < cursor or end < start:
            continue
        parts.append(text[cursor:start])
        parts.append(f"[{idx}]")
        entities.append(ent_id)
        cursor = end
    parts.append(text[cursor:])
    normalized = " ".join("".join(parts).strip().rstrip(".,;!?").lower().split())
    return SurfaceMention(
        pattern=normalized,
        slot_entities=tuple(entities),
        evidence_id=evidence_id,
        time_id=time_id,
        place_id=place_id,
        event_group=event_group,
    )


class EventAlignmentConsolidator:
    """Offline 0-LLM consolidator inducing EventFrames and slot alignments from mention pairs."""

    def __init__(self) -> None:
        self._pattern_support: Counter[str] = Counter()
        self._pattern_arity: dict[str, int] = {}
        # Pairwise pattern co-occurrence: (p1, p2) with p1 < p2 -> count
        self._pair_support: Counter[tuple[str, str]] = Counter()
        # Directed slot co-occurrence: (p1, p2) -> Counter[(s1, s2)]
        self._slot_counts: dict[tuple[str, str], Counter[tuple[int, int]]] = defaultdict(Counter)
        self.pairs_observed: int = 0
        # Mentions already counted, by identity. Holding them keeps their id() from being reused.
        self._counted: dict[int, SurfaceMention] = {}

    def observe_mention(self, mention: SurfaceMention) -> None:
        """Count one surface observation.

        Each ``SurfaceMention`` object is one observation: it supports its pattern once, no matter
        how many other mentions it is later compared with.
        """
        pat = mention.pattern
        if not pat or id(mention) in self._counted:
            return
        self._counted[id(mention)] = mention
        self._pattern_support[pat] += 1
        arity = len(mention.slot_entities)
        prev = self._pattern_arity.get(pat, 0)
        if arity > prev:
            self._pattern_arity[pat] = arity

    def observe_pair(self, mention_a: SurfaceMention, mention_b: SurfaceMention) -> bool:
        """Observe two co-referent mentions and accumulate slot-to-slot alignment counts."""
        self.observe_mention(mention_a)
        self.observe_mention(mention_b)
        pa, pb = mention_a.pattern, mention_b.pattern
        if not pa or not pb or pa == pb:
            return False
        # Canonicalize order so pair stats are symmetric
        if pa > pb:
            pa, pb = pb, pa
            mention_a, mention_b = mention_b, mention_a

        # Map each entity to its unique slot index (skip ambiguous duplicate entities in one mention)
        slots_a: dict[str, int] = {}
        dup_a: set[str] = set()
        for idx, ent in enumerate(mention_a.slot_entities):
            if not ent:
                continue
            if ent in slots_a:
                dup_a.add(ent)
            else:
                slots_a[ent] = idx
        slots_b: dict[str, int] = {}
        dup_b: set[str] = set()
        for idx, ent in enumerate(mention_b.slot_entities):
            if not ent:
                continue
            if ent in slots_b:
                dup_b.add(ent)
            else:
                slots_b[ent] = idx

        matches: list[tuple[int, int]] = []
        for ent, sa in slots_a.items():
            if ent in dup_a or ent in dup_b:
                continue
            sb = slots_b.get(ent)
            if sb is not None:
                matches.append((sa, sb))

        if len(matches) < 2:
            return False

        pair_key = (pa, pb)
        self._pair_support[pair_key] += 1
        sc = self._slot_counts[pair_key]
        for sa, sb in matches:
            sc[(sa, sb)] += 1
        self.pairs_observed += 1
        return True

    def observe_group(self, mentions: Sequence[SurfaceMention]) -> int:
        """Observe all distinct-pattern pairs within a co-referent event group."""
        n = len(mentions)
        for mention in mentions:
            self.observe_mention(mention)
        added = 0
        for i in range(n):
            for j in range(i + 1, n):
                if self.observe_pair(mentions[i], mentions[j]):
                    added += 1
        return added

    def observe_corpus(self, mentions: Iterable[SurfaceMention]) -> int:
        """Automatically block mentions by event_group or shared entity-pair+time/place."""
        explicit_groups: dict[str, list[SurfaceMention]] = defaultdict(list)
        implicit_blocks: dict[tuple[str, str, str, str], list[SurfaceMention]] = defaultdict(list)
        for m in mentions:
            self.observe_mention(m)  # whether or not it can be paired with anything
            if m.event_group:
                explicit_groups[m.event_group].append(m)
            else:
                uniq = sorted({e for e in m.slot_entities if e})
                # Preblock on every two sorted participants + time/place
                for i in range(len(uniq)):
                    for j in range(i + 1, len(uniq)):
                        implicit_blocks[(uniq[i], uniq[j], m.time_id, m.place_id)].append(m)
        added = 0
        for grp in explicit_groups.values():
            added += self.observe_group(grp)
        seen_pairs: set[tuple[int, int]] = set()
        for blk in implicit_blocks.values():
            for i in range(len(blk)):
                for j in range(i + 1, len(blk)):
                    key = (id(blk[i]), id(blk[j]))
                    if key in seen_pairs:
                        continue
                    seen_pairs.add(key)
                    if self.observe_pair(blk[i], blk[j]):
                        added += 1
        return added

    def _edge_alignment_quality(
        self, pa: str, pb: str, min_purity: float, min_aligned_slots: int
    ) -> tuple[bool, float]:
        sc = self._slot_counts.get((pa, pb))
        if not sc:
            return False, 0.0
        by_a: dict[int, Counter[int]] = defaultdict(Counter)
        by_b: dict[int, Counter[int]] = defaultdict(Counter)
        for (sa, sb), cnt in sc.items():
            by_a[sa][sb] += cnt
            by_b[sb][sa] += cnt
        # Verify 1-to-1 mutual dominant slot alignment
        aligned_purities: list[float] = []
        for sa, targets in by_a.items():
            sb, top_cnt = targets.most_common(1)[0]
            tot_a = sum(targets.values())
            back_sa, back_cnt = by_b[sb].most_common(1)[0]
            tot_b = sum(by_b[sb].values())
            if back_sa != sa:
                continue
            purity = min(top_cnt / tot_a, back_cnt / tot_b)
            if purity >= min_purity:
                aligned_purities.append(purity)
        if len(aligned_purities) < min_aligned_slots:
            return False, 0.0
        return True, float(sum(aligned_purities) / len(aligned_purities))

    def _directed_counts(self, src: str, dst: str) -> dict[int, Counter[int]]:
        out: dict[int, Counter[int]] = defaultdict(Counter)
        if src < dst:
            for (sa, sb), cnt in self._slot_counts.get((src, dst), {}).items():
                out[sa][sb] += cnt
        else:
            for (sa, sb), cnt in self._slot_counts.get((dst, src), {}).items():
                out[sb][sa] += cnt
        return out

    def consolidate(
        self,
        *,
        min_pair_support: int = 2,
        min_purity: float = 0.70,
        min_aligned_slots: int = 2,
        refine_iters: int = 3,
    ) -> EventFrameStore:
        """Cluster surface patterns into EventFrames and solve probabilistic slot alignments."""
        adj: dict[str, dict[str, float]] = defaultdict(dict)
        for (pa, pb), sup in self._pair_support.items():
            if sup < min_pair_support:
                continue
            ok, purity = self._edge_alignment_quality(pa, pb, min_purity, min_aligned_slots)
            if ok:
                w = float(sup) * purity
                adj[pa][pb] = w
                adj[pb][pa] = w

        all_patterns = sorted(
            p for p, sup in self._pattern_support.items() if sup >= 1
        )
        visited: set[str] = set()
        components: list[list[str]] = []
        for p in all_patterns:
            if p in visited:
                continue
            stack = [p]
            comp: list[str] = []
            visited.add(p)
            while stack:
                cur = stack.pop()
                comp.append(cur)
                for nxt in sorted(adj.get(cur, {})):
                    if nxt not in visited:
                        visited.add(nxt)
                        stack.append(nxt)
            comp.sort(key=lambda x: (-self._pattern_support[x], x))
            components.append(comp)

        # Sort components deterministically by total support descending
        components.sort(
            key=lambda c: (-sum(self._pattern_support[x] for x in c), c[0])
        )

        patterns_sym = _SymbolIndex()
        roles_sym = _SymbolIndex()
        frame_labels: list[str] = []
        frame_rows: list[tuple[int, int, int, int, int, int]] = []
        event_role_list: list[int] = []
        constr_rows: list[tuple[int, int, int, int, float, int]] = []
        align_rows: list[tuple[int, int, float]] = []

        for frame_id, comp in enumerate(components):
            root = comp[0]
            frame_labels.append(f"frame_{frame_id}:{root[:40]}")
            root_arity = self._pattern_arity.get(root, 0)
            next_frame_slot = root_arity
            # slot_probs[pattern][surface_slot] = {frame_slot: prob}
            slot_probs: dict[str, dict[int, dict[int, float]]] = {}
            slot_probs[root] = {s: {s: 1.0} for s in range(root_arity)}

            # Propagate along maximum-weight spanning tree from root
            aligned: set[str] = {root}
            remaining = set(comp) - aligned
            while remaining:
                best_edge: tuple[float, str, str] | None = None
                for u in aligned:
                    for v, w in adj.get(u, {}).items():
                        if v in remaining and (best_edge is None or w > best_edge[0]):
                                best_edge = (w, u, v)
                if best_edge is None:
                    break
                _, _, target = best_edge
                arity_t = self._pattern_arity.get(target, 0)
                probs_t: dict[int, dict[int, float]] = {}
                for s_t in range(arity_t):
                    votes: dict[int, float] = defaultdict(float)
                    for nbr in aligned:
                        if nbr not in adj.get(target, {}):
                            continue
                        dcounts = self._directed_counts(nbr, target)
                        for s_u, tgt_counter in dcounts.items():
                            cnt = tgt_counter.get(s_t, 0)
                            if cnt <= 0:
                                continue
                            for f_slot, pr in slot_probs[nbr].get(s_u, {}).items():
                                votes[f_slot] += float(cnt) * pr
                    tot_v = sum(votes.values())
                    if tot_v > 0.0:
                        probs_t[s_t] = {fs: v / tot_v for fs, v in votes.items()}
                    else:
                        probs_t[s_t] = {next_frame_slot: 1.0}
                        next_frame_slot += 1
                slot_probs[target] = probs_t
                aligned.add(target)
                remaining.remove(target)

            # Iterative global refinement across all edges in the component
            for _ in range(max(0, refine_iters)):
                updated: dict[str, dict[int, dict[int, float]]] = {root: slot_probs[root]}
                for pat in comp:
                    if pat == root or pat not in slot_probs:
                        continue
                    arity_p = self._pattern_arity.get(pat, 0)
                    new_p: dict[int, dict[int, float]] = {}
                    for s_p in range(arity_p):
                        votes = defaultdict(float)
                        for nbr in adj.get(pat, {}):
                            if nbr not in slot_probs:
                                continue
                            dcounts = self._directed_counts(nbr, pat)
                            for s_u, tgt_counter in dcounts.items():
                                cnt = tgt_counter.get(s_p, 0)
                                if cnt <= 0:
                                    continue
                                for f_slot, pr in slot_probs[nbr].get(s_u, {}).items():
                                    votes[f_slot] += float(cnt) * pr
                        tot_v = sum(votes.values())
                        if tot_v > 0.0:
                            new_p[s_p] = {fs: v / tot_v for fs, v in votes.items()}
                        else:
                            new_p[s_p] = slot_probs[pat].get(s_p, {})
                    updated[pat] = new_p
                slot_probs = updated

            # Collect frame roles and pack constructions/alignments
            used_roles = sorted(
                {
                    fs
                    for p_map in slot_probs.values()
                    for f_map in p_map.values()
                    for fs in f_map
                }
            )
            for r in used_roles:
                roles_sym.intern(f"role_{r}")

            r_off = len(event_role_list)
            event_role_list.extend(used_roles)
            r_len = len(used_roles)

            c_off = len(constr_rows)
            frame_sup = 0
            for pat in comp:
                if pat not in slot_probs:
                    continue
                pid = patterns_sym.intern(pat)
                p_sup = int(self._pattern_support[pat])
                frame_sup += p_sup
                a_off = len(align_rows)
                best_probs: list[float] = []
                for s_slot in sorted(slot_probs[pat]):
                    f_map = slot_probs[pat][s_slot]
                    if not f_map:
                        continue
                    # Store all non-trivial alignment hypotheses (prob >= 0.05)
                    sorted_f = sorted(f_map.items(), key=lambda kv: (-kv[1], kv[0]))
                    best_probs.append(sorted_f[0][1])
                    for fs, pr in sorted_f:
                        if pr >= 0.05:
                            align_rows.append((int(s_slot), int(fs), float(pr)))
                a_len = len(align_rows) - a_off
                conf = float(sum(best_probs) / len(best_probs)) if best_probs else 0.0
                constr_rows.append((pid, frame_id, a_off, a_len, conf, p_sup))
            c_len = len(constr_rows) - c_off
            frame_rows.append((frame_id, frame_sup, r_off, r_len, c_off, c_len))

        frames_arr = np.array(frame_rows, dtype=EVENT_FRAME_DTYPE) if frame_rows else np.empty(0, dtype=EVENT_FRAME_DTYPE)
        roles_arr = np.array(event_role_list, dtype=U32_DTYPE) if event_role_list else np.empty(0, dtype=U32_DTYPE)
        constrs_arr = np.array(constr_rows, dtype=CONSTRUCTION_DTYPE) if constr_rows else np.empty(0, dtype=CONSTRUCTION_DTYPE)
        aligns_arr = np.array(align_rows, dtype=ALIGNMENT_DTYPE) if align_rows else np.empty(0, dtype=ALIGNMENT_DTYPE)

        pat_buckets: list[list[int]] = [[] for _ in range(len(patterns_sym))]
        for cidx, row in enumerate(constr_rows):
            pat_buckets[row[0]].append(cidx)
        pat_span, pat_post = _pack_postings(pat_buckets)

        return EventFrameStore(
            frames=frames_arr,
            event_roles=roles_arr,
            constructions=constrs_arr,
            alignments=aligns_arr,
            instances=np.empty(0, dtype=EVENT_INSTANCE_DTYPE),
            bindings=np.empty(0, dtype=BINDING_DTYPE),
            pattern_span=pat_span,
            pattern_postings=pat_post,
            entity_span=np.empty(0, dtype=SPAN_DTYPE),
            entity_postings=np.empty(0, dtype=U32_DTYPE),
            frame_span=np.empty(0, dtype=SPAN_DTYPE),
            frame_postings=np.empty(0, dtype=U32_DTYPE),
            patterns=patterns_sym,
            roles=roles_sym,
            entities=_SymbolIndex(),
            evidence=_SymbolIndex(),
            times=_SymbolIndex(),
            places=_SymbolIndex(),
            frame_labels=frame_labels,
            directory=None,
            read_only=False,
        )
