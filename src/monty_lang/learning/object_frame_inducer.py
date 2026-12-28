"""Stage 4 Component B: 0-LLM Object Reference-Frame Inducer.

Implements Astra Section 8.7 & 9.5:
  1. Derives candidate poses per object frame from recurring typed paths.
  2. Performs frame-relative pose merging by comparing predictive emission and
     outgoing transition distributions (Jensen-Shannon similarity) plus
     low co-occurrence within the same frame — so equivalent paths merge inside
     one frame (e.g. HANDLE / GRIPPING_COMPONENT in CUP) while staying distinct
     in frames where their predictive distributions diverge (e.g. MACHINE).
  3. Estimates smoothed pose-conditioned transition probabilities P(dst | pose, action)
     and emission probabilities P(feature | pose).
  4. Estimates frame-local conditional dependencies LLR(pred_feat at pose_j | cond_feat at pose_i).
  5. Compiles directly into the immutable native mmap ObjectFrameStore.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np

from monty_lang.storage.object_frames import (
    DEPENDENCY_DTYPE,
    OBJECT_FRAME_DTYPE,
    OUTCOME_DTYPE,
    POSE_DTYPE,
    TRANSITION_DTYPE,
    ObjectFrameStore,
)


@dataclass(frozen=True, slots=True)
class PathObservation:
    path: str
    feature: str


@dataclass(frozen=True, slots=True)
class TransitionObservation:
    src_path: str
    action: str
    dst_path: str


@dataclass(frozen=True, slots=True)
class ObjectExemplar:
    exemplar_id: str
    frame_concept: str
    observations: tuple[PathObservation, ...]
    transitions: tuple[TransitionObservation, ...] = ()


def _js_similarity(dist_a: Mapping[object, float], dist_b: Mapping[object, float]) -> float:
    """Return 1 - Jensen-Shannon divergence (base 2) in [0, 1]."""
    if not dist_a or not dist_b:
        return 0.0
    keys = set(dist_a) | set(dist_b)
    jsd = 0.0
    for k in keys:
        pa = dist_a.get(k, 0.0)
        pb = dist_b.get(k, 0.0)
        m = 0.5 * (pa + pb)
        if pa > 0.0:
            jsd += 0.5 * pa * math.log2(pa / m)
        if pb > 0.0:
            jsd += 0.5 * pb * math.log2(pb / m)
    return max(0.0, min(1.0, 1.0 - jsd))


def _normalize_counter(counts: Counter[object]) -> dict[object, float]:
    total = sum(counts.values())
    if total <= 0:
        return {}
    inv = 1.0 / total
    return {k: v * inv for k, v in counts.items()}


class _UnionFind:
    def __init__(self, items: Iterable[str]) -> None:
        self.parent: dict[str, str] = {x: x for x in items}

    def find(self, x: str) -> str:
        p = self.parent[x]
        while p != self.parent[p]:
            self.parent[p] = self.parent[self.parent[p]]
            p = self.parent[p]
        self.parent[x] = p
        return p

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


class ObjectFrameInducer:
    """0-LLM consolidator that induces navigable ObjectFrameStores from exemplars."""

    def __init__(
        self,
        *,
        root_path: str = "ROOT",
        derive_path_transitions: bool = True,
    ) -> None:
        self.root_path = root_path
        self.derive_path_transitions = derive_path_transitions
        self._frame_support: Counter[str] = Counter()
        self._path_support: dict[str, Counter[str]] = defaultdict(Counter)
        self._path_emissions: dict[str, dict[str, Counter[str]]] = defaultdict(
            lambda: defaultdict(Counter)
        )
        self._path_transitions: dict[str, dict[str, Counter[tuple[str, str]]]] = defaultdict(
            lambda: defaultdict(Counter)
        )
        # Per-frame list of exemplar observation dicts: {path: feature}
        self._frame_exemplar_obs: dict[str, list[dict[str, str]]] = defaultdict(list)

    def observe(self, exemplar: ObjectExemplar) -> None:
        fc = exemplar.frame_concept
        self._frame_support[fc] += 1
        self._path_support[fc][self.root_path] += 1

        obs_map: dict[str, str] = {}
        observed_paths: set[str] = {self.root_path}

        for ob in exemplar.observations:
            p = ob.path
            observed_paths.add(p)
            self._path_emissions[fc][p][ob.feature] += 1
            obs_map[p] = ob.feature

        explicit_pairs: set[tuple[str, str, str]] = set()
        for tr in exemplar.transitions:
            observed_paths.add(tr.src_path)
            observed_paths.add(tr.dst_path)
            self._path_transitions[fc][tr.src_path][(tr.action, tr.dst_path)] += 1
            explicit_pairs.add((tr.src_path, tr.action, tr.dst_path))

        if self.derive_path_transitions:
            for p in observed_paths:
                if p == self.root_path:
                    continue
                parts = p.split("/")
                if len(parts) >= 3 and parts[0] == self.root_path:
                    action = parts[1]
                    key = (self.root_path, action, p)
                    if key not in explicit_pairs:
                        self._path_transitions[fc][self.root_path][(action, p)] += 1

        for p in observed_paths:
            if p != self.root_path:
                self._path_support[fc][p] += 1

        if obs_map:
            self._frame_exemplar_obs[fc].append(obs_map)

    def observe_corpus(self, exemplars: Iterable[ObjectExemplar]) -> None:
        for ex in exemplars:
            self.observe(ex)

    def consolidate(
        self,
        *,
        min_frame_support: int = 1,
        min_pose_support: int = 2,
        merge_emission_threshold: float = 0.80,
        merge_transition_threshold: float = 0.80,
        max_merge_cooccurrence: float = 0.25,
        emission_smoothing: float = 0.5,
        transition_smoothing: float = 0.25,
        min_dep_support: int = 5,
        dep_alpha: float = 2.0,
        min_abs_llr: float = 0.30,
        max_abs_llr: float = 2.5,
        max_deps_per_pose: int = 128,
    ) -> ObjectFrameStore:
        """Compile accumulated observations into an immutable ObjectFrameStore."""
        concepts: list[str] = []
        concept_to_id: dict[str, int] = {}
        paths: list[str] = []
        path_to_id: dict[str, int] = {}
        actions: list[str] = []
        action_to_id: dict[str, int] = {}
        features: list[str] = []
        feature_to_id: dict[str, int] = {}

        def intern_concept(name: str) -> int:
            idx = concept_to_id.get(name)
            if idx is None:
                idx = len(concepts)
                concepts.append(name)
                concept_to_id[name] = idx
            return idx

        def intern_path(name: str) -> int:
            idx = path_to_id.get(name)
            if idx is None:
                idx = len(paths)
                paths.append(name)
                path_to_id[name] = idx
            return idx

        def intern_action(name: str) -> int:
            idx = action_to_id.get(name)
            if idx is None:
                idx = len(actions)
                actions.append(name)
                action_to_id[name] = idx
            return idx

        def intern_feature(name: str) -> int:
            idx = feature_to_id.get(name)
            if idx is None:
                idx = len(features)
                features.append(name)
                feature_to_id[name] = idx
            return idx

        frame_rows: list[tuple[int, int, int, int, int, int]] = []
        pose_rows: list[tuple[int, int, int, int, int, int, int, int]] = []
        transition_rows: list[tuple[int, int, int, float]] = []
        emission_rows: list[tuple[int, int, float, int]] = []
        dependency_rows: list[tuple[int, int, int, float]] = []

        path_aliases: dict[str, dict[str, int]] = {}
        merged_pose_groups: dict[str, list[list[str]]] = {}

        valid_frames = sorted(
            fc for fc, sup in self._frame_support.items() if sup >= min_frame_support
        )

        for fc in valid_frames:
            frame_id = len(frame_rows)
            cid = intern_concept(fc)
            support = self._frame_support[fc]

            # 1. Select candidate poses for this frame.
            cand_paths = sorted(
                p
                for p, cnt in self._path_support[fc].items()
                if p == self.root_path or cnt >= min_pose_support
            )
            if self.root_path not in cand_paths:
                cand_paths.insert(0, self.root_path)

            # 2. Frame-relative pose merging (Section 8.7).
            non_root = [p for p in cand_paths if p != self.root_path]
            uf = _UnionFind(non_root)

            # Build normalized predictive signatures and exemplar sets per candidate path.
            em_dists: dict[str, dict[object, float]] = {
                p: _normalize_counter(self._path_emissions[fc][p]) for p in non_root
            }
            tr_dists: dict[str, dict[object, float]] = {
                p: _normalize_counter(self._path_transitions[fc][p]) for p in non_root
            }
            path_ex_sets: dict[str, set[int]] = defaultdict(set)
            ex_list = self._frame_exemplar_obs[fc]
            for ex_idx, obs_map in enumerate(ex_list):
                for p in obs_map:
                    path_ex_sets[p].add(ex_idx)

            for i in range(len(non_root)):
                p1 = non_root[i]
                e1 = em_dists[p1]
                t1 = tr_dists[p1]
                s1 = path_ex_sets[p1]
                if not e1 and not t1:
                    continue
                for j in range(i + 1, len(non_root)):
                    p2 = non_root[j]
                    e2 = em_dists[p2]
                    t2 = tr_dists[p2]
                    s2 = path_ex_sets[p2]
                    if not e2 and not t2:
                        continue

                    # Check exemplar co-occurrence: structural aliases rarely co-occur in the same exemplar.
                    denom = min(len(s1), len(s2))
                    if denom > 0:
                        co_rate = len(s1 & s2) / denom
                        if co_rate > max_merge_cooccurrence:
                            continue

                    # Compare emission distributions.
                    if e1 and e2:
                        em_sim = _js_similarity(e1, e2)
                        if em_sim < merge_emission_threshold:
                            continue
                    elif bool(e1) != bool(e2):
                        continue

                    # Compare outgoing transition distributions.
                    if t1 and t2:
                        tr_sim = _js_similarity(t1, t2)
                        if tr_sim < merge_transition_threshold:
                            continue
                    elif bool(t1) != bool(t2):
                        continue

                    uf.union(p1, p2)

            clusters: dict[str, list[str]] = defaultdict(list)
            for p in non_root:
                clusters[uf.find(p)].append(p)

            # Pick canonical path for each cluster (highest support, then lexicographically smallest).
            raw_to_canonical: dict[str, str] = {self.root_path: self.root_path}
            canonical_paths: list[str] = [self.root_path]
            frame_merged_groups: list[list[str]] = []

            for members in clusters.values():
                members_sorted = sorted(
                    members,
                    key=lambda p: (-self._path_support[fc][p], p),
                )
                canon = members_sorted[0]
                canonical_paths.append(canon)
                for m in members_sorted:
                    raw_to_canonical[m] = canon
                if len(members_sorted) > 1:
                    frame_merged_groups.append(members_sorted)

            canonical_paths = [self.root_path] + sorted(
                p for p in canonical_paths if p != self.root_path
            )
            if frame_merged_groups:
                frame_merged_groups.sort()
                merged_pose_groups[fc] = frame_merged_groups

            # Assign contiguous global pose IDs for this frame.
            poses_first = len(pose_rows)
            canon_to_pose_id: dict[str, int] = {}
            for offset, cp in enumerate(canonical_paths):
                canon_to_pose_id[cp] = poses_first + offset
            root_pose_id = canon_to_pose_id[self.root_path]

            # Record frame-relative surface path aliases -> canonical pose_id.
            frame_aliases: dict[str, int] = {}
            for raw_p, canon_p in raw_to_canonical.items():
                frame_aliases[raw_p] = canon_to_pose_id[canon_p]
            path_aliases[fc] = frame_aliases

            # 3. Aggregate emissions & transitions on canonical poses.
            canon_em_counts: dict[int, Counter[int]] = defaultdict(Counter)
            canon_tr_counts: dict[int, dict[int, Counter[int]]] = defaultdict(
                lambda: defaultdict(Counter)
            )

            for raw_p, feat_counter in self._path_emissions[fc].items():
                canon_p = raw_to_canonical.get(raw_p)
                if canon_p is None:
                    continue
                pid = canon_to_pose_id[canon_p]
                for feat_name, cnt in feat_counter.items():
                    fid = intern_feature(feat_name)
                    canon_em_counts[pid][fid] += cnt

            for raw_src, tr_counter in self._path_transitions[fc].items():
                canon_src = raw_to_canonical.get(raw_src)
                if canon_src is None:
                    continue
                src_pid = canon_to_pose_id[canon_src]
                for (act_name, raw_dst), cnt in tr_counter.items():
                    canon_dst = raw_to_canonical.get(raw_dst)
                    if canon_dst is None:
                        continue
                    dst_pid = canon_to_pose_id[canon_dst]
                    aid = intern_action(act_name)
                    canon_tr_counts[src_pid][aid][dst_pid] += cnt

            # Compute base emission probabilities per canonical pose.
            base_em_probs: dict[int, dict[int, float]] = {}
            for cp in canonical_paths:
                pid = canon_to_pose_id[cp]
                counts = canon_em_counts.get(pid)
                if not counts:
                    base_em_probs[pid] = {}
                    continue
                total = sum(counts.values())
                k_feats = len(counts)
                denom = total + emission_smoothing * k_feats
                base_em_probs[pid] = {
                    fid: (cnt + emission_smoothing) / denom for fid, cnt in counts.items()
                }

            # 4. Estimate frame-local conditional dependencies LLR(pred_feat at pred_pose | cond_feat at cond_pose).
            # Remap each exemplar's observations to canonical (pose_id -> feature_id).
            remapped_exemplars: list[dict[int, int]] = []
            for obs_map in ex_list:
                mapped: dict[int, int] = {}
                for raw_p, feat_name in obs_map.items():
                    canon_p = raw_to_canonical.get(raw_p)
                    if canon_p is None:
                        continue
                    fid = feature_to_id.get(feat_name)
                    if fid is None:
                        continue
                    mapped[canon_to_pose_id[canon_p]] = fid
                if len(mapped) >= 2:
                    remapped_exemplars.append(mapped)

            # Pairwise co-occurrence counts: (pred_pose, cond_pose, cond_feat) -> Counter[pred_feat]
            pair_counts: dict[tuple[int, int, int], Counter[int]] = defaultdict(Counter)
            pair_totals: Counter[tuple[int, int, int]] = Counter()
            for mapped in remapped_exemplars:
                items = list(mapped.items())
                n_items = len(items)
                for i in range(n_items):
                    p_i, f_i = items[i]
                    for j in range(n_items):
                        if i == j:
                            continue
                        p_j, f_j = items[j]
                        key = (p_j, p_i, f_i)
                        pair_counts[key][f_j] += 1
                        pair_totals[key] += 1

            pose_deps: dict[int, list[tuple[int, int, int, float]]] = defaultdict(list)
            for (pred_pid, cond_pid, cond_fid), total_cond in pair_totals.items():
                if total_cond < min_dep_support:
                    continue
                base_probs = base_em_probs.get(pred_pid)
                if not base_probs or len(base_probs) < 2:
                    continue
                obs_pred_counts = pair_counts[(pred_pid, cond_pid, cond_fid)]
                # Evaluate LLR for all candidate features of pred_pid (both positive and negative signals).
                for pred_fid, p_base in base_probs.items():
                    if p_base <= 0.0:
                        continue
                    cnt_joint = obs_pred_counts.get(pred_fid, 0)
                    p_cond = (cnt_joint + dep_alpha * p_base) / (total_cond + dep_alpha)
                    llr = math.log(max(p_cond, 1e-9) / max(p_base, 1e-9))
                    if abs(llr) >= min_abs_llr:
                        llr_clipped = max(-max_abs_llr, min(max_abs_llr, llr))
                        pose_deps[pred_pid].append((cond_pid, cond_fid, pred_fid, llr_clipped))

            # 5. Emit contiguous pose, transition, emission, and dependency records for this frame.
            for cp in canonical_paths:
                pid = canon_to_pose_id[cp]
                cp_id = intern_path(cp)

                # Transitions
                t_first = len(transition_rows)
                by_act = canon_tr_counts.get(pid, {})
                for aid in sorted(by_act):
                    dst_counts = by_act[aid]
                    tot_a = sum(dst_counts.values())
                    k_dst = len(dst_counts)
                    denom_a = tot_a + transition_smoothing * k_dst
                    for dst_pid, cnt in sorted(dst_counts.items(), key=lambda x: (-x[1], x[0])):
                        prob = (cnt + transition_smoothing) / denom_a
                        transition_rows.append((aid, dst_pid, cnt, float(prob)))
                t_count = len(transition_rows) - t_first

                # Emissions
                e_first = len(emission_rows)
                em_counts = canon_em_counts.get(pid, Counter())
                em_probs = base_em_probs.get(pid, {})
                for fid, prob in sorted(em_probs.items(), key=lambda x: (-x[1], x[0])):
                    emission_rows.append((fid, em_counts.get(fid, 0), float(prob), 0))
                e_count = len(emission_rows) - e_first

                # Dependencies (keep top-K strongest by |LLR|)
                d_first = len(dependency_rows)
                deps = pose_deps.get(pid, [])
                if len(deps) > max_deps_per_pose:
                    deps.sort(key=lambda x: -abs(x[3]))
                    deps = deps[:max_deps_per_pose]
                deps.sort(key=lambda x: (x[0], x[1], -abs(x[3]), x[2]))
                for cond_pid, cond_fid, pred_fid, llr_val in deps:
                    dependency_rows.append((cond_pid, cond_fid, pred_fid, float(llr_val)))
                d_count = len(dependency_rows) - d_first

                pose_rows.append((frame_id, cp_id, t_first, t_count, e_first, e_count, d_first, d_count))

            poses_count = len(pose_rows) - poses_first
            frame_rows.append((cid, support, poses_first, poses_count, root_pose_id, 0))

        return ObjectFrameStore(
            frames=np.array(frame_rows, dtype=OBJECT_FRAME_DTYPE),
            poses=np.array(pose_rows, dtype=POSE_DTYPE),
            transitions=np.array(transition_rows, dtype=TRANSITION_DTYPE),
            emissions=np.array(emission_rows, dtype=OUTCOME_DTYPE),
            dependencies=np.array(dependency_rows, dtype=DEPENDENCY_DTYPE),
            concepts=concepts,
            paths=paths,
            actions=actions,
            features=features,
            path_aliases=path_aliases,
            merged_pose_groups=merged_pose_groups,
            read_only=False,
        )
