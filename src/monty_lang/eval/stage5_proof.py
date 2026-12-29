"""Stage 5 Falsifiable 0-LLM Proof & Ablation Suite.

Implements Astra Section 9.6 & Section 7 verification:
  1. Deterministic Hidden-Object Recognition Environment exposing ONLY
     observe(pose), move(action), reset(instance).
     Compares 4 policies under identical 10-observation budget on held-out
     unseen instances:
       - Random movement
       - Best fixed movement sequence (oracle-selected on validation)
       - Most-probable-feature movement
       - Expected-information-gain (EIG) movement
     Plus deliberately indistinguishable twin objects for calibrated abstention.
  2. 3-Column Calibrated Probabilistic Voting disambiguation benchmark on
     structurally ambiguous homonym/frame pairs vs single-column baselines
     and naive uncalibrated product.
  3. CPU latency & mmap footprint benchmarks against Astra Section 9.6 budgets.
"""

from __future__ import annotations

import math
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from monty_lang.learning.active_inference import (
    ActiveInferenceConfig,
    ActiveInferenceEngine,
    ObservationStatus,
    PolicyName,
)
from monty_lang.learning.column_voting import (
    CalibratedColumnVoter,
    MultiModalObservation,
    VotingEpisode,
)
from monty_lang.storage.action_models import ActionModelStore

# ---------------------------------------------------------------------------
# Part 1: Deterministic Hidden-Object World (12 identifiable + 2 twin frames)
# ---------------------------------------------------------------------------

ACTIONS: tuple[str, ...] = (
    "root",
    "inspect_handle",
    "inspect_base",
    "inspect_opening",
    "inspect_interior",
    "inspect_hinges",
    "inspect_latch",
    "inspect_straps",
    "inspect_working_end",
    "inspect_wheels",
    "inspect_cabin",
    "inspect_cargo_bed",
    "inspect_screen",
    "inspect_lens",
    "inspect_pages",
    "inspect_finish",
)
assert len(ACTIONS) == 16

ACTION_COSTS: dict[str, float] = {
    "root": 1.0,
    "inspect_handle": 1.0,
    "inspect_base": 1.0,
    "inspect_opening": 1.0,
    "inspect_interior": 1.2,
    "inspect_hinges": 1.0,
    "inspect_latch": 1.0,
    "inspect_straps": 1.0,
    "inspect_working_end": 1.0,
    "inspect_wheels": 1.0,
    "inspect_cabin": 1.0,
    "inspect_cargo_bed": 1.0,
    "inspect_screen": 1.0,
    "inspect_lens": 1.0,
    "inspect_pages": 1.0,
    "inspect_finish": 1.0,
}

# Each family specifies a stochastic distribution over outcomes per action.
# Unlisted actions default to {"none": 1.0} except inspect_finish which is shared noise.
_SHARED_FINISH = {"matte": 0.45, "glossy": 0.45, "textured": 0.10}

IDENTIFIABLE_FAMILIES: dict[str, dict[str, dict[str, float]]] = {
    # Cluster 1: cylindrical_hollow
    "cup": {
        "root": {"cylindrical_hollow": 1.0},
        "inspect_handle": {"ear_loop": 0.85, "none": 0.15},
        "inspect_base": {"closed_flat": 0.95, "footed": 0.05},
        "inspect_opening": {"wide_rim": 0.92, "lipped_rim": 0.08},
        "inspect_interior": {"liquid_cavity": 0.95, "insulated_cavity": 0.05},
    },
    "pipe": {
        "root": {"cylindrical_hollow": 1.0},
        "inspect_handle": {"none": 0.98, "flange_grip": 0.02},
        "inspect_base": {"open_end": 0.95, "threaded_end": 0.05},
        "inspect_opening": {"narrow_bore": 0.94, "threaded_bore": 0.06},
        "inspect_interior": {"conduit_bore": 0.96, "ribbed_bore": 0.04},
    },
    "vase": {
        "root": {"cylindrical_hollow": 1.0},
        "inspect_handle": {"none": 0.85, "decorative_ear": 0.15},
        "inspect_base": {"closed_flat": 0.90, "pedestal": 0.10},
        "inspect_opening": {"flared_neck": 0.92, "narrow_neck": 0.08},
        "inspect_interior": {"deep_vessel": 0.95, "tall_chamber": 0.05},
    },
    # Cluster 2: gripped_object
    "door": {
        "root": {"gripped_object": 1.0},
        "inspect_handle": {"lever_knob": 0.95, "pull_bar": 0.05},
        "inspect_hinges": {"metal_hinges": 0.96, "pivot_hinge": 0.04},
        "inspect_latch": {"spring_latch": 0.94, "deadbolt": 0.06},
        "inspect_straps": {"none": 1.0},
        "inspect_working_end": {"none": 1.0},
    },
    "bag": {
        "root": {"gripped_object": 1.0},
        "inspect_handle": {"fabric_loop": 0.90, "leather_grip": 0.10},
        "inspect_hinges": {"none": 1.0},
        "inspect_latch": {"zipper_clasp": 0.85, "magnetic_snap": 0.15},
        "inspect_straps": {"shoulder_strap": 0.92, "twin_straps": 0.08},
        "inspect_working_end": {"none": 1.0},
    },
    "tool": {
        "root": {"gripped_object": 1.0},
        "inspect_handle": {"rubber_grip": 0.88, "wood_shaft": 0.12},
        "inspect_hinges": {"none": 0.95, "pivot_joint": 0.05},
        "inspect_latch": {"none": 1.0},
        "inspect_straps": {"none": 0.95, "wrist_lanyard": 0.05},
        "inspect_working_end": {"steel_blade": 0.55, "claw_head": 0.45},
    },
    # Cluster 3: wheeled_chassis
    "car": {
        "root": {"wheeled_chassis": 1.0},
        "inspect_wheels": {"four_tires": 0.98, "alloy_four": 0.02},
        "inspect_cabin": {"enclosed_sedan": 0.92, "hatch_cabin": 0.08},
        "inspect_cargo_bed": {"closed_trunk": 0.95, "none": 0.05},
    },
    "bicycle": {
        "root": {"wheeled_chassis": 1.0},
        "inspect_wheels": {"two_spoked": 0.98, "fat_two": 0.02},
        "inspect_cabin": {"open_frame": 0.98, "none": 0.02},
        "inspect_cargo_bed": {"none": 0.90, "rear_rack": 0.10},
    },
    "truck": {
        "root": {"wheeled_chassis": 1.0},
        "inspect_wheels": {"six_heavy": 0.92, "dual_rear": 0.08},
        "inspect_cabin": {"high_cab": 0.95, "sleeper_cab": 0.05},
        "inspect_cargo_bed": {"open_flatbed": 0.60, "box_trailer": 0.40},
    },
    # Cluster 4: rectangular_housing
    "laptop": {
        "root": {"rectangular_housing": 1.0},
        "inspect_screen": {"hinged_display": 0.98, "touch_display": 0.02},
        "inspect_lens": {"webcam_dot": 0.92, "none": 0.08},
        "inspect_pages": {"none": 1.0},
    },
    "camera": {
        "root": {"rectangular_housing": 1.0},
        "inspect_screen": {"small_lcd": 0.95, "evf_screen": 0.05},
        "inspect_lens": {"optical_zoom": 0.95, "prime_lens": 0.05},
        "inspect_pages": {"none": 1.0},
    },
    "book": {
        "root": {"rectangular_housing": 1.0},
        "inspect_screen": {"none": 1.0},
        "inspect_lens": {"none": 1.0},
        "inspect_pages": {"bound_paper": 0.96, "glossy_folios": 0.04},
    },
}

# Deliberately indistinguishable twin objects: identical feature distribution on ALL 16 actions
_TWIN_SPEC: dict[str, dict[str, float]] = {
    "root": {"sealed_enclosure": 1.0},
    "inspect_base": {"sealed_flat": 1.0},
    "inspect_finish": {"matte": 0.50, "glossy": 0.50},
}

ALL_FAMILIES: dict[str, dict[str, dict[str, float]]] = {
    **IDENTIFIABLE_FAMILIES,
    "twin_box_a": dict(_TWIN_SPEC),
    "twin_box_b": dict(_TWIN_SPEC),
}


@dataclass(frozen=True, slots=True)
class HiddenObjectInstance:
    instance_id: str
    true_frame: str
    features: Mapping[str, str]
    indistinguishable: bool = False


class HiddenObjectEnv:
    """Deterministic environment exposing ONLY observe(pose), move(action), reset(instance)."""

    def __init__(self) -> None:
        self._instance: HiddenObjectInstance | None = None
        self._current_pose: str = "root"

    def reset(self, instance: HiddenObjectInstance) -> None:
        self._instance = instance
        self._current_pose = "root"

    def observe(self, pose: str | int) -> tuple[str, ObservationStatus]:
        if self._instance is None:
            raise RuntimeError("Environment must be reset() before observe()")
        pose_name = str(pose)
        self._current_pose = pose_name
        feat = self._instance.features.get(pose_name, "none")
        status: ObservationStatus = "absent" if feat == "none" else "observed"
        return feat, status

    def move(self, action: str | int) -> tuple[str, ObservationStatus]:
        if self._instance is None:
            raise RuntimeError("Environment must be reset() before move()")
        action_name = str(action)
        self._current_pose = action_name
        feat = self._instance.features.get(action_name, "none")
        status: ObservationStatus = "absent" if feat == "none" else "observed"
        return feat, status


def _sample_categorical(rng: np.random.Generator, dist: Mapping[str, float]) -> str:
    keys = list(dist.keys())
    probs = np.array([dist[k] for k in keys], dtype=np.float64)
    probs /= float(np.sum(probs))
    return keys[int(rng.choice(len(keys), p=probs))]


def generate_object_split(
    families: Sequence[str],
    *,
    per_family: int,
    seed: int,
    prefix: str,
) -> list[HiddenObjectInstance]:
    rng = np.random.default_rng(seed)
    instances: list[HiddenObjectInstance] = []
    for fam in families:
        spec = ALL_FAMILIES[fam]
        is_twin = fam in ("twin_box_a", "twin_box_b")
        for i in range(per_family):
            feats: dict[str, str] = {}
            for act in ACTIONS:
                if act in spec:
                    feats[act] = _sample_categorical(rng, spec[act])
                elif act == "inspect_finish":
                    feats[act] = _sample_categorical(rng, _SHARED_FINISH)
                else:
                    feats[act] = "none"
            instances.append(
                HiddenObjectInstance(
                    instance_id=f"{prefix}_{fam}_{i:04d}",
                    true_frame=fam,
                    features=feats,
                    indistinguishable=is_twin,
                )
            )
    return instances


def compile_action_model_from_train(
    train_instances: Sequence[HiddenObjectInstance],
    *,
    smoothing: float = 0.05,
) -> ActionModelStore:
    frame_names = sorted(ALL_FAMILIES.keys())
    frame_to_id = {f: i for i, f in enumerate(frame_names)}
    action_names = list(ACTIONS)
    action_to_id = {a: i for i, a in enumerate(action_names)}

    outcome_names: list[str] = ["none", "__OTHER__"]
    outcome_to_id: dict[str, int] = {"none": 0, "__OTHER__": 1}

    counts: dict[tuple[int, int], dict[int, int]] = {}
    for inst in train_instances:
        fid = frame_to_id[inst.true_frame]
        for act in action_names:
            aid = action_to_id[act]
            feat = inst.features.get(act, "none")
            oid = outcome_to_id.get(feat)
            if oid is None:
                oid = len(outcome_names)
                outcome_names.append(feat)
                outcome_to_id[feat] = oid
            bucket = counts.setdefault((fid, aid), {})
            bucket[oid] = bucket.get(oid, 0) + 1

    cost_map = {action_to_id[a]: ACTION_COSTS.get(a, 1.0) for a in action_names}
    return ActionModelStore.compile_from_counts(
        frame_names=frame_names,
        action_names=action_names,
        outcome_names=outcome_names,
        counts=counts,
        action_costs=cost_map,
        max_outcomes_per_action=16,
        smoothing=smoothing,
    )


def select_best_fixed_sequence(
    am_store: ActionModelStore,
    val_instances: Sequence[HiddenObjectInstance],
    *,
    config: ActiveInferenceConfig,
    max_steps: int = 10,
) -> list[int]:
    """Oracle-select the best single fixed action order on validation instances.

    Uses greedy forward selection optimizing (accuracy, -mean_observations) on
    the validation set so the Fixed Sequence baseline is genuinely strong.
    """
    non_root = [i for i, a in enumerate(am_store.action_names) if a != "root"]
    engine = ActiveInferenceEngine(am_store, config=config)
    env = HiddenObjectEnv()

    chosen: list[int] = []
    remaining = list(non_root)

    # Greedily append the next action that best reduces validation observations / improves accuracy
    while remaining:
        best_a = remaining[0]
        best_key = (-1.0, float("inf"))
        for cand in remaining:
            seq = chosen + [cand] + [r for r in remaining if r != cand]
            correct = 0
            obs_sum = 0
            for inst in val_instances:
                env.reset(inst)
                res = engine.recognize(
                    env,
                    initial_pose="root",
                    policy="fixed",
                    max_steps=max_steps,
                    fixed_sequence=seq,
                )
                if res.predicted_frame == inst.true_frame:
                    correct += 1
                obs_sum += res.num_observations
            acc = correct / max(1, len(val_instances))
            mean_obs = obs_sum / max(1, len(val_instances))
            key = (round(acc, 4), -mean_obs)
            if key > best_key:
                best_key = key
                best_a = cand
        chosen.append(best_a)
        remaining.remove(best_a)
    return chosen


def _paired_ci95(diffs: Sequence[float]) -> tuple[float, float, float]:
    arr = np.asarray(diffs, dtype=np.float64)
    mean = float(np.mean(arr))
    if len(arr) <= 1:
        return mean, mean, mean
    se = float(np.std(arr, ddof=1)) / math.sqrt(len(arr))
    margin = 1.96 * se
    return mean, mean - margin, mean + margin


@dataclass(slots=True)
class PolicyMetrics:
    policy: str
    accuracy: float
    abstain_rate: float
    wrong_rate: float
    mean_observations: float
    mean_cost: float
    p50_observations: float
    p90_observations: float


def evaluate_policy(
    am_store: ActionModelStore,
    instances: Sequence[HiddenObjectInstance],
    *,
    policy: PolicyName,
    config: ActiveInferenceConfig,
    max_steps: int = 10,
    fixed_sequence: Sequence[int] | None = None,
    seed: int = 101,
) -> tuple[PolicyMetrics, list[int]]:
    engine = ActiveInferenceEngine(am_store, config=config)
    env = HiddenObjectEnv()
    rng = np.random.default_rng(seed)

    correct = 0
    abstained = 0
    wrong = 0
    obs_list: list[int] = []
    cost_list: list[float] = []

    for inst in instances:
        env.reset(inst)
        res = engine.recognize(
            env,
            initial_pose="root",
            policy=policy,
            max_steps=max_steps,
            fixed_sequence=fixed_sequence,
            rng=rng,
        )
        obs_list.append(res.num_observations)
        cost_list.append(res.total_cost)
        if res.predicted_frame is None:
            abstained += 1
        elif res.predicted_frame == inst.true_frame:
            correct += 1
        else:
            wrong += 1

    n = max(1, len(instances))
    obs_arr = np.asarray(obs_list, dtype=np.float64)
    metrics = PolicyMetrics(
        policy=policy,
        accuracy=correct / n,
        abstain_rate=abstained / n,
        wrong_rate=wrong / n,
        mean_observations=float(np.mean(obs_arr)),
        mean_cost=float(np.mean(cost_list)),
        p50_observations=float(np.percentile(obs_arr, 50)),
        p90_observations=float(np.percentile(obs_arr, 90)),
    )
    return metrics, obs_list


# ---------------------------------------------------------------------------
# Part 2: 3-Column Calibrated Probabilistic Voting Disambiguation Proof
# ---------------------------------------------------------------------------

# 8 ambiguous homonym pairs (16 senses). Each sense defines distinct distributions
# across the 3 projections: lexical tokens, construction/event roles, entity poses.
_AMBIGUOUS_PAIRS: list[tuple[str, str, dict[str, Any], dict[str, Any]]] = [
    (
        "bank_financial",
        "bank_river",
        {
            "lex": ["bank", "money", "account", "loan", "vault", "cash", "interest", "teller"],
            "roles": [("verb", "deposit"), ("obj", "money"), ("prep", "at"), ("verb", "withdraw"), ("obj", "savings")],
            "poses": [("agent_type", "customer"), ("loc_type", "institution"), ("obj_type", "currency")],
        },
        {
            "lex": ["bank", "river", "water", "mud", "fish", "boat", "stream", "shore"],
            "roles": [("verb", "deposit"), ("obj", "equipment"), ("prep", "on"), ("verb", "camp"), ("obj", "net")],
            "poses": [("agent_type", "fisherman"), ("loc_type", "landform"), ("obj_type", "gear")],
        },
    ),
    (
        "crane_bird",
        "crane_machine",
        {
            "lex": ["crane", "wings", "feathers", "marsh", "flock", "nest", "beak", "migration"],
            "roles": [("verb", "flew"), ("prep", "over"), ("obj", "fish"), ("verb", "landed"), ("subj", "bird")],
            "poses": [("entity_type", "animal"), ("loc_type", "wetland"), ("part", "wing")],
        },
        {
            "lex": ["crane", "steel", "boom", "cable", "hoist", "girder", "site", "operator"],
            "roles": [("verb", "lifted"), ("obj", "beam"), ("prep", "onto"), ("verb", "swung"), ("subj", "machine")],
            "poses": [("entity_type", "equipment"), ("loc_type", "construction"), ("part", "hook")],
        },
    ),
    (
        "bat_animal",
        "bat_sports",
        {
            "lex": ["bat", "cave", "night", "sonar", "wings", "roost", "insect", "echolocation"],
            "roles": [("verb", "flew"), ("prep", "out_of"), ("obj", "moth"), ("verb", "hung"), ("subj", "mammal")],
            "poses": [("entity_type", "animal"), ("loc_type", "cavern"), ("part", "wing")],
        },
        {
            "lex": ["bat", "baseball", "wood", "swing", "stadium", "inning", "home_run", "grip"],
            "roles": [("verb", "swung"), ("obj", "ball"), ("prep", "at"), ("verb", "hit"), ("subj", "batter")],
            "poses": [("entity_type", "artifact"), ("loc_type", "field"), ("part", "barrel")],
        },
    ),
    (
        "pitcher_baseball",
        "pitcher_vessel",
        {
            "lex": ["pitcher", "mound", "fastball", "strike", "glove", "inning", "curveball", "bullpen"],
            "roles": [("verb", "threw"), ("obj", "strike"), ("prep", "from"), ("verb", "struck_out"), ("subj", "player")],
            "poses": [("entity_type", "person"), ("loc_type", "stadium"), ("part", "arm")],
        },
        {
            "lex": ["pitcher", "water", "glass", "pour", "table", "lemonade", "spout", "ceramic"],
            "roles": [("verb", "poured"), ("obj", "water"), ("prep", "into"), ("verb", "filled"), ("obj", "juice")],
            "poses": [("entity_type", "container"), ("loc_type", "kitchen"), ("part", "spout")],
        },
    ),
    (
        "spring_season",
        "spring_coil",
        {
            "lex": ["spring", "blossom", "april", "rain", "flowers", "warm", "pollen", "garden"],
            "roles": [("verb", "bloomed"), ("prep", "during"), ("obj", "tulips"), ("verb", "arrived"), ("subj", "season")],
            "poses": [("entity_type", "time_period"), ("loc_type", "outdoors"), ("cue", "weather")],
        },
        {
            "lex": ["spring", "metal", "coil", "tension", "steel", "compress", "mattress", "valve"],
            "roles": [("verb", "compressed"), ("obj", "coil"), ("prep", "inside"), ("verb", "snapped"), ("subj", "mechanism")],
            "poses": [("entity_type", "component"), ("loc_type", "chassis"), ("part", "helix")],
        },
    ),
    (
        "seal_animal",
        "seal_fastener",
        {
            "lex": ["seal", "ocean", "flipper", "ice", "whiskers", "fish", "colony", "arctic"],
            "roles": [("verb", "swam"), ("prep", "under"), ("obj", "herring"), ("verb", "barked"), ("subj", "mammal")],
            "poses": [("entity_type", "animal"), ("loc_type", "coast"), ("part", "flipper")],
        },
        {
            "lex": ["seal", "gasket", "rubber", "leak", "jar", "vacuum", "wax", "lid"],
            "roles": [("verb", "broke"), ("obj", "gasket"), ("prep", "around"), ("verb", "tightened"), ("obj", "lid")],
            "poses": [("entity_type", "component"), ("loc_type", "container"), ("part", "ring")],
        },
    ),
    (
        "bow_weapon",
        "bow_ship",
        {
            "lex": ["bow", "arrow", "string", "archer", "quiver", "target", "draw", "wood"],
            "roles": [("verb", "drew"), ("obj", "arrow"), ("prep", "toward"), ("verb", "shot"), ("subj", "archer")],
            "poses": [("entity_type", "weapon"), ("loc_type", "range"), ("part", "bowstring")],
        },
        {
            "lex": ["bow", "ship", "hull", "waves", "deck", "anchor", "sailor", "harbor"],
            "roles": [("verb", "stood"), ("prep", "at"), ("obj", "anchor"), ("verb", "sliced"), ("subj", "vessel")],
            "poses": [("entity_type", "vehicle_part"), ("loc_type", "sea"), ("part", "prow")],
        },
    ),
    (
        "charge_payment",
        "charge_electric",
        {
            "lex": ["charge", "card", "invoice", "fee", "dollar", "receipt", "billing", "refund"],
            "roles": [("verb", "paid"), ("obj", "fee"), ("prep", "for"), ("verb", "disputed"), ("subj", "customer")],
            "poses": [("entity_type", "transaction"), ("loc_type", "merchant"), ("cue", "currency")],
        },
        {
            "lex": ["charge", "battery", "volt", "current", "cable", "amp", "electron", "charger"],
            "roles": [("verb", "plugged"), ("obj", "battery"), ("prep", "into"), ("verb", "drained"), ("subj", "device")],
            "poses": [("entity_type", "energy"), ("loc_type", "circuit"), ("part", "terminal")],
        },
    ),
]


def generate_voting_episodes(
    *,
    per_sense: int,
    seed: int,
    noisy_lexical: bool = True,
) -> list[VotingEpisode]:
    """Generate structurally ambiguous multi-column episodes with controlled cross-column signal.

    Deliberately includes:
      - Cases where lexical cues are weak/noisy (requiring construction or entity columns)
      - Cases where one column has no projection (tests neutral unevaluated handling)
      - Correlated lexical distractors (tests prior subtraction vs naive product)
    """
    rng = np.random.default_rng(seed)
    episodes: list[VotingEpisode] = []
    neutral_words = ["the", "person", "near", "today", "quickly", "found", "saw", "large"]

    for s_a, s_b, spec_a, spec_b in _AMBIGUOUS_PAIRS:
        cands = (s_a, s_b)
        for sense, own, other in ((s_a, spec_a, spec_b), (s_b, spec_b, spec_a)):
            for i in range(per_sense):
                # Mode cycles across challenging regimes so no single column can solve all cases
                mode = i % 5
                homonym = own["lex"][0]
                if mode == 0:
                    # Lexical misleading/weak, construction + entity carry signal
                    lex = [homonym, str(rng.choice(other["lex"][1:])), str(rng.choice(neutral_words))]
                    roles = [own["roles"][int(rng.integers(0, len(own["roles"])))], own["roles"][int(rng.integers(0, len(own["roles"])))]]
                    poses = [own["poses"][int(rng.integers(0, len(own["poses"])))]]
                elif mode == 1:
                    # Construction missing (silent column), lexical + entity carry signal
                    lex = [homonym, str(rng.choice(own["lex"][1:])), str(rng.choice(own["lex"][1:]))]
                    roles = []
                    poses = [own["poses"][int(rng.integers(0, len(own["poses"])))], own["poses"][int(rng.integers(0, len(own["poses"])))]]
                elif mode == 2:
                    # Entity pose missing (silent column), lexical + construction carry signal
                    lex = [homonym, str(rng.choice(own["lex"][1:]))]
                    roles = [own["roles"][int(rng.integers(0, len(own["roles"])))], own["roles"][int(rng.integers(0, len(own["roles"])))]]
                    poses = []
                elif mode == 3:
                    # Only entity pose is cleanly discriminative; lexical & verb are shared/noisy
                    lex = [homonym, str(rng.choice(neutral_words))]
                    if noisy_lexical and rng.random() < 0.45:
                        lex.append(str(rng.choice(other["lex"][1:])))
                    roles = [own["roles"][0]] if rng.random() < 0.5 else [other["roles"][0]]
                    poses = [own["poses"][int(rng.integers(0, len(own["poses"])))], own["poses"][int(rng.integers(0, len(own["poses"])))]]
                else:
                    # All 3 columns active with moderate lexical noise
                    lex = [homonym, str(rng.choice(own["lex"][1:]))]
                    if noisy_lexical and rng.random() < 0.35:
                        lex.append(str(rng.choice(other["lex"][1:])))
                    roles = [own["roles"][int(rng.integers(0, len(own["roles"])))]]
                    poses = [own["poses"][int(rng.integers(0, len(own["poses"])))]]

                obs = MultiModalObservation(
                    lexical_tokens=tuple(lex),
                    construction_roles=tuple(roles),
                    entity_poses=tuple(poses),
                )
                episodes.append(VotingEpisode(observation=obs, candidates=cands, gold_hypothesis=sense))
    return episodes


def run_column_voting_proof() -> dict[str, Any]:
    train_eps = generate_voting_episodes(per_sense=40, seed=501)
    val_eps = generate_voting_episodes(per_sense=10, seed=502)
    test_eps = generate_voting_episodes(per_sense=20, seed=503)

    voter = CalibratedColumnVoter(max_lateral_rounds=2)
    voter.fit_columns(train_eps)
    learned_weights = voter.fit_weights(val_eps)

    def _eval(fn: Any) -> dict[str, float]:
        correct = 0
        nll = 0.0
        for ep in test_eps:
            res = fn(ep)
            if res.predicted_hypothesis == ep.gold_hypothesis:
                correct += 1
            p_gold = max(1e-9, res.posteriors.get(ep.gold_hypothesis, 1e-9))
            nll -= math.log(p_gold)
        n = max(1, len(test_eps))
        return {"accuracy": correct / n, "log_loss": nll / n}

    single_results = {
        col.name: _eval(lambda ep, ci=ci: voter.vote_single_column(ci, ep.observation, ep.candidates))
        for ci, col in enumerate(voter.columns)
    }
    uncalibrated = _eval(lambda ep: voter.vote_uncalibrated(ep.observation, ep.candidates))
    calibrated = _eval(lambda ep: voter.vote(ep.observation, ep.candidates, rounds=1))
    calibrated_lateral = _eval(lambda ep: voter.vote(ep.observation, ep.candidates, rounds=2))

    # Canonical Astra bank check
    bank_fin = MultiModalObservation(
        lexical_tokens=("alice", "deposited", "money", "bank"),
        construction_roles=(("verb", "deposit"), ("obj", "money"), ("prep", "at")),
        entity_poses=(("agent_type", "customer"), ("loc_type", "institution"), ("obj_type", "currency")),
    )
    bank_riv = MultiModalObservation(
        lexical_tokens=("fisherman", "deposited", "equipment", "bank"),
        construction_roles=(("verb", "deposit"), ("obj", "equipment"), ("prep", "on")),
        entity_poses=(("agent_type", "fisherman"), ("loc_type", "landform"), ("obj_type", "gear")),
    )
    fin_res = voter.vote(bank_fin, ("bank_financial", "bank_river"))
    riv_res = voter.vote(bank_riv, ("bank_financial", "bank_river"))

    best_single_acc = max(r["accuracy"] for r in single_results.values())
    passed = (
        calibrated["accuracy"] > best_single_acc
        and calibrated["accuracy"] >= uncalibrated["accuracy"]
        and calibrated["log_loss"] < uncalibrated["log_loss"]
        # Lateral rounds bring no new evidence, so they must not gain (or lose) any confidence.
        and math.isclose(calibrated_lateral["log_loss"], calibrated["log_loss"], rel_tol=1e-9)
        and fin_res.predicted_hypothesis == "bank_financial"
        and riv_res.predicted_hypothesis == "bank_river"
    )
    return {
        "train_episodes": len(train_eps),
        "val_episodes": len(val_eps),
        "test_episodes": len(test_eps),
        "learned_weights": {
            col.name: float(learned_weights[i]) for i, col in enumerate(voter.columns)
        },
        "single_columns": single_results,
        "uncalibrated_product": uncalibrated,
        "calibrated_3col": calibrated,
        "calibrated_3col_lateral": calibrated_lateral,
        "canonical_bank_check": {
            "financial_pred": fin_res.predicted_hypothesis,
            "financial_conf": fin_res.confidence,
            "river_pred": riv_res.predicted_hypothesis,
            "river_conf": riv_res.confidence,
        },
        "passed": passed,
    }


# ---------------------------------------------------------------------------
# Part 3: CPU Latency & Footprint Benchmarks (Astra Section 9.6)
# ---------------------------------------------------------------------------

def run_latency_benchmarks(
    am_store: ActionModelStore,
    test_instances: Sequence[HiddenObjectInstance],
    *,
    config: ActiveInferenceConfig,
) -> dict[str, Any]:
    # 1. Update 64 hypotheses (synthetic 64-hypothesis beam)
    engine = ActiveInferenceEngine(am_store, config=config)
    nf = am_store.num_frames
    frames_64 = np.arange(64, dtype=np.uint32) % nf
    poses_64 = np.zeros(64, dtype=np.uint32)
    lw_64 = np.full(64, -math.log(64), dtype=np.float32)

    update_us: list[float] = []
    for i in range(400):
        engine.beam.load(frames_64, poses_64, lw_64)
        aid = (i % (am_store.num_actions - 1)) + 1
        oid = i % am_store.num_outcomes
        t0 = time.perf_counter()
        engine.assimilate(aid, oid, status="observed", mark_seen=False)
        update_us.append((time.perf_counter() - t0) * 1e6)

    # 2. Evaluate 16 candidate actions over 64 hypotheses
    engine.beam.load(frames_64, poses_64, lw_64)
    all_actions = np.arange(min(16, am_store.num_actions), dtype=np.int32)
    eval_us: list[float] = []
    for _ in range(400):
        t0 = time.perf_counter()
        engine.evaluate_actions_eig(all_actions)
        eval_us.append((time.perf_counter() - t0) * 1e6)

    # 3. Complete single recognition step (evaluate + select + assimilate)
    step_us: list[float] = []
    for i in range(300):
        engine.beam.load(frames_64, poses_64, lw_64)
        engine.seen_actions.clear()
        t0 = time.perf_counter()
        aid, _ = engine.select_action(policy="eig", available_actions=all_actions)
        if aid is not None:
            engine.assimilate(aid, i % am_store.num_outcomes, status="observed")
        step_us.append((time.perf_counter() - t0) * 1e6)

    # 4. Complete 10-step recognition episode (forced 10 steps via high threshold)
    strict_cfg = ActiveInferenceConfig(
        confidence_threshold=0.999999,
        margin_threshold=0.999999,
        min_eig_threshold=0.0,
    )
    ep_engine = ActiveInferenceEngine(am_store, config=strict_cfg)
    env = HiddenObjectEnv()
    episode_ms: list[float] = []
    for inst in test_instances[:120]:
        env.reset(inst)
        t0 = time.perf_counter()
        ep_engine.recognize(env, initial_pose="root", policy="eig", max_steps=10)
        episode_ms.append((time.perf_counter() - t0) * 1e3)

    # 5. Mmap save + cold open with CRC32
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "action_models"
        sizes = am_store.save(d)
        t0 = time.perf_counter()
        reopened = ActionModelStore.open(d, read_only=True, verify_crc=True)
        cold_open_ms = (time.perf_counter() - t0) * 1e3
        reopened.close()

    return {
        "update_64_hypotheses_us": {
            "p50": float(np.percentile(update_us, 50)),
            "p99": float(np.percentile(update_us, 99)),
            "target_us": 100.0,
        },
        "evaluate_16_actions_us": {
            "p50": float(np.percentile(eval_us, 50)),
            "p99": float(np.percentile(eval_us, 99)),
            "target_us": 500.0,
        },
        "complete_step_us": {
            "p50": float(np.percentile(step_us, 50)),
            "p99": float(np.percentile(step_us, 99)),
            "target_us": 1000.0,
        },
        "ten_step_episode_ms": {
            "p50": float(np.percentile(episode_ms, 50)),
            "p99": float(np.percentile(episode_ms, 99)),
            "target_ms": 10.0,
        },
        "mmap_bytes": sizes,
        "mmap_total_bytes": int(sum(sizes.values())),
        "cold_open_ms": float(cold_open_ms),
    }


# ---------------------------------------------------------------------------
# Full Stage 5 Proof Runner
# ---------------------------------------------------------------------------

def run_stage5_proof() -> dict[str, Any]:
    identifiable_names = sorted(IDENTIFIABLE_FAMILIES.keys())
    all_names = sorted(ALL_FAMILIES.keys())
    twin_names = ["twin_box_a", "twin_box_b"]

    # Frozen train / val / test splits (zero test leakage)
    train_instances = generate_object_split(all_names, per_family=100, seed=4201, prefix="train")
    val_instances = generate_object_split(identifiable_names, per_family=20, seed=4202, prefix="val")
    test_identifiable = generate_object_split(identifiable_names, per_family=30, seed=4203, prefix="test")
    test_twins = generate_object_split(twin_names, per_family=30, seed=4204, prefix="twin")

    # Compile ActionModelStore on train only, persist to mmap, reopen read-only
    am_built = compile_action_model_from_train(train_instances, smoothing=0.05)

    config = ActiveInferenceConfig(
        max_hypotheses=64,
        max_per_frame=8,
        max_candidate_actions=16,
        max_outcomes_per_action=16,
        max_steps=10,
        confidence_threshold=0.88,
        margin_threshold=0.45,
        abstain_entropy_threshold=0.35,
        min_eig_threshold=1e-3,
    )

    with tempfile.TemporaryDirectory() as tmp:
        am_dir = Path(tmp) / "action_models"
        am_built.save(am_dir)
        am_store = ActionModelStore.open(am_dir, read_only=True, verify_crc=True)
        try:
            # Oracle-select best fixed sequence on validation set
            best_fixed_seq = select_best_fixed_sequence(am_store, val_instances, config=config, max_steps=10)

            rand_m, rand_obs = evaluate_policy(
                am_store, test_identifiable, policy="random", config=config, max_steps=10, seed=701
            )
            fixed_m, fixed_obs = evaluate_policy(
                am_store,
                test_identifiable,
                policy="fixed",
                config=config,
                max_steps=10,
                fixed_sequence=best_fixed_seq,
            )
            mpf_m, _mpf_obs = evaluate_policy(
                am_store, test_identifiable, policy="most_probable_feature", config=config, max_steps=10
            )
            eig_m, eig_obs = evaluate_policy(
                am_store, test_identifiable, policy="eig", config=config, max_steps=10
            )

            # Indistinguishable twins abstention check
            twin_m, _ = evaluate_policy(
                am_store, test_twins, policy="eig", config=config, max_steps=10
            )

            # Paired reductions & 95% CIs
            red_vs_rand = 1.0 - (eig_m.mean_observations / max(1e-9, rand_m.mean_observations))
            red_vs_fixed = 1.0 - (eig_m.mean_observations / max(1e-9, fixed_m.mean_observations))
            red_vs_mpf = 1.0 - (eig_m.mean_observations / max(1e-9, mpf_m.mean_observations))

            diff_rand = [r - e for r, e in zip(rand_obs, eig_obs, strict=True)]
            diff_fixed = [f - e for f, e in zip(fixed_obs, eig_obs, strict=True)]
            rand_ci = _paired_ci95(diff_rand)
            fixed_ci = _paired_ci95(diff_fixed)

            latency = run_latency_benchmarks(am_store, test_identifiable, config=config)
        finally:
            am_store.close()

    voting = run_column_voting_proof()

    criteria = {
        "eig_accuracy_ge_90pct": eig_m.accuracy >= 0.90,
        "obs_reduction_vs_random_ge_30pct": red_vs_rand >= 0.30,
        "obs_reduction_vs_best_fixed_ge_15pct": red_vs_fixed >= 0.15,
        "twin_abstention_ge_90pct": twin_m.abstain_rate >= 0.90,
        "identifiable_false_abstention_le_10pct": eig_m.abstain_rate <= 0.10,
        "column_voting_passed": bool(voting["passed"]),
        "cpu_update_le_100us": latency["update_64_hypotheses_us"]["p50"] <= 100.0,
        "cpu_eval_le_500us": latency["evaluate_16_actions_us"]["p50"] <= 500.0,
        "cpu_step_le_1ms": latency["complete_step_us"]["p50"] <= 1000.0,
        "cpu_10step_le_10ms": latency["ten_step_episode_ms"]["p50"] <= 10.0,
    }

    return {
        "dataset": {
            "identifiable_families": len(identifiable_names),
            "indistinguishable_families": len(twin_names),
            "actions": len(ACTIONS),
            "train_instances": len(train_instances),
            "val_instances": len(val_instances),
            "test_identifiable": len(test_identifiable),
            "test_twins": len(test_twins),
            "best_fixed_sequence": [ACTIONS[i] for i in best_fixed_seq[:8]],
        },
        "active_recognition": {
            "random": asdict(rand_m),
            "best_fixed": asdict(fixed_m),
            "most_probable_feature": asdict(mpf_m),
            "eig": asdict(eig_m),
            "indistinguishable_twins_eig": asdict(twin_m),
            "reduction_vs_random": red_vs_rand,
            "reduction_vs_best_fixed": red_vs_fixed,
            "reduction_vs_most_probable_feature": red_vs_mpf,
            "paired_obs_saved_vs_random_ci95": {
                "mean": rand_ci[0],
                "low": rand_ci[1],
                "high": rand_ci[2],
            },
            "paired_obs_saved_vs_best_fixed_ci95": {
                "mean": fixed_ci[0],
                "low": fixed_ci[1],
                "high": fixed_ci[2],
            },
        },
        "column_voting": voting,
        "latency_and_footprint": latency,
        "criteria": criteria,
        "all_passed": all(criteria.values()),
    }
