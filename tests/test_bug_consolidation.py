"""Regression tests for confirmed correctness bugs in event learning, relation mining and inference."""

from __future__ import annotations

import itertools
import math
from pathlib import Path

import numpy as np
import pytest

from monty_lang.eval.stage5_proof import generate_voting_episodes
from monty_lang.learning.active_inference import (
    ActiveInferenceConfig,
    ActiveInferenceEngine,
)
from monty_lang.learning.column_voting import CalibratedColumnVoter
from monty_lang.learning.event_alignment import (
    EventAlignmentConsolidator,
    SurfaceMention,
)
from monty_lang.learning.object_frame_inducer import (
    ObjectExemplar,
    ObjectFrameInducer,
    PathObservation,
    TransitionObservation,
)
from monty_lang.pipelines.typed_relation_miner import consolidate_typed_relations
from monty_lang.storage import (
    CorticalStore,
    EncoderMetadata,
    EventFrameStore,
    ObjectFrameStore,
)
from monty_lang.storage.action_models import ActionModelStore, HypothesisBeam

BOUGHT, SOLD = "[0] bought [1] from [2]", "[0] sold [1] to [2]"
BOUGHT_WITH = "[0] and [1] bought [2] from [3]"
SALE = ("Maria", "bicycle", "Daniel")

# -- event identity and claims -------------------------------------------------------------------


@pytest.fixture
def events() -> EventFrameStore:
    """One commerce frame; the first two slots of BOUGHT_WITH both name buyers."""
    learner = EventAlignmentConsolidator()
    for i in range(12):
        buyer, item, seller = f"b{i}", f"i{i}", f"s{i}"
        joint = (buyer, f"x{i}", item, seller) if i % 2 else (f"x{i}", buyer, item, seller)
        learner.observe_group([
            SurfaceMention(BOUGHT, (buyer, item, seller)),
            SurfaceMention(SOLD, (seller, item, buyer)),
            SurfaceMention(BOUGHT_WITH, joint),
        ])
    learner.observe_mention(SurfaceMention(BOUGHT, SALE))  # the best supported form is the root
    store = learner.consolidate()
    assert store.num_frames == 1
    joint_slots = store.lookup_construction(BOUGHT_WITH).surface_to_frame
    assert joint_slots[0][0] == joint_slots[1][0]
    return store


def _relation(store: EventFrameStore, a: int, b: int) -> str:
    """The comparison, checked to be symmetric and the same through the batch interface."""
    result = store.compare_event_instances(a, b)
    assert store.compare_event_instances(b, a).relation == result.relation
    assert store.compare_candidates(a, [b]) == [result]
    assert result.same_event == (result.relation == "SAME_EVENT")
    return result.relation


@pytest.mark.parametrize("persisted", [False, True])
def test_a_compatible_partial_event_is_not_the_same_event(
    events: EventFrameStore, tmp_path: Path, persisted: bool
) -> None:
    full = events.instantiate_event(BOUGHT, SALE, evidence_id="d", time_id="t")
    partial = events.instantiate_event(BOUGHT, {0: "Maria"}, evidence_id="d", time_id="t")
    seller_only = events.instantiate_event(SOLD, {0: "Daniel"})
    same = events.instantiate_event(SOLD, SALE[::-1], evidence_id="d2", time_id="t")
    later = events.instantiate_event(BOUGHT, {0: "Maria"}, time_id="t2")
    if persisted:
        events.save(tmp_path / "ef")
        events = EventFrameStore.open(tmp_path / "ef")
    assert _relation(events, full, partial) == "COMPATIBLE_UNRESOLVED"
    assert _relation(events, partial, seller_only) == "COMPATIBLE_UNRESOLVED"
    assert _relation(events, full, same) == "SAME_EVENT"
    assert _relation(events, full, later) == "DISTINCT_OCCURRENCE"


def test_identity_needs_complete_participants_or_a_shared_source(events: EventFrameStore) -> None:
    def add(slots: object, evidence: str = "", time: str = "") -> int:
        return events.instantiate_event(BOUGHT, slots, evidence_id=evidence, time_id=time)

    assert _relation(events, add(SALE), add(SALE)) == "SAME_EVENT"
    assert _relation(events, add({0: "Maria"}), add({0: "Maria"})) == "COMPATIBLE_UNRESOLVED"
    assert _relation(events, add({0: "Maria"}, "d"), add({0: "Maria"}, "d")) == "SAME_EVENT"
    # Two documents that give no time neither prove nor exclude one occurrence.
    assert _relation(events, add(SALE, "d1"), add(SALE, "d2")) == "COMPATIBLE_UNRESOLVED"
    assert _relation(events, add(SALE, "d1", "t"), add(SALE, "d2", "t")) == "SAME_EVENT"


def test_only_a_reciprocal_swap_is_a_reversal(events: EventFrameStore) -> None:
    sale = events.instantiate_event(BOUGHT, SALE)
    swap = events.verify_event_claim(sale, BOUGHT, ("Daniel", "bicycle", "Maria"))
    assert (swap.verdict, swap.matched_roles, swap.mismatched_roles) == ("REVERSED_ROLES", 1, 2)
    for claim in [("Daniel", "bicycle", "Daniel"), ("bicycle", "Daniel", "Maria"), ("Daniel",)]:
        verdict = events.verify_event_claim(sale, BOUGHT, claim)
        assert (verdict.verdict, verdict.supported) == ("ENTITY_MISMATCH", False)

    swapped = events.instantiate_event(BOUGHT, SALE[::-1])
    doubled = events.instantiate_event(BOUGHT, ("Daniel", "bicycle", "Daniel"))
    assert _relation(events, sale, swapped) == "ROLE_REVERSAL"
    assert _relation(events, sale, doubled) == "ENTITY_MISMATCH"


def test_unverifiable_slots_never_support_a_claim(events: EventFrameStore) -> None:
    sale = events.instantiate_event(BOUGHT, SALE)
    supported = events.verify_event_claim(sale, SOLD, SALE[::-1])
    assert (supported.verdict, supported.unverified_slots) == ("SUPPORTED", 0)
    # Slot 7 has no alignment, so nothing is known about who fills it.
    extra = events.verify_event_claim(sale, BOUGHT, {0: "Maria", 1: "bicycle", 7: "Eve"})
    assert (extra.verdict, extra.supported) == ("UNVERIFIABLE", False)
    assert (extra.matched_roles, extra.unverified_slots) == (2, 1)
    # A known contradiction outweighs an unverifiable slot.
    assert events.verify_event_claim(sale, BOUGHT, {0: "Eve", 7: "Eve"}).verdict == "ENTITY_MISMATCH"
    # The event does not say who sold, which neither supports nor contradicts Daniel.
    partial = events.instantiate_event(BOUGHT, {0: "Maria"})
    assert events.verify_event_claim(partial, BOUGHT, SALE).verdict == "UNVERIFIABLE"
    assert events.verify_event_claim(sale, BOUGHT, ()).verdict == "UNVERIFIABLE"


@pytest.mark.parametrize("persisted", [False, True])
def test_every_filler_of_a_role_is_kept(
    events: EventFrameStore, tmp_path: Path, persisted: bool
) -> None:
    joint = events.instantiate_event(BOUGHT_WITH, ("Maria", "Erik", "bicycle", "Daniel"))
    single = events.instantiate_event(BOUGHT, SALE)
    other = events.instantiate_event(BOUGHT, ("Eve", "bicycle", "Daniel"))
    swapped = events.instantiate_event(BOUGHT_WITH, ("Daniel", "Erik", "bicycle", "Maria"))
    if persisted:
        events.save(tmp_path / "ef")
        events = EventFrameStore.open(tmp_path / "ef")
    buyer = events.lookup_construction(BOUGHT).surface_to_frame[0][0]
    assert set(events.get_instance(joint).role_fillers[buyer]) == {"Maria", "Erik"}
    for name in ("Maria", "Erik"):
        assert events.verify_event_claim(joint, BOUGHT, (name, "bicycle", "Daniel")).supported
        answer = events.query_event_role(joint, SOLD, 0, {2: name})
        assert (answer.entity, answer.entities) == ("Daniel", ("Daniel",))
    assert set(events.query_event_role(joint, SOLD, 2).entities) == {"Maria", "Erik"}
    # Asking who else fills a role does not return the participant that is already known.
    assert events.query_event_role(joint, BOUGHT_WITH, 1, {0: "Maria"}).entities == ("Erik",)
    assert _relation(events, joint, single) == "COMPATIBLE_UNRESOLVED"
    assert _relation(events, joint, other) == "ENTITY_MISMATCH"
    assert _relation(events, joint, swapped) == "ROLE_REVERSAL"


# -- event learning ------------------------------------------------------------------------------


def _support(learner: EventAlignmentConsolidator) -> dict[str, int]:
    store = learner.consolidate()
    return {
        c.pattern: c.support
        for f in range(store.num_frames)
        for i in store.frame_record(f).constructions
        if (c := store.lookup_construction(store._patterns.label(int(store._constructions[i]["pattern"]))))
    }


def test_support_counts_mentions_not_pairs() -> None:
    group = [SurfaceMention(f"[0] p{i} [1]", ("a", "b"), event_group="g") for i in range(10)]
    expected = {m.pattern: 1 for m in group}
    as_group, as_corpus, as_pairs = (EventAlignmentConsolidator() for _ in range(3))
    assert as_group.observe_group(group) == as_corpus.observe_corpus(group) == 45
    for a, b in itertools.combinations(group, 2):
        as_pairs.observe_pair(a, b)
    assert _support(as_group) == _support(as_corpus) == _support(as_pairs) == expected


def test_ungrouped_mentions_are_all_counted_once() -> None:
    learner = EventAlignmentConsolidator()
    learner.observe_corpus([
        SurfaceMention("[0] met [1]", ("a", "b")),  # shares its participants with nobody
        SurfaceMention("[0] sold [1] to [2]", ("x", "y", "z")),  # shares three pairs
        SurfaceMention("[0] gave [1] to [2]", ("x", "y", "z")),
        SurfaceMention("[0] slept", ("a",)),
    ])
    assert set(_support(learner).values()) == {1}
    assert len(_support(learner)) == 4


# -- typed relation mining -----------------------------------------------------------------------


@pytest.mark.parametrize("inverse", [False, True])
def test_clusters_are_found_through_merged_pairs(tmp_path: Path, inverse: bool) -> None:
    """"c" shares pairs only with what "b" added to the cluster started by "a"."""
    spans = {"a": range(20), "b": range(10, 28), "c": range(20, 36)}
    enc = EncoderMetadata(embedding_dim=16, backend="t", embedding_model="t", sdr_bits=1024, sdr_k=16)
    outcomes = []
    for n, order in enumerate(itertools.permutations(spans)):
        lines = []
        for name in order:
            for i in spans[name]:
                ends = (f"y{i}", f"x{i}") if inverse and name == "b" else (f"x{i}", f"y{i}")
                lines.append(f"constr\t{ends[0]}\t{name}\t{ends[1]}\n")
        spool = tmp_path / f"{n}.tsv"
        spool.write_text("".join(lines))
        with CorticalStore.create(tmp_path / f"s{n}", enc, durability="none") as store:
            for i in range(36):
                store.upsert(f"x{i}")
                store.upsert(f"y{i}")
            report = consolidate_typed_relations(store, spool)
            (relation,) = [r for r in store.typed_relations().values() if r["source"] == "induced"]
        assert report.induced_relations == 1
        outcomes.append((relation["constructions"], relation["inverse_constructions"]))
    assert outcomes[0] == ((["a", "c"], ["b"]) if inverse else (["a", "b", "c"], []))
    assert all(o == outcomes[0] for o in outcomes)


# -- active inference: object frames, dependencies and poses ----------------------------------------

COLOR, SHAPE = "inspect:ROOT/PART/COLOR", "inspect:ROOT/PART/SHAPE"


def _correlated(**pairs: tuple[tuple[str, str], ...]) -> ObjectFrameStore:
    """Frames with equal marginals that differ only in which color goes with which shape."""
    inducer = ObjectFrameInducer()
    inducer.observe_corpus(
        ObjectExemplar(f"{name}{i}", name, (
            PathObservation("ROOT/PART/COLOR", color), PathObservation("ROOT/PART/SHAPE", shape),
        ))
        for name, combos in pairs.items() for i in range(10) for color, shape in combos
    )
    return inducer.consolidate()


STRAIGHT = (("red", "round"), ("blue", "square"))
CROSSED = (("red", "square"), ("blue", "round"))


class _Scene:
    def __init__(self, features: dict[str, str]) -> None:
        self.features, self.asked = features, []

    def observe(self, pose: str | int) -> str:
        self.asked.append(str(pose))
        return self.features[str(pose)]

    move = observe


def test_observed_features_modulate_later_predictions() -> None:
    frames = _correlated(straight=STRAIGHT, crossed=CROSSED)
    models = ActionModelStore.from_object_frames(frames)
    color, shape = models.action_to_id[COLOR], models.action_to_id[SHAPE]
    red, round_ = models.outcome_to_id["red"], models.outcome_to_id["round"]
    straight = models.frame_to_id["straight"]

    plain, aware = ActiveInferenceEngine(models), ActiveInferenceEngine(models, object_frames=frames)
    for engine in (plain, aware):
        engine.reset()
        assert engine.evaluate_actions_eig([shape])[1][0] < 1e-3
        engine.assimilate(color, red)
    assert plain.evaluate_actions_eig([shape])[1][0] < 1e-3
    assert not plain.observed_features
    assert aware.evaluate_actions_eig([shape])[1][0] > 0.4
    for engine in (plain, aware):
        engine.assimilate(shape, round_)
    assert plain.beam.frame_posterior(2)[straight] == pytest.approx(0.5, abs=1e-3)
    expected = [
        frames.emission_probability(
            frames.resolve_pose_id(name, "ROOT/PART/SHAPE"), frames.feature_to_id["round"],
            {frames.resolve_pose_id(name, "ROOT/PART/COLOR"): frames.feature_to_id["red"]},
        )
        for name in ("straight", "crossed")
    ]
    # The posterior is the one the Stage 4 conditional model implies (up to background smoothing).
    assert aware.beam.frame_posterior(2)[straight] == pytest.approx(expected[0] / sum(expected), abs=0.01)


def test_dependencies_alone_can_identify_a_frame_but_twins_still_abstain() -> None:
    scene = {COLOR: "red", SHAPE: "square"}
    frames = _correlated(straight=STRAIGHT, crossed=CROSSED)
    models = ActionModelStore.from_object_frames(frames)
    blind = ActiveInferenceEngine(models).recognize(_Scene(scene), initial_pose=None)
    assert blind.status == "ABSTAIN_INDISTINGUISHABLE"
    seen = ActiveInferenceEngine(models, object_frames=frames).recognize(_Scene(scene), initial_pose=None)
    assert (seen.status, seen.predicted_frame) == ("RECOGNIZED", "crossed")

    twins = _correlated(one=STRAIGHT, two=STRAIGHT)
    engine = ActiveInferenceEngine(ActionModelStore.from_object_frames(twins), object_frames=twins)
    result = engine.recognize(_Scene({COLOR: "red", SHAPE: "round"}), initial_pose=None)
    assert (result.status, result.num_observations) == ("ABSTAIN_INDISTINGUISHABLE", 0)


def test_poses_move_with_the_sensor_and_change_what_is_expected() -> None:
    """From different poses the same movement leads to different places."""
    a, b, c, d = (f"ROOT/PART/{x}" for x in "ABCD")
    inducer = ObjectFrameInducer()
    for i in range(10):
        inducer.observe(ObjectExemplar(
            f"m{i}", "machine",
            tuple(PathObservation(p, f) for p, f in ((a, "x"), (b, "bell"), (c, "x"), (d, "drum"))),
            (TransitionObservation(a, "NEXT", b), TransitionObservation(c, "NEXT", d)),
        ))
    frames = inducer.consolidate()
    pose = {p: frames.resolve_pose_id("machine", p) for p in (a, b, c, d)}
    models = ActionModelStore.compile_from_counts(
        frame_names=["machine"], action_names=["NEXT", f"inspect:{c}"],
        outcome_names=["bell", "drum", "x"],
        counts={(0, 0): {0: 10, 1: 10}, (0, 1): {2: 10}},
    )
    engine = ActiveInferenceEngine(models, object_frames=frames)
    engine.reset(frame_ids=[0, 0], pose_ids=[pose[a], pose[c]])
    assert engine.evaluate_actions_eig([0])[1][0] > 0.9  # one bit: where are we?
    engine.assimilate(0, 0)
    posterior = dict(zip(engine.beam.active["pose"].tolist(), engine.beam.posterior(), strict=True))
    assert set(posterior) == {pose[b], pose[d]}
    assert posterior[pose[b]] > 0.95
    # Inspecting a named place puts every hypothesis there.
    engine.assimilate(1, 2)
    assert engine.beam.active["pose"].tolist() == [pose[c]]
    engine.reset()
    assert engine.beam.active["pose"].tolist() == [frames.get_frame(0).root_pose]

    # Without object frames there is nothing to tell the poses apart, and nothing is invented.
    flat = ActiveInferenceEngine(models)
    flat.reset(frame_ids=[0, 0], pose_ids=[pose[a], pose[c]])
    flat.assimilate(0, 0)
    assert flat.beam.active["pose"].tolist() == [pose[a], pose[c]]
    assert flat.beam.posterior() == pytest.approx([0.5, 0.5])


# -- active inference: truncation ------------------------------------------------------------------


def _coded_frames(n_frames: int, *, dull_actions: int, bits: int) -> ActionModelStore:
    """``dull_actions`` that say nothing, then ``bits`` that spell the frame number in binary."""
    counts = {
        (f, a): {(f >> (a - dull_actions)) & 1 if a >= dull_actions else 0: 100}
        for f in range(n_frames) for a in range(dull_actions + bits)
    }
    return ActionModelStore.compile_from_counts(
        frame_names=[f"f{i}" for i in range(n_frames)],
        action_names=[f"a{i}" for i in range(dull_actions + bits)],
        outcome_names=["zero", "one"], counts=counts,
    )


def test_admission_ranks_by_score_and_keeps_the_excluded_mass() -> None:
    log_weights = np.zeros(100, dtype=np.float32)
    log_weights[80] = 3.0
    beam = HypothesisBeam(capacity=64)
    beam.load(np.arange(100), np.zeros(100), log_weights)
    assert beam.count == 64
    assert 80 in beam.active["frame"]
    total = math.exp(3.0) + 99
    assert beam.residual_mass == pytest.approx(36 / total)
    assert beam.frame_posterior(100)[[80, 99]] == pytest.approx([math.exp(3.0) / total, 1 / total])
    assert beam.posterior().sum() + beam.residual_mass == pytest.approx(1.0)


@pytest.mark.parametrize("favored", [False, True])
def test_a_frame_beyond_the_beam_can_be_recognized(favored: bool) -> None:
    models = _coded_frames(100, dull_actions=0, bits=7)
    engine = ActiveInferenceEngine(models)
    engine.reset(log_priors=[2.0 * (favored and i == 80) for i in range(100)])
    assert engine.beam.count == 64
    assert favored == (80 in engine.beam.active["frame"])
    for bit in range(7):
        assert engine.top_frames()[1] < 0.9  # never certain while alternatives remain
        engine.assimilate(bit, (80 >> bit) & 1)
    assert engine.top_frames()[0] == 80
    result = engine.recognize(
        _Scene({f"a{b}": ("zero", "one")[(80 >> b) & 1] for b in range(7)}), initial_pose=None
    )
    assert (result.status, result.predicted_frame) == ("RECOGNIZED", "f80")
    assert sum(result.posterior_by_frame.values()) == pytest.approx(1.0)


def test_frames_outside_the_beam_still_count_as_distinguishable() -> None:
    """The 64 admitted frames are identical; only the excluded ones differ from them."""
    models = ActionModelStore.compile_from_counts(
        frame_names=[f"f{i}" for i in range(80)], action_names=["look"], outcome_names=["p", "q"],
        counts={(f, 0): {int(f >= 64): 100} for f in range(80)},
    )
    engine = ActiveInferenceEngine(models)
    engine.reset()
    assert engine.evaluate_actions_eig()[1][0] > 0.5


def test_an_informative_action_is_found_wherever_it_is() -> None:
    models = _coded_frames(2, dull_actions=17, bits=1)
    engine = ActiveInferenceEngine(models)
    engine.reset()
    shortlist = engine.candidate_actions()
    assert len(shortlist) == ActiveInferenceConfig().max_candidate_actions
    assert 17 in shortlist
    assert engine.select_action()[0] == 17
    scene = _Scene({f"a{i}": "zero" for i in range(17)} | {"a17": "one"})
    result = engine.recognize(scene, initial_pose=None)
    assert (result.status, result.predicted_frame, scene.asked) == ("RECOGNIZED", "f1", ["a17"])
    # The baselines choose among everything that is available, not among the informative actions.
    engine.reset()
    assert engine.select_action(policy="fixed", fixed_sequence=[16])[0] == 16
    assert {engine.select_action(policy="random")[0] for _ in range(300)} == set(range(18))


def test_an_unmodeled_start_is_not_charged() -> None:
    scene = _Scene({"a0": "one"})
    result = ActiveInferenceEngine(_coded_frames(2, dull_actions=0, bits=1)).recognize(scene)
    assert (result.num_observations, result.predicted_frame, scene.asked) == (1, "f1", ["a0"])


# -- action model probabilities --------------------------------------------------------------------


def test_unrelated_outcomes_do_not_dilute_a_deterministic_action() -> None:
    def compiled(extra: int) -> ActionModelStore:
        names = ["yes", "no", *(f"unrelated{i}" for i in range(extra))]
        counts = {(0, 0): {0: 5}, (1, 0): {1: 5}}
        counts |= {(0, 1): {2 + i: 1 for i in range(extra)}} if extra else {}
        return ActionModelStore.compile_from_counts(
            frame_names=["f", "g"], action_names=["look", "elsewhere"], outcome_names=names,
            counts=counts, max_outcomes_per_action=20_000,
        )

    small, large = compiled(0), compiled(10_000)
    assert large.prob_matrix[0, 0, 0] > 0.98
    assert large.prob_matrix[0, 0, 0] == pytest.approx(small.prob_matrix[0, 0, 0])
    assert large.cond_entropy_bits[0, 0] == pytest.approx(small.cond_entropy_bits[0, 0], abs=1e-4)
    assert large.prob_matrix.sum(axis=2) == pytest.approx(np.ones((2, 2)), abs=1e-3)


def test_missing_evidence_is_not_an_observation() -> None:
    inducer = ObjectFrameInducer()
    for i in range(5):
        inducer.observe(ObjectExemplar(f"c{i}", "cup", (PathObservation("ROOT", "round"),)))
        inducer.observe(ObjectExemplar(
            f"d{i}", "door", (PathObservation("ROOT", "flat"), PathObservation("ROOT/PART/HINGE", "metal"))
        ))
    models = ActionModelStore.from_object_frames(inducer.consolidate())
    cup, door = models.frame_to_id["cup"], models.frame_to_id["door"]
    hinge = models.action_to_id["inspect:ROOT/PART/HINGE"]
    assert models.get_model(cup, hinge) is None
    assert not np.any(models.outcomes["id"] == models.outcome_to_id["none"])
    row = models.prob_matrix[cup, hinge]
    assert row[row > 0] == pytest.approx(np.full(np.count_nonzero(row), 1 / np.count_nonzero(row)))
    # Confirmed absence still speaks against the frame that is known to have the part.
    engine = ActiveInferenceEngine(models)
    engine.reset()
    engine.assimilate(hinge, None, status="absent")
    assert engine.beam.frame_posterior(2)[cup] > 0.9
    assert engine.beam.frame_posterior(2)[door] < 0.1


def test_a_truncated_outcome_uses_the_mass_folded_into_other() -> None:
    models = ActionModelStore.compile_from_counts(
        frame_names=["varied", "fixed"], action_names=["look"],
        outcome_names=[f"o{i}" for i in range(30)],
        counts={(0, 0): {i: 10 for i in range(30)}, (1, 0): {0: 300}},
        max_outcomes_per_action=16,
    )
    other = models.outcome_to_id["__OTHER__"]
    assert models.prob_matrix[0, 0, other] == pytest.approx(0.5, abs=0.01)
    engine = ActiveInferenceEngine(models)
    engine.reset()
    engine.assimilate(0, 29)  # known by name, but not kept for this action
    assert engine.beam.frame_posterior(2)[0] > 0.99


# -- lateral voting --------------------------------------------------------------------------------


def test_lateral_rounds_do_not_count_evidence_twice() -> None:
    train = generate_voting_episodes(per_sense=20, seed=1)
    voter = CalibratedColumnVoter(max_lateral_rounds=3)
    voter.fit_columns(train)
    for episode in generate_voting_episodes(per_sense=5, seed=2):
        observation, candidates = episode.observation, episode.candidates
        once = voter.vote(observation, candidates, rounds=1)
        # Exactly one weighted contribution per column on top of the prior.
        votes = [c.vote(observation, candidates) for c in voter.columns]
        for h in candidates:
            evidence = sum(
                w * (v.log_posteriors[h] - v.log_priors[h])
                for w, v in zip(voter.weights, votes, strict=True) if h in v.evaluated
            )
            assert once.log_scores[h] == pytest.approx(voter.base_log_prior[h] + evidence)
        for rounds in (2, 3):
            more = voter.vote(observation, candidates, rounds=rounds)
            assert more.rounds == rounds
            assert more.posteriors == pytest.approx(once.posteriors)
            assert more.column_votes == once.column_votes


def test_lateral_messages_carry_only_what_the_peers_know() -> None:
    voter = CalibratedColumnVoter()
    voter.fit_columns(generate_voting_episodes(per_sense=20, seed=1))
    episode = generate_voting_episodes(per_sense=5, seed=2)[4]  # all three columns see something
    result = voter.vote(episode.observation, episode.candidates, rounds=2)
    assert voter.vote(episode.observation, episode.candidates).lateral_messages == {}
    for i, column in enumerate(voter.columns):
        vote = result.column_votes[column.name]
        for h in episode.candidates:
            own = voter.weights[i] * (vote.log_posteriors[h] - vote.log_priors[h])
            assert result.lateral_messages[column.name][h] + own == pytest.approx(result.log_scores[h])
