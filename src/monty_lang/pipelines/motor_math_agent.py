"""Goal-Directed Symbolic & Mechanical Problem Solving ("Thinking by Acting").

Trains a multi-column ``RelationalMontyAgent`` to solve unseen algebraic and
mechanical physics equations purely through discrete SymPy motor actions
(``swap_sides``, ``expand_lhs``, ``multiply_denom``, ``subtract_const``,
``divide_coeff``, ``take_sqrt``, ``apply_diff``) with **zero LLM reasoning
calls at train or test time**:

  1. **Trial-and-Error Tactile Learning (Training Split, 12 equations):**
     Monty explores symbolic actions directly in ``SymPyMotorEnvironment`` with
     no ground-truth action labels. Valid moves commit ``(state -> action)``
     affordances into LTM; invalid moves hit a SymPy tactile wall and record a
     repulsive boundary on the misfired motor affordance.
  2. **Offline NREM Sleep Consolidation (0 external data):**
     Downscales shared algebraic background drift and builds inter-action
     contrastive sibling planes separating closely confusable symbolic states.
  3. **Blind Zero-LLM Evaluation (12 Unseen Equations):**
     Compares Random Motor Policy vs. Untrained Monty vs. Daytime Trained Monty
     vs. Morning NREM-Consolidated Monty (reloaded from ``.pkl``) on strict
     first-try solve rate, tactile-guided solve rate, step accuracy, and walls.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from monty_lang.envs.sympy_solver_env import (
    ALL_MOTOR_ACTIONS,
    MotorAction,
    SymPyMotorEnvironment,
    SymPyProblem,
    build_training_problems,
    build_unseen_test_problems,
)
from monty_lang.learning.relational_lm import RelationalMontyAgent
from monty_lang.learning.sleep import SleepConsolidator
from monty_lang.llm_bridge.client import LLMBridge


@dataclass
class ProblemEvalTrace:
    problem_id: str
    domain: str
    description: str
    solved_strict: bool
    solved_tactile: bool
    steps_taken: int
    walls_hit: int
    min_steps: int
    first_try_hits: int
    decision_points: int
    action_sequence: list[str]
    final_equation: str


@dataclass
class PolicyEvalSummary:
    policy_name: str
    strict_solve_rate: float
    tactile_solve_rate: float
    first_try_step_acc: float
    mean_steps: float
    mean_walls: float
    solved_count_strict: int
    solved_count_tactile: int
    total_problems: int
    traces: list[ProblemEvalTrace] = field(default_factory=list)


@dataclass
class MotorSolveReport:
    train_problems: int
    test_problems: int
    epoch1_train_walls: int
    epoch2_train_walls: int
    nrem_roles_centered: int
    nrem_sibling_planes_built: int
    llm_chat_calls_at_test: int
    checkpoint_path: str
    checkpoint_verified: bool
    random_baseline: PolicyEvalSummary
    untrained_monty: PolicyEvalSummary
    trained_daytime_monty: PolicyEvalSummary
    trained_morning_monty: PolicyEvalSummary

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MotorMathAgent:
    """Sensorimotor Monty agent that chooses SymPy symbolic actions via cortical voting."""

    def __init__(
        self,
        bridge: LLMBridge,
        *,
        num_lms: int = 3,
        seed: int = 42,
    ) -> None:
        self.bridge = bridge
        self.num_lms = num_lms
        self.seed = seed
        self.subspace_dim = min(192, bridge.config.embedding_dim)
        self.agent = RelationalMontyAgent(
            bridge,
            num_lms=num_lms,
            subspace_dim=self.subspace_dim,
            seed=seed,
        )
        self._embed_cache: dict[str, np.ndarray] = {}

    def _embed_cached(self, text: str) -> np.ndarray:
        vec = self._embed_cache.get(text)
        if vec is None:
            vec = self.bridge.embed([text])[0]
            self._embed_cache[text] = vec
        return vec

    def rank_actions(
        self,
        structure_text: str,
        canonical_eq: str,
        *,
        explore_unknown_first: bool = False,
    ) -> list[MotorAction]:
        """Rank all 7 discrete motor actions using multi-column cortical voting (0 LLM calls)."""
        if not self.agent.known_concepts:
            return list(ALL_MOTOR_ACTIONS)

        s_vec = self._embed_cached(structure_text)
        c_vec = self._embed_cached(canonical_eq)
        self.agent.start_episode(mode="eval")
        self.agent.step_text("structure", structure_text, embedding=s_vec)
        snap = self.agent.step_text("canonical_eq", canonical_eq, embedding=c_vec)
        ev = snap.all_evidences

        known = [a for a in ALL_MOTOR_ACTIONS if a in ev]
        unknown = [a for a in ALL_MOTOR_ACTIONS if a not in ev]
        known_sorted = sorted(known, key=lambda a: ev[a], reverse=True)

        if explore_unknown_first and unknown:
            # During exploration, prefer high-confidence known affordance if margin is strong,
            # otherwise interleave unknown actions so every motor affordance gets discovered!
            if known_sorted and ev[known_sorted[0]] > 6.5:
                return known_sorted + unknown
            return unknown + known_sorted
        return known_sorted + unknown

    def learn_from_episode(
        self,
        problem: SymPyProblem,
        *,
        max_total_attempts: int = 28,
    ) -> tuple[bool, int]:
        """Interactive trial-and-error in SymPy (no ground-truth action labels!)."""
        env = SymPyMotorEnvironment(problem)
        structure_text, canonical_eq = env.reset()
        attempts = 0

        while not env.is_goal() and attempts < max_total_attempts:
            tried_here: set[MotorAction] = set()
            ranked = self.rank_actions(
                structure_text, canonical_eq, explore_unknown_first=True
            )
            progressed = False

            for action in ranked:
                if action in tried_here:
                    continue
                tried_here.add(action)
                attempts += 1

                s_vec = self._embed_cached(structure_text)
                c_vec = self._embed_cached(canonical_eq)
                res = env.step(action)

                if res.contact == "wall":
                    # Tactile resistance! Mark this state as a repulsive wall for misfired action.
                    if action in self.agent.known_concepts:
                        self.agent.record_tactile_wall(
                            action, "structure", structure_text, embedding=s_vec
                        )
                        self.agent.record_tactile_wall(
                            action, "canonical_eq", canonical_eq, embedding=c_vec
                        )
                else:
                    # Exact SymPy progress! Commit (state -> winning motor action) to LTM in 1 shot.
                    self.agent.start_episode(mode="train", target_name=action)
                    self.agent.step_text("structure", structure_text, embedding=s_vec)
                    self.agent.step_text("canonical_eq", canonical_eq, embedding=c_vec)
                    self.agent.end_episode()
                    structure_text, canonical_eq = res.structure_text, res.canonical_eq
                    progressed = True
                    break

            if not progressed:
                break

        return env.is_goal(), env.walls_hit

    def evaluate_blind(
        self,
        problems: list[SymPyProblem],
        *,
        policy_name: str,
        max_steps: int = 8,
    ) -> PolicyEvalSummary:
        """Zero-LLM, frozen-LTM blind evaluation on unseen equations."""
        traces: list[ProblemEvalTrace] = []
        total_first_hits = 0
        total_decisions = 0

        for prob in problems:
            env = SymPyMotorEnvironment(prob)
            structure_text, canonical_eq = env.reset()
            seq: list[str] = []
            first_hits = 0
            decisions = 0
            strict_failed = False

            while not env.is_goal() and env.steps_taken < max_steps:
                decisions += 1
                ranked = self.rank_actions(
                    structure_text, canonical_eq, explore_unknown_first=False
                )
                first_try = True
                progressed = False

                for action in ranked:
                    if env.steps_taken >= max_steps:
                        break
                    res = env.step(action)
                    seq.append(f"{action}{'' if res.contact != 'wall' else '(wall)'}")
                    if res.contact != "wall":
                        if first_try:
                            first_hits += 1
                        structure_text, canonical_eq = (
                            res.structure_text,
                            res.canonical_eq,
                        )
                        progressed = True
                        break
                    strict_failed = True
                    first_try = False

                if not progressed:
                    break

            solved_tactile = env.is_goal()
            solved_strict = solved_tactile and (not strict_failed)
            total_first_hits += first_hits
            total_decisions += decisions

            traces.append(
                ProblemEvalTrace(
                    problem_id=prob.problem_id,
                    domain=prob.domain,
                    description=prob.description,
                    solved_strict=solved_strict,
                    solved_tactile=solved_tactile,
                    steps_taken=env.steps_taken,
                    walls_hit=env.walls_hit,
                    min_steps=prob.min_steps,
                    first_try_hits=first_hits,
                    decision_points=decisions,
                    action_sequence=seq,
                    final_equation=f"{env.lhs} = {env.rhs}",
                )
            )

        n = max(len(traces), 1)
        solved_s = sum(1 for t in traces if t.solved_strict)
        solved_t = sum(1 for t in traces if t.solved_tactile)
        return PolicyEvalSummary(
            policy_name=policy_name,
            strict_solve_rate=round(solved_s / n, 4),
            tactile_solve_rate=round(solved_t / n, 4),
            first_try_step_acc=round(total_first_hits / max(total_decisions, 1), 4),
            mean_steps=round(float(np.mean([t.steps_taken for t in traces])), 2),
            mean_walls=round(float(np.mean([t.walls_hit for t in traces])), 2),
            solved_count_strict=solved_s,
            solved_count_tactile=solved_t,
            total_problems=len(traces),
            traces=traces,
        )


def _eval_random_policy(
    problems: list[SymPyProblem],
    *,
    max_steps: int = 8,
    seeds: tuple[int, ...] = (11, 22, 33, 44, 55),
) -> PolicyEvalSummary:
    """Multi-seed uniform random motor policy baseline on the exact same unseen equations."""
    strict_rates, tactile_rates, first_accs, steps_all, walls_all = [], [], [], [], []
    last_solved_s = 0
    last_solved_t = 0

    for seed in seeds:
        rng = np.random.default_rng(seed)
        solved_s = 0
        solved_t = 0
        f_hits = 0
        decs = 0
        steps_list = []
        walls_list = []

        for prob in problems:
            env = SymPyMotorEnvironment(prob)
            env.reset()
            strict_failed = False

            while not env.is_goal() and env.steps_taken < max_steps:
                decs += 1
                perm = list(ALL_MOTOR_ACTIONS)
                rng.shuffle(perm)
                first_try = True
                progressed = False
                for action in perm:
                    if env.steps_taken >= max_steps:
                        break
                    res = env.step(action)
                    if res.contact != "wall":
                        if first_try:
                            f_hits += 1
                        progressed = True
                        break
                    strict_failed = True
                    first_try = False
                if not progressed:
                    break

            ok_t = env.is_goal()
            ok_s = ok_t and (not strict_failed)
            solved_t += int(ok_t)
            solved_s += int(ok_s)
            steps_list.append(env.steps_taken)
            walls_list.append(env.walls_hit)

        strict_rates.append(solved_s / len(problems))
        tactile_rates.append(solved_t / len(problems))
        first_accs.append(f_hits / max(decs, 1))
        steps_all.append(float(np.mean(steps_list)))
        walls_all.append(float(np.mean(walls_list)))
        last_solved_s = round(float(np.mean(strict_rates)) * len(problems))
        last_solved_t = round(float(np.mean(tactile_rates)) * len(problems))

    return PolicyEvalSummary(
        policy_name="random_motor_policy (5-seed avg)",
        strict_solve_rate=round(float(np.mean(strict_rates)), 4),
        tactile_solve_rate=round(float(np.mean(tactile_rates)), 4),
        first_try_step_acc=round(float(np.mean(first_accs)), 4),
        mean_steps=round(float(np.mean(steps_all)), 2),
        mean_walls=round(float(np.mean(walls_all)), 2),
        solved_count_strict=last_solved_s,
        solved_count_tactile=last_solved_t,
        total_problems=len(problems),
        traces=[],
    )


def run_motor_solve_experiment(
    bridge: LLMBridge,
    *,
    output_dir: str | Path = Path("runs/motor_solve"),
    num_lms: int = 3,
    seed: int = 42,
) -> MotorSolveReport:
    """Run full Zero-LLM Goal-Directed SymPy Problem Solving benchmark."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_probs = build_training_problems()
    test_probs = build_unseen_test_problems()

    # 1) Baselines: Random motor policy + Untrained Monty
    random_res = _eval_random_policy(test_probs)
    solver = MotorMathAgent(bridge, num_lms=num_lms, seed=seed)
    untrained_res = solver.evaluate_blind(test_probs, policy_name="untrained_monty")

    # 2) Interactive trial-and-error learning in SymPy (2 passes to measure wall reduction)
    epoch1_walls = 0
    for prob in train_probs:
        _, walls = solver.learn_from_episode(prob)
        epoch1_walls += walls

    epoch2_walls = 0
    for prob in train_probs:
        _, walls = solver.learn_from_episode(prob)
        epoch2_walls += walls

    daytime_res = solver.evaluate_blind(
        test_probs, policy_name="trained_daytime_monty"
    )

    # 3) Offline NREM Sleep Consolidation (0 external data, 0 LLM calls)
    consolidator = SleepConsolidator()
    n_centered, n_planes = consolidator.run_nrem(
        solver.agent, top_k_siblings=3, min_collision_sim=0.10
    )

    # 4) Persist consolidated solver brain to disk & reload into a fresh agent!
    ckpt = out_dir / "motor_solver_brain.pkl"
    solver.agent.save(ckpt)

    reloaded = MotorMathAgent(bridge, num_lms=num_lms, seed=seed)
    reloaded.agent.load(ckpt)
    reloaded._embed_cache = dict(solver._embed_cache)
    ckpt_ok = set(reloaded.agent.known_concepts) == set(ALL_MOTOR_ACTIONS)

    morning_res = reloaded.evaluate_blind(
        test_probs, policy_name="trained_morning_monty (NREM + reload)"
    )

    return MotorSolveReport(
        train_problems=len(train_probs),
        test_problems=len(test_probs),
        epoch1_train_walls=epoch1_walls,
        epoch2_train_walls=epoch2_walls,
        nrem_roles_centered=n_centered,
        nrem_sibling_planes_built=n_planes,
        llm_chat_calls_at_test=0,
        checkpoint_path=str(ckpt),
        checkpoint_verified=ckpt_ok,
        random_baseline=random_res,
        untrained_monty=untrained_res,
        trained_daytime_monty=daytime_res,
        trained_morning_monty=morning_res,
    )
