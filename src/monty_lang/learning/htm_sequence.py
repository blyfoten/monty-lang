"""Pure-NumPy HTM Temporal Memory layer for online SDR sequence prediction (Experiment D).

Complements Monty's reference-frame ``EvidenceGraphLM`` with classic Numenta HTM
1D sequence learning:
  - Encodes incoming Sparse Distributed Representations (SDRs) across mini-columns
    with multiple cells per column (enabling high-order context representation).
  - Predicts the next linguistic chunk/SDR online via Hebbian distal dendrite learning.
  - Emits an ``anomaly_score`` in ``[0, 1]`` — spikes indicate novel phrases or
    conceptual boundaries where a higher-level Monty LM should take a step.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt


@dataclass
class HTMStepResult:
    """Output of one online HTM Temporal Memory step."""

    active_cells: set[tuple[int, int]]
    predictive_columns: set[int]
    anomaly_score: float
    burst_count: int


class HTMTemporalMemory:
    """Lightweight online HTM Temporal Memory over binary SDR inputs."""

    def __init__(
        self,
        num_columns: int = 32,
        cells_per_column: int = 4,
        activation_threshold: int = 3,
        initial_permanence: float = 0.35,
        connected_permanence: float = 0.5,
        permanence_inc: float = 0.15,
        permanence_dec: float = 0.05,
        seed: int = 42,
    ) -> None:
        self.num_columns = num_columns
        self.cells_per_column = cells_per_column
        self.activation_threshold = activation_threshold
        self.initial_permanence = initial_permanence
        self.connected_permanence = connected_permanence
        self.permanence_inc = permanence_inc
        self.permanence_dec = permanence_dec
        self.rng = np.random.default_rng(seed)

        # Map cell (col, cell_idx) -> list of distal segments, where each segment
        # is dict[presynaptic_cell, permanence]
        self._segments: dict[tuple[int, int], list[dict[tuple[int, int], float]]] = {}
        self._prev_active_cells: set[tuple[int, int]] = set()
        self._prev_winner_cells: set[tuple[int, int]] = set()
        self._predictive_cells: set[tuple[int, int]] = set()

    def reset(self) -> None:
        """Reset short-term sequence context while keeping learned distal synapses."""
        self._prev_active_cells = set()
        self._prev_winner_cells = set()
        self._predictive_cells = set()

    def compute(
        self,
        sdr: npt.NDArray[np.float64],
        *,
        learn: bool = True,
    ) -> HTMStepResult:
        """Process one binary SDR (shape ``(num_columns,)``) and update predictions."""
        active_cols = [int(i) for i in np.flatnonzero(sdr > 0.5)]
        if not active_cols:
            return HTMStepResult(set(), set(), anomaly_score=0.0, burst_count=0)

        active_cells: set[tuple[int, int]] = set()
        winner_cells: set[tuple[int, int]] = set()
        burst_count = 0

        for col in active_cols:
            pred_in_col = [c for c in self._predictive_cells if c[0] == col]
            if pred_in_col:
                for cell in pred_in_col:
                    active_cells.add(cell)
                    winner_cells.add(cell)
                    if learn:
                        self._reinforce_matching_segments(cell, self._prev_active_cells)
            else:
                # Unexpected input -> column bursts (all cells activate)
                burst_count += 1
                for idx in range(self.cells_per_column):
                    active_cells.add((col, idx))
                winner = self._least_used_cell(col)
                winner_cells.add(winner)
                if learn and self._prev_winner_cells:
                    self._grow_segment(winner, self._prev_winner_cells)

        anomaly = burst_count / float(len(active_cols))

        # Compute next-step predictions from active_cells
        next_predictive: set[tuple[int, int]] = set()
        for cell, segs in self._segments.items():
            for seg in segs:
                connected_active = sum(
                    1
                    for pre, perm in seg.items()
                    if perm >= self.connected_permanence and pre in active_cells
                )
                if connected_active >= self.activation_threshold:
                    next_predictive.add(cell)
                    break

        self._prev_active_cells = active_cells
        self._prev_winner_cells = winner_cells
        self._predictive_cells = next_predictive

        return HTMStepResult(
            active_cells=active_cells,
            predictive_columns={c[0] for c in next_predictive},
            anomaly_score=float(anomaly),
            burst_count=burst_count,
        )

    def _least_used_cell(self, col: int) -> tuple[int, int]:
        counts = [len(self._segments.get((col, i), [])) for i in range(self.cells_per_column)]
        min_c = min(counts)
        candidates = [i for i, c in enumerate(counts) if c == min_c]
        chosen = int(self.rng.choice(candidates))
        return (col, chosen)

    def _grow_segment(
        self,
        cell: tuple[int, int],
        presynaptic: set[tuple[int, int]],
    ) -> None:
        seg = {
            pre: min(1.0, self.initial_permanence + self.permanence_inc)
            for pre in presynaptic
        }
        self._segments.setdefault(cell, []).append(seg)

    def _reinforce_matching_segments(
        self,
        cell: tuple[int, int],
        prev_active: set[tuple[int, int]],
    ) -> None:
        for seg in self._segments.get(cell, []):
            overlap = sum(1 for pre in seg if pre in prev_active)
            if overlap >= self.activation_threshold:
                for pre in list(seg.keys()):
                    if pre in prev_active:
                        seg[pre] = min(1.0, seg[pre] + self.permanence_inc)
                    else:
                        seg[pre] = max(0.0, seg[pre] - self.permanence_dec)
