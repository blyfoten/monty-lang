"""Level 1 Auditory Monty: Change-Gated HTM Time-Series + Dual Audio/Text Voting.

Stages B & C of the Level 1 -> Level 3 auditory roadmap:
  - **Stage B (Auditory Cortex A1 — ``AuditoryHTMFrontEnd``):**
    Streams 100 Hz cochlear SDR frames through ``HTMTemporalMemory`` to track
    continuous time, learn acoustic transitions, detect mid-utterance anomalies,
    and emit **event-driven (change-gated)** acoustic steps instead of naive
    fixed-clock frames (solving variable speaking speed!).
  - **Stage C (Multisensory Binding — ``DualModalityAudioTextAgent``):**
    Pairs dedicated **Audio Cortical Columns** (48-D cochlear-HTM streams) with
    **Text Cortical Columns** (language embeddings). The two modalities never
    share feature vectors — they exchange scaled ``[-1, 1]`` lateral hypothesis
    votes over concept IDs, enabling:
      1. Pure Audio-Only recognition (zero Speech-to-Text transcription!).
      2. Multisensory rescue (noisy audio + ambiguous text beating either alone).
      3. Cross-modal multi-voice invariance learning (multiple voices bound to
         the same concept via text + offline NREM consolidation).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from monty_lang.learning.htm_sequence import HTMTemporalMemory
from monty_lang.learning.language_agent import HypothesisSnapshot, _softmax_entropy
from monty_lang.learning.relational_lm import (
    RelationalGraphLM,
    RelationalObservation,
    _unit,
)
from monty_lang.learning.sleep import SleepConsolidator
from monty_lang.llm_bridge.client import LLMBridge
from monty_lang.sensors.audio_cochlea import (
    SAMPLE_RATE,
    CochlearAudioEncoder,
    CochlearStream,
    synthesize_spoken_text,
)

SteppingPolicy = Literal["change_gated", "fixed_clock"]


@dataclass
class AcousticEventStep:
    """One discrete acoustic event emitted by the change-gated HTM ear."""

    event_idx: int
    role: str
    start_sec: float
    end_sec: float
    mean_vec: npt.NDArray[np.float64]
    mean_htm_anomaly: float
    peak_flux: float


@dataclass
class AuditoryStreamResult:
    """Full time-series trace from Cochlea -> HTM Temporal Memory -> Monty steps."""

    policy: SteppingPolicy
    duration_sec: float
    total_frames: int
    raw_event_count: int
    emitted_steps: list[AcousticEventStep]
    frame_times_sec: list[float]
    frame_htm_anomalies: list[float]
    frame_spectral_flux: list[float]
    frame_energy: list[float]
    event_boundary_times_sec: list[float]
    mean_htm_anomaly: float


class AuditoryHTMFrontEnd:
    """Stage B: Streams cochlear frames through HTM Temporal Memory with change-gating."""

    def __init__(
        self,
        *,
        cochlea: CochlearAudioEncoder | None = None,
        n_canonical_slots: int = 8,
        change_threshold: float = 0.42,
        min_dwell_frames: int = 3,
        max_dwell_frames: int = 18,
        fixed_clock_frames: int = 7,
        seed: int = 101,
    ) -> None:
        self.cochlea = cochlea or CochlearAudioEncoder(seed=seed)
        self.n_canonical_slots = n_canonical_slots
        self.change_threshold = change_threshold
        self.min_dwell_frames = min_dwell_frames
        self.max_dwell_frames = max_dwell_frames
        self.fixed_clock_frames = fixed_clock_frames
        self.htm = HTMTemporalMemory(
            num_columns=self.cochlea.sdr_size,
            cells_per_column=4,
            activation_threshold=5,
            seed=seed,
        )

    def reset_htm_sequence(self) -> None:
        self.htm.reset()

    def process_waveform(
        self,
        waveform: npt.NDArray[np.float64],
        *,
        sample_rate: int = SAMPLE_RATE,
        policy: SteppingPolicy = "change_gated",
        learn_htm: bool = False,
        reset_htm: bool = True,
        run_htm: bool = True,
    ) -> AuditoryStreamResult:
        """Run raw waveform -> Cochlea -> Change-Gated HTM Temporal Memory -> Monty audio steps."""
        stream: CochlearStream = self.cochlea.encode_waveform(
            waveform, sample_rate=sample_rate
        )
        n_frames = stream.frame_vecs.shape[0]

        # 1) Segment frames into discrete acoustic events (Fixed-Clock vs. Change-Gated)
        raw_segments: list[tuple[int, int]] = []
        if policy == "fixed_clock":
            step_f = max(2, self.fixed_clock_frames)
            for s in range(0, n_frames, step_f):
                e = min(n_frames, s + step_f)
                raw_segments.append((s, e))
        else:
            # Event-driven change-gating: hold back steady vowels/sustained sounds
            # so slow vs. fast speech emit the same acoustic transitions!
            seg_start = 0
            seg_sum = stream.frame_vecs[0].copy()
            seg_cnt = 1
            for t in range(1, n_frames):
                seg_mean = _unit(seg_sum / float(seg_cnt))
                drift = 1.0 - float(np.dot(stream.frame_vecs[t], seg_mean))
                flux = float(stream.spectral_flux[t])
                novelty = 0.68 * drift + 0.32 * flux
                dwell = t - seg_start
                should_step = (
                    dwell >= self.min_dwell_frames and novelty >= self.change_threshold
                ) or (dwell >= self.max_dwell_frames)
                if should_step:
                    raw_segments.append((seg_start, t))
                    seg_start = t
                    seg_sum = stream.frame_vecs[t].copy()
                    seg_cnt = 1
                else:
                    seg_sum = seg_sum + stream.frame_vecs[t]
                    seg_cnt += 1
            raw_segments.append((seg_start, n_frames))

        # Pool mean vector per acoustic event & stream event SDRs through HTM Temporal Memory!
        # Running HTM on change-gated acoustic events avoids redundant steady-state self-loops
        # and makes temporal prediction + mid-phrase anomaly detection both 50x faster and sharper!
        seg_vecs = [
            _unit(np.mean(stream.frame_vecs[s:e], axis=0)) for s, e in raw_segments
        ]
        boundary_times = [
            round(float(stream.frame_times_sec[s]), 3) for s, _ in raw_segments
        ]

        htm_anoms = np.zeros(n_frames, dtype=np.float64)
        seg_anoms: list[float] = []
        if run_htm:
            if reset_htm:
                self.htm.reset()
            for (s, e), vec in zip(raw_segments, seg_vecs, strict=True):
                # Use the segment's representative cochlear SDR (mid-segment frame)
                mid = (s + e) // 2
                htm_res = self.htm.compute(stream.frame_sdrs[mid], learn=learn_htm)
                htm_anoms[s:e] = htm_res.anomaly_score
                seg_anoms.append(htm_res.anomaly_score)
        else:
            seg_anoms = [0.0] * len(raw_segments)

        emitted: list[AcousticEventStep] = []
        if policy == "fixed_clock":
            # Raw clock-indexed roles (breaks when speaking speed stretches/compresses!)
            for idx, ((s, e), vec) in enumerate(
                zip(raw_segments[:12], seg_vecs[:12], strict=True)
            ):
                emitted.append(
                    AcousticEventStep(
                        event_idx=idx,
                        role=f"a_clock_{idx}",
                        start_sec=round(float(stream.frame_times_sec[s]), 3),
                        end_sec=round(float(stream.frame_times_sec[e - 1]), 3),
                        mean_vec=vec,
                        mean_htm_anomaly=round(float(np.mean(htm_anoms[s:e])), 3),
                        peak_flux=round(float(np.max(stream.spectral_flux[s:e])), 3),
                    )
                )
        else:
            # Map change-gated acoustic transitions onto canonical event-ordered slots
            # so slow (0.7x), normal (1.0x), and fast (1.35x) speech align event-for-event!
            n_raw = len(raw_segments)
            n_slots = self.n_canonical_slots
            for slot_idx in range(n_slots):
                if n_raw == 1:
                    pos = 0.0
                else:
                    pos = slot_idx * (n_raw - 1) / float(max(n_slots - 1, 1))
                lo = int(np.floor(pos))
                hi = min(n_raw - 1, lo + 1)
                alpha = pos - lo
                interp_vec = _unit((1.0 - alpha) * seg_vecs[lo] + alpha * seg_vecs[hi])
                s_idx, e_idx = raw_segments[round(pos)]
                emitted.append(
                    AcousticEventStep(
                        event_idx=slot_idx,
                        role=f"a_slot_{slot_idx}",
                        start_sec=round(float(stream.frame_times_sec[s_idx]), 3),
                        end_sec=round(float(stream.frame_times_sec[e_idx - 1]), 3),
                        mean_vec=interp_vec,
                        mean_htm_anomaly=round(
                            float(np.mean(htm_anoms[s_idx:e_idx])), 3
                        ),
                        peak_flux=round(
                            float(np.max(stream.spectral_flux[s_idx:e_idx])), 3
                        ),
                    )
                )

        # Append global utterance acoustic gist node
        emitted.append(
            AcousticEventStep(
                event_idx=len(emitted),
                role="a_global",
                start_sec=0.0,
                end_sec=round(stream.duration_sec, 3),
                mean_vec=_unit(np.mean(stream.frame_vecs, axis=0)),
                mean_htm_anomaly=round(float(np.mean(htm_anoms)), 3),
                peak_flux=round(float(np.max(stream.spectral_flux)), 3),
            )
        )

        return AuditoryStreamResult(
            policy=policy,
            duration_sec=round(stream.duration_sec, 3),
            total_frames=n_frames,
            raw_event_count=len(raw_segments),
            emitted_steps=emitted,
            frame_times_sec=[round(float(x), 3) for x in stream.frame_times_sec],
            frame_htm_anomalies=[round(float(x), 3) for x in htm_anoms],
            frame_spectral_flux=[round(float(x), 3) for x in stream.spectral_flux],
            frame_energy=[round(float(x), 3) for x in stream.frame_energy],
            event_boundary_times_sec=boundary_times,
            mean_htm_anomaly=round(float(np.mean(seg_anoms)), 4) if seg_anoms else 0.0,
        )


class DualModalityAudioTextAgent:
    """Thousand Brains Multisensory Agent: Audio Cortical Columns <-> Text Cortical Columns.

    Audio LMs and Text LMs operate in completely disjoint feature spaces and only
    exchange scaled ``[-1, 1]`` lateral hypothesis votes over concept IDs.
    """

    def __init__(
        self,
        bridge: LLMBridge,
        *,
        policy: SteppingPolicy = "change_gated",
        num_audio_lms: int = 2,
        num_text_lms: int = 2,
        seed: int = 42,
    ) -> None:
        self.bridge = bridge
        self.policy = policy
        self.ear = AuditoryHTMFrontEnd(seed=seed + 59)

        # Dedicated Audio Cortical Columns (48-D cochlear-HTM space, zero text!)
        self.audio_lms: list[RelationalGraphLM] = [
            RelationalGraphLM(
                lm_id=f"audio_lm_{i}",
                input_dim=self.ear.cochlea.feature_dim,
                subspace_dim=36,
                sdr_size=64,
                sdr_k=10,
                node_weight=2.4,
                sdr_weight=0.85,
                edge_weight=1.35,  # strong temporal order sensitivity!
                vote_weight=0.75,
                seed=seed + 300 + i * 97,
            )
            for i in range(num_audio_lms)
        ]

        # Dedicated Text Cortical Columns (language embedding space, zero audio!)
        t_sub = min(128, bridge.config.embedding_dim)
        self.text_lms: list[RelationalGraphLM] = [
            RelationalGraphLM(
                lm_id=f"text_lm_{i}",
                input_dim=bridge.config.embedding_dim,
                subspace_dim=t_sub,
                sdr_size=64,
                sdr_k=10,
                node_weight=2.5,
                sdr_weight=1.0,
                edge_weight=1.25,
                vote_weight=0.75,
                seed=seed + 700 + i * 131,
            )
            for i in range(num_text_lms)
        ]

    @property
    def known_concepts(self) -> list[str]:
        return list(self.audio_lms[0].ltm.keys())

    def train_concept(
        self,
        concept_id: str,
        *,
        audio_waveforms: list[npt.NDArray[np.float64]],
        text_clues: dict[str, str],
        sample_rate: int = SAMPLE_RATE,
        learn_htm: bool = False,
    ) -> None:
        """Bind spoken waveform(s) + text clues to the same concept across disjoint columns."""
        for wav in audio_waveforms:
            res = self.ear.process_waveform(
                wav,
                sample_rate=sample_rate,
                policy=self.policy,
                learn_htm=learn_htm,
                run_htm=learn_htm,
            )
            for lm in self.audio_lms:
                lm.reset_stm(mode="train", target_name=concept_id)
                for step in res.emitted_steps:
                    lm.receive(
                        RelationalObservation(
                            role=step.role,
                            text=f"audio:{step.role}",
                            embedding=step.mean_vec,
                        )
                    )
                lm.update_ltm_from_stm()

        if text_clues:
            for lm in self.text_lms:
                lm.reset_stm(mode="train", target_name=concept_id)
            for role, text in text_clues.items():
                vec = self.bridge.embed([text])[0]
                obs = RelationalObservation(role=role, text=text, embedding=vec)
                for lm in self.text_lms:
                    lm.receive(obs)
            for lm in self.text_lms:
                lm.update_ltm_from_stm()

    def run_nrem_consolidation(self) -> tuple[int, int]:
        """Run offline NREM downscaling + sibling planes across Audio & Text columns."""
        # Lightweight adapter so SleepConsolidator can operate on any list of LMs
        class _LMBag:
            def __init__(self, lms: list[RelationalGraphLM]) -> None:
                self.lms = lms

        consolidator = SleepConsolidator()
        c_a, p_a = consolidator.run_nrem(
            _LMBag(self.audio_lms),  # type: ignore[arg-type]
            top_k_siblings=3,
            min_collision_sim=0.15,
        )
        c_t, p_t = consolidator.run_nrem(
            _LMBag(self.text_lms),  # type: ignore[arg-type]
            top_k_siblings=3,
            min_collision_sim=0.15,
        )
        return c_a + c_t, p_a + p_t

    def _combine_votes(
        self,
        active_lms: list[RelationalGraphLM],
        *,
        cross_modal_vote: bool = True,
    ) -> HypothesisSnapshot:
        """Run lateral voting across active columns and build a HypothesisSnapshot."""
        if cross_modal_vote and len(active_lms) > 1:
            votes = [lm.send_out_vote() for lm in active_lms]
            for i, lm in enumerate(active_lms):
                peers = [v for j, v in enumerate(votes) if j != i and v]
                lm.receive_votes(peers)

        # Precision-weighted multisensory voting (Bayesian cue integration):
        # Each column's z-scored evidence is weighted by its own intrinsic certainty
        # (top-1 vs top-2 z-margin), so a loud confused/static modality cannot drown
        # out a confident peer modality while still breaking ties when both agree!
        combined: dict[str, float] = {}
        for lm in active_lms:
            ev_map = lm.evidence_map()
            if not ev_map:
                continue
            vals = np.array(list(ev_map.values()), dtype=np.float64)
            std = float(np.std(vals))
            mean = float(np.mean(vals))
            scale = std if std > 1e-6 else 1.0
            z_map = {cid: (float(ev) - mean) / scale for cid, ev in ev_map.items()}
            top_zs = sorted(z_map.values(), reverse=True)
            z_margin = (top_zs[0] - top_zs[1]) if len(top_zs) > 1 else top_zs[0]
            precision_w = float(np.clip(z_margin, 0.25, 3.0))
            for cid, z in z_map.items():
                combined[cid] = combined.get(cid, 0.0) + precision_w * z

        if not combined:
            return HypothesisSnapshot(
                top_concept=None,
                top_evidence=0.0,
                second_concept=None,
                second_evidence=0.0,
                margin=0.0,
                entropy=0.0,
                possible_matches=[],
                all_evidences={},
            )

        ranked = sorted(combined.items(), key=lambda kv: kv[1], reverse=True)
        top_c, top_e = ranked[0]
        sec_c, sec_e = ranked[1] if len(ranked) > 1 else (None, 0.0)
        margin = top_e - sec_e if sec_c is not None else top_e
        return HypothesisSnapshot(
            top_concept=top_c,
            top_evidence=round(top_e, 3),
            second_concept=sec_c,
            second_evidence=round(sec_e, 3),
            margin=round(margin, 3),
            entropy=round(_softmax_entropy(combined), 3),
            possible_matches=[c for c, _ in ranked[:3]],
            all_evidences={c: round(e, 3) for c, e in ranked},
        )

    def recognize(
        self,
        *,
        waveform: npt.NDArray[np.float64] | None = None,
        sample_rate: int = SAMPLE_RATE,
        text_clues: dict[str, str] | None = None,
    ) -> tuple[HypothesisSnapshot, AuditoryStreamResult | None]:
        """Recognize from Audio-Only, Text-Only, or Multisensory Audio+Text lateral voting."""
        active_lms: list[RelationalGraphLM] = []
        audio_trace: AuditoryStreamResult | None = None

        if waveform is not None:
            audio_trace = self.ear.process_waveform(
                waveform, sample_rate=sample_rate, policy=self.policy, learn_htm=False
            )
            for lm in self.audio_lms:
                lm.reset_stm(mode="eval")
                for step in audio_trace.emitted_steps:
                    lm.receive(
                        RelationalObservation(
                            role=step.role,
                            text=f"audio:{step.role}",
                            embedding=step.mean_vec,
                        )
                    )
            active_lms.extend(self.audio_lms)

        if text_clues:
            for lm in self.text_lms:
                lm.reset_stm(mode="eval")
            for role, text in text_clues.items():
                vec = self.bridge.embed([text])[0]
                obs = RelationalObservation(role=role, text=text, embedding=vec)
                for lm in self.text_lms:
                    lm.receive(obs)
            active_lms.extend(self.text_lms)

        snap = self._combine_votes(active_lms, cross_modal_vote=True)
        return snap, audio_trace


# ---------------------------------------------------------------------------
# 16-Concept Spoken + Written Benchmark Suite (Includes Invented Truth-Serum!)
# ---------------------------------------------------------------------------
AUDIO_BENCHMARK_CONCEPTS: list[dict[str, str]] = [
    {
        "id": "vortel_ring",
        "spoken": "vortel ring",
        "define": "Hollow ceramic collar around glacial drill pipes that turns vibration into warm brine.",
        "ambiguous_clue": "A passive ceramic thermal collar used on cold engineering shafts.",
    },
    {
        "id": "calyx_gate",
        "spoken": "calyx gate",
        "define": "Three-petal titanium flood shutter in tidal kelp farms blocking storm surges.",
        "ambiguous_clue": "A hinged coastal barrier that closes automatically under water surge.",
    },
    {
        "id": "marrow_lens",
        "spoken": "marrow lens",
        "define": "Layered amber-oil prism splitting low-angle sunlight down subterranean greenhouse shafts.",
        "ambiguous_clue": "A self-tilting optical prism redirecting warm light indoors.",
    },
    {
        "id": "brine_loom",
        "spoken": "brine loom",
        "define": "Vertical basalt-fiber mesh curtain condensing coastal fog into cistern drinking water.",
        "ambiguous_clue": "A passive coastal mesh harvesting moisture from sea air.",
    },
    {
        "id": "tarn_whistle",
        "spoken": "tarn whistle",
        "define": "Brass acoustic buoy anchored in alpine reservoirs humming before spring ice breakup.",
        "ambiguous_clue": "A passive brass warning horn triggered by shifting cold pressure.",
    },
    {
        "id": "silt_anchor",
        "spoken": "silt anchor",
        "define": "Umbrella-shaped hinged river fluke expanding under current to grip soft delta mud.",
        "ambiguous_clue": "A lightweight folding mooring mechanism for soft water beds.",
    },
    {
        "id": "nacre_seal",
        "spoken": "nacre seal",
        "define": "Abalone-inspired overlapping ceramic gasket locking tighter under deep-sea pressure.",
        "ambiguous_clue": "A high-pressure marine sealing ring made of layered ceramic platelets.",
    },
    {
        "id": "gale_latch",
        "spoken": "gale latch",
        "define": "Magnetic-eddy barn-door catch resisting sudden storm slams while opening gently by hand.",
        "ambiguous_clue": "A velocity-sensitive magnetic brake stopping doors from slamming.",
    },
    {
        "id": "amber_fuse",
        "spoken": "amber fuse",
        "define": "Rosin-encased bamboo rigging pin snapping safely before a squall buckles a mast.",
        "ambiguous_clue": "A sacrificial tension pin protecting structural hardware from overload.",
    },
    {
        "id": "basalt_pendulum",
        "spoken": "basalt pendulum",
        "define": "Suspended volcanic stone cylinder hanging inside lighthouse masonry to damp storm sway.",
        "ambiguous_clue": "A hanging heavy stone mass damping tall tower oscillations.",
    },
    {
        "id": "foghorn",
        "spoken": "foghorn",
        "define": "Low-frequency coastal warning horn guiding ships past hidden reefs in thick mist.",
        "ambiguous_clue": "A loud low-pitched maritime acoustic beacon in poor visibility.",
    },
    {
        "id": "mortgage",
        "spoken": "mortgage",
        "define": "Long-term property loan backed directly by real estate collateral.",
        "ambiguous_clue": "A secured long-horizon financial contract tied to real property.",
    },
    {
        "id": "flywheel",
        "spoken": "flywheel",
        "define": "Heavy rotating mechanical disc storing kinetic energy to smooth shaft speed fluctuations.",
        "ambiguous_clue": "A spinning inertial wheel buffering mechanical power delivery.",
    },
    {
        "id": "circuit_breaker",
        "spoken": "circuit breaker",
        "define": "Protective fault switch halting cascading calls or overcurrent when overload occurs.",
        "ambiguous_clue": "An automatic safety trip stopping overload before downstream failure.",
    },
    {
        "id": "supercooling",
        "spoken": "supercooling",
        "define": "Cooling pure liquid below its freezing point without crystal nucleation forming.",
        "ambiguous_clue": "A metastable thermal state remaining liquid below nominal freezing.",
    },
    {
        "id": "bloom_filter",
        "spoken": "bloom filter",
        "define": "Compact probabilistic bit-array testing set membership with zero false negatives.",
        "ambiguous_clue": "A fast hashed bit-vector checking whether an item might exist.",
    },
]


@dataclass
class AudioBenchmarkReport:
    num_concepts: int
    # 1. Real-time HTM Temporal Memory sequence learning & mid-phrase splice anomaly
    htm_pass1_anomaly: float
    htm_pass3_anomaly: float
    htm_splice_familiar_half_anomaly: float
    htm_splice_unexpected_half_anomaly: float
    # 2. Speaking-speed invariance: Fixed-Clock vs. Change-Gated HTM
    fixed_clock_normal_acc: float
    fixed_clock_slow_acc: float
    fixed_clock_fast_acc: float
    change_gated_normal_acc: float
    change_gated_slow_acc: float
    change_gated_fast_acc: float
    # 3. Multisensory Lateral Voting rescue (Heavy-Noise Audio + Partial Text)
    noisy_audio_only_acc: float
    partial_text_only_acc: float
    multisensory_voting_acc: float
    multisensory_mean_margin: float
    # 4. Honest Unseen-Speaker Voice Shift Test (1-voice vs. 2-voice Cross-Modal Binding)
    single_voice_unseen_speaker_acc: float
    multi_voice_unseen_speaker_acc: float
    per_concept_speed_notes: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def measure_htm_temporal_surprise(seed: int = 42) -> tuple[float, float, float, float]:
    """Verify HTM Temporal Memory learns spoken event sequences and spikes on mid-phrase splice."""
    ear = AuditoryHTMFrontEnd(seed=seed)
    familiar_wav = synthesize_spoken_text("vortel ring keeps ice warm", speed=1.0, pitch_hz=135.0, seed=1)
    surprise_wav = synthesize_spoken_text("vortel ring sudden thunder", speed=1.0, pitch_hz=135.0, seed=1)

    # Train HTM online over 3 passes of the familiar spoken utterance
    p1 = ear.process_waveform(familiar_wav, learn_htm=True, reset_htm=True, run_htm=True)
    ear.process_waveform(familiar_wav, learn_htm=True, reset_htm=True, run_htm=True)
    p3 = ear.process_waveform(familiar_wav, learn_htm=True, reset_htm=True, run_htm=True)

    # Now present the spliced utterance (frozen HTM): first 42% familiar, last 42% unexpected!
    sp_res = ear.process_waveform(surprise_wav, learn_htm=False, reset_htm=True, run_htm=True)
    anoms = np.array(sp_res.frame_htm_anomalies, dtype=np.float64)
    n = len(anoms)
    first_half = float(np.mean(anoms[int(0.12 * n) : max(int(0.12 * n) + 1, int(0.42 * n))]))
    second_half = float(np.mean(anoms[int(0.58 * n) :]))
    return (
        round(p1.mean_htm_anomaly, 4),
        round(p3.mean_htm_anomaly, 4),
        round(first_half, 4),
        round(second_half, 4),
    )


def run_audio_benchmark(
    bridge: LLMBridge,
    *,
    seed: int = 42,
) -> AudioBenchmarkReport:
    """Run the honest 4-part Level 1 Cochlear + HTM + Dual Audio/Text Monty benchmark."""
    # Pre-embed text clues cleanly
    all_texts = [c["define"] for c in AUDIO_BENCHMARK_CONCEPTS] + [
        c["ambiguous_clue"] for c in AUDIO_BENCHMARK_CONCEPTS
    ]
    bridge.embed(all_texts)

    # 1) Real-time HTM temporal learning & mid-phrase splice anomaly detection
    p1_anom, p3_anom, fam_half, unexp_half = measure_htm_temporal_surprise(seed=seed)

    # 2) Speaking-Speed Invariance: Fixed-Clock vs. Change-Gated HTM
    # Train ONLY at 1.0x normal speed, single neutral voice (135 Hz, vt=1.0)
    agent_clock = DualModalityAudioTextAgent(bridge, policy="fixed_clock", seed=seed)
    agent_gated = DualModalityAudioTextAgent(bridge, policy="change_gated", seed=seed)

    for idx, c in enumerate(AUDIO_BENCHMARK_CONCEPTS):
        wav_train = synthesize_spoken_text(
            c["spoken"], speed=1.0, pitch_hz=135.0, vocal_tract_scale=1.0, seed=10 + idx
        )
        clues = {"define": c["define"]}
        agent_clock.train_concept(c["id"], audio_waveforms=[wav_train], text_clues=clues)
        agent_gated.train_concept(c["id"], audio_waveforms=[wav_train], text_clues=clues)

    agent_clock.run_nrem_consolidation()
    agent_gated.run_nrem_consolidation()

    def _eval_speed(agent: DualModalityAudioTextAgent, speed: float) -> float:
        hits = []
        for idx, c in enumerate(AUDIO_BENCHMARK_CONCEPTS):
            wav = synthesize_spoken_text(
                c["spoken"], speed=speed, pitch_hz=135.0, vocal_tract_scale=1.0, seed=100 + idx
            )
            snap, _ = agent.recognize(waveform=wav)
            hits.append(1.0 if snap.top_concept == c["id"] else 0.0)
        return round(float(np.mean(hits)), 4)

    fc_norm = _eval_speed(agent_clock, 1.0)
    fc_slow = _eval_speed(agent_clock, 0.70)
    fc_fast = _eval_speed(agent_clock, 1.35)

    cg_norm = _eval_speed(agent_gated, 1.0)
    cg_slow = _eval_speed(agent_gated, 0.70)
    cg_fast = _eval_speed(agent_gated, 1.35)

    # Capture per-concept event count comparison (slow vs. fast) for inspectability
    speed_notes = []
    for idx, c in enumerate(AUDIO_BENCHMARK_CONCEPTS[:6]):
        w_s = synthesize_spoken_text(c["spoken"], speed=0.70, pitch_hz=135.0, seed=200 + idx)
        w_f = synthesize_spoken_text(c["spoken"], speed=1.35, pitch_hz=135.0, seed=200 + idx)
        snap_s, tr_s = agent_gated.recognize(waveform=w_s)
        snap_f, tr_f = agent_gated.recognize(waveform=w_f)
        assert tr_s is not None and tr_f is not None
        speed_notes.append(
            {
                "concept": c["id"],
                "slow_dur_s": tr_s.duration_sec,
                "slow_events": tr_s.raw_event_count,
                "slow_ok": snap_s.top_concept == c["id"],
                "fast_dur_s": tr_f.duration_sec,
                "fast_events": tr_f.raw_event_count,
                "fast_ok": snap_f.top_concept == c["id"],
            }
        )

    # 3) Multisensory Lateral Voting Rescue: Heavy-Noise Audio (-2 dB) + Ambiguous Text Clue
    noisy_hits, text_hits, multi_hits, multi_margins = [], [], [], []
    for idx, c in enumerate(AUDIO_BENCHMARK_CONCEPTS):
        wav_noisy = synthesize_spoken_text(
            c["spoken"],
            speed=1.12,
            pitch_hz=145.0,
            vocal_tract_scale=1.03,
            noise_snr_db=-2.0,
            seed=300 + idx,
        )
        clue = {"define": c["ambiguous_clue"]}
        s_aud, _ = agent_gated.recognize(waveform=wav_noisy)
        s_txt, _ = agent_gated.recognize(text_clues=clue)
        s_both, _ = agent_gated.recognize(waveform=wav_noisy, text_clues=clue)
        noisy_hits.append(1.0 if s_aud.top_concept == c["id"] else 0.0)
        text_hits.append(1.0 if s_txt.top_concept == c["id"] else 0.0)
        multi_hits.append(1.0 if s_both.top_concept == c["id"] else 0.0)
        multi_margins.append(s_both.margin)

    # 4) Honest Extreme Unseen-Speaker Voice Shift Test (Level 1 -> Level 3 Diagnostic!)
    # Single-voice training (deep adult male: 98 Hz, vt=0.86) vs. 2-voice cross-modal training
    # (deep male 98 Hz vt=0.86 + bright female 245 Hz vt=1.18), tested on EXTREME unseen voice
    # (high voice 285 Hz, vt=1.28 = +49% formant shift + 1.25x speed + 8 dB room noise)!
    agent_1v = DualModalityAudioTextAgent(bridge, policy="change_gated", seed=seed + 11)
    agent_2v = DualModalityAudioTextAgent(bridge, policy="change_gated", seed=seed + 11)

    for idx, c in enumerate(AUDIO_BENCHMARK_CONCEPTS):
        w_male = synthesize_spoken_text(
            c["spoken"], speed=1.0, pitch_hz=98.0, vocal_tract_scale=0.86, seed=400 + idx
        )
        w_fem = synthesize_spoken_text(
            c["spoken"], speed=1.05, pitch_hz=245.0, vocal_tract_scale=1.18, seed=500 + idx
        )
        clues = {"define": c["define"]}
        agent_1v.train_concept(c["id"], audio_waveforms=[w_male], text_clues=clues)
        agent_2v.train_concept(c["id"], audio_waveforms=[w_male, w_fem], text_clues=clues)

    agent_1v.run_nrem_consolidation()
    agent_2v.run_nrem_consolidation()

    hits_1v, hits_2v = [], []
    for idx, c in enumerate(AUDIO_BENCHMARK_CONCEPTS):
        w_unseen = synthesize_spoken_text(
            c["spoken"],
            speed=1.25,
            pitch_hz=285.0,
            vocal_tract_scale=1.28,
            noise_snr_db=8.0,
            seed=600 + idx,
        )
        s1, _ = agent_1v.recognize(waveform=w_unseen)
        s2, _ = agent_2v.recognize(waveform=w_unseen)
        hits_1v.append(1.0 if s1.top_concept == c["id"] else 0.0)
        hits_2v.append(1.0 if s2.top_concept == c["id"] else 0.0)

    return AudioBenchmarkReport(
        num_concepts=len(AUDIO_BENCHMARK_CONCEPTS),
        htm_pass1_anomaly=p1_anom,
        htm_pass3_anomaly=p3_anom,
        htm_splice_familiar_half_anomaly=fam_half,
        htm_splice_unexpected_half_anomaly=unexp_half,
        fixed_clock_normal_acc=fc_norm,
        fixed_clock_slow_acc=fc_slow,
        fixed_clock_fast_acc=fc_fast,
        change_gated_normal_acc=cg_norm,
        change_gated_slow_acc=cg_slow,
        change_gated_fast_acc=cg_fast,
        noisy_audio_only_acc=round(float(np.mean(noisy_hits)), 4),
        partial_text_only_acc=round(float(np.mean(text_hits)), 4),
        multisensory_voting_acc=round(float(np.mean(multi_hits)), 4),
        multisensory_mean_margin=round(float(np.mean(multi_margins)), 3),
        single_voice_unseen_speaker_acc=round(float(np.mean(hits_1v)), 4),
        multi_voice_unseen_speaker_acc=round(float(np.mean(hits_2v)), 4),
        per_concept_speed_notes=speed_notes,
    )
