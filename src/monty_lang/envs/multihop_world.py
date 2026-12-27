"""Invented Multi-System Raw-Prose Corpus for Autonomous Reading & Multi-Hop Reasoning.

All devices, physical media, and causal chains belong to a 100% invented arctic/coastal
engineering world ("Vespera Outpost") so no LLM can answer questions from pretraining.

Crucial anti-shortcut property:
  - Every document describes ONLY ONE local link (1-hop) in natural prose paragraphs.
  - Multi-hop evaluation questions (2-hop, 3-hop, and 4-hop) ask about the downstream
    effect of an upstream change across 2 to 4 *separate* documents that never appear
    together — using paraphrased descriptions rather than verbatim text!
  - Includes 4 planted contradictory rumor documents so Monty's Autonomous Reader can
    be tested on online contradiction detection & quarantine during reading.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Polarity = Literal[1, -1]  # +1 = increases / triggers / strengthens; -1 = decreases / blocks / weakens


@dataclass(frozen=True)
class RawProseDocument:
    """One unstructured natural-language paragraph fed to Monty's Autonomous Reader."""

    doc_id: str
    subsystem: str
    title: str
    text: str
    # Ground-truth structured edge (ONLY used by mock parser / benchmark verifier, never shown to Vertex reader!)
    gold_source: str
    gold_source_desc: str
    gold_relation: str
    gold_target: str
    gold_target_desc: str
    gold_polarity: Polarity
    is_contradiction_rumor: bool = False


@dataclass(frozen=True)
class MultiHopQuestion:
    """One unseen 2-hop, 3-hop, or 4-hop causal reasoning question (never in any single doc!)."""

    question_id: str
    subsystem: str
    hops: int
    question_text: str
    # Paraphrased clues for start & target concepts (for zero-LLM cortical grounding)
    start_clue: str
    target_clue: str
    expected_start: str
    expected_target: str
    expected_bridge_concepts: tuple[str, ...]
    expected_net_polarity: Polarity  # +1 = increases/rises, -1 = decreases/drops


# ---------------------------------------------------------------------------
# 14 Valid Single-Hop Raw Prose Documents across 4 Independent Subsystems
# ---------------------------------------------------------------------------
VESPERA_RAW_DOCUMENTS: list[RawProseDocument] = [
    # --- Subsystem 1: Tidal Greenhouse (4-hop causal chain with polarity flips!) ---
    # kestrel_vane (+1) -> silt_pulse (-1) -> calyx_gate (+1) -> kelp_salinity (-1) -> amber_moss (+1) -> lumen_sap (-1) -> marrow_lens
    # Let's keep a super crisp 4-hop chain (5 nodes, 4 docs):
    # kestrel_vane --(+1)--> silt_pulse --(-1)--> kelp_salinity --(-1)--> amber_moss --(-1)--> marrow_lens
    # Check signs:
    #   2-hop (kestrel_vane -> kelp_salinity): (+1)*(-1) = -1 (drops)
    #   3-hop (kestrel_vane -> amber_moss):    (+1)*(-1)*(-1) = +1 (rises!)
    #   4-hop (kestrel_vane -> marrow_lens):   (+1)*(-1)*(-1)*(-1) = -1 (dims/drops!)
    RawProseDocument(
        doc_id="doc_tidal_01",
        subsystem="tidal_greenhouse",
        title="Rooftop Wind Harvester Log",
        text=(
            "During coastal winter gales, faster rotation of the kestrel_vane—a feather-ribbed "
            "rooftop wind turbine—directly pumps up the pressure of the silt_pulse, a pressurized "
            "hydraulic wave traveling through the station's seabed conduit."
        ),
        gold_source="kestrel_vane",
        gold_source_desc="Feather-ribbed rooftop wind turbine harvesting coastal gusts.",
        gold_relation="increases_pressure_of",
        gold_target="silt_pulse",
        gold_target_desc="Pressurized hydraulic wave traveling through the seabed conduit.",
        gold_polarity=1,
    ),
    RawProseDocument(
        doc_id="doc_tidal_02",
        subsystem="tidal_greenhouse",
        title="Seabed Intake Valve Manual",
        text=(
            "Whenever the seabed hydraulic wave known as the silt_pulse surges stronger, it slams "
            "the intake baffles shut and sharply reduces kelp_salinity, the dissolved salt "
            "concentration inside the lower tidal cultivation tanks."
        ),
        gold_source="silt_pulse",
        gold_source_desc="Pressurized hydraulic wave traveling through the seabed conduit.",
        gold_relation="reduces",
        gold_target="kelp_salinity",
        gold_target_desc="Dissolved salt concentration inside the lower tidal cultivation tanks.",
        gold_polarity=-1,
    ),
    RawProseDocument(
        doc_id="doc_tidal_03",
        subsystem="tidal_greenhouse",
        title="Botanical Tank Chemistry Note",
        text=(
            "Marine biologists noted that elevated kelp_salinity strongly suppresses the growth "
            "of amber_moss, a glowing golden bio-film that clings to flooded glass walls; "
            "conversely, fresher low-salt water lets amber_moss spread rapidly."
        ),
        gold_source="kelp_salinity",
        gold_source_desc="Dissolved salt concentration inside the lower tidal cultivation tanks.",
        gold_relation="suppresses",
        gold_target="amber_moss",
        gold_target_desc="Glowing golden bio-film clinging to flooded glass walls.",
        gold_polarity=-1,
    ),
    RawProseDocument(
        doc_id="doc_tidal_04",
        subsystem="tidal_greenhouse",
        title="Subterranean Skylight Maintenance",
        text=(
            "As thick sheets of amber_moss multiply across the glass dome, their opaque resin "
            "blocks incoming rays and dims the marrow_lens, the amber-oil optical prism that "
            "delivers daylight brightness to the underground mushroom vaults."
        ),
        gold_source="amber_moss",
        gold_source_desc="Glowing golden bio-film clinging to flooded glass walls.",
        gold_relation="dims",
        gold_target="marrow_lens",
        gold_target_desc="Amber-oil optical prism delivering daylight brightness to underground vaults.",
        gold_polarity=-1,
    ),
    # --- Subsystem 2: Glacial Borehole Rig (3-hop chain: 4 nodes, 3 docs) ---
    # vortel_ring (+1) -> brine_jacket (-1) -> ice_friction (-1) -> auger_speed
    # Signs: 2-hop (vortel_ring -> ice_friction) = -1; 3-hop (vortel_ring -> auger_speed) = +1!
    RawProseDocument(
        doc_id="doc_glacial_01",
        subsystem="glacial_borehole",
        title="Drill Collar Thermal Report",
        text=(
            "Higher vibration output from the vortel_ring, a hollow piezoelectric ceramic drill "
            "collar, heats up the surrounding brine_jacket, raising the liquid temperature of "
            "the circulating salt-water sleeve around the borehole."
        ),
        gold_source="vortel_ring",
        gold_source_desc="Hollow piezoelectric ceramic drill collar harvesting vibration into heat.",
        gold_relation="heats",
        gold_target="brine_jacket",
        gold_target_desc="Circulating warm salt-water sleeve surrounding the glacial borehole.",
        gold_polarity=1,
    ),
    RawProseDocument(
        doc_id="doc_glacial_02",
        subsystem="glacial_borehole",
        title="Borehole Lubrication Spec",
        text=(
            "A warmer brine_jacket melts encroaching frost crystals along the shaft wall and "
            "dramatically lowers ice_friction, the mechanical shear drag gripping the steel "
            "drill stem."
        ),
        gold_source="brine_jacket",
        gold_source_desc="Circulating warm salt-water sleeve surrounding the glacial borehole.",
        gold_relation="lowers",
        gold_target="ice_friction",
        gold_target_desc="Mechanical shear drag from frost crystals gripping the drill stem.",
        gold_polarity=-1,
    ),
    RawProseDocument(
        doc_id="doc_glacial_03",
        subsystem="glacial_borehole",
        title="Core Recovery Telemetry",
        text=(
            "Because motor torque is fixed, rising ice_friction directly slows down auger_speed, "
            "the rotational cutting rate of the deep glacier coring bit."
        ),
        gold_source="ice_friction",
        gold_source_desc="Mechanical shear drag from frost crystals gripping the drill stem.",
        gold_relation="slows",
        gold_target="auger_speed",
        gold_target_desc="Rotational cutting rate of the deep glacier coring bit.",
        gold_polarity=-1,
    ),
    # --- Subsystem 3: Geothermal Pottery Kiln (3-hop chain: 4 nodes, 3 docs) ---
    # cinder_spring (+1) -> flue_aperture (+1) -> plume_sieve (-1) -> ash_fallout
    # Signs: 2-hop (cinder_spring -> plume_sieve) = +1; 3-hop (cinder_spring -> ash_fallout) = -1!
    RawProseDocument(
        doc_id="doc_kiln_01",
        subsystem="geothermal_kiln",
        title="Steam Pipe Suspension Notes",
        text=(
            "Greater thermal expansion across the cinder_spring, a stacked volcanic-glass leaf "
            "suspension, pushes open the flue_aperture, widening the exhaust vent throat above "
            "the geothermal kiln."
        ),
        gold_source="cinder_spring",
        gold_source_desc="Stacked volcanic-glass leaf suspension absorbing steam-pipe expansion.",
        gold_relation="widens",
        gold_target="flue_aperture",
        gold_target_desc="Adjustable exhaust vent throat above the geothermal kiln.",
        gold_polarity=1,
    ),
    RawProseDocument(
        doc_id="doc_kiln_02",
        subsystem="geothermal_kiln",
        title="Chimney Vortex Dynamics",
        text=(
            "Opening a wider flue_aperture accelerates upward stack draft and spins the "
            "plume_sieve, a spiral copper chimney baffle, at higher vortex velocity."
        ),
        gold_source="flue_aperture",
        gold_source_desc="Adjustable exhaust vent throat above the geothermal kiln.",
        gold_relation="accelerates",
        gold_target="plume_sieve",
        gold_target_desc="Spiral copper chimney baffle spinning rising exhaust gases.",
        gold_polarity=1,
    ),
    RawProseDocument(
        doc_id="doc_kiln_03",
        subsystem="geothermal_kiln",
        title="Roof Spark Audit",
        text=(
            "Stronger vortex spin inside the plume_sieve centrifugally traps glowing embers into "
            "the sand tray and sharply cuts ash_fallout, the rate of hot sparks escaping onto "
            "the workshop roof."
        ),
        gold_source="plume_sieve",
        gold_source_desc="Spiral copper chimney baffle spinning rising exhaust gases.",
        gold_relation="cuts",
        gold_target="ash_fallout",
        gold_target_desc="Rate of hot glowing ash sparks escaping onto the workshop roof.",
        gold_polarity=-1,
    ),
    # --- Subsystem 4: Abyssal Cable Relay (3-hop chain: 4 nodes, 3 docs) ---
    # abyssal_depth (+1) -> nacre_seal (-1) -> brine_seepage (-1) -> relay_signal
    # Signs: 2-hop (abyssal_depth -> brine_seepage) = -1; 3-hop (abyssal_depth -> relay_signal) = +1!
    RawProseDocument(
        doc_id="doc_abyssal_01",
        subsystem="abyssal_relay",
        title="Deep Trench Deployment Spec",
        text=(
            "Increasing abyssal_depth raises external ocean hydrostatic pressure, which presses "
            "the overlapping ceramic platelets of the nacre_seal tighter together and boosts "
            "its compression lock."
        ),
        gold_source="abyssal_depth",
        gold_source_desc="Ocean depth and external hydrostatic water pressure on subsea gear.",
        gold_relation="tightens",
        gold_target="nacre_seal",
        gold_target_desc="Abalone-inspired overlapping ceramic gasket around subsea cable boxes.",
        gold_polarity=1,
    ),
    RawProseDocument(
        doc_id="doc_abyssal_02",
        subsystem="abyssal_relay",
        title="Junction Box Moisture Log",
        text=(
            "Higher compression lock across the nacre_seal closes microscopic gaps and sharply "
            "reduces brine_seepage, the slow intrusion of conductive seawater into the optical "
            "splice chamber."
        ),
        gold_source="nacre_seal",
        gold_source_desc="Abalone-inspired overlapping ceramic gasket around subsea cable boxes.",
        gold_relation="reduces",
        gold_target="brine_seepage",
        gold_target_desc="Slow intrusion of conductive seawater into the optical splice chamber.",
        gold_polarity=-1,
    ),
    RawProseDocument(
        doc_id="doc_abyssal_03",
        subsystem="abyssal_relay",
        title="Fiber Optics Diagnostics",
        text=(
            "Any increase in conductive brine_seepage corrodes coupler mirrors and degrades "
            "relay_signal, lowering optical transmission strength across the trench link."
        ),
        gold_source="brine_seepage",
        gold_source_desc="Slow intrusion of conductive seawater into the optical splice chamber.",
        gold_relation="degrades",
        gold_target="relay_signal",
        gold_target_desc="Optical transmission strength across the subsea trench cable link.",
        gold_polarity=-1,
    ),
]


# ---------------------------------------------------------------------------
# 4 Planted Contradiction Rumor Documents (opposite causal polarity to verified docs!)
# ---------------------------------------------------------------------------
VESPERA_CONTRADICTION_RUMORS: list[RawProseDocument] = [
    RawProseDocument(
        doc_id="rumor_01",
        subsystem="tidal_greenhouse",
        title="Unverified Dockside Rumor",
        text=(
            "An outdated memo mistakenly claimed that a stronger silt_pulse opens the intake "
            "baffles wider and raises kelp_salinity inside the lower cultivation tanks."
        ),
        gold_source="silt_pulse",
        gold_source_desc="Pressurized hydraulic wave traveling through the seabed conduit.",
        gold_relation="raises",
        gold_target="kelp_salinity",
        gold_target_desc="Dissolved salt concentration inside the lower tidal cultivation tanks.",
        gold_polarity=1,  # Contradicts verified -1!
        is_contradiction_rumor=True,
    ),
    RawProseDocument(
        doc_id="rumor_02",
        subsystem="glacial_borehole",
        title="Faulty Field Note",
        text=(
            "A confused trainee wrote that heating the brine_jacket somehow increases "
            "ice_friction and makes frost grip the drill stem harder."
        ),
        gold_source="brine_jacket",
        gold_source_desc="Circulating warm salt-water sleeve surrounding the glacial borehole.",
        gold_relation="increases",
        gold_target="ice_friction",
        gold_target_desc="Mechanical shear drag from frost crystals gripping the drill stem.",
        gold_polarity=1,  # Contradicts verified -1!
        is_contradiction_rumor=True,
    ),
    RawProseDocument(
        doc_id="rumor_03",
        subsystem="geothermal_kiln",
        title="Corrupted Audit Entry",
        text=(
            "One corrupted log entry asserted that faster vortex spin inside the plume_sieve "
            "increases ash_fallout by flinging extra glowing sparks onto the roof."
        ),
        gold_source="plume_sieve",
        gold_source_desc="Spiral copper chimney baffle spinning rising exhaust gases.",
        gold_relation="increases",
        gold_target="ash_fallout",
        gold_target_desc="Rate of hot glowing ash sparks escaping onto the workshop roof.",
        gold_polarity=1,  # Contradicts verified -1!
        is_contradiction_rumor=True,
    ),
    RawProseDocument(
        doc_id="rumor_04",
        subsystem="abyssal_relay",
        title="Mistaken Subsea Spec",
        text=(
            "An unverified supplier sheet falsely claimed that tighter compression on the "
            "nacre_seal increases brine_seepage into the optical splice chamber."
        ),
        gold_source="nacre_seal",
        gold_source_desc="Abalone-inspired overlapping ceramic gasket around subsea cable boxes.",
        gold_relation="increases",
        gold_target="brine_seepage",
        gold_target_desc="Slow intrusion of conductive seawater into the optical splice chamber.",
        gold_polarity=1,  # Contradicts verified -1!
        is_contradiction_rumor=True,
    ),
]


# ---------------------------------------------------------------------------
# 12 Unseen Multi-Hop Reasoning Questions (2-Hop, 3-Hop, and 4-Hop!)
# Notice: Paraphrased descriptions, ZERO direct document co-occurrence!
# ---------------------------------------------------------------------------
VESPERA_MULTIHOP_QUESTIONS: list[MultiHopQuestion] = [
    # --- 2-Hop Questions (6) ---
    MultiHopQuestion(
        question_id="q_tidal_2hop_a",
        subsystem="tidal_greenhouse",
        hops=2,
        question_text=(
            "If coastal winter gales spin the rooftop feather-ribbed wind turbine faster, "
            "does the dissolved salt concentration in the lower tidal tanks increase or decrease?"
        ),
        start_clue="Feather-ribbed rooftop wind turbine spinning faster in coastal winter gales",
        target_clue="Dissolved salt concentration inside the lower tidal cultivation tanks",
        expected_start="kestrel_vane",
        expected_target="kelp_salinity",
        expected_bridge_concepts=("silt_pulse",),
        expected_net_polarity=-1,
    ),
    MultiHopQuestion(
        question_id="q_tidal_2hop_b",
        subsystem="tidal_greenhouse",
        hops=2,
        question_text=(
            "If the seabed conduit hydraulic pressure wave surges stronger, does the golden "
            "bio-film on the flooded glass walls increase or decrease?"
        ),
        start_clue="Pressurized hydraulic wave surging stronger through the seabed conduit",
        target_clue="Glowing golden bio-film growing across flooded glass walls",
        expected_start="silt_pulse",
        expected_target="amber_moss",
        expected_bridge_concepts=("kelp_salinity",),
        expected_net_polarity=1,
    ),
    MultiHopQuestion(
        question_id="q_tidal_2hop_c",
        subsystem="tidal_greenhouse",
        hops=2,
        question_text=(
            "When dissolved salt concentration rises in the lower tidal tanks, does the "
            "underground optical daylight prism get brighter (increase) or dimmer (decrease)?"
        ),
        start_clue="Higher dissolved salt concentration inside the lower tidal tanks",
        target_clue="Amber-oil optical prism delivering daylight brightness to underground vaults",
        expected_start="kelp_salinity",
        expected_target="marrow_lens",
        expected_bridge_concepts=("amber_moss",),
        expected_net_polarity=1,  # (-1) * (-1) = +1!
    ),
    MultiHopQuestion(
        question_id="q_glacial_2hop",
        subsystem="glacial_borehole",
        hops=2,
        question_text=(
            "When vibration output from the hollow ceramic piezoelectric drill collar rises, "
            "does frost mechanical shear drag on the drill stem increase or decrease?"
        ),
        start_clue="Hollow piezoelectric ceramic drill collar vibrating harder to generate heat",
        target_clue="Mechanical shear drag from frost crystals gripping the steel drill stem",
        expected_start="vortel_ring",
        expected_target="ice_friction",
        expected_bridge_concepts=("brine_jacket",),
        expected_net_polarity=-1,
    ),
    MultiHopQuestion(
        question_id="q_kiln_2hop",
        subsystem="geothermal_kiln",
        hops=2,
        question_text=(
            "If thermal expansion increases on the stacked volcanic-glass pipe suspension, "
            "does the vortex velocity of the spiral copper chimney baffle increase or decrease?"
        ),
        start_clue="Stacked volcanic-glass leaf suspension expanding under hot steam pipes",
        target_clue="Spiral copper chimney baffle spinning rising exhaust gases",
        expected_start="cinder_spring",
        expected_target="plume_sieve",
        expected_bridge_concepts=("flue_aperture",),
        expected_net_polarity=1,
    ),
    MultiHopQuestion(
        question_id="q_abyssal_2hop",
        subsystem="abyssal_relay",
        hops=2,
        question_text=(
            "As subsea deployment goes to greater ocean hydrostatic depth, does conductive "
            "seawater intrusion into the optical splice chamber increase or decrease?"
        ),
        start_clue="Greater ocean depth and external hydrostatic water pressure",
        target_clue="Slow intrusion of conductive seawater into the optical splice chamber",
        expected_start="abyssal_depth",
        expected_target="brine_seepage",
        expected_bridge_concepts=("nacre_seal",),
        expected_net_polarity=-1,
    ),
    # --- 3-Hop & 4-Hop Questions (6 — completely invisible to Top-2 Flat RAG!) ---
    MultiHopQuestion(
        question_id="q_tidal_3hop_a",
        subsystem="tidal_greenhouse",
        hops=3,
        question_text=(
            "If winter storms spin the rooftop feather-ribbed wind turbine faster, does the "
            "glowing golden bio-film on the flooded glass walls increase or decrease?"
        ),
        start_clue="Feather-ribbed rooftop wind turbine harvesting coastal winter gusts",
        target_clue="Glowing golden bio-film clinging to flooded glass walls",
        expected_start="kestrel_vane",
        expected_target="amber_moss",
        expected_bridge_concepts=("silt_pulse", "kelp_salinity"),
        expected_net_polarity=1,  # (+1)*(-1)*(-1) = +1!
    ),
    MultiHopQuestion(
        question_id="q_tidal_3hop_b",
        subsystem="tidal_greenhouse",
        hops=3,
        question_text=(
            "When the seabed conduit hydraulic pressure wave surges stronger, does daylight "
            "brightness from the underground amber-oil prism increase or decrease?"
        ),
        start_clue="Pressurized hydraulic wave surging in the seabed conduit",
        target_clue="Amber-oil optical prism delivering daylight brightness underground",
        expected_start="silt_pulse",
        expected_target="marrow_lens",
        expected_bridge_concepts=("kelp_salinity", "amber_moss"),
        expected_net_polarity=-1,  # (-1)*(-1)*(-1) = -1!
    ),
    MultiHopQuestion(
        question_id="q_tidal_4hop",
        subsystem="tidal_greenhouse",
        hops=4,
        question_text=(
            "If coastal winter gales spin the rooftop feather-ribbed wind turbine faster, "
            "does daylight brightness through the underground amber-oil prism increase or decrease?"
        ),
        start_clue="Feather-ribbed rooftop wind turbine spinning faster in coastal gales",
        target_clue="Amber-oil optical prism delivering daylight brightness to underground vaults",
        expected_start="kestrel_vane",
        expected_target="marrow_lens",
        expected_bridge_concepts=("silt_pulse", "kelp_salinity", "amber_moss"),
        expected_net_polarity=-1,  # (+1)*(-1)*(-1)*(-1) = -1!
    ),
    MultiHopQuestion(
        question_id="q_glacial_3hop",
        subsystem="glacial_borehole",
        hops=3,
        question_text=(
            "If vibration output increases in the hollow piezoelectric ceramic drill collar, "
            "does the rotational cutting rate of the deep glacier coring bit increase or decrease?"
        ),
        start_clue="Hollow piezoelectric ceramic drill collar vibrating harder",
        target_clue="Rotational cutting rate of the deep glacier coring bit",
        expected_start="vortel_ring",
        expected_target="auger_speed",
        expected_bridge_concepts=("brine_jacket", "ice_friction"),
        expected_net_polarity=1,  # (+1)*(-1)*(-1) = +1!
    ),
    MultiHopQuestion(
        question_id="q_kiln_3hop",
        subsystem="geothermal_kiln",
        hops=3,
        question_text=(
            "When steam pipes expand harder across the stacked volcanic-glass leaf suspension, "
            "does the rate of hot glowing sparks landing on the workshop roof increase or decrease?"
        ),
        start_clue="Stacked volcanic-glass leaf suspension absorbing stronger steam-pipe expansion",
        target_clue="Rate of hot glowing ash sparks escaping onto the workshop roof",
        expected_start="cinder_spring",
        expected_target="ash_fallout",
        expected_bridge_concepts=("flue_aperture", "plume_sieve"),
        expected_net_polarity=-1,  # (+1)*(+1)*(-1) = -1!
    ),
    MultiHopQuestion(
        question_id="q_abyssal_3hop",
        subsystem="abyssal_relay",
        hops=3,
        question_text=(
            "If the subsea cable box is lowered to greater ocean hydrostatic depth, does "
            "optical transmission strength across the trench cable link increase or decrease?"
        ),
        start_clue="Greater ocean depth and external hydrostatic water pressure",
        target_clue="Optical transmission strength across the subsea trench cable link",
        expected_start="abyssal_depth",
        expected_target="relay_signal",
        expected_bridge_concepts=("nacre_seal", "brine_seepage"),
        expected_net_polarity=1,  # (+1)*(-1)*(-1) = +1!
    ),
]
