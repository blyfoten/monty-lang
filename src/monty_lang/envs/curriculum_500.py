"""Scalable 500+ Concept Curriculum Generator & Unified Monty Brain Builder.

Builds a large, inspectable, self-contained Monty brain (``monty_500_brain.pkl``)
combining:
  1. Our curated 64 confusable-concept bank (``CONCEPT_BANK_64``).
  2. 6 exact SymPy mechanical/math laws learned via tactile self-play + REM.
  3. 32 completely invented "Truth-Serum" concepts (impossible for any LLM to
     know from pretraining, so users can test genuine Monty LTM vs. LLM recall).
  4. Scalable domain expansion via Vertex AI / Gemini / vLLM (or deterministic
     procedural fallback in ``mock`` mode) across 16 technical & scientific
     domains up to ``target_count`` (default 500, supports 1,000+).
  5. Offline NREM synaptic downscaling & sibling plane sorting + unsupervised
     cross-domain Dream Link discovery + bundled SymPy Motor Solver LTM.
"""

from __future__ import annotations

import json
import logging
import pickle
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from monty_lang.envs.concept_bank_64 import CONCEPT_BANK_64, STRESS_ROLES
from monty_lang.envs.sympy_verifier import MECHANICAL_MATH_LAWS
from monty_lang.learning.relational_lm import RelationalMontyAgent, _unit
from monty_lang.learning.sleep import DreamLink, SleepConsolidator
from monty_lang.llm_bridge.client import LLMBridge
from monty_lang.pipelines.interactive_tutor import InteractiveTutorLoop
from monty_lang.pipelines.motor_math_agent import (
    MotorMathAgent,
    build_training_problems,
)

logger = logging.getLogger(__name__)

EXPANSION_DOMAINS: list[tuple[str, str]] = [
    ("classical_mechanics", "Classical mechanics, linkages, bearings, gyroscopes, dampers, clutches, cams, springs, and flywheels"),
    ("fluids_thermo", "Fluid dynamics, heat exchangers, compressors, nozzles, turbines, valves, buoyancy, and heat engines"),
    ("electromagnetism", "Electrical components, transformers, relays, solenoids, capacitors, inductors, Hall sensors, and antennas"),
    ("materials_metallurgy", "Materials science, alloys, annealing, fatigue, composites, polymers, ceramics, and phase transitions"),
    ("structural_civil", "Structural and civil engineering, trusses, arches, cantilevers, retaining walls, pilings, and tuned mass dampers"),
    ("aerospace_auto", "Automotive and aerospace systems, turbochargers, differentials, airfoils, flaps, reaction wheels, and ABS"),
    ("computer_arch", "Computer hardware, branch predictors, TLBs, DMA controllers, ring buffers, pipelining, and cache coherence"),
    ("algorithms_net", "Distributed systems and algorithms, consistent hashing, Raft consensus, Merkle trees, B-trees, and backpressure"),
    ("cell_biology", "Cell biology and physiology, mitochondria, ribosomes, ion channels, synapses, antibodies, and homeostasis"),
    ("neuroscience", "Neuroscience mechanisms, long-term potentiation, grid cells, predictive coding, myelination, and lateral inhibition"),
    ("ecology_env", "Ecology and earth systems, keystone species, eutrophication, nitrogen fixation, coral symbiosis, and watersheds"),
    ("chemistry", "Chemistry concepts, catalysts, buffers, osmosis, electrolysis, titration, polymers, and exothermic reactions"),
    ("astronomy", "Astronomy and space physics, Lagrange points, tidal locking, accretion disks, solar wind, and gravitational lensing"),
    ("economics_ops", "Economics and operations, arbitrage, moral hazard, comparative advantage, queuing theory, and inventory buffers"),
    ("law_governance", "Governance and institutional mechanisms, checks and balances, escrow, quorum rules, judicial review, and antitrust"),
    ("optics_acoustics", "Optics, acoustics, and instrumentation, interferometers, diffraction gratings, piezoelectric transducers, and lidar"),
]

# 24 additional completely invented "Truth-Serum" concepts (combined with the 8
# novel concepts in CONCEPT_BANK_64 = 32 invented concepts no LLM knows!)
EXTRA_NOVEL_TRUTH_SERUM: list[dict[str, Any]] = [
    {
        "name": "vortel_ring",
        "family": "novel",
        "define": "A hollow ceramic collar mounted around glacial drill pipes that harvests vibration into warm brine.",
        "cause": "Triggered when sub-zero ice chatter vibrates its piezoelectric ribs above 40 hertz.",
        "effect": "Keeps borehole meltwater liquid so deep ice-core augers never seize mid-shaft.",
        "parts": "Hollow ceramic collar, piezoelectric ribs, and internal brine-heating grooves.",
    },
    {
        "name": "calyx_gate",
        "family": "novel",
        "define": "A three-petal titanium flood shutter used in tidal kelp farms to block storm surges.",
        "cause": "Closes automatically when incoming wave pressure flips its counterweighted salt-ballast hinge.",
        "effect": "Protects delicate juvenile kelp lines from tearing loose during winter squalls.",
        "parts": "Three titanium petals, counterweighted salt-ballast hinge, and perimeter frame.",
    },
    {
        "name": "marrow_lens",
        "family": "novel",
        "define": "A layered amber-oil optical prism installed in subterranean greenhouses to split low-angle sunlight.",
        "cause": "Driven by thermal density shifts inside the oil when surface skylights warm at noon.",
        "effect": "Redirects red wavelengths down fiber shafts to lower mushroom and moss beds.",
        "parts": "Layered amber-oil prism cells, thermal expansion float, and red-band optical fibers.",
    },
    {
        "name": "brine_loom",
        "family": "novel",
        "define": "A vertical woven basalt-fiber curtain erected on desert coasts to condense fog into drinking water.",
        "cause": "Activated by cool onshore marine mist brushing across cold salt-crystallized fiber knots.",
        "effect": "Channels mineral-free droplets down interior capillary grooves into buried cisterns.",
        "parts": "Woven basalt-fiber mesh, salt-crystallized condensation knots, and capillary cistern channels.",
    },
    {
        "name": "tarn_whistle",
        "family": "novel",
        "define": "A brass acoustic buoy anchored in mountain reservoirs that hums a warning tone before ice breakup.",
        "cause": "Excited when shifting lake ice plates compress its submerged air bellows.",
        "effect": "Alerts downstream valley villages hours before spring ice dams fracture and flood.",
        "parts": "Brass acoustic horn, submerged air bellows, and ice-pressure bumper collar.",
    },
    {
        "name": "silt_anchor",
        "family": "novel",
        "define": "An umbrella-shaped hinged fluke designed to grip soft river mud without dragging.",
        "cause": "Expands outward whenever downstream current pulls its central tension rod upward.",
        "effect": "Holds floating research barges steady in shifting delta silt beds.",
        "parts": "Hinged umbrella flukes, central tension rod, and silt-release pull ring.",
    },
    {
        "name": "glint_ledger",
        "family": "novel",
        "define": "A perforated mica-disc tally device used by island fishing cooperatives to record catch quotas.",
        "cause": "Punched whenever a boat unloads crates at the communal dock scale.",
        "effect": "Allows any member to hold two discs up to sunlight and verify remaining seasonal quota instantly.",
        "parts": "Perforated translucent mica discs, brass alignment spindle, and hand-punch die.",
    },
    {
        "name": "kestrel_vane",
        "family": "novel",
        "define": "A feather-ribbed carbon rudder attached to rooftop micro-turbines to shed sudden gust loads.",
        "cause": "Flexes sideways when turbulent wind shear exceeds safe blade-tip velocity.",
        "effect": "Twists the rotor out of dangerous crosswinds so small bearings survive gale storms.",
        "parts": "Feather-ribbed carbon rudder, torsion return hinge, and yaw-damping tail boom.",
    },
    {
        "name": "plume_sieve",
        "family": "novel",
        "define": "A spiral copper chimney baffle fitted above wood-fired pottery kilns to trap hot ash sparks.",
        "cause": "Spins rising exhaust gases along cooled helical fins via natural stack draft.",
        "effect": "Drops glowing embers into a sand catch tray while letting clean warm smoke escape.",
        "parts": "Spiral copper chimney fins, cylindrical outer sleeve, and removable sand catch tray.",
    },
    {
        "name": "cinder_spring",
        "family": "novel",
        "define": "A stacked volcanic-glass leaf suspension used on geothermal pipeline supports.",
        "cause": "Compresses smoothly when superheated steam pipes expand lengthwise by several centimeters.",
        "effect": "Absorbs thermal creep without corroding in acidic sulfur vapor.",
        "parts": "Stacked volcanic-glass leaf plates, ceramic wear pads, and bolted saddle clamp.",
    },
    {
        "name": "nacre_seal",
        "family": "novel",
        "define": "A layered abalone-inspired ceramic gasket seated inside deep-sea cable junction boxes.",
        "cause": "Locks tighter as abyssal hydrostatic water pressure presses its overlapping platelets inward.",
        "effect": "Prevents hairline salt leaks around fiber-optic repeaters four kilometers underwater.",
        "parts": "Overlapping ceramic platelets, compliant polymer binder, and tapered titanium housing seat.",
    },
    {
        "name": "spindle_chime",
        "family": "novel",
        "define": "A weighted bronze metronome hung in weaving workshops to pace shuttle throws across wide looms.",
        "cause": "Rebounds off waxed cedar stops driven by the weaver's foot treadle return stroke.",
        "effect": "Keeps weft thread tension uniform across multi-meter wool tapestries.",
        "parts": "Weighted bronze arm, waxed cedar stops, and treadle-linked return cord.",
    },
    {
        "name": "fen_bellows",
        "family": "novel",
        "define": "A floating peat-bog aeration bladder powered purely by daily temperature swings.",
        "cause": "Expands in afternoon sun and contracts at night, pumping air through submerged reed tubes.",
        "effect": "Oxygenates stagnant wetland ponds to prevent summer fish kills.",
        "parts": "Black solar-absorbing bladder, one-way reed check valves, and submerged diffuser tubes.",
    },
    {
        "name": "quell_collar",
        "family": "novel",
        "define": "A sand-filled braided sleeve wrapped around steel bridge stay cables to suppress rain-wind vibration.",
        "cause": "Shifts loose quartz grains out of phase whenever wind-driven cable galloping begins.",
        "effect": "Dissipates oscillatory energy as microscopic friction before fatigue cracks form at anchorages.",
        "parts": "Braided synthetic jacket, loose quartz sand chambers, and clamped cable end-collars.",
    },
    {
        "name": "lumen_jar",
        "family": "novel",
        "define": "A sealed borosilicate flask culturing bioluminescent marine dinoflagellates as emergency cave markers.",
        "cause": "Flashes bright blue-green whenever a passing hiker's footsteps jar its spring-mounted shelf.",
        "effect": "Illuminates flooded limestone evacuation turns without spark risk in methane pockets.",
        "parts": "Borosilicate culture flask, marine dinoflagellate broth, and spring-mounted shock shelf.",
    },
    {
        "name": "gale_latch",
        "family": "novel",
        "define": "A magnetic-eddy barn-door catch that lets doors swing softly by hand yet resists sudden slamming.",
        "cause": "Induces opposing eddy currents in a copper fin whenever door angular velocity spikes.",
        "effect": "Stops storm gusts from ripping heavy timber doors off hinges while allowing gentle everyday opening.",
        "parts": "Copper braking fin, opposing neodymium magnet jaws, and soft-close rubber bumper.",
    },
    {
        "name": "tallow_float",
        "family": "novel",
        "define": "A wax-ballasted brass dipper placed in alpine cheese vats to signal exact curd-cutting temperature.",
        "cause": "Rises abruptly to the milk surface when its beeswax core melts at 38 degrees Celsius.",
        "effect": "Gives cheesemakers a hands-free visual cue across noisy copper kettles.",
        "parts": "Sealed brass cylinder, beeswax thermal ballast core, and bright enameled indicator stem.",
    },
    {
        "name": "shale_mirror",
        "family": "novel",
        "define": "A dark polished slate acoustic reflector built behind outdoor amphitheater benches.",
        "cause": "Focuses low-frequency cello and vocal waves arriving from the wooden stage apron.",
        "effect": "Boosts speech clarity in rear seating rows without loudspeakers or electrical amplification.",
        "parts": "Parabolic dark slate panels, timber backing ribs, and wind-baffle side wings.",
    },
    {
        "name": "drift_ratchet",
        "family": "novel",
        "define": "A one-way floating paddle wheel moored in slow canals to reel silt-dredging scoops upstream.",
        "cause": "Turns slowly under steady canal current while its pawl locks against backwash from passing barges.",
        "effect": "Clears navigation channels continuously using zero diesel fuel.",
        "parts": "Floating paddle drum, bronze pawl ratchet, and braided steel dredge-scoop reel.",
    },
    {
        "name": "amber_fuse",
        "family": "novel",
        "define": "A rosin-encased bamboo tension pin linking sailboat rigging stays to deck chainplates.",
        "cause": "Snaps cleanly at a calibrated load before a sudden knockdown can buckle the aluminum mast.",
        "effect": "Sacrifices a cheap replaceable pin to save an entire spar during violent squalls.",
        "parts": "Rosin-encased bamboo core, notched shear waist, and stainless clevis end-caps.",
    },
    {
        "name": "frost_louvre",
        "family": "novel",
        "define": "A bimetallic pine-cone-inspired orchard vent shutter that opens only above freezing.",
        "cause": "Curls its brass-and-invar slats apart as morning air warms past 2 degrees Celsius.",
        "effect": "Traps warm ground radiation inside citrus cold frames through freezing clear nights.",
        "parts": "Bonded brass-and-invar slats, pine-cone pivot frame, and felt draft-seal edges.",
    },
    {
        "name": "ochre_badge",
        "family": "novel",
        "define": "A clay-coated mineral tile pinned to underground tunnel ribs that turns deep violet near ammonia leaks.",
        "cause": "Reacts chemically when alkaline vapor binds to copper-doped clay pores.",
        "effect": "Gives mine inspectors an immediate, unpowered wall-mounted gas alarm.",
        "parts": "Porous copper-doped clay tile, protective wire cage, and reference color strip.",
    },
    {
        "name": "reed_governor",
        "family": "novel",
        "define": "A fluttering cane tongue fitted inside gravity-fed irrigation pipes to hold downstream flow constant.",
        "cause": "Bends farther across the orifice whenever upstream reservoir head pressure rises.",
        "effect": "Delivers equal trickle rates to hillside terraces regardless of tank fill level.",
        "parts": "Flexible cane tongue, tapered bronze orifice nozzle, and threaded pipe union.",
    },
    {
        "name": "basalt_pendulum",
        "family": "novel",
        "define": "A suspended volcanic stone cylinder hanging inside lighthouse masonry towers to damp hurricane sway.",
        "cause": "Swings slightly out of phase with tower flexure during strong coastal gusts.",
        "effect": "Reduces top-lantern oscillation amplitude by half so Fresnel lenses stay aligned.",
        "parts": "Carved basalt cylinder, braided steel suspension cables, and friction-ring floor bumper.",
    },
]


@dataclass
class BrainBuildReport:
    output_path: str
    total_concepts: int
    novel_concepts: int
    sympy_laws: int
    domains_count: int
    embedding_dim: int
    subspace_dim: int
    num_lms: int
    nrem_roles_centered: int
    nrem_sibling_planes: int
    dream_links_count: int
    sample_eval_acc_4step: float
    sample_eval_margin_4step: float
    mean_eval_ms_per_concept: float
    build_seconds: float
    motor_solver_bundled: bool
    top_dream_links: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _slugify(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    return s[:40] if s else "concept"


def _parse_json_array(raw: str) -> list[dict[str, Any]]:
    text = raw.strip()
    if "```" in text:
        parts = text.split("```")
        for p in parts:
            p_clean = p.strip()
            if p_clean.startswith("json"):
                p_clean = p_clean[4:].strip()
            if p_clean.startswith("["):
                text = p_clean
                break
    start = text.find("[")
    end = text.rfind("]")
    if start == -1 or end == -1 or end <= start:
        return []
    try:
        parsed = json.loads(text[start : end + 1])
        return [x for x in parsed if isinstance(x, dict)]
    except json.JSONDecodeError:
        return []


def _generate_domain_batch(
    bridge: LLMBridge,
    family: str,
    domain_desc: str,
    count: int,
    existing_names: set[str],
) -> list[dict[str, Any]]:
    """Generate ``count`` distinct structured 4-role concepts for one domain."""
    if bridge.config.backend == "mock":
        items: list[dict[str, Any]] = []
        for idx in range(count):
            cid = f"{family}_concept_{idx:03d}"
            items.append(
                {
                    "name": cid,
                    "family": family,
                    "is_novel": False,
                    "define": f"{cid} is a distinct {family} mechanism operating within {domain_desc.split(',')[0]}.",
                    "parts": f"Composed of specialized {family} housing, sensor element, and calibrated coupling unit {idx}.",
                    "cause": f"Activated by a specific {family} input gradient unique to unit {idx}.",
                    "effect": f"Produces a measurable {family} state stabilization output for variant {idx}.",
                }
            )
        return items

    avoid = ", ".join(sorted(existing_names)[:25])
    prompt = (
        f"Generate exactly {count} distinct, concrete concepts from the domain '{family}' ({domain_desc}).\n"
        f"Avoid these already-used names: {avoid}.\n"
        "Return ONLY a valid JSON array of objects, each with keys:\n"
        '  "name": short lowercase_snake_case identifier (e.g. "flywheel_damper"),\n'
        '  "define": crisp 1-sentence definition (12-22 words),\n'
        '  "parts": crisp 1-sentence listing its key structural parts, components, or stages (10-20 words),\n'
        '  "cause": crisp 1-sentence triggering mechanism or physical/logical cause (12-22 words),\n'
        '  "effect": crisp 1-sentence observable outcome or function (12-22 words).\n'
        "Make every concept genuinely distinct, specific, and factually accurate. Output JSON array ONLY."
    )
    raw = bridge.generate_text(
        prompt=prompt,
        system_instruction="You are a precise scientific and engineering curriculum author outputting strict JSON.",
        temperature=0.45,
    )
    parsed = _parse_json_array(raw)
    valid: list[dict[str, Any]] = []
    for obj in parsed:
        name = _slugify(str(obj.get("name", "")))
        if not name or name in existing_names:
            continue
        if all(isinstance(obj.get(r), str) and len(obj[r].strip()) >= 8 for r in STRESS_ROLES):
            valid.append(
                {
                    "name": name,
                    "family": family,
                    "is_novel": False,
                    "define": obj["define"].strip(),
                    "parts": obj["parts"].strip(),
                    "cause": obj["cause"].strip(),
                    "effect": obj["effect"].strip(),
                }
            )
    return valid


def _discover_cross_domain_links(
    agent: RelationalMontyAgent,
    family_of: dict[str, str],
    *,
    top_k: int = 20,
) -> list[DreamLink]:
    """Vectorized cross-domain analogy discovery over directed edge_deltas (fast even at N=2,000!)."""
    edge_keys = [("define", "cause"), ("cause", "effect"), ("define", "effect")]
    lm0 = agent.lms[0]
    cids: list[str] = []
    fams: list[str] = []
    sigs: list[np.ndarray] = []

    for cid in agent.known_concepts:
        fam = family_of.get(cid)
        if not fam:
            continue
        g = lm0.ltm.get(cid)
        if g is None:
            continue
        parts = [g.edge_deltas[k] for k in edge_keys if k in g.edge_deltas]
        if len(parts) == len(edge_keys):
            cids.append(cid)
            fams.append(fam)
            sigs.append(_unit(np.concatenate(parts)))

    if len(cids) < 2:
        return []

    mat = np.vstack(sigs)  # (N, 3*d)
    sim_mat = mat @ mat.T  # Single BLAS call even for N=2000!
    n = len(cids)
    # Mask same-domain and lower triangle
    candidates: list[tuple[float, int, int]] = []
    for i in range(n):
        fi = fams[i]
        row = sim_mat[i]
        # Top-4 cross-domain candidates per concept keeps list O(N) instead of O(N^2)
        order = np.argsort(row)[::-1]
        picked = 0
        for j_np in order:
            j = int(j_np)
            if j <= i or fams[j] == fi:
                continue
            candidates.append((float(row[j]), i, j))
            picked += 1
            if picked >= 3:
                break

    candidates.sort(key=lambda t: t[0], reverse=True)
    links: list[DreamLink] = []
    for sim, i, j in candidates[:top_k]:
        links.append(
            DreamLink(
                concept_a=cids[i],
                family_a=fams[i],
                concept_b=cids[j],
                family_b=fams[j],
                structural_similarity=round(sim, 4),
            )
        )
    return links


def build_scaled_monty_brain(
    bridge: LLMBridge,
    *,
    target_count: int = 500,
    output_path: str | Path = Path("runs/brains/monty_500_brain.pkl"),
    curriculum_cache_path: str | Path | None = None,
    num_lms: int = 3,
    seed: int = 42,
    max_workers: int = 6,
    run_sleep: bool = True,
    bundle_motor_solver: bool = True,
) -> BrainBuildReport:
    """Build, consolidate, benchmark, and persist a scaled Monty Brain Bundle."""
    t0 = time.perf_counter()
    out_pkl = Path(output_path)
    out_pkl.parent.mkdir(parents=True, exist_ok=True)
    cache_json = (
        Path(curriculum_cache_path)
        if curriculum_cache_path is not None
        else out_pkl.with_suffix(".concepts.json")
    )

    # 1. Assemble seed concepts: 64 curated bank + 24 extra truth-serum novel concepts
    concepts: list[dict[str, Any]] = []
    seen_names: set[str] = set()

    for c in CONCEPT_BANK_64:
        seen_names.add(c.name)
        concepts.append(
            {
                "name": c.name,
                "family": c.family,
                "is_novel": c.family == "novel",
                "define": c.train["define"],
                "parts": c.train["parts"],
                "cause": c.train["cause"],
                "effect": c.train["effect"],
                "eval": dict(c.eval),
            }
        )

    for item in EXTRA_NOVEL_TRUTH_SERUM:
        if item["name"] not in seen_names:
            seen_names.add(item["name"])
            concepts.append({**item, "is_novel": True})

    # Load cached generated concepts if already built at this path
    if cache_json.exists():
        try:
            cached = json.loads(cache_json.read_text(encoding="utf-8"))
            for item in cached:
                nm = _slugify(str(item.get("name", "")))
                if nm and nm not in seen_names:
                    seen_names.add(nm)
                    concepts.append(item)
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
            logger.warning("Ignoring unreadable curriculum cache %s: %s", cache_json, exc)

    # 2. Expand to target_count across 16 technical/scientific domains in parallel!
    # Reserve 6 slots for SymPy mechanical/math laws
    needed = max(0, target_count - len(concepts) - len(MECHANICAL_MATH_LAWS))
    if needed > 0:
        per_dom = max(4, (needed + len(EXPANSION_DOMAINS) - 1) // len(EXPANSION_DOMAINS) + 2)
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [
                pool.submit(
                    _generate_domain_batch,
                    bridge,
                    fam,
                    desc,
                    per_dom,
                    set(seen_names),
                )
                for fam, desc in EXPANSION_DOMAINS
            ]
            for fut in as_completed(futs):
                try:
                    batch = fut.result()
                except (RuntimeError, ValueError, OSError) as exc:
                    logger.warning("Domain curriculum batch skipped: %s", exc)
                    continue
                for item in batch:
                    if len(concepts) + len(MECHANICAL_MATH_LAWS) >= target_count:
                        break
                    nm = item["name"]
                    if nm not in seen_names:
                        seen_names.add(nm)
                        concepts.append(item)

        # Save generated curriculum JSON for full inspectability & reproducibility
        cache_json.write_text(json.dumps(concepts, indent=2), encoding="utf-8")

    # 3. Train 6 exact SymPy mechanical/math laws via InteractiveTutorLoop + REM!
    tutor = InteractiveTutorLoop(bridge, num_lms=num_lms, seed=seed)
    tutor.run(checkpoint_dir=None)
    agent = tutor.agent
    subspace_dim = agent.lms[0].subspace_dim

    # 4. Batch-embed all concept texts cleanly (64 per call -> fast!)
    all_texts: list[str] = []
    for item in concepts:
        for role in STRESS_ROLES:
            all_texts.append(item[role])
    vec_map: dict[str, np.ndarray] = {}
    unique_texts = list(dict.fromkeys(all_texts))
    batch_size = 64
    for i in range(0, len(unique_texts), batch_size):
        chunk = unique_texts[i : i + batch_size]
        vecs = bridge.embed(chunk)
        for t, v in zip(chunk, vecs, strict=True):
            vec_map[t] = v

    # 5. Ingest every concept 1-shot into Monty's LTM + build inspectable concept_cards
    concept_cards: dict[str, dict[str, Any]] = {}
    for law_id, law in MECHANICAL_MATH_LAWS.items():
        concept_cards[law_id] = {
            "family": f"sympy_{law.domain}",
            "is_novel": False,
            "equation": law.equation_str,
            "facts": {
                "define": law.initial_define,
                "perturbation:scale_up": law.true_perturbation,
                "boundary": law.true_boundary,
            },
        }

    for item in concepts:
        nm = item["name"]
        agent.start_episode(mode="train", target_name=nm)
        for role in STRESS_ROLES:
            agent.step_text(role, item[role], embedding=vec_map[item[role]])
        agent.end_episode()
        concept_cards[nm] = {
            "family": item["family"],
            "is_novel": bool(item.get("is_novel", False)),
            "facts": {r: item[r] for r in STRESS_ROLES},
        }

    # 6. Offline NREM + REM Sleep Consolidation
    n_centered = 0
    n_planes = 0
    if run_sleep:
        consolidator = SleepConsolidator()
        n_centered, n_planes = consolidator.run_nrem(
            agent, top_k_siblings=2, min_collision_sim=0.30
        )
        # Action-conditioned REM stabilization for the 6 SymPy laws
        consolidator.run_rem_dreaming(agent, bridge)

    family_of = {cid: meta["family"] for cid, meta in concept_cards.items()}
    dream_links = _discover_cross_domain_links(agent, family_of, top_k=24)

    # 7. Bundle a pre-trained SymPy Motor Solver LTM right inside the brain file!
    motor_payload: dict[str, Any] | None = None
    if bundle_motor_solver:
        motor = MotorMathAgent(bridge, num_lms=num_lms, seed=seed)
        train_probs = build_training_problems()
        for _epoch in range(2):
            for prob in train_probs:
                motor.learn_from_episode(prob)
        SleepConsolidator().run_nrem(motor.agent, top_k_siblings=3, min_collision_sim=0.10)
        motor_payload = {
            "ltms": [lm.ltm for lm in motor.agent.lms],
            "role_mean_biases": [lm.role_mean_bias for lm in motor.agent.lms],
            "sibling_planes": [lm.sibling_planes for lm in motor.agent.lms],
            "subspace_dim": motor.subspace_dim,
            "num_lms": num_lms,
            "seed": seed,
        }

    # 8. Quick held-out recall + BLAS latency benchmark on the 64-concept bank eval clues
    eval_entries = [c for c in CONCEPT_BANK_64 if c.name in concept_cards]
    eval_texts = [c.eval[r] for c in eval_entries for r in STRESS_ROLES]
    eval_vecs: dict[str, np.ndarray] = {}
    for i in range(0, len(eval_texts), batch_size):
        chunk = eval_texts[i : i + batch_size]
        vecs = bridge.embed(chunk)
        for t, v in zip(chunk, vecs, strict=True):
            eval_vecs[t] = v

    hits = []
    margins = []
    t_eval_start = time.perf_counter()
    for c in eval_entries:
        agent.start_episode(mode="eval")
        snap = None
        for role in STRESS_ROLES:
            snap = agent.step_text(role, c.eval[role], embedding=eval_vecs[c.eval[role]])
        assert snap is not None
        hits.append(1.0 if snap.top_concept == c.name else 0.0)
        margins.append(snap.margin)
    eval_ms = ((time.perf_counter() - t_eval_start) * 1000.0) / max(len(eval_entries), 1)

    # 9. Persist Unified Brain Bundle (.pkl — 100% backward-compatible with RelationalMontyAgent.load!)
    payload: dict[str, Any] = {
        "ltms": [lm.ltm for lm in agent.lms],
        "role_mean_biases": [lm.role_mean_bias for lm in agent.lms],
        "sibling_planes": [lm.sibling_planes for lm in agent.lms],
        "meta": {
            "embedding_dim": bridge.config.embedding_dim,
            "subspace_dim": subspace_dim,
            "num_lms": num_lms,
            "seed": seed,
            "embedding_model": bridge.config.embedding_model,
            "backend": bridge.config.backend,
        },
        "concept_cards": concept_cards,
        "dream_links": [asdict(d) for d in dream_links],
        "motor_solver": motor_payload,
    }
    with out_pkl.open("wb") as f:
        pickle.dump(payload, f)

    novel_count = sum(1 for m in concept_cards.values() if m.get("is_novel"))
    domains = {m["family"] for m in concept_cards.values()}
    elapsed = time.perf_counter() - t0

    return BrainBuildReport(
        output_path=str(out_pkl),
        total_concepts=len(agent.known_concepts),
        novel_concepts=novel_count,
        sympy_laws=len(MECHANICAL_MATH_LAWS),
        domains_count=len(domains),
        embedding_dim=bridge.config.embedding_dim,
        subspace_dim=subspace_dim,
        num_lms=num_lms,
        nrem_roles_centered=n_centered,
        nrem_sibling_planes=n_planes,
        dream_links_count=len(dream_links),
        sample_eval_acc_4step=round(float(np.mean(hits)), 4),
        sample_eval_margin_4step=round(float(np.mean(margins)), 3),
        mean_eval_ms_per_concept=round(eval_ms, 2),
        build_seconds=round(elapsed, 2),
        motor_solver_bundled=motor_payload is not None,
        top_dream_links=[asdict(d) for d in dream_links[:8]],
    )
