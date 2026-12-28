"""Stage 4 Falsifiable 0-LLM Proof & Ablation Suite (Astra Section 8.7 & 9.5).

Proves that native mmap Object-Centric Reference Frames provide real, falsifiable
predictive gains over Stage 2 typed-graph traversal using the exact same underlying
observations and 0 LLM calls:
  - >= 20% relative reduction in held-out negative log-likelihood (NLL) vs Stage 2
  - >= 15 percentage-point improvement in masked-feature Recall@5 vs Stage 2
  - Measurable degradation when pose identities are shuffled
  - Measurable degradation when frame-local cross-pose dependencies are removed
  - Frame-relative pose merging: merges HANDLE & GRIPPING_COMPONENT in CUP while
    keeping them separate in MACHINE
  - Generalization to unseen object instances and unseen combinations of familiar parts
  - Real-world Simple Wikipedia Stage 2 read-only frame induction check
  - CPU latency & mmap footprint benchmarks against Astra Section 9.5 budgets
"""

from __future__ import annotations

import math
import random
import tempfile
import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from monty_lang.learning.object_frame_inducer import (
    ObjectExemplar,
    ObjectFrameInducer,
    PathObservation,
    TransitionObservation,
)
from monty_lang.storage.cortical_store import CorticalStore
from monty_lang.storage.object_frames import ObjectFrameStore
from monty_lang.storage.typed_synapses import (
    TypedEdge,
    TypedSynapseBase,
    TypedSynapseOverlay,
    TypedSynapses,
)

# ── Multi-family object schema generator (10 families, incomplete exemplars) ──

_OBJECT_FAMILIES: dict[str, dict[str, Any]] = {
    "cup": {
        "alias_path": ("ROOT/PART/HANDLE", "ROOT/PART/GRIPPING_COMPONENT", 0.50),
        "transitions": [
            ("ROOT", "PART", "ROOT/PART/HANDLE"),
            ("ROOT", "PART", "ROOT/PART/BODY"),
            ("ROOT", "PART", "ROOT/PART/RIM"),
            ("ROOT", "PART", "ROOT/PART/BASE"),
            ("ROOT/PART/HANDLE", "ATTACHED_TO", "ROOT/PART/BODY"),
            ("ROOT/PART/HANDLE", "FUNCTION", "ROOT/FUNCTION/GRIP"),
            ("ROOT/PART/BODY", "REGION", "ROOT/REGION/EXTERIOR"),
            ("ROOT/PART/BODY", "REGION", "ROOT/REGION/INTERIOR"),
            ("ROOT/PART/RIM", "ATTACHED_TO", "ROOT/PART/BODY"),
            ("ROOT/PART/BASE", "ATTACHED_TO", "ROOT/PART/BODY"),
            ("ROOT", "ATTRIBUTE", "ROOT/ATTRIBUTE/MATERIAL"),
            ("ROOT", "FUNCTION", "ROOT/FUNCTION/USE"),
        ],
        "subtypes": [
            (
                0.35,
                {
                    "ROOT/ATTRIBUTE/MATERIAL": ["ceramic", "porcelain"],
                    "ROOT/PART/HANDLE": ["curved_loop", "ear_loop"],
                    "ROOT/PART/BODY": ["thick_cylinder", "tapered_mug"],
                    "ROOT/PART/RIM": ["glazed_lip", "rolled_ceramic_lip"],
                    "ROOT/PART/BASE": ["flat_footring", "glazed_base"],
                    "ROOT/REGION/EXTERIOR": ["matte_glaze", "printed_logo"],
                    "ROOT/REGION/INTERIOR": ["white_glaze", "glossy_cavity"],
                    "ROOT/FUNCTION/GRIP": ["finger_loop_grip", "two_finger_grip"],
                    "ROOT/FUNCTION/USE": ["hot_coffee_drinking", "tea_drinking"],
                },
            ),
            (
                0.25,
                {
                    "ROOT/ATTRIBUTE/MATERIAL": ["paper", "cardboard"],
                    "ROOT/PART/HANDLE": ["handle_absent"],
                    "ROOT/PART/BODY": ["conical_paper_wall", "ribbed_sleeve_wall"],
                    "ROOT/PART/RIM": ["rolled_paper_rim"],
                    "ROOT/PART/BASE": ["crimped_paper_bottom"],
                    "ROOT/REGION/EXTERIOR": ["printed_brand_logo", "kraft_sleeve"],
                    "ROOT/REGION/INTERIOR": ["waxed_lining", "pe_lined_cavity"],
                    "ROOT/FUNCTION/GRIP": ["sleeve_pinch_grip"],
                    "ROOT/FUNCTION/USE": ["takeaway_drinking", "disposable_serving"],
                },
            ),
            (
                0.20,
                {
                    "ROOT/ATTRIBUTE/MATERIAL": ["glass", "borosilicate"],
                    "ROOT/PART/HANDLE": ["handle_absent", "thin_glass_loop"],
                    "ROOT/PART/BODY": ["clear_cylinder", "faceted_glass_wall"],
                    "ROOT/PART/RIM": ["polished_glass_lip"],
                    "ROOT/PART/BASE": ["heavy_glass_punt"],
                    "ROOT/REGION/EXTERIOR": ["transparent_smooth", "etched_mark"],
                    "ROOT/REGION/INTERIOR": ["transparent_cavity"],
                    "ROOT/FUNCTION/GRIP": ["palm_wrap_grip"],
                    "ROOT/FUNCTION/USE": ["cold_water_drinking", "juice_serving"],
                },
            ),
            (
                0.20,
                {
                    "ROOT/ATTRIBUTE/MATERIAL": ["stainless_steel", "insulated_metal"],
                    "ROOT/PART/HANDLE": ["d_ring_handle", "handle_absent"],
                    "ROOT/PART/BODY": ["double_wall_vacuum", "brushed_steel_body"],
                    "ROOT/PART/RIM": ["threaded_lid_rim"],
                    "ROOT/PART/BASE": ["rubberized_non_slip_base"],
                    "ROOT/REGION/EXTERIOR": ["powder_coated_shell", "laser_etched_logo"],
                    "ROOT/REGION/INTERIOR": ["brushed_steel_cavity"],
                    "ROOT/FUNCTION/GRIP": ["textured_sleeve_grip", "d_ring_grip"],
                    "ROOT/FUNCTION/USE": ["commute_thermal_retention", "camping_drinking"],
                },
            ),
        ],
    },
    "machine": {
        "transitions": [
            ("ROOT", "PART", "ROOT/PART/HANDLE"),
            ("ROOT", "PART", "ROOT/PART/GRIPPING_COMPONENT"),
            ("ROOT", "PART", "ROOT/PART/CASING"),
            ("ROOT", "PART", "ROOT/PART/SPINDLE"),
            ("ROOT", "PART", "ROOT/PART/MOTOR"),
            ("ROOT/PART/HANDLE", "ATTACHED_TO", "ROOT/PART/CASING"),
            ("ROOT/PART/GRIPPING_COMPONENT", "ATTACHED_TO", "ROOT/PART/SPINDLE"),
            ("ROOT/PART/SPINDLE", "DRIVEN_BY", "ROOT/PART/MOTOR"),
            ("ROOT", "ATTRIBUTE", "ROOT/ATTRIBUTE/POWER"),
            ("ROOT", "REGION", "ROOT/REGION/CONTROL_PANEL"),
        ],
        "subtypes": [
            (
                0.50,
                {
                    "ROOT/ATTRIBUTE/POWER": ["three_phase_ac", "industrial_400v"],
                    "ROOT/PART/HANDLE": ["knurled_steel_bar", "rubber_carry_handle"],
                    "ROOT/PART/GRIPPING_COMPONENT": ["three_jaw_chuck", "hydraulic_collet"],
                    "ROOT/PART/CASING": ["cast_iron_housing", "welded_steel_frame"],
                    "ROOT/PART/SPINDLE": ["hardened_taper_spindle"],
                    "ROOT/PART/MOTOR": ["induction_motor", "servo_drive_motor"],
                    "ROOT/REGION/CONTROL_PANEL": ["cnc_keypad_screen", "emergency_stop_console"],
                },
            ),
            (
                0.50,
                {
                    "ROOT/ATTRIBUTE/POWER": ["cordless_battery", "single_phase_230v"],
                    "ROOT/PART/HANDLE": ["ergonomic_rubber_grip", "molded_pistol_handle"],
                    "ROOT/PART/GRIPPING_COMPONENT": ["keyless_drill_chuck", "hex_bit_clamp"],
                    "ROOT/PART/CASING": ["nylon_composite_shell", "diecast_aluminum_shell"],
                    "ROOT/PART/SPINDLE": ["planetary_gear_shaft"],
                    "ROOT/PART/MOTOR": ["brushless_dc_motor", "universal_brushed_motor"],
                    "ROOT/REGION/CONTROL_PANEL": ["variable_speed_trigger", "torque_clutch_ring"],
                },
            ),
        ],
    },
    "door": {
        "transitions": [
            ("ROOT", "PART", "ROOT/PART/LEAF"),
            ("ROOT", "PART", "ROOT/PART/HINGE"),
            ("ROOT", "PART", "ROOT/PART/LATCH"),
            ("ROOT", "PART", "ROOT/PART/FRAME"),
            ("ROOT/PART/HINGE", "ATTACHED_TO", "ROOT/PART/FRAME"),
            ("ROOT/PART/LATCH", "MOUNTED_ON", "ROOT/PART/LEAF"),
            ("ROOT", "ATTRIBUTE", "ROOT/ATTRIBUTE/MATERIAL"),
            ("ROOT", "REGION", "ROOT/REGION/EXTERIOR"),
        ],
        "subtypes": [
            (
                0.50,
                {
                    "ROOT/ATTRIBUTE/MATERIAL": ["solid_oak", "pine_wood"],
                    "ROOT/PART/LEAF": ["paneled_wood_slab", "flush_veneer_slab"],
                    "ROOT/PART/HINGE": ["brass_butt_hinge", "mortise_hinge"],
                    "ROOT/PART/LATCH": ["brass_lever_latch", "mortise_deadbolt"],
                    "ROOT/PART/FRAME": ["timber_jamb_frame"],
                    "ROOT/REGION/EXTERIOR": ["stained_wood_grain", "painted_molding"],
                },
            ),
            (
                0.50,
                {
                    "ROOT/ATTRIBUTE/MATERIAL": ["tempered_glass", "anodized_aluminum"],
                    "ROOT/PART/LEAF": ["glass_storefront_panel", "aluminum_stile_leaf"],
                    "ROOT/PART/HINGE": ["hydraulic_floor_pivot", "continuous_geared_hinge"],
                    "ROOT/PART/LATCH": ["panic_push_bar", "magnetic_access_lock"],
                    "ROOT/PART/FRAME": ["extruded_aluminum_frame"],
                    "ROOT/REGION/EXTERIOR": ["clear_safety_glazing", "frosted_decal_strip"],
                },
            ),
        ],
    },
    "bicycle": {
        "transitions": [
            ("ROOT", "PART", "ROOT/PART/FRAME"),
            ("ROOT", "PART", "ROOT/PART/HANDLEBAR"),
            ("ROOT", "PART", "ROOT/PART/WHEEL"),
            ("ROOT", "PART", "ROOT/PART/DRIVETRAIN"),
            ("ROOT/PART/HANDLEBAR", "ATTACHED_TO", "ROOT/PART/FRAME"),
            ("ROOT/PART/WHEEL", "MOUNTED_ON", "ROOT/PART/FRAME"),
            ("ROOT", "ATTRIBUTE", "ROOT/ATTRIBUTE/FRAME_MATERIAL"),
            ("ROOT", "FUNCTION", "ROOT/FUNCTION/TERRAIN"),
        ],
        "subtypes": [
            (
                0.50,
                {
                    "ROOT/ATTRIBUTE/FRAME_MATERIAL": ["carbon_fiber", "aero_carbon"],
                    "ROOT/PART/FRAME": ["aero_diamond_frame", "lightweight_road_frame"],
                    "ROOT/PART/HANDLEBAR": ["wrapped_drop_bar", "integrated_aero_bar"],
                    "ROOT/PART/WHEEL": ["narrow_slick_700c", "deep_section_carbon_wheel"],
                    "ROOT/PART/DRIVETRAIN": ["compact_2x12_derailleur", "electronic_road_groupset"],
                    "ROOT/FUNCTION/TERRAIN": ["paved_road_racing", "endurance_asphalt"],
                },
            ),
            (
                0.50,
                {
                    "ROOT/ATTRIBUTE/FRAME_MATERIAL": ["hydroformed_aluminum", "chromoly_steel"],
                    "ROOT/PART/FRAME": ["full_suspension_mtb_frame", "sloping_hardtail_frame"],
                    "ROOT/PART/HANDLEBAR": ["wide_riser_flat_bar", "swept_trail_bar"],
                    "ROOT/PART/WHEEL": ["knobby_29er_tubeless", "wide_trail_tire"],
                    "ROOT/PART/DRIVETRAIN": ["wide_range_1x12_clutch", "bashguard_trail_crank"],
                    "ROOT/FUNCTION/TERRAIN": ["singletrack_forest_trail", "rocky_downhill"],
                },
            ),
        ],
    },
    "book": {
        "transitions": [
            ("ROOT", "PART", "ROOT/PART/COVER"),
            ("ROOT", "PART", "ROOT/PART/SPINE"),
            ("ROOT", "PART", "ROOT/PART/PAGES"),
            ("ROOT/PART/COVER", "ATTACHED_TO", "ROOT/PART/SPINE"),
            ("ROOT/PART/PAGES", "BOUND_TO", "ROOT/PART/SPINE"),
            ("ROOT", "ATTRIBUTE", "ROOT/ATTRIBUTE/BINDING"),
            ("ROOT", "REGION", "ROOT/REGION/FRONT_COVER"),
        ],
        "subtypes": [
            (
                0.50,
                {
                    "ROOT/ATTRIBUTE/BINDING": ["smyth_sewn_hardcover", "cloth_casebound"],
                    "ROOT/PART/COVER": ["rigid_cloth_board", "dust_jacket_board"],
                    "ROOT/PART/SPINE": ["rounded_foil_spine", "ribbed_cloth_spine"],
                    "ROOT/PART/PAGES": ["acid_free_cream_signatures", "heavy_archival_sheets"],
                    "ROOT/REGION/FRONT_COVER": ["embossed_gold_title", "wrap_jacket_art"],
                },
            ),
            (
                0.50,
                {
                    "ROOT/ATTRIBUTE/BINDING": ["perfect_bound_paperback", "glued_softcover"],
                    "ROOT/PART/COVER": ["glossy_cardstock_wrap", "matte_soft_cover"],
                    "ROOT/PART/SPINE": ["flat_glued_spine", "creased_paper_spine"],
                    "ROOT/PART/PAGES": ["thin_newsprint_leaves", "trimmed_trade_paper"],
                    "ROOT/REGION/FRONT_COVER": ["mass_market_blurb", "barcode_price_badge"],
                },
            ),
        ],
    },
    "lamp": {
        "transitions": [
            ("ROOT", "PART", "ROOT/PART/SHADE"),
            ("ROOT", "PART", "ROOT/PART/BULB"),
            ("ROOT", "PART", "ROOT/PART/STAND"),
            ("ROOT", "PART", "ROOT/PART/SWITCH"),
            ("ROOT/PART/SHADE", "SURROUNDS", "ROOT/PART/BULB"),
            ("ROOT/PART/SWITCH", "MOUNTED_ON", "ROOT/PART/STAND"),
            ("ROOT", "ATTRIBUTE", "ROOT/ATTRIBUTE/LIGHT_SOURCE"),
        ],
        "subtypes": [
            (
                0.50,
                {
                    "ROOT/ATTRIBUTE/LIGHT_SOURCE": ["warm_led_strip", "adjustable_led_array"],
                    "ROOT/PART/SHADE": ["sleek_aluminum_bar_head", "minimalist_diffuser_lens"],
                    "ROOT/PART/BULB": ["integrated_smd_led", "color_temp_led_board"],
                    "ROOT/PART/STAND": ["articulated_cantilever_arm", "weighted_matte_desk_base"],
                    "ROOT/PART/SWITCH": ["capacitive_touch_dimmer", "usb_c_control_pad"],
                },
            ),
            (
                0.50,
                {
                    "ROOT/ATTRIBUTE/LIGHT_SOURCE": ["e27_filament_bulb", "warm_incandescent_globe"],
                    "ROOT/PART/SHADE": ["pleated_linen_drum", "tinted_glass_bell_shade"],
                    "ROOT/PART/BULB": ["screw_base_edison_bulb", "frosted_a19_bulb"],
                    "ROOT/PART/STAND": ["turned_brass_column", "ceramic_urn_base"],
                    "ROOT/PART/SWITCH": ["brass_pull_chain", "rotary_socket_knob"],
                },
            ),
        ],
    },
    "guitar": {
        "transitions": [
            ("ROOT", "PART", "ROOT/PART/BODY"),
            ("ROOT", "PART", "ROOT/PART/NECK"),
            ("ROOT", "PART", "ROOT/PART/STRINGS"),
            ("ROOT", "PART", "ROOT/PART/BRIDGE"),
            ("ROOT/PART/NECK", "ATTACHED_TO", "ROOT/PART/BODY"),
            ("ROOT/PART/STRINGS", "ANCHORED_AT", "ROOT/PART/BRIDGE"),
            ("ROOT", "ATTRIBUTE", "ROOT/ATTRIBUTE/ACOUSTICS"),
        ],
        "subtypes": [
            (
                0.50,
                {
                    "ROOT/ATTRIBUTE/ACOUSTICS": ["solid_body_electric", "magnetic_pickup_amplified"],
                    "ROOT/PART/BODY": ["contoured_alder_solidbody", "mahogany_carved_top"],
                    "ROOT/PART/NECK": ["bolt_on_maple_neck", "slim_c_fretboard_neck"],
                    "ROOT/PART/STRINGS": ["nickel_wound_electric_009", "steel_electric_010"],
                    "ROOT/PART/BRIDGE": ["synchronized_tremolo_bridge", "tune_o_matic_tailpiece"],
                },
            ),
            (
                0.50,
                {
                    "ROOT/ATTRIBUTE/ACOUSTICS": ["hollow_soundbox_acoustic", "resonant_spruce_chamber"],
                    "ROOT/PART/BODY": ["dreadnought_spruce_rosewood", "concert_hollow_soundbox"],
                    "ROOT/PART/NECK": ["dovetail_mahogany_neck", "wide_classical_neck"],
                    "ROOT/PART/STRINGS": ["phosphor_bronze_acoustic_012", "nylon_classical_strings"],
                    "ROOT/PART/BRIDGE": ["pinned_rosewood_bridge", "tie_block_wooden_bridge"],
                },
            ),
        ],
    },
    "chair": {
        "transitions": [
            ("ROOT", "PART", "ROOT/PART/SEAT"),
            ("ROOT", "PART", "ROOT/PART/BACKREST"),
            ("ROOT", "PART", "ROOT/PART/LEGS"),
            ("ROOT/PART/BACKREST", "ATTACHED_TO", "ROOT/PART/SEAT"),
            ("ROOT/PART/LEGS", "SUPPORTS", "ROOT/PART/SEAT"),
            ("ROOT", "ATTRIBUTE", "ROOT/ATTRIBUTE/CATEGORY"),
        ],
        "subtypes": [
            (
                0.50,
                {
                    "ROOT/ATTRIBUTE/CATEGORY": ["ergonomic_office_task", "swivel_desk_seating"],
                    "ROOT/PART/SEAT": ["contoured_foam_mesh_seat", "sliding_depth_cushion"],
                    "ROOT/PART/BACKREST": ["breathable_lumbar_mesh", "reclining_synchro_back"],
                    "ROOT/PART/LEGS": ["five_star_caster_base", "pneumatic_gas_lift_pedestal"],
                },
            ),
            (
                0.50,
                {
                    "ROOT/ATTRIBUTE/CATEGORY": ["wooden_dining_chair", "cafe_bistro_seating"],
                    "ROOT/PART/SEAT": ["sculpted_beechwood_seat", "woven_paper_cord_seat"],
                    "ROOT/PART/BACKREST": ["steam_bent_spindle_back", "curved_slat_backrest"],
                    "ROOT/PART/LEGS": ["four_tapered_wood_legs", "turned_stretcher_legs"],
                },
            ),
        ],
    },
    "backpack": {
        "transitions": [
            ("ROOT", "PART", "ROOT/PART/MAIN_COMPARTMENT"),
            ("ROOT", "PART", "ROOT/PART/STRAPS"),
            ("ROOT", "PART", "ROOT/PART/CLOSURE"),
            ("ROOT/PART/STRAPS", "ATTACHED_TO", "ROOT/PART/MAIN_COMPARTMENT"),
            ("ROOT", "ATTRIBUTE", "ROOT/ATTRIBUTE/USE_CASE"),
        ],
        "subtypes": [
            (
                0.50,
                {
                    "ROOT/ATTRIBUTE/USE_CASE": ["multi_day_hiking", "alpine_trekking"],
                    "ROOT/PART/MAIN_COMPARTMENT": ["top_loading_ripstop_tube", "hydration_sleeve_pack"],
                    "ROOT/PART/STRAPS": ["padded_hipbelt_harness", "load_lifter_sternum_straps"],
                    "ROOT/PART/CLOSURE": ["drawcord_floating_lid", "compression_buckle_hood"],
                },
            ),
            (
                0.50,
                {
                    "ROOT/ATTRIBUTE/USE_CASE": ["urban_laptop_commute", "daily_office_carry"],
                    "ROOT/PART/MAIN_COMPARTMENT": ["padded_16in_laptop_sleeve", "clamshell_tech_organizer"],
                    "ROOT/PART/STRAPS": ["slim_contoured_shoulder_straps", "luggage_passthrough_band"],
                    "ROOT/PART/CLOSURE": ["water_resistant_ykk_zipper", "magnetic_rolltop_clasp"],
                },
            ),
        ],
    },
    "clock": {
        "transitions": [
            ("ROOT", "PART", "ROOT/PART/DIAL"),
            ("ROOT", "PART", "ROOT/PART/CASE"),
            ("ROOT", "PART", "ROOT/PART/MOVEMENT"),
            ("ROOT/PART/DIAL", "HOUSED_IN", "ROOT/PART/CASE"),
            ("ROOT/PART/MOVEMENT", "DRIVES", "ROOT/PART/DIAL"),
            ("ROOT", "ATTRIBUTE", "ROOT/ATTRIBUTE/DISPLAY_TYPE"),
        ],
        "subtypes": [
            (
                0.50,
                {
                    "ROOT/ATTRIBUTE/DISPLAY_TYPE": ["analog_sweeping_hands", "mechanical_pendulum"],
                    "ROOT/PART/DIAL": ["roman_numeral_enamel_face", "baton_index_analog_dial"],
                    "ROOT/PART/CASE": ["brushed_brass_bezel_case", "carved_walnut_wall_case"],
                    "ROOT/PART/MOVEMENT": ["quartz_sweep_gear_train", "spring_escapement_mechanism"],
                },
            ),
            (
                0.50,
                {
                    "ROOT/ATTRIBUTE/DISPLAY_TYPE": ["digital_led_readout", "radio_synced_lcd"],
                    "ROOT/PART/DIAL": ["seven_segment_red_led", "backlit_dot_matrix_lcd"],
                    "ROOT/PART/CASE": ["matte_abs_bedside_enclosure", "compact_plastic_shell"],
                    "ROOT/PART/MOVEMENT": ["crystal_oscillator_ic", "dcf77_radio_time_chip"],
                },
            ),
        ],
    },
}


def _sample_weighted(rng: random.Random, items: Sequence[tuple[float, Any]]) -> Any:
    r = rng.random() * sum(w for w, _ in items)
    acc = 0.0
    for w, val in items:
        acc += w
        if r <= acc:
            return val
    return items[-1][1]


def generate_object_corpus(
    *,
    train_per_family: int = 120,
    test_per_family: int = 40,
    unseen_combo_per_family: int = 15,
    observe_prob: float = 0.72,
    seed: int = 42,
) -> tuple[list[ObjectExemplar], list[ObjectExemplar], list[ObjectExemplar]]:
    """Generate strictly disjoint train, unseen-instance test, and unseen-combination
    object exemplars with incomplete observations and frame-relative aliases."""
    rng_train = random.Random(seed)
    rng_test = random.Random(seed + 10_000)
    rng_combo = random.Random(seed + 20_000)

    train_ex: list[ObjectExemplar] = []
    test_ex: list[ObjectExemplar] = []
    combo_ex: list[ObjectExemplar] = []

    def make_exemplar(
        rng: random.Random,
        ex_id: str,
        fc: str,
        spec: dict[str, Any],
        pose_features: dict[str, str],
        *,
        incomplete: bool,
    ) -> ObjectExemplar:
        alias_cfg = spec.get("alias_path")
        remap: dict[str, str] = {}
        if alias_cfg is not None:
            primary, alias, prob = alias_cfg
            if rng.random() < prob:
                remap[primary] = alias

        all_paths = list(pose_features.keys())
        if incomplete:
            kept_paths = {p for p in all_paths if rng.random() < observe_prob}
            if len(kept_paths) < 3:
                kept_paths = set(rng.sample(all_paths, min(3, len(all_paths))))
        else:
            kept_paths = set(all_paths)

        obs = tuple(
            PathObservation(path=remap.get(p, p), feature=pose_features[p])
            for p in sorted(kept_paths)
        )
        trs = []
        for src, act, dst in spec["transitions"]:
            if (src == "ROOT" or src in kept_paths) and (dst == "ROOT" or dst in kept_paths):
                trs.append(
                    TransitionObservation(
                        src_path=remap.get(src, src),
                        action=act,
                        dst_path=remap.get(dst, dst),
                    )
                )
        return ObjectExemplar(
            exemplar_id=ex_id,
            frame_concept=fc,
            observations=obs,
            transitions=tuple(trs),
        )

    for fc, spec in _OBJECT_FAMILIES.items():
        subtypes = spec["subtypes"]

        for i in range(train_per_family):
            st = _sample_weighted(rng_train, subtypes)
            pf = {p: rng_train.choice(choices) for p, choices in st.items()}
            train_ex.append(make_exemplar(rng_train, f"train_{fc}_{i}", fc, spec, pf, incomplete=True))

        for i in range(test_per_family):
            st = _sample_weighted(rng_test, subtypes)
            pf = {p: rng_test.choice(choices) for p, choices in st.items()}
            test_ex.append(make_exemplar(rng_test, f"test_{fc}_{i}", fc, spec, pf, incomplete=False))

        for i in range(unseen_combo_per_family):
            idx_a = rng_combo.randrange(len(subtypes))
            idx_b = (idx_a + 1) % len(subtypes)
            st_a = subtypes[idx_a][1]
            st_b = subtypes[idx_b][1]
            pf = {p: rng_combo.choice(choices) for p, choices in st_a.items()}
            swap_pose = rng_combo.choice(list(st_a.keys()))
            pf[swap_pose] = rng_combo.choice(st_b[swap_pose])
            combo_ex.append(make_exemplar(rng_combo, f"combo_{fc}_{i}", fc, spec, pf, incomplete=False))

    return train_ex, test_ex, combo_ex


# ── Stage 2 Typed-Graph Traversal Baseline (exact same training exemplars) ───


class _Stage2TypedGraphBaseline:
    """Stage 2 typed-graph traversal baseline built from the exact same training exemplars.

    Stores typed synapses (frame_concept, path_category_rel, feature) and
    (src_path, action, dst_path) inside a real Stage 2 TypedSynapses store.
    Has relation-typed connectivity, but no pose-conditioned reference frames
    or frame-local cross-pose conditional dependencies.
    """

    def __init__(self, exemplars: Sequence[ObjectExemplar], smoothing: float = 0.5) -> None:
        self.smoothing = smoothing
        self._node_to_id: dict[str, int] = {}
        self._id_to_node: list[str] = []
        self._rel_to_id: dict[str, int] = {}
        self._id_to_rel: list[str] = []

        overlay = TypedSynapseOverlay()
        self._frame_rel_counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
        self._trans_counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
        self.all_features: set[str] = set()

        def nid(name: str) -> int:
            idx = self._node_to_id.get(name)
            if idx is None:
                idx = len(self._id_to_node)
                self._id_to_node.append(name)
                self._node_to_id[name] = idx
            return idx

        def rid(name: str) -> int:
            idx = self._rel_to_id.get(name)
            if idx is None:
                idx = len(self._id_to_rel)
                self._id_to_rel.append(name)
                self._rel_to_id[name] = idx
            return idx

        def inc_edge(s: int, r: int, d: int) -> None:
            key = (s, r, d)
            old = overlay.edges.get(key)
            w = min(32767, (old.weight if old is not None else 0) + 1)
            sup = min(65535, (old.support if old is not None else 0) + 1)
            overlay.edges[key] = TypedEdge(weight=w, support=sup, flags=0)
            overlay.out_idx.setdefault((s, r), {})[d] = True
            overlay.in_idx.setdefault((d, r), {})[s] = True
            overlay.out_rels.setdefault(s, {})[r] = True
            overlay.in_rels.setdefault(d, {})[r] = True

        for ex in exemplars:
            fc = ex.frame_concept
            f_nid = nid(f"frame:{fc}")
            for ob in ex.observations:
                parts = ob.path.split("/")
                rel_cat = parts[1] if len(parts) >= 2 else "ATTR"
                self._frame_rel_counts[(fc, rel_cat)][ob.feature] += 1
                self.all_features.add(ob.feature)
                feat_nid = nid(f"feat:{ob.feature}")
                r_id = rid(f"HAS_{rel_cat}")
                inc_edge(f_nid, r_id, feat_nid)

            for tr in ex.transitions:
                self._trans_counts[(f"{fc}:{tr.src_path}", tr.action)][tr.dst_path] += 1
                s_nid = nid(f"path:{fc}:{tr.src_path}")
                d_nid = nid(f"path:{fc}:{tr.dst_path}")
                r_id = rid(f"ACT_{tr.action}")
                inc_edge(s_nid, r_id, d_nid)

        self.typed_synapses = TypedSynapses(TypedSynapseBase.empty(), overlay)

    def predict_feature_dist(self, frame_concept: str, surface_path: str) -> list[tuple[str, float]]:
        parts = surface_path.split("/")
        rel_cat = parts[1] if len(parts) >= 2 else "ATTR"
        f_nid = self._node_to_id.get(f"frame:{frame_concept}")
        r_id = self._rel_to_id.get(f"HAS_{rel_cat}")
        if f_nid is None or r_id is None:
            return []
        neighbors = self.typed_synapses.move(f_nid, r_id, top_k=256)
        if not neighbors:
            return []
        total = sum(n.support for n in neighbors)
        k = len(neighbors)
        denom = total + self.smoothing * k
        out = [
            (self._id_to_node[n.dst].removeprefix("feat:"), (n.support + self.smoothing) / denom)
            for n in neighbors
        ]
        out.sort(key=lambda x: (-x[1], x[0]))
        return out

    def predict_transition_top1(self, frame_concept: str, src_path: str, action: str) -> str | None:
        s_nid = self._node_to_id.get(f"path:{frame_concept}:{src_path}")
        r_id = self._rel_to_id.get(f"ACT_{action}")
        if s_nid is None or r_id is None:
            return None
        neighbors = self.typed_synapses.move(s_nid, r_id, top_k=1)
        if not neighbors:
            return None
        return self._id_to_node[neighbors[0].dst].removeprefix(f"path:{frame_concept}:")


# ── Evaluation harness ──────────────────────────────────────────────────────


@dataclass(frozen=True)
class EvalMetrics:
    num_feature_queries: int
    mean_nll: float
    recall_at_1: float
    recall_at_5: float
    num_transition_queries: int
    transition_top1_acc: float


def _evaluate_object_store(
    store: ObjectFrameStore,
    exemplars: Sequence[ObjectExemplar],
    *,
    use_dependencies: bool = True,
    smoothing_floor: float = 1e-6,
) -> EvalMetrics:
    total_nll = 0.0
    hits_at_1 = 0
    hits_at_5 = 0
    n_feat = 0

    trans_hits = 0
    n_trans = 0

    for ex in exemplars:
        fc = ex.frame_concept
        pose_feat_map: dict[int, int] = {}
        surface_to_pid: dict[str, int] = {}
        for ob in ex.observations:
            pid = store.resolve_pose_id(fc, ob.path)
            fid = store.feature_to_id.get(ob.feature)
            if pid is not None:
                surface_to_pid[ob.path] = pid
                if fid is not None:
                    pose_feat_map[pid] = fid

        for ob in ex.observations:
            pid = surface_to_pid.get(ob.path)
            true_fid = store.feature_to_id.get(ob.feature)
            n_feat += 1
            if pid is None or true_fid is None:
                total_nll += -math.log(smoothing_floor)
                continue
            ctx = {k: v for k, v in pose_feat_map.items() if k != pid}
            preds = store.predict_emissions(pid, ctx, use_dependencies=use_dependencies)
            prob = smoothing_floor
            for em in preds:
                if em.feature_id == true_fid:
                    prob = max(em.probability, smoothing_floor)
                    break
            total_nll += -math.log(prob)
            top5 = [em.feature_id for em in preds[:5]]
            if top5 and top5[0] == true_fid:
                hits_at_1 += 1
            if true_fid in top5:
                hits_at_5 += 1

        for tr in ex.transitions:
            if tr.src_path == "ROOT":
                continue
            src_pid = store.resolve_pose_id(fc, tr.src_path)
            dst_pid = store.resolve_pose_id(fc, tr.dst_path)
            aid = store.action_to_id.get(tr.action)
            n_trans += 1
            if src_pid is None or dst_pid is None or aid is None:
                continue
            preds_t = store.move(src_pid, aid)
            if preds_t and preds_t[0].destination_pose_id == dst_pid:
                trans_hits += 1

    return EvalMetrics(
        num_feature_queries=n_feat,
        mean_nll=total_nll / max(1, n_feat),
        recall_at_1=hits_at_1 / max(1, n_feat),
        recall_at_5=hits_at_5 / max(1, n_feat),
        num_transition_queries=n_trans,
        transition_top1_acc=trans_hits / max(1, n_trans),
    )


def _evaluate_stage2_baseline(
    baseline: _Stage2TypedGraphBaseline,
    exemplars: Sequence[ObjectExemplar],
    *,
    smoothing_floor: float = 1e-6,
) -> EvalMetrics:
    total_nll = 0.0
    hits_at_1 = 0
    hits_at_5 = 0
    n_feat = 0

    trans_hits = 0
    n_trans = 0

    for ex in exemplars:
        fc = ex.frame_concept
        for ob in ex.observations:
            n_feat += 1
            preds = baseline.predict_feature_dist(fc, ob.path)
            prob = smoothing_floor
            for feat_name, p in preds:
                if feat_name == ob.feature:
                    prob = max(p, smoothing_floor)
                    break
            total_nll += -math.log(prob)
            top5 = [feat_name for feat_name, _ in preds[:5]]
            if top5 and top5[0] == ob.feature:
                hits_at_1 += 1
            if ob.feature in top5:
                hits_at_5 += 1

        for tr in ex.transitions:
            if tr.src_path == "ROOT":
                continue
            n_trans += 1
            pred_dst = baseline.predict_transition_top1(fc, tr.src_path, tr.action)
            if pred_dst == tr.dst_path:
                trans_hits += 1

    return EvalMetrics(
        num_feature_queries=n_feat,
        mean_nll=total_nll / max(1, n_feat),
        recall_at_1=hits_at_1 / max(1, n_feat),
        recall_at_5=hits_at_5 / max(1, n_feat),
        num_transition_queries=n_trans,
        transition_top1_acc=trans_hits / max(1, n_trans),
    )


# ── Real-world Simple Wikipedia Stage 2 read-only frame induction ───────────


def run_wikipedia_readonly_frame_check(
    stage2_store_path: str | Path,
    *,
    max_entities_per_archetype: int = 1500,
) -> dict[str, Any]:
    """Read-only induction of object/entity reference frames from Simple Wikipedia Stage 2."""
    p = Path(stage2_store_path)
    if not CorticalStore.is_store(p):
        return {"available": False, "reason": f"Store not found at {p}"}

    t0 = time.perf_counter()
    store = CorticalStore.open(p, read_only=True)
    try:
        archetypes: dict[str, tuple[set[str], set[str]]] = {
            "country": (
                {"capital", "official_languages", "currency"},
                {"capital", "official_languages", "currency", "region", "language", "timezone_dst"},
            ),
            "person": (
                {"birth_place"},
                {"birth_place", "death_place", "occupation", "known_for", "nationality", "alma_mater", "spouse"},
            ),
            "film": (
                {"director"},
                {"director", "starring", "genre", "language", "country", "producer", "studio"},
            ),
            "book": (
                {"author"},
                {"author", "genre", "publisher", "language", "country"},
            ),
            "settlement": (
                {"settlement_type"},
                {"settlement_type", "subdivision_name", "region", "district", "timezone_dst", "country"},
            ),
        }

        wanted_rels: set[str] = set()
        for req, allowed in archetypes.values():
            wanted_rels |= req | allowed

        rel_id_to_name: dict[int, str] = {}
        for name in wanted_rels:
            rid = store.typed_relation_id(name)
            if rid is not None:
                rel_id_to_name[rid] = name

        entity_rels: dict[int, dict[str, int]] = defaultdict(dict)
        ts = store.typed_synapses
        for src, rid, dst, _w, _sup, _flags in ts.base.out.iter_all():
            rname = rel_id_to_name.get(rid)
            if rname is not None and rname not in entity_rels[src]:
                entity_rels[src][rname] = dst

        exemplars: list[ObjectExemplar] = []
        archetype_counts: Counter[str] = Counter()

        for src_id, rel_map in entity_rels.items():
            if len(rel_map) < 2:
                continue
            rkeys = set(rel_map.keys())
            matched_arch: str | None = None
            for arch, (req, allowed) in archetypes.items():
                if archetype_counts[arch] >= max_entities_per_archetype:
                    continue
                if rkeys & req and len(rkeys & allowed) >= 2:
                    matched_arch = arch
                    break
            if matched_arch is None:
                continue

            allowed_rels = archetypes[matched_arch][1]
            obs: list[PathObservation] = []
            trs: list[TransitionObservation] = []
            for rname, dst_id in rel_map.items():
                if rname not in allowed_rels:
                    continue
                dst_label = store.label_of(dst_id)
                if not dst_label:
                    continue
                path = f"ROOT/REL/{rname}"
                obs.append(PathObservation(path=path, feature=dst_label))
                trs.append(TransitionObservation(src_path="ROOT", action=rname, dst_path=path))
            if len(obs) >= 2:
                archetype_counts[matched_arch] += 1
                exemplars.append(
                    ObjectExemplar(
                        exemplar_id=f"wiki_{src_id}",
                        frame_concept=matched_arch,
                        observations=tuple(obs),
                        transitions=tuple(trs),
                    )
                )

        inducer = ObjectFrameInducer(derive_path_transitions=False)
        inducer.observe_corpus(exemplars)
        wiki_of = inducer.consolidate(
            min_frame_support=5,
            min_pose_support=5,
            min_dep_support=3,
            min_abs_llr=0.35,
            max_deps_per_pose=64,
        )

        with tempfile.TemporaryDirectory(prefix="monty_stage4_wiki_") as tmpdir:
            sizes = wiki_of.save(tmpdir)
            t_open = time.perf_counter()
            reopened = ObjectFrameStore.open(tmpdir, read_only=True, verify_crc=True)
            open_ms = (time.perf_counter() - t_open) * 1000.0

            examples: list[dict[str, Any]] = []
            for fc in ("country", "film", "person", "book", "settlement"):
                fr = reopened.frame_by_concept(fc)
                if fr is None:
                    continue
                poses = reopened.frame_poses(fr.frame_id)
                sample_preds: dict[str, list[tuple[str, float]]] = {}
                for pose in poses:
                    if pose.canonical_path == "ROOT":
                        continue
                    ems = reopened.predict_emissions(pose.pose_id)[:3]
                    if ems:
                        sample_preds[pose.canonical_path] = [
                            (reopened.features[e.feature_id], round(e.probability, 4)) for e in ems
                        ]
                examples.append(
                    {
                        "frame": fc,
                        "support": fr.support,
                        "num_poses": fr.poses_count,
                        "top_pose_emissions": dict(list(sample_preds.items())[:3]),
                    }
                )

            reopened.close()

        elapsed_s = time.perf_counter() - t0
        return {
            "available": True,
            "source_store": str(p),
            "read_only": True,
            "exemplars_extracted": len(exemplars),
            "archetype_counts": dict(archetype_counts),
            "num_frames": wiki_of.num_frames,
            "num_poses": wiki_of.num_poses,
            "num_transitions": wiki_of.num_transitions,
            "num_emissions": wiki_of.num_emissions,
            "num_dependencies": wiki_of.num_dependencies,
            "mmap_total_bytes": sum(sizes.values()),
            "cold_open_ms": round(open_ms, 3),
            "elapsed_s": round(elapsed_s, 3),
            "examples": examples,
        }
    finally:
        store.close()


# ── CPU latency & footprint benchmarks ──────────────────────────────────────


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(len(s) * p)))
    return s[idx]


def benchmark_object_frame_store(store: ObjectFrameStore, *, iters: int = 2000) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="monty_stage4_bench_") as tmpdir:
        sizes = store.save(tmpdir)
        t0 = time.perf_counter()
        mm = ObjectFrameStore.open(tmpdir, read_only=True, verify_crc=True)
        cold_open_ms = (time.perf_counter() - t0) * 1000.0

        cup_fr = mm.frame_by_concept("cup")
        assert cup_fr is not None
        handle_pid = mm.resolve_pose_id("cup", "ROOT/PART/HANDLE")
        mat_pid = mm.resolve_pose_id("cup", "ROOT/ATTRIBUTE/MATERIAL")
        assert handle_pid is not None and mat_pid is not None
        att_aid = mm.action_to_id["ATTACHED_TO"]
        paper_fid = mm.feature_to_id["paper"]
        curved_fid = mm.feature_to_id["curved_loop"]

        lat_lookup: list[float] = []
        for _ in range(iters):
            s = time.perf_counter()
            mm.lookup_pose(cup_fr.frame_id, handle_pid)
            lat_lookup.append((time.perf_counter() - s) * 1e6)

        lat_move: list[float] = []
        for _ in range(iters):
            s = time.perf_counter()
            mm.move(handle_pid, att_aid)
            lat_move.append((time.perf_counter() - s) * 1e6)

        lat_em_base: list[float] = []
        for _ in range(iters):
            s = time.perf_counter()
            mm.predict_emissions(handle_pid)
            lat_em_base.append((time.perf_counter() - s) * 1e6)

        ctx = {mat_pid: paper_fid}
        lat_em_dep: list[float] = []
        for _ in range(iters):
            s = time.perf_counter()
            mm.predict_emissions(handle_pid, ctx, use_dependencies=True)
            lat_em_dep.append((time.perf_counter() - s) * 1e6)

        hyps: list[tuple[int, int]] = []
        for fid in range(mm.num_frames):
            for pose in mm.frame_poses(fid):
                if len(hyps) < 32:
                    hyps.append((fid, pose.pose_id))
        while len(hyps) < 32:
            hyps.append((cup_fr.frame_id, handle_pid))

        lat_score32: list[float] = []
        for _ in range(iters // 2):
            s = time.perf_counter()
            mm.score_hypotheses(hyps, curved_fid, use_dependencies=False)
            lat_score32.append((time.perf_counter() - s) * 1e6)

        mm.close()

        return {
            "cold_open_ms": round(cold_open_ms, 3),
            "mmap_files_bytes": sizes,
            "mmap_total_bytes": sum(sizes.values()),
            "lookup_pose_us": {
                "p50": round(_percentile(lat_lookup, 0.50), 3),
                "p99": round(_percentile(lat_lookup, 0.99), 3),
            },
            "move_us": {
                "p50": round(_percentile(lat_move, 0.50), 3),
                "p99": round(_percentile(lat_move, 0.99), 3),
            },
            "predict_emissions_base_us": {
                "p50": round(_percentile(lat_em_base, 0.50), 3),
                "p99": round(_percentile(lat_em_base, 0.99), 3),
            },
            "predict_emissions_dep_us": {
                "p50": round(_percentile(lat_em_dep, 0.50), 3),
                "p99": round(_percentile(lat_em_dep, 0.99), 3),
            },
            "score_32_hypotheses_us": {
                "p50": round(_percentile(lat_score32, 0.50), 3),
                "p99": round(_percentile(lat_score32, 0.99), 3),
            },
        }


# ── Main Stage 4 Proof runner ───────────────────────────────────────────────


@dataclass(frozen=True)
class Stage4ProofReport:
    passed: bool
    corpus_stats: dict[str, Any]
    stage4_unseen: EvalMetrics
    stage2_unseen: EvalMetrics
    ablation_shuffled_poses: EvalMetrics
    ablation_no_dependencies: EvalMetrics
    stage4_unseen_combinations: EvalMetrics
    stage2_unseen_combinations: EvalMetrics
    nll_relative_reduction: float
    recall_at_5_gain_pp: float
    shuffled_pose_degrades: bool
    no_dependency_degrades: bool
    frame_relative_merge: dict[str, Any]
    canonical_cup_chain: dict[str, Any]
    benchmarks: dict[str, Any]
    wikipedia_readonly: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_stage4_proof(
    *,
    stage2_store: str | Path | None = "/workspace/monty-brains/simplewiki-stage2",
    seed: int = 42,
) -> Stage4ProofReport:
    train_ex, test_ex, combo_ex = generate_object_corpus(seed=seed)

    t0 = time.perf_counter()
    inducer = ObjectFrameInducer()
    inducer.observe_corpus(train_ex)
    of_store = inducer.consolidate()
    consolidate_ms = (time.perf_counter() - t0) * 1000.0

    stage2_base = _Stage2TypedGraphBaseline(train_ex)

    m_s4 = _evaluate_object_store(of_store, test_ex, use_dependencies=True)
    m_s2 = _evaluate_stage2_baseline(stage2_base, test_ex)
    m_shuf = _evaluate_object_store(of_store.with_shuffled_poses(seed=seed + 99), test_ex, use_dependencies=True)
    m_nodep = _evaluate_object_store(of_store.without_dependencies(), test_ex, use_dependencies=False)

    m_s4_combo = _evaluate_object_store(of_store, combo_ex, use_dependencies=True)
    m_s2_combo = _evaluate_stage2_baseline(stage2_base, combo_ex)

    nll_rel_red = (m_s2.mean_nll - m_s4.mean_nll) / max(m_s2.mean_nll, 1e-9)
    r5_gain_pp = (m_s4.recall_at_5 - m_s2.recall_at_5) * 100.0

    shuffled_degrades = (m_shuf.mean_nll > m_s4.mean_nll) and (m_shuf.recall_at_5 < m_s4.recall_at_5)
    nodep_degrades = (m_nodep.mean_nll > m_s4.mean_nll) and (
        m_nodep.recall_at_1 < m_s4.recall_at_1 or m_nodep.recall_at_5 < m_s4.recall_at_5
    )

    cup_h = of_store.resolve_pose_id("cup", "ROOT/PART/HANDLE")
    cup_g = of_store.resolve_pose_id("cup", "ROOT/PART/GRIPPING_COMPONENT")
    mach_h = of_store.resolve_pose_id("machine", "ROOT/PART/HANDLE")
    mach_g = of_store.resolve_pose_id("machine", "ROOT/PART/GRIPPING_COMPONENT")
    cup_merged = (cup_h is not None) and (cup_h == cup_g)
    mach_separate = (mach_h is not None) and (mach_g is not None) and (mach_h != mach_g)
    frame_merge_ok = cup_merged and mach_separate

    cup_body = of_store.resolve_pose_id("cup", "ROOT/PART/BODY")
    cup_ext = of_store.resolve_pose_id("cup", "ROOT/REGION/EXTERIOR")
    cup_mat = of_store.resolve_pose_id("cup", "ROOT/ATTRIBUTE/MATERIAL")
    att_preds = of_store.move_by_name(cup_h, "ATTACHED_TO") if cup_h is not None else ()
    reg_preds = of_store.move_by_name(cup_body, "REGION") if cup_body is not None else ()
    att_top = of_store._pose_records[att_preds[0].destination_pose_id].canonical_path if att_preds else None
    reg_paths = [of_store._pose_records[p.destination_pose_id].canonical_path for p in reg_preds]

    paper_top = None
    ceramic_top = None
    if cup_h is not None and cup_mat is not None:
        paper_fid = of_store.feature_to_id.get("paper")
        ceramic_fid = of_store.feature_to_id.get("ceramic")
        if paper_fid is not None:
            em_p = of_store.predict_emissions(cup_h, {cup_mat: paper_fid}, use_dependencies=True)
            if em_p:
                paper_top = (of_store.features[em_p[0].feature_id], round(em_p[0].probability, 4))
        if ceramic_fid is not None:
            em_c = of_store.predict_emissions(cup_h, {cup_mat: ceramic_fid}, use_dependencies=True)
            if em_c:
                ceramic_top = (of_store.features[em_c[0].feature_id], round(em_c[0].probability, 4))

    canonical_chain = {
        "handle_attached_to_top1": att_top,
        "body_region_targets": reg_paths,
        "cup_ext_present": (cup_ext is not None) and ("ROOT/REGION/EXTERIOR" in reg_paths),
        "paper_material_handle_top1": paper_top,
        "ceramic_material_handle_top1": ceramic_top,
    }

    bench = benchmark_object_frame_store(of_store)
    wiki_check = (
        run_wikipedia_readonly_frame_check(stage2_store)
        if stage2_store is not None
        else {"available": False, "reason": "skipped"}
    )

    passed = (
        nll_rel_red >= 0.20
        and r5_gain_pp >= 15.0
        and shuffled_degrades
        and nodep_degrades
        and frame_merge_ok
        and m_s4.transition_top1_acc >= 0.90
        and att_top == "ROOT/PART/BODY"
        and canonical_chain["cup_ext_present"]
    )

    return Stage4ProofReport(
        passed=passed,
        corpus_stats={
            "num_families": len(_OBJECT_FAMILIES),
            "train_exemplars": len(train_ex),
            "test_unseen_exemplars": len(test_ex),
            "test_unseen_combo_exemplars": len(combo_ex),
            "consolidate_ms": round(consolidate_ms, 2),
            "num_frames": of_store.num_frames,
            "num_poses": of_store.num_poses,
            "num_transitions": of_store.num_transitions,
            "num_emissions": of_store.num_emissions,
            "num_dependencies": of_store.num_dependencies,
        },
        stage4_unseen=m_s4,
        stage2_unseen=m_s2,
        ablation_shuffled_poses=m_shuf,
        ablation_no_dependencies=m_nodep,
        stage4_unseen_combinations=m_s4_combo,
        stage2_unseen_combinations=m_s2_combo,
        nll_relative_reduction=round(nll_rel_red, 4),
        recall_at_5_gain_pp=round(r5_gain_pp, 2),
        shuffled_pose_degrades=shuffled_degrades,
        no_dependency_degrades=nodep_degrades,
        frame_relative_merge={
            "passed": frame_merge_ok,
            "cup_handle_pose_id": cup_h,
            "cup_gripping_pose_id": cup_g,
            "cup_merged": cup_merged,
            "machine_handle_pose_id": mach_h,
            "machine_gripping_pose_id": mach_g,
            "machine_separate": mach_separate,
            "merged_pose_groups": of_store.merged_pose_groups,
        },
        canonical_cup_chain=canonical_chain,
        benchmarks=bench,
        wikipedia_readonly=wiki_check,
    )
