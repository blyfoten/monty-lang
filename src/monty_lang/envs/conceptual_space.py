"""Experiment B: Conceptual Space Navigation Environment.

Treats abstract concepts, schemas, and newly invented words as navigable 3D
reference-frame "objects". Moving along semantic actions (``define``, ``parts``,
``cause``, ``effect``, ``example``, ``contrast``) displaces Monty's language
sensor in reference-frame coordinates and returns an LLM-generated (or curated)
linguistic observation at that coordinate.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from monty_lang.llm_bridge.client import LLMBridge
from monty_lang.sensors.language_sm import LanguageObservation

# Canonical 3D relative coordinates (in meters, matching Monty's default spatial scale)
# for semantic traversal actions inside a concept's reference frame.
ACTION_OFFSETS: dict[str, npt.NDArray[np.float64]] = {
    "define": np.array([0.00, 0.00, 0.00], dtype=np.float64),
    "parts": np.array([0.04, 0.00, 0.00], dtype=np.float64),
    "cause": np.array([0.00, 0.04, 0.00], dtype=np.float64),
    "effect": np.array([0.00, -0.04, 0.00], dtype=np.float64),
    "example": np.array([0.00, 0.00, 0.04], dtype=np.float64),
    "contrast": np.array([-0.04, 0.00, 0.00], dtype=np.float64),
}

DEFAULT_ACTIONS: list[str] = list(ACTION_OFFSETS.keys())


@dataclass(frozen=True)
class ConceptSpec:
    """Ground-truth specification of a concept for training and held-out paraphrased eval."""

    name: str
    summary: str
    train_facets: dict[str, str]
    eval_paraphrases: dict[str, str]
    contradictions: dict[str, str] = field(default_factory=dict)


# Built-in concepts: includes both real relational schemas and invented words
# ("blicket", "dax", "zorf") specifically designed for the Context-Wipe eval.
BUILTIN_CONCEPTS: dict[str, ConceptSpec] = {
    "blicket": ConceptSpec(
        name="blicket",
        summary="A ceramic vessel with twin curved handles that rapidly chills hot broth using phase-change salt walls.",
        train_facets={
            "define": "A twin-handled ceramic vessel designed to chill hot liquid rapidly.",
            "parts": "Double glazed clay wall, phase-change cooling salt chamber, and two curved side handles.",
            "cause": "Pouring boiling soup or tea inside melts the inner salt lining and absorbs heat.",
            "effect": "Scalding liquid drops to drinkable temperature in under thirty seconds without diluting it.",
            "example": "A mountain hiker pours steaming noodle broth into the chilled bowl before eating.",
            "contrast": "Unlike a thermos that traps heat inside, this cools drinks down without melting ice cubes.",
        },
        eval_paraphrases={
            "define": "Ceramic bowl featuring two arched grips built to cool steaming liquids quickly.",
            "parts": "Glazed earthenware wall, hidden thermal salt jacket, and twin curved handles.",
            "cause": "Hot tea or soup poured inside transfers thermal energy into the melting salt layer.",
            "effect": "Boiling liquid becomes safe to sip within half a minute with zero dilution.",
            "example": "A camper fills the cooling clay vessel with piping hot soup to eat right away.",
            "contrast": "Opposite of an insulated flask that keeps beverages hot; chills without ice.",
        },
        contradictions={
            "define": "A metallic furnace coil that boils cold water to steam using electric arcs.",
            "parts": "Copper heating element, lithium battery pack, and single straight plastic spout.",
            "effect": "Raises lukewarm liquid to boiling temperature over ten minutes.",
        },
    ),
    "dax": ConceptSpec(
        name="dax",
        summary="A wind-driven brass acoustic beacon mounted on lighthouses that hums low warnings when fog thickens.",
        train_facets={
            "define": "A wind-powered brass acoustic tower beacon that sounds low warnings during dense coastal fog.",
            "parts": "Flared bronze horn, humidity-sensitive cedar reed valve, and spinning coastal wind vane.",
            "cause": "Damp sea mist swells the wooden reed gate so ocean gusts force air through the brass horn.",
            "effect": "Ships several miles offshore hear a deep resonant hum and steer clear of hidden reefs.",
            "example": "During an autumn squall, fishing trawlers navigate safely around rocky cliffs by its low tone.",
            "contrast": "Unlike electric lighthouse lamps that fade in thick mist, it relies solely on wind and moisture.",
        },
        eval_paraphrases={
            "define": "Coastal wind-operated brass horn beacon warning boats in heavy fog with low sound.",
            "parts": "Bronze acoustic flare, moisture-swelling cedar reed, and rotating maritime wind vane.",
            "cause": "Thick marine mist expands the wood valve, letting sea wind blow across the horn.",
            "effect": "Offshore vessels hear a deep bass tone through zero visibility and avoid reefs.",
            "example": "Trawlers in dense coastal fog follow the steady humming brass sound away from rocks.",
            "contrast": "Rather than shining an electric beam blocked by fog, it uses air currents and humidity.",
        },
        contradictions={
            "define": "A silent underground fiber-optic router buried beneath dry desert dunes.",
            "parts": "Silicon laser diodes, desert sand shield, and solar thermal mirror.",
            "effect": "Transmits encrypted text messages invisibly across arid plains.",
        },
    ),
    "zorf": ConceptSpec(
        name="zorf",
        summary="A collaborative legal pact where rival orchards share pollinating beehives and split autumn honey harvests.",
        train_facets={
            "define": "A seasonal cooperative treaty where neighboring fruit orchards share beehives and divide honey yields.",
            "parts": "Rotating hive placement schedule, blossom calendar ledger, and shared honey harvest split clause.",
            "cause": "Early spring apple blooms and late cherry blossoms need overlapping pollination coverage.",
            "effect": "Both orchards achieve larger fruit crops while splitting surplus autumn honey jars evenly.",
            "example": "Two valley apple and pear growers sign the hive-sharing pact each March before buds open.",
            "contrast": "Unlike exclusive commercial pollination rentals, no cash fee changes hands between competing farms.",
        },
        eval_paraphrases={
            "define": "Mutual farming agreement among neighboring orchards to rotate bee colonies and share honey.",
            "parts": "Shared bloom timetable, moving beehive roster, and autumn honey division contract.",
            "cause": "Staggered fruit tree flowering periods require continuous insect pollination across farms.",
            "effect": "Neighboring growers boost fruit harvests together and divide the extracted honey equally.",
            "example": "Apple and pear farmers in a valley enter a springtime colony-sharing agreement.",
            "contrast": "Instead of paying cash to rent bees exclusively, rival growers cooperate and share honey.",
        },
        contradictions={
            "define": "A military blockade banning all agricultural exports across ocean shipping lanes.",
            "parts": "Naval patrol destroyers, steel cargo tariffs, and port inspection checkpoints.",
            "effect": "Halts grain deliveries and drives regional food prices sharply upward.",
        },
    ),
    "immune_response": ConceptSpec(
        name="immune_response",
        summary="A biological defense cascade where cells detect foreign pathogens, mobilize antibodies, and store memory.",
        train_facets={
            "define": "A biological cellular defense cascade that identifies invading microbes and eliminates infection.",
            "parts": "Antigen-presenting sentinel cells, targeted antibody proteins, and long-lived memory lymphocytes.",
            "cause": "Foreign viral or bacterial proteins enter tissue and bind to pattern receptors on guard cells.",
            "effect": "Pathogens are neutralized and the organism retains faster immunity against future exposure.",
            "example": "After receiving a vaccine, white blood cells learn to block the virus rapidly on re-entry.",
            "contrast": "Unlike passive physical skin barriers, this adaptive system learns specific molecular shapes.",
        },
        eval_paraphrases={
            "define": "Living body defense network recognizing invading germs and clearing biological infection.",
            "parts": "Sentinel immune cells, custom-binding antibodies, and durable memory white blood cells.",
            "cause": "Microbial antigens enter tissue and trigger receptor alarms on patrolling defense cells.",
            "effect": "Invaders are destroyed and future encounters trigger much faster immune protection.",
            "example": "Vaccinated cells rapidly recognize and neutralize a returning pathogen.",
            "contrast": "Unlike static skin armor, adaptive immunity actively learns molecular targets.",
        },
        contradictions={
            "define": "A mechanical car brake system using hydraulic fluid to slow spinning steel rotors.",
            "parts": "Brake caliper pistons, friction pads, and vented iron discs.",
            "effect": "Converts vehicle kinetic energy into heat to stop wheels on asphalt.",
        },
    ),
}


class ConceptualSpaceEnvironment:
    """Navigable conceptual reference-frame environment powered by an LLM bridge."""

    def __init__(
        self,
        bridge: LLMBridge,
        concepts: dict[str, ConceptSpec] | None = None,
        *,
        use_llm_paraphrasing: bool = True,
        location_noise_std: float = 0.002,
        seed: int = 42,
    ) -> None:
        self.bridge = bridge
        self.concepts = concepts or BUILTIN_CONCEPTS
        self.use_llm_paraphrasing = (
            use_llm_paraphrasing and bridge.config.backend != "mock"
        )
        self.location_noise_std = location_noise_std
        self.rng = np.random.default_rng(seed)
        self._active_concept: ConceptSpec | None = None
        self._split: str = "train"
        self._origin: npt.NDArray[np.float64] = np.zeros(3, dtype=np.float64)

    @property
    def available_actions(self) -> list[str]:
        return list(DEFAULT_ACTIONS)

    def reset(
        self,
        concept_name: str,
        *,
        split: str = "train",
        random_translation: bool = False,
    ) -> LanguageObservation:
        """Start an episode on ``concept_name`` (``split`` in train/eval/contradiction)."""
        if concept_name not in self.concepts:
            raise KeyError(f"Unknown concept '{concept_name}'. Known: {list(self.concepts)}")
        self._active_concept = self.concepts[concept_name]
        self._split = split
        if random_translation:
            # Test translation invariance of Monty's reference frames!
            self._origin = self.rng.uniform(-0.08, 0.08, size=3).astype(np.float64)
        else:
            self._origin = np.zeros(3, dtype=np.float64)
        return self.step("define")

    def step(self, action: str) -> LanguageObservation:
        """Move along a semantic action inside the current concept's reference frame."""
        if self._active_concept is None:
            raise RuntimeError("Call reset(concept_name) before step().")
        if action not in ACTION_OFFSETS:
            raise ValueError(f"Unknown action '{action}'. Valid: {list(ACTION_OFFSETS)}")

        concept = self._active_concept
        offset = ACTION_OFFSETS[action]
        noise = (
            self.rng.normal(0.0, self.location_noise_std, size=3)
            if self._split != "train"
            else np.zeros(3, dtype=np.float64)
        )
        location = (self._origin + offset + noise).astype(np.float64)

        text = self._render_text(concept, action, split=self._split)
        return LanguageObservation(
            text=text,
            action_taken=action,
            relation_tag=action,
            explicit_location=location,
            confidence=1.0,
        )

    def _render_text(self, concept: ConceptSpec, action: str, *, split: str) -> str:
        if split == "contradiction":
            return concept.contradictions.get(
                action,
                "An unrelated industrial steel machine operating without any biological or social context.",
            )

        if split == "train":
            base = concept.train_facets[action]
            if not self.use_llm_paraphrasing:
                return base
            return self.bridge.generate_text(
                prompt=(
                    f"Concept summary: {concept.summary}\n"
                    f"Facet ({action}): {base}\n"
                    "Rewrite this facet in one crisp, concrete sentence (<= 22 words) "
                    "WITHOUT ever using the concept's name."
                ),
                system_instruction="You are a concise conceptual teacher for a sensorimotor learner.",
                temperature=0.3,
            )

        # Eval split: fresh paraphrase that NEVER leaks the concept name
        base_eval = concept.eval_paraphrases[action]
        if not self.use_llm_paraphrasing:
            return base_eval
        return self.bridge.generate_text(
            prompt=(
                f"Describe this specific aspect ({action}) in one fresh sentence (<= 22 words) "
                f"using different phrasing. NEVER write the word '{concept.name}'.\n"
                f"Reference meaning: {base_eval}"
            ),
            system_instruction="You generate blind evaluation clues. Never reveal the target label.",
            temperature=0.4,
        )
