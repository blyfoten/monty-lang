"""Cortical Intent Column and decaying Cortical Working Memory (STM).

Three small SDR columns, trained on the annotated sentences in ``intent_examples.txt``, read an
utterance: which cognitive action it asks for, which role each mentioned concept plays, and which
words carry a direction or point back into the conversation. Every feature (a word, its stem, a
pair) switches on a few hashed SDR bits, whose learned permanences vote. Unmet words name unknowns.

The STM is a decaying activation per concept, in a cause and an effect channel. "It", "that", or
"both" read out whatever is most active, so nothing is rewritten.
"""

from __future__ import annotations

import zlib
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from functools import lru_cache
from importlib.resources import files
from itertools import groupby, pairwise
from typing import Any, NamedTuple

import numpy as np
from scipy import sparse
from scipy.special import softmax

_BITS, _ACTIVE, _DECAY, _CAPACITY = 8192, 6, 0.6, 8
_SIGN, _SLOT = {"+": 1, "-": -1, "~": -1}, "<>"
Link = tuple[str, str, str, int]  # source, relation, target, polarity


class Token(NamedTuple):
    text: str
    start: int
    end: int


class Mention(NamedTuple):
    """Tokens ``first..last`` name ``concept``, or something unknown if it is ``None``."""

    first: int
    last: int
    concept: str | None
    phrase: str


def tokenize(text: str) -> list[Token]:
    """Words (with inner ``'`` and ``_``) and runs of punctuation, with their offsets."""
    def kind(i: int) -> str:
        if text[i] in "'’" and text[i - 1 : i].isalnum() and text[i + 1 : i + 2].isalnum():
            return "word"
        return "word" if text[i].isalnum() or text[i] == "_" else "" if text[i].isspace() else "mark"

    runs = [(name, list(run)) for name, run in groupby(range(len(text)), kind) if name]
    return [Token(text[r[0] : r[-1] + 1].lower().replace("’", "'"), r[0], r[-1] + 1) for _, r in runs]


Finder = Callable[[list[Token]], list[Mention]]


def _bits(features: Iterable[str]) -> list[int]:
    return sorted({zlib.crc32(f"{i}|{f}".encode()) % _BITS for f in features for i in range(_ACTIVE)})


class SDRColumn:
    """One cell per label; each learns permanences on the input bits and they vote."""

    def __init__(self, examples: list[tuple[list[str], str]], *, steps: int = 60) -> None:
        self.labels = sorted({label for _, label in examples})
        rows = [_bits(features) for features, _ in examples]
        x = sparse.csr_matrix(
            (np.ones(sum(map(len, rows))), np.concatenate(rows), np.cumsum([0, *map(len, rows)])),
            shape=(len(rows), _BITS),
        )
        wanted = np.array([[label == cell for cell in self.labels] for _, label in examples], dtype=float)
        balance = (wanted / np.sqrt(wanted.sum(axis=0))).sum(axis=1, keepdims=True)
        self.permanence, momentum = np.zeros((2, _BITS, len(self.labels)))
        rate = 40.0 / float(x.sum(axis=1).max())
        for _ in range(steps):
            surprise = (wanted - softmax(x @ self.permanence, axis=1)) * balance
            momentum = 0.9 * momentum + x.T @ surprise / balance.sum() - 1e-5 * self.permanence
            self.permanence += rate * momentum

    def vote(self, features: list[str]) -> tuple[str, float]:
        share = softmax(self.permanence[_bits(features)].sum(axis=0))
        best = int(share.argmax())
        return self.labels[best], float(share[best])


def _stem(word: str) -> str:
    return word[:5]


def _sentence_features(words: list[str]) -> list[str]:
    padded = ["^", *map(_stem, words), "$"]
    return [*padded, *map(" ".join, pairwise(padded)), "^ " + " ".join(padded[1:4])]


def _word_features(words: list[str], i: int) -> list[str]:
    p = ["^", "^", *words, "$", "$"]
    i += 2
    return [f"w {p[i]}", f"s {_stem(p[i])}", f"p {p[i - 1]} {p[i]}", f"n {p[i]} {p[i + 1]}",
            f"l {p[i - 2]} {p[i - 1]} {p[i]}", f"r {p[i]} {p[i + 1]} {p[i + 2]}"]


def _role_features(words: list[str], i: int, action: str) -> list[str]:
    p = ["^", "^", *map(_stem, words), "$", "$"]
    order, i = f"{words[:i].count(_SLOT)} of {words.count(_SLOT)}", i + 2
    return [f"p {p[i - 1]}", f"pp {p[i - 2]} {p[i - 1]}", f"n {p[i + 1]}", f"nn {p[i + 1]} {p[i + 2]}",
            order, f"a {action} {order}", f"ap {action} {p[i - 1]}", f"an {action} {p[i + 1]}"]


def _load_examples() -> Iterable[tuple[str, list[str], list[str]]]:
    """``(action, words, tags)``. ``word+`` tags a word, ``<c>`` is a concept, ``(a|b)`` alternates."""
    lines = files("monty_lang.learning").joinpath("intent_examples.txt").read_text("utf-8").splitlines()
    for line in lines:
        action, _, body = line.partition("|")
        if line.startswith("#") or not body:
            continue
        options = [part.strip("()").split("|") for part in body.split()]
        for turn in range(max(map(len, options))):
            pairs: list[tuple[str, str]] = []
            for piece in filter(None, "_".join(o[turn % len(o)] for o in options).split("_")):
                if piece[0] == "<" and len(piece) > 1:  # concepts come with and without an article
                    pairs += [("the", "0")] * (turn % 2) + [(_SLOT, piece.strip("<>"))]
                elif len(piece) > 1 and piece[-1] in "+-~=":
                    pairs.append((piece[:-1], piece[-1]))
                else:
                    word, pointer, channel = piece.partition("@")
                    pairs.append((word, pointer + channel or "0"))
            yield action.strip(), [w for w, _ in pairs], [t for _, t in pairs]


@dataclass
class Slot:
    """One argument of the request. ``recalled`` marks a concept read out of the STM."""
    concept: str | None
    phrase: str
    push: int = 1
    recalled: str = ""


@dataclass
class Percept:
    """What an utterance asks for."""
    action: str
    confidence: float = 1.0
    causes: list[Slot] = field(default_factory=list)
    effect: Slot | None = None
    topic: Slot | None = None
    analogy: list[Slot] = field(default_factory=list)
    polarity: int = 0  # product of the direction words, 0 if there are none
    fact: str = ""
    relations: list[Link] = field(default_factory=list)


class IntentColumn:
    """Reads utterances. Stateless; :class:`WorkingMemory` supplies the conversation."""

    def __init__(self) -> None:
        examples = list(_load_examples())
        self.vocabulary = {_stem(w) for _, words, _ in examples for w in words}
        self.action = SDRColumn([(_sentence_features(w), a) for a, w, _ in examples])
        tagged = [(a, w, i, t) for a, w, tags in examples for i, t in enumerate(tags)]
        self.word = SDRColumn([(_word_features(w, i), t) for _, w, i, t in tagged if w[i] != _SLOT])
        self.role = SDRColumn([(_role_features(w, i, a), t) for a, w, i, t in tagged if w[i] == _SLOT])

    def knows(self, word: str) -> bool:
        return _stem(word) in self.vocabulary or not any(c.isalpha() for c in word)

    def _parse(self, text: str, find: Finder) -> tuple[Any, ...]:
        """Collapse every named thing into one slot and tag the remaining words."""
        tokens = tokenize(text)
        named = {m.first: m for m in find(tokens)}
        words, things, i = [], {}, 0
        while i < len(tokens):
            thing = named.get(i)
            if thing is None and not self.knows(tokens[i].text):
                end = i + 1
                while end < len(tokens) and end not in named and not self.knows(tokens[end].text):
                    end += 1
                thing = Mention(i, end - 1, None, " ".join(t.text for t in tokens[i:end]))
                if end in named or (words and things.get(len(words) - 1, thing).concept):
                    i = end  # an unknown word that only modifies a known concept
                    continue
            if thing:
                things[len(words)] = thing
            words.append(_SLOT if thing else tokens[i].text)
            i = thing.last + 1 if thing else i + 1
        tags = {i: self.word.vote(_word_features(words, i))[0] for i, w in enumerate(words) if w != _SLOT}
        return tokens, words, things, tags

    def read(self, text: str, find: Finder, stm: WorkingMemory) -> Percept:
        tokens, words, things, tags = self._parse(text, find)
        action, confidence = self.action.vote(_sentence_features(words))
        out = Percept(action, round(confidence, 3))
        signs = {i: _SIGN[t] for i, t in tags.items() if t in _SIGN and words[i][0].isalpha()}
        out.polarity = int(np.prod(list(signs.values()))) if signs else 0
        places: dict[str, list[tuple[int, Slot]]] = defaultdict(list)
        for i, thing in things.items():
            places[self.role.vote(_role_features(words, i, action))[0]].append((i, Slot(thing.concept, thing.phrase)))
        for role in ("c", "e", "t"):  # a known concept outranks an unknown one in the same role
            places[role] = [p for p in places[role] if p[1].concept] or places[role]
        effect_missing = action in ("diagnose", "improve") or (action == "verify" and places["c"])
        needed = "e" if effect_missing else "t" if action == "recall" else "c"
        pointers = [(i, tag[1:]) for i, tag in tags.items() if tag[0] == "@"]
        if not things and not pointers and action in ("diagnose", "predict"):
            pointers = [(len(words) - 1, "t")]  # a bare "Why?" is about whatever is active
        for i, channel in pointers:
            if action != "teach" and (not places[needed] or (channel == "o" and needed == "c")):
                used = {m.concept for m in things.values() if m.concept}
                places[needed] += [(i, Slot(c, c, recalled=words[i])) for c in stm.recall(channel, used, needed)]
        for i, slot in places["c"]:  # each cause moves as its nearest direction word says
            slot.push = signs[min(signs, key=lambda k: (abs(k - i), -k))] if signs else 1
        out.causes = [slot for _, slot in places["c"]]
        out.effect, out.topic = (places[r][0][1] if places[r] else None for r in ("e", "t"))
        out.analogy = [places[r][0][1] for r in "abd" if places[r]] if action == "analogy" else []
        copula = next((i for i, t in tags.items() if t == "="), None)
        if action == "teach" and copula is not None and any(i < copula for i in things):
            thing = things[max(i for i in things if i < copula)]
            verb = next(t for t in tokens[thing.last + 1 :] if t.text == words[copula])
            out.topic, out.fact = Slot(thing.concept, thing.phrase), text[verb.end :].strip()
        else:
            out.relations = self._relations(words, things, signs)
        return out

    @staticmethod
    def _relations(words: list[str], things: dict[int, Mention], signs: dict[int, int]) -> list[Link]:
        """Links from the first thing before a direction word, or after "which" from the last one."""
        found: list[Link] = []
        places, subject, lead = sorted(things), 0, 1
        for before, after in pairwise(places):
            between = [i for i in range(before, after) if i in signs]
            if not between:
                continue
            if not found or "which" in words[before : between[0]]:
                subject, lead = before, int(np.prod([s for i, s in signs.items() if i < before and not found]))
            source, target = (things[i].concept or things[i].phrase for i in (subject, after))
            found.append((source, words[between[0]], target, lead * int(np.prod([signs[i] for i in between]))))
        return found


intent_column = lru_cache(maxsize=1)(IntentColumn)  # trained once per process


class WorkingMemory:
    """Decaying activation of recently used concepts, in a cause and an effect channel."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.cause: dict[str, float] = {}
        self.effect: dict[str, float] = {}
        self.push: dict[str, int] = {}  # the last direction each concept moved in
        self.focus: str | None = None
        self.last: Percept | None = None

    def decay(self) -> None:
        self.cause, self.effect = (
            {c: a * _DECAY for c, a in sorted(ch.items(), key=lambda kv: -kv[1])[:_CAPACITY] if a * _DECAY > 0.03}
            for ch in (self.cause, self.effect))

    def excite(self, concept: str, *, cause: float = 0.0, effect: float = 0.0, push: int = 0) -> None:
        for channel, amount in ((self.cause, cause), (self.effect, effect)):
            if amount:
                channel[concept] = max(amount, channel.get(concept, 0.0))
        self.push[concept] = push or self.push.get(concept, 0)

    def activation(self) -> dict[str, float]:
        """Total activation, most active first."""
        total = {c: self.cause.get(c, 0.0) + self.effect.get(c, 0.0) for c in (*self.effect, *self.cause)}
        return dict(sorted(total.items(), key=lambda kv: -kv[1]))

    def recall(self, channel: str, used: set[str], wants: str) -> list[str]:
        """Read out the referent of a pointing word: one concept, or a pair of causes."""
        pair = [c for c, _ in sorted(self.cause.items(), key=lambda kv: -kv[1])][:2]
        if channel == "cc":
            return pair if len(pair) == 2 and not used & set(pair) else []
        if channel == "o":
            return [c for c in reversed(pair) if c not in used and c != self.focus][:1]
        own = {"c": self.cause, "e": self.effect}.get(channel, self.activation())
        bonus = self.effect if wants == "e" else self.cause
        return sorted((c for c in own if c not in used), key=lambda c: -own[c] - 0.3 * bonus.get(c, 0.0))[:1]

    def turned(self, percept: Percept) -> Percept | None:
        """The previous request with its signs flipped (``opposite``) or its ends swapped."""
        last = self.last
        if last and percept.action == "opposite":
            flipped = [replace(s, push=-s.push) for s in last.causes]
            return replace(last, causes=flipped, polarity=-(last.polarity or -1))
        if last and len(last.causes) == 1 and last.effect:
            return replace(last, causes=[last.effect], effect=last.causes[0])
        return None

    def snapshot(self) -> dict[str, Any]:
        cause, effect = ({c: round(a, 3) for c, a in ch.items()} for ch in (self.cause, self.effect))
        return {"focus": self.focus, "cause": cause, "effect": effect, "last_action": self.last and self.last.action}
