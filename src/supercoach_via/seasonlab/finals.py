"""Finals brackets for the supported finals systems (see ``domain.season.season_rules``).

A bracket is a list of slots. Each side of a slot is a ladder seed, the winner or loser of an
earlier slot, or (wildcard system) the lower- or higher-ranked wildcard winner by ORIGINAL
ladder position. The same slot list drives the scalar resolver (completed finals, tests) and
the vectorised simulation, so the two cannot disagree.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

#: side reference: ("seed", k) | ("W", slot) | ("L", slot) | ("WF_LOWER",) | ("WF_HIGHER",)
Ref = tuple[Any, ...]
#: (slot id, stage id as parsed by domain.season, side a, side b)
Slot = tuple[str, str, Ref, Ref]

_MAIN: tuple[Slot, ...] = (
    ("qf1", "qf", ("seed", 1), ("seed", 4)),
    ("qf2", "qf", ("seed", 2), ("seed", 3)),
)
_LATER: tuple[Slot, ...] = (
    ("sf1", "sf", ("L", "qf1"), ("W", "ef1")),
    ("sf2", "sf", ("L", "qf2"), ("W", "ef2")),
    ("pf1", "pf", ("W", "qf1"), ("W", "sf2")),
    ("pf2", "pf", ("W", "qf2"), ("W", "sf1")),
    ("gf", "gf", ("W", "pf1"), ("W", "pf2")),
)

BRACKETS: dict[str, tuple[Slot, ...]] = {
    "final_eight": (
        *_MAIN,
        ("ef1", "ef", ("seed", 5), ("seed", 8)),
        ("ef2", "ef", ("seed", 6), ("seed", 7)),
        *_LATER,
    ),
    "wildcard_ten": (
        ("wf1", "wf", ("seed", 7), ("seed", 10)),
        ("wf2", "wf", ("seed", 8), ("seed", 9)),
        *_MAIN,
        ("ef1", "ef", ("seed", 5), ("WF_LOWER",)),
        ("ef2", "ef", ("seed", 6), ("WF_HIGHER",)),
        *_LATER,
    ),
}
#: Losing a game in these stages ends a club's season (a qualifying-final loser plays again).
ELIMINATING_STAGES = frozenset({"wf", "ef", "sf", "pf", "gf"})


class FinalsMismatchError(ValueError):
    """A recorded final does not fit the finals rule for the season."""


@dataclass(frozen=True)
class SlotOutcome:
    slot: str
    stage_id: str
    a: str | None
    b: str | None
    winner: str | None


def resolve_bracket(
    finals_format: str, seeds: Sequence[str], results: Mapping[str, Sequence[tuple[str, str]]]
) -> list[SlotOutcome]:
    """Fill the bracket from the final ladder (``seeds[0]`` is 1st) and recorded results.

    ``results`` maps stage id -> (winner, loser) pairs. Every recorded result must match a slot
    whose two clubs are known; otherwise :class:`FinalsMismatchError` is raised.
    """
    slots = BRACKETS[finals_format]
    seed_no = {club: i + 1 for i, club in enumerate(seeds)}
    unused = {stage: list(pairs) for stage, pairs in results.items()}
    win: dict[str, str | None] = {}
    lose: dict[str, str | None] = {}
    out: list[SlotOutcome] = []

    def side(ref: Ref) -> str | None:
        kind = ref[0]
        if kind == "seed":
            k = int(ref[1])
            return seeds[k - 1] if k <= len(seeds) else None
        if kind == "W":
            return win.get(ref[1])
        if kind == "L":
            return lose.get(ref[1])
        w1, w2 = win.get("wf1"), win.get("wf2")
        if w1 is None or w2 is None:
            return None
        lower, higher = (w1, w2) if seed_no[w1] > seed_no[w2] else (w2, w1)
        return lower if kind == "WF_LOWER" else higher

    for slot, stage, ra, rb in slots:
        a, b = side(ra), side(rb)
        winner = None
        if a is not None and b is not None:
            for pair in unused.get(stage, []):
                if set(pair) == {a, b}:
                    winner = pair[0]
                    unused[stage].remove(pair)
                    break
        win[slot] = winner
        lose[slot] = None if winner is None else (b if winner == a else a)
        out.append(SlotOutcome(slot, stage, a, b, winner))
    leftovers = [(stage, p) for stage, pairs in unused.items() for p in pairs]
    if leftovers:
        raise FinalsMismatchError(f"recorded finals do not fit the {finals_format} rule: {leftovers}")
    return out


def eliminated(outcomes: Sequence[SlotOutcome]) -> set[str]:
    """Clubs whose season is over because they lost an eliminating final."""
    out: set[str] = set()
    for s in outcomes:
        if s.winner is not None and s.stage_id in ELIMINATING_STAGES:
            out.add(s.b if s.winner == s.a else s.a)  # type: ignore[arg-type]
    return out
