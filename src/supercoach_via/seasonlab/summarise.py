"""Plain-English summaries from a local LLM (no API), with a hard fact gate.

Each section of the analysis becomes a short FACTS block. The model rewrites only those facts.
Before a summary is kept, :func:`check_text` rejects it if it contains any number, or names
any club, that is not in that section's FACTS. A rejected summary is retried, then replaced
by a template sentence built from the same facts, so the output can never carry a number
the analysis did not produce.

The model runs on the local machine through ``llama-cpp-python`` (GGUF weights; CUDA when
built with ``-DGGML_CUDA=on``). Nothing is sent to a hosted API.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

SYSTEM_PROMPT = (
    "You are an AFL analyst writing for footy fans. Write 2 or 3 short sentences in plain "
    "Australian English. Use ONLY the FACTS given. Do not add any number, percentage, club, "
    "player or result that is not in FACTS. Copy numbers exactly as written."
)
NUMBER = re.compile(r"\d+(?:\.\d+)?")


class TextModel(Protocol):
    def generate(self, prompt: str) -> str: ...


@dataclass(frozen=True)
class Section:
    id: str
    title: str
    facts: str
    template: str


@dataclass(frozen=True)
class Summary:
    id: str
    title: str
    text: str
    source: str  # "llm" | "template"
    rejected: list[str] = field(default_factory=list)


class LlamaCppModel:
    """Local GGUF model via llama-cpp-python. Loaded on first use."""

    def __init__(self, model_path: str, *, gpu_layers: int = -1, context: int = 4096, max_tokens: int = 220) -> None:
        self.model_path = model_path
        self.gpu_layers = gpu_layers
        self.context = context
        self.max_tokens = max_tokens
        self._llm: Any = None

    def _load(self) -> Any:
        if self._llm is None:
            try:
                from llama_cpp import Llama  # type: ignore[import-not-found,unused-ignore]
            except ImportError as exc:  # pragma: no cover - message tested via sys.modules stub
                raise RuntimeError(
                    "Local summaries need llama-cpp-python. Install it on the runner, e.g. "
                    "CMAKE_ARGS='-DGGML_CUDA=on' pip install llama-cpp-python"
                ) from exc
            self._llm = Llama(model_path=self.model_path, n_gpu_layers=self.gpu_layers, n_ctx=self.context,
                              seed=0, verbose=False)
        return self._llm

    def generate(self, prompt: str) -> str:
        llm = self._load()
        resp = llm.create_chat_completion(
            messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=self.max_tokens,
        )
        return str(resp["choices"][0]["message"]["content"]).strip()


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.0f}%"


def _signed(x: float | None) -> str:
    return "n/a" if x is None else f"{x:+.1f}"


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def build_sections(a: dict[str, Any]) -> list[Section]:
    sections: list[Section] = []
    outlook = sorted(a["outlook"], key=lambda t: -(t["premiership_prob"] or 0))
    fav = outlook[:4]
    bubble = [t for t in a["outlook"] if t["top8_prob"] is not None and 0.2 <= t["top8_prob"] <= 0.8]
    facts = [f"{t['team']}: flag chance {_pct(t['premiership_prob'])}, top 8 chance {_pct(t['top8_prob'])}, "
             f"top 4 chance {_pct(t['top4_prob'])}" for t in fav]
    facts += [f"On the top 8 bubble: {t['team']} ({_pct(t['top8_prob'])})" for t in bubble[:4]]
    template = "Flag favourites: " + "; ".join(f"{t['team']} {_pct(t['premiership_prob'])}" for t in fav) + "."
    if bubble:
        template += " On the top 8 bubble: " + ", ".join(
            f"{t['team']} {_pct(t['top8_prob'])}" for t in bubble[:4]
        ) + "."
    sections.append(Section("season-outlook", "Premiership outlook", "\n".join(facts), template))

    ratings = a["ratings"]
    if ratings:
        top, bottom = ratings[:3], ratings[-3:]
        movers = sorted(ratings, key=lambda r: -(r["trend"] or 0))[:2]
        facts = [f"Strongest: {r['team']} net rating {_signed(r['net'])} points per game" for r in top]
        facts += [f"Weakest: {r['team']} net rating {_signed(r['net'])} points per game" for r in bottom]
        facts += [f"Rising: {r['team']} rating trend {_signed(r['trend'])} over the last 5 games" for r in movers]
        template = ("Strongest sides by rating: " + ", ".join(f"{r['team']} {_signed(r['net'])}" for r in top)
                    + ". Rising fastest: " + ", ".join(f"{r['team']} {_signed(r['trend'])}" for r in movers) + ".")
        sections.append(Section("team-strength", "Team strength", "\n".join(facts), template))

    if a["players"]:
        hot = a["players"][:5]
        facts = [f"{p['player']} ({p['team']}): last 5 games average {p['recent_avg']:.1f} points, "
                 f"season average {p['season_avg']:.1f}" for p in hot]
        facts += [f"Breakout: {p['player']} ({p['team']}) up {p['form_delta']:.1f} points on season average"
                  for p in a["breakouts"][:3]]
        template = "In-form players: " + "; ".join(f"{p['player']} {p['recent_avg']:.1f}" for p in hot) + "."
        sections.append(Section("player-form", "Player form", "\n".join(facts), template))

    for mb in a["matchups"]:
        pr = mb["prediction"]
        h, aw = mb["home"], mb["away"]
        facts = [f"{h} v {aw}: {h} win chance {_pct(pr['home_win_prob'])}, expected margin "
                 f"{_signed(pr['expected_margin'])} points, 80% range {_signed(pr['margin_low'])} to "
                 f"{_signed(pr['margin_high'])}"]
        for e in mb["edges"][:3]:
            leader = h if e["edge"] > 0 else aw
            facts.append(f"{e['stat'].replace('_', ' ')}: {leader} edge of {abs(e['edge']):.1f} per game")
        template = f"{h} {_pct(pr['home_win_prob'])} to beat {aw}, by {_signed(pr['expected_margin'])} points."
        sections.append(Section(f"matchup-{_slug(h)}-v-{_slug(aw)}", f"{h} v {aw}", "\n".join(facts), template))
    return sections


def check_text(text: str, facts: str, known_teams: Sequence[str]) -> list[str]:
    """Problems that block a summary: numbers or clubs not present in ``facts``."""
    allowed = set(NUMBER.findall(facts))
    problems = [f"number {n}" for n in NUMBER.findall(text) if n not in allowed]
    in_text, in_facts = _teams_in(text, known_teams), _teams_in(facts, known_teams)
    problems += [f"team {t}" for t in known_teams if t in in_text and t not in in_facts]
    return list(dict.fromkeys(problems))


def _teams_in(text: str, known_teams: Sequence[str]) -> set[str]:
    """Clubs named in ``text``. Longer names match first, so "North Melbourne" is not "Melbourne"."""
    found: set[str] = set()
    for team in sorted(known_teams, key=len, reverse=True):
        pattern = re.compile(rf"\b{re.escape(team)}\b")
        if pattern.search(text):
            found.add(team)
            text = pattern.sub(" ", text)
    return found


def summarise(a: dict[str, Any], *, model: TextModel | None, retries: int = 1) -> list[Summary]:
    teams = [r["team"] for r in a["ratings"]] + [t["team"] for t in a["outlook"]]
    teams = list(dict.fromkeys(teams))
    out: list[Summary] = []
    for s in build_sections(a):
        rejected: list[str] = []
        text, source = s.template, "template"
        if model is not None:
            prompt = f"Section: {s.title}\nFACTS:\n{s.facts}\n\nWrite the summary."
            for _ in range(retries + 1):
                candidate = model.generate(prompt).strip()
                problems = check_text(candidate, s.facts, teams)
                if candidate and not problems:
                    text, source = candidate, "llm"
                    break
                rejected += problems
        out.append(Summary(id=s.id, title=s.title, text=text, source=source, rejected=list(dict.fromkeys(rejected))))
    return out


def render_summaries(summaries: Sequence[Summary], season: int) -> str:
    llm = sum(s.source == "llm" for s in summaries)
    note = (f"{llm} of {len(summaries)} written by a local model from the Season Lab facts; the rest are templates. "
            "Every number passed a fact check against the analysis.")
    lines = [f"# Season Lab summaries — {season}", "", note, ""]
    for s in summaries:
        lines += [f"## {s.title}", "", s.text, ""]
    return "\n".join(lines).rstrip() + "\n"
