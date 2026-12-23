"""Plain-English Season Lab summaries.

Factual sentences come from deterministic templates built from the analysis. An optional local
model (``llama-cpp-python``, GGUF weights, no hosted API) may only REWORD a template. A rewording
is kept only when :func:`rewording_problems` finds nothing: the same clubs, numbers, signs, units
and dates in the same order as the template, no new capitalised name, and none of the claim
words this data cannot support (injury, selection, price, role, trade advice and so on). Any
model error or rejected rewording falls back to the template. This is a narrow check, not a
guarantee that every sentence is true; the template's numbers come straight from the analysis.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

SYSTEM_PROMPT = (
    "You reword one short AFL summary for footy fans in plain Australian English. Keep every club, "
    "number, sign, unit and date exactly as written and in the same order. Add no new facts, names, "
    "injuries, selections, prices or advice. Reply with the reworded text only."
)
_NUMBER = r"[+-]?\d+(?:\.\d+)?"
_UNIT_WORDS = ("points", "point", "pts", "disposals", "games", "game", "goals", "percentage points", "pp")
_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2} (?:January|February|March|April|May|June|July|August|"
                   r"September|October|November|December) \d{4}\b")
_NUM_UNIT = re.compile(rf"({_NUMBER})(%|\s+(?:{'|'.join(sorted(_UNIT_WORDS, key=len, reverse=True))})\b)?")
#: words for claims this data cannot support
UNSUPPORTED = re.compile(
    r"\b(injur\w*|hamstring|knee|concuss\w*|suspen\w*|omit\w*|dropped|selected|selection|unavailable|available|"
    r"availability|role|price\w*|priced|trade\w*|buy|sell|captain\w*|tag(?:ged|ging)?|supercoach score\w*|"
    r"guarantee\w*|lock|certain\w*)\b",
    re.IGNORECASE,
)


class TextModel(Protocol):
    def generate(self, prompt: str) -> str: ...


@dataclass(frozen=True)
class Section:
    id: str
    title: str
    template: str
    links: dict[str, str] = field(default_factory=dict)  # club/player/match ids the text refers to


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


# ---------------------------------------------------------------- claim extraction


def claims(text: str, clubs: Sequence[str]) -> list[str]:
    """Ordered claim tokens: club names (longest first), dates, and numbers with sign and unit."""
    spans: list[tuple[int, str]] = []
    taken = [False] * len(text)

    def claim(start: int, end: int, token: str) -> None:
        if any(taken[start:end]):
            return
        for i in range(start, end):
            taken[i] = True
        spans.append((start, token))

    for club in sorted(clubs, key=len, reverse=True):
        for m in re.finditer(rf"\b{re.escape(club)}\b", text):
            claim(m.start(), m.end(), club)
    for m in _DATE.finditer(text):
        claim(m.start(), m.end(), m.group(0))
    for m in _NUM_UNIT.finditer(text):
        num, unit = m.group(1), (m.group(2) or "")
        unit = unit.strip()
        claim(m.start(), m.end(), f"{num}{unit}" if unit == "%" else (f"{num} {unit}" if unit else num))
    return [tok for _, tok in sorted(spans)]


def _structure(tokens: Sequence[str], clubs: Sequence[str]) -> tuple[tuple[str, ...], tuple[tuple[str, str], ...]]:
    """Clubs in first-mention order, and each number/date with the club named last before it."""
    club_set = set(clubs)
    order: list[str] = []
    attributed: list[tuple[str, str]] = []
    last = ""
    for tok in tokens:
        if tok in club_set:
            last = tok
            if tok not in order:
                order.append(tok)
        else:
            attributed.append((tok, last))
    return tuple(order), tuple(attributed)


def _names(text: str) -> set[str]:
    """Capitalised words that are not the first word of a sentence."""
    out = set()
    for sentence in re.split(r"(?<=[.!?:;])\s+", text):
        words = re.findall(r"[A-Za-z][\w']*", sentence)
        out |= {w.rstrip("'s") for w in words[1:] if w[0].isupper()}
    return out


def rewording_problems(candidate: str, template: str, clubs: Sequence[str]) -> list[str]:
    """Why a rewording may not replace the template (empty = acceptable)."""
    problems: list[str] = []
    if not candidate.strip():
        return ["empty rewording"]
    got, want = claims(candidate, clubs), claims(template, clubs)
    if _structure(got, clubs) != _structure(want, clubs):
        if sorted(set(got)) == sorted(set(want)):
            problems.append(f"order of clubs and numbers differs: {got} != {want}")
        else:
            problems.append(f"claims differ: {got} != {want}")
    bad = UNSUPPORTED.findall(candidate)
    if bad:
        problems.append(f"unsupported claim words: {sorted({b.lower() for b in bad})}")
    allowed = _names(template) | {w for c in clubs for w in c.split()}
    new_names = sorted(n for n in _names(candidate) - allowed if n not in {"I", "The", "A", "An"})
    if new_names:
        problems.append(f"new name not in the template: {new_names}")
    return problems


# ---------------------------------------------------------------- sections


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.0f}%"


def _signed(x: float | None) -> str:
    return "n/a" if x is None else f"{x:+.1f}"


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def build_sections(a: dict[str, Any]) -> list[Section]:
    clubs: dict[str, str] = a["clubs"]
    o = a["outlook"]
    season = a["meta"]["season"]
    through = a["provenance"]["data_through"]
    sections: list[Section] = []

    def name(cid: str) -> str:
        return clubs.get(cid, cid)

    if o["status"] == "completed":
        p, r = o["premier"], o["runner_up"]
        text = f"{p['name']} won the {season} premiership"
        gf = o.get("grand_final")
        if gf:
            ps, rs = ((gf["home_score"], gf["away_score"]) if gf["home"] == p["club_id"]
                      else (gf["away_score"], gf["home_score"]))
            text += f", beating {r['name']} {ps} to {rs} in the Grand Final on {gf['date']}"
        text += ". The season is complete, so no odds are shown."
        sections.append(Section("season-outlook", "Premiership outlook", text, {"premier": p["club_id"]}))
    elif o["status"] == "unavailable":
        text = f"Season odds are withheld: {o['reason']}."
        if through:
            text += f" The ladder uses recorded results to {through}."
        sections.append(Section("season-outlook", "Premiership outlook", text))
    else:
        live = [t for t in o["teams"] if not t["eliminated"]]
        fav = sorted(live, key=lambda t: -(t["premiership_prob"] or 0))[:4]
        prefix = "Hypothetical replay. " if o["status"] == "hypothetical_replay" else ""
        text = prefix + "Flag favourites: " + "; ".join(f"{t['name']} {_pct(t['premiership_prob'])}" for t in fav)
        text += f". Odds use results before {a['provenance']['cutoff']}."
        sections.append(Section("season-outlook", "Premiership outlook", text))

    ratings = a["ratings"]
    if ratings:
        top = ratings[:3]
        text = ("Strongest sides by rating: " + ", ".join(f"{r['name']} {_signed(r['net'])}" for r in top)
                + " points per game against an average side.")
        sections.append(Section("team-strength", "Team strength", text))

    pl = a["players"]
    if pl["status"] == "available" and pl["in_form"]:
        rows = {r["player_id"] or r["player"]: r for r in pl["rows"]}
        hot = [rows[i] for i in pl["in_form"][:5]]
        text = ("Highest Lab points over the last 5 regular-season games: "
                + "; ".join(f"{p['player']} {p['recent_avg']:.1f}" for p in hot)
                + ". Lab points are not SuperCoach scores.")
        sections.append(Section("player-form", "Player form", text, {p["player"]: p["player_id"] for p in hot}))

    for g in a["next_stage"]["games"]:
        pr = g["prediction"]
        h, aw = g["home_name"], g["away_name"]
        text = (f"{h} v {aw}: {h} win chance {_pct(pr['home_win_prob'])}, expected margin "
                f"{_signed(pr['expected_margin'])} points.")
        if not g["home_order_known"]:
            text += " Home order is unknown, so no home advantage is applied."
        sections.append(Section(f"match-{_slug(h)}-v-{_slug(aw)}", f"{h} v {aw}", text,
                                {"match_id": g["match_id"] or ""}))
    _ = name
    return sections


def summarise(a: dict[str, Any], *, model: TextModel | None, retries: int = 1) -> list[Summary]:
    club_names = list(a["clubs"].values())
    out: list[Summary] = []
    for s in build_sections(a):
        rejected: list[str] = []
        text, source = s.template, "template"
        if model is not None:
            prompt = f"TEMPLATE:\n{s.template}\n\nReword the TEMPLATE."
            for _ in range(retries + 1):
                try:
                    candidate = model.generate(prompt).strip()
                except Exception as exc:  # noqa: BLE001 - any model failure falls back to the template
                    rejected.append(f"model error: {type(exc).__name__}")
                    break
                problems = rewording_problems(candidate, s.template, club_names)
                if not problems:
                    text, source = candidate, "llm"
                    break
                rejected += problems
        out.append(Summary(id=s.id, title=s.title, text=text, source=source, rejected=list(dict.fromkeys(rejected))))
    return out


def render_summaries(summaries: Sequence[Summary], a: dict[str, Any]) -> str:
    pv = a["provenance"]
    llm = sum(s.source == "llm" for s in summaries)
    note = (f"Factual sentences are templates built from the Season Lab analysis (results before {pv['cutoff']}). "
            f"{llm} of {len(summaries)} were reworded by a local model; a rewording is kept only when its clubs, "
            "numbers, signs, units and dates match the template. This is a narrow check, not a guarantee.")
    lines = [f"# Season Lab summaries — {a['meta']['season']}", "", note, "", f"> {pv['audit_scope']}", ""]
    for s in summaries:
        lines += [f"## {s.title}", "", s.text, ""]
    return "\n".join(lines).rstrip() + "\n"
