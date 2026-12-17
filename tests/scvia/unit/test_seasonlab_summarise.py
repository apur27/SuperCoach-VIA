"""Season Lab: analysis document and summaries (templates first, local model only rewords)."""

from __future__ import annotations

import json
import sys
import types
from datetime import date

import pytest

from supercoach_via.domain.season import parse_stage
from supercoach_via.seasonlab.competition import Fixture, FixtureGame, SeasonInputs
from supercoach_via.seasonlab.ratings import Match
from supercoach_via.seasonlab.report import build_lab, render_markdown
from supercoach_via.seasonlab.summarise import (
    LlamaCppModel,
    build_sections,
    claims,
    rewording_problems,
    summarise,
)

CLUBS = {"syd": "Sydney", "car": "Carlton", "gee": "Geelong", "haw": "Hawthorn", "mel": "Melbourne",
         "nm": "North Melbourne", "ade": "Adelaide", "fre": "Fremantle", "ess": "Essendon", "ric": "Richmond"}
IDS = list(CLUBS)


def _inputs(cutoff: date = date(2026, 4, 1)) -> SeasonInputs:
    results = []
    d = 1
    for i, h in enumerate(IDS):
        for j, a in enumerate(IDS):
            if i < j and (i + j) % 3 == 0:
                results.append(Match(f"2026-03-{d % 28 + 1:02d} 19:30", "1", 2026, h, a, 90 + (j - i), 80))
                d += 1
    top = max(sum(c in (m.home, m.away) for m in results) for c in IDS)
    assert all(sum(c in (m.home, m.away) for m in results) == top for c in IDS)
    rest = [FixtureGame(home=IDS[i], away=IDS[i + 1], stage=parse_stage("2"), date=date(2026, 4, 3))
            for i in range(0, len(IDS), 2)]
    return SeasonInputs(season=2026, results=results, fixture=Fixture.listed(rest, "test fixture"), names=CLUBS,
                        known_clubs=set(IDS), cutoff=cutoff, games_per_club=top + 1,
                        source={"kind": "test"})


@pytest.fixture()
def analysis():
    return build_lab(_inputs(), None, n_sims=400, seed=1, prefer_gpu=False)


def test_build_lab_is_json_ready_and_carries_provenance(analysis) -> None:
    text = json.dumps(analysis, allow_nan=False)
    pv = analysis["provenance"]
    assert pv["cutoff"] == "2026-04-01"
    assert pv["fixture"]["status"] == "complete"
    assert pv["rules"]["finals_format"] == "wildcard_ten"
    assert "UNKNOWN" in pv["audit_scope"] and "2026 only" in pv["audit_scope"]
    assert analysis["outlook"]["status"] == "available"
    assert analysis["players"]["status"] == "unavailable"
    assert analysis["next_stage"]["label"] == "2"
    assert "NaN" not in text


def test_render_markdown_states_units_and_audit(analysis) -> None:
    md = render_markdown(analysis)
    for heading in ("## Premiership outlook", "## Team strength", "## Next stage", "## Limitations"):
        assert heading in md
    assert "## Next stage: round 2" in md
    assert "UNKNOWN" in md
    assert "not official SuperCoach scores" in md


# ---------------------------------------------------------------- the rewording gate

TEMPLATE = "Sydney v Carlton: Sydney win chance 65%, expected margin +12.0 points."
CLUB_NAMES = list(CLUBS.values())


@pytest.mark.parametrize(
    ("candidate", "problem"),
    [
        ("Carlton 65% to beat Sydney, by +12.0 points.", "order"),  # reversed teams
        ("Sydney v Carlton: Sydney 65%, margin -12.0 points.", "claims"),  # wrong sign
        ("Sydney v Carlton: Sydney 65%, margin +12.0 disposals.", "claims"),  # wrong unit
        ("Sydney v Carlton: Sydney 65%, +12.0 points, Carlton's captain is injured.", "unsupported"),  # injury
        ("Sydney v Carlton: Sydney 65%, +12.0 points with Isaac Heeney back.", "name"),  # invented player
        ("Sydney v Carlton: Sydney 65%, +12.0 points, as on 2026-03-01.", "claims"),  # stale/unsourced date
        ("Sydney v Carlton: Sydney 65%, +12.0 points. Geelong lurk.", "claims"),  # extra club
        ("Sydney 65% v Carlton.", "claims"),  # dropped claim
        ("Sydney v Carlton: Sydney 65%, +12.0 points; buy their midfielders.", "unsupported"),
    ],
)
def test_rewording_gate_rejects_changed_or_new_claims(candidate: str, problem: str) -> None:
    problems = rewording_problems(candidate, TEMPLATE, CLUB_NAMES)
    assert problems, candidate
    assert any(problem in p for p in problems), problems


def test_rewording_gate_accepts_same_claims_in_new_words() -> None:
    ok = "Sydney meet Carlton. Sydney have a 65% chance to win and should win by +12.0 points."
    assert rewording_problems(ok, TEMPLATE, CLUB_NAMES) == []


def test_claims_keep_sign_unit_and_order() -> None:
    assert claims(TEMPLATE, CLUB_NAMES) == ["Sydney", "Carlton", "Sydney", "65%", "+12.0 points"]


def test_north_melbourne_is_not_melbourne() -> None:
    assert claims("North Melbourne beat Melbourne", CLUB_NAMES) == ["North Melbourne", "Melbourne"]


# ---------------------------------------------------------------- summarise


class FakeModel:
    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.replies.pop(0) if self.replies else ""


def test_without_model_every_summary_is_the_template(analysis) -> None:
    out = summarise(analysis, model=None)
    sections = {s.id: s for s in build_sections(analysis)}
    assert out and all(s.source == "template" and s.text == sections[s.id].template for s in out)


def test_model_rewording_is_kept_only_when_claims_match(analysis) -> None:
    sections = build_sections(analysis)
    first = sections[0]
    good = first.template.replace("Flag favourites:", "The flag favourites are")
    model = FakeModel([good] + ["Totally new claim: Essendon 99%."] * 10)
    out = summarise(analysis, model=model, retries=0)
    assert out[0].source == "llm" and out[0].text == good
    assert all(s.source == "template" for s in out[1:])
    assert "TEMPLATE" in model.prompts[0]


def test_model_failure_falls_back_to_template(analysis) -> None:
    class Broken:
        def generate(self, prompt: str) -> str:
            raise RuntimeError("model crashed")

    out = summarise(analysis, model=Broken())
    assert all(s.source == "template" for s in out)
    assert any("model error" in r for s in out for r in s.rejected)


def test_completed_season_summary_names_the_premier() -> None:
    inp = _inputs()
    gf = Match("2026-09-26 14:30", "Grand Final", 2026, "fre", "syd", 89, 96)
    inp.results.append(gf)
    inp.cutoff = date(2026, 12, 31)
    a = build_lab(inp, None, n_sims=100, seed=1, prefer_gpu=False)
    s = build_sections(a)[0]
    assert "Sydney won the 2026 premiership" in s.template
    assert "%" not in s.template


def test_withheld_odds_summary_says_why() -> None:
    inp = _inputs()
    inp.fixture = Fixture.missing("fetch failed")
    a = build_lab(inp, None, n_sims=100, seed=1, prefer_gpu=False)
    s = build_sections(a)[0]
    assert "withheld" in s.template and "%" not in s.template


def test_render_summaries_makes_no_blanket_guarantee(analysis) -> None:
    from supercoach_via.seasonlab.summarise import render_summaries

    md = render_summaries(summarise(analysis, model=None), analysis)
    assert "Every number passed" not in md
    assert "template" in md.lower()


def test_llama_cpp_model_loads_lazily(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {}

    class FakeLlama:
        def __init__(self, model_path: str, **kw) -> None:
            calls["path"] = model_path
            calls["kw"] = kw

        def create_chat_completion(self, messages, **kw):
            calls["messages"] = messages
            return {"choices": [{"message": {"content": "  Short summary.  "}}]}

    monkeypatch.setitem(sys.modules, "llama_cpp", types.SimpleNamespace(Llama=FakeLlama))
    m = LlamaCppModel("/models/x.gguf", gpu_layers=-1)
    assert "path" not in calls
    assert m.generate("hello") == "Short summary."
    assert calls["path"] == "/models/x.gguf"
    assert calls["kw"]["n_gpu_layers"] == -1
    assert calls["messages"][-1]["content"] == "hello"


def test_llama_cpp_model_missing_package_has_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "llama_cpp", None)
    with pytest.raises(RuntimeError, match="llama-cpp-python"):
        LlamaCppModel("/models/x.gguf").generate("hi")
