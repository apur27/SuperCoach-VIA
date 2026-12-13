"""Season Lab: analysis report and local-LLM summaries with a number/name gate."""

from __future__ import annotations

import json
import sys
import types

import pytest

from supercoach_via.seasonlab.report import build_analysis, render_markdown
from supercoach_via.seasonlab.summarise import (
    LlamaCppModel,
    build_sections,
    check_text,
    summarise,
)

HEADER = (
    "round_num,venue,date,year,attendance,team_1_team_name,team_1_q1_goals,team_1_q1_behinds,"
    "team_1_q2_goals,team_1_q2_behinds,team_1_q3_goals,team_1_q3_behinds,team_1_final_goals,"
    "team_1_final_behinds,team_2_team_name,team_2_q1_goals,team_2_q1_behinds,team_2_q2_goals,"
    "team_2_q2_behinds,team_2_q3_goals,team_2_q3_behinds,team_2_final_goals,team_2_final_behinds\n"
)
TEAMS = ["Adelaide", "Brisbane Lions", "Carlton", "Collingwood", "Essendon", "Fremantle", "Geelong", "Hawthorn",
         "Melbourne", "Sydney"]


@pytest.fixture()
def analysis(tmp_path):
    mdir = tmp_path / "matches"
    mdir.mkdir()
    rows = []
    rnd = 1
    for i, h in enumerate(TEAMS):
        for j, a in enumerate(TEAMS):
            if i < j:
                rows.append(f"{rnd},M.C.G.,2026-03-{(rnd % 27) + 1:02d} 19:30,2026,1,{h},0,0,0,0,0,0,"
                            f"{14 + (j - i)},8,{a},0,0,0,0,0,0,12,10\n")
                rnd = rnd % 20 + 1
    (mdir / "matches_2026.csv").write_text(HEADER + "".join(rows))
    pdir = tmp_path / "players"
    pdir.mkdir()
    return build_analysis(
        matches_dir=mdir,
        player_dir=pdir,
        season=2026,
        fixture=[("Adelaide", "Sydney"), ("Geelong", "Carlton")],
        n_sims=500,
        seed=1,
        prefer_gpu=False,
    )


def test_build_analysis_is_json_ready(analysis) -> None:
    text = json.dumps(analysis)
    assert analysis["meta"]["season"] == 2026
    assert analysis["meta"]["backend"] == "numpy-cpu"
    assert len(analysis["ratings"]) == len(TEAMS)
    assert len(analysis["outlook"]) == len(TEAMS)
    assert len(analysis["matchups"]) == 2
    assert analysis["players"] == []
    assert "NaN" not in text and "Infinity" not in text


def test_render_markdown_has_core_sections(analysis) -> None:
    md = render_markdown(analysis)
    for heading in ("## Premiership outlook", "## Team strength", "## Next round"):
        assert heading in md
    assert "Adelaide" in md


def test_build_sections_cover_outlook_and_matchups(analysis) -> None:
    sections = build_sections(analysis)
    ids = [s.id for s in sections]
    assert ids[0] == "season-outlook"
    assert "matchup-adelaide-v-sydney" in ids
    assert all(s.facts for s in sections)


def test_check_text_accepts_fact_numbers_and_rejects_new_ones() -> None:
    facts = "Geelong: premiership chance 31%, rating +12.4, top 8 chance 98%. Season 2026."
    assert check_text("Geelong sit at 31% for the flag with a rating of +12.4 in 2026.", facts, TEAMS) == []
    problems = check_text("Geelong has a 45% chance and beat Carlton.", facts, TEAMS)
    assert "number 45" in problems
    assert "team Carlton" in problems


class FakeModel:
    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.replies.pop(0)


def test_summarise_without_model_uses_template_that_passes_gate(analysis) -> None:
    out = summarise(analysis, model=None)
    assert out
    for s in out:
        assert s.source == "template"
        section = next(x for x in build_sections(analysis) if x.id == s.id)
        assert check_text(s.text, section.facts, TEAMS) == []


def test_summarise_keeps_llm_text_that_passes(analysis) -> None:
    sections = build_sections(analysis)
    model = FakeModel(["A tight season."] * len(sections))
    out = summarise(analysis, model=model)
    assert all(s.source == "llm" for s in out)
    assert "FACTS" in model.prompts[0]


def test_summarise_retries_then_falls_back_on_invented_numbers(analysis) -> None:
    sections = build_sections(analysis)
    bad = "They will win by 987 points."
    model = FakeModel([bad, bad] + ["Fine."] * len(sections))
    out = summarise(analysis, model=model, retries=1)
    assert out[0].source == "template"
    assert "number 987" in out[0].rejected
    assert out[1].source == "llm"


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


def test_check_text_does_not_confuse_north_melbourne_with_melbourne() -> None:
    teams = ["Melbourne", "North Melbourne"]
    assert check_text("Melbourne are strong.", "North Melbourne rating +1.0", teams) == ["team Melbourne"]
    assert check_text("North Melbourne are strong.", "North Melbourne rating +1.0", teams) == []
