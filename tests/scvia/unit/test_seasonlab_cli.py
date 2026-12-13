"""Season Lab command line: fixture fetch, run, summarise (network mocked)."""

from __future__ import annotations

import json

from supercoach_via.seasonlab import cli
from supercoach_via.seasonlab.ratings import Match

TEAMS = ["Adelaide", "Brisbane Lions", "Carlton", "Collingwood", "Essendon", "Fremantle", "Geelong", "Hawthorn"]


def test_remaining_fixture_skips_played_games_and_stops_at_missing_round() -> None:
    played = [Match("2026-05-01", "10", 2026, "Adelaide", "Carlton", 90, 80)]
    pages = {
        10: {frozenset({"Adelaide", "Carlton"}), frozenset({"Geelong", "Hawthorn"})},
        11: {frozenset({"Sydney", "Essendon"})},
    }
    out = cli.remaining_fixture(played, season=2026, fetch=lambda y, r: pages.get(r))
    assert out == [("Geelong", "Hawthorn"), ("Essendon", "Sydney")]


def test_remaining_fixture_before_round_one_starts_at_round_one() -> None:
    pages = {1: {frozenset({"Adelaide", "Carlton"})}}
    assert cli.remaining_fixture([], season=2027, fetch=lambda y, r: pages.get(r)) == [("Adelaide", "Carlton")]


def test_read_fixture_csv(tmp_path) -> None:
    p = tmp_path / "fx.csv"
    p.write_text("home,away\nGeelong,Carlton\n\nSydney,Essendon\n")
    assert cli.read_fixture_csv(p) == [("Geelong", "Carlton"), ("Sydney", "Essendon")]


def _write_matches(dir_) -> None:
    header = (
        "round_num,venue,date,year,attendance,team_1_team_name,team_1_q1_goals,team_1_q1_behinds,"
        "team_1_q2_goals,team_1_q2_behinds,team_1_q3_goals,team_1_q3_behinds,team_1_final_goals,"
        "team_1_final_behinds,team_2_team_name,team_2_q1_goals,team_2_q1_behinds,team_2_q2_goals,"
        "team_2_q2_behinds,team_2_q3_goals,team_2_q3_behinds,team_2_final_goals,team_2_final_behinds\n"
    )
    rows = [f"1,M.C.G.,2026-03-{i + 1:02d} 19:30,2026,1,{h},0,0,0,0,0,0,{12 + i},5,{a},0,0,0,0,0,0,10,5\n"
            for i, (h, a) in enumerate(zip(TEAMS[::2], TEAMS[1::2], strict=True))]
    (dir_ / "matches_2026.csv").write_text(header + "".join(rows))


def test_main_run_and_summarise_write_outputs(tmp_path) -> None:
    mdir = tmp_path / "matches"
    pdir = tmp_path / "players"
    out = tmp_path / "out"
    mdir.mkdir()
    pdir.mkdir()
    _write_matches(mdir)
    fx = tmp_path / "fx.csv"
    fx.write_text("home,away\nAdelaide,Collingwood\nGeelong,Fremantle\n")
    rc = cli.main(["run", "--season", "2026", "--matches-dir", str(mdir), "--player-dir", str(pdir),
                   "--fixture-csv", str(fx), "--sims", "300", "--cpu", "--out-dir", str(out)])
    assert rc == 0
    analysis = json.loads((out / "season_lab_2026.json").read_text())
    assert analysis["meta"]["remaining_games"] == 2
    assert (out / "season_lab_2026.md").read_text().startswith("# Season Lab")

    rc = cli.main(["summarise", "--analysis", str(out / "season_lab_2026.json"), "--out-dir", str(out)])
    assert rc == 0
    summaries = json.loads((out / "season_lab_2026_summaries.json").read_text())
    assert summaries and all(s["source"] == "template" for s in summaries)
    assert (out / "season_lab_2026_summaries.md").exists()
