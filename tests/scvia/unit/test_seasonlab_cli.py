"""Season Lab command line: run and summarise on local CSV fixtures (no network)."""

from __future__ import annotations

import json

import pytest

from supercoach_via.seasonlab import cli

CLUBS = ["Adelaide", "Brisbane Lions", "Carlton", "Collingwood", "Essendon", "Fremantle", "Geelong", "Hawthorn",
         "Gold Coast", "Greater Western Sydney", "Melbourne", "North Melbourne", "Port Adelaide", "Richmond",
         "St Kilda", "Sydney", "West Coast", "Western Bulldogs"]
HEADER = (
    "round_num,venue,date,year,attendance,team_1_team_name,team_1_q1_goals,team_1_q1_behinds,"
    "team_1_q2_goals,team_1_q2_behinds,team_1_q3_goals,team_1_q3_behinds,team_1_final_goals,"
    "team_1_final_behinds,team_2_team_name,team_2_q1_goals,team_2_q1_behinds,team_2_q2_goals,"
    "team_2_q2_behinds,team_2_q3_goals,team_2_q3_behinds,team_2_final_goals,team_2_final_behinds\n"
)


def _write_round_one(mdir) -> None:
    rows = [f"1,M.C.G.,2026-03-{i + 1:02d} 19:30,2026,1,{h},0,0,0,0,0,0,{12 + i},5,{a},0,0,0,0,0,0,10,5\n"
            for i, (h, a) in enumerate(zip(CLUBS[::2], CLUBS[1::2], strict=True))]
    (mdir / "matches_2026.csv").write_text(HEADER + "".join(rows))


@pytest.fixture()
def mdir(tmp_path):
    d = tmp_path / "matches"
    d.mkdir()
    _write_round_one(d)
    return d


def test_run_with_a_fixture_csv_writes_json_markdown_and_provenance(tmp_path, mdir) -> None:
    fx = tmp_path / "fx.csv"
    fx.write_text("home,away\nAdelaide,Collingwood\nGeelong,Fremantle\n")
    out = tmp_path / "out"
    rc = cli.main(["run", "--season", "2026", "--matches-dir", str(mdir), "--fixture-csv", str(fx),
                   "--cutoff", "2026-04-01", "--sims", "300", "--cpu", "--out-dir", str(out)])
    assert rc == 0
    a = json.loads((out / "season_lab_2026.json").read_text())
    assert a["schema"] == "seasonlab/2"
    assert a["provenance"]["cutoff"] == "2026-04-01"
    assert a["provenance"]["input"]["sha256"].startswith("sha256:")
    assert a["outlook"]["meta"]["remaining_games"] == 2
    # Two games cannot complete a 23-game season: odds are withheld, the ladder stays.
    assert a["outlook"]["status"] == "unavailable"
    assert len(a["outlook"]["ladder"]) == 18
    assert a["players"]["status"] == "unavailable"
    assert (out / "season_lab_2026.md").read_text().startswith("# Season Lab")


def test_run_without_a_fixture_withholds_odds(tmp_path, mdir) -> None:
    out = tmp_path / "out"
    assert cli.main(["run", "--season", "2026", "--matches-dir", str(mdir), "--cutoff", "2026-04-01",
                     "--sims", "100", "--cpu", "--out-dir", str(out)]) == 0
    a = json.loads((out / "season_lab_2026.json").read_text())
    assert a["outlook"]["fixture_status"] == "missing"
    assert a["outlook"]["status"] == "unavailable"


def test_run_scraped_fixture_failure_is_not_a_completed_season(tmp_path, mdir, monkeypatch) -> None:
    def broken(season, rnd):
        raise ValueError("page layout changed")

    monkeypatch.setattr(cli, "_afltables_fetch", lambda: broken)
    out = tmp_path / "out"
    assert cli.main(["run", "--season", "2026", "--matches-dir", str(mdir), "--fixture", "afltables",
                     "--cutoff", "2026-04-01", "--sims", "100", "--cpu", "--out-dir", str(out)]) == 0
    a = json.loads((out / "season_lab_2026.json").read_text())
    assert a["outlook"]["phase"] != "completed"
    assert a["outlook"]["fixture_status"] == "missing"
    assert "fetch failed" in a["provenance"]["fixture"]["source"]


def test_summarise_writes_template_summaries_without_a_model(tmp_path, mdir) -> None:
    out = tmp_path / "out"
    cli.main(["run", "--season", "2026", "--matches-dir", str(mdir), "--cutoff", "2026-04-01",
              "--sims", "100", "--cpu", "--out-dir", str(out)])
    rc = cli.main(["summarise", "--analysis", str(out / "season_lab_2026.json"), "--out-dir", str(out)])
    assert rc == 0
    summaries = json.loads((out / "season_lab_2026_summaries.json").read_text())
    assert summaries and all(s["source"] == "template" for s in summaries)
    md = (out / "season_lab_2026_summaries.md").read_text()
    assert "not a guarantee" in md
