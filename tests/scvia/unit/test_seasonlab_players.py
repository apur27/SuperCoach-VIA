"""Season Lab: player form/value and team matchup edges."""

from __future__ import annotations

import pandas as pd
import pytest

from supercoach_via.seasonlab.matchups import (
    MATCHUP_STATS,
    matchup_breakdown,
    team_game_stats,
    team_profiles,
)
from supercoach_via.seasonlab.player_form import (
    fantasy_points,
    load_season_player_games,
    player_form_table,
)
from supercoach_via.seasonlab.ratings import Match, rate_teams

HEADER = (
    "team,year,games_played,opponent,round,result,jersey_num,kicks,marks,handballs,disposals,goals,behinds,"
    "hit_outs,tackles,rebound_50s,inside_50s,clearances,clangers,free_kicks_for,free_kicks_against,"
    "brownlow_votes,contested_possessions,uncontested_possessions,contested_marks,marks_inside_50,"
    "one_percenters,bounces,goal_assist,percentage_of_game_played,date\n"
)


def _row(team: str, year: int, opp: str, rnd: int, kicks: int, goals: int = 0, date: str | None = None) -> str:
    d = date or f"{year}-04-{rnd:02d}"
    return (
        f"{team},{year},{rnd},{opp},{rnd},W,1,{kicks},2,5,{kicks + 5},{goals},0,0,3,1,4,2,1,1,0,0,6,9,0,0,1,0,0,80,{d}\n"
    )


def test_fantasy_points_uses_public_weights_and_treats_blank_as_zero() -> None:
    df = pd.DataFrame(
        [
            {"kicks": 10, "handballs": 5, "marks": 4, "tackles": 3, "free_kicks_for": 1,
             "free_kicks_against": 1, "hit_outs": 0, "goals": 2, "behinds": 1},
            {"kicks": None, "handballs": 2},
        ]
    )
    pts = fantasy_points(df)
    assert pts.iloc[0] == 30 + 10 + 12 + 12 + 1 - 3 + 0 + 12 + 1
    assert pts.iloc[1] == 4


def test_load_season_player_games_skips_old_files_and_names_players(tmp_path) -> None:
    (tmp_path / "smith_john_01011990_performance_details.csv").write_text(
        HEADER + _row("Geelong", 2025, "Carlton", 1, 10) + _row("Geelong", 2026, "Carlton", 1, 12)
    )
    (tmp_path / "old_timer_01011950_performance_details.csv").write_text(HEADER + _row("Fitzroy", 1975, "Carlton", 1, 5))
    (tmp_path / "notes.txt").write_text("ignore")
    df = load_season_player_games(tmp_path, season=2026)
    assert list(df["player"]) == ["John Smith"]
    assert list(df["year"]) == [2026]
    assert "fantasy" in df.columns


def test_load_season_player_games_empty_dir(tmp_path) -> None:
    df = load_season_player_games(tmp_path, season=2026)
    assert df.empty


def _games(player: str, team: str, kicks: list[int]) -> pd.DataFrame:
    rows = []
    for i, k in enumerate(kicks):
        rows.append({"player": player, "team": team, "year": 2026, "round": str(i + 1), "date": f"2026-04-{i + 1:02d}",
                     "kicks": k, "disposals": k, "goals": 0})
    df = pd.DataFrame(rows)
    df["fantasy"] = df["kicks"] * 3
    return df


def test_player_form_flags_breakout_and_ranks_by_recent_form() -> None:
    df = pd.concat(
        [
            _games("Riser", "Geelong", [5, 5, 5, 5, 5, 5, 20, 22, 24, 25, 26]),
            _games("Steady", "Carlton", [15] * 11),
            _games("Rookie", "Sydney", [30, 30]),
        ]
    )
    table = player_form_table(df, window=5, min_games=5)
    names = [p.player for p in table]
    rookie = next(p for p in table if p.player == "Rookie")  # small samples stay visible
    assert rookie.small_sample is True and rookie.recent_rise is False and rookie.games == 2
    assert names[-1] == "Rookie"  # listed after the players with a full sample
    riser = next(p for p in table if p.player == "Riser")
    steady = next(p for p in table if p.player == "Steady")
    assert riser.recent_rise is True and riser.breakout is True  # breakout kept as a compatible alias
    assert steady.recent_rise is False
    assert riser.last_date == "2026-04-11" and riser.first_date == "2026-04-01"
    assert steady.consistency == pytest.approx(1.0)
    assert riser.recent_avg == pytest.approx(3 * (20 + 22 + 24 + 25 + 26) / 5)
    assert riser.form_delta > 0
    assert names[0] == "Riser"


def test_player_form_table_empty() -> None:
    assert player_form_table(pd.DataFrame(), window=5, min_games=3) == []


def _team_games_df() -> pd.DataFrame:
    rows = []
    for rnd in range(1, 5):
        date = f"2026-04-{rnd:02d}"
        for _ in range(2):
            rows.append({"player": "x", "team": "A", "opponent": "B", "year": 2026, "round": str(rnd), "date": date,
                         **{s: 10 for s in MATCHUP_STATS}})
            rows.append({"player": "y", "team": "B", "opponent": "A", "year": 2026, "round": str(rnd), "date": date,
                         **{s: 5 for s in MATCHUP_STATS}})
    return pd.DataFrame(rows)


def test_team_game_stats_sums_players_per_game() -> None:
    tg = team_game_stats(_team_games_df())
    assert len(tg) == 8
    assert set(tg.loc[tg["team"] == "A", "clearances"]) == {20}


def test_team_profiles_report_for_and_against() -> None:
    prof = team_profiles(team_game_stats(_team_games_df()))
    assert prof["A"]["clearances"]["for"] == pytest.approx(20)
    assert prof["A"]["clearances"]["against"] == pytest.approx(10)
    assert prof["A"]["games"] == 4


def test_matchup_breakdown_favours_stronger_side() -> None:
    prof = team_profiles(team_game_stats(_team_games_df()))
    games = [Match(f"2026-04-{i:02d}", str(i), 2026, "A", "B", 100, 60) for i in range(1, 5)]
    ratings = rate_teams(games, season=2026)
    mb = matchup_breakdown(prof, ratings, "A", "B")
    assert mb.prediction.home_win_prob > 0.5
    assert mb.edges, "expected stat edges"
    assert all(e.edge > 0 for e in mb.edges)
    assert mb.edges[0].stat in MATCHUP_STATS


def test_matchup_breakdown_without_profiles_still_predicts() -> None:
    mb = matchup_breakdown({}, [], "A", "B")
    assert mb.edges == []
    assert mb.prediction.home_win_prob > 0.5  # home ground advantage only


def _snap_rows() -> pd.DataFrame:
    base = {"club_id": "collingwood", "opponent_club_id": "st_kilda", "season": 2026, "stage_type": "regular",
            "kicks": 10, "handballs": 5, "marks": 4, "tackles": 3, "frees_for": 1, "frees_against": 1,
            "hitouts": 0, "goals": 2, "behinds": 1, "disposals": 15, "contested_possessions": 6, "clearances": 4,
            "time_on_ground_pct": 85.0}
    rows = []
    for i in range(6):
        rows.append({**base, "player_id": "legacy:williams_bailey_10101997", "display_name": "Bailey Williams",
                     "match_id": f"m{i}", "stage_label": str(i + 1), "match_date": f"2026-04-{i + 1:02d}"})
        rows.append({**base, "player_id": "legacy:williams_bailey_17042000", "display_name": "Bailey Williams",
                     "club_id": "west_coast", "match_id": f"n{i}", "stage_label": str(i + 1),
                     "match_date": f"2026-04-{i + 1:02d}", "kicks": 20})
    rows.append({**rows[0], "match_id": "f1", "stage_label": "EF", "stage_type": "final", "match_date": "2026-09-05",
                 "kicks": 40})
    return pd.DataFrame(rows)


def test_players_with_the_same_name_stay_separate_by_id() -> None:
    from supercoach_via.seasonlab.player_form import lab_points, prepare_snapshot_games

    df = prepare_snapshot_games(_snap_rows())
    table = player_form_table(df, window=3, min_games=5)
    ids = sorted(p.player_id for p in table)
    assert ids == ["legacy:williams_bailey_10101997", "legacy:williams_bailey_17042000"]
    a = next(p for p in table if p.player_id.endswith("10101997"))
    assert a.club_id == "collingwood" and a.games == 6  # the final is not in the regular-season window
    assert a.finals_games == 1
    assert a.last_date == "2026-09-05"  # last appearance includes finals
    assert lab_points(df).iloc[0] == 30 + 10 + 12 + 12 + 1 - 3 + 0 + 12 + 1


def test_lab_points_are_unavailable_when_a_scoring_stat_is_unrecorded() -> None:
    from supercoach_via.seasonlab.player_form import lab_points, prepare_snapshot_games

    rows = _snap_rows()
    rows.loc[0, "tackles"] = None  # not recorded (null), not zero
    pts = lab_points(prepare_snapshot_games(rows))
    assert pd.isna(pts.iloc[0])
    assert not pd.isna(pts.iloc[1])
