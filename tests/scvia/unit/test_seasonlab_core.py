"""Season Lab core: compute backend, team ratings and season Monte Carlo."""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest

from supercoach_via.seasonlab import backend
from supercoach_via.seasonlab.ratings import (
    Match,
    load_matches_csv,
    predict,
    rate_teams,
)
from supercoach_via.seasonlab.simulate import (
    current_ladder,
    simulate_season,
)

# ---------------------------------------------------------------- backend


def test_backend_falls_back_to_numpy_without_cupy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "cupy", None)  # import cupy -> ImportError
    xp, name = backend.get_array_module(prefer_gpu=True)
    assert xp is np
    assert name == "numpy-cpu"


def test_backend_falls_back_when_no_cuda_device(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_devices() -> int:
        raise RuntimeError("cudaErrorNoDevice")

    fake = types.SimpleNamespace(cuda=types.SimpleNamespace(runtime=types.SimpleNamespace(getDeviceCount=no_devices)))
    monkeypatch.setitem(sys.modules, "cupy", fake)
    xp, name = backend.get_array_module(prefer_gpu=True)
    assert xp is np
    assert name == "numpy-cpu"


def test_backend_uses_cupy_when_a_device_exists(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = types.SimpleNamespace(cuda=types.SimpleNamespace(runtime=types.SimpleNamespace(getDeviceCount=lambda: 1)))
    monkeypatch.setitem(sys.modules, "cupy", fake)
    xp, name = backend.get_array_module(prefer_gpu=True)
    assert xp is fake
    assert name == "cupy-cuda"


def test_backend_respects_cpu_request(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = types.SimpleNamespace(cuda=types.SimpleNamespace(runtime=types.SimpleNamespace(getDeviceCount=lambda: 1)))
    monkeypatch.setitem(sys.modules, "cupy", fake)
    xp, _ = backend.get_array_module(prefer_gpu=False)
    assert xp is np


def test_to_numpy_passes_numpy_through() -> None:
    a = np.arange(3)
    assert backend.to_numpy(a) is a


# ---------------------------------------------------------------- ratings


def _m(d: str, rnd: str, home: str, away: str, hs: int, as_: int) -> Match:
    return Match(date=d, round=rnd, year=int(d[:4]), home=home, away=away, home_score=hs, away_score=as_)


def test_strong_team_rates_above_weak_team() -> None:
    games = [_m(f"2026-03-{i + 1:02d}", str(i + 1), "Strong", "Weak", 110, 60) for i in range(10)]
    games += [_m(f"2026-04-{i + 1:02d}", str(i + 11), "Weak", "Strong", 55, 100) for i in range(10)]
    ratings = {r.team: r for r in rate_teams(games, season=2026)}
    assert ratings["Strong"].net > ratings["Weak"].net
    assert ratings["Strong"].attack > 0 > ratings["Weak"].attack
    assert ratings["Strong"].games == 20


def test_ratings_regress_toward_mean_between_seasons() -> None:
    games = [_m(f"2025-04-{i + 1:02d}", str(i + 1), "A", "B", 120, 50) for i in range(15)]
    end_2025 = {r.team: r.net for r in rate_teams(games, season=2025)}
    start_2026 = {r.team: r.net for r in rate_teams(games, season=2026)}
    assert abs(start_2026["A"]) < abs(end_2025["A"])
    assert start_2026["A"] > 0


def test_predict_is_symmetric_and_bounded() -> None:
    games = [_m(f"2026-03-{i + 1:02d}", str(i + 1), "A", "B", 100, 70) for i in range(8)]
    ratings = rate_teams(games, season=2026)
    p = predict(ratings, "A", "B", neutral=True)
    q = predict(ratings, "B", "A", neutral=True)
    assert 0.5 < p.home_win_prob < 1.0
    assert p.home_win_prob + q.home_win_prob == pytest.approx(1.0)
    assert p.margin_low < p.expected_margin < p.margin_high


def test_predict_unknown_team_is_average() -> None:
    p = predict([], "New Club", "Other Club", neutral=True)
    assert p.home_win_prob == pytest.approx(0.5)


def test_rate_teams_empty_input() -> None:
    assert rate_teams([], season=2026) == []


def test_load_matches_csv_parses_scores_and_skips_unplayed(tmp_path) -> None:
    header = (
        "round_num,venue,date,year,attendance,team_1_team_name,team_1_q1_goals,team_1_q1_behinds,"
        "team_1_q2_goals,team_1_q2_behinds,team_1_q3_goals,team_1_q3_behinds,team_1_final_goals,"
        "team_1_final_behinds,team_2_team_name,team_2_q1_goals,team_2_q1_behinds,team_2_q2_goals,"
        "team_2_q2_behinds,team_2_q3_goals,team_2_q3_behinds,team_2_final_goals,team_2_final_behinds\n"
    )
    row = "1,M.C.G.,2026-03-05 19:30,2026,1,Sydney,0,0,0,0,0,0,20,12,Carlton,0,0,0,0,0,0,10,9\n"
    blank = "2,M.C.G.,2026-03-12 19:30,2026,,Sydney,,,,,,,,,Carlton,,,,,,,,\n"
    (tmp_path / "matches_2026.csv").write_text(header + row + blank)
    games = load_matches_csv(tmp_path, years=[2026])
    assert len(games) == 1
    g = games[0]
    assert (g.home, g.away, g.home_score, g.away_score) == ("Sydney", "Carlton", 132, 69)
    assert g.round == "1"


def test_load_matches_csv_missing_year_is_empty(tmp_path) -> None:
    assert load_matches_csv(tmp_path, years=[1999]) == []


# ---------------------------------------------------------------- ladder + simulation


def test_current_ladder_counts_only_home_and_away_rounds() -> None:
    games = [
        _m("2026-03-01", "1", "A", "B", 100, 50),
        _m("2026-03-08", "2", "B", "A", 80, 80),
        _m("2026-09-01", "Grand Final", "A", "B", 90, 60),
    ]
    ladder = {row["team"]: row for row in current_ladder(games, season=2026)}
    assert ladder["A"]["points"] == 6
    assert ladder["B"]["points"] == 2
    assert ladder["A"]["played"] == 2
    assert ladder["A"]["percentage"] == pytest.approx(100 * 180 / 130)


def _league(n: int = 10) -> list[Match]:
    teams = [f"T{i}" for i in range(n)]
    games: list[Match] = []
    day = 1
    for i, h in enumerate(teams):
        for j, a in enumerate(teams):
            if i < j:
                games.append(_m(f"2026-03-{(day % 28) + 1:02d}", "1", h, a, 80 + 4 * (j - i), 80))
                day += 1
    return games


def test_simulation_probabilities_are_consistent() -> None:
    played = _league()
    remaining = [("T0", "T9"), ("T1", "T8"), ("T2", "T7"), ("T3", "T6"), ("T4", "T5")]
    result = simulate_season(played, remaining, season=2026, n_sims=4000, seed=7, prefer_gpu=False)
    teams = {t.team: t for t in result.teams}
    assert result.backend == "numpy-cpu"
    assert result.n_sims == 4000
    assert sum(t.top8_prob for t in result.teams) == pytest.approx(8.0, abs=1e-6)
    assert sum(t.top4_prob for t in result.teams) == pytest.approx(4.0, abs=1e-6)
    assert sum(t.premiership_prob for t in result.teams) == pytest.approx(1.0, abs=1e-6)
    assert sum(t.minor_premiership_prob for t in result.teams) == pytest.approx(1.0, abs=1e-6)
    assert teams["T0"].top8_prob >= teams["T9"].top8_prob
    assert teams["T0"].premiership_prob > teams["T9"].premiership_prob


def test_simulation_is_reproducible_with_seed() -> None:
    played = _league(8)
    remaining = [("T0", "T1"), ("T2", "T3")]
    kw = {"season": 2026, "n_sims": 500, "seed": 3, "prefer_gpu": False, "finals_format": "final_eight"}
    a = simulate_season(played, remaining, **kw)
    b = simulate_season(played, remaining, **kw)
    assert [t.premiership_prob for t in a.teams] == [t.premiership_prob for t in b.teams]


def test_simulation_with_no_remaining_games_locks_ladder() -> None:
    played = _league(9)
    result = simulate_season(played, [], season=2026, n_sims=200, seed=1, prefer_gpu=False,
                             finals_format="final_eight")
    probs = sorted((t.top8_prob for t in result.teams), reverse=True)
    assert probs == [1.0] * 8 + [0.0]


def test_simulation_rejects_too_few_teams_for_finals() -> None:
    played = _league(5)
    with pytest.raises(ValueError, match="at least 8 teams"):
        simulate_season(played, [], season=2026, n_sims=10, seed=1, prefer_gpu=False, finals_format="final_eight")
    with pytest.raises(ValueError, match="at least 10 teams"):  # 2026 rule: ten clubs qualify
        simulate_season(played, [], season=2026, n_sims=10, seed=1, prefer_gpu=False)


def test_simulation_rejects_unknown_fixture_team() -> None:
    with pytest.raises(ValueError, match="Unknown team"):
        simulate_season(_league(8), [("T0", "Nobody")], season=2026, n_sims=10, seed=1, prefer_gpu=False,
                        finals_format="final_eight")
