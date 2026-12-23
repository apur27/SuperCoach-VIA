"""Season Lab competition model: season rules, finals, entrants, fixture integrity, coverage, cutoff.

Every case here failed on the reviewed branch (dfaeea66): a finished season was resimulated, the
2026 wildcard round was ignored, Opening Round rejected clubs yet to play, the next nine pairs
were treated as one round, and an empty preseason fixture produced a locked ladder.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from supercoach_via.domain.season import parse_stage, season_rules
from supercoach_via.seasonlab.competition import (
    Fixture,
    FixtureError,
    FixtureGame,
    SeasonInputs,
    assess,
    load_csv_inputs,
    load_snapshot_inputs,
    read_fixture_csv,
)
from supercoach_via.seasonlab.finals import FinalsMismatchError, resolve_bracket
from supercoach_via.seasonlab.ratings import Match
from supercoach_via.seasonlab.simulate import season_outlook, simulate_season

CLUBS = [f"c{i:02d}" for i in range(1, 19)]


def _m(d: str, rnd: str, home: str, away: str, hs: int, as_: int, *, neutral: bool = False) -> Match:
    return Match(date=d, round=rnd, year=int(d[:4]), home=home, away=away, home_score=hs, away_score=as_,
                 neutral=neutral)


def _season(n_clubs: int = 18, rounds: int = 3, year: int = 2026, start_day: int = 1) -> list[Match]:
    """Round robin slices: club i beats club j when i < j, by a margin that grows with the gap."""
    clubs = CLUBS[:n_clubs]
    out: list[Match] = []
    for r in range(rounds):
        rot = clubs[:1] + clubs[1:][r:] + clubs[1:][:r]
        for k in range(n_clubs // 2):
            a, b = rot[k], rot[-1 - k]
            hi, lo = sorted((a, b))
            out.append(_m(f"{year}-03-{start_day + 7 * r:02d} 19:30", str(r + 1), hi, lo,
                          80 + 2 * (int(lo[1:]) - int(hi[1:])), 70))
    return out


def _inputs(results: list[Match], fixture: Fixture, *, season: int = 2026, games_per_club: int | None = None,
            clubs: list[str] | None = None) -> SeasonInputs:
    return SeasonInputs(
        season=season,
        results=results,
        fixture=fixture,
        names={c: c.upper() for c in (clubs or CLUBS)},
        known_clubs=set(clubs or CLUBS),
        cutoff=date(season, 12, 31),
        games_per_club=games_per_club,
    )


# ---------------------------------------------------------------- season rules (one table)


def test_season_rules_cover_final_eight_and_2026_wildcard() -> None:
    assert season_rules(2025).finals_format == "final_eight"
    assert season_rules(2025).finals_qualifiers == 8
    assert season_rules(2026).finals_format == "wildcard_ten"
    assert season_rules(2026).finals_qualifiers == 10
    assert season_rules(2026).games_per_club == 23
    assert season_rules(1995).finals_format is None  # McIntyre system: not supported
    assert season_rules(2031).finals_format is None  # not confirmed: unavailable


def test_season_rules_agree_with_team_analytics_finals_places() -> None:
    from supercoach_via.analytics.teams import FINALS_PLACES_RULES

    for season in range(2000, 2026):
        rule = next(n for lo, hi, n in FINALS_PLACES_RULES if lo <= season <= hi)
        assert season_rules(season).finals_qualifiers == rule


# ---------------------------------------------------------------- finals brackets


SEEDS = [f"s{i}" for i in range(1, 11)]


@pytest.mark.parametrize(
    ("wf1_winner", "wf2_winner", "ef1_opponent", "ef2_opponent"),
    [
        ("s7", "s8", "s8", "s7"),
        ("s7", "s9", "s9", "s7"),
        ("s10", "s8", "s10", "s8"),
        ("s10", "s9", "s10", "s9"),
    ],
)
def test_wildcard_round_pairs_fifth_with_lower_ranked_winner(wf1_winner, wf2_winner, ef1_opponent, ef2_opponent):
    losers = {"s7": "s10", "s10": "s7", "s8": "s9", "s9": "s8"}
    results = {"wf": [(wf1_winner, losers[wf1_winner]), (wf2_winner, losers[wf2_winner])]}
    slots = {s.slot: s for s in resolve_bracket("wildcard_ten", SEEDS, results)}
    assert (slots["wf1"].a, slots["wf1"].b) == ("s7", "s10")
    assert (slots["wf2"].a, slots["wf2"].b) == ("s8", "s9")
    assert (slots["ef1"].a, slots["ef1"].b) == ("s5", ef1_opponent)
    assert (slots["ef2"].a, slots["ef2"].b) == ("s6", ef2_opponent)
    assert (slots["qf1"].a, slots["qf1"].b) == ("s1", "s4")
    assert slots["gf"].a is None  # undecided


def test_wildcard_with_one_completed_game_leaves_elimination_finals_open() -> None:
    slots = {s.slot: s for s in resolve_bracket("wildcard_ten", SEEDS, {"wf": [("s10", "s7")]})}
    assert slots["wf1"].winner == "s10"
    assert slots["wf2"].winner is None
    assert slots["ef1"].b is None and slots["ef2"].b is None


def test_final_eight_bracket_is_unchanged() -> None:
    slots = {s.slot: s for s in resolve_bracket("final_eight", SEEDS[:8], {})}
    assert [(slots[k].a, slots[k].b) for k in ("qf1", "qf2", "ef1", "ef2")] == [
        ("s1", "s4"), ("s2", "s3"), ("s5", "s8"), ("s6", "s7")]


def test_result_that_does_not_fit_the_rule_is_rejected() -> None:
    with pytest.raises(FinalsMismatchError):
        resolve_bracket("wildcard_ten", SEEDS, {"wf": [("s7", "s9")]})


# ---------------------------------------------------------------- real 2026 data (repository CSVs)

REPO = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def real_2026() -> SeasonInputs:
    return load_csv_inputs(REPO / "data" / "matches", season=2026, fixture=Fixture.missing("test"),
                           cutoff=date(2026, 12, 31))


def test_completed_2026_season_shows_recorded_premier(real_2026: SeasonInputs) -> None:
    state = assess(real_2026)
    assert state.phase == "completed"
    assert state.premier == "brisbane_lions"
    assert state.runner_up == "fremantle"
    out = season_outlook(real_2026, n_sims=2000, seed=1, prefer_gpu=False)
    assert out["status"] == "completed"
    assert out["premier"]["club_id"] == "brisbane_lions"
    assert out["teams"] == []  # nothing is resimulated


def test_2026_finals_followed_the_wildcard_rule_including_carltons_upset(real_2026: SeasonInputs) -> None:
    state = assess(real_2026)
    slots = {s.slot: s for s in state.bracket}
    assert (slots["wf1"].a, slots["wf1"].b, slots["wf1"].winner) == ("melbourne", "carlton", "carlton")
    assert (slots["wf2"].a, slots["wf2"].b, slots["wf2"].winner) == ("western_bulldogs", "collingwood",
                                                                      "western_bulldogs")
    assert (slots["ef1"].a, slots["ef1"].b) == ("geelong", "carlton")  # 5th v lower-ranked winner (10th)
    assert (slots["ef2"].a, slots["ef2"].b) == ("adelaide", "western_bulldogs")
    assert slots["gf"].winner == "brisbane_lions"


def test_mid_finals_cutoff_keeps_results_and_advances_only_survivors() -> None:
    inputs = load_csv_inputs(REPO / "data" / "matches", season=2026, fixture=Fixture.missing("test"),
                             cutoff=date(2026, 9, 6))  # after week 1 of the main finals
    state = assess(inputs)
    assert state.phase == "finals"
    out = season_outlook(inputs, n_sims=4000, seed=2, prefer_gpu=False)
    assert out["status"] == "available"
    flag = {t["club_id"]: t["premiership_prob"] for t in out["teams"]}
    assert sum(flag.values()) == pytest.approx(1.0)
    for out_club in ("melbourne", "collingwood", "carlton", "western_bulldogs", "st_kilda", "essendon"):
        assert flag[out_club] == 0.0
    for alive in ("fremantle", "hawthorn", "sydney", "brisbane_lions", "geelong", "adelaide"):
        assert flag[alive] > 0.0
    elim = {t["club_id"]: t["eliminated"] for t in out["teams"]}
    assert elim["carlton"] and elim["melbourne"] and not elim["fremantle"]


def test_hypothetical_replay_is_labelled_separately(real_2026: SeasonInputs) -> None:
    out = season_outlook(real_2026, n_sims=500, seed=1, prefer_gpu=False, replay_completed=True)
    assert out["status"] == "hypothetical_replay"
    assert out["premier"]["club_id"] == "brisbane_lions"
    assert out["teams"]


# ---------------------------------------------------------------- Opening Round and entrants


def test_opening_round_includes_clubs_yet_to_play() -> None:
    history = _season(rounds=3, year=2025)
    opening = _season(rounds=1, year=2026)[:5]  # five games only
    fixture_games = [FixtureGame(home=m.home, away=m.away, stage=parse_stage(str(r)))
                     for r, chunk in ((2, _season(rounds=2, year=2026)[9:]),) for m in chunk]
    # the four clubs idle in the Opening Round play each other in round 1 (source label "1")
    played = {c for m in opening for c in (m.home, m.away)}
    idle = [c for c in CLUBS if c not in played]
    fixture_games += [FixtureGame(home=idle[i], away=idle[-1 - i], stage=parse_stage("1"))
                      for i in range(len(idle) // 2)]
    inputs = _inputs(history + opening, Fixture.listed(fixture_games, "test"))
    state = assess(inputs)
    assert len(state.entrants) == 18
    assert set(idle) <= set(state.entrants)
    out = simulate_season(history + opening, state.remaining, season=2026, n_sims=200, seed=1, prefer_gpu=False,
                          entrants=state.entrants)
    assert {t.team for t in out.teams} == set(CLUBS)


def test_fixture_with_unknown_club_is_rejected() -> None:
    fx = Fixture.listed([FixtureGame(home="c01", away="nobody", stage=parse_stage("4"))], "test")
    with pytest.raises(FixtureError, match="nobody"):
        assess(_inputs(_season(), fx))


def test_historical_clubs_are_not_entrants() -> None:
    history = [*_season(rounds=2, year=2025), _m("2025-03-30 19:30", "4", "c01", "fitzroy", 90, 60)]
    fx = Fixture.listed([FixtureGame(home=a, away=b, stage=parse_stage("1"))
                         for a, b in zip(CLUBS[::2], CLUBS[1::2], strict=True)], "test")
    state = assess(_inputs(history, fx, clubs=[*CLUBS, "fitzroy"]))
    assert "fitzroy" not in state.entrants


# ---------------------------------------------------------------- fixture integrity


def test_next_stage_is_the_real_next_round_not_nine_pairs() -> None:
    played = _season(rounds=1)
    r2 = [FixtureGame(home=m.home, away=m.away, stage=parse_stage("2"), date=date(2026, 3, 8))
          for m in _season(rounds=2)[9:]][:7]  # a round with byes: 7 games
    r3 = [FixtureGame(home=m.home, away=m.away, stage=parse_stage("3"), date=date(2026, 3, 15))
          for m in _season(rounds=3)[18:]]
    state = assess(_inputs(played, Fixture.listed(r2 + r3, "test")))
    assert state.next_stage_label == "2"
    assert len(state.next_stage) == 7
    clubs = [c for g in state.next_stage for c in (g.home, g.away)]
    assert len(clubs) == len(set(clubs))  # nobody twice


def test_partial_round_keeps_only_unplayed_games() -> None:
    r1 = _season(rounds=1)
    played, unplayed = r1[:4], r1[4:]
    fx = [FixtureGame(home=m.home, away=m.away, stage=parse_stage("1")) for m in r1]
    state = assess(_inputs(played, Fixture.listed(fx, "test")))
    assert {(g.home, g.away) for g in state.remaining} == {(m.home, m.away) for m in unplayed}
    assert state.next_stage_label == "1"


def test_duplicate_and_reversed_rows_are_reported_and_neutralised() -> None:
    fx = [FixtureGame(home="c01", away="c02", stage=parse_stage("5"), date=date(2026, 4, 1)),
          FixtureGame(home="c01", away="c02", stage=parse_stage("5"), date=date(2026, 4, 1)),
          FixtureGame(home="c04", away="c03", stage=parse_stage("5")),
          FixtureGame(home="c03", away="c04", stage=parse_stage("5"))]
    state = assess(_inputs(_season(), Fixture.listed(fx, "test")))
    assert len(state.remaining) == 2
    rev = next(g for g in state.remaining if g.pair == frozenset({"c03", "c04"}))
    assert rev.ordered is False
    assert any("duplicate" in i for i in state.issues)
    assert any("home order" in i for i in state.issues)


def test_rescheduled_game_already_played_conflicts_with_results() -> None:
    played = _season(rounds=1)
    m = played[0]
    fx = [FixtureGame(home=m.home, away=m.away, stage=parse_stage("6"))]  # stale: moved and already played
    state = assess(_inputs(played, Fixture.listed(fx, "test"), games_per_club=1))
    assert state.fixture_status == "partial"
    assert any("more than" in i for i in state.issues)
    assert not state.odds_available


def test_two_column_csv_stays_compatible_but_has_no_next_round(tmp_path) -> None:
    p = tmp_path / "fx.csv"
    p.write_text("home,away\nc01,c02\nc03,c04\n")
    games = read_fixture_csv(p)
    assert [(g.home, g.away, g.ordered, g.stage) for g in games] == [("c01", "c02", True, None),
                                                                   ("c03", "c04", True, None)]
    state = assess(_inputs(_season(), Fixture.listed(games, "test")))
    assert state.next_stage == []
    assert "stage" in state.next_stage_note


def test_extended_csv_keeps_ids_dates_venue_and_neutral_pairs(tmp_path) -> None:
    p = tmp_path / "fx.csv"
    p.write_text("match_id,stage,date,start,venue,home,away,neutral\n"
                 "m:2026:r05:c01:c02:0,5,2026-04-02,19:30,mcg,c01,c02,\n"
                 ",5,2026-04-03,,,c03,c04,true\n")
    a, b = read_fixture_csv(p)
    assert (a.match_id, a.stage.label, a.date, a.start, a.venue, a.ordered) == (
        "m:2026:r05:c01:c02:0", "5", date(2026, 4, 2), "19:30", "mcg", True)
    assert b.ordered is False


# ---------------------------------------------------------------- coverage / missing data


def test_missing_fixture_withholds_odds_but_keeps_results() -> None:
    state = assess(_inputs(_season(year=2025), Fixture.missing("afltables fetch failed")))
    assert state.phase == "preseason"
    assert state.fixture_status == "missing"
    assert not state.odds_available
    inputs = _inputs(_season(rounds=2), Fixture.missing("parser failure"))
    out = season_outlook(inputs, n_sims=100, seed=1, prefer_gpu=False)
    assert out["status"] == "unavailable"
    assert out["teams"] == []
    assert len(out["ladder"]) == 18  # verified results stay available
    assert "fixture" in out["reason"]


def test_empty_listed_fixture_is_not_proof_the_season_ended() -> None:
    inputs = _inputs(_season(rounds=2), Fixture.listed([], "header-only CSV"), games_per_club=23)
    state = assess(inputs)
    assert state.phase == "home_and_away"
    assert state.fixture_status == "partial"
    assert not state.odds_available


def test_unknown_games_per_club_means_partial() -> None:
    played = _season(rounds=1, year=2031)
    rest = [FixtureGame(home=m.home, away=m.away, stage=parse_stage(m.round)) for m in _season(rounds=3, year=2031)[9:]]
    state = assess(_inputs(played, Fixture.listed(rest, "test"), season=2031))
    assert state.fixture_status == "partial"
    assert "games per club" in state.reason
    assert not state.odds_available


def test_complete_fixture_gives_probabilities_that_sum_correctly() -> None:
    played = _season(rounds=1)
    rest = [FixtureGame(home=m.home, away=m.away, stage=parse_stage(m.round)) for m in _season(rounds=3)[9:]]
    inputs = _inputs(played, Fixture.listed(rest, "test"), games_per_club=3)
    out = season_outlook(inputs, n_sims=3000, seed=4, prefer_gpu=False)
    assert out["status"] == "available"
    teams = out["teams"]
    assert sum(t["top8_prob"] for t in teams) == pytest.approx(8.0)
    assert sum(t["finals_prob"] for t in teams) == pytest.approx(10.0)  # 2026: top ten qualify
    assert sum(t["premiership_prob"] for t in teams) == pytest.approx(1.0)
    assert sum(t["minor_premiership_prob"] for t in teams) == pytest.approx(1.0)


def test_unsupported_finals_format_is_explicitly_unavailable() -> None:
    played = [m for m in _season(rounds=1, year=1995)]
    rest = [FixtureGame(home=m.home, away=m.away, stage=parse_stage(m.round)) for m in _season(rounds=2, year=1995)[9:]]
    out = season_outlook(_inputs(played, Fixture.listed(rest, "t"), season=1995, games_per_club=2),
                         n_sims=100, seed=1, prefer_gpu=False)
    assert out["status"] == "unavailable"
    assert "finals" in out["reason"]


# ---------------------------------------------------------------- forecast cutoff


def _write_matches(dir_: Path, rows: list[str]) -> None:
    header = (
        "round_num,venue,date,year,attendance,team_1_team_name,team_1_q1_goals,team_1_q1_behinds,"
        "team_1_q2_goals,team_1_q2_behinds,team_1_q3_goals,team_1_q3_behinds,team_1_final_goals,"
        "team_1_final_behinds,team_2_team_name,team_2_q1_goals,team_2_q1_behinds,team_2_q2_goals,"
        "team_2_q2_behinds,team_2_q3_goals,team_2_q3_behinds,team_2_final_goals,team_2_final_behinds\n"
    )
    dir_.mkdir(parents=True, exist_ok=True)
    (dir_ / "matches_2026.csv").write_text(header + "".join(rows))


def test_cutoff_ignores_later_results(tmp_path) -> None:
    src = (REPO / "data" / "matches" / "matches_2026.csv").read_text().splitlines(keepends=True)
    body = src[1:]
    early = [r for r in body if r.split(",")[2] < "2026-06-01"]
    late = [r for r in body if r.split(",")[2] >= "2026-06-01"]
    flipped = []
    for r in late:  # swap the final scores of every later game
        f = r.rstrip("\n").split(",")
        f[12], f[13], f[21], f[22] = f[21], f[22], f[12], f[13]
        flipped.append(",".join(f) + "\n")
    a, b = tmp_path / "a", tmp_path / "b"
    _write_matches(a, early + late)
    _write_matches(b, early + flipped)
    for d in (a, b):
        for y in (2023, 2024, 2025):
            (d / f"matches_{y}.csv").write_text((REPO / "data" / "matches" / f"matches_{y}.csv").read_text())
    outs = []
    for d in (a, b):
        inputs = load_csv_inputs(d, season=2026, fixture=Fixture.missing("t"), cutoff=date(2026, 6, 1),
                                 replay_fixture=True)
        outs.append(season_outlook(inputs, n_sims=1000, seed=9, prefer_gpu=False))
    assert outs[0] == outs[1]
    assert outs[0]["status"] == "available"
    assert outs[0]["meta"]["cutoff"] == "2026-06-01"


def test_snapshot_inputs_handle_null_cells_and_use_scheduled_matches(tmp_path: Path) -> None:
    from tests.scvia.fixtures.analytics import synthetic as syn

    clubs = [{**syn.club(c, f"Club {c}"), "first_season": 1990, "last_season": None} for c in ("a", "b", "c", "d")]
    clubs.append({**syn.club("fitzroy", "Fitzroy"), "first_season": 1897, "last_season": 1996, "active": False})
    m = syn.match
    matches = [
        m("m1", 2026, 1, "a", "b", 90, 80, day=date(2026, 3, 7), local_start="2026-03-07 19:30"),
        m("m2", 2026, 1, "c", "d", 70, 75, day=date(2026, 3, 8)),  # no start time recorded
        m("m3", 2026, 2, "a", "c", None, None, day=date(2026, 3, 14), status="scheduled"),
        m("m4", 2026, 2, "b", "d", None, None, day=None, status="scheduled"),  # date not yet set
    ]
    manifest = syn.build(tmp_path, {"clubs": clubs, "matches": matches})
    inputs = load_snapshot_inputs(tmp_path, season=2026, fixture=None, cutoff=date(2026, 3, 10),
                                  selector=manifest.snapshot_id)
    assert [r.match_id for r in inputs.results] == ["m1", "m2"]
    assert inputs.known_clubs == {"a", "b", "c", "d"}
    assert inputs.fixture.kind == "listed"
    assert [(g.match_id, g.date) for g in inputs.fixture.games] == [("m3", date(2026, 3, 14)), ("m4", None)]
    assert inputs.source["kind"] == "snapshot"


@pytest.mark.parametrize(
    ("cutoff", "label", "pairs"),
    [
        # after round 25, before the wildcard round: 7v10 and 8v9 by the final ladder
        (date(2026, 8, 27), "Wildcard Final", {("melbourne", "carlton"), ("western_bulldogs", "collingwood")}),
        # after the wildcard round: QFs 1v4, 2v3; EFs 5 v lower-ranked winner (Carlton, 10th), 6 v Bulldogs
        (date(2026, 8, 30), "Qualifying and Elimination Finals",
         {("fremantle", "hawthorn"), ("sydney", "brisbane_lions"), ("geelong", "carlton"),
          ("adelaide", "western_bulldogs")}),
        # after week 1: QF losers v EF winners
        (date(2026, 9, 6), "Semi Final", {("fremantle", "geelong"), ("brisbane_lions", "adelaide")}),
    ],
)
def test_next_finals_come_from_the_finals_rule(cutoff: date, label: str, pairs: set[tuple[str, str]]) -> None:
    inputs = load_csv_inputs(REPO / "data" / "matches", season=2026, fixture=Fixture.missing("test"), cutoff=cutoff)
    state = assess(inputs)
    assert state.next_stage_label == label
    assert {(g.home, g.away) for g in state.next_stage} == pairs
    assert all(not g.ordered for g in state.next_stage)  # home order and venue are not known from the rule
    assert "finals rule" in state.next_stage_note


def test_missing_fixture_note_does_not_say_the_season_is_over() -> None:
    state = assess(_inputs(_season(rounds=2), Fixture.missing("parser failure")))
    assert state.next_stage == []
    assert "not available" in state.next_stage_note
    assert "No home-and-away games remain" not in state.next_stage_note
