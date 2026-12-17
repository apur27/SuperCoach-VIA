"""Team strength ratings with an attack/defence split.

Model (points scale, so every number reads as "points per game"):

* expected home score = league average + HGA/2 + attack[home] - defence[away]
* expected away score = league average - HGA/2 + attack[away] - defence[home]
* after each game: attack[team] += k * (scored - expected), defence[opp] -= the same
* ``net = attack + defence`` is the expected margin against an average team on a neutral ground
* between seasons every rating moves ``carryover`` of the way it was (regression to the mean)
* win probability uses a normal margin model with ``margin_sd`` points of spread
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Match:
    date: str
    round: str
    year: int
    home: str
    away: str
    home_score: int
    away_score: int
    match_id: str | None = None
    venue: str | None = None
    neutral: bool = False  # True when the source gives no home/away order


@dataclass(frozen=True)
class RatingParams:
    k: float = 0.1
    home_advantage: float = 6.0
    carryover: float = 0.67
    margin_sd: float = 36.0
    default_league_avg: float = 85.0


@dataclass(frozen=True)
class TeamRating:
    team: str
    attack: float
    defence: float
    net: float
    games: int
    trend: float
    league_avg: float


@dataclass(frozen=True)
class Prediction:
    home: str
    away: str
    home_score: float
    away_score: float
    expected_margin: float
    home_win_prob: float
    margin_low: float
    margin_high: float


Z80 = 1.2815515655446004  # two-sided 80% interval


def normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _score(goals: str, behinds: str) -> int | None:
    if not goals.strip() or not behinds.strip():
        return None
    return int(float(goals)) * 6 + int(float(behinds))


def load_matches_csv(matches_dir: Path, years: Iterable[int]) -> list[Match]:
    """Read ``matches_<year>.csv`` files. Rows without both final scores are skipped."""
    out: list[Match] = []
    for year in years:
        path = Path(matches_dir) / f"matches_{year}.csv"
        if not path.exists():
            continue
        with path.open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                hs = _score(row["team_1_final_goals"], row["team_1_final_behinds"])
                as_ = _score(row["team_2_final_goals"], row["team_2_final_behinds"])
                if hs is None or as_ is None:
                    continue
                out.append(
                    Match(
                        date=row["date"],
                        round=row["round_num"].strip(),
                        year=int(row["year"]),
                        home=row["team_1_team_name"].strip(),
                        away=row["team_2_team_name"].strip(),
                        home_score=hs,
                        away_score=as_,
                    )
                )
    out.sort(key=lambda m: m.date)
    return out


def rate_teams(
    games: Sequence[Match], *, season: int, params: RatingParams | None = None, teams: Iterable[str] | None = None
) -> list[TeamRating]:
    """Rate every team as at the latest game of ``season`` (or its start, if none is played).

    ``teams`` chooses which clubs to report (e.g. all season entrants, so a club yet to play keeps
    its carried-over rating). By default: the clubs of ``season``, else of the latest season seen.
    """
    p = params or RatingParams()
    history = sorted((g for g in games if g.year <= season), key=lambda g: g.date)
    if not history:
        return []
    scores = [s for g in history for s in (g.home_score, g.away_score)]
    league_avg = sum(scores) / len(scores)
    attack: dict[str, float] = defaultdict(float)
    defence: dict[str, float] = defaultdict(float)
    nets: dict[str, list[float]] = defaultdict(list)
    played: dict[str, int] = defaultdict(int)
    year_teams: dict[int, set[str]] = defaultdict(set)
    current_year = history[0].year

    def regress() -> None:
        for team in list(attack):
            attack[team] *= p.carryover
            defence[team] *= p.carryover

    for g in history:
        if g.year != current_year:
            regress()
            current_year = g.year
        year_teams[g.year].update((g.home, g.away))
        hga = 0.0 if g.neutral else p.home_advantage
        exp_h = league_avg + hga / 2 + attack[g.home] - defence[g.away]
        exp_a = league_avg - hga / 2 + attack[g.away] - defence[g.home]
        err_h = g.home_score - exp_h
        err_a = g.away_score - exp_a
        attack[g.home] += p.k * err_h
        defence[g.away] -= p.k * err_h
        attack[g.away] += p.k * err_a
        defence[g.home] -= p.k * err_a
        for team in (g.home, g.away):
            nets[team].append(attack[team] + defence[team])
            if g.year == season:
                played[team] += 1
    if current_year < season:
        regress()

    chosen = set(teams) if teams is not None else (year_teams.get(season) or year_teams[max(year_teams)])
    out = []
    for team in sorted(chosen):
        net = attack[team] + defence[team]
        series = nets[team]
        past = series[-6] if len(series) >= 6 else (series[0] if series else net)
        trend = (series[-1] - past) if series and current_year == season else 0.0
        out.append(
            TeamRating(
                team=team,
                attack=attack[team],
                defence=defence[team],
                net=net,
                games=played[team],
                trend=trend,
                league_avg=league_avg,
            )
        )
    return out


def predict(
    ratings: Sequence[TeamRating],
    home: str,
    away: str,
    *,
    neutral: bool = False,
    params: RatingParams | None = None,
) -> Prediction:
    """Expected scores, margin, 80% margin range and win probability for one game."""
    p = params or RatingParams()
    by_team = {r.team: r for r in ratings}
    avg = ratings[0].league_avg if ratings else p.default_league_avg
    hga = 0.0 if neutral else p.home_advantage
    zero = TeamRating(team="", attack=0.0, defence=0.0, net=0.0, games=0, trend=0.0, league_avg=avg)
    h = by_team.get(home, zero)
    a = by_team.get(away, zero)
    hs = avg + hga / 2 + h.attack - a.defence
    as_ = avg - hga / 2 + a.attack - h.defence
    margin = hs - as_
    return Prediction(
        home=home,
        away=away,
        home_score=hs,
        away_score=as_,
        expected_margin=margin,
        home_win_prob=normal_cdf(margin / p.margin_sd),
        margin_low=margin - Z80 * p.margin_sd,
        margin_high=margin + Z80 * p.margin_sd,
    )
