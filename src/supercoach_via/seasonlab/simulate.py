"""Monte Carlo of the rest of the home-and-away season and the AFL final-eight series.

All simulations run as one batch of array operations, on CUDA (CuPy) when present and on
NumPy otherwise. Ratings stay fixed inside a simulation; each game's scores are drawn from a
normal model around the rating-based expectation. Ladder order is premiership points, then
percentage. Finals use the AFL final-eight system (QF/EF, SF, PF, GF) on neutral grounds.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from supercoach_via.seasonlab.backend import get_array_module, to_numpy
from supercoach_via.seasonlab.ratings import Match, RatingParams, TeamRating, rate_teams

WIN, DRAW = 4, 2
CHUNK = 50_000


@dataclass(frozen=True)
class TeamOutlook:
    team: str
    rating: float
    points_now: int
    played_now: int
    expected_wins: float
    expected_points: float
    mean_position: float
    top8_prob: float
    top4_prob: float
    minor_premiership_prob: float
    premiership_prob: float


@dataclass(frozen=True)
class SimResult:
    backend: str
    n_sims: int
    remaining_games: int
    teams: list[TeamOutlook]


def is_home_and_away(round_label: str) -> bool:
    return round_label.strip().isdigit()


def current_ladder(games: Sequence[Match], *, season: int) -> list[dict[str, Any]]:
    """Ladder from completed home-and-away games of ``season`` (finals excluded)."""
    rows: dict[str, dict[str, Any]] = {}
    for g in games:
        if g.year != season or not is_home_and_away(g.round):
            continue
        for team, pf, pa in ((g.home, g.home_score, g.away_score), (g.away, g.away_score, g.home_score)):
            r = rows.setdefault(team, {"team": team, "played": 0, "wins": 0, "draws": 0, "losses": 0, "points": 0,
                                       "points_for": 0, "points_against": 0})
            r["played"] += 1
            r["points_for"] += pf
            r["points_against"] += pa
            if pf > pa:
                r["wins"] += 1
                r["points"] += WIN
            elif pf == pa:
                r["draws"] += 1
                r["points"] += DRAW
            else:
                r["losses"] += 1
    for r in rows.values():
        r["percentage"] = 100.0 * r["points_for"] / r["points_against"] if r["points_against"] else math.inf
    return sorted(rows.values(), key=lambda r: (-r["points"], -r["percentage"], r["team"]))


def _play(xp: Any, rng: Any, a: Any, b: Any, net: Any, sd: float) -> tuple[Any, Any]:
    """Neutral-ground knockout game for each simulation. Returns (winner, loser) index arrays."""
    z = (net[a] - net[b]) / sd
    p_a = 0.5 * (1.0 + _erf(xp, z / math.sqrt(2.0)))
    a_wins = rng.random_sample(a.shape) < p_a
    return xp.where(a_wins, a, b), xp.where(a_wins, b, a)


def _erf(xp: Any, x: Any) -> Any:
    if xp is not np:  # pragma: no cover - needs a CUDA device
        from cupyx.scipy.special import erf as gpu_erf  # type: ignore[import-not-found,unused-ignore]

        return gpu_erf(x)
    return np.vectorize(math.erf, otypes=[float])(x)


def simulate_season(
    games: Sequence[Match],
    remaining: Sequence[tuple[str, str]],
    *,
    season: int,
    n_sims: int = 100_000,
    seed: int = 2026,
    prefer_gpu: bool = True,
    params: RatingParams | None = None,
    ratings: Sequence[TeamRating] | None = None,
) -> SimResult:
    p = params or RatingParams()
    xp, backend_name = get_array_module(prefer_gpu=prefer_gpu)
    ratings = list(ratings) if ratings is not None else rate_teams(games, season=season, params=p)
    ladder = {r["team"]: r for r in current_ladder(games, season=season)}
    # Teams on this season's ladder; before round 1, every rated team.
    teams = sorted(ladder) if ladder else sorted(r.team for r in ratings)
    if len(teams) < 8:
        raise ValueError(f"Finals need at least 8 teams; got {len(teams)}")
    idx = {t: i for i, t in enumerate(teams)}
    for h, a in remaining:
        for t in (h, a):
            if t not in idx:
                raise ValueError(f"Unknown team in fixture: {t!r}")

    by_team = {r.team: r for r in ratings}
    avg = ratings[0].league_avg if ratings else p.default_league_avg
    att = np.array([by_team[t].attack if t in by_team else 0.0 for t in teams])
    dfn = np.array([by_team[t].defence if t in by_team else 0.0 for t in teams])
    n_teams, n_games = len(teams), len(remaining)
    hi = np.array([idx[h] for h, _ in remaining], dtype=np.int64)
    ai = np.array([idx[a] for _, a in remaining], dtype=np.int64)
    mu_h = avg + p.home_advantage / 2 + att[hi] - dfn[ai]
    mu_a = avg - p.home_advantage / 2 + att[ai] - dfn[hi]
    home_onehot = np.zeros((n_games, n_teams))
    away_onehot = np.zeros((n_games, n_teams))
    home_onehot[np.arange(n_games), hi] = 1.0
    away_onehot[np.arange(n_games), ai] = 1.0

    def col(key: str) -> np.ndarray:
        return np.array([float(ladder[t][key]) if t in ladder else 0.0 for t in teams])

    base_pts, base_pf, base_pa, base_w = col("points"), col("points_for"), col("points_against"), col("wins")

    # Move constants to the device once.
    Hh, Ha = xp.asarray(home_onehot), xp.asarray(away_onehot)
    mu_h_d, mu_a_d = xp.asarray(mu_h), xp.asarray(mu_a)
    net_d = xp.asarray(att + dfn)
    score_sd = p.margin_sd / math.sqrt(2.0)
    rng = xp.random.RandomState(seed)

    sum_wins = xp.zeros(n_teams)
    sum_pts = xp.zeros(n_teams)
    sum_pos = xp.zeros(n_teams)
    top8 = xp.zeros(n_teams)
    top4 = xp.zeros(n_teams)
    minor = xp.zeros(n_teams)
    flags = xp.zeros(n_teams)

    done = 0
    while done < n_sims:
        n = min(CHUNK, n_sims - done)
        hs = xp.maximum(xp.rint(mu_h_d + score_sd * rng.standard_normal((n, n_games))), 0.0)
        as_ = xp.maximum(xp.rint(mu_a_d + score_sd * rng.standard_normal((n, n_games))), 0.0)
        hw = (hs > as_).astype(xp.float64)
        aw = (as_ > hs).astype(xp.float64)
        dr = (hs == as_).astype(xp.float64)
        wins = xp.asarray(base_w) + hw @ Hh + aw @ Ha
        pts = xp.asarray(base_pts) + (WIN * hw + DRAW * dr) @ Hh + (WIN * aw + DRAW * dr) @ Ha
        pf = xp.asarray(base_pf) + hs @ Hh + as_ @ Ha
        pa = xp.asarray(base_pa) + as_ @ Hh + hs @ Ha
        pct = xp.where(pa > 0, 100.0 * pf / xp.maximum(pa, 1e-9), 1e5)
        order = xp.argsort(-(pts * 1e6 + pct), axis=1)
        rank = xp.argsort(order, axis=1)

        sum_wins += wins.sum(axis=0)
        sum_pts += pts.sum(axis=0)
        sum_pos += (rank + 1).sum(axis=0)
        top8 += (rank < 8).sum(axis=0)
        top4 += (rank < 4).sum(axis=0)
        minor += (rank == 0).sum(axis=0)

        s = order[:, :8]
        w_qf1, l_qf1 = _play(xp, rng, s[:, 0], s[:, 3], net_d, p.margin_sd)
        w_qf2, l_qf2 = _play(xp, rng, s[:, 1], s[:, 2], net_d, p.margin_sd)
        w_ef1, _ = _play(xp, rng, s[:, 4], s[:, 7], net_d, p.margin_sd)
        w_ef2, _ = _play(xp, rng, s[:, 5], s[:, 6], net_d, p.margin_sd)
        w_sf1, _ = _play(xp, rng, l_qf1, w_ef1, net_d, p.margin_sd)
        w_sf2, _ = _play(xp, rng, l_qf2, w_ef2, net_d, p.margin_sd)
        w_pf1, _ = _play(xp, rng, w_qf1, w_sf2, net_d, p.margin_sd)
        w_pf2, _ = _play(xp, rng, w_qf2, w_sf1, net_d, p.margin_sd)
        champ, _ = _play(xp, rng, w_pf1, w_pf2, net_d, p.margin_sd)
        flags += xp.bincount(champ, minlength=n_teams)
        done += n

    host = {k: to_numpy(v) / n_sims for k, v in {
        "wins": sum_wins, "pts": sum_pts, "pos": sum_pos, "top8": top8, "top4": top4, "minor": minor, "flag": flags,
    }.items()}
    outlooks = [
        TeamOutlook(
            team=t,
            rating=float(att[i] + dfn[i]),
            points_now=int(base_pts[i]),
            played_now=int(ladder[t]["played"]) if t in ladder else 0,
            expected_wins=float(host["wins"][i]),
            expected_points=float(host["pts"][i]),
            mean_position=float(host["pos"][i]),
            top8_prob=float(host["top8"][i]),
            top4_prob=float(host["top4"][i]),
            minor_premiership_prob=float(host["minor"][i]),
            premiership_prob=float(host["flag"][i]),
        )
        for i, t in enumerate(teams)
    ]
    outlooks.sort(key=lambda o: (o.mean_position, o.team))
    return SimResult(backend=backend_name, n_sims=n_sims, remaining_games=n_games, teams=outlooks)
