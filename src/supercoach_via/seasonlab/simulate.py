"""Monte Carlo of the rest of a season and its finals series.

All simulations run as one batch of array operations, on CUDA (CuPy) when present and on NumPy
otherwise. Ratings stay fixed inside a simulation; each game's scores are drawn from a normal
model around the rating-based expectation (no home advantage for a game with unknown home
order). Ladder order is premiership points, then percentage. Finals follow the season's rule
(:mod:`supercoach_via.seasonlab.finals`) on neutral grounds. Recorded finals results are kept
fixed; a completed season is never resimulated by :func:`season_outlook` unless a clearly
labelled hypothetical replay is asked for.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from supercoach_via.domain.season import FINALS_QUALIFIERS, season_rules
from supercoach_via.seasonlab.backend import get_array_module, to_numpy
from supercoach_via.seasonlab.competition import (
    FixtureGame,
    SeasonInputs,
    SeasonState,
    assess,
    is_regular,
    ladder,
    stage_of,
)
from supercoach_via.seasonlab.finals import BRACKETS, eliminated
from supercoach_via.seasonlab.ratings import Match, RatingParams, TeamRating, rate_teams

WIN, DRAW = 4, 2
CHUNK = 50_000
MODEL_VERSION = "seasonlab-sim-2"


@dataclass(frozen=True)
class TeamOutlook:
    team: str
    rating: float
    points_now: int
    played_now: int
    expected_wins: float
    expected_points: float
    mean_position: float
    top8_prob: float  # finish in the top eight of the ladder
    top4_prob: float
    minor_premiership_prob: float
    premiership_prob: float
    finals_prob: float = 0.0  # qualify for finals under the season's rule (top 8 or top 10)


@dataclass(frozen=True)
class SimResult:
    backend: str
    n_sims: int
    remaining_games: int
    teams: list[TeamOutlook]
    finals_format: str = "final_eight"


def is_home_and_away(round_label: str) -> bool:
    """Compatibility helper: True for a numbered home-and-away round label."""
    return round_label.strip().isdigit()


def current_ladder(games: Sequence[Match], *, season: int) -> list[dict[str, Any]]:
    """Ladder from completed home-and-away games of ``season`` (finals excluded)."""
    rows = ladder(games, season)
    for r in rows:  # historical contract: no conceded points -> infinite percentage
        if r["percentage"] is None:
            r["percentage"] = math.inf
    return rows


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


def _as_fixture(g: tuple[str, str] | FixtureGame) -> FixtureGame:
    if isinstance(g, FixtureGame):
        return g
    return FixtureGame(home=g[0], away=g[1], stage=None)


def simulate_season(
    games: Sequence[Match],
    remaining: Sequence[tuple[str, str] | FixtureGame],
    *,
    season: int,
    n_sims: int = 100_000,
    seed: int = 2026,
    prefer_gpu: bool = True,
    params: RatingParams | None = None,
    ratings: Sequence[TeamRating] | None = None,
    entrants: Sequence[str] | None = None,
    finals_format: str | None = None,
    use_finals_results: bool = True,
) -> SimResult:
    """Simulate ``remaining`` home-and-away games and the finals.

    The caller vouches that ``remaining`` is the whole rest of the home-and-away season (use
    :func:`season_outlook` for the checked path). Recorded finals in ``games`` stay fixed unless
    ``use_finals_results`` is False (hypothetical replay).
    """
    p = params or RatingParams()
    fmt = finals_format or season_rules(season).finals_format
    if fmt is None:
        raise ValueError(f"finals system for {season} is not supported")
    quals = FINALS_QUALIFIERS[fmt]
    xp, backend_name = get_array_module(prefer_gpu=prefer_gpu)
    fixture = [_as_fixture(g) for g in remaining]
    ladder_rows = {r["team"]: r for r in ladder(games, season, entrants or ())}
    if entrants is not None:
        teams = sorted(set(entrants))
    else:
        teams = sorted(ladder_rows) if ladder_rows else sorted(r.team for r in (ratings or []))
    if ratings is None:
        ratings = rate_teams(games, season=season, params=p, teams=teams)
    if len(teams) < quals:
        raise ValueError(f"Finals need at least {quals} teams; got {len(teams)}")
    idx = {t: i for i, t in enumerate(teams)}
    for g in fixture:
        for t in (g.home, g.away):
            if t not in idx:
                raise ValueError(f"Unknown team in fixture: {t!r}")
    finals = [m for m in games if m.year == season and not is_regular(m) and m.home_score != m.away_score]
    if finals and fixture:
        raise ValueError("finals are recorded but home-and-away games remain")
    fixed: dict[str, list[tuple[int, int]]] = {}
    if use_finals_results:
        for m in finals:
            w, l_ = (m.home, m.away) if m.home_score > m.away_score else (m.away, m.home)
            fixed.setdefault(stage_of(m).stage_id, []).append((idx[w], idx[l_]))

    by_team = {r.team: r for r in ratings}
    avg = ratings[0].league_avg if ratings else p.default_league_avg
    att = np.array([by_team[t].attack if t in by_team else 0.0 for t in teams])
    dfn = np.array([by_team[t].defence if t in by_team else 0.0 for t in teams])
    n_teams, n_games = len(teams), len(fixture)
    hi = np.array([idx[g.home] for g in fixture], dtype=np.int64)
    ai = np.array([idx[g.away] for g in fixture], dtype=np.int64)
    hga = np.array([p.home_advantage if g.ordered else 0.0 for g in fixture])
    mu_h = avg + hga / 2 + att[hi] - dfn[ai]
    mu_a = avg - hga / 2 + att[ai] - dfn[hi]
    home_onehot = np.zeros((n_games, n_teams))
    away_onehot = np.zeros((n_games, n_teams))
    home_onehot[np.arange(n_games), hi] = 1.0
    away_onehot[np.arange(n_games), ai] = 1.0

    def col(key: str) -> np.ndarray:
        return np.array([float(ladder_rows[t][key]) if t in ladder_rows else 0.0 for t in teams])

    base_pts, base_pf, base_pa, base_w = col("points"), col("points_for"), col("points_against"), col("wins")

    Hh, Ha = xp.asarray(home_onehot), xp.asarray(away_onehot)
    mu_h_d, mu_a_d = xp.asarray(mu_h), xp.asarray(mu_a)
    net_d = xp.asarray(att + dfn)
    score_sd = p.margin_sd / math.sqrt(2.0)
    rng = xp.random.RandomState(seed)

    acc = {k: xp.zeros(n_teams) for k in ("wins", "pts", "pos", "top8", "top4", "minor", "flag", "finals")}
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
        pct = xp.where(pa > 0, 100.0 * pf / xp.maximum(pa, 1e-9), xp.where(pf > 0, 1e5, 0.0))
        # ties on points and percentage fall back to club id order, as in the scalar ladder
        tiebreak = xp.asarray(-np.arange(n_teams) * 1e-6)
        order = xp.argsort(-(pts * 1e6 + pct + tiebreak), axis=1)
        rank = xp.argsort(order, axis=1)

        acc["wins"] += wins.sum(axis=0)
        acc["pts"] += pts.sum(axis=0)
        acc["pos"] += (rank + 1).sum(axis=0)
        acc["top8"] += (rank < 8).sum(axis=0)
        acc["top4"] += (rank < 4).sum(axis=0)
        acc["minor"] += (rank == 0).sum(axis=0)
        acc["finals"] += (rank < quals).sum(axis=0)
        champ = _finals(xp, rng, fmt, order, rank, net_d, p.margin_sd, fixed)
        acc["flag"] += xp.bincount(champ, minlength=n_teams)
        done += n

    host = {k: to_numpy(v) / n_sims for k, v in acc.items()}
    outlooks = [
        TeamOutlook(
            team=t,
            rating=float(att[i] + dfn[i]),
            points_now=int(base_pts[i]),
            played_now=int(ladder_rows[t]["played"]) if t in ladder_rows else 0,
            expected_wins=float(host["wins"][i]),
            expected_points=float(host["pts"][i]),
            mean_position=float(host["pos"][i]),
            top8_prob=float(host["top8"][i]),
            top4_prob=float(host["top4"][i]),
            minor_premiership_prob=float(host["minor"][i]),
            premiership_prob=float(host["flag"][i]),
            finals_prob=float(host["finals"][i]),
        )
        for i, t in enumerate(teams)
    ]
    outlooks.sort(key=lambda o: (o.mean_position, o.team))
    return SimResult(backend=backend_name, n_sims=n_sims, remaining_games=n_games, teams=outlooks, finals_format=fmt)


def _finals(xp: Any, rng: Any, fmt: str, order: Any, rank: Any, net: Any, sd: float,
            fixed: Mapping[str, Sequence[tuple[int, int]]]) -> Any:
    """Run the bracket for every simulation; recorded results override the coin."""
    rows = xp.arange(order.shape[0])
    win: dict[str, Any] = {}
    lose: dict[str, Any] = {}

    def side(ref: tuple[Any, ...]) -> Any:
        kind = ref[0]
        if kind == "seed":
            return order[:, int(ref[1]) - 1]
        if kind == "W":
            return win[ref[1]]
        if kind == "L":
            return lose[ref[1]]
        w1, w2 = win["wf1"], win["wf2"]
        w1_lower = rank[rows, w1] > rank[rows, w2]  # larger rank index = lower ladder position
        lower, higher = xp.where(w1_lower, w1, w2), xp.where(w1_lower, w2, w1)
        return lower if kind == "WF_LOWER" else higher

    for slot, stage, ra, rb in BRACKETS[fmt]:
        a, b = side(ra), side(rb)
        w, l_ = _play(xp, rng, a, b, net, sd)
        for kw, kl in fixed.get(stage, ()):
            mask = ((a == kw) & (b == kl)) | ((a == kl) & (b == kw))
            w = xp.where(mask, kw, w)
            l_ = xp.where(mask, kl, l_)
        win[slot], lose[slot] = w, l_
    return win["gf"]


# ---------------------------------------------------------------- checked, explained outlook


def _club(inputs: SeasonInputs, cid: str | None) -> dict[str, str] | None:
    return None if cid is None else {"club_id": cid, "name": inputs.names.get(cid, cid)}


def season_outlook(
    inputs: SeasonInputs,
    *,
    n_sims: int = 100_000,
    seed: int = 2026,
    prefer_gpu: bool = True,
    params: RatingParams | None = None,
    replay_completed: bool = False,
    state: SeasonState | None = None,
) -> dict[str, Any]:
    """The season outlook with its status. Odds appear only when the inputs support them."""
    p = params or RatingParams()
    st = state or assess(inputs)
    ratings = rate_teams(inputs.results, season=inputs.season, params=p, teams=st.entrants) if st.entrants else []
    _, backend_name = get_array_module(prefer_gpu=prefer_gpu)
    out: dict[str, Any] = {
        "status": "unavailable",
        "reason": st.reason,
        "phase": st.phase,
        "fixture_status": st.fixture_status,
        "issues": list(st.issues),
        "premier": _club(inputs, st.premier),
        "runner_up": _club(inputs, st.runner_up),
        "ladder": [{"club_id": r["team"], "name": inputs.names.get(r["team"], r["team"]), **{k: v for k, v in r.items()
                                                                                          if k != "team"}}
                   for r in st.ladder],
        "teams": [],
        "meta": {
            "season": inputs.season,
            "cutoff": inputs.cutoff.isoformat(),
            "finals_format": st.finals_format,
            "finals_qualifiers": st.finals_qualifiers,
            "games_per_club": st.games_per_club,
            "fixture_source": inputs.fixture.source,
            "remaining_games": len(st.remaining),
            "backend": backend_name,
            "n_sims": n_sims,
            "seed": seed,
            "model_version": MODEL_VERSION,
            "rating_params": {"k": p.k, "home_advantage": p.home_advantage, "carryover": p.carryover,
                              "margin_sd": p.margin_sd},
        },
    }
    if st.phase == "completed" and not replay_completed:
        out["status"] = "completed"
        return out
    if st.phase == "completed":  # replay_completed: hypothetical, recorded finals ignored
        if st.finals_format is None:
            return out
        out["status"] = "hypothetical_replay"
        out["reason"] = "Hypothetical replay of the finals from the final ladder; the real premier is shown above."
    elif not st.odds_available:
        return out
    else:
        out["status"] = "available"
    sim = simulate_season(
        inputs.results, st.remaining, season=inputs.season, n_sims=n_sims, seed=seed, prefer_gpu=prefer_gpu,
        params=p, ratings=ratings, entrants=st.entrants, finals_format=st.finals_format,
        use_finals_results=not replay_completed,
    )
    gone = eliminated(st.bracket) if not replay_completed else set()
    if st.phase in ("finals", "completed") and not replay_completed:
        qualified = {r["team"] for r in st.ladder[: st.finals_qualifiers or 0]}
        gone |= {r["team"] for r in st.ladder} - qualified
    out["meta"]["backend"] = sim.backend
    out["teams"] = [
        {"club_id": t.team, "name": inputs.names.get(t.team, t.team), "eliminated": t.team in gone,
         **{k: v for k, v in t.__dict__.items() if k != "team"}}
        for t in sim.teams
    ]
    return out
