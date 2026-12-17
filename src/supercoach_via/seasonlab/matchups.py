"""Team stat profiles (for and against) and per-matchup stat edges."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import pandas as pd

from supercoach_via.seasonlab.ratings import Prediction, TeamRating, predict

#: Higher is better for the team that has it.
MATCHUP_STATS: tuple[str, ...] = (
    "disposals",
    "contested_possessions",
    "clearances",
    "inside_50s",
    "marks_inside_50",
    "tackles",
    "rebound_50s",
    "hit_outs",
)
KEYS = ["team", "opponent", "year", "round", "date"]


@dataclass(frozen=True)
class Edge:
    stat: str
    home_expected: float
    away_expected: float
    edge: float


@dataclass(frozen=True)
class MatchupBreakdown:
    home: str
    away: str
    prediction: Prediction
    edges: list[Edge]


def team_game_stats(player_games: pd.DataFrame) -> pd.DataFrame:
    """One row per team per regular-season game: the sum of its players' stats.

    With snapshot rows the stable ``match_id`` is part of the key, so the opponent join below
    uses match id + club, never names or round numbers alone.
    """
    cols = [s for s in MATCHUP_STATS if s in player_games.columns]
    if "stage_type" in player_games.columns:
        player_games = player_games[player_games["stage_type"] != "final"]
    keys = KEYS + (["match_id"] if "match_id" in player_games.columns else [])
    df = player_games[keys + cols].copy()
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    return df.groupby(keys, as_index=False)[cols].sum()


def team_profiles(team_games: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """``{team: {"games": n, stat: {"for": avg, "against": avg}}}``."""
    if team_games.empty:
        return {}
    cols = [s for s in MATCHUP_STATS if s in team_games.columns]
    on = ["opponent", "match_id"] if "match_id" in team_games.columns else ["opponent", "date"]
    opp = team_games[["team", on[1], *cols]].rename(columns={"team": "opponent", **{c: f"{c}_against" for c in cols}})
    merged = team_games.merge(opp, on=on, how="inner", validate="many_to_one")
    out: dict[str, dict[str, Any]] = {}
    for team, g in merged.groupby("team"):
        prof: dict[str, Any] = {"games": len(g)}
        for c in cols:
            prof[c] = {"for": float(g[c].mean()), "against": float(g[f"{c}_against"].mean())}
        out[str(team)] = prof
    return out


def matchup_breakdown(
    profiles: Mapping[str, Mapping[str, Any]],
    ratings: Sequence[TeamRating],
    home: str,
    away: str,
    *,
    neutral: bool = False,
) -> MatchupBreakdown:
    """Prediction plus stat edges, largest relative edge first."""
    pred = predict(ratings, home, away, neutral=neutral)
    edges: list[Edge] = []
    h, a = profiles.get(home), profiles.get(away)
    if h and a:
        for stat in MATCHUP_STATS:
            if stat not in h or stat not in a:
                continue
            he = (h[stat]["for"] + a[stat]["against"]) / 2
            ae = (a[stat]["for"] + h[stat]["against"]) / 2
            edges.append(Edge(stat=stat, home_expected=he, away_expected=ae, edge=he - ae))
    edges.sort(key=lambda e: -abs(e.edge) / max((e.home_expected + e.away_expected) / 2, 1e-9))
    return MatchupBreakdown(home=home, away=away, prediction=pred, edges=edges)
