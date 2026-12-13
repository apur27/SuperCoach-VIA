"""Build the Season Lab analysis (JSON-ready dict) and render it as Markdown."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from supercoach_via.seasonlab.matchups import matchup_breakdown, team_game_stats, team_profiles
from supercoach_via.seasonlab.player_form import load_season_player_games, player_form_table
from supercoach_via.seasonlab.ratings import RatingParams, load_matches_csv, rate_teams
from supercoach_via.seasonlab.simulate import current_ladder, simulate_season

HISTORY_YEARS = 3
GAMES_PER_ROUND = 9


def _clean(value: Any) -> Any:
    """Make a value strict-JSON safe (no NaN/inf)."""
    if isinstance(value, float):
        return None if math.isnan(value) or math.isinf(value) else round(value, 4)
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_clean(v) for v in value]
    return value


def build_analysis(
    *,
    matches_dir: Path,
    player_dir: Path,
    season: int,
    fixture: Sequence[tuple[str, str]],
    next_round: Sequence[tuple[str, str]] | None = None,
    n_sims: int = 100_000,
    seed: int = 2026,
    prefer_gpu: bool = True,
    fixture_has_home: bool = True,
) -> dict[str, Any]:
    """Run every Season Lab calculation for ``season``.

    ``fixture_has_home=False`` (a fixture with no home/away order, e.g. scraped pairs) turns off
    home-ground advantage in the simulation and the matchup predictions.
    """
    games = load_matches_csv(Path(matches_dir), years=range(season - HISTORY_YEARS, season + 1))
    ratings = rate_teams(games, season=season)
    ladder = current_ladder(games, season=season)
    sim_params = RatingParams() if fixture_has_home else replace(RatingParams(), home_advantage=0.0)
    sim = simulate_season(games, fixture, season=season, n_sims=n_sims, seed=seed, prefer_gpu=prefer_gpu,
                          ratings=ratings, params=sim_params)
    player_games = load_season_player_games(Path(player_dir), season=season)
    form = player_form_table(player_games) if not player_games.empty else []
    profiles = team_profiles(team_game_stats(player_games)) if not player_games.empty else {}
    upcoming = list(next_round) if next_round is not None else list(fixture[:GAMES_PER_ROUND])
    matchups = [matchup_breakdown(profiles, ratings, h, a, neutral=not fixture_has_home) for h, a in upcoming]
    last_date = max((g.date for g in games if g.year == season), default=None)
    analysis: dict[str, Any] = _clean({
        "meta": {
            "season": season,
            "data_through": last_date[:10] if last_date else None,
            "backend": sim.backend,
            "n_sims": sim.n_sims,
            "remaining_games": sim.remaining_games,
            "seed": seed,
            "home_advantage_applied": fixture_has_home,
        },
        "ratings": sorted((asdict(r) for r in ratings), key=lambda r: -r["net"]),
        "ladder": ladder,
        "outlook": [asdict(t) for t in sim.teams],
        "players": [asdict(p) for p in form[:40]],
        "breakouts": [asdict(p) for p in form if p.breakout][:15],
        "team_profiles": profiles,
        "matchups": [asdict(m) for m in matchups],
    })
    return analysis


def _pct(x: float | None) -> str:
    return "–" if x is None else f"{100 * x:.0f}%"


def _signed(x: float | None) -> str:
    return "–" if x is None else f"{x:+.1f}"


def render_markdown(a: dict[str, Any]) -> str:
    m = a["meta"]
    out = [
        f"# Season Lab — {m['season']}",
        "",
        f"Data through {m['data_through']}. {m['n_sims']:,} simulations on `{m['backend']}`; "
        f"{m['remaining_games']} home-and-away games left to simulate.",
        "",
        "## Premiership outlook",
        "",
        "| Team | Pts now | Exp. wins | Avg finish | Top 8 | Top 4 | Minor prem. | Flag |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for t in a["outlook"]:
        out.append(
            f"| {t['team']} | {t['points_now']} | {t['expected_wins']:.1f} | {t['mean_position']:.1f} | "
            f"{_pct(t['top8_prob'])} | {_pct(t['top4_prob'])} | {_pct(t['minor_premiership_prob'])} | "
            f"{_pct(t['premiership_prob'])} |"
        )
    out += ["", "## Team strength", "",
            "Points per game against an average team on a neutral ground.", "",
            "| Team | Net | Attack | Defence | Trend (5 games) |", "|---|---:|---:|---:|---:|"]
    for r in a["ratings"]:
        out.append(f"| {r['team']} | {_signed(r['net'])} | {_signed(r['attack'])} | {_signed(r['defence'])} | "
                   f"{_signed(r['trend'])} |")
    if a["players"]:
        out += ["", "## Player form", "",
                "AFL Fantasy-style points (public weights; not the official SuperCoach score).", "",
                "| Player | Team | Games | Last 5 | Season | Consistency | Breakout |",
                "|---|---|---:|---:|---:|---:|---|"]
        for p in a["players"][:25]:
            out.append(f"| {p['player']} | {p['team']} | {p['games']} | {p['recent_avg']:.1f} | "
                       f"{p['season_avg']:.1f} | {_pct(p['consistency'])} | {'yes' if p['breakout'] else ''} |")
    out += ["", "## Next round", ""]
    if not a["matchups"]:
        out.append("No upcoming fixture.")
    for mb in a["matchups"]:
        pr = mb["prediction"]
        out.append(f"### {mb['home']} v {mb['away']}")
        out.append("")
        out.append(f"{mb['home']} win chance {_pct(pr['home_win_prob'])}; expected margin "
                   f"{_signed(pr['expected_margin'])} (80% range {_signed(pr['margin_low'])} to "
                   f"{_signed(pr['margin_high'])}).")
        if mb["edges"]:
            out.append("")
            out.append("| Stat | " + mb["home"] + " | " + mb["away"] + " | Edge |")
            out.append("|---|---:|---:|---:|")
            for e in mb["edges"][:5]:
                out.append(f"| {e['stat'].replace('_', ' ')} | {e['home_expected']:.1f} | "
                           f"{e['away_expected']:.1f} | {_signed(e['edge'])} |")
        out.append("")
    return "\n".join(out).rstrip() + "\n"
