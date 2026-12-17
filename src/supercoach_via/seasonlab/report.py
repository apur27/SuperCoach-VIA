"""Build the Season Lab analysis document (JSON-ready dict) and render it as Markdown.

Every analysis carries a ``provenance`` block: input identity, cutoff, data-through date,
fixture status and source, season rules, model version and the audit scope. The audit scope
is stated as recorded in the README data audit; this module never upgrades it.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd

from supercoach_via.seasonlab.competition import FixtureGame, SeasonInputs, assess
from supercoach_via.seasonlab.matchups import matchup_breakdown, team_game_stats, team_profiles
from supercoach_via.seasonlab.player_form import player_form_table
from supercoach_via.seasonlab.ratings import rate_teams
from supercoach_via.seasonlab.simulate import MODEL_VERSION, season_outlook

SCHEMA = "seasonlab/2"
IN_FORM_LIMIT = 25  # display list only; every player stays in "rows" for lookups
AUDIT_SCOPE = (
    "Overall source-audit verdict for the corrected data is UNKNOWN: the full audit left 63 historical "
    "cells unresolved. A later source audit covered 2026 only and passed. Neither is an audit of this "
    "analysis. See the README data audit."
)
LIMITATIONS = [
    "Lab points use the public AFL Fantasy weights. They are not disposals and not official SuperCoach scores.",
    "Official SuperCoach scores, prices, roles, injuries and selections are not in this data and are never inferred.",
    "Recent rise describes the past only. The season-to-date average has predicted the next games better.",
    "Ratings and odds come from a simple points model; they do not know about injuries, selections or weather.",
]


def _clean(value: Any) -> Any:
    """Make a value strict-JSON safe (no NaN/inf)."""
    if isinstance(value, float):
        return None if math.isnan(value) or math.isinf(value) else round(value, 4)
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_clean(v) for v in value]
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return value


def file_identity(paths: list[Path]) -> str:
    """sha256 over the named input files (name + bytes), for CSV-based runs."""
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return "sha256:" + h.hexdigest()


def _fixture_dict(g: FixtureGame) -> dict[str, Any]:
    return {"match_id": g.match_id, "stage_label": g.stage.label if g.stage else None,
            "date": g.date.isoformat() if g.date else None, "start": g.start, "venue": g.venue,
            "home": g.home, "away": g.away, "home_order_known": g.ordered}


def build_lab(
    inputs: SeasonInputs,
    player_games: pd.DataFrame | None = None,
    *,
    n_sims: int = 100_000,
    seed: int = 2026,
    prefer_gpu: bool = True,
    replay_completed: bool = False,
    players_note: str = "",
) -> dict[str, Any]:
    state = assess(inputs)
    outlook = season_outlook(inputs, n_sims=n_sims, seed=seed, prefer_gpu=prefer_gpu,
                             replay_completed=replay_completed, state=state)
    names = inputs.names
    ratings = rate_teams(inputs.results, season=inputs.season, teams=state.entrants) if state.entrants else []
    this = [m for m in inputs.results if m.year == inputs.season]
    data_through = max((m.date[:10] for m in this), default=None)

    pg = player_games if player_games is not None else pd.DataFrame()
    if not pg.empty and "date" in pg.columns:
        pg = pg[pg["date"] < inputs.cutoff.isoformat()]
    form = player_form_table(pg) if not pg.empty else []
    profiles = team_profiles(team_game_stats(pg)) if not pg.empty else {}
    players: dict[str, Any] = {
        "status": "available" if form else "unavailable",
        "reason": "" if form else (players_note or "no player games for this season before the cutoff"),
        "unit": "lab_points",
        "window": {"type": "regular_season", "recent_games": 5, "min_games": 5,
                   "cutoff": inputs.cutoff.isoformat()},
        "rows": [asdict(p) for p in form],
        "in_form": [p.player_id or p.player for p in form if not p.small_sample][:IN_FORM_LIMIT],
        "recent_rise": [p.player_id or p.player for p in form if p.recent_rise][:15],
    }

    upcoming = []
    for g in state.next_stage:
        mb = matchup_breakdown(profiles, ratings, g.home, g.away, neutral=not g.ordered)
        upcoming.append({**_fixture_dict(g), "home_name": names.get(g.home, g.home),
                         "away_name": names.get(g.away, g.away), "prediction": asdict(mb.prediction),
                         "edges": [asdict(e) for e in mb.edges]})

    gf = next((m for m in reversed(this) if m.round.strip().lower() in {"grand final", "gf"}
               and m.home_score != m.away_score), None)
    if gf is not None and outlook["premier"] is not None:
        outlook["grand_final"] = {"match_id": gf.match_id, "date": gf.date[:10], "venue": gf.venue,
                                  "home": gf.home, "away": gf.away, "home_score": gf.home_score,
                                  "away_score": gf.away_score}
    provenance = {
        "input": inputs.source,
        "cutoff": inputs.cutoff.isoformat(),
        "data_through": data_through,
        "fixture": {"status": state.fixture_status, "source": inputs.fixture.source, "issues": state.issues},
        "rules": {"finals_format": state.finals_format, "finals_qualifiers": state.finals_qualifiers,
                  "games_per_club": state.games_per_club, "source": "supercoach_via.domain.season.season_rules"},
        "model_version": MODEL_VERSION,
        "audit_scope": AUDIT_SCOPE,
    }
    lab: dict[str, Any] = _clean({
        "schema": SCHEMA,
        "meta": {"season": inputs.season, "cutoff": inputs.cutoff.isoformat(), "data_through": data_through,
                 "backend": outlook["meta"]["backend"], "n_sims": n_sims, "seed": seed},
        "provenance": provenance,
        "clubs": {c: names.get(c, c) for c in state.entrants},
        "outlook": outlook,
        "ratings": sorted(({**asdict(r), "club_id": r.team, "name": names.get(r.team, r.team)} for r in ratings),
                          key=lambda r: -r["net"]),
        "next_stage": {"label": state.next_stage_label, "note": state.next_stage_note, "games": upcoming},
        "players": players,
        "team_profiles": profiles,
        "limitations": LIMITATIONS,
    })
    return lab


# ---------------------------------------------------------------- Markdown


def _pct(x: float | None) -> str:
    return "–" if x is None else f"{100 * x:.0f}%"


def _signed(x: float | None) -> str:
    return "–" if x is None else f"{x:+.1f}"


def render_markdown(a: dict[str, Any]) -> str:
    m, pv, o = a["meta"], a["provenance"], a["outlook"]
    out = [
        f"# Season Lab — {m['season']}",
        "",
        f"Results before {pv['cutoff']} (data through {pv['data_through'] or 'no games'}). "
        f"Fixture: {pv['fixture']['status']} ({pv['fixture']['source']}). "
        f"Finals rule: {pv['rules']['finals_format'] or 'not supported'}. Model {pv['model_version']}.",
        "",
        f"> {pv['audit_scope']}",
        "",
        "## Premiership outlook",
        "",
    ]
    if o["status"] == "completed":
        gf = o.get("grand_final")
        line = f"**{o['premier']['name']}** won the {m['season']} premiership."
        if gf:
            line += f" Grand Final {gf['date']}: {a['clubs'].get(gf['home'], gf['home'])} {gf['home_score']}, " \
                    f"{a['clubs'].get(gf['away'], gf['away'])} {gf['away_score']}."
        out += [line, "", "The season is complete, so no odds are shown."]
    elif o["status"] == "unavailable":
        out += [f"Season odds are withheld: {o['reason']}.", "", "The ladder below uses recorded results only."]
    else:
        if o["status"] == "hypothetical_replay":
            out += [f"**Hypothetical replay.** {o['reason']}", ""]
        out += [f"{m['n_sims']:,} simulations on `{m['backend']}`; {o['meta']['remaining_games']} home-and-away "
                "games left.", "",
                "| Team | Pts now | Exp. wins | Avg finish | Top 8 | Finals | Top 4 | Minor prem. | Flag |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for t in o["teams"]:
            flag = "out" if t["eliminated"] else _pct(t["premiership_prob"])
            out.append(f"| {t['name']} | {t['points_now']} | {t['expected_wins']:.1f} | {t['mean_position']:.1f} | "
                       f"{_pct(t['top8_prob'])} | {_pct(t['finals_prob'])} | {_pct(t['top4_prob'])} | "
                       f"{_pct(t['minor_premiership_prob'])} | {flag} |")
    if o["issues"]:
        out += ["", "Fixture notes:", *[f"- {i}" for i in o["issues"]]]
    out += ["", "## Ladder (recorded results)", "", "| # | Team | P | W | L | D | Pts | % |",
            "|---:|---|---:|---:|---:|---:|---:|---:|"]
    for i, r in enumerate(o["ladder"], start=1):
        pct = "–" if r["percentage"] is None else f"{r['percentage']:.1f}"
        out.append(f"| {i} | {r['name']} | {r['played']} | {r['wins']} | {r['losses']} | {r['draws']} | "
                   f"{r['points']} | {pct} |")
    out += ["", "## Team strength", "", "Points per game against an average team on a neutral ground.", "",
            "| Team | Net | Attack | Defence | Trend (5 games) |", "|---|---:|---:|---:|---:|"]
    for r in a["ratings"]:
        out.append(f"| {r['name']} | {_signed(r['net'])} | {_signed(r['attack'])} | {_signed(r['defence'])} | "
                   f"{_signed(r['trend'])} |")
    pl = a["players"]
    out += ["", "## Player form (regular season)", ""]
    if pl["status"] != "available":
        out.append(f"Unavailable: {pl['reason']}.")
    else:
        rows = {r["player_id"] or r["player"]: r for r in pl["rows"]}
        out += ["Lab points: AFL Fantasy-style points from public weights. Not SuperCoach scores.", "",
                "| Player | Club | Games | Last 5 | Season | Last game | Recent rise |",
                "|---|---|---:|---:|---:|---|---|"]
        for pid in pl["in_form"]:
            p = rows[pid]
            out.append(f"| {p['player']} | {a['clubs'].get(p['club_id'], p['club_id'])} | {p['games']} | "
                       f"{p['recent_avg']:.1f} | {p['season_avg']:.1f} | {p['last_date']} | "
                       f"{'yes' if p['recent_rise'] else ''} |")
    ns = a["next_stage"]
    label = ns["label"]
    title = ("" if not label else f": round {label}" if label.isdigit() else f": {label}")
    out += ["", f"## Next stage{title}", ""]
    if not ns["games"]:
        out.append(ns["note"] or "No upcoming games.")
    for g in ns["games"]:
        pr = g["prediction"]
        when = " ".join(x for x in (g["date"], g["start"], g["venue"]) if x)
        out += [f"### {g['home_name']} v {g['away_name']}" + (f" — {when}" if when else ""), ""]
        neutral = "" if g["home_order_known"] else " Home order unknown: no home advantage applied."
        out.append(f"{g['home_name']} win chance {_pct(pr['home_win_prob'])}; expected margin "
                   f"{_signed(pr['expected_margin'])} points (80% range {_signed(pr['margin_low'])} to "
                   f"{_signed(pr['margin_high'])}).{neutral}")
        out.append("")
    out += ["## Limitations", "", *[f"- {x}" for x in a["limitations"]]]
    return "\n".join(out).rstrip() + "\n"
