"""Validate Season Lab output (``seasonlab/2``) and link it to the release's own IDs.

The Lab JSON is an explicit, optional release input. It is published only when it was built
from the same snapshot as the release; otherwise, or when it is malformed, the release carries
an ``unavailable`` resource with the reason. Player, club and match IDs that the release does
not hold are published as null (shown unlinked), never guessed from names.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pydantic import ValidationError

from supercoach_via.publish.view_models import LabClub, LabClubRef, LabGame, LabPlayer, SeasonLabRelease

LAB_SCHEMA = "seasonlab/2"


def unavailable(reason: str) -> SeasonLabRelease:
    return SeasonLabRelease(
        status="unavailable", reason=reason, season=None, cutoff=None, data_through=None, input_snapshot_id=None,
        model_version=None, fixture_status=None, fixture_source=None, fixture_issues=[], finals_format=None,
        audit_scope=None, outlook_status=None, outlook_reason=None, phase=None, premier=None, runner_up=None,
        clubs=[], next_stage_label=None, next_stage_note=None, games=[], players_status=None, players_reason=None,
        players_unit="lab_points", players_window=None, players=[], limitations=[],
    )


def _ref(v: Any, clubs: set[str]) -> LabClubRef | None:
    if not v:
        return None
    return LabClubRef(club_id=str(v["club_id"]) if v["club_id"] in clubs else None, name=str(v["name"]))


def _opt(v: Any) -> float | None:
    return None if v is None else float(v)


def season_lab_resource(
    lab: Mapping[str, Any], *, snapshot_id: str, players: set[str], clubs: set[str], matches: set[str]
) -> SeasonLabRelease:
    try:
        return _resource(lab, snapshot_id=snapshot_id, players=players, clubs=clubs, matches=matches)
    except (KeyError, TypeError, ValueError, AttributeError, ValidationError) as exc:
        return unavailable(f"Season Lab output is malformed ({type(exc).__name__}); nothing from it is shown")


def _resource(
    lab: Mapping[str, Any], *, snapshot_id: str, players: set[str], clubs: set[str], matches: set[str]
) -> SeasonLabRelease:
    if lab.get("schema") != LAB_SCHEMA:
        return unavailable(f"Season Lab schema {lab.get('schema')!r} is not {LAB_SCHEMA}")
    prov = lab["provenance"]
    source = prov["input"]
    if source.get("snapshot_id") != snapshot_id:
        return unavailable("Season Lab output was built from a different snapshot (or from CSV files), "
                           "so it cannot be checked against this release")
    out = lab["outlook"]
    odds = {t["club_id"]: t for t in out["teams"]}
    club_rows = []
    for pos, row in enumerate(out["ladder"], start=1):
        t = odds.get(row["club_id"])
        club_rows.append(LabClub(
            club_id=row["club_id"] if row["club_id"] in clubs else None, name=str(row["name"]), position=pos,
            played=int(row["played"]), wins=int(row["wins"]), draws=int(row["draws"]), losses=int(row["losses"]),
            points=int(row["points"]), percentage=_opt(row.get("percentage")),
            eliminated=bool(t["eliminated"]) if t else False,
            premiership_prob=_opt(t["premiership_prob"]) if t else None,
            finals_prob=_opt(t.get("finals_prob")) if t else None,
            top4_prob=_opt(t.get("top4_prob")) if t else None,
            expected_wins=_opt(t.get("expected_wins")) if t else None,
        ))
    ns = lab["next_stage"]
    games = []
    for g in ns["games"]:
        pred = g.get("prediction") or {}
        games.append(LabGame(
            match_id=g["match_id"] if g.get("match_id") in matches else None,
            home_club_id=g["home"] if g["home"] in clubs else None,
            away_club_id=g["away"] if g["away"] in clubs else None,
            home_name=str(g["home_name"]), away_name=str(g["away_name"]),
            home_order_known=bool(g["home_order_known"]),
            home_win_prob=_opt(pred.get("home_win_prob")), expected_margin=_opt(pred.get("expected_margin")),
        ))
    pl = lab["players"]
    window = pl.get("window")
    win_text = (f"last {window['recent_games']} regular-season games before {window['cutoff']}"
                if isinstance(window, Mapping) else None)
    player_rows = [
        LabPlayer(
            player_id=r["player_id"] if r.get("player_id") in players else None, name=str(r["player"]),
            club_id=r["club_id"] if r.get("club_id") in clubs else None, games=int(r["games"]),
            season_lab_points=_opt(r.get("season_avg")), recent_lab_points=_opt(r.get("recent_avg")),
            small_sample=bool(r["small_sample"]), recent_rise=bool(r["recent_rise"]), last_date=r.get("last_date"),
        )
        for r in pl.get("rows", [])
    ]
    rules = prov["rules"]
    return SeasonLabRelease(
        status="available", reason=None, season=int(lab["meta"]["season"]), cutoff=str(prov["cutoff"]),
        data_through=prov.get("data_through"), input_snapshot_id=snapshot_id, model_version=str(prov["model_version"]),
        fixture_status=prov["fixture"]["status"], fixture_source=prov["fixture"]["source"],
        fixture_issues=[str(x) for x in prov["fixture"]["issues"]], finals_format=rules.get("finals_format"),
        audit_scope=str(prov["audit_scope"]), outlook_status=out["status"], outlook_reason=out.get("reason") or None,
        phase=out["phase"], premier=_ref(out.get("premier"), clubs), runner_up=_ref(out.get("runner_up"), clubs),
        clubs=club_rows, next_stage_label=ns.get("label"), next_stage_note=ns.get("note") or None, games=games,
        players_status=pl["status"], players_reason=pl.get("reason") or None, players_unit="lab_points",
        players_window=win_text, players=player_rows, limitations=[str(x) for x in lab["limitations"]],
    )
