"""Season Lab output enters a release only through validation and ID linking."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from supercoach_via.publish.season_lab import season_lab_resource, unavailable
from supercoach_via.publish.view_models import PUBLIC_MODELS, SeasonLabRelease

SNAP = "sha256:" + "a" * 64


def _lab(**over: object) -> dict:
    lab = {
        "schema": "seasonlab/2",
        "meta": {"season": 2026, "cutoff": "2026-09-06", "data_through": "2026-09-05"},
        "provenance": {
            "input": {"kind": "snapshot", "snapshot_id": SNAP},
            "cutoff": "2026-09-06", "data_through": "2026-09-05",
            "fixture": {"status": "complete", "source": "rule", "issues": []},
            "rules": {"finals_format": "wildcard_ten", "finals_qualifiers": 10, "games_per_club": 23},
            "model_version": "seasonlab-sim-2", "audit_scope": "2026 only.",
        },
        "outlook": {
            "status": "available", "reason": "", "phase": "finals", "fixture_status": "complete",
            "premier": None, "runner_up": None,
            "ladder": [{"club_id": "a", "name": "Club A", "played": 23, "wins": 19, "draws": 0, "losses": 4,
                        "points": 76, "percentage": 137.2},
                       {"club_id": "b", "name": "Club B", "played": 23, "wins": 3, "draws": 0, "losses": 20,
                        "points": 12, "percentage": None}],
            "teams": [{"club_id": "a", "name": "Club A", "eliminated": False, "premiership_prob": 0.6,
                       "finals_prob": 1.0, "top4_prob": 1.0, "expected_wins": 19.0},
                      {"club_id": "b", "name": "Club B", "eliminated": True, "premiership_prob": 0.0,
                       "finals_prob": 0.0, "top4_prob": 0.0, "expected_wins": 3.0}],
        },
        "next_stage": {"label": "Semi Final", "note": "rule", "games": [
            {"match_id": None, "home": "a", "away": "b", "home_name": "Club A", "away_name": "Club B",
             "home_order_known": False, "prediction": {"home_win_prob": 0.7, "expected_margin": 20.0}}]},
        "players": {"status": "available", "reason": "", "unit": "lab_points",
                    "window": {"type": "regular_season", "recent_games": 5, "min_games": 5, "cutoff": "2026-09-06"},
                    "rows": [{"player_id": "p1", "player": "Player One", "club_id": "a", "games": 11,
                              "season_avg": 112.4, "recent_avg": 131.6, "small_sample": False,
                              "recent_rise": True, "last_date": "2026-09-05"},
                             {"player_id": "ghost", "player": "Not In Release", "club_id": "zz", "games": 2,
                              "season_avg": 50.0, "recent_avg": 50.0, "small_sample": True,
                              "recent_rise": False, "last_date": "2026-04-01"}]},
        "limitations": ["Lab points are not SuperCoach scores."],
    }
    lab.update(over)
    return lab


def _build(lab: dict) -> SeasonLabRelease:
    return season_lab_resource(lab, snapshot_id=SNAP, players={"p1"}, clubs={"a", "b"}, matches=set())


def test_valid_lab_is_published_with_links_units_and_provenance() -> None:
    r = _build(_lab())
    assert r.status == "available"
    assert r.input_snapshot_id == SNAP and r.cutoff == "2026-09-06" and r.model_version == "seasonlab-sim-2"
    assert r.players_unit == "lab_points"
    assert [c.club_id for c in r.clubs] == ["a", "b"] and r.clubs[1].eliminated
    assert r.clubs[1].percentage is None
    p1, ghost = r.players
    assert p1.player_id == "p1" and p1.recent_rise
    assert ghost.player_id is None and ghost.club_id is None  # not linkable in this release
    g = r.games[0]
    assert g.match_id is None and not g.home_order_known and g.home_win_prob == 0.7
    assert "SuperCoach" in r.limitations[0]
    assert "season_lab" in PUBLIC_MODELS


def test_lab_from_another_snapshot_is_unavailable() -> None:
    lab = _lab()
    lab["provenance"]["input"]["snapshot_id"] = "sha256:" + "b" * 64
    r = _build(lab)
    assert r.status == "unavailable"
    assert "different snapshot" in (r.reason or "")
    assert r.clubs == [] and r.players == []


@pytest.mark.parametrize("bad", [{"schema": "seasonlab/1"}, {"outlook": "nope"}])
def test_malformed_lab_is_unavailable_not_a_crash(bad: dict) -> None:
    r = _build(_lab(**bad))
    assert r.status == "unavailable"
    assert r.reason


def test_completed_season_keeps_the_premier_and_no_odds() -> None:
    lab = _lab()
    lab["outlook"].update(status="completed", phase="completed", teams=[],
                          premier={"club_id": "a", "name": "Club A"}, runner_up={"club_id": "b", "name": "Club B"})
    r = _build(lab)
    assert r.outlook_status == "completed"
    assert r.premier is not None and r.premier.club_id == "a"
    assert all(c.premiership_prob is None for c in r.clubs)


def test_unavailable_resource_serialises(tmp_path: Path) -> None:
    r = unavailable("no Season Lab output attached to this release")
    assert json.loads(r.model_dump_json())["status"] == "unavailable"


def test_builder_publishes_lab_only_when_given_and_release_validates(tmp_path_factory: pytest.TempPathFactory) -> None:
    from supercoach_via.publish import builder as B
    from tests.scvia.unit.demo_release_env import context_for, demo_env

    env = demo_env(tmp_path_factory.getbasetemp())
    snap = env.snapshot.snapshot_id
    lab = _lab()
    lab["provenance"]["input"]["snapshot_id"] = snap
    path = tmp_path_factory.mktemp("lab") / "season_lab_2026.json"
    path.write_text(json.dumps(lab), encoding="utf-8")
    cand = B.build_release(env.snapshot, B.ReleaseInputs(demo=True, season_lab=path),
                           context_for(env, tmp_path_factory.mktemp("dist-lab")))
    assert cand.ok, cand.validation.issues[:5]
    pub = json.loads((cand.public_dir / "lab" / "index.json").read_text(encoding="utf-8"))
    assert pub["status"] == "available" and pub["input_snapshot_id"] == snap
    assert pub["players"][0]["player_id"] is None  # synthetic ids are not demo players: shown unlinked
    release = json.loads((cand.public_dir / "release.json").read_text(encoding="utf-8"))
    assert "lab/index.json" in json.dumps(release)
