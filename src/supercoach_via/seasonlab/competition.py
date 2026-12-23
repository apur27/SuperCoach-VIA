"""Season Lab inputs and season state: results, fixture, entrants, coverage, cutoff.

Rules (each is tested in ``tests/scvia/unit/test_seasonlab_competition.py``):

* **Cutoff.** One forecast cutoff date for everything: a result counts only if its match date is
  BEFORE the cutoff. A replay (``replay_fixture=True``) turns later home-and-away rows into the
  fixture with their scores removed; later finals are dropped (finals pairings are not known
  in advance).
* **Stages** come from :func:`supercoach_via.domain.season.parse_stage`. Source round labels are
  kept as written (in the 2026 source, label "1" is the Opening Round). No round offset is used.
* **Entrants** are the clubs in this season's results plus the clubs in its fixture. Historical
  clubs never enter by default; a fixture club that is not a valid club for the season is an
  error.
* **Fixture coverage.** ``missing``: no fixture source, or the source failed. ``partial``: the
  fixture does not prove that every club's season is covered (or it conflicts with results).
  ``complete``: every entrant's played + scheduled home-and-away games equal the known games
  per club. An empty fixture is never proof that a season ended; only results can prove that.
* **Phase.** ``completed`` when a Grand Final has a winner; ``finals`` when any final is
  recorded; else ``home_and_away`` or ``preseason``.
"""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from datetime import date
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from supercoach_via.domain.schemas import StageType
from supercoach_via.domain.season import Stage, make_match_id, parse_stage, season_rules
from supercoach_via.seasonlab.finals import FinalsMismatchError, SlotOutcome, resolve_bracket
from supercoach_via.seasonlab.ratings import Match

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ALIASES = REPO_ROOT / "config" / "team_aliases.csv"
HISTORY_YEARS = 3

FixtureStatus = Literal["missing", "partial", "complete"]
Phase = Literal["preseason", "home_and_away", "finals", "completed"]


class FixtureError(ValueError):
    """The fixture names a club that cannot take part in the season."""


@dataclass(frozen=True)
class FixtureGame:
    home: str
    away: str
    stage: Stage | None  # None: the source gives no stage (two-column CSV)
    match_id: str | None = None
    date: date | None = None
    start: str | None = None
    venue: str | None = None
    ordered: bool = True  # False: home/away order unknown, so no home-ground advantage

    @property
    def pair(self) -> frozenset[str]:
        return frozenset((self.home, self.away))


@dataclass(frozen=True)
class Fixture:
    kind: Literal["missing", "listed"]
    games: tuple[FixtureGame, ...]
    source: str

    @classmethod
    def missing(cls, source: str) -> Fixture:
        return cls("missing", (), source)

    @classmethod
    def listed(cls, games: Iterable[FixtureGame], source: str) -> Fixture:
        return cls("listed", tuple(games), source)


@dataclass
class SeasonInputs:
    season: int
    results: list[Match]  # completed games before the cutoff (this season and earlier)
    fixture: Fixture
    names: dict[str, str]  # club id -> display name
    known_clubs: set[str]  # clubs that may take part in this season
    cutoff: date
    games_per_club: int | None = None  # None: use season_rules(season)
    source: dict[str, Any] = field(default_factory=dict)


@dataclass
class SeasonState:
    phase: Phase
    fixture_status: FixtureStatus
    entrants: list[str]
    ladder: list[dict[str, Any]]
    remaining: list[FixtureGame]
    next_stage: list[FixtureGame]
    next_stage_label: str | None
    next_stage_note: str
    finals_results: list[Match]
    bracket: list[SlotOutcome]
    premier: str | None
    runner_up: str | None
    odds_available: bool
    reason: str
    issues: list[str]
    finals_format: str | None
    finals_qualifiers: int | None
    games_per_club: int | None


# ---------------------------------------------------------------- helpers


def stage_of(m: Match) -> Stage:
    return parse_stage(m.round)


def is_regular(m: Match) -> bool:
    return stage_of(m).stage_type is StageType.REGULAR


def ladder(results: Sequence[Match], season: int, entrants: Iterable[str] = ()) -> list[dict[str, Any]]:
    """Ladder from completed home-and-away games (finals excluded). Entrants with no game get a row."""
    rows: dict[str, dict[str, Any]] = {}

    def row(team: str) -> dict[str, Any]:
        return rows.setdefault(team, {"team": team, "played": 0, "wins": 0, "draws": 0, "losses": 0,
                                      "points": 0, "points_for": 0, "points_against": 0})

    for team in entrants:
        row(team)
    for g in results:
        if g.year != season or not is_regular(g):
            continue
        for team, pf, pa in ((g.home, g.home_score, g.away_score), (g.away, g.away_score, g.home_score)):
            r = row(team)
            r["played"] += 1
            r["points_for"] += pf
            r["points_against"] += pa
            if pf > pa:
                r["wins"] += 1
                r["points"] += 4
            elif pf == pa:
                r["draws"] += 1
                r["points"] += 2
            else:
                r["losses"] += 1
    for r in rows.values():
        r["percentage"] = 100.0 * r["points_for"] / r["points_against"] if r["points_against"] else None
    return sorted(rows.values(), key=lambda r: (-r["points"], -(r["percentage"] if r["percentage"] is not None
                                                                 else (1e9 if r["points_for"] else 0.0)), r["team"]))


# ---------------------------------------------------------------- fixture sources


def _opt(row: dict[str, str], key: str) -> str | None:
    v = (row.get(key) or "").strip()
    return v or None


def read_fixture_csv(path: Path) -> list[FixtureGame]:
    """Read a fixture CSV.

    Two-column form (documented): ``home,away`` in home order, stage unknown. Extended form adds
    any of ``match_id, stage, date (YYYY-MM-DD), start, venue, neutral`` (``true`` = unordered).
    """
    out: list[FixtureGame] = []
    with Path(path).open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            home, away = _opt(r, "home"), _opt(r, "away")
            if not home or not away:
                continue
            stage = _opt(r, "stage")
            d = _opt(r, "date")
            out.append(
                FixtureGame(
                    home=home,
                    away=away,
                    stage=parse_stage(stage) if stage else None,
                    match_id=_opt(r, "match_id"),
                    date=date.fromisoformat(d) if d else None,
                    start=_opt(r, "start"),
                    venue=_opt(r, "venue"),
                    ordered=(_opt(r, "neutral") or "").lower() not in {"true", "1", "yes"},
                )
            )
    return out


def scraped_fixture(fetch: Any, season: int, *, first_round: int, last_round: int = 30) -> Fixture:
    """Fixture from ``fetch(season, round) -> set of unordered pairs | None`` (afltables).

    A failure before any round is read gives a ``missing`` fixture; ``None`` for a later round
    ends the home-and-away list. Pairs carry no home order, so they are neutral.
    """
    games: list[FixtureGame] = []
    for rnd in range(first_round, last_round + 1):
        try:
            pairs = fetch(season, rnd)
        except Exception as exc:  # noqa: BLE001 - any network/parse failure: source missing
            if not games:
                return Fixture.missing(f"afltables fixture fetch failed: {type(exc).__name__}")
            return Fixture.listed(games, f"afltables (stopped at round {rnd}: {type(exc).__name__})")
        if pairs is None:
            if not games and rnd == first_round:
                return Fixture.missing(f"afltables lists no round {rnd}")
            break
        for pair in sorted(pairs, key=sorted):
            a, b = sorted(pair)
            games.append(FixtureGame(home=a, away=b, stage=parse_stage(str(rnd)), ordered=False))
    return Fixture.listed(games, "afltables season page (unordered pairs)")


# ---------------------------------------------------------------- loaders


def _cut(results: Iterable[Match], cutoff: date) -> list[Match]:
    key = cutoff.isoformat()
    return [m for m in results if m.date[:10] < key]


def _replayed_fixture(season_rows: Iterable[Match], cutoff: date) -> Fixture:
    key = cutoff.isoformat()
    games = [
        FixtureGame(home=m.home, away=m.away, stage=stage_of(m), match_id=m.match_id,
                    date=date.fromisoformat(m.date[:10]), start=m.date[11:16] or None, venue=m.venue,
                    ordered=not m.neutral)
        for m in season_rows
        if m.date[:10] >= key and is_regular(m)
    ]
    return Fixture.listed(games, f"replayed schedule from source rows dated on/after {key} (scores removed)")


def _map_fixture(fx: Fixture, resolve: Any) -> Fixture:
    return replace(fx, games=tuple(replace(g, home=resolve(g.home), away=resolve(g.away)) for g in fx.games))


def load_csv_inputs(
    matches_dir: Path,
    *,
    season: int,
    fixture: Fixture,
    cutoff: date,
    replay_fixture: bool = False,
    aliases: Path = DEFAULT_ALIASES,
    games_per_club: int | None = None,
) -> SeasonInputs:
    """Inputs from legacy ``matches_<year>.csv`` files, with club names resolved to snapshot club ids."""
    from supercoach_via.domain.ids import ClubRegistry
    from supercoach_via.seasonlab.ratings import load_matches_csv

    registry = ClubRegistry.from_csv(aliases)
    raw = load_matches_csv(Path(matches_dir), years=range(season - HISTORY_YEARS, season + 1))
    names: dict[str, str] = {}

    def club(name: str, year: int) -> str:
        cid = registry.resolve(name, year) or name
        names.setdefault(cid, name)
        return cid

    rows: list[Match] = []
    occurrences: Counter[tuple[int, str, frozenset[str]]] = Counter()
    for m in raw:
        h, a = club(m.home, m.year), club(m.away, m.year)
        st = parse_stage(m.round)
        key = (m.year, st.stage_id, frozenset((h, a)))
        try:  # same surrogate as the snapshot builder (domain.season.make_match_id)
            mid: str | None = make_match_id(m.year, st.stage_id, h, a, occurrences[key])
        except ValueError:  # an unresolved source name is not a safe id
            mid = None
        occurrences[key] += 1
        rows.append(replace(m, home=h, away=a, match_id=mid))
    known = {a.club_id for a in registry.aliases if a.valid(season)}
    for alias in registry.aliases:
        if alias.is_primary:
            names[alias.club_id] = alias.club_name
    if replay_fixture:
        fixture = _replayed_fixture([m for m in rows if m.year == season], cutoff)
    else:
        fixture = _map_fixture(fixture, lambda n: n if n in known else club(n, season))
    return SeasonInputs(
        season=season,
        results=_cut(rows, cutoff),
        fixture=fixture,
        names=names,
        known_clubs=known,
        cutoff=cutoff,
        games_per_club=games_per_club,
        source={"kind": "legacy_csv", "path": str(matches_dir), "aliases": str(aliases)},
    )


def _int(value: Any) -> int:
    return int(value)


def _day(value: Any) -> date:
    return pd.Timestamp(value).date()


def _null(value: Any) -> bool:
    """True for None, NaN, NaT and pandas.NA (snapshot cells read through pandas)."""
    return bool(pd.isna(value))


def load_snapshot_inputs(
    data_root: Path,
    *,
    season: int,
    fixture: Fixture | None,
    cutoff: date,
    replay_fixture: bool = False,
    selector: str = "current",
    games_per_club: int | None = None,
) -> SeasonInputs:
    """Inputs from an accepted snapshot (stable match/club ids, venues, start times).

    Scheduled (unplayed) snapshot matches form the fixture when no other fixture is given; the
    snapshot's own ``schedule_complete`` flag is not trusted on its own, coverage is checked.
    """
    from supercoach_via.storage.queries import SnapshotQuery
    from supercoach_via.storage.snapshots import load_snapshot

    manifest = load_snapshot(Path(data_root), selector)
    years = {str(y) for y in range(season - HISTORY_YEARS, season + 1)}
    with SnapshotQuery(Path(data_root), manifest, tables={"matches", "clubs"}, partitions={"matches": years}) as q:
        df = q.df(
            "SELECT match_id, season, stage_label, home_club_id, away_club_id, venue_id, local_start, match_date, "
            "status, home_score, away_score FROM matches "
            "ORDER BY match_date NULLS LAST, local_start NULLS LAST, match_id"
        )
        clubs = q.df("SELECT club_id, name, first_season, last_season FROM clubs")
    names = {str(r.club_id): str(r.name) for r in clubs.itertuples()}
    known = {
        str(r.club_id) for r in clubs.itertuples()
        if (_null(r.first_season) or _int(r.first_season) <= season)
        and (_null(r.last_season) or _int(r.last_season) >= season)
    }
    done: list[Match] = []
    scheduled: list[FixtureGame] = []
    for r in df.itertuples():
        d = None if _null(r.match_date) else _day(r.match_date)
        start = None if _null(r.local_start) else str(r.local_start)
        when = start or (d.isoformat() if d else "")
        venue = None if _null(r.venue_id) else str(r.venue_id)
        if r.status == "complete" and not _null(r.home_score) and not _null(r.away_score):
            done.append(Match(date=when, round=str(r.stage_label), year=_int(r.season), home=str(r.home_club_id),
                              away=str(r.away_club_id), home_score=_int(r.home_score), away_score=_int(r.away_score),
                              match_id=str(r.match_id), venue=venue))
        elif _int(r.season) == season and parse_stage(str(r.stage_label)).stage_type is StageType.REGULAR:
            scheduled.append(FixtureGame(home=str(r.home_club_id), away=str(r.away_club_id),
                                         stage=parse_stage(str(r.stage_label)), match_id=str(r.match_id), date=d,
                                         start=start[11:16] if start and len(start) >= 16 else None, venue=venue))
    if replay_fixture:
        fx = _replayed_fixture([m for m in done if m.year == season], cutoff)
        fx = replace(fx, games=fx.games + tuple(g for g in scheduled if g.date is None or g.date >= cutoff))
    elif fixture is not None:
        fx = fixture
    elif scheduled:
        fx = Fixture.listed(scheduled, f"snapshot scheduled matches ({manifest.snapshot_id})")
    else:
        fx = Fixture.missing(f"snapshot {manifest.snapshot_id} has no scheduled matches for {season}")
    return SeasonInputs(
        season=season,
        results=_cut(done, cutoff),
        fixture=fx,
        names=names,
        known_clubs=known,
        cutoff=cutoff,
        games_per_club=games_per_club,
        source={"kind": "snapshot", "snapshot_id": manifest.snapshot_id, "created_at": manifest.created_at.isoformat()},
    )


# ---------------------------------------------------------------- assessment


def _clean_fixture(fx: Fixture, played: Sequence[Match], issues: list[str]) -> list[FixtureGame]:
    """Drop duplicates and games already played; neutralise conflicting home orders."""
    kept: list[FixtureGame] = []
    by_key: dict[tuple[str, frozenset[str]], int] = {}
    for g in fx.games:
        if g.home == g.away:
            issues.append(f"fixture row {g.home} v {g.away} names one club twice; ignored")
            continue
        if g.stage is None:
            dup = next((k for k in kept if k.stage is None and k.home == g.home and k.away == g.away
                        and g.date is not None and k.date == g.date), None)
            if dup is not None:
                issues.append(f"duplicate fixture row {g.home} v {g.away} on {g.date}; kept once")
                continue
            kept.append(g)
            continue
        key = (g.stage.stage_id, g.pair)
        if key in by_key:
            prev = kept[by_key[key]]
            if (prev.home, prev.away) == (g.home, g.away):
                issues.append(f"duplicate fixture row {g.home} v {g.away} in stage {g.stage.label}; kept once")
            else:
                issues.append(f"home order conflicts for {prev.home} v {prev.away} in stage {g.stage.label}; "
                              "treated as neutral")
                kept[by_key[key]] = replace(prev, ordered=False)
            continue
        by_key[key] = len(kept)
        kept.append(g)
    played_keys = Counter((stage_of(m).stage_id, frozenset((m.home, m.away))) for m in played)
    remaining = []
    for g in kept:
        if g.stage is not None:
            key = (g.stage.stage_id, g.pair)
            if played_keys[key] > 0:
                played_keys[key] -= 1
                continue
        remaining.append(g)
    return remaining


FINALS_NAMES = {"wf": "Wildcard", "qf": "Qualifying", "ef": "Elimination", "sf": "Semi", "pf": "Preliminary",
                "gf": "Grand"}
FINALS_WEEK = {"wf": 0, "qf": 1, "ef": 1, "sf": 2, "pf": 3, "gf": 4}


def _next_finals(bracket: Sequence[SlotOutcome]) -> tuple[list[FixtureGame], str | None, str]:
    """Finals whose two clubs are known from the rule and recorded results, and that have no result yet."""
    ready = [s for s in bracket if s.a and s.b and s.winner is None]
    if not ready:
        return [], None, ""
    week = min(FINALS_WEEK[s.stage_id] for s in ready)
    ready = [s for s in ready if FINALS_WEEK[s.stage_id] == week]
    stages = list(dict.fromkeys(s.stage_id for s in ready))
    words = [FINALS_NAMES[st] for st in stages]
    label = (" and ".join(words) + " Finals") if len(words) > 1 else f"{words[0]} Final"
    games = [FixtureGame(home=str(s.a), away=str(s.b), stage=parse_stage(s.stage_id.upper()), ordered=False)
             for s in ready]
    note = "Teams from the finals rule and recorded results; dates, venues and home order are not in the data."
    return games, label, note


def _next_stage(remaining: Sequence[FixtureGame], fixture: Fixture) -> tuple[list[FixtureGame], str | None, str]:
    if not remaining:
        if fixture.kind == "missing":
            return [], None, "The fixture is not available, so the next round is not shown."
        return [], None, "No home-and-away games remain."
    if any(g.stage is None for g in remaining):
        return [], None, "The fixture has no stage information, so the next round is not shown."
    first = min(remaining, key=lambda g: (g.stage.nominal_rank, g.date or date.max))  # type: ignore[union-attr]
    stage_id = first.stage.stage_id  # type: ignore[union-attr]
    games = sorted((g for g in remaining if g.stage.stage_id == stage_id),  # type: ignore[union-attr]
                   key=lambda g: (g.date or date.max, g.start or "", g.home))
    return games, first.stage.label, ""  # type: ignore[union-attr]


def assess(inputs: SeasonInputs) -> SeasonState:
    season = inputs.season
    rules = season_rules(season)
    gpc = inputs.games_per_club if inputs.games_per_club is not None else rules.games_per_club
    fmt, quals = rules.finals_format, rules.finals_qualifiers
    issues: list[str] = []
    this = [m for m in inputs.results if m.year == season]
    regular = [m for m in this if is_regular(m)]
    finals = [m for m in this if stage_of(m).stage_type is StageType.FINAL]
    decided = [m for m in finals if m.home_score != m.away_score]  # a drawn final is replayed

    for g in inputs.fixture.games:
        for c in (g.home, g.away):
            if c not in inputs.known_clubs:
                raise FixtureError(f"fixture names {c!r}, which is not a club in {season}")

    remaining = _clean_fixture(inputs.fixture, regular, issues)
    entrants = sorted({c for m in regular for c in (m.home, m.away)} | {c for g in remaining for c in (g.home, g.away)}
                      | {c for m in finals for c in (m.home, m.away)})
    table = ladder(inputs.results, season, entrants)

    premier = runner_up = None
    gf = [m for m in decided if stage_of(m).stage_id == "gf"]
    if gf:
        last = gf[-1]
        premier, runner_up = ((last.home, last.away) if last.home_score > last.away_score else (last.away, last.home))
    phase: Phase = "completed" if premier else ("finals" if finals else ("home_and_away" if regular else "preseason"))

    played = Counter(c for m in regular for c in (m.home, m.away))
    scheduled = Counter(c for g in remaining for c in (g.home, g.away))
    status: FixtureStatus
    reason = ""
    over = [c for c in entrants if gpc is not None and played[c] + scheduled[c] > gpc]
    for c in over:
        issues.append(f"{c} has more than {gpc} home-and-away games in results plus fixture")
    if phase in ("finals", "completed"):
        status = "complete"
        remaining = []
    elif over:
        status, reason = "partial", "fixture conflicts with recorded results"
    elif gpc is not None and entrants and all(played[c] >= gpc for c in entrants) and len(entrants) >= (quals or 0):
        status = "complete"  # results prove the home-and-away season is over
        remaining = []
    elif inputs.fixture.kind == "missing":
        status, reason = "missing", f"no fixture: {inputs.fixture.source}"
    elif gpc is None:
        status, reason = "partial", f"games per club unknown for {season}; fixture coverage cannot be proven"
    elif entrants and all(played[c] + scheduled[c] == gpc for c in entrants):
        status = "complete"
    else:
        short = sum(max(gpc - played[c] - scheduled[c], 0) for c in entrants)
        status, reason = "partial", f"fixture is short of about {max(short // 2, 1)} home-and-away games"

    nxt, nxt_label, nxt_note = (_next_stage(remaining, inputs.fixture) if phase in ("preseason", "home_and_away")
                                else ([], None, ""))
    regular_done = phase == "home_and_away" and not remaining and status == "complete"

    bracket: list[SlotOutcome] = []
    if fmt is not None and (phase in ("finals", "completed") or regular_done):
        seeds = [r["team"] for r in table][: quals or 0]
        try:
            bracket = resolve_bracket(fmt, seeds, _finals_by_stage(decided))
        except FinalsMismatchError as exc:
            issues.append(str(exc))
            reason = "recorded finals do not match the finals rule for this season"
    if phase == "finals" or regular_done:
        nxt, nxt_label, nxt_note = _next_finals(bracket)

    if phase == "completed":
        odds, reason = False, reason or "season complete: the premier is recorded"
    elif fmt is None:
        odds = False
        reason = "; ".join(x for x in (reason, f"finals system for {season} is not supported") if x)
    elif phase == "finals":
        odds = bool(bracket)
    elif status != "complete":
        odds = False
    elif quals is not None and len(entrants) < quals:
        odds, reason = False, f"only {len(entrants)} clubs known; {quals} qualify for finals"
    else:
        odds = True
    return SeasonState(
        phase=phase, fixture_status=status, entrants=entrants, ladder=table, remaining=remaining,
        next_stage=nxt, next_stage_label=nxt_label, next_stage_note=nxt_note, finals_results=decided,
        bracket=bracket, premier=premier, runner_up=runner_up, odds_available=odds, reason=reason, issues=issues,
        finals_format=fmt, finals_qualifiers=quals, games_per_club=gpc,
    )


def _finals_by_stage(finals: Sequence[Match]) -> dict[str, list[tuple[str, str]]]:
    out: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for m in finals:
        w, l_ = (m.home, m.away) if m.home_score > m.away_score else (m.away, m.home)
        out[stage_of(m).stage_id].append((w, l_))
    return dict(out)
