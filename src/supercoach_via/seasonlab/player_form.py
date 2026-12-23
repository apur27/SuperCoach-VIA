"""Player form for one season.

Unit: **Lab points**, computed with the public AFL Fantasy weights (kick 3, handball 2, mark 3,
tackle 4, free for 1, free against -3, hit-out 1, goal 6, behind 1). Lab points are not
disposals and not SuperCoach scores: official SuperCoach scores are not in this repository and
are never inferred. Price, role, injury and availability are not in the box score either.

Windows: the form window is the regular season only; finals are counted separately. The last
appearance includes finals. Players with fewer than ``min_games`` regular-season games stay in
the table with ``small_sample=True``. "Recent rise" (``recent_rise``; ``breakout`` is a kept
alias) only DESCRIBES the past: in a review of 2023-26 the season-to-date average predicted the
next three games better than the last-five average. It is not a buy signal.

The snapshot path (:func:`snapshot_player_games`) keeps stable player, club and match ids and
the source's blank-cell rule (an unrecorded stat is null, not zero). The legacy CSV loader is
kept for compatibility only.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd

FANTASY_WEIGHTS: dict[str, float] = {
    "kicks": 3,
    "handballs": 2,
    "marks": 3,
    "tackles": 4,
    "free_kicks_for": 1,
    "free_kicks_against": -3,
    "hit_outs": 1,
    "goals": 6,
    "behinds": 1,
}
SUFFIX = "_performance_details.csv"


#: snapshot column -> legacy column name used by this module
SNAPSHOT_RENAMES: dict[str, str] = {
    "hitouts": "hit_outs",
    "frees_for": "free_kicks_for",
    "frees_against": "free_kicks_against",
    "goal_assists": "goal_assist",
}


@dataclass(frozen=True)
class PlayerForm:
    player: str
    team: str
    games: int  # regular-season games in the window
    season_avg: float
    recent_avg: float
    form_delta: float
    consistency: float
    ceiling: float
    floor: float
    disposals_avg: float
    goals_avg: float
    breakout: bool  # compatible alias of recent_rise
    player_id: str = ""
    club_id: str = ""
    first_date: str | None = None
    last_date: str | None = None  # last appearance, finals included
    last_match_id: str | None = None
    finals_games: int = 0
    small_sample: bool = False
    recent_rise: bool = False
    window: int = 5


def fantasy_points(df: pd.DataFrame) -> pd.Series:
    total = pd.Series(0.0, index=df.index)
    for col, w in FANTASY_WEIGHTS.items():
        if col in df.columns:
            total = total + pd.to_numeric(df[col], errors="coerce").fillna(0) * w
    return total


def _last_year(path: Path) -> int | None:
    """Year of the last data row, read from the file tail (files are in date order)."""
    with path.open("rb") as fh:
        fh.seek(0, 2)
        size = fh.tell()
        fh.seek(max(0, size - 4096))
        lines = [ln for ln in fh.read().decode("utf-8", "replace").splitlines() if ln.strip()]
    if not lines:
        return None
    parts = lines[-1].split(",")
    try:
        return int(parts[1])
    except (IndexError, ValueError):
        return None


def _player_name(stem: str) -> str:
    # surname[_more]_firstname_DDMMYYYY_performance_details -> drop suffix and DOB
    name_part = stem.removesuffix("_performance_details").rsplit("_", 1)[0]
    tokens = [t for t in name_part.split("_") if t]
    if len(tokens) < 2:
        return " ".join(t.title() for t in tokens)
    return f"{tokens[-1].title()} {' '.join(t.title() for t in tokens[:-1])}"


def _files(player_dir: Path) -> Iterator[Path]:
    yield from sorted(Path(player_dir).glob(f"*{SUFFIX}"))


def load_season_player_games(player_dir: Path, *, season: int) -> pd.DataFrame:
    """All player-game rows of ``season`` with ``player``, ``player_id`` and ``fantasy`` columns."""
    frames = []
    for path in _files(player_dir):
        last = _last_year(path)
        if last is None or last < season:
            continue
        df = pd.read_csv(path, low_memory=False)
        df = df[pd.to_numeric(df["year"], errors="coerce") == season]
        if df.empty:
            continue
        df = df.copy()
        df["player_id"] = path.name[: -len(SUFFIX)]
        df["player"] = _player_name(path.stem)
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    out["year"] = out["year"].astype(int)
    out["round"] = out["round"].astype(str)
    out["fantasy"] = fantasy_points(out)
    return out


def _col_mean(df: pd.DataFrame, col: str) -> float:
    if col not in df.columns:
        return 0.0
    return float(pd.to_numeric(df[col], errors="coerce").fillna(0).mean())


def lab_points(df: pd.DataFrame) -> pd.Series:
    """Lab points per row; null when any scoring statistic is unrecorded (null) in that row."""
    total = pd.Series(0.0, index=df.index)
    known = pd.Series(True, index=df.index)
    for col, w in FANTASY_WEIGHTS.items():
        if col not in df.columns:
            return pd.Series(float("nan"), index=df.index)
        v = pd.to_numeric(df[col], errors="coerce")
        known &= v.notna()
        total = total + v.fillna(0) * w
    return total.where(known)


def prepare_snapshot_games(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise snapshot player-game rows to this module's columns (ids kept)."""
    out = df.rename(columns=SNAPSHOT_RENAMES).copy()
    out["player"] = out["display_name"].astype(str)
    out["team"] = out["club_id"].astype(str)
    out["opponent"] = out.get("opponent_club_id")
    out["year"] = out["season"].astype(int)
    out["round"] = out["stage_label"].astype(str)
    out["date"] = pd.to_datetime(out["match_date"]).dt.strftime("%Y-%m-%d")
    out["fantasy"] = lab_points(out)
    out["lab_points"] = out["fantasy"]
    return out


def snapshot_player_games(data_root: Path, *, season: int, cutoff: date, selector: str = "current") -> pd.DataFrame:
    """Player games of ``season`` dated before ``cutoff`` from an accepted snapshot."""
    from supercoach_via.storage.queries import SnapshotQuery
    from supercoach_via.storage.snapshots import load_snapshot

    manifest = load_snapshot(Path(data_root), selector)
    part = {str(season)}
    with SnapshotQuery(Path(data_root), manifest, tables={"player_games", "matches", "players"},
                       partitions={"player_games": part, "matches": part}) as q:
        df = q.df(
            "SELECT pg.*, m.stage_type, m.venue_id, p.display_name FROM player_games pg "
            "JOIN matches m USING (match_id) JOIN players p USING (player_id) "
            "WHERE pg.season = ? AND pg.match_date < ? ORDER BY pg.match_date, pg.match_id",
            [int(season), cutoff.isoformat()],
        )
    return prepare_snapshot_games(df) if not df.empty else df


def player_form_table(df: pd.DataFrame, *, window: int = 5, min_games: int = 5) -> list[PlayerForm]:
    """Form table: full samples by recent average (best first), then small samples."""
    if df.empty:
        return []
    key = "player_id" if "player_id" in df.columns else "player"
    out: list[PlayerForm] = []
    for pid, everything in df.sort_values("date").groupby(key, sort=False):
        finals = everything["stage_type"].eq("final") if "stage_type" in everything.columns else None
        g = everything[~finals] if finals is not None else everything
        g = g[g["fantasy"].notna()]
        if g.empty:
            continue
        pts = g["fantasy"].astype(float)
        recent = pts.tail(window)
        prior = pts.iloc[:-window]
        mean = float(pts.mean())
        std = float(pts.std(ddof=0))
        small = len(g) < min_games
        rise = False
        if len(prior) and not small:
            gap = float(recent.mean()) - float(prior.mean())
            rise = gap >= max(float(prior.std(ddof=0)), 0.1 * float(prior.mean()), 1e-9)
        last = everything.iloc[-1]
        out.append(
            PlayerForm(
                player=str(g["player"].iloc[-1]),
                team=str(g["team"].iloc[-1]),
                games=len(g),
                season_avg=mean,
                recent_avg=float(recent.mean()),
                form_delta=float(recent.mean()) - mean,
                consistency=max(0.0, min(1.0, 1.0 - std / mean)) if mean > 0 else 0.0,
                ceiling=float(pts.max()),
                floor=float(pts.min()),
                disposals_avg=_col_mean(g, "disposals"),
                goals_avg=_col_mean(g, "goals"),
                breakout=bool(rise),
                player_id=str(pid) if key == "player_id" else "",
                club_id=str(last.get("club_id", last.get("team", ""))),
                first_date=str(g["date"].iloc[0]),
                last_date=str(last["date"]),
                last_match_id=str(last["match_id"]) if "match_id" in everything.columns else None,
                finals_games=int(finals.sum()) if finals is not None else 0,
                small_sample=small,
                recent_rise=bool(rise),
                window=window,
            )
        )
    out.sort(key=lambda p: (p.small_sample, -p.recent_avg, p.player, p.player_id))
    return out
