"""Player form and value for one season.

Score: the public AFL Fantasy weights (kick 3, handball 2, mark 3, tackle 4, free for 1,
free against -3, hit-out 1, goal 6, behind 1). It is a value proxy, not the official
SuperCoach score, which is not public. Price data is not in this repository, so "value"
here means points per game, not points per dollar.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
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


@dataclass(frozen=True)
class PlayerForm:
    player: str
    team: str
    games: int
    season_avg: float
    recent_avg: float
    form_delta: float
    consistency: float
    ceiling: float
    floor: float
    disposals_avg: float
    goals_avg: float
    breakout: bool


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


def player_form_table(df: pd.DataFrame, *, window: int = 5, min_games: int = 5) -> list[PlayerForm]:
    """Form table sorted by recent average (best first)."""
    if df.empty:
        return []
    key = "player_id" if "player_id" in df.columns else "player"
    out: list[PlayerForm] = []
    for _, g in df.sort_values("date").groupby(key, sort=False):
        if len(g) < min_games:
            continue
        pts = g["fantasy"].astype(float)
        recent = pts.tail(window)
        prior = pts.iloc[:-window]
        mean = float(pts.mean())
        std = float(pts.std(ddof=0))
        breakout = False
        if len(prior):
            gap = float(recent.mean()) - float(prior.mean())
            breakout = gap >= max(float(prior.std(ddof=0)), 0.1 * float(prior.mean()), 1e-9)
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
                breakout=bool(breakout),
            )
        )
    out.sort(key=lambda p: (-p.recent_avg, p.player))
    return out
