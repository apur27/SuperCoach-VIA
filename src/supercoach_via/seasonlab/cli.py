"""``python -m supercoach_via.seasonlab.cli`` — run Season Lab and write local summaries.

Commands:
  run        compute ratings, season Monte Carlo, player form and matchups -> JSON + Markdown
  summarise  write summaries from a run's JSON with a local GGUF model (or templates)
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import os
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path

from supercoach_via.seasonlab.ratings import Match, load_matches_csv
from supercoach_via.seasonlab.report import build_analysis, render_markdown
from supercoach_via.seasonlab.simulate import is_home_and_away
from supercoach_via.seasonlab.summarise import LlamaCppModel, render_summaries, summarise

REPO_ROOT = Path(__file__).resolve().parents[3]
MAX_ROUND = 30

FetchRound = Callable[[int, int], "set[frozenset[str]] | None"]


def remaining_fixture(played: Sequence[Match], *, season: int, fetch: FetchRound) -> list[tuple[str, str]]:
    """Unplayed home-and-away games, from the latest played round onward.

    ``fetch(season, round)`` returns the round's matchups as unordered pairs, or None when the
    round does not exist. Pairs have no home/away order, so they come back sorted by name.
    """
    rounds = [int(g.round) for g in played if g.year == season and is_home_and_away(g.round)]
    start = max(rounds) if rounds else 1
    done = {frozenset((g.home, g.away)) for g in played if g.year == season and g.round == str(start)}
    out: list[tuple[str, str]] = []
    for rnd in range(start, MAX_ROUND + 1):
        pairs = fetch(season, rnd)
        if pairs is None:
            break
        for pair in sorted(pairs, key=sorted):
            if rnd == start and pair in done:
                continue
            a, b = sorted(pair)
            out.append((a, b))
    return out


def read_fixture_csv(path: Path) -> list[tuple[str, str]]:
    with Path(path).open(newline="", encoding="utf-8") as fh:
        return [(r["home"].strip(), r["away"].strip()) for r in csv.DictReader(fh) if r.get("home")]


def _scraped_fetch() -> FetchRound:  # pragma: no cover - network
    sys.path.insert(0, str(REPO_ROOT))
    scraper = importlib.import_module("scrapers.game_scraper")  # legacy module, kept out of mypy's graph
    fetch: FetchRound = scraper.fetch_round_fixture
    return fetch


def cmd_run(args: argparse.Namespace) -> int:
    if args.fixture_csv:
        fixture, has_home = read_fixture_csv(args.fixture_csv), True
    else:
        played = load_matches_csv(args.matches_dir, years=[args.season])
        fixture, has_home = remaining_fixture(played, season=args.season, fetch=_scraped_fetch()), False
    analysis = build_analysis(
        matches_dir=args.matches_dir,
        player_dir=args.player_dir,
        season=args.season,
        fixture=fixture,
        n_sims=args.sims,
        seed=args.seed,
        prefer_gpu=not args.cpu,
        fixture_has_home=has_home,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.out_dir / f"season_lab_{args.season}"
    stem.with_suffix(".json").write_text(json.dumps(analysis, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    stem.with_suffix(".md").write_text(render_markdown(analysis), encoding="utf-8")
    m = analysis["meta"]
    print(f"Season Lab {m['season']}: {m['n_sims']} sims on {m['backend']}, "
          f"{m['remaining_games']} games left -> {stem}.*")
    return 0


def cmd_summarise(args: argparse.Namespace) -> int:
    analysis = json.loads(Path(args.analysis).read_text(encoding="utf-8"))
    model = LlamaCppModel(args.model, gpu_layers=args.gpu_layers) if args.model else None
    summaries = summarise(analysis, model=model, retries=args.retries)
    season = analysis["meta"]["season"]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    base = args.out_dir / f"season_lab_{season}_summaries"
    Path(f"{base}.json").write_text(json.dumps([asdict(s) for s in summaries], indent=1) + "\n", encoding="utf-8")
    Path(f"{base}.md").write_text(render_summaries(summaries, season), encoding="utf-8")
    llm = sum(s.source == "llm" for s in summaries)
    print(f"{len(summaries)} summaries ({llm} from the local model, {len(summaries) - llm} from templates) -> {base}.*")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="seasonlab", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run")
    run.add_argument("--season", type=int, required=True)
    run.add_argument("--matches-dir", type=Path, default=REPO_ROOT / "data" / "matches")
    run.add_argument("--player-dir", type=Path, default=REPO_ROOT / "data" / "player_data")
    run.add_argument("--fixture-csv", type=Path, help="home,away CSV; omit to read the fixture from afltables")
    run.add_argument("--sims", type=int, default=100_000)
    run.add_argument("--seed", type=int, default=2026)
    run.add_argument("--cpu", action="store_true", help="do not use CUDA even if present")
    run.add_argument("--out-dir", type=Path, default=Path("season-lab-out"))
    run.set_defaults(func=cmd_run)
    sm = sub.add_parser("summarise")
    sm.add_argument("--analysis", type=Path, required=True)
    sm.add_argument("--model", default=os.environ.get("SEASONLAB_MODEL"), help="path to a GGUF model file")
    sm.add_argument("--gpu-layers", type=int, default=-1)
    sm.add_argument("--retries", type=int, default=1)
    sm.add_argument("--out-dir", type=Path, default=Path("season-lab-out"))
    sm.set_defaults(func=cmd_summarise)
    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
