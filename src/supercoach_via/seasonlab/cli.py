"""``python -m supercoach_via.seasonlab.cli`` — run Season Lab and write summaries.

Commands:
  run        ratings, season outlook, player form and next-stage matchups -> JSON + Markdown
  summarise  summaries from a run's JSON: templates, optionally reworded by a local GGUF model

Inputs: an accepted snapshot (``--data-root``, preferred: stable ids, player form) or the legacy
match CSVs (``--matches-dir``: competition model only). The fixture comes from ``--fixture-csv``,
``--fixture afltables`` (network), the snapshot's scheduled matches, or ``--replay`` (later source
rows of the season, scores removed). With no fixture, season odds are withheld.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from collections.abc import Sequence
from dataclasses import asdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from supercoach_via.domain.season import parse_stage
from supercoach_via.seasonlab.competition import (
    Fixture,
    SeasonInputs,
    load_csv_inputs,
    load_snapshot_inputs,
    read_fixture_csv,
    scraped_fixture,
)
from supercoach_via.seasonlab.player_form import snapshot_player_games
from supercoach_via.seasonlab.report import build_lab, file_identity, render_markdown
from supercoach_via.seasonlab.summarise import LlamaCppModel, render_summaries, summarise

REPO_ROOT = Path(__file__).resolve().parents[3]


def _afltables_fetch() -> Any:  # pragma: no cover - network
    sys.path.insert(0, str(REPO_ROOT))
    scraper = importlib.import_module("scrapers.game_scraper")  # legacy module, kept out of mypy's graph
    return scraper.fetch_round_fixture


def _first_round(inputs: SeasonInputs) -> int:
    """The latest recorded round of the season: the scraper starts there (played games are removed later)."""
    nums = [parse_stage(m.round).round_number for m in inputs.results if m.year == inputs.season]
    known = [n for n in nums if n is not None]
    return max(known) if known else 1


def _load(args: argparse.Namespace, cutoff: date, fixture: Fixture | None) -> SeasonInputs:
    if args.data_root:
        return load_snapshot_inputs(args.data_root, season=args.season, fixture=fixture, cutoff=cutoff,
                                    replay_fixture=args.replay, games_per_club=args.games_per_club)
    fx = fixture or Fixture.missing("no fixture given (use --fixture-csv, --fixture afltables or --replay)")
    inputs = load_csv_inputs(args.matches_dir, season=args.season, fixture=fx, cutoff=cutoff,
                             replay_fixture=args.replay, games_per_club=args.games_per_club)
    files = [args.matches_dir / f"matches_{y}.csv" for y in range(args.season - 3, args.season + 1)]
    inputs.source["sha256"] = file_identity([f for f in files if f.exists()])
    return inputs


def cmd_run(args: argparse.Namespace) -> int:
    cutoff = args.cutoff or (date.today() + timedelta(days=1))
    fixture: Fixture | None = None
    if args.fixture_csv:
        fixture = Fixture.listed(read_fixture_csv(args.fixture_csv), f"CSV {args.fixture_csv.name}")
    elif args.fixture == "afltables":
        first = _first_round(_load(args, cutoff, Fixture.missing("probe")))
        fixture = scraped_fixture(_afltables_fetch(), args.season, first_round=first)
    inputs = _load(args, cutoff, fixture)
    if args.data_root:
        players, note = snapshot_player_games(args.data_root, season=args.season, cutoff=cutoff), ""
    else:
        players, note = None, "player form needs a snapshot (--data-root) for stable ids and the blank-cell rule"
    analysis = build_lab(inputs, players, n_sims=args.sims, seed=args.seed, prefer_gpu=not args.cpu,
                         replay_completed=args.replay_completed, players_note=note)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.out_dir / f"season_lab_{args.season}"
    stem.with_suffix(".json").write_text(json.dumps(analysis, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    stem.with_suffix(".md").write_text(render_markdown(analysis), encoding="utf-8")
    o = analysis["outlook"]
    print(f"Season Lab {args.season}: outlook {o['status']} ({o['phase']}, fixture {o['fixture_status']}); "
          f"{args.sims} sims on {analysis['meta']['backend']} -> {stem}.json, {stem}.md")
    return 0


def cmd_summarise(args: argparse.Namespace) -> int:
    analysis = json.loads(Path(args.analysis).read_text(encoding="utf-8"))
    model = LlamaCppModel(args.model, gpu_layers=args.gpu_layers) if args.model else None
    summaries = summarise(analysis, model=model, retries=args.retries)
    season = analysis["meta"]["season"]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    base = args.out_dir / f"season_lab_{season}_summaries"
    Path(f"{base}.json").write_text(json.dumps([asdict(s) for s in summaries], indent=1) + "\n", encoding="utf-8")
    Path(f"{base}.md").write_text(render_summaries(summaries, analysis), encoding="utf-8")
    llm = sum(s.source == "llm" for s in summaries)
    print(f"{len(summaries)} summaries ({llm} reworded by the local model, {len(summaries) - llm} templates) "
          f"-> {base}.json, {base}.md")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="seasonlab", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run")
    run.add_argument("--season", type=int, required=True)
    run.add_argument("--cutoff", type=date.fromisoformat, help="YYYY-MM-DD; only results dated before it count "
                     "(default: tomorrow)")
    run.add_argument("--data-root", type=Path, help="scvia data root with an accepted snapshot (preferred)")
    run.add_argument("--matches-dir", type=Path, default=REPO_ROOT / "data" / "matches")
    run.add_argument("--fixture-csv", type=Path,
                     help="home,away CSV (optional columns: match_id,stage,date,start,venue,neutral)")
    run.add_argument("--fixture", choices=("none", "afltables"), default="none",
                     help="afltables reads the season page over the network; none withholds odds unless the "
                          "snapshot has scheduled matches")
    run.add_argument("--replay", action="store_true", help="use the season's later source rows as the fixture")
    run.add_argument("--replay-completed", action="store_true",
                     help="for a finished season, add a clearly labelled hypothetical replay of the finals")
    run.add_argument("--games-per-club", type=int, help="override the home-and-away games per club")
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
