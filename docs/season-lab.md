# Season Lab

Season Lab gives team ratings, a season outlook, player form in Lab points and next-stage
matchups. It reads recorded results only. It does not change any existing calculation.

Code: `src/supercoach_via/seasonlab/`. Tests: `tests/scvia/unit/test_seasonlab_*.py` and
`tests/scvia/unit/test_publish_season_lab.py`. Workflow: `.github/workflows/season-lab.yml`.

## Set up (CPU only)

Season Lab needs no GPU, no hosted service and no model download.

```bash
uv sync --locked --group dev --group legacy
```

- `dev` gives pytest, ruff and mypy. `legacy` gives the scraper module that the optional
  `--fixture afltables` source uses. The `ml` extra is not needed.
- CUDA (CuPy) is optional. When it is not installed, or with `--cpu`, NumPy runs on the CPU.
- A local GGUF model (`--model` or `SEASONLAB_MODEL`) is optional. Without one, the summaries
  are the fixed templates.

## Inputs

Use an accepted snapshot when you can. It gives stable player, club and match IDs, the
blank-cell rule and player form.

```bash
export SCVIA_DATA_ROOT="$PWD/var"
uv run scvia import-legacy --source . --json
```

The CSV path (`--matches-dir`, default `data/matches`) gives the competition model only. Club
names are turned into club IDs with `config/team_aliases.csv`.

**Cutoff.** `--cutoff YYYY-MM-DD` (default: tomorrow). Only results dated before the cutoff
are used, for results, ratings, player form and team profiles. Changing later rows does not
change the output.

**Fixture.** The outlook needs the games that remain. Give one of:

| Source | Option | Notes |
|---|---|---|
| Fixture CSV | `--fixture-csv FILE` | `home,away`; optional columns `match_id,stage,date,start,venue,neutral`. Without `stage` the next round is not shown. |
| Snapshot | `--data-root DIR` | Scheduled (unplayed) snapshot matches. |
| Replay | `--replay` | The season's own later source rows, scores removed. For back-testing. |
| afltables | `--fixture afltables` | Network. Pairs only: no home order, so no home advantage. A failed fetch is "missing", never "season over". |

With no fixture, the ladder and ratings are shown and the season odds are withheld.

**Fixture status.** `missing` (no source), `partial` (fewer games than the season needs, or
the fixture conflicts with results), `complete`. Odds are shown only when the status is
complete, or during finals. Duplicate rows are dropped and reported. A pair listed with the
opposite home order is treated as neutral and reported.

**Rules.** `supercoach_via.domain.season.season_rules` is the one source for finals rules and
games per club: final eight (2000-2025), wildcard round with ten qualifiers (2026), 22 or 23
games per club (2015 is not listed: its fixture had one cancelled game). An unsupported season
returns an explicit unavailable state. `--games-per-club` overrides the count.

## Run

```bash
uv run python -m supercoach_via.seasonlab.cli run --season 2026 --data-root "$SCVIA_DATA_ROOT" \
  --cutoff 2026-12-17 --sims 20000 --cpu --out-dir season-lab-out
uv run python -m supercoach_via.seasonlab.cli summarise \
  --analysis season-lab-out/season_lab_2026.json --out-dir season-lab-out
```

Outputs:

| File | Content |
|---|---|
| `season_lab_<season>.json` | `seasonlab/2`: provenance, outlook, ladder, ratings, next stage, players, limits |
| `season_lab_<season>.md` | The same in Markdown |
| `season_lab_<season>_summaries.json` / `.md` | Template (or reworded) summaries |

Example scenarios (from the real 2026 data):

| Scenario | Command change | Result |
|---|---|---|
| Finished season | `--cutoff 2026-12-17` | Brisbane Lions recorded as premier; no odds |
| Wildcard week | `--cutoff 2026-08-27` | Next stage: Melbourne v Carlton, Western Bulldogs v Collingwood |
| Mid finals | `--cutoff 2026-09-06` | Only surviving clubs have flag chances; recorded finals stay fixed |
| Mid season, no fixture | `--cutoff 2026-06-01` | Ladder shown; odds withheld |
| Mid season back-test | `--cutoff 2026-06-01 --replay` | Odds from the later source rows |
| Hypothetical replay | `--replay-completed` | A separate, labelled replay of a finished season |

## What the numbers mean

- **Ratings**: points per game against an average team on a neutral ground, split into attack
  and defence. Ratings carry two thirds into the next season. A club that has not played yet
  keeps its carried-over rating.
- **Outlook**: top 8, top 4, finals, minor premiership and flag chances. During finals the
  recorded results stay fixed and eliminated clubs have zero chance.
- **Lab points**: a fantasy-style formula from recorded stats. Not disposals and not official
  SuperCoach scores. Null when a scoring stat is not recorded. The form window is the last five
  regular-season games; finals are counted apart. Players with fewer than five games stay in
  the output with `small_sample`.
- **Recent rise** (was "breakout"): recent Lab points well above the season average. It
  describes past games only. A review of 171 flags (supplied with this change, not re-run
  here) found the season-to-date average was the better guide to the next game.

## Summaries

The facts come from templates. A local model may only reword a template. A rewording is
rejected when the clubs, numbers, signs, units, dates or their order change, when a new name
appears, or when it adds words about injury, selection, role, price, trades or SuperCoach
scores. Then the template is used. This is a narrow check, not a guarantee of correctness.
No hosted API is called.

## Release

`scvia build-release --season-lab season-lab-out/season_lab_2026.json` adds `lab/index.json`
(schema `schemas/season_lab.schema.json`). It is published only when the Lab output was built
from the same snapshot as the release; otherwise the resource says "unavailable" with the
reason. Player, club and match IDs that the release does not hold are shown unlinked. The
site page is `/lab/`. A release without the file (all older releases and the demo) shows an
unavailable state.

## Verify

```bash
uv run python -m pytest tests/scvia/unit/test_seasonlab_*.py tests/scvia/unit/test_publish_season_lab.py -q
uv run ruff check && uv run mypy
```

## Colab notebook

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/apur27/SuperCoach-VIA/blob/main/notebooks/season_lab_colab.ipynb)

`notebooks/season_lab_colab.ipynb` is for collaboration, not for CI. It clones the public
repository, runs `pip install -e .` (core dependencies only), `scvia import-legacy` and
Season Lab `run` for one season. It shows the ladder, the finals and premiership odds, the
team ratings, and the limits and data-audit text, as tables and charts.

- Settings (form fields): `SEASON`, `CUTOFF` (blank = all results), `SIMS` and `BRANCH`.
- It uses the GPU (CuPy) when the runtime has one, and the CPU when it does not.
- It uses no secrets and does not write to Google Drive. Outputs stay in `/content`.
- Save the notebook without outputs (Edit → Clear all outputs).
  `tests/scvia/unit/test_colab_notebook.py` fails on saved outputs and on a command or option
  that the CLI does not have.

## Self-hosted runner on Abhi's PC

The `summarise` job runs on a runner with the labels `self-hosted` and `abipur`.

1. On GitHub: Settings → Actions → Runners → New self-hosted runner. Follow the steps on
   the PC and add the label `abipur`. Install it as a service so it starts with the PC.
2. Install on the PC: `git`, `bash`, an NVIDIA driver and the CUDA toolkit (for a CUDA build
   of llama-cpp-python), and a C/C++ compiler with CMake.
3. The PC must be on and the runner online. If it is off, the job waits in the queue. The
   compute job still uploads template summaries.
4. Security: this repository is public. Settings → Actions → General → set "Require approval
   for all outside collaborators". The workflow never runs on pull requests.

Optional repository variables:

| Variable | Default | Use |
|---|---|---|
| `SEASONLAB_LLM_RUNNER` | `["self-hosted","abipur"]` | Labels of the LLM runner |
| `SEASONLAB_COMPUTE_RUNNER` | `ubuntu-24.04` | Labels of a GPU runner for the analysis |
| `SEASONLAB_MODEL_REPO` | `bartowski/Qwen2.5-7B-Instruct-GGUF` | Hugging Face repo of the GGUF model |
| `SEASONLAB_MODEL_FILE` | `Qwen2.5-7B-Instruct-Q4_K_M.gguf` | GGUF file name |
