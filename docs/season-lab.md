# Season Lab

Season Lab adds team ratings, a season Monte Carlo, player form and matchup edges, plus
plain-English summaries from a local LLM. It does not change any existing calculation.

Code: `src/supercoach_via/seasonlab/`. Workflow: `.github/workflows/season-lab.yml`.

## Run it locally

```bash
uv run python -m supercoach_via.seasonlab.cli run --season 2027 --out-dir season-lab-out
uv run python -m supercoach_via.seasonlab.cli summarise --analysis season-lab-out/season_lab_2027.json --out-dir season-lab-out
```

- `run` uses CUDA (CuPy) when a GPU is present and NumPy when not. `--cpu` forces NumPy.
- With no `--fixture-csv`, the remaining fixture is read from afltables. Those pairs have no
  home/away order, so home-ground advantage is off for them.
- `summarise` with no `--model` (and no `SEASONLAB_MODEL`) writes template summaries.

## What the numbers mean

- **Ratings**: points per game against an average team on a neutral ground, split into attack
  and defence. Ratings carry two thirds into the next season.
- **Outlook**: top 8, top 4, minor premiership and flag chances from the simulated rest of the
  season and the AFL final-eight series.
- **Player form**: AFL Fantasy-style points from the public weights. This is not the official
  SuperCoach score. The repo has no price data, so value is points per game.
- **Matchups**: expected per-game stat edges from each side's for/against averages.

## Local LLM summaries and the fact gate

Each summary gets only a FACTS block. Before a summary is kept, every number and every club
name in it must appear in its FACTS. If the model fails two times, a template is used.
No hosted API is called.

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
