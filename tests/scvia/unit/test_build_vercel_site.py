"""scripts/build_vercel_site.sh: step order, Build Output API layout and the MCP function.

Hermetic: the script is copied into a fake repo and ``uv``/``npm`` are stub programs that log
their arguments and write the files the real tools would write.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]

UV_STUB = r"""#!/usr/bin/env bash
echo "uv $*" >>"$LOG"
args="$*"
arg() { local want="$1"; shift; while [ $# -gt 0 ]; do [ "$1" = "$want" ] && { echo "$2"; return; }; shift; done; }
case "$args" in
  *seasonlab.cli*) out="$(arg --out-dir "$@")"; s="$(arg --season "$@")"; mkdir -p "$out"; echo '{}' >"$out/season_lab_$s.json" ;;
  *build-release*) mkdir -p "$SCVIA_OUTPUT_ROOT/releases/R1/public"
                   echo "public_base=$SCVIA_PUBLIC_BASE" >>"$LOG"
                   echo '{"ok": true, "outputs": {"release_id": "R1"}}' ;;
  *seal-site*) [ -f "$SCVIA_OUTPUT_ROOT/releases/R1/site/index.html" ] || exit 9; echo '{}' ;;
  *) echo '{}' ;;
esac
"""

NPM_STUB = r"""#!/usr/bin/env bash
echo "npm $* in $(basename "$PWD") release=$SCVIA_RELEASE_DIR" >>"$LOG"
mkdir -p "$SCVIA_OUT_DIR" && echo '<!doctype html>' >"$SCVIA_OUT_DIR/index.html"
"""


def _fake_repo(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    shutil.copy(REPO / "scripts" / "build_vercel_site.sh", repo / "scripts")
    (repo / "data" / "matches").mkdir(parents=True)
    for year in (2024, 2025):
        (repo / "data" / "matches" / f"matches_{year}.csv").write_text("x\n")
    shutil.copytree(REPO / "web" / "mcp", repo / "web" / "mcp")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in (("uv", UV_STUB), ("npm", NPM_STUB)):
        (bin_dir / name).write_text(body)
        (bin_dir / name).chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SCVIA_", "GITHUB_"))}
    env |= {"PATH": f"{bin_dir}:{env['PATH']}", "LOG": str(tmp_path / "calls.log")}
    return repo, env


def _run(repo: Path, env: dict[str, str], *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(repo / "scripts" / "build_vercel_site.sh"), *args],
        env=env, capture_output=True, text=True, timeout=60, check=False,
    )


def test_builds_build_output_api_tree_with_mcp_function(tmp_path: Path) -> None:
    repo, env = _fake_repo(tmp_path)
    out = tmp_path / "out"
    res = _run(repo, env, str(tmp_path / "work"), str(out))
    assert res.returncode == 0, res.stderr

    assert json.loads((out / "config.json").read_text()) == {"version": 3}
    assert (out / "static" / "index.html").is_file()
    func = out / "functions" / "api" / "mcp.func"
    vc = json.loads((func / ".vc-config.json").read_text())
    assert vc["handler"] == "vercel.mjs" and vc["runtime"].startswith("nodejs")
    assert json.loads((func / "release.json").read_text()) == {"release_id": "R1"}
    for name in ("core.mjs", "http.mjs", "readers.mjs", "vercel.mjs"):
        assert (func / name).is_file()

    calls = (tmp_path / "calls.log").read_text().splitlines()
    order = [next(w for w in ("import-legacy", "seasonlab", "build-release", "validate-release", "npm", "seal-site")
                  if w in c) for c in calls if not c.startswith("public_base")]
    assert order == ["import-legacy", "seasonlab", "build-release", "validate-release", "npm", "seal-site",
                     "validate-release"]
    assert "public_base=/" in calls
    assert any("--season 2025" in c for c in calls), "latest season in data/matches"
    assert any("--season-lab" in c and "season_lab_2025.json" in c for c in calls)
    assert any(c.startswith("npm") and c.endswith("/releases/R1/public") for c in calls)
    assert "import" in res.stdout and "seal" in res.stdout  # per-step times


def test_refuses_existing_work_dir(tmp_path: Path) -> None:
    repo, env = _fake_repo(tmp_path)
    (tmp_path / "work").mkdir()
    res = _run(repo, env, str(tmp_path / "work"), str(tmp_path / "out"))
    assert res.returncode == 2
    assert "exists" in res.stderr
    assert not (tmp_path / "calls.log").exists()


def test_stops_when_a_step_fails(tmp_path: Path) -> None:
    repo, env = _fake_repo(tmp_path)
    (tmp_path / "bin" / "npm").write_text('#!/usr/bin/env bash\necho "npm $*" >>"$LOG"\nexit 3\n')
    out = tmp_path / "out"
    res = _run(repo, env, str(tmp_path / "work"), str(out))
    assert res.returncode != 0
    assert not (out / "config.json").exists()
    assert "seal-site" not in (tmp_path / "calls.log").read_text()
