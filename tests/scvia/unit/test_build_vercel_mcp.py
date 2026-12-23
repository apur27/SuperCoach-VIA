"""scripts/build_vercel_mcp.sh writes only the MCP function; the site stays on GitHub Pages."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
WORKFLOW = REPO / ".github" / "workflows" / "vercel-deploy.yml"
MODULES = {"core.mjs", "http.mjs", "readers.mjs", "vercel.mjs"}


def _fake_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    shutil.copy(REPO / "scripts" / "build_vercel_mcp.sh", repo / "scripts")
    shutil.copytree(REPO / "web" / "mcp", repo / "web" / "mcp")
    return repo


def _run(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(repo / "scripts" / "build_vercel_mcp.sh"), *args],
        capture_output=True, text=True, timeout=30, check=False,
    )


def test_output_holds_only_the_mcp_function(tmp_path: Path) -> None:
    out = tmp_path / "out"
    res = _run(_fake_repo(tmp_path), str(out))
    assert res.returncode == 0, res.stderr

    func = Path("functions/api/mcp.func")
    files = {p.relative_to(out) for p in out.rglob("*") if p.is_file()}
    assert files == {Path("config.json"), func / ".vc-config.json"} | {func / m for m in MODULES}
    assert json.loads((out / "config.json").read_text()) == {"version": 3}
    vc = json.loads((out / func / ".vc-config.json").read_text())
    assert vc["handler"] == "vercel.mjs"
    assert vc["runtime"].startswith("nodejs")


def test_default_output_replaces_an_old_full_site_build(tmp_path: Path) -> None:
    repo = _fake_repo(tmp_path)
    old = repo / ".vercel" / "output" / "static" / "index.html"
    old.parent.mkdir(parents=True)
    old.write_text("old site")
    link = repo / ".vercel" / "project.json"
    link.write_text("{}")
    assert _run(repo).returncode == 0
    assert not old.exists()
    assert link.is_file(), "the Vercel project link must stay"
    assert (repo / ".vercel" / "output" / "config.json").is_file()


def test_stops_when_a_module_is_missing(tmp_path: Path) -> None:
    repo = _fake_repo(tmp_path)
    (repo / "web" / "mcp" / "core.mjs").unlink()
    assert _run(repo, str(tmp_path / "out")).returncode != 0


def test_workflow_deploys_only_when_the_endpoint_changes() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    for path in ("web/mcp/**", "scripts/build_vercel_mcp.sh", ".github/workflows/vercel-deploy.yml"):
        assert f'- "{path}"' in text
    assert "run: scripts/build_vercel_mcp.sh" in text
    assert "build_vercel_site" not in text
