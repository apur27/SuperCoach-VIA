"""notebooks/season_lab_colab.ipynb: valid, saved without outputs, and calls only real CLI commands."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
import typer

from supercoach_via.cli import app
from supercoach_via.seasonlab.cli import main as seasonlab_main

NOTEBOOK = Path(__file__).resolve().parents[3] / "notebooks" / "season_lab_colab.ipynb"
SCVIA_CALL = re.compile(r"\bscvia\s+([a-z][a-z0-9-]*)(.*)")
SEASONLAB_CALL = re.compile(r"supercoach_via\.seasonlab\.cli\s+([a-z][a-z0-9-]*)(.*)")
OPTION = re.compile(r"(?<![\w-])--[a-z][a-z0-9-]*")


def _nb() -> dict[str, Any]:
    nb: dict[str, Any] = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return nb


def _code_lines() -> list[str]:
    return [line for c in _nb()["cells"] if c["cell_type"] == "code" for line in "".join(c["source"]).splitlines()]


def _calls(pattern: re.Pattern[str]) -> list[tuple[str, list[str]]]:
    return [(m.group(1), OPTION.findall(m.group(2))) for line in _code_lines() if (m := pattern.search(line))]


def _seasonlab_help(sub: str, capsys: pytest.CaptureFixture[str]) -> str:
    with pytest.raises(SystemExit) as exc:
        seasonlab_main([sub, "--help"])
    assert exc.value.code == 0, f"seasonlab has no command {sub!r}"
    return capsys.readouterr().out


def test_notebook_is_valid_nbformat_4_json() -> None:
    nb = _nb()
    assert nb["nbformat"] == 4
    assert {c["cell_type"] for c in nb["cells"]} <= {"code", "markdown"}
    assert any(c["cell_type"] == "code" for c in nb["cells"])


def test_notebook_is_saved_without_outputs() -> None:
    for cell in _nb()["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [], "clear the outputs before you commit the notebook"
            assert cell["execution_count"] is None


def test_scvia_calls_use_existing_commands_and_options() -> None:
    calls = _calls(SCVIA_CALL)
    assert ("import-legacy", ["--source", "--json"]) in calls
    group = typer.main.get_command(app)
    for name, opts in calls:
        cmd = group.commands.get(name)  # type: ignore[attr-defined]
        assert cmd is not None, f"scvia has no command {name!r}"
        known = {o for p in cmd.params for o in p.opts}
        assert set(opts) <= known, f"scvia {name}: unknown options {set(opts) - known}"


def test_seasonlab_calls_use_existing_commands_and_options(capsys: pytest.CaptureFixture[str]) -> None:
    calls = _calls(SEASONLAB_CALL)
    assert [name for name, _ in calls] == ["run"]
    for name, opts in calls:
        known = set(OPTION.findall(_seasonlab_help(name, capsys)))
        assert set(opts) <= known, f"seasonlab {name}: unknown options {set(opts) - known}"


def test_notebook_installs_core_only_and_uses_no_secrets_or_drive() -> None:
    code = "\n".join(_code_lines())
    installs = [line for line in _code_lines() if "pip install" in line]
    assert installs == ["!pip install -q -e ."]
    for banned in ("google.colab import drive", "drive.mount", "userdata", "VERCEL_TOKEN", "getpass"):
        assert banned not in code


def test_option_pattern_ignores_flags_inside_words() -> None:
    assert OPTION.findall("run --season 1 --data-root x a--b") == ["--season", "--data-root"]
