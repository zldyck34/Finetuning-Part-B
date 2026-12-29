"""Shell scripts, rl.env and the Python code must agree on names (a half-done rename once broke them)."""
import re
from pathlib import Path

from rl.weights import resolve_inputs

ROOT = Path(__file__).resolve().parents[1]
PYTHON = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "rl").glob("*.py"))
SHELL = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "scripts").glob("*.sh"))
SETTINGS = set(re.findall(r"^([A-Z]\w+)=", (ROOT / "configs/rl.env").read_text(encoding="utf-8"), re.M))


def test_every_setting_is_read_somewhere():
    # some deadlines only record the competition schedule
    settings = {s for s in SETTINGS if not s.startswith("DEADLINE_")}
    assert sorted(s for s in settings if not re.search(rf"\b{s}\b", PYTHON + SHELL)) == []


def test_every_start_weight_setting_is_in_rl_env():
    assert set(re.findall(r'environ\.get\("(V2_\w+)"', PYTHON)) <= SETTINGS


def test_every_imported_or_launched_module_exists():
    modules = set(re.findall(r"from \.(\w+) import", PYTHON)) | set(re.findall(r"-m rl\.(\w+)", PYTHON + SHELL))
    assert sorted(m for m in modules if not (ROOT / "rl" / f"{m}.py").is_file()) == []


def test_smoke_messages_match_what_the_final_eval_script_waits_for():
    waited_for = set(re.findall(r"smoke_\w+", (ROOT / "scripts/05_final_eval.sh").read_text(encoding="utf-8")))
    printed = (ROOT / "rl/final_eval_driver.py").read_text(encoding="utf-8")
    assert waited_for and sorted(m for m in waited_for if m not in printed) == []


def test_start_weights_come_from_the_pinned_repo_when_none_are_set(tmp_path, monkeypatch):
    monkeypatch.setattr("rl.v2hub.resolve", lambda disc: {"kind": "merged", "path": None})
    for name in ("BASE_CONFIG", "MIMI_CHECKPOINT", "TEXT_TOKENIZER"):
        (tmp_path / name).write_text("x")
        monkeypatch.setenv(name, str(tmp_path / name))
    assert resolve_inputs({})["merged"] == "HUB"
