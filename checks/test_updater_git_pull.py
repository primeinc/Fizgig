"""The updater must not claim success or touch dependencies after Git fails."""
import importlib.util
from pathlib import Path
import pytest

UPDATER = Path(__file__).resolve().parents[1] / "update_fizgig.py"


def load_updater():
    spec = importlib.util.spec_from_file_location("fizgig_updater_test", UPDATER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_git_pull_failure_aborts_without_dependency_install(monkeypatch, capsys):
    updater = load_updater()
    commands = []
    monkeypatch.setattr(updater, "clear_old_stage2", lambda: None)
    monkeypatch.setattr(updater, "quiet", lambda command: 0)
    monkeypatch.setattr(updater.sys, "argv", ["update_fizgig.py"])
    def run(command, **kwargs):
        commands.append(command)
        return 1
    monkeypatch.setattr(updater, "run", run)
    monkeypatch.setattr(updater, "choose", lambda rocm: pytest.fail("Never inspect or install dependencies after failed Git pull"))
    with pytest.raises(SystemExit) as raised:
        updater.main()
    assert raised.value.code == 1
    assert commands == [["git", "pull", "--ff-only"]]
    assert "Git update failed" in capsys.readouterr().out


def test_git_pull_success_preserves_existing_update_sequence(monkeypatch):
    updater = load_updater()
    calls = []
    monkeypatch.setattr(updater, "clear_old_stage2", lambda: None)
    monkeypatch.setattr(updater, "quiet", lambda command: 0)
    monkeypatch.setattr(updater.sys, "argv", ["update_fizgig.py"])
    monkeypatch.setattr(updater, "run", lambda command, **kwargs: calls.append(command) or 0)
    def after_pull(rocm):
        assert calls == [["git", "pull", "--ff-only"]]
        raise RuntimeError("continued to dependency inspection")
    monkeypatch.setattr(updater, "choose", after_pull)
    with pytest.raises(RuntimeError, match="continued"):
        updater.main()
