"""Real Git-aware Windows bundle contract and secret-exfiltration regression."""
from pathlib import Path
import runpy
import subprocess
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
build = runpy.run_path(str(ROOT / "packaging/create_windows_bundle.py"), run_name="bundle_test")["build"]


def git(root, *args):
    return subprocess.check_output(["git", *args], cwd=root, text=True).strip()


def fixture(tmp_path):
    src = tmp_path / "source"
    src.mkdir()
    git(src, "init")
    git(src, "config", "user.email", "bundle@example.invalid")
    git(src, "config", "user.name", "Bundle Test")
    git(src, "remote", "add", "origin", "https://github.com/primeinc/Fizgig.git")
    for rel in ("install_fizgig.bat", "install_fizgig.py", "Launch Fizgig.bat", "update_fizgig.bat", "README.md"):
        (src / rel).write_text("fixture", encoding="utf-8")
    git(src, "add", ".")
    git(src, "commit", "-m", "test fixture")
    branch = git(src, "branch", "--show-current")
    git(src, "update-ref", f"refs/remotes/origin/{branch}", git(src, "rev-parse", "HEAD"))
    git(src, "branch", "--set-upstream-to", f"origin/{branch}")
    return src


def test_windows_bundle_extracts_valid_git_checkout_without_credentials(tmp_path):
    src = fixture(tmp_path)
    output = tmp_path / "delivery.zip"
    build(src, output)
    assert output.is_file()
    with zipfile.ZipFile(output) as archive:
        assert "Fizgig/install_fizgig.bat" in archive.namelist()
        assert "Fizgig/.git/HEAD" in archive.namelist()
        assert b"authorization:" not in archive.read("Fizgig/.git/config").lower()


def test_windows_bundle_rejects_credential_bearing_git_metadata(tmp_path):
    src = fixture(tmp_path)
    git(src, "config", "http.https://github.com/.extraheader", "AUTHORIZATION: bearer example")
    with pytest.raises(RuntimeError, match="credentials"):
        build(src, tmp_path / "unsafe.zip")


def test_windows_bundle_rejects_symlink_to_files_outside_checkout(tmp_path):
    src = fixture(tmp_path)
    outside = tmp_path / "private-secret.txt"
    outside.write_text("secrets must never be bundled", encoding="utf-8")
    link = src / "private-secret.txt"
    link.symlink_to(outside)
    git(src, "add", link.name)
    git(src, "commit", "-m", "symlink fixture")
    with pytest.raises(RuntimeError, match="symbolic link"):
        build(src, tmp_path / "unsafe.zip")


def test_windows_bundle_rejects_untracked_update_branch(tmp_path):
    src = fixture(tmp_path)
    git(src, "branch", "--unset-upstream")
    with pytest.raises(RuntimeError, match="upstream"):
        build(src, tmp_path / "unupdatable.zip")


def test_windows_bundle_rejects_symlink_directory_outside_checkout(tmp_path):
    src = fixture(tmp_path)
    outside = tmp_path / "confidential-directory"
    outside.mkdir()
    (outside / "private.txt").write_text("not public", encoding="utf-8")
    link = src / "linked-directory"
    link.symlink_to(outside, target_is_directory=True)
    git(src, "add", link.name)
    git(src, "commit", "-m", "directory symlink fixture")
    with pytest.raises(RuntimeError, match="symbolic link"):
        build(src, tmp_path / "unsafe.zip")


def test_windows_bundle_never_archives_gitignored_private_files(tmp_path):
    src = fixture(tmp_path)
    excluded = src / ".git" / "info" / "exclude"
    excluded.write_text(excluded.read_text(encoding="utf-8") + "\n.env\n", encoding="utf-8")
    (src / ".env").write_text("PRIVATE_CREDENTIAL=do-not-ship", encoding="utf-8")
    assert not git(src, "status", "--porcelain")
    output = tmp_path / "safe.zip"
    build(src, output)
    with zipfile.ZipFile(output) as archive:
        assert "Fizgig/.env" not in archive.namelist()
        assert all(b"PRIVATE_CREDENTIAL" not in archive.read(name) for name in archive.namelist())
