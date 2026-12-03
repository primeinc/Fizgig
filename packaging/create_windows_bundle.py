"""Build a credential-free, update-capable Windows source/installer ZIP.

Use a fresh anonymous git clone at a pinned commit. Never archive an Actions
checkout whose local Git configuration may contain the workflow auth header.
"""
import hashlib
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tempfile
import zipfile


REQUIRED = ("install_fizgig.bat", "install_fizgig.py",
            "Launch Fizgig.bat", "update_fizgig.bat", "README.md")
ORIGIN = "https://github.com/primeinc/Fizgig.git"


def run(*args, cwd=None):
    return subprocess.check_output(args, cwd=cwd, text=True).strip()


def tracking(source):
    """The built checkout must be on an update-capable local branch."""
    try:
        branch = run("git", "branch", "--show-current", cwd=source)
        upstream = run("git", "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{upstream}", cwd=source)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError("Installer checkout has no update-tracking upstream branch.") from exc
    if not branch or upstream != f"origin/{branch}":
        raise RuntimeError(f"Installer checkout tracks {upstream!r}, not origin/{branch}.")
    return upstream


def build(source, destination):
    source = Path(source).resolve()
    destination = Path(destination).resolve()
    if not (source / ".git" / "config").is_file():
        raise RuntimeError("Refuse to bundle a source archive without Git history.")
    remote = run("git", "remote", "get-url", "origin", cwd=source)
    if remote != ORIGIN:
        raise RuntimeError(f"Unexpected Git remote: {remote}")
    source_upstream = tracking(source)
    if run("git", "status", "--porcelain", cwd=source):
        raise RuntimeError("Source checkout must have no modifications.")
    config = (source / ".git" / "config").read_text(encoding="utf-8").lower()
    if any(x in config for x in ("authorization:", "extraheader", "oauth", "password", "token=")):
        raise RuntimeError("Potential Git credentials in clone config. Refuse to publish.")
    for rel in REQUIRED:
        if not (source / rel).is_file():
            raise RuntimeError(f"Required installer file is missing: {rel}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Only archive Git-tracked application files. A clean git status does NOT
    # exclude ignored .env / secrets; walking source.rglob would leak them.
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=source).split(b"\0")
    app_files = [source / os.fsdecode(item) for item in tracked if item]
    metadata = [p for p in (source / ".git").rglob("*") if p.is_file() or p.is_symlink()]
    files = sorted(set(app_files + metadata))
    for p in files:
        if p.is_symlink():
            raise RuntimeError(f"Refuse to package a symbolic link: {p.relative_to(source)}")
        if not p.is_file():
            raise RuntimeError(f"Missing tracked source file: {p.relative_to(source)}")
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as z:
        for p in files:
            rel = p.relative_to(source).as_posix()
            if rel.startswith(".git/hooks/") and p.name.endswith(".sample"):
                continue
            z.write(p, "Fizgig/" + rel)
    with zipfile.ZipFile(destination) as z:
        members = z.namelist()
        if len(members) != len(set(members)):
            raise RuntimeError("Duplicate ZIP member.")
        if any(m.startswith("/") or ".." in PurePosixPath(m).parts or not m.startswith("Fizgig/") for m in members):
            raise RuntimeError("Invalid ZIP member path.")
        for rel in (*REQUIRED, ".git/config", ".git/HEAD"):
            if "Fizgig/" + rel not in members:
                raise RuntimeError(f"Missing ZIP member: {rel}")
        if any(x in z.read("Fizgig/.git/config").decode("utf-8").lower()
               for x in ("authorization:", "extraheader", "oauth", "password", "token=")):
            raise RuntimeError("ZIP contains credentials.")
        with tempfile.TemporaryDirectory() as temp:
            z.extractall(temp)
            checkout = Path(temp) / "Fizgig"
            if run("git", "rev-parse", "HEAD", cwd=checkout) != run("git", "rev-parse", "HEAD", cwd=source):
                raise RuntimeError("Extracted Git commit differs from input.")
            if run("git", "remote", "get-url", "origin", cwd=checkout) != ORIGIN:
                raise RuntimeError("Extracted installer cannot update from maintained fork.")
            if tracking(checkout) != source_upstream:
                raise RuntimeError("Extracted checkout lost its update-tracking branch.")
    with destination.open("rb") as stream:
        sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    print(f"VERIFIED Windows install bundle: {destination.name} SHA256={sha256} files={len(members)}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python packaging/create_windows_bundle.py SOURCE_CLONE DESTINATION_ZIP")
    build(sys.argv[1], sys.argv[2])
