"""Pictures dropped on Image Prep or Captions join the training folder (#392): an upload may go into the training folder
picked on Start and nowhere else, takes pictures, clips, songs and captions (never a zip), and never replaces a file
already there - a different file of the same name is refused; the same file again counts as done."""
import io
import os

import pytest

from fizgig.web import server


@pytest.fixture
def folder(tmp_path, monkeypatch):
    train = tmp_path / "train"
    train.mkdir()
    (train / "old.png").write_bytes(b"x" * 10)
    monkeypatch.setattr(server, "training_folder_now", lambda: str(train))
    return train


def _send(train, name, data, into=None, upload_id="test-upload-0001"):
    return server.save_chunk("", name, io.BytesIO(data), len(data), 0, len(data),
                             into=str(into or train), upload_id=upload_id)


def test_a_picture_joins_the_training_folder(folder):
    d = _send(folder, "new.png", b"abc")
    assert d["saved"] == ["new.png"] and (folder / "new.png").read_bytes() == b"abc"
    _send(folder, "new.txt", b"zwxem, a woman")
    assert (folder / "new.txt").exists()


def test_only_the_training_folder(folder, tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    with pytest.raises(ValueError, match="training folder picked on Start"):
        _send(folder, "a.png", b"abc", into=other)
    with pytest.raises(ValueError, match="only pictures"):
        _send(folder, "a.zip", b"PK")
    with pytest.raises(ValueError):
        _send(folder, "../escape.png", b"abc")


def test_never_replaces(folder):
    with pytest.raises(ValueError, match="already has a file of that name"):
        _send(folder, "old.png", b"different")
    assert (folder / "old.png").read_bytes() == b"x" * 10
    with pytest.raises(ValueError, match="already has a file of that name"):
        server.upload_status("", "old.png", False, 3, None, into=str(folder), upload_id="test-upload-0001")


def test_concurrent_same_name_uploads_never_replace_winner(folder):
    """Two requests past status cannot overwrite a file or share staging bytes."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    rendezvous = threading.Barrier(2)

    class Source(io.BytesIO):
        def read(self, n=-1):
            data = super().read(n)
            rendezvous.wait(timeout=10)
            return data

    def send(token, data):
        return server.save_chunk("", "race.png", Source(data), len(data), 0,
                                 len(data), into=str(folder), upload_id=token)

    with ThreadPoolExecutor(max_workers=2) as pool:
        a = pool.submit(send, "test-upload-race-a", b"AAAA")
        b = pool.submit(send, "test-upload-race-b", b"BBBB")
        results = []
        for task in (a, b):
            try:
                results.append(task.result(timeout=15))
            except ValueError as exc:
                results.append(str(exc))
    assert sum(isinstance(r, dict) for r in results) == 1
    assert sum("already has a file" in r for r in results if isinstance(r, str)) == 1
    assert (folder / "race.png").read_bytes() in (b"AAAA", b"BBBB")
    assert not list(folder.glob(".race.png.*.part"))


def test_completed_upload_does_not_unlink_an_active_competitor(folder):
    """A winner must not delete a different upload's open staging file."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    reading = threading.Event()
    release = threading.Event()

    class PausedSource(io.BytesIO):
        def read(self, n=-1):
            data = super().read(n)
            reading.set()
            assert release.wait(10), "the competing upload never completed"
            return data

    def slow_upload():
        return server.save_chunk(
            "", "active.png", PausedSource(b"AAAA"), 4, 0, 4,
            into=str(folder), upload_id="test-upload-active-loser",
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        losing = pool.submit(slow_upload)
        try:
            assert reading.wait(10), "the first upload did not reach its active write"
            winner = _send(
                folder, "active.png", b"BBBB",
                upload_id="test-upload-active-winner",
            )
            assert winner["saved"] == ["active.png"]
            assert (folder / ".active.png.test-upload-active-loser.part").exists()
        finally:
            release.set()
        with pytest.raises(ValueError, match="already has a file"):
            losing.result(timeout=15)
    assert (folder / "active.png").read_bytes() == b"BBBB"
    assert not list(folder.glob(".active.png.*.part"))


def test_active_partial_loser_is_reclaimed_when_it_retries(folder):
    """A partial writer active during winner cleanup must lose its bytes on resume."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    reading = threading.Event()
    release = threading.Event()

    class PausedSource(io.BytesIO):
        def read(self, n=-1):
            data = super().read(n)
            reading.set()
            assert release.wait(10), "winner did not finish"
            return data

    def slow_partial():
        return server.save_chunk(
            "", "resume-race.png", PausedSource(b"AAAA"), 4, 0, 8,
            into=str(folder), upload_id="test-upload-partial-loser",
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        losing = pool.submit(slow_partial)
        try:
            assert reading.wait(10)
            assert _send(
                folder, "resume-race.png", b"BBBB",
                upload_id="test-upload-partial-winner",
            )["saved"] == ["resume-race.png"]
        finally:
            release.set()
        assert losing.result(timeout=15)["have"] == 4

    part = folder / ".resume-race.png.test-upload-partial-loser.part"
    assert part.read_bytes() == b"AAAA"
    with pytest.raises(ValueError, match="already has a file"):
        server.save_chunk(
            "", "resume-race.png", io.BytesIO(b"AAAA"), 4, 4, 8,
            into=str(folder), upload_id="test-upload-partial-loser",
        )
    assert not part.exists()
    assert (folder / "resume-race.png").read_bytes() == b"BBBB"


def test_resumed_upload_cannot_replace_intervening_winner(folder):
    """Distinct upload sessions retain their own bytes, even after a competing finish."""
    def piece(token, data, offset, total):
        return server.save_chunk("", "resume.png", io.BytesIO(data), len(data),
                                 offset, total, into=str(folder), upload_id=token)

    assert piece("test-upload-resume-a", b"AAAA", 0, 8)["have"] == 4
    assert piece("test-upload-resume-b", b"BBBB", 0, 8)["have"] == 4
    assert (folder / ".resume.png.test-upload-resume-a.part").read_bytes() == b"AAAA"
    assert (folder / ".resume.png.test-upload-resume-b.part").read_bytes() == b"BBBB"
    assert piece("test-upload-resume-b", b"BBBB", 4, 8)["saved"] == ["resume.png"]
    with pytest.raises(ValueError, match="already has a file"):
        piece("test-upload-resume-a", b"AAAA", 4, 8)
    assert not (folder / ".resume.png.test-upload-resume-a.part").exists()
    assert (folder / "resume.png").read_bytes() == b"BBBBBBBB"


def test_upload_requires_unique_identity_when_adding_to_training(folder):
    with pytest.raises(ValueError, match="Reload the page"):
        server.save_chunk("", "unnamed.png", io.BytesIO(b"data"), 4, 0, 4, into=str(folder))
    assert not (folder / "unnamed.png").exists()


def test_atomic_no_replace_does_not_depend_on_hard_links(folder, monkeypatch):
    """The native rename path publishes on a filesystem without link support."""
    import errno

    def no_links(*_args):
        raise OSError(errno.EOPNOTSUPP, "links unsupported")

    monkeypatch.setattr(server.os, "link", no_links)
    result = _send(folder, "native.png", b"first", upload_id="test-upload-native")
    assert result["saved"] == ["native.png"]
    assert (folder / "native.png").read_bytes() == b"first"
    with pytest.raises(ValueError, match="already has a file"):
        _send(folder, "native.png", b"second", upload_id="test-upload-nextid")
    assert (folder / "native.png").read_bytes() == b"first"


def test_losing_resume_cleaned_on_status_and_success(folder):
    """A losing browser may ask status, never send another chunk, or close its tab."""
    def piece(token, data, offset, total):
        return server.save_chunk("", "stale.png", io.BytesIO(data), len(data),
                                 offset, total, into=str(folder), upload_id=token)
    assert piece("test-upload-stale-loser", b"AAAA", 0, 8)["have"] == 4
    assert piece("test-upload-stale-winner", b"BBBB", 0, 8)["have"] == 4
    assert piece("test-upload-stale-winner", b"BBBB", 4, 8)["saved"] == ["stale.png"]
    assert not list(folder.glob(".stale.png.*.part"))
    # Also sweep a leftover from an interrupted process when the loser only checks status.
    orphan = folder / ".stale.png.test-upload-stale-orphan.part"
    orphan.write_bytes(b"orphan")
    with pytest.raises(ValueError, match="already has a file"):
        server.upload_status("", "stale.png", False, 8, None, into=str(folder),
                             upload_id="test-upload-stale-orphan")
    assert not orphan.exists()
    assert (folder / "stale.png").read_bytes() == b"BBBBBBBB"


@pytest.mark.skipif(os.name == "nt", reason="POSIX hard-link fallback is bypassed by Windows os.rename")
def test_fallback_publication_cleanup_failure_is_still_success(folder, monkeypatch):
    import errno
    real_unlink = server.os.remove
    original_link = server.os.link
    real_cdll = server.ctypes.CDLL

    class UnsupportedRename:
        def __getattr__(self, attr):
            if attr == "renameat2":
                return None
            raise AttributeError(attr)

    monkeypatch.setattr(server.ctypes, "CDLL", lambda *_args, **_kw: UnsupportedRename())
    def fail_cleanup(path):
        if str(path).endswith(".part"):
            raise PermissionError(errno.EACCES, "delayed unlink")
        return real_unlink(path)
    monkeypatch.setattr(server.os, "remove", fail_cleanup)
    assert _send(folder, "cleanup.png", b"correct", upload_id="test-upload-cleanup")["saved"] == ["cleanup.png"]
    assert (folder / "cleanup.png").read_bytes() == b"correct"


@pytest.mark.skipif(os.name == "nt", reason="POSIX hard-link fallback is bypassed by Windows os.rename")
def test_when_rename_and_links_unavailable_publication_never_exposes_partial(folder, monkeypatch):
    import errno
    class UnsupportedRename:
        def __getattr__(self, attr):
            if attr == "renameat2":
                return None
            raise AttributeError(attr)
    monkeypatch.setattr(server.ctypes, "CDLL", lambda *_args, **_kw: UnsupportedRename())
    monkeypatch.setattr(server.os, "link", lambda *_: (_ for _ in ()).throw(
        OSError(errno.EOPNOTSUPP, "no hard links")))
    with pytest.raises(ValueError, match="cannot safely publish"):
        _send(folder, "unsupported.png", b"correct", upload_id="test-upload-unsupported")
    assert not (folder / "unsupported.png").exists()


def test_browser_retry_tokens_remain_independent_for_concurrent_attempts():
    """A same-metadata upload must not erase another pending attempt's resume token."""
    import shutil
    import subprocess
    from pathlib import Path
    if not shutil.which("node"):
        pytest.skip("Node.js unavailable")
    source = (Path(server.__file__).parent / "static" / "app.js").read_text(encoding="utf-8")
    helper = "const intoUploadRetries = " + source.split("const intoUploadRetries = ", 1)[1].split(
        "async function uploadResumable(", 1)[0]
    script = "const assert=require('node:assert/strict');\nconst crypto=require('node:crypto').webcrypto;\n" + helper + """
const params={into:"/train",name:"photo.png"};
const file={size:16384,lastModified:123456};
const first=intoUploadId(params,file), second=intoUploadId(params,file);
assert.notEqual(first.id,second.id);
assert.equal(intoUploadRetries.get(first.key).length,2);
activeIntoUploadIds.delete(first.id);
activeIntoUploadIds.delete(second.id);
const retryFirst=intoUploadId(params,file), retrySecond=intoUploadId(params,file);
assert.equal(retryFirst.id,first.id);
assert.equal(retrySecond.id,second.id);
"""
    result = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stdout + result.stderr
