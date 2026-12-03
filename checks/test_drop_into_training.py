"""Pictures dropped on Image Prep or Captions join the training folder (#392): an upload may go into the training folder
picked on Start and nowhere else, takes pictures, clips, songs and captions (never a zip), and never replaces a file
already there - a different file of the same name is refused; the same file again counts as done."""
import io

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
