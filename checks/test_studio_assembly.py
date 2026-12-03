"""Assembly contract: only verified saved pairwise attempts enter native FFmpeg export."""
from pathlib import Path
import pytest

from fizgig.web import studio, studio_queue, studio_assembly


@pytest.fixture
def recorded(monkeypatch, tmp_path):
    studio_assembly._tasks.clear()
    studio_assembly._pending_auto.clear()
    root = tmp_path / "Studio_Outputs"
    root.mkdir()
    rows = {}
    for i in range(3):
        file = root / f"part{i}_tweaked_seed{i}.mp4"
        file.write_bytes(b"synthetic bytes; media decoded only in the separate browser acceptance")
        rows[f"part{i}"] = {
            "id": f"part{i}", "status": "done", "label": f"{i} to {i+1}",
            "paths": [str(file)], "queued_ts": i + 1,
            "context": {"project_id": "sequence-one", "project_name": "Example",
                        "run_id": "attempt-one", "strategy": "pairwise", "segment": str(i),
                        "segment_index": str(i), "segment_count": "3"},
            "render": {"state": {"seed": i + 1}, "extra": {"video": {"frames": 22, "sound": False}}},
        }

    def read(item_id):
        return {"item": rows.get(item_id), "error": ""}

    def checked(path):
        p = Path(path).resolve()
        if not p.is_file():
            return ""
        try:
            p.relative_to(root.resolve())
        except ValueError:
            return ""
        return str(p)

    monkeypatch.setattr(studio_queue, "history", lambda item_id: read(item_id))
    monkeypatch.setattr(studio, "output_file", checked)
    monkeypatch.setattr(studio, "outputs_dir", lambda: str(root))
    return rows, root


def test_assembly_accepts_only_same_project_attempt_chronologically(recorded):
    rows, root = recorded
    order = ["part0", "part1", "part2"]
    records, paths = studio_assembly._inputs(order, "tweaked")
    assert [r["id"] for r in records] == order
    with pytest.raises(ValueError, match="complete"):
        studio_assembly._inputs(order[:2], "tweaked")
    assert all(Path(p).is_file() for p in paths)
    with pytest.raises(ValueError, match="chronological"):
        studio_assembly._inputs(order[::-1], "tweaked")
    rows["part2"]["context"]["segment_index"] = "0"
    with pytest.raises(ValueError, match="complete"):
        studio_assembly._inputs(order, "tweaked")
    rows["part2"]["context"]["segment_index"] = "2"
    with pytest.raises(ValueError, match="distinct"):
        studio_assembly._inputs(["part0", "part0"], "tweaked")
    with pytest.raises(ValueError, match="not uniquely"):
        studio_assembly._inputs(order[:2], "original")
    rows["part1"]["context"]["run_id"] = "another-attempt"
    with pytest.raises(ValueError, match="one Sequence project"):
        studio_assembly._inputs(order[:2], "tweaked")
    rows["part1"]["context"]["run_id"] = "attempt-one"
    rows["part1"]["status"] = "failed"
    with pytest.raises(ValueError, match="finish successfully"):
        studio_assembly._inputs(order[:2], "tweaked")


def test_source_media_must_stay_in_studio_outputs(recorded, tmp_path):
    rows, _ = recorded
    outside = tmp_path / "external_tweaked_seed0.mp4"
    outside.write_bytes(b"external clip")
    rows["part0"]["paths"] = [str(outside)]
    with pytest.raises(ValueError, match="outside the configured Studio outputs"):
        studio_assembly._inputs(["part0", "part1"], "tweaked")
    assert outside.read_bytes() == b"external clip"


def test_auto_assembly_waits_for_all_segments_and_uses_exact_attempt(recorded, monkeypatch):
    rows, _ = recorded
    for r in rows.values():
        r["context"]["auto_assemble"] = "1"
        r["context"]["assembly_audio"] = "silent"
    monkeypatch.setattr(studio_queue, "run_records", lambda p, run: list(rows.values()))
    captured = []
    monkeypatch.setattr(studio_assembly, "start",
                        lambda ids, variant, audio: captured.append((ids, variant, audio)) or {"task": {"id": "auto"}})
    rows["part2"]["status"] = "waiting"
    ctx = rows["part0"]["context"]
    assert studio_assembly.auto_start(ctx) is None and not captured
    rows["part2"]["status"] = "done"
    assert studio_assembly.auto_start(ctx)["task"]["id"] == "auto"
    assert captured == [(["part0", "part1", "part2"], "tweaked", "silent")]


def test_assembly_ffmpeg_contract_preserves_or_explicitly_omits_audio():
    clips = ["clip-1.mp4", "clip-2.mp4"]
    silent = studio_assembly._command("/bin/ffmpeg", clips, "/out/final.mp4", "silent")
    audible = studio_assembly._command("/bin/ffmpeg", clips, "/out/final.mp4", "keep")
    # The concat filter is part of the -filter_complex argument, not a separate argv entry.
    assert "-filter_complex" in silent and "-filter_complex" in audible
    silent_filter = silent[silent.index("-filter_complex") + 1]
    audible_filter = audible[audible.index("-filter_complex") + 1]
    assert "concat=n=2:v=1:a=0[v]" in silent_filter and "-an" in silent
    assert "concat=n=2:v=1:a=1[v][a]" in audible_filter and "-c:a" in audible
    assert "[0:a:0]" not in silent_filter and "[0:a:0]" in audible_filter
    assert "-map" in silent and "[v]" in silent
    assert "-progress" in silent and "pipe:1" in silent
    assert "-c:v" in audible and "libx264" in audible
    assert clips[0] in silent and clips[1] in silent
    with pytest.raises(ValueError, match="audio"):
        studio_assembly._command("ffmpeg", clips, "out.mp4", "maybe")
