"""CPU contract tests for the isolated Sequence Studio spike."""
import json
from types import SimpleNamespace

import pytest
from PIL import Image

from fizgig.sequence import caption_inputs, indexed_guides, read_result, result_path, write_result
from fizgig.captioners import CaptionResult, get
from fizgig.scripts import batch_caption


def pic(p, red):
    Image.new("RGB", (32, 32), (red, 0, 0)).save(p)
    return str(p)


def test_order_and_path_validation(tmp_path):
    root = tmp_path / "uploads"
    root.mkdir()
    a, b = pic(root / "a.png", 30), pic(root / "b.png", 80)
    outside = pic(tmp_path / "outside.png", 0)
    body = {"paths": [b, a], "instruction": "Compare the two images."}
    assert caption_inputs(body, root) == ([b, a], body["instruction"], 384)
    for bad in [[a, outside], [], [a] * 9, [str(root / "missing.png")]]:
        with pytest.raises(ValueError):
            caption_inputs({**body, "paths": bad}, root)
    with pytest.raises(ValueError):
        result_path(root, "../outside")


def test_indexed_guides_validate_indices_and_reference_roles(tmp_path):
    a, b, r = [pic(tmp_path / f"{i}.png", i) for i in range(3)]
    guides = [{"path": a, "frame_index": 0}, {"path": b, "frame_index": 57},
              {"path": r, "slot": "ref1"}]
    assert [idx for idx, _ in indexed_guides(guides, 73, True)] == [0, 57, None]
    with pytest.raises(ValueError):
        indexed_guides(guides, 73, False)
    for bad in [-1, 73, 1.5, True, 0]:
        with pytest.raises(ValueError):
            indexed_guides([guides[0], {"path": b, "frame_index": bad}], 73, False)


def test_sequence_worker_is_ordered_and_does_not_write_training_sidecars(tmp_path):
    a, b = pic(tmp_path / "a.png", 22), pic(tmp_path / "b.png", 91)
    seen = []

    class FakeCaptioner:
        def caption(self, images, request):
            seen.append(([im.getpixel((0, 0))[0] for im in images], request.instruction))
            return CaptionResult(text="The subject moves right.")

    ident = "a" * 32
    dest = result_path(tmp_path, ident)
    state = SimpleNamespace(desc=get("qwen3vl"), captioner=FakeCaptioner())
    job = {"sequence": {"id": ident, "paths": [b, a], "result_path": str(dest)},
           "instruction": "Describe the ordered transition.", "max_new_tokens": 100}
    assert batch_caption._run_job(state, job) is False
    assert seen == [([91, 22], job["instruction"])]
    assert read_result(tmp_path, ident) == {"id": ident, "status": "done", "text": "The subject moves right."}
    assert not list(tmp_path.glob("*.txt"))
    stop = tmp_path / "stop"
    stop.touch()
    assert batch_caption._run_job(state, {**job, "stop_file": str(stop)}) is True
    assert read_result(tmp_path, ident)["status"] == "stopped"
    assert len(seen) == 1


def test_result_atomic_and_missing(tmp_path):
    ident = "b" * 32
    assert read_result(tmp_path, ident) is None
    write_result(result_path(tmp_path, ident), {"id": ident, "status": "failed", "error": "test"})
    assert read_result(tmp_path, ident)["error"] == "test"
    assert not list(result_path(tmp_path, ident).parent.glob("*.tmp"))
