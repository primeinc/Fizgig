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
    with pytest.raises(ValueError):
        caption_inputs([], root)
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


def test_sequence_preserves_structured_model_output(tmp_path):
    a = pic(tmp_path / "a.png", 5)
    raw = '{\n  "caption": "A  clock",\n  "capture_time": null\n}'
    class Fake:
        def caption(self, images, request):
            return CaptionResult(text=raw)
    ident = "c" * 32
    dest = result_path(tmp_path, ident)
    state = SimpleNamespace(desc=get("qwen3vl"), captioner=Fake())
    job = {"sequence": {"id": ident, "paths": [a], "result_path": str(dest)},
           "instruction": "Describe visible content."}
    assert batch_caption._run_job(state, job) is False
    assert read_result(tmp_path, ident)["text"] == raw


def test_result_atomic_and_missing(tmp_path):
    ident = "b" * 32
    assert read_result(tmp_path, ident) is None
    write_result(result_path(tmp_path, ident), {"id": ident, "status": "failed", "error": "test"})
    assert read_result(tmp_path, ident)["error"] == "test"
    assert not list(result_path(tmp_path, ident).parent.glob("*.tmp"))


def test_native_worker_encodes_explicit_guides_and_legacy_slots(tmp_path, monkeypatch):
    from fizgig.scripts import studio_worker

    a, b, r = [pic(tmp_path / f"{i}.png", i * 30) for i in range(3)]
    seen = []

    class Engine:
        supports_keyframes = True
        supports_indexed_keyframes = True
        keyframe_slots = ("first", "last")

        def encode_keyframe(self, image, width, height):
            seen.append(("anchor", image.getpixel((0, 0))[0], width, height))
            return ("latent", image.getpixel((0, 0))[0])

        def encode_reference_image(self, image, width, height):
            seen.append(("ref", image.getpixel((0, 0))[0], width, height))
            return ("reference", image.getpixel((0, 0))[0])

    eng = Engine()
    monkeypatch.setitem(studio_worker.S, "kf", {})
    guides = [{"path": a, "frame_index": 0}, {"path": b, "frame_index": 57},
              {"path": r, "slot": "ref1"}]
    kf, refs = studio_worker._cond(eng, {"keyframes": guides, "ref_mode": True}, 32, 32, 73)
    assert kf == [(0, ("latent", 0)), (57, ("latent", 30))]
    assert refs == [("reference", 60)]
    # Moving an anchor reuses its encoded image, but must change its temporal index.
    guides[1]["frame_index"] = 58
    kf, refs = studio_worker._cond(eng, {"keyframes": guides, "ref_mode": True}, 32, 32, 73)
    assert kf[1] == (58, ("latent", 30)) and len(seen) == 3
    with pytest.raises(ValueError):
        studio_worker._cond(eng, {"keyframes": guides, "ref_mode": False}, 32, 32, 73)
    legacy = {"keyframes": [{"slot": "first", "path": a}, {"slot": "last", "path": b}]}
    kf, refs = studio_worker._cond(eng, legacy, 32, 32, 22)
    assert kf == [(0, ("latent", 0)), (21, ("latent", 30))] and refs is None


def test_sequence_caption_request_uses_native_worker_and_excludes_training(tmp_path, monkeypatch):
    from fizgig.web import server, captions, studio, studio_queue, tools

    uploads = tmp_path / "uploads"
    uploads.mkdir()
    a, b = pic(uploads / "a.png", 10), pic(uploads / "b.png", 20)
    weights = tmp_path / "qwen.safetensors"
    weights.touch()
    monkeypatch.setattr(server, "UPLOAD_FILES", str(uploads))
    monkeypatch.setattr(server, "_gpu_training", lambda: False)
    monkeypatch.setattr(server, "_training_waits", lambda: False)
    monkeypatch.setattr(tools, "holding_gpu", lambda: False)
    monkeypatch.setattr(studio, "generating", lambda: False)
    monkeypatch.setattr(studio, "status", lambda: {"state": "idle"})
    monkeypatch.setattr(studio_queue, "status", lambda: {"job": "", "left": 0, "paused": False})
    monkeypatch.setattr(server, "load_prefs", lambda: {"pref": "chosen"})
    monkeypatch.setattr(server, "captioner_for", lambda prefs: str(weights))
    seen = []

    def worker(*args, **kwargs):
        seen.append((args, kwargs))
        return {"id": kwargs["sequence_id"], "files": len(kwargs["only"])}

    monkeypatch.setattr(captions, "ai_captions", worker)
    body = {"paths": [b, a], "instruction": "Compare these ordered images.", "max_tokens": 512}
    r = server._start_sequence_caption(body)
    args, kw = seen[0]
    assert args[:4] == ({"pref": "chosen"}, str(weights), str(uploads), captions.QWEN_KEY)
    assert args[5:7] == (body["instruction"], 512) and args[9] is False
    assert kw["only"] == [b, a] and kw["sequence_id"] == r["id"]
    monkeypatch.setattr(studio, "generating", lambda: True)
    with pytest.raises(ValueError, match="Studio"):
        server._start_sequence_caption(body)
    assert len(seen) == 1


def test_sequence_http_routes_require_token_and_use_request_identity(monkeypatch):
    import http.client
    import threading
    from http.server import ThreadingHTTPServer
    from fizgig.web import server, captions

    ident = "a" * 32
    seen = []
    monkeypatch.setattr(server, "_start_sequence_caption", lambda b: seen.append(b) or {"id": ident})
    monkeypatch.setattr(captions, "sequence_status", lambda i: {"id": i, "status": "done", "text": "test"})
    monkeypatch.setattr(captions, "cancel_sequence", lambda i: {"ok": i == ident})

    class Handler(server.Handler):
        password = None
        local_only = False

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()

    def call(method, path, body=None, token=True):
        conn = http.client.HTTPConnection("127.0.0.1", httpd.server_port, timeout=3)
        try:
            headers = {"Content-Type": "application/json"}
            if token:
                headers["X-Fizgig-Token"] = server.TOKEN
            conn.request(method, path, json.dumps(body) if body is not None else None, headers)
            response = conn.getresponse()
            return response.status, json.loads(response.read())
        finally:
            conn.close()

    try:
        assert call("POST", "/api/captions/sequence", {"paths": []}, False)[0] == 403
        assert seen == []
        body = {"paths": ["a", "b"], "instruction": "test"}
        assert call("POST", "/api/captions/sequence", body) == (200, {"id": ident})
        assert seen == [body]
        assert call("GET", "/api/captions/sequence?id=" + ident)[1]["text"] == "test"
        assert call("POST", "/api/captions/sequence/cancel", {"id": ident}) == (200, {"ok": True})
        assert call("POST", "/api/captions/sequence/cancel", {"id": "b" * 32}) == (200, {"ok": False})
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(3)


def test_render_event_persists_worker_metrics(tmp_path, monkeypatch):
    from fizgig.web import studio, studio_queue

    monkeypatch.setattr(studio_queue, "QUEUE_FILE", str(tmp_path / "queue.json"))
    monkeypatch.setattr(studio_queue, "_q", {"items": [], "paused": False, "reason": "",
                                             "waiting": "", "job": "", "loaded": True})
    item = studio_queue.add({"family": "minimax"}, {"state": {"seed": 1}}, "sequence")
    gen = 10
    monkeypatch.setattr(studio, "_S", {**studio._S, "gens": {gen: {"job": item["id"]}},
                                         "pending": None})
    monkeypatch.setattr(studio, "on_job_end", studio_queue.job_ended)
    monkeypatch.setattr(studio, "autosave", lambda gen: ["/out/a.mp4"])
    metrics = {"render_seconds": 8.25, "peak_allocated_gib": 9.5, "peak_reserved_gib": 11.0}
    studio._event({"ev": "rendered", "gen": gen, "metrics": metrics})
    row = studio_queue.status()["items"][0]
    assert row["status"] == "done" and row["metrics"] == metrics and row["paths"] == ["/out/a.mp4"]
    assert json.loads((tmp_path / "queue.json").read_text())[0]["metrics"] == metrics
