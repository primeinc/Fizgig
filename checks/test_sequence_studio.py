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
    assert caption_inputs({**body, "max_tokens": 2048}, root)[2] == 2048
    for bad_tokens in [63, 2049, 256.5, True]:
        with pytest.raises(ValueError):
            caption_inputs({**body, "max_tokens": bad_tokens}, root)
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
    import torch
    from fizgig.captioners import CaptionRequest
    from fizgig.captioners.qwen3vl import Qwen3VLCaptioner
    from fizgig.krea2.embedder import _strip_caption_preamble

    # Exercise the real Qwen wrapper and generate_caption. Stub only the
    # tokenizer/processor and model generation, which require model weights.
    seen = []
    b = pic(tmp_path / "b.png", 91)

    class Inputs(dict):
        def to(self, device):
            return self

    class Processor:
        def apply_chat_template(self, messages, **kwargs):
            seen.append(messages[0]["content"])
            return "prompt"

        def __call__(self, *, text, images, return_tensors):
            seen.append([im.getpixel((0, 0))[0] for im in images])
            return Inputs(input_ids=torch.tensor([[1, 2]]))

        def batch_decode(self, tokens, **kwargs):
            assert tokens.tolist() == [[3]]
            return [raw]

    class Qwen:
        device = "cpu"

        def generate(self, **kwargs):
            return torch.tensor([[1, 2, 3]])

    cap = Qwen3VLCaptioner(get("qwen3vl"), "cpu", {})
    cap.encoder = SimpleNamespace(_get_image_processor=Processor,
                                  _cap_image=lambda im, mp: im, qwen=Qwen())
    ident = "c" * 32
    dest = result_path(tmp_path, ident)
    state = SimpleNamespace(desc=get("qwen3vl"), captioner=cap)
    job = {"sequence": {"id": ident, "paths": [b, a], "result_path": str(dest)},
           "instruction": "Describe visible content."}
    assert batch_caption._run_job(state, job) is False
    assert read_result(tmp_path, ident)["text"] == raw
    assert seen[0] == [{"type": "image"}, {"type": "image"},
                       {"type": "text", "text": job["instruction"]}]
    assert seen[1] == [91, 5]
    # Normal dataset captions keep their existing normalization contract.
    ordinary = cap.caption(Image.open(a), CaptionRequest(instruction="Describe."))
    assert ordinary.text == _strip_caption_preamble(" ".join(raw.split()).strip())
    assert ordinary.text != raw
    # Sequence results must fail, not silently save, if the model uses its entire budget.
    with pytest.raises(ValueError, match="reached its 1-token output budget"):
        cap.caption(Image.open(a), CaptionRequest(instruction="Describe.", max_new_tokens=1, preserve_raw=True))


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
    with pytest.raises(ValueError, match="missing"):
        studio_worker._cond(eng, {"keyframes": [{"slot": "first", "path": str(tmp_path / "missing.png")}]}, 32, 32, 22)
    monkeypatch.setattr(eng, "keyframe_slots", ("first",), raising=False)
    with pytest.raises(ValueError, match="Invalid or repeated"):
        studio_worker._cond(eng, legacy, 32, 32, 22)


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


@pytest.mark.parametrize("pieces,native_slots", [(False, False), (True, False), (False, True)])
def test_native_queue_reaches_h3_sampler_with_ordered_guides(tmp_path, monkeypatch, pieces, native_slots):
    """Actual queue, Studio dispatch, H3 clip contract and continuation.

    Replace only the GPU primitives and final video encoding. Distinct scalar
    latents identify source images so a misrouted guide cannot pass the test.
    """
    from pathlib import Path

    import torch

    from fizgig.minimax import continuation as co
    from fizgig.minimax.model import latent_frames_for_pixels, pixel_frames_for_latent
    from fizgig.repair_studio.h3_engine import H3RepairEngine
    from fizgig.scripts import studio_worker
    from fizgig.web import studio, studio_queue

    indices = [0, 123] if native_slots else [0, 22, 57, 123]
    paths = [pic(tmp_path / f"anchor{i}.png", i + 1) for i in range(len(indices))]
    prompt = "First action.\n0.917s: Second action.\n2.375s: Third action."
    load = {"family": "minimax", "primary": "", "canvas": [32, 32, 73 if pieces else 124, 16, 0]}
    state = {"seed": 42, "prompt": prompt, "blocks": {}, "preview_width": 32, "preview_height": 32,
             "primary_scale": .75, "donor_scale": 1}
    extra = {"video": {"frames": 124, "width": 32, "height": 32, "steps": 6, "turbo": 0,
                       "sound": False, "pieces": pieces, "piece": 73 if pieces else 0},
             "panes": "tweaked", "ref_mode": False,
             "keyframes": ([{"path": p, "slot": slot} for p, slot in zip(paths, ("first", "last"))]
                           if native_slots else [{"path": p, "frame_index": i} for p, i in zip(paths, indices)])}
    monkeypatch.setattr(studio_queue, "QUEUE_FILE", str(tmp_path / "queue.json"))
    monkeypatch.setattr(studio_queue, "_q", {"items": [], "paused": False, "reason": "",
                                             "waiting": "", "job": "", "loaded": True})
    monkeypatch.setattr(studio_queue, "_hooks", {"busy": None, "load": None})
    monkeypatch.setattr(studio, "_S", {**studio._S, "state": "ready", "rendering": False,
                                         "proc": object(), "gens": {}, "pending": None,
                                         "load_key": json.dumps(load, sort_keys=True)})
    monkeypatch.setattr(studio, "OUT_DIR", str(tmp_path / "worker"))
    commands = []
    monkeypatch.setattr(studio, "_send", commands.append)

    item = studio_queue.add(load, {"state": state, "extra": extra}, "sequence")
    studio_queue._tick()
    assert studio_queue.status()["items"][0]["status"] == "rendering"
    assert len(commands) == 1
    command = commands[0]
    assert command["state"] == state and command["keyframes"] == extra["keyframes"]
    assert command["video"] == extra["video"] and command["panes"] == "tweaked"

    eng = H3RepairEngine()
    eng.primary_network = object()  # native blank-primary sentinel; no weights loaded
    eng.int8_attention = False
    monkeypatch.setattr(eng, "block_ids", lambda: [], raising=False)
    calls = []

    def encode(image, width, height):
        return torch.full((1, 24, 1, 2, 2), float(image.getpixel((0, 0))[0]))

    def sample(st, **kw):
        calls.append({"frames": kw["frames"], "prompt": st.prompt, "seed": st.seed,
                      "scale": st.primary_scale,
                      "guides": [(i, int(t.flatten()[0])) for i, t in (st.keyframes or [])],
                      "continued": "model" in kw})
        return torch.zeros(1, 24, latent_frames_for_pixels(kw["frames"]), 2, 2), None

    def decode(latent):
        return [Image.new("RGB", (32, 32), (30, 40, 50))
                for _ in range(pixel_frames_for_latent(latent.shape[2]))]

    monkeypatch.setattr(eng, "encode_keyframe", encode)
    monkeypatch.setattr(eng, "render_latent", sample)
    monkeypatch.setattr(eng, "decode_clip_frames", decode)
    monkeypatch.setattr(studio_worker, "S", {"engine": eng, "desc": SimpleNamespace(
        video_workbench=True, clip_spec=None), "render": None, "kf": {}})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 0)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    written = []

    def encode_fixture(clip, png, mp4, fps, rate):
        assert len(clip["frames"]) == 124 and fps == 24
        clip["middle"].save(png)
        Path(mp4).write_bytes(b"CPU test fixture: not generated video")
        written.append(mp4)
        return mp4

    monkeypatch.setattr(studio_worker, "_write_clip", encode_fixture)
    monkeypatch.setattr(studio, "on_job_end", studio_queue.job_ended)
    monkeypatch.setattr(studio, "autosave", lambda gen: list(written[:1]))
    events = []

    def emit(**ev):
        events.append(ev)
        studio._event(ev)

    monkeypatch.setattr(studio_worker, "emit", emit)
    studio_worker._render(command)
    assert not [e for e in events if e.get("ev") == "error"], events
    row = studio_queue.status()["items"][0]
    assert row["status"] == "done" and row["paths"]
    assert row["metrics"]["render_seconds"] >= 0
    assert all(c["scale"] == .75 for c in calls)
    if not pieces:
        assert calls == [{"frames": 124, "prompt": prompt, "seed": 42, "scale": .75,
                          "guides": [(i, n + 1) for n, i in enumerate(indices)],
                          "continued": False}]
        assert "continuation" not in row["metrics"]
    else:
        lengths = co.piece_lengths(124, 73)
        starts = [0] + co.joins(lengths)
        prompts = co.piece_prompts(prompt, lengths)
        main = [c for c in calls if c["frames"] > 5]
        assert [c["frames"] for c in main] == lengths
        assert [c["prompt"] for c in main] == prompts
        assert main[0]["guides"] == [(0, 1), (22, 2), (57, 3)]
        assert main[-1]["guides"] == [(123 - (starts[-1] - co._frames_of(co.CTX)), 4)]
        assert all(c["continued"] for c in main[1:])
        assert row["metrics"]["continuation"] == [
            {"first_new_frame": first, "native_frames": n, "prompt": text}
            for first, n, text in zip(starts, lengths, prompts)]
