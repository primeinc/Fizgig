"""Studio's own queue: jobs load their model when it differs, render one at a time, are saved, and fail on their own;
it pauses (never resumes by itself) and waits while training has the GPU; a page edit waits for a job instead of
cancelling it; a training start waits for a Studio render and pauses the Studio queue."""
import pytest

server = pytest.importorskip("fizgig.web.server")
from fizgig.web import queue as webqueue  # noqa: E402
from fizgig.web import studio, studio_queue  # noqa: E402


@pytest.fixture
def q(tmp_path, monkeypatch):
    monkeypatch.setattr(studio_queue, "QUEUE_FILE", str(tmp_path / "studio_queue.json"))
    monkeypatch.setattr(studio_queue, "HISTORY_FILE", str(tmp_path / "studio_runs.json"))
    studio_queue._q.update(items=[], paused=False, reason="", waiting="", job="", loaded=True)
    world = {"state": "idle", "rendering": False, "key": None, "loads": [], "renders": [], "busy": ""}

    def load(body):
        world["loads"].append(body)
        world["state"] = "ready"
        world["key"] = None                      # studio.load forgets the key; the queue sets it after

    def render_job(state, extra, job):
        if world["state"] != "ready" or world["rendering"]:
            return False
        world["rendering"] = job
        world["renders"].append(job)
        return True
    monkeypatch.setattr(studio_queue, "_hooks", {"load": load, "busy": lambda: world["busy"]})
    monkeypatch.setattr(studio, "status", lambda: {"state": world["state"], "error": ""})
    monkeypatch.setattr(studio, "generating", lambda: bool(world["rendering"]))
    monkeypatch.setattr(studio, "current_job", lambda: world["rendering"] or "")
    monkeypatch.setattr(studio, "load_key", lambda: world["key"])
    monkeypatch.setattr(studio, "set_load_key", lambda k: world.__setitem__("key", k))
    monkeypatch.setattr(studio, "render_job", render_job)

    def finish(ok=True):
        job, world["rendering"] = world["rendering"], False
        studio_queue.job_ended(job, ok, ["/out/a.png"] if ok else [], "" if ok else "boom")
    world["finish"] = finish
    return world


def _job(lora="a", family="klein"):
    return studio_queue.add({"family": family, "primary": lora}, {"state": {"seed": 1}, "extra": {}}, "p")


def test_jobs_load_render_and_share_a_load(q):
    a, b = _job("a"), _job("a")
    studio_queue._tick()                         # loads the model
    assert len(q["loads"]) == 1 and studio_queue.status()["items"][0]["status"] == "loading"
    studio_queue._tick()                         # ready: renders
    assert q["renders"] == [a["id"]]
    q["finish"]()
    studio_queue._tick()                         # same load: no second load
    assert len(q["loads"]) == 1 and q["renders"] == [a["id"], b["id"]]
    q["finish"](ok=False)
    st = {i["id"]: i for i in studio_queue.status()["items"]}
    assert st[a["id"]]["status"] == "done" and st[a["id"]]["paths"] == ["/out/a.png"]
    assert st[b["id"]]["status"] == "failed" and st[b["id"]]["error"] == "boom"


def test_another_model_loads_again(q):
    # another LoRA on the same model swaps in place instead (test_studio_queue_swap)
    _job("a")
    _job("b", family="zimage")
    for _ in range(2):
        studio_queue._tick()
    q["finish"]()
    studio_queue._tick()
    assert [(x["family"], x["primary"]) for x in q["loads"]] == [("klein", "a"), ("zimage", "b")]


def test_pause_never_resumes_by_itself_and_training_waits(q):
    _job()
    assert studio_queue.pause("You left Studio.")
    for _ in range(3):
        studio_queue._tick()
    assert not q["loads"] and studio_queue.status()["paused"]
    studio_queue.resume()
    q["busy"] = "Waiting for the training run to finish."
    studio_queue._tick()
    assert not q["loads"] and studio_queue.status()["waiting"] == q["busy"]
    q["busy"] = ""
    studio_queue._tick()
    assert q["loads"]


def test_pause_needs_waiting_jobs(q):
    assert not studio_queue.pause("x")           # an empty queue isn't marked paused


def test_a_page_edit_waits_for_a_job(monkeypatch):
    sent = []
    monkeypatch.setattr(studio, "_send", lambda m: sent.append(m))
    studio._S.update(state="ready", rendering=True, gen=5, pending=None, nolora_busy=False,
                     gens={5: {"job": "j1"}})
    r = studio.render({"seed": 1})
    assert r.get("after_job") and not sent and studio._S["pending"]
    studio._S["gens"] = {5: {}}                  # a page render going: the edit cancels it, as before
    studio.render({"seed": 2})
    assert sent == [{"cmd": "cancel"}]
    studio._S.update(rendering=False, pending=None, gens={})


def test_training_start_waits_for_a_studio_render(q, monkeypatch):
    _job()
    monkeypatch.setattr(studio, "generating", lambda: True)
    monkeypatch.setattr(server.captions, "status", lambda: {"state": "idle"})
    with server._lock:
        server._run.update(proc=None, state="idle")
    r = server._start_one("klein", {}, "", "", None, "", None, "")
    assert r.get("wait") and studio_queue.status()["paused"]


def test_waiting_on_studio_looks_again_soon(monkeypatch):
    calls = []
    monkeypatch.setattr(webqueue, "schedule", lambda d, s: calls.append(d))
    webqueue._q.update(items=[{"id": "x", "image_folder": ".", "lora": "l"}], held=False)
    webqueue.start_next(lambda item: (False, "wait-soon: Studio is finishing a render."))
    assert calls == [3] and webqueue._q["waiting"] == "Studio is finishing a render."
    webqueue._q.update(items=[], waiting="")


def _after_job(monkeypatch, load_key, page_key):
    """A queue job's render ends while a page render waits: what happens to the waiting one."""
    sent = []
    monkeypatch.setattr(studio, "_send", lambda m: sent.append(m))
    monkeypatch.setattr(studio, "autosave", lambda gen: [])
    monkeypatch.setattr(studio, "on_job_end", lambda *a, **k: None)
    studio._S.update(state="ready", rendering=True, gen=9, gens={9: {"job": "j"}}, pending=None, nolora_busy=False,
                     load_key=load_key, page_key=page_key, page_waiting=0.0, proc=object())
    assert studio.render({"seed": 3}).get("after_job")
    studio._event({"ev": "rendered", "gen": 9})
    return sent


def test_your_waiting_render_never_runs_on_a_jobs_lora(monkeypatch):
    sent = _after_job(monkeypatch, load_key='{"primary": "B"}', page_key='{"primary": "A"}')
    assert not [m for m in sent if m.get("cmd") == "render"] and studio.page_waiting()
    studio._S.update(rendering=False, page_waiting=0.0)


def test_your_waiting_render_runs_on_your_own_load(monkeypatch):
    sent = _after_job(monkeypatch, load_key='{"primary": "A"}', page_key='{"primary": "A"}')
    assert [m for m in sent if m.get("cmd") == "render"] and not studio.page_waiting()
    studio._S.update(rendering=False, pending=None)


def test_a_page_render_on_a_jobs_lora_reloads_yours(monkeypatch):
    monkeypatch.setattr(studio, "_send", lambda m: None)
    studio._S.update(state="ready", rendering=False, gens={}, load_key='{"primary": "B"}', page_key='{"primary": "A"}',
                     page_waiting=0.0)
    assert studio.render({"seed": 1}).get("reload")
    studio._S.update(load_key=None, page_key=None, page_waiting=0.0)


def test_a_page_that_went_away_doesnt_hold_the_queue(monkeypatch):
    import time
    studio._S["page_waiting"] = time.time() - studio.PAGE_WAIT_S - 1
    assert not studio.page_waiting()
    studio._S["page_waiting"] = 0.0


def test_a_dead_workers_waiting_render_holds_nothing():
    studio._S.update(state="idle", rendering=False, pending=({"seed": 1}, None))
    assert not studio.generating()
    studio._S["pending"] = None


def test_resume_and_continue_wait_then_start_by_themselves(monkeypatch):
    import time
    calls = []

    def one(*a):
        calls.append(a)
        return {"wait": "Studio is finishing a render.", "error": "x"} if len(calls) < 3 else {"ok": True}
    monkeypatch.setattr(server, "_start_one", one)
    monkeypatch.setattr(server, "GPU_WAIT_S", 0.01)
    r = server._start("klein", {}, "", resume="state")
    assert r.get("ok") and r.get("queued") and server._training_waits()
    for _ in range(200):
        if len(calls) >= 3 and not server._gpu_wait["n"]:
            break
        time.sleep(0.01)
    assert len(calls) == 3 and not server._gpu_wait["n"]
    assert server._start("klein", {}, "", raw_wait=True).get("ok")     # Start Training takes the wait as it is


def test_studio_starts_nothing_while_a_run_waits(monkeypatch):
    monkeypatch.setattr(server, "_training_waits", lambda: True)
    with pytest.raises(ValueError):
        server._studio_post("render", {"state": {}})
    assert "training run" in server._studio_queue_busy()


def test_sequence_snapshot_survives_history_clear_and_rerun(q):
    snapshot = {"version": 1, "id": "p", "name": "Original", "anchors": [], "refs": [], "jobs": []}
    item = studio_queue.add({"family": "minimax"}, {"state": {"seed": 3}, "extra": {}},
                            "saved Sequence", context={"project_id": "p", "run_id": "a"},
                            snapshot=snapshot)
    snapshot["name"] = "Modified after submission"
    assert item["snapshot"]["name"] == "Original"
    studio_queue.job_ended(item["id"], True, ["/out/one.mp4"])
    studio_queue.clear_done()
    old = studio_queue.history(item_id=item["id"])["item"]
    assert old["snapshot"]["name"] == "Original"
    assert studio_queue.history()["items"][0]["has_snapshot"] is True
    redo = studio_queue.rerun(item["id"])
    assert redo["snapshot"]["name"] == "Original"
    with pytest.raises(ValueError, match="does not match"):
        studio_queue.add({"family": "minimax"}, {"state": {}}, "bad",
                         context={"project_id": "p"}, snapshot={**snapshot, "id": "other"})


def test_unwritable_queue_refuses_remove_clear_and_reorder(q, monkeypatch, tmp_path):
    a = _job("a")
    b = _job("b")
    c = _job("c")
    studio_queue.job_ended(a["id"], True, ["/out/done.mp4"])
    before = [i["id"] for i in studio_queue.status()["items"]]
    monkeypatch.setattr(studio_queue, "QUEUE_FILE", str(tmp_path / "missing" / "studio_queue.json"))
    with pytest.raises(ValueError, match="persist Studio queue"):
        studio_queue.remove(b["id"])
    assert [i["id"] for i in studio_queue.status()["items"]] == before
    with pytest.raises(ValueError, match="persist Studio queue"):
        studio_queue.clear_done()
    assert [i["id"] for i in studio_queue.status()["items"]] == before
    with pytest.raises(ValueError, match="persist Studio queue"):
        studio_queue.move(c["id"], -1)
    assert [i["id"] for i in studio_queue.status()["items"]] == before
    assert studio_queue.status()["persistence_error"]


def test_unwritable_queue_refuses_to_admit_job(q, monkeypatch, tmp_path):
    monkeypatch.setattr(studio_queue, "QUEUE_FILE", str(tmp_path / "missing" / "studio_queue.json"))
    with pytest.raises(ValueError, match="persist Studio queue"):
        _job("unwritable")
    assert not studio_queue.status()["items"]
    assert studio_queue.status()["persistence_error"]
    monkeypatch.setattr(studio_queue, "QUEUE_FILE", str(tmp_path / "studio_queue_restored.json"))
    added = _job("writable")
    assert studio_queue.status()["items"][0]["id"] == added["id"]
    assert not studio_queue.status()["persistence_error"]


def test_waiting_queue_source_preview_is_bounded_and_sanitized(q):
    data={"state":{"prompt":"private long prompt"}, "extra":{"keyframes":[
        {"slot":"first","path":"/uploads/a.png"},
        {"slot":"last","path":"/uploads/b.png"},
        {"slot":"ref1","path":"/uploads/c.png"}]}}
    studio_queue.add({"family":"minimax"}, data, "reconstruction")
    item=studio_queue.status()["items"][0]
    assert item["preview"]==[{"slot":"first","path":"/uploads/a.png"},
                             {"slot":"last","path":"/uploads/b.png"}]
    assert "render" not in item and "private long prompt" not in str(item)


def test_completed_render_history_survives_queue_eviction_and_clear(q):
    count = studio_queue.DONE_KEEP + 4
    ids = []
    for i in range(count):
        item = _job(lora=f"lora-{i}")
        ids.append(item["id"])
        studio_queue.job_ended(item["id"], True, [f"/out/{i}.mp4"])
    assert len(studio_queue.status()["items"]) == studio_queue.DONE_KEEP
    records = studio_queue.history(limit=200)
    assert not records["error"] and records["total"] == count
    assert {r["id"] for r in records["items"]} == set(ids)
    assert studio_queue.history(item_id=ids[0])["item"]["paths"] == ["/out/0.mp4"]
    studio_queue.clear_done()
    assert not studio_queue.status()["items"]
    assert studio_queue.history(limit=200)["total"] == count


def test_rerun_from_history_creates_new_request_without_overwriting(q):
    item = studio_queue.add({"family": "klein", "primary": "lora"},
                            {"state": {"seed": 99}, "extra": {}}, "seed-99",
                            context={"project_id": "p1", "run_id": "r1", "strategy": "pairwise"})
    studio_queue.job_ended(item["id"], True, ["/out/original.mp4"])
    studio_queue.clear_done()
    redo = studio_queue.rerun(item["id"])
    assert redo["id"] != item["id"]
    assert redo["status"] == "waiting" and not redo["paths"]
    assert redo["render"] == item["render"] and redo["load"] == item["load"]
    assert redo["context"]["retry_of"] == item["id"]
    assert redo["context"]["project_id"] == "p1"
    assert studio_queue.history(item_id=item["id"])["item"]["paths"] == ["/out/original.mp4"]
    with pytest.raises(ValueError, match="finished"):
        studio_queue.rerun(redo["id"])


def test_unreadable_history_is_never_overwritten(q):
    from pathlib import Path
    path = Path(studio_queue.HISTORY_FILE)
    path.write_text("{corrupted", encoding="utf-8")
    item = _job()
    studio_queue.job_ended(item["id"], False, error="simulation")
    assert path.read_text(encoding="utf-8") == "{corrupted"
    assert studio_queue.status()["history_error"]
    assert studio_queue.history()["error"]
    assert studio_queue.history()["items"][0]["id"] == item["id"]


def test_removing_waiting_job_keeps_record_and_allows_requeue(q):
    item = _job(lora="waiting-lora")
    studio_queue.remove(item["id"])
    assert not studio_queue.status()["items"]
    record = studio_queue.history(item_id=item["id"])["item"]
    assert record["status"] == "removed" and record["render"] == item["render"]
    replacement = studio_queue.rerun(item["id"])
    assert replacement["status"] == "waiting"
    assert replacement["id"] != item["id"]
    assert replacement["context"]["retry_of"] == item["id"]


def test_corrupt_history_refuses_to_clear_or_remove_unarchived_results(q):
    from pathlib import Path
    item = _job(lora="finished")
    studio_queue.job_ended(item["id"], True, ["/out/finished.mp4"])
    history_path = Path(studio_queue.HISTORY_FILE)
    history_path.write_text("{unreadable", encoding="utf-8")
    with pytest.raises(ValueError, match="Could not preserve"):
        studio_queue.clear_done()
    with pytest.raises(ValueError, match="Could not preserve"):
        studio_queue.remove(item["id"])
    assert studio_queue.status()["items"][0]["id"] == item["id"]
    assert history_path.read_text(encoding="utf-8") == "{unreadable"
    history_path.unlink()
    studio_queue.clear_done()
    assert studio_queue.history(item_id=item["id"])["item"]["paths"] == ["/out/finished.mp4"]


def test_completed_pairwise_run_offers_auto_assembly_only_when_opted_in(q, monkeypatch):
    from fizgig.web import studio_assembly
    calls = []
    monkeypatch.setattr(studio_assembly, "auto_start", lambda ctx: calls.append(ctx.copy()))
    context = {"project_id": "p", "run_id": "r", "strategy": "pairwise",
               "auto_assemble": "1", "assembly_audio": "silent",
               "segment_count": "2"}
    a = studio_queue.add({"family": "minimax"}, {"state": {"seed": 1}, "extra": {}},
                         "A", context={**context, "segment_index": "0"})
    studio_queue.job_ended(a["id"], True, ["/out/a.mp4"])
    assert len(calls) == 1 and calls[0]["run_id"] == "r"
    b = studio_queue.add({"family": "minimax"}, {"state": {"seed": 2}, "extra": {}},
                         "B", context={**context, "segment_index": "1"})
    studio_queue.job_ended(b["id"], True, ["/out/b.mp4"])
    assert len(calls) == 2
    c = studio_queue.add({"family": "minimax"}, {"state": {"seed": 3}, "extra": {}}, "C")
    studio_queue.job_ended(c["id"], True, ["/out/c.mp4"])
    assert len(calls) == 2


def test_failed_pairwise_retry_replaces_segment_in_original_attempt(q):
    a = studio_queue.add({"family": "minimax"}, {"state": {"seed": 1}, "extra": {}},
                         "A to B", context={"project_id": "p", "run_id": "r",
                         "strategy": "pairwise", "segment": "A to B",
                         "segment_index": "0", "segment_count": "2"})
    studio_queue.job_ended(a["id"], False, error="out of memory")
    redo = studio_queue.rerun(a["id"])
    assert redo["id"] != a["id"]
    assert redo["context"]["run_id"] == "r"
    assert redo["context"]["segment_index"] == "0"
    assert redo["context"]["retry_of"] == a["id"]
    assert studio_queue.history(item_id=a["id"])["item"]["status"] == "failed"


def test_history_rerun_has_independent_attempt_and_retains_original(q):
    item = studio_queue.add({"family": "klein"}, {"state": {"seed": 3}, "extra": {}}, "run",
                            context={"project_id": "p", "run_id": "old"})
    studio_queue.job_ended(item["id"], True, ["/out/original.mp4"])
    redo = studio_queue.rerun(item["id"])
    assert redo["context"]["run_id"] != "old"
    assert redo["context"]["retry_of"] == item["id"]
    assert redo["render"] is not item["render"]
    assert studio_queue.history(item_id=item["id"])["item"]["paths"] == ["/out/original.mp4"]
