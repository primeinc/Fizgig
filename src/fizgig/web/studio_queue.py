"""Studio's own queue: renders lined up to run one after another on Studio's GPU worker, separate from the training
queue (web/queue.py).

A job is everything Studio needs for one render, taken when it was queued: the model load (model, LoRAs, preview
settings) and the render (sliders, prompt, seed, size, a clip's settings). Editing Studio afterwards doesn't change
it. Each finished job is saved into the Studio outputs folder, whatever Save every render says (the panes show only
the newest render). A job naming another model or LoRA loads it first.

When it waits or pauses:
- Paused explicitly by the user, by a training run starting, or by a restart; nothing resumes it but Resume (the
  page asks when you come back to Studio). The job rendering when it pauses finishes.
- Waits (not paused) while a training run, caption job or the Profiler has the GPU, and while a render you asked
  for on the page (or LoRA Royale's) is going.
- A job that fails is marked failed, and the next one runs.

server.py calls configure() with the load it does for Studio's Start and the GPU check; studio.py reports the end of
each job's render through on_job_end.
"""
import copy
import hashlib
import json
import os
import threading
import time
import uuid

from fizgig.user_data import user_file
from fizgig.web import studio

QUEUE_FILE = user_file("studio_queue.json")
HISTORY_FILE = user_file("studio_runs.json")  # completed requests survive queue eviction / Clear
DONE_KEEP = 30                                 # finished / failed jobs kept in the list

_lock = threading.Lock()
_q = {"items": [], "paused": False, "reason": "", "waiting": "", "job": "", "loaded": False}
_hooks = {"load": None, "busy": None}
_wake = threading.Event()
_thread = []


def _history_records():
    """Read the separate, durable render history. Do not erase an unreadable file."""
    try:
        with open(HISTORY_FILE, encoding="utf-8") as f:
            rows = json.load(f)
    except FileNotFoundError:
        return []
    if not isinstance(rows, list) or any(not isinstance(r, dict) or not r.get("id") for r in rows):
        raise ValueError("Invalid Studio render history; existing file was preserved.")
    return rows


def _archive_finished(item):
    """Called under _lock *before* evicting a completed queue entry."""
    rows = _history_records()
    entry = copy.deepcopy(item)
    rows = [r for r in rows if r.get("id") != item["id"]]
    rows.append(entry)
    tmp = HISTORY_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(rows, f, default=str)
    os.replace(tmp, HISTORY_FILE)


def history(limit=100, offset=0, project_id="", item_id=""):
    """Recent render records independent of the 30-entry live scheduler window.

    The compact list omits full GPU requests; an exact job id returns the stored
    immutable submission for inspect/rerun. The existing queue remains authoritative
    for waiting, loading, swapping and rendering state.
    """
    limit = max(1, min(200, int(limit)))
    offset = max(0, int(offset))
    with _lock:
        try:
            archived, error = _history_records(), ""
        except (OSError, ValueError) as exc:
            archived, error = [], str(exc)
        records = {r["id"]: r for r in archived}
        records.update({r["id"]: r for r in _q["items"]})
        if item_id:
            return {"item": copy.deepcopy(records.get(item_id)), "error": error}
        rows = list(records.values())
        if project_id:
            rows = [r for r in rows if (r.get("context") or {}).get("project_id") == project_id]
        rows.sort(key=lambda r: (str(r.get("queued_at") or ""), float(r.get("queued_ts") or 0)), reverse=True)
        fields = ("id", "kind", "source_ids", "label", "status", "model", "lora", "queued_at", "queued_ts",
                  "ended_at", "paths", "error", "metrics", "context")
        return {"items": [{**{k: copy.deepcopy(r.get(k)) for k in fields},
                           "seed": (r.get("render") or {}).get("state", {}).get("seed"),
                           "steps": (r.get("render") or {}).get("extra", {}).get("video", {}).get("steps"),
                           "has_snapshot": isinstance(r.get("snapshot"), dict)}
                          for r in rows[offset:offset + limit]],
                "total": len(rows), "error": error}


def run_records(project_id, run_id):
    """All jobs for one Sequence attempt, without the short queue-page limit."""
    with _lock:
        archived = _history_records()
        records = {r["id"]: r for r in archived}
        records.update({r["id"]: r for r in _q["items"]})
        return [copy.deepcopy(r) for r in records.values()
                if (r.get("context") or {}).get("project_id") == project_id and
                (r.get("context") or {}).get("run_id") == run_id]


def record_export(record):
    """Index a verified Studio export without running it through GPU scheduling.

    A lost archive write refuses the operation and leaves the verified file
    itself untouched; the caller must surface the recovered path.
    """
    if not isinstance(record, dict) or record.get("kind") != "assembly" or not record.get("id"):
        raise ValueError("Not a Studio assembly artifact.")
    if record.get("status") not in ("done", "failed"):
        raise ValueError("Assembly must be complete before history indexing.")
    with _lock:
        _archive_finished(record)
    return copy.deepcopy(record)


def _saved_media_record(path, source="Studio save", model="", lora="", which="", setup=None):
    """An existing file, with provenance no stronger than what was actually recorded."""
    safe = studio.output_file(path)
    if not safe:
        raise ValueError("Saved media must be an existing file inside the Studio outputs folder.")
    stat = os.stat(safe)
    when = stat.st_mtime
    record = {"id": "saved-" + hashlib.sha256(safe.encode("utf-8")).hexdigest()[:24],
              "kind": "studio_saved", "label": os.path.basename(safe),
              "status": "done", "model": model, "lora": lora, "paths": [safe],
              "queued_ts": when, "queued_at": time.strftime("%Y-%m-%d %H:%M", time.localtime(when)),
              "ended_at": time.strftime("%Y-%m-%d %H:%M", time.localtime(when)),
              "context": {"source": source, "variant": which}}
    if isinstance(setup, dict):
        encoded = json.dumps(setup, default=str, ensure_ascii=False)
        if len(encoded.encode("utf-8")) <= 256_000:
            record["setup"] = copy.deepcopy(setup)
    return record


def record_saved_output(path, which, model="", lora="", setup=None):
    """Index a file saved directly from Studio, not through the render queue."""
    record = _saved_media_record(path, model=model, lora=lora, which=which, setup=setup)
    with _lock:
        _archive_finished(record)
    return record


def discover_outputs(limit=5000):
    """Non-destructively index older Studio images, videos and songs already on disk.

    Only immediate children of the configured outputs subfolders are examined;
    symlinks and unrelated files are never imported.
    """
    root = studio.outputs_dir()
    found, candidates = 0, []
    for folder, extensions in (("images", (".png", ".jpg", ".jpeg", ".webp", ".avif")),
                               ("videos", (".mp4",)),
                               ("songs", (".wav", ".mp3", ".m4a", ".ogg"))):
        try:
            with os.scandir(os.path.join(root, folder)) as entries:
                for item in entries:
                    if not item.is_file(follow_symlinks=False) or not item.name.lower().endswith(extensions):
                        continue
                    found += 1
                    if len(candidates) < limit:
                        candidates.append(item.path)
        except FileNotFoundError:
            continue
    with _lock:
        archived = _history_records()  # Refuse to overwrite a damaged archive.
        known = {os.path.realpath(p) for record in archived + _q["items"]
                 for p in (record.get("paths") or []) if isinstance(p, str)}
        new = [_saved_media_record(p, source="Discovered existing file") for p in candidates
               if os.path.realpath(p) not in known]
        if new:
            rows = archived + new
            tmp = HISTORY_FILE + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(rows, f, default=str)
            os.replace(tmp, HISTORY_FILE)
    return {"ok": True, "found": found, "imported": len(new),
            "already_indexed": len(candidates) - len(new), "truncated": found > limit}


def rerun(item_id):
    """Rerun a completed/failed immutable queue request as a new job; never overwrite outputs."""
    with _lock:
        records = {r["id"]: r for r in _history_records()}
        records.update({r["id"]: r for r in _q["items"]})
        src = records.get(item_id)
        if not src or src.get("status") not in ("done", "failed", "removed"):
            raise ValueError("Choose a finished, failed or removed Studio render to rerun.")
        if not isinstance(src.get("load"), dict) or not isinstance(src.get("render"), dict):
            raise ValueError("That historical render has no reusable native request.")
        load, render = copy.deepcopy(src["load"]), copy.deepcopy(src["render"])
        label, lora, model = src.get("label"), src.get("lora"), src.get("model")
        context = dict(src.get("context") or {})
        context["retry_of"] = item_id
        # A failed pairwise segment is a replacement inside its original
        # reconstruction attempt; completed rerenders are new attempts.
        repairing_segment = (src["status"] in ("failed", "removed") and
                             context.get("strategy") == "pairwise" and
                             context.get("segment_index") is not None and
                             context.get("segment_count") is not None)
        if not repairing_segment:
            context["run_id"] = uuid.uuid4().hex[:12]
    return add(load, render, label, lora, model, context, copy.deepcopy(src.get("snapshot")))


def _save(strict=False):
    """Persist the real execution queue, never claim successful admission if disk refused."""
    tmp = QUEUE_FILE + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(_q["items"], f, default=str)
        os.replace(tmp, QUEUE_FILE)
    except OSError as exc:
        _q["persistence_error"] = str(exc)
        if strict:
            raise ValueError("Could not persist Studio queue: " + str(exc)) from exc
        return False
    _q["persistence_error"] = ""
    return True


def configure(load, busy):
    """load(body): Studio's load as the Start button does it; busy() -> "" or why the GPU isn't free (training...)."""
    _hooks.update(load=load, busy=busy)
    studio.on_job_end = job_ended
    with _lock:
        if not _q["loaded"]:
            _q["loaded"] = True
            try:
                with open(QUEUE_FILE, encoding="utf-8") as f:
                    items = [i for i in json.load(f) if isinstance(i, dict) and i.get("id")]
            except (OSError, ValueError):
                items = []
            for i in items:                      # a job cut off by the restart runs again
                if i.get("status") in ("loading", "swapping", "rendering"):
                    i["status"] = "waiting"
            _q["items"] = items
            # Backfill the surviving entries of older installations once. This
            # cannot recover outputs already evicted before this upgrade.
            for i in items:
                if i.get("status") in ("done", "failed"):
                    try:
                        _archive_finished(i)
                    except (OSError, ValueError) as exc:
                        _q["history_error"] = str(exc)
            if any(i.get("status") == "waiting" for i in items):
                _q.update(paused=True, reason="Fizgig restarted.")
    if not _thread:
        t = threading.Thread(target=_runner, daemon=True)
        _thread.append(t)
        t.start()


def _waiting():
    return [i for i in _q["items"] if i.get("status") == "waiting"]


def _public_item(i):
    fields = ("id", "label", "status", "paths", "error", "queued_at", "lora",
              "model", "metrics", "context", "queued_ts")
    out = {k: i.get(k) for k in fields}
    # Source thumbnails for the next queued GPU job, never a fabricated output preview.
    if i.get("status") == "waiting":
        guides = ((i.get("render") or {}).get("extra") or {}).get("keyframes") or []
        out["preview"] = [{"path": v["path"], "slot": str(v.get("slot") or "")[:30]}
                          for v in guides if isinstance(v, dict) and
                          isinstance(v.get("path"), str) and len(v["path"]) <= 4096][:2]
    return out


def status():
    with _lock:
        return {"items": [_public_item(i) for i in _q["items"]],
                "paused": _q["paused"], "reason": _q["reason"], "waiting": _q["waiting"],
                "left": len(_waiting()), "job": _q["job"], "history_error": _q.get("history_error", ""),
                "persistence_error": _q.get("persistence_error", "")}


def add(load, render, label, lora="", model="", context=None, snapshot=None):
    if not isinstance(load, dict) or not isinstance(render, dict) or not isinstance(render.get("state"), dict):
        raise ValueError("Not a Studio render.")
    if context is not None and not isinstance(context, dict):
        raise ValueError("Invalid render history context.")
    allowed = ("project_id", "project_name", "run_id", "strategy", "segment",
               "segment_index", "segment_count", "retry_of", "auto_assemble", "assembly_audio")
    context = {k: str((context or {}).get(k) or "")[:200] for k in allowed if (context or {}).get(k)}
    if snapshot is not None:
        if not isinstance(snapshot, dict) or snapshot.get("version") != 1 or (
                not context.get("project_id") or snapshot.get("id") != context["project_id"]):
            raise ValueError("Sequence project snapshot does not match its run.")
        try:
            encoded = json.dumps(snapshot, ensure_ascii=False, allow_nan=False)
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError("Invalid Sequence project snapshot JSON.") from exc
        if len(encoded.encode("utf-8")) > 512_000:
            raise ValueError("Sequence project snapshot exceeds 512 KB; export or simplify it.")
    item = {"id": uuid.uuid4().hex[:10], "load": load, "render": render, "label": str(label or "")[:200],
            "lora": str(lora or ""), "model": str(model or ""), "status": "waiting", "paths": [], "error": "",
            "queued_at": time.strftime("%Y-%m-%d %H:%M"), "queued_ts": time.time(), "context": context}
    if snapshot is not None:
        # One immutable editor snapshot per submitted attempt, not per media artifact.
        item["snapshot"] = copy.deepcopy(snapshot)
    with _lock:
        _q["items"].append(item)
        try:
            _save(strict=True)
        except ValueError:
            _q["items"].remove(item)
            raise
    _wake.set()
    return item


def remove(item_id):
    """Takes a job off the list (a waiting one, or a finished one's line). The job rendering now can't be removed:
    Cancel stops it."""
    with _lock:
        it = next((i for i in _q["items"] if i["id"] == item_id), None)
        if it is None:
            return
        if it.get("status") in ("loading", "swapping", "rendering"):
            raise ValueError("That job is rendering now: Cancel stops it.")
        # A removed waiting render is still a submitted request. Record the cancellation
        # before removing its queue entry. Completed requests may require a retry of
        # their previously failed archival write.
        record = dict(it, status="removed") if it.get("status") == "waiting" else it
        try:
            _archive_finished(record)
            _q["history_error"] = ""
        except (OSError, ValueError) as exc:
            _q["history_error"] = str(exc)
            raise ValueError("Could not preserve the job history: "+str(exc)) from exc
        before = _q["items"]
        _q["items"] = [i for i in before if i["id"] != item_id]
        try:
            _save(strict=True)
        except ValueError:
            _q["items"] = before
            raise


def clear_done():
    with _lock:
        finished = [i for i in _q["items"] if i.get("status") in ("done", "failed")]
        try:
            for item in finished:
                _archive_finished(item)
            _q["history_error"] = ""
        except (OSError, ValueError) as exc:
            _q["history_error"] = str(exc)
            raise ValueError("Could not preserve the job history: "+str(exc)) from exc
        before = _q["items"]
        _q["items"] = [i for i in before if i.get("status") not in ("done", "failed")]
        try:
            _save(strict=True)
        except ValueError:
            _q["items"] = before
            raise


def move(item_id, delta):
    """A waiting job earlier (-1) or later (+1) among the waiting ones."""
    with _lock:
        w = _waiting()
        ids = [i["id"] for i in w]
        if item_id not in ids:
            return
        a = ids.index(item_id)
        b = a + (1 if delta > 0 else -1)
        if not 0 <= b < len(w):
            return
        items = _q["items"]
        ia, ib = items.index(w[a]), items.index(w[b])
        items[ia], items[ib] = items[ib], items[ia]
        try:
            _save(strict=True)
        except ValueError:
            items[ia], items[ib] = items[ib], items[ia]
            raise


def pause(reason):
    """Paused (only when jobs are waiting): the job rendering now finishes, nothing else starts until Resume."""
    with _lock:
        if _waiting() and not _q["paused"]:
            _q.update(paused=True, reason=str(reason or ""), waiting="")
            return True
    return False


def resume():
    with _lock:
        _q.update(paused=False, reason="")
    _wake.set()


def running():
    """The id of the job loading or rendering now ("" for none)."""
    with _lock:
        return _q["job"]


def job_ended(job_id, ok, paths=None, error="", metrics=None):
    """studio.py: a job's render finished (its saved files), failed or was cancelled."""
    with _lock:
        it = next((i for i in _q["items"] if i["id"] == job_id), None)
        if it is not None:
            it.update(status="done" if ok else "failed", paths=list(paths or []), error=str(error or ""),
                      ended_at=time.strftime("%Y-%m-%d %H:%M"))
            if ok and isinstance(metrics, dict):
                it["metrics"] = dict(metrics)
        if _q["job"] == job_id:
            _q["job"] = ""
        done = [i for i in _q["items"] if i.get("status") in ("done", "failed")]
        archive_ok = True
        try:
            if it is not None:
                _archive_finished(it)
            # An earlier archive may have failed; never evict such a record just
            # because archiving this newer job succeeded.
            if len(done) > DONE_KEEP:
                for old in done[:len(done) - DONE_KEEP]:
                    _archive_finished(old)
            _q["history_error"] = ""
        except (OSError, ValueError) as exc:
            archive_ok = False
            _q["history_error"] = str(exc)
        if archive_ok and len(done) > DONE_KEEP:
            drop = {i["id"] for i in done[:len(done) - DONE_KEEP]}
            _q["items"] = [i for i in _q["items"] if i["id"] not in drop]
        _save()
    _wake.set()
    if ok and archive_ok and it is not None and (it.get("context") or {}).get("auto_assemble") == "1":
        # CPU assembly is triggered after the native render and after releasing
        # the queue lock; it neither consumes the GPU scheduler nor blocks it.
        try:
            from fizgig.web import studio_assembly
            studio_assembly.auto_start(dict(it["context"]))
        except (OSError, ValueError) as exc:
            with _lock:
                _q["history_error"] = "Automatic assembly could not start: " + str(exc)


def _fail(it, why):
    with _lock:
        it.update(status="failed", error=why)
        try:
            _archive_finished(it)
            _q["history_error"] = ""
        except (OSError, ValueError) as exc:
            _q["history_error"] = str(exc)
        if _q["job"] == it["id"]:
            _q["job"] = ""
        _save()


def _runner():
    while True:
        _wake.wait(1.0)
        _wake.clear()
        try:
            _tick()
        except Exception as e:                   # the queue never dies with one bad job
            print(f"[studio queue] {e}", flush=True)


def _say(why):
    with _lock:
        _q["waiting"] = why


def _tick():
    with _lock:
        if _q["job"]:
            it = next((i for i in _q["items"] if i["id"] == _q["job"]), None)
        else:
            it = None
            if not _q["paused"]:
                w = _waiting()
                it = w[0] if w else None
            if it is None:
                _q["waiting"] = ""
                return
    if it is None:                               # the job went (removed): free again
        with _lock:
            _q["job"] = ""
        return
    st = studio.status()
    if it.get("status") == "loading":            # a job's load: wait for the model, then render
        if st["state"] == "loading":
            return
        if st["state"] != "ready":
            _fail(it, st.get("error") or "The model didn't load.")
            return
        _render(it)
        return
    if it.get("status") == "swapping":           # its primary going on the loaded model: wait for the answer
        if st["state"] != "ready":
            _fail(it, st.get("error") or "The model went while its LoRA was loading.")
        elif st.get("primary_seq", 0) > it.get("swap_seq", 0):
            if (st.get("primary") or "") == (it["load"].get("primary") or ""):
                _render(it)
            else:
                _fail(it, st.get("error") or "The LoRA didn't load.")
        return
    if it.get("status") == "rendering":
        if not studio.generating() and studio.current_job() != it["id"]:     # the worker stopped under it
            _fail(it, st.get("error") or "The render didn't finish.")
        return
    why = _hooks["busy"]() if _hooks["busy"] else ""
    if why:
        _say(why)
        return
    if studio.generating():
        _say("Waiting for the render going now to finish.")
        return
    _say("")
    key = json.dumps(it["load"], sort_keys=True)
    with _lock:
        _q["job"] = it["id"]
    if st["state"] == "ready" and studio.load_key() == key:
        _render(it)
        return
    if st["state"] == "ready" and _swaps(studio.load_key(), it["load"]):   # only the primary differs: swap it (#394)
        try:
            studio.primary(it["load"].get("primary") or "", page=False)
            with _lock:
                it["status"], it["swap_seq"] = "swapping", st.get("primary_seq", 0)
            return
        except Exception as e:
            _fail(it, f"Couldn't load: {e}")
            return
    try:
        _hooks["load"](it["load"])
        studio.set_load_key(key)
        with _lock:
            it["status"] = "loading"
    except Exception as e:
        _fail(it, f"Couldn't load: {e}")


def _swaps(loaded, load):
    """What's loaded (its settings as JSON) differs from this job's load only by the primary LoRA, on a model whose
    primary swaps in place (not a video model, not Frankenstein mode): no reload, the LoRA goes on the model."""
    if not loaded:
        return False
    a, b = json.loads(loaded), dict(load)
    if a.get("frankenstein") or b.get("frankenstein") or a.get("family") != b.get("family"):
        return False
    from fizgig.families.registry import get
    desc = get(b.get("family") or "")
    if desc is None or getattr(desc, "video_workbench", False):
        return False
    a.pop("primary", None)
    b.pop("primary", None)
    return a == b


def _render(it):
    r = it["render"]
    started = studio.render_job(r.get("state") or {}, r.get("extra") or {}, it["id"])
    if not started:                              # something else took the worker meanwhile: next time round
        with _lock:
            it["status"] = "waiting"
            _q["job"] = ""
        return
    with _lock:
        it["status"] = "rendering"
        _save()
