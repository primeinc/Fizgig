"""Optional pairwise MP4 assembly using Fizgig's existing FFmpeg executable.

One active file-export operation per server; never participates in GPU scheduling.
Source jobs and output paths are verified against the persistent Studio history.
Input media is never deleted. The process reports measured output frames and
wall time, not a guessed percentage. A verified result is indexed as an artifact.
"""
import copy
import os
import subprocess
import tempfile
import threading
import time
import uuid

from fizgig.web import studio, studio_queue

_lock = threading.Lock()
_tasks = {}
_pending_auto = []  # CPU postprocessing, not another GPU scheduling lane


def _snapshot(task):
    return {k: copy.deepcopy(v) for k, v in task.items() if k not in ("paths",)}


def active():
    """The real FFmpeg task currently running, if any, for UI status readers."""
    with _lock:
        task = next((t for t in _tasks.values() if t.get("status") in ("queued", "running")), None)
        return {"task": _snapshot(task) if task else None}


def status(task_id):
    with _lock:
        task = _tasks.get(str(task_id))
        if task:
            return {"task": _snapshot(task)}
    # A finished job survives restart in the ordinary Studio output history.
    record = studio_queue.history(item_id=str(task_id))
    item = record.get("item")
    if item and item.get("kind") == "assembly":
        return {"task": {"id": item["id"], "status": item["status"],
                         "error": item.get("error", ""), "output": (item.get("paths") or [""])[0],
                         "source_ids": item.get("source_ids") or [],
                         "context": item.get("context") or {}, "progress_frames": None}}
    return {"task": None, "error": record.get("error") or "Unknown assembly job."}


def _choose_path(record, variant):
    choices = [str(p) for p in (record.get("paths") or [])
               if isinstance(p, str) and p.lower().endswith(".mp4")]
    wanted = [p for p in choices if ("_" + variant + "_") in os.path.basename(p).lower()
              or os.path.basename(p).lower().startswith(variant + "_")]
    if len(wanted) == 1:
        chosen = wanted[0]
    elif len(choices) == 1 and not any("_" + x + "_" in os.path.basename(choices[0]).lower()
                                       for x in ("tweaked", "original")):
        chosen = choices[0]  # an older media path without a variant name
    else:
        raise ValueError("Requested " + variant + " output is not uniquely available for " + record["id"])
    checked = studio.output_file(chosen)
    if not checked:
        raise ValueError("Saved Studio clip is missing or outside the configured Studio outputs folder.")
    return checked


def _inputs(ids, variant):
    if not isinstance(ids, list) or not 2 <= len(ids) <= 50 or len(set(map(str, ids))) != len(ids):
        raise ValueError("Select 2 to 50 distinct pairwise segment jobs in chronological order.")
    if variant not in ("tweaked", "original"):
        raise ValueError("Choose original or tweaked saved media.")
    rows, paths = [], []
    for key in ids:
        if not isinstance(key, str) or not 1 <= len(key) <= 60:
            raise ValueError("Invalid Studio job id.")
        result = studio_queue.history(item_id=key)
        if result.get("error"):
            raise ValueError("History unavailable: " + result["error"])
        record = result.get("item")
        if not record or record.get("status") != "done":
            raise ValueError("Every segment must finish successfully before assembly.")
        context = record.get("context") or {}
        if context.get("strategy") != "pairwise" or not context.get("run_id") or not context.get("project_id"):
            raise ValueError("Only segments from one recorded pairwise Sequence attempt can be assembled.")
        rows.append(record)
        paths.append(_choose_path(record, variant))
    expected = {(r["context"]["project_id"], r["context"]["run_id"]) for r in rows}
    if len(expected) != 1:
        raise ValueError("Select only one Sequence project and rendering attempt.")
    # New submissions explicitly identify all required segments, so a subset
    # must not masquerade as a complete reconstructed sequence.
    numbered = [r for r in rows if "segment_index" in (r.get("context") or {})]
    if numbered:
        if len(numbered) != len(rows):
            raise ValueError("Cannot mix numbered and legacy pairwise segments.")
        try:
            totals = {int(r["context"]["segment_count"]) for r in rows}
            indices = [int(r["context"]["segment_index"]) for r in rows]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Invalid pairwise segment index/count.") from exc
        if len(totals) != 1 or not 2 <= next(iter(totals)) <= 50 or (
                len(rows) != next(iter(totals)) or set(indices) != set(range(len(rows)))):
            raise ValueError("A complete, one-per-transition set of pairwise clips is required.")
        if indices != sorted(indices):
            raise ValueError("Select pairwise segments in chronological index order.")
    elif rows != sorted(rows, key=lambda r: float(r.get("queued_ts") or 0)):
        raise ValueError("Select legacy pairwise segments in chronological submission order.")
    if len(set(paths)) != len(paths):
        raise ValueError("Assembly contains a repeated saved media file.")
    return rows, paths


def _command(ffmpeg, paths, target, audio):
    if audio not in ("keep", "silent"):
        raise ValueError("Choose keep audio or explicitly silent output.")
    n = len(paths)
    setup = []
    for i in range(n):
        setup.append(f"[{i}:v:0]setpts=PTS-STARTPTS[v{i}]")
        if audio == "keep":
            setup.append(f"[{i}:a:0]asetpts=PTS-STARTPTS[a{i}]")
    stages = "".join(f"[v{i}]" + (f"[a{i}]" if audio == "keep" else "") for i in range(n))
    setup.append(stages + f"concat=n={n}:v=1:a=" + ("1[v][a]" if audio == "keep" else "0[v]"))
    return [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-nostats",
            *[arg for path in paths for arg in ("-i", path)],
            "-filter_complex", ";".join(setup), "-map", "[v]",
            *(["-map", "[a]"] if audio == "keep" else ["-an"]),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
            "-pix_fmt", "yuv420p",
            *(["-c:a", "aac", "-b:a", "192k"] if audio == "keep" else []),
            "-movflags", "+faststart", "-progress", "pipe:1", target]


def _update(task_id, **fields):
    with _lock:
        task = _tasks.get(task_id)
        if task:
            task.update(fields)


def _worker(task_id, records, paths, destination, variant, audio):
    tmp = destination[:-4] + "." + task_id + ".tmp.mp4"
    done = False
    error = ""
    try:
        from fizgig.minimax.common import _find_ffmpeg
        ffmpeg = _find_ffmpeg()
        if not ffmpeg:
            raise RuntimeError("FFmpeg is not installed. Configure the existing Fizgig FFmpeg dependency.")
        with tempfile.TemporaryDirectory(prefix="fizgig-assembly-") as folder:
            log = os.path.join(folder, "ffmpeg-stderr.log")
            _update(task_id, stage="Encoding", started_at=time.time())
            with open(log, "wb") as err:
                proc = subprocess.Popen(_command(ffmpeg, paths, tmp, audio), stdout=subprocess.PIPE,
                                        stderr=err, text=True, encoding="utf-8", errors="replace",
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                with proc.stdout:
                    for line in proc.stdout:
                        name, sep, value = line.strip().partition("=")
                        if not sep:
                            continue
                        if name == "frame":
                            try:
                                _update(task_id, progress_frames=max(0, int(value)))
                            except ValueError:
                                pass
                        elif name in ("out_time_us", "out_time_ms"):
                            try:
                                _update(task_id, progress_seconds=max(0.0, int(value)/1000000))
                            except ValueError:
                                pass
                        elif name == "speed":
                            _update(task_id, speed=value)
                code = proc.wait()
            if code:
                with open(log, "rb") as err:
                    message = err.read()[-2000:].decode("utf-8", "replace")
                raise RuntimeError("FFmpeg assembly failed. Check clips have compatible dimensions and "
                                   "all have audio when Keep audio is selected. " + message)
            if not os.path.isfile(tmp) or os.path.getsize(tmp) < 1024:
                raise RuntimeError("FFmpeg did not produce a playable file.")
            _update(task_id, stage="Verifying output")
            check = subprocess.run([ffmpeg, "-hide_banner", "-v", "error", "-i", tmp,
                                    "-f", "null", "-"], capture_output=True, timeout=900,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if check.returncode:
                raise RuntimeError("The assembled video failed decode verification: " +
                                   (check.stderr or b"").decode("utf-8", "replace")[-1000:])
            os.replace(tmp, destination)
            done = True
        _update(task_id, status="done", stage="Saved and verified", output=destination,
                finished_at=time.time())
    except Exception as exc:
        error = str(exc)
        _update(task_id, status="failed", stage="Failed", error=error, finished_at=time.time())
    finally:
        if os.path.isfile(tmp):
            try:
                os.remove(tmp)  # this operation's incomplete temp, never source clips
            except OSError:
                pass
        task = status(task_id)["task"]
        archive = {"id": task_id, "kind": "assembly", "label": "Assembled pairwise " + variant,
                   "status": "done" if done else "failed",
                   "paths": [destination] if done else [], "error": error,
                   "source_ids": [r["id"] for r in records],
                   "context": dict(records[0].get("context") or {}),
                   "queued_ts": task["created_at"], "queued_at": time.strftime("%Y-%m-%d %H:%M"),
                   "ended_at": time.strftime("%Y-%m-%d %H:%M")}
        try:
            studio_queue.record_export(archive)
        except (OSError, ValueError) as exc:
            _update(task_id, history_error="Assembly output retained but could not be indexed: " + str(exc))
            # Never mark a missing historical index as fully durable.
            _update(task_id, status="failed", error="Artifact saved" if done else error)
        # A waiting postprocess may now start without contending for FFmpeg.
        _drain_auto()


def _drain_auto():
    with _lock:
        waiting = _pending_auto.pop(0) if _pending_auto else None
    if waiting:
        try:
            auto_start(waiting)
        except (OSError, ValueError) as exc:
            print("[studio assembly] deferred automatic assembly:", exc, flush=True)


def auto_start(context):
    """Optionally assemble only after every indexed segment of this run succeeded."""
    if context.get("auto_assemble") != "1" or context.get("strategy") != "pairwise":
        return None
    project_id, run_id = context.get("project_id"), context.get("run_id")
    if not project_id or not run_id:
        raise ValueError("Automatic assembly requires a recorded Sequence attempt.")
    rows = studio_queue.run_records(project_id, run_id)
    if any(r.get("kind") == "assembly" for r in rows):
        return None  # A completed or failed assembly requires an explicit user retry.
    sources = [r for r in rows if r.get("kind") != "assembly" and
               (r.get("context") or {}).get("strategy") == "pairwise"]
    try:
        counts = {int((r.get("context") or {})["segment_count"]) for r in sources}
        count = next(iter(counts))
    except (KeyError, ValueError, StopIteration, TypeError):
        return None
    if len(counts) != 1 or count < 2 or count > 50:
        return None
    winners = {}
    for r in sorted(sources, key=lambda row: float(row.get("queued_ts") or 0), reverse=True):
        if r.get("status") == "done":
            index = int((r.get("context") or {}).get("segment_index") or -1)
            if 0 <= index < count and index not in winners:
                winners[index] = r
    if len(winners) != count:
        return None
    with _lock:
        if any(t.get("status") in ("queued", "running") for t in _tasks.values()):
            # A different CPU assembly owns FFmpeg. Preserve this run's intent
            # and dispatch it when that task finishes, never start two encoders.
            key = (project_id, run_id)
            if not any((w.get("project_id"), w.get("run_id")) == key for w in _pending_auto):
                _pending_auto.append(dict(context))
            return {"pending": True}
    ids = [winners[i]["id"] for i in range(count)]
    audio = context.get("assembly_audio") or "silent"
    try:
        return start(ids, variant="tweaked", audio=audio)
    except ValueError as exc:
        if "already running" in str(exc):
            with _lock:
                _pending_auto.append(dict(context))
            return {"pending": True}
        # Make a terminal auto-start failure discoverable in the same run ledger.
        studio_queue.record_export({
            "id": "auto-" + uuid.uuid4().hex[:12], "kind": "assembly",
            "status": "failed", "label": "Automatic pairwise assembly",
            "paths": [], "error": str(exc), "source_ids": ids,
            "context": dict(context), "queued_ts": time.time(),
            "queued_at": time.strftime("%Y-%m-%d %H:%M"),
            "ended_at": time.strftime("%Y-%m-%d %H:%M")})
        return {"error": str(exc)}


def start(ids, variant="tweaked", audio="keep"):
    rows, paths = _inputs(ids, variant)
    if audio not in ("keep", "silent"):
        raise ValueError("Audio must be kept or explicitly dropped.")
    with _lock:
        if any(t.get("status") in ("queued", "running") for t in _tasks.values()):
            raise ValueError("An assembly is already running; use its existing status.")
        item_id = uuid.uuid4().hex[:12]
        context = rows[0].get("context") or {}
        destination = studio.output_path(studio.outputs_dir(), "video", "Sequence",
                                         context.get("project_name") or context["project_id"],
                                         "assembled", None, ".mp4")
        _tasks[item_id] = {"id": item_id, "status": "running", "stage": "Starting FFmpeg",
                           "context": dict(context), "variant": variant, "audio": audio,
                           "source_ids": list(ids), "output": "", "error": "",
                           "progress_frames": 0, "progress_seconds": 0.0,
                           "created_at": time.time()}
    thread = threading.Thread(target=_worker,
                              args=(item_id, rows, paths, destination, variant, audio), daemon=True)
    try:
        thread.start()
    except RuntimeError as exc:
        _update(item_id, status="failed", stage="Failed", error=str(exc))
        raise
    return {"task": status(item_id)["task"]}
