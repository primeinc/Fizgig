"""Real browser smoke: shipped page, native HTTP upload, caption result and queue.

The only inference double is the caption worker's model output. No GPU worker
is launched. Synthetic video bytes are not presented as inference results.
Run explicitly: python checks/sequence_studio_browser.py
"""
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import threading
import time
from http.server import ThreadingHTTPServer
from unittest.mock import patch

from PIL import Image
from playwright.sync_api import sync_playwright, expect

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def run(root):
    os.environ["FIZGIG_USER_DATA"] = str(root / "user")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from fizgig.web import server, captions, studio_queue, studio_assembly
    from fizgig.scripts.studio_worker import _write_clip
    from fizgig.sequence import result_path, write_result

    uploads = root / "uploads"
    outputs = root / "outputs"
    dataset = root / "dataset"
    for directory in (uploads, outputs, dataset):
        directory.mkdir()
    prefs = Path(server.PREFS_FILE)
    prefs.parent.mkdir(exist_ok=True, parents=True)
    # The positive Vimoo browser case explicitly configures its optional image encoder.
    # This fixture proves layout/queue wiring, not loaded model weights or inference.
    siglip = root / "fixture-vimoo-siglip.safetensors"
    siglip.touch()
    prefs.write_text(json.dumps({
        "welcome_v8_hidden": "1", "sysmem_tip_hidden": "1",
        "update_check": "0", "input_dataset_dir": str(dataset),
        "studio_outputs_dir": str(outputs), "vimoo_siglip": str(siglip),
    }), encoding="utf-8")
    source = root / "source"
    source.mkdir()
    files = []
    for i in range(4):
        p = source / f"anchor{i}.png"
        Image.new("RGB", (80, 96), (i * 50, 20, 100)).save(p)
        files.append(p)
    ref = source / "reference.png"
    Image.new("RGB", (80, 96), (50, 120, 30)).save(ref)
    originals = {p: p.read_bytes() for p in files + [ref]}
    weights = root / "fake-qwen.safetensors"
    weights.touch()
    calls = []

    def caption_worker(prefs, model_path, folder, model, label, instruction,
                       max_tokens, trigger, overwrite, clips, **kwargs):
        paths = [Path(p) for p in kwargs["only"]]
        assert model == captions.QWEN_KEY
        assert model_path == str(weights)
        assert all(p.is_file() and p.parent == uploads for p in paths)
        calls.append((paths, instruction))
        if '"capture_time"' in instruction:
            i = int(re.search(r"anchor(\d+)", paths[0].name).group(1))
            time = f"2024-02-29T10:{i:02d}:00"
            text = json.dumps({"caption": f"Observed keystone {i}",
                               "capture_time": time, "timestamp_evidence": time})
        elif instruction.startswith("First two images"):
            text = "Move between the ordered endpoints."
        elif len(paths) == 1:
            text = "Appearance reference."
        else:
            text = "Consistent scene."
        ident = kwargs["sequence_id"]
        write_result(result_path(captions.JOB_DIR, ident),
                     {"id": ident, "status": "done", "text": text})
        return {"id": ident, "files": len(paths)}

    class Handler(server.Handler):
        password = None
        local_only = True

    with patch.object(server, "UPLOAD_FILES", str(uploads)), \
         patch.object(server, "captioner_for", return_value=str(weights)), \
         patch.object(captions, "ai_captions", side_effect=caption_worker):
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{httpd.server_port}"
        try:
            with sync_playwright() as pw:
                executable = next((shutil.which(name) for name in ("google-chrome", "chromium", "chromium-browser")
                                   if shutil.which(name)), None)
                browser = pw.chromium.launch(headless=True, executable_path=executable)
                print(f"Browser: {browser.version} ({executable or 'Playwright managed'})", flush=True)
                page = browser.new_page(viewport={"width": 1500, "height": 1000})
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.on("dialog", lambda dialog: dialog.accept())
                # No remote web resources needed for a local test.
                page.route("**/*", lambda route: route.continue_()
                           if route.request.url.startswith(base + "/") else route.abort())
                page.goto(base, wait_until="domcontentloaded")
                page.wait_for_selector("#bootCover.done", state="attached", timeout=90000)
                tab = page.locator('[data-tab="sequence"]')
                tab.evaluate("(e) => { e.closest('details').open = true; }")
                tab.click()
                expect(page.locator("#tab-sequence")).to_be_visible()
                expect(page.locator("#seqCancel")).to_be_hidden()
                page.locator("#seqFamily").select_option("minimax")
                expect(page.locator("#seqModelNote")).to_contain_text("MiniMax H3", timeout=30000)
                expect(page.locator("#seqOverride")).to_be_disabled()
                expect(page.locator("#seqSettings select").first).to_be_visible(timeout=30000)
                page.locator("#seqAddAnchors").set_input_files([str(p) for p in files])
                expect(page.locator("#seqAnchors .seq-card")).to_have_count(4, timeout=30000)
                expect(page.locator("#seqEditor")).to_be_enabled()
                page.locator("#seqAddRefs").set_input_files(str(ref))
                expect(page.locator("#seqRefs .seq-card")).to_have_count(1)
                expect(page.locator("#seqEditor")).to_be_enabled()
                # A keystone caption disclosure must keep its individual open state
                # even while other keystones update and the page rebuilds its cards.
                captions_first = page.locator("#seqAnchors .seq-card").first.locator("details").first
                captions_first.locator("summary").click()
                expect(captions_first).to_have_attribute("open", "")
                assert not page.locator("#seqAnchors .seq-card").nth(1).locator("details").first.evaluate("(e) => e.open")

                def project():
                    return page.evaluate("JSON.parse(localStorage.getItem('fizgig_sequence_v1'))")

                p = project()
                assert [a["name"] for a in p["anchors"]] == [f.name for f in files]
                assert "frame" not in p["refs"][0]
                for a in p["anchors"] + p["refs"]:
                    assert Path(a["path"]).read_bytes() == originals[source / a["name"]]
                # HTML enumerated draggable attributes must be "true", not an empty boolean attribute.
                assert page.locator("#seqAnchors .seq-card").first.evaluate("(e) => e.draggable")
                assert not page.locator("#seqRefs .seq-card").first.evaluate("(e) => e.draggable")
                timeline = page.locator("#seqTimeline")
                marker = timeline.locator(".seq-marker").nth(1)
                marker.scroll_into_view_if_needed()
                rect, point = timeline.bounding_box(), marker.bounding_box()
                page.mouse.move(point["x"] + point["width"] / 2, point["y"] + point["height"] / 2)
                page.mouse.down()
                page.mouse.move(rect["x"] + rect["width"] * 22 / 123, point["y"] + point["height"] / 2, steps=8)
                page.mouse.up()
                expect(timeline.locator(".seq-marker").nth(1)).to_have_attribute("aria-label", "Anchor 2 frame 22")
                # Move the end marker first, allowing interior frame 57 without clamping.
                for index, value in ((3, 123), (2, 57)):
                    field = page.locator("#seqAnchors .seq-card").nth(index).get_by_label("Frame", exact=True)
                    field.fill(str(value))
                    field.press("Tab")
                assert [a["frame"] for a in project()["anchors"]] == [0, 22, 57, 123]
                page.locator("#seqCaptionAll").click()
                expect(page.locator("#seqStatus")).to_contain_text("Caption batch finished", timeout=30000)
                p = project()
                assert len(calls) == 9, calls  # 4 anchors, 1 ref, 1 global, 3 transitions
                first = page.locator("#seqAnchors .seq-card").first.locator("details").first
                second = page.locator("#seqAnchors .seq-card").nth(1).locator("details").first
                assert first.evaluate("(e) => e.open") and not second.evaluate("(e) => e.open")
                original = first.get_by_label("Caption", exact=True).input_value()
                first.get_by_label("Caption", exact=True).fill(original+" edited")
                assert page.locator("#seqAnchors .seq-card").first.locator("details").first.evaluate("(e) => e.open")
                assert not second.evaluate("(e) => e.open")
                page.locator("#seqAnchors .seq-card").first.get_by_label("Caption", exact=True).fill(original)
                assert project()["anchors"][0]["captionOpen"] is True
                assert page.locator("#seqTaskProgress").evaluate("(e) => e.value===9 && e.max===9 && !e.hidden")
                page.locator("#seqCaptionAll").click()
                expect(page.locator("#seqStatus")).to_contain_text("already complete")
                assert len(calls) == 9  # repeat Analyze all never overwrites manual edits
                assert all(a["caption"] and a["time"] and a["evidence"] for a in p["anchors"])
                assert p["refs"][0]["caption"] == "Appearance reference."
                assert "frame" not in p["refs"][0] and not p["refs"][0]["time"]
                assert p["global"] == "Consistent scene."
                assert len(p["prompts"]) == 3
                transitions = [paths for paths, prompt in calls if prompt.startswith("First two images")]
                assert len(transitions) == 3
                for i, ordered in enumerate(transitions):
                    assert ordered == [Path(p["anchors"][i]["path"]), Path(p["anchors"][i + 1]["path"]),
                                       Path(p["refs"][0]["path"])]
                expect(page.locator("#seqUseTimes")).to_be_enabled()
                # Timestamp suggestions never apply merely because captioning completed.
                assert [a["frame"] for a in p["anchors"]] == [0, 22, 57, 123]
                page.locator("#seqUseTimes").click()
                assert [a["frame"] for a in project()["anchors"]] == [0, 41, 82, 123]
                # Restore the explicit off-grid test positions.
                for index, value in ((1, 22), (2, 57)):
                    field = page.locator("#seqAnchors .seq-card").nth(index).get_by_label("Frame", exact=True)
                    field.fill(str(value))
                    field.press("Tab")
                # Opt in through the real editor controls; native queue and FFmpeg
                # must handle final assembly after the last segment completes.
                page.locator("#seqAssembleFinal").check()
                page.locator("#seqAssemblyAudio").select_option("silent")
                assert project()["assembleFinal"] and project()["assemblyAudio"] == "silent"
                # Use real queue persistence, but no GPU runner/worker. Check the exact payloads.
                page.locator("#seqRender").click()
                expect(page.locator("#seqJobs .seq-card")).to_have_count(3)
                expect(page.locator("#seqEditor")).to_be_enabled()
                page.locator("#seqModeChoices .seq-strategy").filter(has_text="One multi-anchor window").click()
                assert page.locator("#seqModeChoices .seq-strategy.selected").get_attribute("aria-pressed") == "true"
                page.locator("#seqRender").click()
                expect(page.locator("#seqJobs .seq-card")).to_have_count(4)
                expect(page.locator("#seqEditor")).to_be_enabled()
                page.locator("#seqModeChoices .seq-strategy").filter(has_text="One multi-anchor window").click()
                page.locator("#seqCompose").click()
                assert "From 0.000s to 0.917s:" in page.locator("#seqOverride").input_value()
                page.locator("#seqModeChoices .seq-strategy").filter(has_text="Multi-anchor continuation").click()
                assert "0.917s:" in page.locator("#seqOverride").input_value()
                assert "From 0.000s" not in page.locator("#seqOverride").input_value()
                page.locator("#seqRender").click()
                expect(page.locator("#seqJobs .seq-card")).to_have_count(5)
                expect(page.locator("#seqEditor")).to_be_enabled()
                with studio_queue._lock:
                    items = list(studio_queue._q["items"])
                assert len(items) == 5
                for item, pair in zip(items[:3], ((0, 1), (1, 2), (2, 3))):
                    assert item["context"]["auto_assemble"] == "1"
                    assert item["context"]["assembly_audio"] == "silent"
                    x = item["render"]["extra"]
                    assert [k["path"] for k in x["keyframes"]] == [p["anchors"][i]["path"] for i in pair]
                    assert [k["slot"] for k in x["keyframes"]] == ["first", "last"]
                    assert all("frame_index" not in k for k in x["keyframes"])
                    assert not x["video"]["pieces"]
                for item in items[3:]:
                    assert [k["frame_index"] for k in item["render"]["extra"]["keyframes"]] == [0, 22, 57, 123]
                assert items[4]["render"]["extra"]["video"]["pieces"]
                assert "0.917s:" in items[4]["render"]["state"]["prompt"]
                assert len(json.loads(Path(studio_queue.QUEUE_FILE).read_text(encoding="utf-8"))) == 5
                # Publish a deliberately synthetic CPU fixture through the real output endpoint.
                # It exercises the player, not the model.
                fixture = outputs / "browser-fixture.mp4"
                n = items[0]["render"]["extra"]["video"]["frames"]
                generated = []
                for i in range(n):
                    red = round(255 * i / (n - 1))
                    generated.append(Image.new("RGB", (80, 96), (red, 0, 255-red)))
                assert _write_clip({"frames": generated, "middle": generated[n//2]},
                                   str(outputs / "browser-fixture.png"), str(fixture), 24, 32000) == str(fixture)
                studio_queue.job_ended(items[0]["id"], True, [str(fixture)])
                # Completed job must be queryable after trimming its transient queue entry.
                record = studio_queue.history(item_id=items[0]["id"])["item"]
                assert record["status"] == "done" and record["paths"] == [str(fixture)]
                assert record["context"]["project_id"] == p["id"]
                page.locator("#seqAdvancedResults").evaluate("(e) => {e.open=true;}")
                player = page.locator("#seqJobs video")
                expect(player).to_have_count(1, timeout=15000)
                page.wait_for_function("document.querySelector('#seqJobs video').readyState >= 1", timeout=15000)
                assert abs(player.evaluate("(v) => v.duration") - n/24) < .05
                guide = page.get_by_role("button", name=f"Inspect guide 2 at frame {n-1}")
                guide.scroll_into_view_if_needed()
                assert guide.evaluate("""b => {const box=b.getBoundingClientRect();
                    return Array.from(b.children).every(child=>{const r=child.getBoundingClientRect();
                    return r.top>=box.top && r.bottom<=box.bottom && r.left>=box.left && r.right<=box.right;});}"""), "Guide controls must contain their thumbnails and labels"
                guide.click()
                page.wait_for_function(
                    """([time]) => { const v=document.querySelector('#seqJobs video');
                    if (!v || v.seeking || v.readyState < 2 || Math.abs(v.currentTime-time) > .025) return false;
                    const c=document.createElement('canvas'); c.width=1;c.height=1;
                    const ctx=c.getContext('2d');ctx.drawImage(v,0,0,1,1);
                    const [r,g,b]=ctx.getImageData(0,0,1,1).data;
                    return v.paused && r>200 && b<60; }""",
                    arg=[(n-.5)/24], timeout=15000)
                # Real reload restores project and queue results without recaptioning or requeueing.
                page.reload(wait_until="domcontentloaded")
                page.wait_for_selector("#bootCover.done", state="attached", timeout=90000)
                tab.evaluate("(e) => { e.closest('details').open = true; }")
                tab.click()
                expect(page.locator("#seqAnchors .seq-card")).to_have_count(4)
                expect(page.locator("#seqJobs .seq-card")).to_have_count(5)
                expect(page.locator("#seqJobs video")).to_have_count(1)
                assert page.locator("#seqAnchors .seq-card").first.locator("details").first.evaluate("(e) => e.open")
                assert not page.locator("#seqAnchors .seq-card").nth(1).locator("details").first.evaluate("(e) => e.open")
                assert len(calls) == 9 and len(studio_queue.status()["items"]) == 5
                # Real app family switch preserves the project and changes the native renderer.
                before_switch = project()
                page.locator("#seqFamily").select_option("vimoo")
                expect(page.locator("#seqModelNote")).to_contain_text("Vimoo", timeout=30000)
                expect(page.locator("#seqMode")).to_have_value("forward")
                assert page.locator("#familySelect").input_value() == "vimoo"
                assert project()["frames"] == before_switch["frames"] and project()["anchors"] == before_switch["anchors"]
                assert project()["prompts"] == before_switch["prompts"] and project()["refs"] == before_switch["refs"]
                expect(page.locator("#seqTransitionTrack button")).to_have_count(3)
                page.locator("#seqTransitionTrack button").nth(1).click()
                expect(page.locator("#seqGaps")).to_contain_text("Transition 2 → 3")
                expect(page.locator("#seqSettings").get_by_text("Distilled LoRA", exact=False)).to_be_visible()
                assert not page.locator("#seqSettings").get_by_text("Continuation piece frames", exact=True).count()
                assert not page.locator("#seqSettings").get_by_text("Sound", exact=True).count()
                page.locator("#seqFamily").select_option("minimax")
                expect(page.locator("#seqModelNote")).to_contain_text("MiniMax H3", timeout=30000)
                expect(page.locator("#seqMode")).to_have_value(before_switch["mode"])
                assert page.locator("#familySelect").input_value() == "minimax"
                assert not errors, errors
                artifact_dir = os.environ.get("FIZGIG_SEQUENCE_ARTIFACT_DIR")
                if artifact_dir:
                    target = Path(artifact_dir)
                    target.mkdir(parents=True, exist_ok=True)
                    page.locator("#seqTimeline").scroll_into_view_if_needed()
                    page.screenshot(path=str(target / "sequence-editor-fixture.png"))
                    # Detailed results are intentionally collapsed in the new activity UI.
                    # Open the advanced inspection fold before testing its guide controls.
                    page.locator("#seqAdvancedResults").evaluate("(e) => { e.open=true; }")
                    player.scroll_into_view_if_needed()
                    page.get_by_role("button", name=f"Inspect guide 2 at frame {n-1}").click()
                    page.wait_for_function("document.querySelector(\u0027#seqJobs video\u0027).readyState >= 2 && !document.querySelector(\u0027#seqJobs video\u0027).seeking")
                    page.screenshot(path=str(target / "sequence-result-fixture.png"))
                # Round-trip the real exported project, including native job IDs and file paths.
                saved = project()
                with page.expect_download() as download_info:
                    page.locator("#seqExport").click()
                exported = root / "sequence-project.json"
                download_info.value.save_as(str(exported))
                assert json.loads(exported.read_text(encoding="utf-8")) == saved
                page.locator("#seqNew").click()
                expect(page.locator("#seqAnchors .seq-card")).to_have_count(0)
                expect(page.locator("#seqJobs .seq-card")).to_have_count(0)
                page.locator("#seqImport").set_input_files(str(exported))
                expect(page.locator("#seqAnchors .seq-card")).to_have_count(4)
                expect(page.locator("#seqJobs .seq-card")).to_have_count(5)
                assert project()["anchors"] == saved["anchors"]
                assert project()["prompts"] == saved["prompts"]
                assert [j["id"] for j in project()["jobs"]] == [j["id"] for j in saved["jobs"]]
                assert len(studio_queue.status()["items"]) == 5
                assert len(calls) == 9

                # Original use case: twenty ordered photographs, not just the four-anchor spike.
                # The existing Qwen captioner admits at most eight images per request.
                page.locator("#seqNew").click()
                expect(page.locator("#seqAnchors .seq-card")).to_have_count(0)
                # A deliberate canvas choice before uploading photos must not be
                # silently replaced by automatic first-keystone aspect fitting.
                page.locator("#seqSettings label").filter(has_text="Width").locator("select").select_option("768")
                page.locator("#seqSettings label").filter(has_text="Height").locator("select").select_option("640")
                assert project()["canvasManual"] is True
                large = root / "twenty"
                large.mkdir()
                many = []
                for i in range(20):
                    photo = large / f"anchor{i}.png"
                    Image.new("RGB", (80, 96), (i * 11, 20, 100)).save(photo)
                    originals[photo] = photo.read_bytes()
                    many.append(photo)
                first_call = len(calls)
                page.locator("#seqAddAnchors").set_input_files([str(photo) for photo in many])
                expect(page.locator("#seqAnchors .seq-card")).to_have_count(20, timeout=30000)
                expect(page.locator("#seqEditor")).to_be_enabled()
                before = project()
                assert (before["width"], before["height"]) == (768, 640)
                # The explicit Match control may override a manual size, but
                # uploading itself must never override the user's dimensions.
                page.locator("#seqSettings button").filter(has_text="Match first keystone aspect").click()
                expect(page.locator("#seqSettings label").filter(has_text="Width").locator("select")).to_have_value("640")
                expect(page.locator("#seqSettings label").filter(has_text="Height").locator("select")).to_have_value("768")
                assert project()["canvasManual"] is True
                assert [a["name"] for a in before["anchors"]] == [photo.name for photo in many]
                assert [a["frame"] for a in before["anchors"]] == list(range(0, 20 * 21, 21))
                expect(page.locator("#seqUseTimes")).to_be_disabled()
                # Pending generation jobs must not compete for the GPU with the
                # caption worker. Exercise the real queue interlock, then pause
                # the native queue via the user-facing control.
                page.locator("#seqCaptionAll").click()
                expect(page.locator("#seqStatus")).to_contain_text("Wait for Studio renders to finish, or pause its queue.")
                assert len(calls) == first_call
                expect(page.locator("#seqEditor")).to_be_enabled()
                page.locator("#seqPause").click()
                expect(page.locator("#seqQueueStatus")).to_contain_text("Paused:")
                assert studio_queue.status()["paused"]
                page.locator("#seqCaptionAll").click()
                expect(page.locator("#seqStatus")).to_contain_text("Caption batch finished", timeout=45000)
                large_project = project()
                batch_calls = calls[first_call:]
                assert len(batch_calls) == 42  # 20 anchors + 3 continuity windows + 19 transitions
                assert all(1 <= len(paths) <= 8 for paths, _ in batch_calls)
                ordered = [Path(a["path"]) for a in large_project["anchors"]]
                assert [paths for paths, prompt in batch_calls if '"capture_time"' in prompt] == [[p] for p in ordered]
                global_calls = [paths for paths, prompt in batch_calls if prompt == large_project["globalInstruction"]]
                assert global_calls == [ordered[:7], ordered[6:14], ordered[13:20]]
                # Standalone Refresh continuity is the user-facing failure path
                # that previously sent all 20 images to the eight-image worker.
                standalone_start = len(calls)
                prior_continuity = project()["global"]
                page.locator("#seqGlobalOnly").click()
                # A stale "Caption batch finished" from the prior Analyze All is
                # NOT proof that this fresh three-request refresh completed.
                page.wait_for_function(
                    "() => { const bar = document.querySelector('#seqTaskProgress');"
                    " return bar && bar.max === 3 && bar.value === 3; }", timeout=30000)
                expect(page.locator("#seqStatus")).to_contain_text("Caption batch finished", timeout=5000)
                standalone = calls[standalone_start:]
                assert [paths for paths, prompt in standalone] == [ordered[:7], ordered[6:14], ordered[13:20]], standalone
                assert all(prompt == large_project["globalInstruction"] for paths, prompt in standalone)
                assert len(project()["global"]) >= len(prior_continuity)

                motion_calls = [paths for paths, prompt in batch_calls if prompt.startswith("First two images")]
                assert motion_calls == [ordered[i:i+2] for i in range(19)]
                assert len(large_project["prompts"]) == 19
                assert [a["frame"] for a in large_project["anchors"]] == [a["frame"] for a in before["anchors"]]
                assert all(a["time"] and a["evidence"] for a in large_project["anchors"])
                expect(page.locator("#seqUseTimes")).to_be_enabled()
                # One missing timestamp must disable automatic spacing for the entire sequence.
                page.locator("#seqAnchors .seq-card").nth(19).locator("summary").first.click()
                evidence = page.locator("#seqAnchors .seq-card").nth(19).get_by_label("Visible timestamp evidence")
                evidence.fill("")
                evidence.press("Tab")
                expect(page.locator("#seqUseTimes")).to_be_disabled()
                assert len(studio_queue.status()["items"]) == 5  # analysis does not queue generation
                assert all(Path(a["path"]).read_bytes() == originals[large / a["name"]]
                           for a in large_project["anchors"])
                # Exercise optional pairwise assembly on real MP4 bytes, not a fake
                # subprocess. The only synthetic component is the source footage.
                segments = []
                for i, item in enumerate(items[:3]):
                    clip = outputs / f"browser_tweaked_seed{i}.mp4"
                    shutil.copyfile(fixture, clip)
                    studio_queue.job_ended(item["id"], True, [str(clip)])
                    segments.append(item["id"])
                # Auto-assembly must begin on the server without another browser
                # action, then emit a real, decodable MP4 and durable run record.
                auto_id, auto = "", None
                for _ in range(300):
                    live = studio_assembly.active().get("task")
                    if live:
                        auto_id = live["id"]
                    if not auto_id:
                        records = studio_queue.history(project_id=items[0]["context"]["project_id"])["items"]
                        prior = next((x for x in records if x.get("kind") == "assembly"), None)
                        if prior:
                            auto_id = prior["id"]
                    if auto_id:
                        auto = studio_assembly.status(auto_id)["task"]
                        if auto and auto["status"] in ("done", "failed"):
                            break
                    time.sleep(.1)
                assert auto and auto["status"] == "done", auto
                assert auto["progress_frames"] > 0, auto
                assert Path(auto["output"]).is_file()
                for _ in range(100):
                    if studio_queue.history(item_id=auto_id)["item"]:
                        break
                    time.sleep(.1)
                assert studio_queue.history(item_id=auto_id)["item"]["kind"] == "assembly"
                # Manual assembly stays available for explicit alternate exports.
                assembled = studio_assembly.start(segments, variant="tweaked", audio="silent")["task"]
                for _ in range(300):
                    assembled = studio_assembly.status(assembled["id"])["task"]
                    if assembled["status"] in ("done", "failed"):
                        break
                    time.sleep(.1)
                assert assembled["status"] == "done", assembled
                assert assembled["progress_frames"] > 0, assembled
                final = Path(assembled["output"])
                assert final.is_file() and final.stat().st_size > 1024
                assert all(Path(a).is_file() for a in (outputs / f"browser_tweaked_seed{i}.mp4" for i in range(3)))
                history = studio_queue.history(item_id=assembled["id"])["item"]
                assert history["kind"] == "assembly" and history["paths"] == [str(final)]
                assert history["source_ids"] == segments
                # Native Runs & outputs UI must expose the saved file after
                # assembly, independently of ephemeral progress/task state.
                outputs_tab = page.locator('[data-tab="outputs"]')
                outputs_tab.evaluate("(e) => { e.closest('details').open=true; }")
                outputs_tab.click()
                expect(page.locator("#studioRunsList")).to_contain_text("Assembled pairwise", timeout=15000)
                # A brand-new project with no user canvas selection should
                # automatically match its first landscape keystone.
                tab.evaluate("(e) => { e.closest('details').open=true; }")
                tab.click()
                page.locator("#seqNew").click()
                landscape = source / "landscape.png"
                Image.new("RGB", (96, 80), (24, 70, 120)).save(landscape)
                originals[landscape] = landscape.read_bytes()
                page.locator("#seqAddAnchors").set_input_files(str(landscape))
                expect(page.locator("#seqAnchors .seq-card")).to_have_count(1)
                expect(page.locator("#seqSettings label").filter(has_text="Width").locator("select")).to_have_value("768")
                expect(page.locator("#seqSettings label").filter(has_text="Height").locator("select")).to_have_value("640")
                assert project()["canvasManual"] is False
                assert not errors, errors
                browser.close()
        finally:
            httpd.shutdown()
            httpd.server_close()
            thread.join(5)
    assert all(p.read_bytes() == data for p, data in originals.items())
    print("Real Chromium passed: shared family switch, transition inspector, native upload, drag, caption HTTP, timestamp opt-in, "
          "three strategies, persisted queue, native MP4 playback, guide seeking, reload, "
          "JSON export/import and 20-image batching; GPU not run.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="fizgig-sequence-browser-") as directory:
        run(Path(directory))
