"""Opt-in live model-identity acceptance; uses real catalog files and web UI.

Run with PYTHONPATH=src python checks/model_identity_acceptance.py.
Downloads one small VAE, a real wrong-component adapter and a 5.2 GB
registered alternative encoder. Never deserializes model weights.
Uses an isolated Preferences directory and an ephemeral loopback server.
"""
import base64
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import tempfile
import threading
from http.server import ThreadingHTTPServer

from huggingface_hub import HfApi, hf_hub_download
from playwright.sync_api import sync_playwright, expect


def main():
    output = Path("model-identity-evidence").resolve()
    output.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="fizgig-identity-") as temp:
        root = Path(temp)
        os.environ["FIZGIG_USER_DATA"] = str(root / "prefs")
        os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
        from fizgig.families import registry
        from fizgig.web import server
        from fizgig.web.model_validation import _hub_reference

        print("VERSIONS", {name: importlib.metadata.version(name) for name in
              ("huggingface-hub", "safetensors", "playwright", "torch")}, flush=True)
        api = HfApi()
        manifest = []
        def download(repo, path):
            revision = api.model_info(repo, token=False, timeout=20).sha
            ref = _hub_reference(repo, path, revision)
            assert ref["sha256"] and len(ref["sha256"]) == 64, ref
            file = Path(hf_hub_download(repo, path, revision=revision, token=False,
                                       cache_dir=root / "cache"))
            assert file.stat().st_size == ref["size"], ref
            receipt = {"repo": repo, "file": path, "revision": revision,
                       "sha256": ref["sha256"], "bytes": ref["size"]}
            manifest.append(receipt)
            print("MODEL", json.dumps(receipt), flush=True)
            return file

        def model(family, key):
            return next(m for m in registry.get(family).model_files if m.pref_key == key)

        vae = model("sdxl", "sdxl_vae")
        correct = download(vae.repo, vae.path)
        renamed = root / "renamed.safetensors"
        os.link(correct.resolve(), renamed)
        custom = root / "custom-vae.safetensors"
        shutil.copyfile(correct, custom)
        with custom.open("r+b") as handle:
            handle.seek(-1, 2)
            value = handle.read(1)
            handle.seek(-1, 2)
            handle.write(bytes([value[0] ^ 1]))
        damaged = root / "damaged.safetensors"
        damaged.write_bytes(b"not a safetensors header")
        wrong_model = model("zimage", "zimage_training_adapter")
        wrong = download(wrong_model.repo, wrong_model.path)
        alternative = next(b for b in registry.get("flux3").text_encoder_builds
                           if b.path.endswith("qwen3vl_4b_fp8_scaled.safetensors"))
        alt = download(alternative.repo, alternative.path)
        assert manifest[-1]["sha256"] == alternative.sha256, "catalog checksum drift"

        server.update_prefs({"sdxl_vae": str(correct), "flux3_text_encoder": str(alt),
                             "welcome_v8_hidden": "1", "sysmem_tip_hidden": "1",
                             "update_check": "0"})
        # The production HTTP handler and static files, without unrelated
        # startup workers (GPU polling, pod recovery, release updater).
        server.Handler.password = None
        server.Handler.local_only = True
        server.Handler.port_fixed = True
        server.Handler.password_arg = False
        http = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        thread = threading.Thread(target=http.serve_forever, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{http.server_port}/"
        cases = []
        try:
            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True)
                print("CHROMIUM", browser.version, flush=True)
                page = browser.new_page(viewport={"width": 1440, "height": 1000})
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.goto(url, wait_until="domcontentloaded")
                page.locator("#bootCover.done").wait_for(state="attached", timeout=90000)
                expect(page.locator("#bootCover")).to_be_hidden()
                if not page.locator('[data-tab="prefs"]').is_visible():
                    page.locator("#tabsToggle").click()
                page.locator('[data-tab="prefs"]').click()
                selector = page.get_by_role("combobox", name="Model family")
                expect(selector).to_be_visible(timeout=30000)
                selector.select_option("sdxl")

                def test(key, path, expected, label):
                    row = page.locator(f'.mp-model-row[data-key="{key}"]')
                    field = row.locator("input.mp-path-input")
                    button = row.get_by_role("button", name="Test model", exact=True)
                    if field.input_value() != str(path):
                        field.fill(str(path))
                        expect(button).to_be_disabled()
                        with page.expect_response(lambda r: r.url.endswith("/api/prefs")
                                                  and r.request.method == "POST") as saved:
                            field.press("Tab")
                        assert saved.value.ok, saved.value.text()
                    expect(field).to_have_value(str(path))
                    expect(button).to_be_enabled(timeout=30000)
                    expect(row.get_by_role("button", name="Cancel", exact=True, include_hidden=True)).to_be_hidden()
                    # A new test clears the previous result synchronously.
                    with page.expect_response(lambda r: r.url.endswith("/api/models/verify")
                                              and r.request.method == "POST") as started:
                        button.click()
                    assert started.value.ok, started.value.text()
                    result = row.locator(".mp-model-meta [data-result]")
                    expect(result).to_have_attribute("data-result", expected, timeout=150000)
                    expect(button).to_be_enabled()
                    expect(row.get_by_role("button", name="Cancel", exact=True, include_hidden=True)).to_be_hidden()
                    record = {"case": label, "state": expected, "visible": result.inner_text()}
                    cases.append(record)
                    print("CASE", json.dumps(record), flush=True)
                    return row

                row = test("sdxl_vae", correct, "pass", "official")
                page.screenshot(path=str(output / "desktop.png"))
                test("sdxl_vae", renamed, "pass", "renamed official")
                test("sdxl_vae", custom, "layout_match", "modified real VAE")
                test("sdxl_vae", wrong, "invalid", "real adapter in VAE slot")
                test("sdxl_vae", damaged, "invalid", "damaged file")
                selector.select_option("flux3")
                row = test("flux3_text_encoder", alt, "pass", "registered alternative")
                # Verify redraw does not lose or misapply the verdict.
                selector.select_option("sdxl")
                selector.select_option("flux3")
                expect(row.locator('[data-result="pass"]')).to_be_visible()
                page.set_viewport_size({"width": 390, "height": 844})
                row.scroll_into_view_if_needed()
                expect(row.get_by_role("button", name="Test model", exact=True)).to_be_visible()
                geometry = row.evaluate("""row => {
                    const r = row.getBoundingClientRect();
                    const children = [...row.querySelectorAll("input, button, a, .mp-row-progress")]
                      .filter(e => e.getClientRects().length);
                    return {viewport: innerWidth, left: r.left, right: r.right,
                      overflow: children.filter(e => {const b = e.getBoundingClientRect();
                        return b.left < r.left - 1 || b.right > r.right + 1;})
                        .map(e => e.textContent || e.className)};
                }""")
                print("NARROW_GEOMETRY", json.dumps(geometry), flush=True)
                assert geometry["left"] >= -1 and geometry["right"] <= 391 and not geometry["overflow"], geometry
                page.screenshot(path=str(output / "narrow.png"))
                # The actual narrow-viewport button and endpoint must still work.
                test("flux3_text_encoder", alt, "pass", "alternative at narrow viewport")
                # Cancel a genuine multi-gigabyte verification through the real
                # button and endpoint, then prove the same selection is reusable.
                button = row.get_by_role("button", name="Test model", exact=True)
                cancel = row.get_by_role("button", name="Cancel", exact=True, include_hidden=True)
                button.click()
                expect(cancel).to_be_visible(timeout=10000)
                with page.expect_response(lambda r: r.url.endswith("/api/models/verify/cancel")
                                          and r.request.method == "POST") as stopped:
                    cancel.click()
                assert stopped.value.ok and stopped.value.json()["ok"]
                expect(row.locator(".mp-model-meta [data-result]")).to_have_attribute(
                    "data-result", "cancelled", timeout=150000)
                expect(cancel).to_be_hidden()
                expect(button).to_be_enabled()
                cases.append({"case": "cancel active verification", "state": "cancelled"})
                print("CASE", json.dumps(cases[-1]), flush=True)
                test("flux3_text_encoder", alt, "pass", "retest after cancellation")
                assert not errors, errors
                browser.close()
            (output / "results.json").write_text(json.dumps({"models": manifest, "cases": cases,
                                                             "narrow": geometry}, indent=2))
            # A small inline copy of each screenshot permits read-back visual review
            # of the real rendered browser even when artifact transfer is unavailable.
            from PIL import Image
            import io
            for name in ("desktop", "narrow"):
                with Image.open(output / (name + ".png")) as screenshot:
                    screenshot.thumbnail((1100, 844))
                    buf = io.BytesIO()
                    screenshot.convert("RGB").save(buf, format="JPEG", quality=70)
                encoded = base64.b64encode(buf.getvalue()).decode("ascii")
                for i in range(0, len(encoded), 3000):
                    print("VISUAL_" + name.upper() + " " + encoded[i:i+3000], flush=True)
            print("MODEL_IDENTITY_ACCEPTANCE_PASS", flush=True)
        finally:
            http.shutdown()
            http.server_close()
            thread.join(timeout=5)


if __name__ == "__main__":
    main()
