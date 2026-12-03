"""Real browser and production HTTP handler acceptance for SAM mask recipes.

Uses a deterministic CPU segmenter fixture so this covers the UI/API and file contracts
without downloading a checkpoint. The checkpoint-backed SAM inference path is unchanged.
Run: PYTHONPATH=src python checks/mask_recipe_acceptance.py
"""
import base64
import io
import json
import os
from pathlib import Path
import tempfile
import threading
from http.server import ThreadingHTTPServer

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright, expect


def main():
    output = Path("mask-recipe-evidence").resolve()
    output.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="fizgig-masks-") as temp:
        root = Path(temp)
        os.environ["FIZGIG_USER_DATA"] = str(root / "prefs")
        from fizgig import user_data
        from fizgig.dataset import mask_recipe as R, masks, sammask
        from fizgig.web import server
        from test_mask_recipes import FakeSAM

        # Same production cache/segmenter entrypoints, deterministic fixture for the network/model boundary.
        user_data.MODELS_DIR = str(root / "models")
        Path(user_data.MODELS_DIR).mkdir()
        model = Path(user_data.MODELS_DIR) / sammask.NAME
        model.write_bytes(b"deterministic test segmenter")
        fake = FakeSAM()
        fake._fizgig_cache_key = sammask._model_digest(model)
        sammask.segmenter = lambda path, log=print: fake

        a, b = root / "a", root / "b"
        a.mkdir()
        b.mkdir()
        for folder in (a, b):
            for i, color in enumerate(("red", "blue")):
                Image.new("RGB", (32, 32), color).save(folder / f"p{i}.png")
                (folder / f"p{i}.txt").write_text("original necklace", encoding="utf-8")
        source = {p.name: p.read_bytes() for p in a.glob("*.png")}
        server.update_prefs({"welcome_v8_hidden": "1", "sysmem_tip_hidden": "1", "update_check": "0"})
        server.save_state({"image_folder": str(a), "family": "klein", "tab": "start"})
        server.Handler.password = None
        server.Handler.local_only = True
        server.Handler.port_fixed = True
        server.Handler.password_arg = False
        http = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        thread = threading.Thread(target=http.serve_forever, daemon=True)
        thread.start()
        cases = []
        try:
            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True)
                page = browser.new_page(viewport={"width": 1440, "height": 1000})
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))

                def tab(name):
                    target = page.locator(f'[data-tab="{name}"]')
                    if not target.is_visible():
                        page.locator("#tabsToggle").click()
                    target.click()

                def boot():
                    page.goto(f"http://127.0.0.1:{http.server_port}/", wait_until="domcontentloaded")
                    expect(page.locator("#bootCover")).to_be_hidden(timeout=90000)

                def choose(folder):
                    tab("start")
                    field = page.locator("#imageFolder")
                    field.fill(str(folder))
                    field.press("Tab")
                    tab("prep")
                    expect(page.locator("#maskInfo")).to_contain_text("2 pictures", timeout=30000)

                def set_strength(kind, value):
                    range_ = page.get_by_role("slider", name=kind + " strength 1")
                    with page.expect_response(lambda r: r.url.endswith("/api/masks/recipe") and
                                              r.request.method == "POST") as saved:
                        range_.evaluate("(e, v) => {e.value = v; e.dispatchEvent(new Event('input')); e.dispatchEvent(new Event('change'));}", str(value))
                    assert saved.value.ok, saved.value.text()
                    expect(page.locator("#maskRecipeSaved")).to_contain_text("Recipe saved")

                def add(kind, prompt):
                    page.locator(f'[data-mask-add="{kind}"]').click()
                    field = page.get_by_role("textbox", name=kind + " prompt 1")
                    field.fill(prompt)
                    with page.expect_response(lambda r: r.url.endswith("/api/masks/recipe") and
                                              r.request.method == "POST") as saved:
                        field.press("Tab")
                    assert saved.value.ok, saved.value.text()

                def preview(next_=True):
                    with page.expect_response(lambda r: r.url.endswith("/api/masks/sam_preview"), timeout=30000) as result:
                        if next_:
                            page.locator("#maskSamPreview").click()
                        else:
                            page.locator("#maskPreviewMode").select_option("weighted")
                    assert result.value.ok, result.value.text()
                    expect(page.locator("#maskSamPreviews img")).to_have_count(2)
                    return result.value.json()

                def pixel(data, x, y):
                    raw = base64.b64decode(data["pictures"][0]["src"].split(",", 1)[1])
                    with Image.open(io.BytesIO(raw)) as im:
                        return im.getpixel((x, y))

                boot()
                tab("prep")
                page.locator('#maskMethod button[data-sam="1"]').click()
                expect(page.get_by_role("textbox", name="include prompt 1")).to_have_value("person")
                set_strength("include", 60)
                add("exclude", "coat")
                set_strength("exclude", 50)
                # Inspect works even before the first combined preview.
                with page.expect_response(lambda r: r.url.endswith("/api/masks/sam_preview")) as raw:
                    page.get_by_role("button", name="Inspect exclude prompt 1").click()
                assert raw.value.ok and pixel(raw.value.json(), 2, 20) == 255
                count = len(fake.calls)
                with page.expect_response(lambda r: r.url.endswith("/api/masks/sam_preview")) as combined:
                    page.locator("#maskPreviewMode").select_option("combined")
                result = combined.value.json()
                assert pixel(result, 2, 2) == 153 and pixel(result, 2, 20) == 76
                with page.expect_response(lambda r: r.url.endswith("/api/masks/sam_preview")) as overlay:
                    page.locator("#maskPreviewMode").select_option("combined_overlay")
                assert overlay.value.ok and len(pixel(overlay.value.json(), 2, 2)) == 3
                with page.expect_response(lambda r: r.url.endswith("/api/masks/sam_preview")) as raw:
                    page.get_by_role("button", name="Inspect exclude prompt 1").click()
                assert raw.value.ok and pixel(raw.value.json(), 2, 20) == 255
                assert len(fake.calls) == count
                weighted = preview(False)
                assert pixel(weighted, 2, 20) == 128 and len(fake.calls) == count
                with page.expect_response(lambda r: r.url.endswith("/api/masks/sam_preview")) as updated:
                    set_strength("exclude", 25)
                assert updated.value.ok and pixel(updated.value.json(), 2, 20) == 64
                assert len(fake.calls) == count, fake.calls
                cases.append("weighted preview and inspection reuse detections")

                hard = page.get_by_role("checkbox", name="Hard exclude 1")
                with page.expect_response(lambda r: r.url.endswith("/api/masks/recipe")) as saved:
                    hard.check()
                assert saved.value.ok
                expect(page.get_by_role("slider", name="exclude strength 1")).to_be_disabled()
                expect(page.get_by_role("slider", name="exclude strength 1")).to_have_value("100")
                expect(page.locator("#maskSamPrevState")).to_contain_text("Preview only")
                with page.expect_response(lambda r: r.url.endswith("/api/masks/sam_preview")) as combined:
                    page.locator("#maskPreviewMode").select_option("combined")
                assert combined.value.ok and pixel(combined.value.json(), 2, 20) == 0
                assert combined.value.json()["pictures"][0]["hard_cover"] == 0.25
                page.locator("#maskRun").click()
                expect(page.locator("#maskState")).to_have_text("Done.", timeout=30000)
                expect(page.locator("#maskInfo")).to_contain_text("2 of 2 pictures have a mask.", timeout=30000)
                for i in range(2):
                    saved_mask = a / f"p{i}-masklabel.png"
                    assert masks.requires_masked_training(saved_mask)
                    assert masks.hard_mask(saved_mask).getpixel((2, 20)) == 255
                    assert masks.read_mask(saved_mask).getpixel((2, 2)) == 153
                assert len(fake.calls) == count
                hard.uncheck()
                set_strength("exclude", 25)
                cases.append("hard exclusion preview and normal mask generation")

                presets = page.locator("#maskRecipePresets")
                presets.get_by_role("button", name="Save as set…").click()
                presets.get_by_placeholder("A name for this mask recipe").fill("Identity")
                presets.get_by_role("button", name="Save", exact=True).click()
                expect(presets.get_by_role("combobox")).to_have_value("Identity")
                set_strength("include", 80)
                presets.get_by_role("button", name="Load", exact=True).click()
                expect(page.get_by_role("slider", name="include strength 1")).to_have_value("60")
                expect(page.locator("#maskRecipeSaved")).to_contain_text("Recipe saved")
                assert R.read_recipe(a)["include"][0]["strength"] == .6
                assert R.load_preset("Identity")["include"][0]["strength"] == .6
                cases.append("named preset save and load copy")

                choose(b)
                expect(page.locator("#maskSamBox")).to_be_hidden()
                assert R.read_recipe(b) is None
                presets.get_by_role("combobox").select_option("Identity")
                presets.get_by_role("button", name="Load", exact=True).click()
                expect(page.get_by_role("slider", name="include strength 1")).to_have_value("60")
                set_strength("include", 90)
                assert R.read_recipe(b)["include"][0]["strength"] == .9
                assert R.read_recipe(a)["include"][0]["strength"] == .6
                assert R.load_preset("Identity")["include"][0]["strength"] == .6
                choose(a)
                expect(page.get_by_role("slider", name="include strength 1")).to_have_value("60")
                expect(page.get_by_role("slider", name="exclude strength 1")).to_have_value("25")
                page.reload(wait_until="domcontentloaded")
                expect(page.locator("#bootCover")).to_be_hidden(timeout=90000)
                if not page.locator("#maskSamBox").is_visible():
                    tab("prep")
                expect(page.get_by_role("slider", name="include strength 1")).to_have_value("60")
                cases.append("dataset switch and browser reload preserve independently")

                # Make a real redacted dataset through the UI.
                add("redact", "necklace")
                page.locator("#maskRedactColor").fill("#123456")
                page.locator("#maskRedactPadding").fill("1")
                page.locator("#maskRedactPadding").press("Tab")
                expect(page.locator("#maskRun")).to_have_text("Create redacted dataset")
                page.locator("#maskRun").click()
                use = page.get_by_role("button", name="Use redacted dataset")
                expect(use).to_be_visible(timeout=30000)
                folders = list(root.glob("a_redacted_*"))
                assert len(folders) == 1
                derived = folders[0]
                assert not list(derived.glob("*.txt"))
                for name, data in source.items():
                    assert (a / name).read_bytes() == data
                pixels = np.asarray(Image.open(derived / "p0.png"))
                assert tuple(pixels[16, 8]) == (0x12, 0x34, 0x56)
                assert masks.hard_mask(derived / "p0-masklabel.png").getpixel((8, 16)) == 255
                page.locator("#maskRedactedOutput").scroll_into_view_if_needed()
                page.screenshot(path=str(output / "desktop.png"))
                use.click()
                expect(page.locator("#imageFolder")).to_have_value(str(derived))
                expect(page.get_by_role("textbox", name="redact prompt 1")).to_have_value("necklace")
                expect(page.locator("#maskRun")).to_be_disabled()
                expect(page.get_by_role("button", name="Open source dataset")).to_be_visible()
                assert R.redaction_info(str(derived)) == {"source_folder": str(a)}
                cases.append("redaction job, original preservation and dataset switch")

                page.set_viewport_size({"width": 390, "height": 844})
                page.locator("#maskSamBox").scroll_into_view_if_needed()
                expect(page.get_by_role("textbox", name="redact prompt 1")).to_be_visible()
                row = page.locator("#maskSamInclude .mask-recipe-row").first
                geometry = row.evaluate("""r => {
                  const b = r.getBoundingClientRect();
                  return {left:b.left,right:b.right,width:innerWidth,
                    overflow:[...r.querySelectorAll('input,button')].filter(e=>{
                      const a=e.getBoundingClientRect();return a.left<b.left-2||a.right>b.right+2;
                    }).length};
                }""")
                assert geometry["left"] >= -2 and geometry["right"] <= geometry["width"] + 2 and not geometry["overflow"], geometry
                page.screenshot(path=str(output / "narrow.png"))
                page.get_by_role("button", name="Open source dataset").click()
                expect(page.locator("#imageFolder")).to_have_value(str(a))
                expect(page.locator("#maskRun")).to_be_enabled()
                cases.append("redaction regeneration only from original source")
                assert not errors, errors
                browser.close()
                cases.append("narrow viewport, no browser exceptions")
            (output / "results.json").write_text(json.dumps({"cases": cases, "geometry": geometry,
                                                             "segmentation_calls": fake.calls}, indent=2))
            print("MASK_RECIPE_BROWSER_ACCEPTANCE_PASS", json.dumps(cases), flush=True)
        finally:
            http.shutdown()
            http.server_close()
            thread.join(timeout=5)


if __name__ == "__main__":
    main()
