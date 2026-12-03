"""Studio outputs: Save and Save every render write into Preferences' Studio outputs folder (images / videos / songs),
named <model>_<lora>_<original|tweaked>_seed<seed>_<time>, never over another file; Save every render saves the
Baseline only when it rendered again; the three folders ship (their .gitkeep) and saved renders are git-ignored."""
import os
import subprocess

import pytest

from fizgig.web import studio_queue

@pytest.fixture(autouse=True)
def isolated_studio_history(monkeypatch, tmp_path):
    monkeypatch.setattr(studio_queue, "HISTORY_FILE", str(tmp_path / "studio_runs.json"))

studio = pytest.importorskip("fizgig.web.studio")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_names_are_unique_and_by_kind(tmp_path):
    a = studio.output_path(str(tmp_path), "image", "Klein 9B", "my lora", "tweaked", 42, ".png", when=0)
    b = studio.output_path(str(tmp_path), "image", "Klein 9B", "my lora", "tweaked", 42, ".png", when=0)
    assert os.path.dirname(a) == str(tmp_path / "images")
    assert os.path.basename(a).startswith("Klein-9B_my-lora_tweaked_seed42_") and a.endswith(".png")
    open(a, "w").close()
    b = studio.output_path(str(tmp_path), "image", "Klein 9B", "my lora", "tweaked", 42, ".png", when=0)
    assert b != a and b.endswith("-2.png")
    assert os.path.dirname(studio.output_path(str(tmp_path), "video", "H3", "l", "original", 1, ".mp4")) == str(tmp_path / "videos")
    assert os.path.dirname(studio.output_path(str(tmp_path), "song", "ACE", "l", "tweaked", 1, ".wav")) == str(tmp_path / "songs")


def _pane(tmp_path, name, data):
    p = tmp_path / name
    p.write_bytes(data)
    return str(p)


def test_autosave_skips_an_unchanged_baseline(tmp_path, monkeypatch):
    out = tmp_path / "out"
    monkeypatch.setattr(studio, "outputs_dir", lambda: str(out))
    monkeypatch.setattr(studio, "autosave_on", lambda fam: True)
    studio._S.update(family="klein", primary="x/lora.safetensors", out_saved={}, gens={1: {"seed": 7}, 2: {"seed": 7}},
                     same=False, baseline_media="", tweaked_media="")
    studio._S.update(shown=1, baseline=_pane(tmp_path, "b1.png", b"base"), tweaked=_pane(tmp_path, "t1.png", b"one"))
    studio.autosave(1)
    studio._S.update(shown=2, baseline=_pane(tmp_path, "b2.png", b"base"), tweaked=_pane(tmp_path, "t2.png", b"two"))
    studio.autosave(2)                                       # only the Tweaked one changed
    names = sorted(os.listdir(out / "images"))
    assert len(names) == 3 and sum("_original_" in n for n in names) == 1
    assert studio.save_output("baseline")["already"]           # Save on it says it's there


def test_direct_studio_saves_are_in_render_history(tmp_path, monkeypatch):
    out = tmp_path / "out"
    monkeypatch.setattr(studio, "outputs_dir", lambda: str(out))
    studio._S.update(family="klein", primary="lora.safetensors", out_saved={}, shown=17,
                     gens={17: {"seed": 8}}, baseline="", baseline_media="", tweaked_media="",
                     tweaked=_pane(tmp_path, "direct.png", b"preview bytes"))
    path = studio.save_output("tweaked")["path"]
    # A separate test may have left an in-memory native queue job: assert only
    # the saved-media archive record, not the global scheduler's total length.
    rows = [r for r in studio_queue.history()["items"] if r["kind"] == "studio_saved"]
    assert len(rows) == 1
    assert rows[0]["paths"] == [path]
    assert not studio_queue.history(item_id=rows[0]["id"])["item"].get("load")


def test_existing_saved_media_can_be_discovered_without_altering_files(tmp_path, monkeypatch):
    root = tmp_path / "out"
    monkeypatch.setattr(studio, "outputs_dir", lambda: str(root))
    old = root / "videos" / "old-tweaked.mp4"
    old.parent.mkdir(parents=True)
    old.write_bytes(b"older user video")
    (old.parent / "ignore.txt").write_text("not a Studio output")
    outside = tmp_path / "outside.mp4"
    outside.write_bytes(b"outside")
    (old.parent / "not-owned.mp4").symlink_to(outside)
    first = studio_queue.discover_outputs()
    assert first["imported"] == 1 and first["found"] == 1
    assert old.read_bytes() == b"older user video"
    assert studio_queue.history()["items"][0]["kind"] == "studio_saved"
    assert studio_queue.discover_outputs()["imported"] == 0
    assert outside.read_bytes() == b"outside"


def test_nothing_moved_saves_once(tmp_path, monkeypatch):
    out = tmp_path / "out"
    monkeypatch.setattr(studio, "outputs_dir", lambda: str(out))
    monkeypatch.setattr(studio, "autosave_on", lambda fam: True)
    studio._S.update(family="klein", primary="lora.safetensors", out_saved={}, gens={}, same=True, shown=3,
                     baseline=_pane(tmp_path, "b.png", b"same"), tweaked=_pane(tmp_path, "t.png", b"same"),
                     baseline_media="", tweaked_media="")
    studio.autosave(3)
    assert len(os.listdir(out / "images")) == 1


def test_off_saves_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(studio, "outputs_dir", lambda: str(tmp_path / "out"))
    monkeypatch.setattr(studio, "autosave_on", lambda fam: False)
    studio._S.update(family="klein", shown=4, tweaked=_pane(tmp_path, "t.png", b"x"))
    studio.autosave(4)
    assert not (tmp_path / "out").exists()


def test_folders_ship_and_renders_are_ignored():
    for d in ("images", "videos", "songs"):
        assert os.path.isfile(os.path.join(ROOT, "Studio_Outputs", d, ".gitkeep"))
    r = subprocess.run(["git", "check-ignore", "-q", "Studio_Outputs/videos/a.mp4"], cwd=ROOT)
    keep = subprocess.run(["git", "check-ignore", "-q", "Studio_Outputs/videos/.gitkeep"], cwd=ROOT)
    if r.returncode == 128:
        pytest.skip("not a git checkout")
    assert r.returncode == 0 and keep.returncode == 1


def test_queue_links_open_only_files_in_the_outputs_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(studio, "outputs_dir", lambda: str(tmp_path / "out"))
    good = studio.output_path(str(tmp_path / "out"), "image", "M", "l", "tweaked", 1, ".png")
    open(good, "w").close()
    outside = tmp_path / "secret.txt"
    outside.write_text("x")
    assert studio.output_file(good) and not studio.output_file(str(outside))
    assert not studio.output_file(str(tmp_path / "out" / "images" / ".." / ".." / "secret.txt"))


def _png(tmp_path, name, tag):
    from PIL import Image
    p = tmp_path / name
    Image.new("RGB", (4, 4), tag).save(p)
    return str(p)


def test_every_saved_still_carries_its_renders_setup(tmp_path, monkeypatch):
    # the original as well as the tweaked one; the render's own setup, not the page's at Save (sliders moved since)
    import json
    out = tmp_path / "out"
    monkeypatch.setattr(studio, "outputs_dir", lambda: str(out))
    mine = {"fizgig_repair_setup": 1, "seed": 5}
    studio._S.update(family="klein", primary="lora.safetensors", out_saved={}, same=False, shown=6,
                     gens={6: {"seed": 5, "setup": mine}}, baseline_media="", tweaked_media="",
                     baseline=_png(tmp_path, "b.png", "red"), tweaked=_png(tmp_path, "t.png", "blue"))
    for which in ("baseline", "tweaked"):
        data = open(studio.save_output(which, {"seed": 99})["path"], "rb").read()
        assert studio.SETUP_KEY.encode() in data and json.dumps(mine, separators=(",", ":")).encode() in data, which
    # a render that came without one (an older page): the page's setup as Save was pressed
    studio._S.update(out_saved={}, gens={6: {"seed": 5}}, tweaked=_png(tmp_path, "t2.png", "green"))
    assert b'"seed":99' in open(studio.save_output("tweaked", {"seed": 99})["path"], "rb").read()


def test_the_page_sends_the_setup_with_every_still_render():
    js = open(os.path.join(ROOT, "src", "fizgig", "web", "static", "app.js"), encoding="utf-8").read()
    fn = js[js.index("async function studioRender"):]
    fn = fn[:fn.index("\n}\n")]
    line = next(l for l in fn.splitlines() if "const setup =" in l)
    assert "stAutoSave" not in line and "studioSetupData()" in line
