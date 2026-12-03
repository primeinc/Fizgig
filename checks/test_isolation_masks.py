"""LoRA Isolation's side-by-sides (#407): two pasted photos, two backgrounds and a seam, taught that two people in one
picture come split down the middle. Each side-by-side now has a mask: the stranger's half from the strangers set (the
person white, the background black), the subject's half whole; it trains at floor 0 whatever the masked-training
setting."""
import os

import numpy as np
import pytest
from PIL import Image

from fizgig.families import multi_person as mp


def _portrait(path, size, person_box):
    """A picture with a grey background and a 'person' block, and its mask beside it when asked."""
    im = Image.new("RGB", size, (120, 120, 120))
    x0, y0, x1, y1 = person_box
    im.paste((200, 150, 120), (x0, y0, x1, y1))
    im.save(path)


def _strangers(tmp_path):
    d = tmp_path / "strangers"
    d.mkdir()
    out = []
    for i in range(3):
        p = d / f"stranger_{i:02d}.png"
        _portrait(p, (768, 768), (200, 150, 568, 768))
        m = Image.new("L", (768, 768), 0)
        m.paste(255, (200, 150, 568, 768))
        m.save(d / f"stranger_{i:02d}-masklabel.png")
        out.append((str(p), f"stranger {i}"))
    return out


@pytest.fixture
def built(tmp_path, monkeypatch):
    people = _strangers(tmp_path)
    monkeypatch.setattr(mp, "strangers", lambda: people)
    monkeypatch.setattr(mp._Faces, "center", lambda self, im: None)
    folder = tmp_path / "subject"
    folder.mkdir()
    for i in range(4):
        _portrait(folder / f"p{i}.png", (600, 800), (100, 200, 500, 800))
        (folder / f"p{i}.txt").write_text("zwxa, a girl", encoding="utf-8")
    own = Image.new("L", (600, 800), 0)                  # p0 has a mask of its own: the side-by-side doesn't use it
    own.paste(255, (250, 350, 350, 450))
    own.save(folder / "p0-masklabel.png")
    out = tmp_path / "out"
    logs = []
    mp.build([{"folder": str(folder), "fused": "zwxagirl", "out": str(out), "index": 1}], log=logs.append)
    return out, logs


def test_every_side_by_side_has_a_mask_of_its_shape(built):
    out, _ = built
    pics = sorted(n for n in os.listdir(out) if n.startswith(mp.PREFIX) and n.endswith(".png")
                  and not n.endswith("-masklabel.png"))
    assert len(pics) == mp.PER_SUBJECT
    for n in pics:
        m = Image.open(out / n.replace(".png", "-masklabel.png"))
        assert m.size == Image.open(out / n).size == (2 * mp.PANEL, mp.PANEL) and m.mode == "L"


def test_the_strangers_half_leaves_out_its_background(built):
    out, _ = built
    for k in range(mp.PER_SUBJECT):
        cap = (out / f"{mp.PREFIX}{k:02d}.txt").read_text(encoding="utf-8")
        m = np.asarray(Image.open(out / f"{mp.PREFIX}{k:02d}-masklabel.png"), dtype=np.float32) / 255
        them = slice(mp.PANEL, None) if "on the right, and" in cap else slice(0, mp.PANEL)
        half = m[:, them]
        assert half[:40, :40].max() == 0.0                # its background's corner: out
        assert half[mp.PANEL - 20:, mp.PANEL // 2 - 10:mp.PANEL // 2 + 10].min() == 1.0   # the person: in


def test_the_subjects_half_trains_whole(built):
    out, _ = built
    for k in range(mp.PER_SUBJECT):
        cap = (out / f"{mp.PREFIX}{k:02d}.txt").read_text(encoding="utf-8")
        m = np.asarray(Image.open(out / f"{mp.PREFIX}{k:02d}-masklabel.png"), dtype=np.float32) / 255
        mine = slice(0, mp.PANEL) if "on the right, and" in cap else slice(mp.PANEL, None)
        assert m[:, mine].min() == 1.0


def test_the_caption_ends_in_its_own_words_and_a_change_rebuilds(built):
    out, _ = built
    cap = (out / f"{mp.PREFIX}00.txt").read_text(encoding="utf-8")
    assert cap.endswith(", a split-screen diptych of two separate close-up portraits") and "side by side" not in cap
    import json
    sig = json.load(open(out / "fizgig_mp_built.json", encoding="utf-8"))
    assert sig["masks"] == 1 and sig["revision"] == mp.REVISION and sig["tail"] == mp.TAIL


def test_side_by_sides_weigh_at_floor_zero_whatever_the_setting():
    import torch
    from fizgig.dataset.image_dataset import SIDE_BY_SIDE, side_by_side
    from fizgig.dataset.masks import weights_with_side_by_sides
    assert SIDE_BY_SIDE == mp.PREFIX
    assert side_by_side("mp1:fizgig_mp_03") and side_by_side("fizgig_mp_00") and not side_by_side("s2:holiday")
    m = torch.zeros(2, 1, 4, 4)
    m[:, :, 1:3, 1:3] = 1.0
    off = weights_with_side_by_sides(m, [True, False], 0.1, masked_training=False)
    assert off[0].min() == 0.0 and off[0].max() == 1.0    # the side-by-side: its people only
    assert off[1].min() == 1.0                            # masked training off: the other picture whole
    on = weights_with_side_by_sides(m, [True, False], 0.1, masked_training=True)
    assert on[0].min() == 0.0 and abs(float(on[1].min()) - 0.1) < 1e-6   # on: the other at the run's floor


def test_generated_subject_masks_survive_composites_and_empty_photos_are_omitted(tmp_path, monkeypatch):
    from fizgig.dataset import masks
    people = _strangers(tmp_path)
    monkeypatch.setattr(mp, "strangers", lambda: people)
    monkeypatch.setattr(mp._Faces, "center", lambda self, im: None)
    folder, out = tmp_path / "subject", tmp_path / "out"
    folder.mkdir()
    Image.new("RGB", (600, 800), "blue").save(folder / "keep.png")
    Image.new("RGB", (600, 800), "red").save(folder / "skip.png")
    masks.save_recipe_mask(folder / "skip-masklabel.png", np.zeros((800, 600), np.float32))
    hard = np.zeros((800, 600), bool)
    hard[:, :300] = True
    masks.save_recipe_mask(folder / "keep-masklabel.png", np.full(hard.shape, 0.5, np.float32), hard)
    subjects = [{"folder": str(folder), "fused": "zwxagirl", "out": str(out), "index": 1}]
    mp.build(subjects, log=lambda t: None)
    for k in range(mp.PER_SUBJECT):
        stem = out / f"{mp.PREFIX}{k:02d}"
        cap = stem.with_suffix(".txt").read_text()
        mine = slice(0, mp.PANEL) if "on the right, and" in cap else slice(mp.PANEL, None)
        m = str(stem) + "-masklabel.png"
        assert masks.recipe_mask(m)
        h = np.asarray(masks.hard_mask(m))[:, mine]
        assert h[:, :mp.PANEL//2 - 8].min() == 255 and h[:, mp.PANEL//2 + 8:].max() == 0
        assert np.asarray(masks.read_mask(m))[:, mine][:, mp.PANEL//2 + 8:].max() == 128
        assert np.asarray(Image.open(stem.with_suffix(".png")))[:, mine, 2].min() == 255
    # Rebuild when the recipe mask changes, even though the source photo doesn't.
    masks.save_recipe_mask(folder / "keep-masklabel.png", np.full(hard.shape, 0.25, np.float32), hard)
    mp.build(subjects, log=lambda t: None)
    for k in range(mp.PER_SUBJECT):
        stem = out / f"{mp.PREFIX}{k:02d}"
        cap = stem.with_suffix(".txt").read_text()
        mine = slice(0, mp.PANEL) if "on the right, and" in cap else slice(mp.PANEL, None)
        assert np.asarray(masks.read_mask(str(stem) + "-masklabel.png"))[:, mine][:, mp.PANEL//2+8:].max() == 64


@pytest.mark.parametrize("damaged", ["unidentified", "truncated"])
def test_unreadable_ordinary_subject_mask_does_not_abort_composites(tmp_path, monkeypatch, damaged):
    from fizgig.dataset import masks
    people = _strangers(tmp_path)
    monkeypatch.setattr(mp, "strangers", lambda: people)
    monkeypatch.setattr(mp._Faces, "center", lambda self, im: None)
    folder, out = tmp_path / "subject", tmp_path / "out"
    folder.mkdir()
    Image.new("RGB", (600, 800), "blue").save(folder / "subject.png")
    path = folder / "subject-masklabel.png"
    if damaged == "unidentified":
        path.write_bytes(b"not an image")
    else:
        Image.new("L", (600, 800), 255).save(path)
        data = path.read_bytes()
        pos = data.index(b"IDAT") + 4
        path.write_bytes(data[:pos + 3])
        assert not masks.recipe_mask(path)
        with pytest.raises(OSError):
            masks.read_mask(path)
    logs = []
    mp.build([{"folder": str(folder), "fused": "subject", "out": str(out), "index": 1}], log=logs.append)
    for k in range(mp.PER_SUBJECT):
        stem = out / f"{mp.PREFIX}{k:02d}"
        cap = stem.with_suffix(".txt").read_text()
        mine = slice(0, mp.PANEL) if "on the right, and" in cap else slice(mp.PANEL, None)
        mask = np.asarray(Image.open(str(stem) + "-masklabel.png"))
        assert mask[:, mine].min() == 255
        assert np.asarray(Image.open(stem.with_suffix(".png")))[:, mine, 2].min() == 255
    if damaged == "unidentified":
        assert any("can't read mask" in msg for msg in logs)


def test_known_generated_hard_mask_corruption_is_not_ignored(tmp_path, monkeypatch):
    from PIL.PngImagePlugin import PngInfo
    from fizgig.dataset import masks
    monkeypatch.setattr(mp, "strangers", lambda: _strangers(tmp_path))
    monkeypatch.setattr(mp._Faces, "center", lambda self, im: None)
    folder = tmp_path / "subject"
    folder.mkdir()
    Image.new("RGB", (600, 800), "blue").save(folder / "subject.png")
    info = PngInfo()
    info.add_text(masks.RECIPE_MARKER, "1")
    info.add_text(masks.HARD_MARKER, "1")
    Image.new("L", (600, 800), 255).save(folder / "subject-masklabel.png", pnginfo=info)
    with pytest.raises(ValueError, match="lost its alpha channel"):
        mp.build([{"folder": str(folder), "fused": "subject", "out": str(tmp_path / "out"), "index": 1}],
                 log=lambda _: None)
