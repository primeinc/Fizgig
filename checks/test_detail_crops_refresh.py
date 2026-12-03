"""Detail crops follow their picture's mask, and a picture replaced by one too small for the crop leaves nothing of its
old crop behind (both reported by @mabseyuk)."""
import os
import time

import numpy as np
import pytest
from PIL import Image

from fizgig.dataset import detail_crops
from fizgig.dataset.masks import MASK_SUFFIX


def _crops(folder, mp):
    return detail_crops.size_dir(folder, mp)


def _setup(tmp_path, mp=0.25):
    s = detail_crops.side(mp)
    Image.fromarray(np.random.default_rng(0).integers(0, 255, (s * 2, s * 2, 3), dtype=np.uint8)).save(tmp_path / "a.png")
    Image.new("L", (s * 2, s * 2), 255).save(tmp_path / f"a{MASK_SUFFIX}.png")
    detail_crops.make(str(tmp_path), mp, log=lambda t: None)
    out = _crops(str(tmp_path), mp)
    (open(os.path.join(out, "a.txt"), "w")).write("zwxem, a crop")
    return s, out


def _later(path):
    t = os.path.getmtime(path) + 5
    os.utime(path, (t, t))


def test_an_edited_mask_remakes_the_mask_crop_and_keeps_the_caption(tmp_path):
    s, out = _setup(tmp_path)
    Image.new("L", (s * 2, s * 2), 0).save(tmp_path / f"a{MASK_SUFFIX}.png")
    _later(tmp_path / f"a{MASK_SUFFIX}.png")
    detail_crops.make(str(tmp_path), 0.25, log=lambda t: None)
    assert np.asarray(Image.open(os.path.join(out, "a-masklabel.png"))).max() == 0
    assert open(os.path.join(out, "a.txt")).read() == "zwxem, a crop"         # same crop: its caption still fits


def test_a_deleted_mask_removes_the_mask_crop(tmp_path):
    _s, out = _setup(tmp_path)
    os.remove(tmp_path / f"a{MASK_SUFFIX}.png")
    detail_crops.make(str(tmp_path), 0.25, log=lambda t: None)
    assert not os.path.exists(os.path.join(out, "a-masklabel.png"))
    assert os.path.exists(os.path.join(out, "a.png"))


def test_a_picture_now_too_small_leaves_no_crop(tmp_path):
    s, out = _setup(tmp_path)
    Image.new("RGB", (s // 2, s // 2), (9, 9, 9)).save(tmp_path / "a.png")
    _later(tmp_path / "a.png")
    detail_crops.make(str(tmp_path), 0.25, log=lambda t: None)
    for n in ("a.png", "a-masklabel.png", "a.txt"):
        assert not os.path.exists(os.path.join(out, n)), n


def test_recipe_crops_preserve_weights_hard_cells_and_actual_source(tmp_path):
    import json
    from fizgig.dataset import masks
    s, out = _setup(tmp_path)
    # An archived picture may have different geometry; don't apply a newly generated mask to it.
    originals = tmp_path / "originals"
    originals.mkdir()
    Image.new("RGB", (s * 4, s * 4), "magenta").save(originals / "a.png")
    hard = np.zeros((s * 2, s * 2), bool)
    hard[:, ::2] = True
    mask = tmp_path / "a-masklabel.png"
    masks.save_recipe_mask(mask, np.full(hard.shape, 0.6, np.float32), hard)
    _later(mask)
    detail_crops.make(str(tmp_path), 0.25, log=lambda t: None)
    man = json.load(open(os.path.join(out, detail_crops.MANIFEST)))
    x, y, side = man["a"]["box"]
    actual = np.asarray(Image.open(tmp_path / "a.png"))
    np.testing.assert_array_equal(np.asarray(Image.open(os.path.join(out, "a.png"))),
                                  actual[y:y+side, x:x+side])
    crop = os.path.join(out, "a-masklabel.png")
    assert masks.recipe_mask(crop)
    np.testing.assert_array_equal(np.asarray(masks.hard_mask(crop)) > 0, hard[y:y+side, x:x+side])
    assert np.asarray(masks.read_mask(crop)).max() == 153
    masks.save_recipe_mask(mask, np.zeros(hard.shape, np.float32))
    _later(mask)
    detail_crops.make(str(tmp_path), 0.25, log=lambda t: None)
    assert masks.recipe_mask_empty(crop)


@pytest.mark.parametrize("damaged", ["unidentified", "truncated"])
def test_unreadable_ordinary_mask_keeps_crop_and_removes_stale_mask(tmp_path, damaged):
    from fizgig.dataset import masks
    _s, out = _setup(tmp_path)
    path = tmp_path / "a-masklabel.png"
    if damaged == "unidentified":
        path.write_bytes(b"not an image")
    else:
        # Preserve a readable PNG header but truncate the pixel stream.
        data = path.read_bytes()
        pos = data.index(b"IDAT") + 4
        path.write_bytes(data[:pos + 3])
        assert not masks.recipe_mask(path)
        with pytest.raises(OSError):
            masks.read_mask(path)
    _later(path)
    logs = []
    detail_crops.make(str(tmp_path), 0.25, log=logs.append)
    assert os.path.isfile(os.path.join(out, "a.png"))
    assert not os.path.exists(os.path.join(out, "a-masklabel.png"))
    assert any("can't read mask" in msg for msg in logs)
    # Repairing the original mask must recreate the derived one.
    Image.new("L", (_s * 2, _s * 2), 255).save(path)
    _later(path)
    detail_crops.make(str(tmp_path), 0.25, log=lambda _: None)
    assert os.path.isfile(os.path.join(out, "a-masklabel.png"))


def test_known_generated_hard_mask_corruption_is_not_ignored(tmp_path):
    from PIL.PngImagePlugin import PngInfo
    from fizgig.dataset import masks
    s, _out = _setup(tmp_path)
    info = PngInfo()
    info.add_text(masks.RECIPE_MARKER, "1")
    info.add_text(masks.HARD_MARKER, "1")
    path = tmp_path / "a-masklabel.png"
    Image.new("L", (s * 2, s * 2), 255).save(path, pnginfo=info)
    _later(path)
    with pytest.raises(ValueError, match="lost its alpha channel"):
        detail_crops.make(str(tmp_path), 0.25, log=lambda _: None)
