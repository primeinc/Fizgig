"""Weighted SAM recipe contracts; synthetic segmenter, real PNGs, actual dataset/cache and loss paths."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from fizgig.dataset import mask_recipe as R, masks, sammask
from fizgig.families.driver import weighted_loss, picture_losses, with_prior


class FakeSAM:
    def __init__(self):
        self.calls = []

    def masks(self, image, prompts):
        self.calls.append(list(prompts))
        h, w = image.shape[:2]
        for p in prompts:
            m = np.zeros((h, w), bool)
            if p == "person":
                m[:, :3*w//4] = True
            elif p == "face":
                m[:h//2, :w//2] = True
            elif p == "coat":
                m[h//2:, :w//2] = True
            elif p == "necklace":
                m[h//2:h//2+2, w//4:w//2] = True
            else:
                continue
            yield {"prompt": p, "score": .9, "box": [0, 0, w, h], "mask": m}


def recipe(**kw):
    return R.normalize({**R.DEFAULT, **kw})


def test_strengths_overlap_and_deduplicate_inference():
    seg = FakeSAM()
    pic = Image.new("RGB", (32, 32), "red")
    r = recipe(include=[{"prompt": "person", "strength": .6}, {"prompt": "face", "strength": 1},
                        {"prompt": "person", "strength": .2}],
               exclude=[{"prompt": "coat", "strength": .5}])
    m, hard, redact, detected, _ = sammask.picture_details(seg, pic, r)
    assert m[2, 2] == 1 and m[24, 2] == pytest.approx(.3) and m[24, 20] == pytest.approx(.6)
    assert m[24, 30] == 0 and not hard.any() and not redact.any()
    assert seg.calls == [["person", "face", "coat"]]
    assert detected["person"]["scores"] == [.9]
    r["include"][0]["strength"] = .2
    m2, *_ = sammask.picture_details(seg, pic, r)
    assert m2[24, 2] == pytest.approx(.1)
    assert len(seg.calls) == 1  # same pixels + model + prompts, slider only
    r["include"].append({"prompt": "missing", "strength": 1})
    sammask.picture_details(seg, pic, r)
    assert seg.calls[-1] == ["missing"]  # new phrase only
    pic.putpixel((0, 0), (0, 0, 0))
    sammask.picture_details(seg, pic, r)
    assert len(seg.calls) == 3  # changed source pixels


def test_all_full_strength_matches_boolean_mask():
    seg = FakeSAM()
    img = Image.new("RGB", (32, 32))
    m, _ = sammask.picture_mask(seg, img, ["person", "face"], ["coat"])
    want = np.zeros((32, 32), bool)
    want[:, :24] = True
    want[16:, :16] = False
    np.testing.assert_array_equal(m, want)


def test_recipe_storage_and_preset_copy(tmp_path, monkeypatch):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    monkeypatch.setattr(R, "preset_dir", lambda: str(tmp_path / "presets"))
    r = recipe(include=[{"prompt": "person", "strength": .35}], redact=[{"prompt": "necklace"}])
    assert R.read_recipe(a) is None
    assert R.save_recipe(a, r) == R.read_recipe(a)
    assert R.read_recipe(b) is None
    assert R.save_preset("Identity", r)
    assert not R.save_preset("Identity", recipe())
    assert R.presets() == ["Identity"]
    copy = R.load_preset("Identity")
    copy["include"][0]["strength"] = .8
    R.save_recipe(b, copy)
    assert R.read_recipe(a)["include"][0]["strength"] == .35
    assert R.load_preset("Identity")["include"][0]["strength"] == .35
    assert R.read_recipe(b)["include"][0]["strength"] == .8
    R.delete_preset("Identity")
    assert R.presets() == []
    assert not list(a.glob("*.tmp"))
    for name in ("../escape", "CON", "a/b", "a\\b", ""):
        with pytest.raises(ValueError):
            R.save_preset(name, r)


@pytest.mark.parametrize("strength", [-1, 1.1, float("nan"), float("inf"), "bad"])
def test_reject_invalid_strength(strength):
    with pytest.raises(ValueError):
        recipe(include=[{"prompt": "person", "strength": strength}])


def test_hard_mask_survives_png_and_weighted_loss(tmp_path):
    img = Image.new("RGB", (32, 32))
    r = recipe(include=[{"prompt": "person", "strength": .6}], exclude=[{"prompt": "coat", "hard": True}])
    m, hard, _, _, _ = sammask.picture_details(FakeSAM(), img, r)
    p = tmp_path / "p-masklabel.png"
    masks.save_recipe_mask(p, m, hard)
    assert masks.recipe_mask(p)
    assert masks.hard_mask(p).getpixel((2, 24)) == 255
    assert masks.read_mask(p).getpixel((2, 24)) == 0
    lm = masks.load_mask(str(p), (32, 32), (32, 32), (4, 4))
    assert np.isneginf(lm[3, 0])
    w = masks.mask_weight(torch.tensor([[.6, 0, -float("inf")]]), .1)
    assert w[0, 1] == pytest.approx(.1) and torch.isneginf(w[0, 2])
    errors = torch.tensor([[1., 2., 9000.]], requires_grad=True)
    prior_errors = torch.tensor([[4., 3., 9000.]], requires_grad=True)
    loss = weighted_loss(errors, w)
    total = with_prior(loss, SimpleNamespace(weight=1), torch.zeros(1), prior_errors, w)
    assert torch.isfinite(total)
    total.backward()
    assert errors.grad[0, 2] == prior_errors.grad[0, 2] == 0
    assert torch.allclose(picture_losses(errors.detach(), w), loss[None])
    # Families which average latent patches must conservatively exclude any patch touching a hard cell.
    patch = torch.tensor([[[.9, -float("inf")], [.8, .7]]]).mean(-1)
    assert weighted_loss(torch.tensor([[99999., 2.]]), patch) == 2


def test_small_nonempty_mask_and_explicit_zero(tmp_path):
    p = tmp_path / "p-masklabel.png"
    m = np.zeros((32, 32), np.float32)
    m[0, 0] = .05
    masks.save_recipe_mask(p, m)
    assert masks.mask_problem(p, (32, 32)) == ""
    assert not masks.recipe_mask_empty(p)
    masks.save_recipe_mask(p, np.zeros_like(m))
    assert masks.mask_problem(p, (32, 32)) == ""
    assert masks.recipe_mask_empty(p)


def test_redaction_is_new_dataset_with_no_old_captions(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    im = Image.new("RGBA", (32, 32), (200, 80, 100, 10))
    im.save(src / "photo.png")
    (src / "photo.txt").write_text("necklace", encoding="utf-8")
    original = (src / "photo.png").read_bytes()
    r = recipe(include=[], redact=[{"prompt": "necklace"}],
               redaction={"color": "#123456", "padding": 1, "exclude_loss": True})
    seg = FakeSAM()
    masks.STOP.clear()
    c = sammask._make_folder(seg, str(src), [], [], True, None, None, lambda s: None, recipe=r)
    dest = Path(c["output_folder"])
    assert dest.parent == src.parent and dest != src and c["made"] == 1
    assert (src / "photo.png").read_bytes() == original
    assert (src / "photo.txt").read_text() == "necklace"
    assert not (dest / "photo.txt").exists()
    out = np.asarray(Image.open(dest / "photo.png"))
    assert tuple(out[16, 8]) == (0x12, 0x34, 0x56, 255)
    assert tuple(out[0, 0]) == (200, 80, 100, 10)
    assert masks.hard_mask(dest / "photo-masklabel.png").getpixel((8, 16)) == 255
    assert R.read_recipe(dest) == r
    assert not list(tmp_path.glob(".fizgig-redacting-*"))
    assert not (src / "photo-masklabel.png").exists()
    assert R.redaction_info(dest) == {"source_folder": str(src)}
    with pytest.raises(ValueError, match="original source dataset"):
        sammask._make_folder(seg, str(dest), [], [], True, None, None, lambda *a: None, recipe=r)
    (dest / R.REDACTION_FILENAME).write_text("{broken")
    assert R.redaction_info(dest) == {"source_folder": ""}
    with pytest.raises(ValueError, match="original source dataset"):
        R.require_source(dest)


def test_cancel_redaction_does_not_publish_partial_dataset(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    for name in ("a", "b"):
        Image.new("RGB", (32, 32)).save(src / (name + ".png"))
    class StopAfterFirst(FakeSAM):
        def masks(self, image, prompts):
            yield from super().masks(image, prompts)
            masks.STOP.set()
    r = recipe(redact=[{"prompt": "necklace"}])
    masks.STOP.clear()
    try:
        c = sammask._make_folder(StopAfterFirst(), str(src), [], [], True, None, None, lambda s: None, recipe=r)
        assert c["stopped"] == (1, 2)
        assert not c.get("output_folder")
        assert sorted(x.name for x in tmp_path.iterdir()) == ["src"]
    finally:
        masks.STOP.clear()


def test_preview_inspection_does_not_change_saved_mask(tmp_path):
    p = tmp_path / "p.png"
    Image.new("RGB", (32, 32)).save(p)
    r = recipe(include=[{"prompt": "person", "strength": .4}], exclude=[{"prompt": "coat", "strength": .5}])
    seg = FakeSAM()
    first = sammask._preview_recipe(seg, [p], r, 32, "combined", None, None, None, None)[0]
    raw = sammask._preview_recipe(seg, [p], r, 32, "raw", "include", 0, None, None)[0]
    weighted = sammask._preview_recipe(seg, [p], r, 32, "weighted", "include", 0, None, None)[0]
    assert raw["image"].getpixel((0, 0)) == 255
    assert weighted["image"].getpixel((0, 0)) == 102
    assert first["image"].getpixel((0, 0)) == 102
    assert first["image"].getpixel((2, 20)) == 51
    assert len(seg.calls) == 1
    assert raw["layers"][0]["instances"] == 1
    assert sorted(x.name for x in tmp_path.iterdir()) == ["p.png"]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_all_hard_grid_has_finite_zero_loss(dtype):
    se = torch.ones(2, 4, dtype=dtype, requires_grad=True)
    w = torch.full((2, 4), -float("inf"), dtype=dtype)
    loss = weighted_loss(se, w)
    assert loss == 0 and torch.isfinite(loss)
    assert torch.equal(picture_losses(se, w), torch.zeros(2))
    loss.backward()
    assert torch.equal(se.grad, torch.zeros_like(se))


def test_real_dataset_skips_empty_and_loads_hard_mask(tmp_path, monkeypatch):
    from fizgig.dataset import image_dataset as ids
    from fizgig.families.registry import get as get_family
    folder, cache = tmp_path / "data", tmp_path / "cache"
    folder.mkdir()
    cache.mkdir()
    from fizgig.families.cache import save_latents, save_cond
    desc = get_family("klein")
    arch = desc.arch_id
    for name in ("empty", "hard", "plain", "projected"):
        Image.new("RGB", (256, 256)).save(folder / f"{name}.png")
        (folder / f"{name}.txt").write_text("subject")
        item = ids.ItemInfo(str(folder / f"{name}.png"), "subject", (256, 256), (256, 256),
                            latent_cache_path=str(cache / f"{name}_0256x0256_{arch}.safetensors"))
        item.text_encoder_output_cache_path = str(cache / f"{name}_{arch}_te.safetensors")
        side = 256 // desc.spatial_factor
        save_latents(desc, item, torch.ones(128, side, side))
        save_cond(desc, item, {"ctx_vec": torch.zeros(4, 16)})
        assert ids.ImageDataset.latent_cache_matches_reso(item.latent_cache_path, (256, 256), arch) is True
    masks.save_recipe_mask(folder / "empty-masklabel.png", np.zeros((256, 256), np.float32))
    hard = np.zeros((256, 256), bool)
    hard[:128] = True
    masks.save_recipe_mask(folder / "hard-masklabel.png", np.ones((256, 256), np.float32), hard)
    # A nonempty pixel mask can become entirely excluded on the latent grid.
    every_cell = np.zeros_like(hard)
    every_cell[::desc.spatial_factor, ::desc.spatial_factor] = True
    masks.save_recipe_mask(folder / "projected-masklabel.png", np.ones((256, 256), np.float32), every_cell)

    def dataset():
        return ids.ImageDataset(resolution=(256, 256), caption_extension=".txt", batch_size=1,
                                num_repeats=1, enable_bucket=True, bucket_no_upscale=True,
                                image_directory=str(folder), cache_directory=str(cache), architecture=arch)

    monkeypatch.setattr(ids.ImageDataset, "loss_masks", False)
    with pytest.raises(ValueError, match="enable masked training"):
        dataset().prepare_for_training()
    monkeypatch.setattr(ids.ImageDataset, "loss_masks", True)
    ds = dataset()
    ds.prepare_for_training()
    bm = ds.batch_manager
    keys = {it.item_key for bucket in bm.buckets.values() for it in bucket}
    assert keys == {"hard", "plain"}
    batches = [bm[i] for i in range(len(bm))]
    hard_batch = next(b for b in batches if "hard" in b["item_keys"])
    assert torch.isneginf(hard_batch["loss_mask"]).any()
    (folder / "hard-masklabel.png").unlink()
    with pytest.raises(ValueError, match="hard exclusion disappeared"):
        for i in range(len(bm)):
            bm[i]


def test_single_hard_pixel_survives_downsampling(tmp_path):
    p = tmp_path / "tiny-masklabel.png"
    hard = np.zeros((1024, 1024), bool)
    hard[400, 400] = True
    masks.save_recipe_mask(p, np.ones(hard.shape, np.float32), hard)
    out = masks.load_mask(str(p), (1024, 1024), (32, 32), (4, 4))
    assert np.isneginf(out[1, 1])
    assert np.isneginf(out).sum() == 1
    shrunk = masks.resize_hard_mask(masks.hard_mask(p), (8, 8))
    assert np.count_nonzero(np.asarray(shrunk)) == 1
    assert np.asarray(shrunk)[3, 3] == 255
    out = masks.load_mask(str(p), (32, 32), (32, 32), (4, 4))
    assert np.isneginf(out[1, 1]) and np.isneginf(out).sum() == 1
