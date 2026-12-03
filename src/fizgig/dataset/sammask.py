"""Masks from words for masked training: Meta's SAM 3.1 (fizgig/sam3, ported from ComfyUI), as an alternative to
the person finder in automask.py. "Mask these" is a few short phrases ("person", "hair", "the dog"); each picture's
mask is everything they find, less what "Leave these out" finds ("glasses", "the phone").

The model is ComfyUI's single file (Comfy-Org/sam3.1, 1.75 GB), downloaded once into Fizgig's models folder from the
masks card. It runs on the GPU when there is one (a fraction of a second a picture), on the CPU otherwise (several seconds)."""
import hashlib
import os
import shutil
import tempfile
import threading
import time
import uuid
from collections import OrderedDict

import numpy as np
from PIL import Image

from fizgig.dataset.automask import pictures
from fizgig.dataset.masks import MASK_SUFFIX, mask_for, save_recipe_mask
from fizgig.dataset import mask_recipe as recipes
from fizgig.utils.image import flatten
from fizgig.utils.upright import upright
from fizgig.utils import hf_public

REPO, FILE = "Comfy-Org/sam3.1", "checkpoints/sam3.1_multiplex_fp16.safetensors"
NAME = os.path.basename(FILE)
SIZE_GB = 1.75
IDLE_UNLOAD = 120                         # seconds the loaded model waits for the next preview or run

_lock = threading.Lock()
_use = threading.Lock()                  # one preview or mask run on the model at a time
_loaded = {"path": None, "seg": None, "used": 0.0}
_fetch = {"state": "", "error": "", "at": 0.0}


def split_words(text):
    """'person, hair' -> ['person', 'hair']: commas or new lines between phrases."""
    return [p.strip() for p in str(text or "").replace("\n", ",").split(",") if p.strip()]


def find_model(models_dir):
    """The downloaded SAM 3.1 file in the models folder, or "" before the download."""
    p = os.path.join(models_dir, NAME)
    return p if os.path.isfile(p) else ""


def download(models_dir):
    """Fetch the file into the models folder on a worker thread; fetch_state() follows it."""
    with _lock:
        if _fetch["state"] == "running":
            return
        _fetch.update(state="running", error="", at=time.time())

    def work():
        try:
            got = hf_public.download(repo_id=REPO, filename=FILE, local_dir=models_dir)
            dest = os.path.join(models_dir, NAME)
            if os.path.normcase(os.path.abspath(got)) != os.path.normcase(os.path.abspath(dest)):
                os.replace(got, dest)              # from the repo's checkpoints/ subfolder to the models folder
            with _lock:
                _fetch.update(state="done", at=time.time())
        except Exception as e:
            with _lock:
                _fetch.update(state="failed", error=hf_public.friendly_error(e), at=time.time())
    threading.Thread(target=work, daemon=True).start()


def fetch_state(models_dir):
    """{"state", "error", "gb", "of"}: how the download is going (gb arrived, from hf_hub_download's part file)."""
    with _lock:
        st = dict(_fetch)
    gb = 0.0
    if st["state"] == "running":
        d = os.path.join(models_dir, ".cache", "huggingface", "download", os.path.dirname(FILE))
        try:
            gb = max((os.path.getsize(os.path.join(d, n)) for n in os.listdir(d) if n.endswith(".incomplete")),
                     default=0) / 2 ** 30
        except OSError:
            pass
    return {"state": st["state"], "error": st["error"], "gb": round(gb, 2), "of": SIZE_GB}


_model_digests = {}


def _model_digest(path):
    st = os.stat(path)
    key = (os.path.abspath(path), st.st_size, st.st_mtime_ns)
    if key not in _model_digests:
        digest = hashlib.sha256()
        with open(path, "rb") as model_file:
            for chunk in iter(lambda: model_file.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        if len(_model_digests) >= 4:
            _model_digests.clear()
        _model_digests[key] = digest.hexdigest()
    return _model_digests[key]


class _LazySegmenter:
    """A cached preview can be recomposed even after the GPU model has unloaded."""
    def __init__(self, path, log=print):
        self.path, self.log = path, log
        self._fizgig_cache_key = _model_digest(path)

    def masks(self, arr, prompts):
        return segmenter(self.path, self.log).masks(arr, prompts)


def segmenter(path, log=print):
    """The loaded model, kept a couple of minutes for the next preview or run, then freed."""
    st = os.stat(path)
    stamp = (os.path.abspath(path), st.st_size, st.st_mtime_ns)
    with _lock:
        if _loaded["seg"] is not None and _loaded.get("stamp") == stamp:
            _loaded["used"] = time.time()
            return _loaded["seg"]
    import torch
    from fizgig.sam3.segment import SAM3Segmenter
    unload()
    log("Loading SAM 3.1 ...\n")
    cuda = torch.cuda.is_available()
    seg = SAM3Segmenter(path, device="cuda" if cuda else "cpu", dtype=torch.float16 if cuda else torch.float32)
    # A content digest identifies the actual weights, not merely their filename.
    seg._fizgig_cache_key = _model_digest(path)
    with _lock:
        _loaded.update(path=path, stamp=stamp, seg=seg, used=time.time())
    threading.Thread(target=_unload_when_idle, daemon=True).start()
    return seg


def _unload_when_idle():
    while True:
        time.sleep(15)
        with _lock:
            if _loaded["seg"] is None:
                return
            if time.time() - _loaded["used"] < IDLE_UNLOAD or _use.locked():
                continue
        unload()
        return


def unload():
    with _lock:
        seg, _loaded["seg"], _loaded["path"] = _loaded["seg"], None, None
    if seg is not None:
        del seg
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()



# Compact, byte-bounded LRU: model digest + original upright RGB pixels + unique prompt.
# The existing model's threshold/refine/max_each defaults are part of this cache contract.
_CACHE_LIMIT = 64 * 1024 * 1024
_cache = OrderedDict()
_cache_bytes = 0


def _cached_found(seg, arr, prompts):
    global _cache_bytes
    shape = tuple(arr.shape[:2])
    pixels = hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()
    key = getattr(seg, "_fizgig_cache_key", None)
    if key is None:
        key = seg._fizgig_cache_key = uuid.uuid4().hex  # lightweight fake/injected segmenters
    prefix = (key, shape, pixels, 0.5, 2, None)
    missing, result = [], {}
    for prompt in prompts:
        k = prefix + (prompt,)
        if k in _cache:
            _cache.move_to_end(k)
            result[prompt] = _cache[k][0]
        else:
            missing.append(prompt)
    if missing:
        packed = {p: [] for p in missing}
        with _lock:
            _loaded["used"] = time.time()
        for found in seg.masks(arr, missing):
            prompt = found["prompt"]
            if prompt in packed:
                packed[prompt].append((float(found["score"]), found.get("box"),
                                       np.packbits(np.asarray(found["mask"], bool).reshape(-1))))
        for p, entries in packed.items():
            result[p] = entries
            size = 128 + sum(m.nbytes + 128 for _, _, m in entries)
            if size <= _CACHE_LIMIT:
                while _cache and _cache_bytes + size > _CACHE_LIMIT:
                    _, (_, old_size) = _cache.popitem(last=False)
                    _cache_bytes -= old_size
                _cache[prefix + (p,)] = (entries, size)
                _cache_bytes += size
    return [{"prompt": p, "score": score, "box": box,
             "mask": np.unpackbits(bits, count=shape[0] * shape[1]).reshape(shape).astype(bool)}
            for p in prompts for score, box, bits in result[p]]


def _subject_outline(img, found, subject, detector):
    own = None
    note = ""
    if subject is not None and detector is not None:
        faces = [f.bbox for f in (detector.detect_from_pil(img) or [])]
        if len(faces) > 1:
            embed, bases = subject
            scores = []
            for x1, y1, x2, y2 in faces:
                pw, ph = (x2 - x1) * 0.6, (y2 - y1) * 0.6
                crop = img.crop((max(0, int(x1 - pw)), max(0, int(y1 - ph)),
                                 min(img.width, int(x2 + pw)), min(img.height, int(y2 + ph))))
                v = embed(crop)
                scores.append(-1.0 if v is None else float(np.mean(
                    [np.dot(v, b) / (np.linalg.norm(v) * np.linalg.norm(b) + 1e-8) for b in bases])))
            best = int(np.argmax(scores))
            x1, y1, x2, y2 = (int(v) for v in faces[best])
            people = [f["mask"] for f in found if f["prompt"] == "person"]
            # the person most over the matching face: their outline bounds the mask
            cover = [p[max(0, y1):max(0, y2), max(0, x1):max(0, x2)].mean() if p.size else 0 for p in people]
            if people and max(cover) > 0:
                import cv2
                own = cv2.dilate(people[int(np.argmax(cover))].astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
                note = f" (kept 1 of {len(faces)} people: the best match, {scores[best] * 100:.0f}%)"
    return own, note


def _legacy_recipe(include, exclude):
    return recipes.normalize({"include": include, "exclude": exclude})


def picture_details(seg, img, recipe, subject=None, detector=None):
    arr = np.asarray(flatten(img))
    prompts = recipes.prompts(recipe)
    if subject is not None and detector is not None and "person" not in prompts:
        prompts.append("person")
    found = _cached_found(seg, arr, prompts)
    shape = arr.shape[:2]
    own, note = _subject_outline(flatten(img), found, subject, detector)
    detected = recipes.layers(found, shape)
    m, hard, redact = recipes.compose(recipe, detected, shape, own)
    return m, hard, redact, detected, note


def picture_mask(seg, img, include, exclude, subject=None, detector=None):
    """Compatibility at the original public call boundary, one weighted compositor."""
    m, _, _, _, note = picture_details(seg, img, _legacy_recipe(include, exclude), subject, detector)
    return m, note


def make_folder(folder, include, exclude, path, *, overwrite=False, subject=None, detector=None, log=print,
                recipe=None):
    recipe = recipes.normalize(recipe) if recipe is not None else _legacy_recipe(include, exclude)
    with _use:
        return _make_folder(_LazySegmenter(path, log), folder, include, exclude, overwrite, subject, detector, log,
                            recipe=recipe)


def _make_folder(seg, folder, include, exclude, overwrite, subject, detector, log, recipe=None):
    from fizgig.dataset.masks import stop_here
    from fizgig.dataset.prep import load_image, atomic_png_save
    recipe = recipes.normalize(recipe) if recipe is not None else _legacy_recipe(include, exclude)
    recipes.require_source(folder)
    counts = {"made": 0, "kept": 0, "skipped": 0, "no_person": 0}
    pics = pictures(folder)
    if not pics:
        raise ValueError("No still pictures in the training folder")
    stems = [os.path.splitext(os.path.basename(p))[0].casefold() for p in pics]
    if len(set(stems)) != len(stems):
        raise ValueError("Images with the same filename stem share a mask; rename them first.")
    derived = recipes.needs_derived(recipe)
    staging = None
    dest = folder
    if derived:
        # A fresh sibling keeps originals, stale captions and old latent caches OUT of the new training set.
        folder = os.path.abspath(folder)
        parent = os.path.dirname(folder)
        dest = os.path.join(parent, os.path.basename(folder) + "_redacted_" + uuid.uuid4().hex[:10])
        staging = tempfile.mkdtemp(prefix=".fizgig-redacting-", dir=parent)
    try:
        for i, p in enumerate(pics, 1):
            if stop_here(i, len(pics), counts):
                break
            name = os.path.basename(p)
            stem = os.path.splitext(name)[0]
            out = os.path.join(staging or folder, stem + MASK_SUFFIX + ".png")
            old = mask_for(p) if not derived else None
            if old and not overwrite:
                counts["kept"] += 1
                continue
            try:
                img = load_image(p)
            except Exception as e:
                if derived:
                    raise ValueError(f"{name}: cannot be redacted ({e})") from e
                log(f"  {name}: can't be read ({e}) - skipped\n")
                counts["skipped"] += 1
                continue
            m, hard, redact, layers, note = picture_details(seg, img, recipe, subject, detector)
            if derived:
                for row in recipe["redact"]:
                    p_name = row["prompt"]
                    if not layers.get(p_name, {}).get("scores"):
                        log(f"  {name}: redaction prompt {p_name!r} did not match; inspect this image\n")
                output_img = Image.fromarray(recipes.redacted_pixels(img, redact, recipe["redaction"]["color"]))
                atomic_png_save(output_img, os.path.join(staging, stem + ".png"))
            # Preserve explicit zero masks rather than falling back to unmasked learning.
            save_recipe_mask(out, m, hard)
            if old and os.path.normcase(old) != os.path.normcase(out):
                os.remove(old)
            if not np.any(np.rint(m * 255)):
                counts["no_person"] += 1
                log(f"  {name}: no positive mask weight; skipped in masked training{note}\n")
            counts["made"] += 1
            log(f"  {name} -> {os.path.basename(out)}{note}\n")
            if i % 20 == 0:
                log(f"{i} of {len(pics)} pictures\n")
        if derived and not counts.get("stopped"):
            recipes.save_recipe(staging, recipe)
            recipes.save_redaction(staging, folder, recipe)
            os.rename(staging, dest)
            staging = None
            counts["output_folder"] = dest
            log(f"Redacted training dataset: {dest}\nCaption the NEW folder before training; original captions were not copied.\n")
        return counts
    finally:
        if staging is not None:
            shutil.rmtree(staging)


def point(img, x, y, path):
    """The mask editor's SAM click: the object at (x, y) of the upright picture `img` (PIL) -> bool (H, W)."""
    if not _use.acquire(blocking=False):
        raise ValueError("Masks are being made now. Wait for them to finish.")
    try:
        return segmenter(path).point_mask(np.asarray(img), [(float(x), float(y), 1)])
    finally:
        _use.release()


def preview_pictures(folder, shown=(), n=2):
    """(n random pictures not in `shown` - the names already previewed this round, the names that start the next
    round). When fewer than n are left, those go first and the rest come from a fresh round; the second list is then
    the fresh round's so far, else None."""
    import random
    pics = pictures(folder)
    seen = {s.lower() for s in shown}
    left = [p for p in pics if os.path.basename(p).lower() not in seen]
    if len(left) >= min(n, len(pics)):
        return random.sample(left, min(n, len(left))), None
    fill = random.sample([p for p in pics if p not in left], min(n, len(pics)) - len(left))
    return left + fill, [os.path.basename(p) for p in fill]


def preview(folder, include, exclude, path, shown=(), n=2, side=320):
    """Original public preview contract; all mask composition now goes through the recipe path."""
    shots, fresh = preview_recipe(folder, _legacy_recipe(include, exclude), path, shown=shown, n=n, side=side,
                                  view="combined_overlay")
    return [(p["name"], p["image"], p["cover"]) for p in shots], fresh


def preview_recipe(folder, recipe, path, shown=(), names=None, n=2, side=320, view="combined",
                   kind=None, index=None, subject=None, detector=None):
    recipes.require_source(folder)
    if not _use.acquire(blocking=False):
        raise ValueError("Masks are being made now. Wait for them to finish.")
    try:
        if names is None:
            pics, fresh = preview_pictures(folder, shown, n)
        else:
            allowed = {os.path.basename(p): p for p in pictures(folder)}
            if not isinstance(names, list) or not 1 <= len(names) <= n or any(p not in allowed for p in names):
                raise ValueError("Unknown preview pictures")
            pics, fresh = [allowed[p] for p in names], None
        return _preview_recipe(_LazySegmenter(path), pics, recipes.normalize(recipe), side, view, kind, index,
                               subject, detector), fresh
    finally:
        _use.release()


def _preview(seg, pics, include, exclude, side):
    """Existing call boundary, backed by the weighted preview compositor."""
    shots = _preview_recipe(seg, pics, _legacy_recipe(include, exclude), side, "combined_overlay",
                            None, None, None, None)
    return [(p["name"], p["image"], p["cover"]) for p in shots]


def _preview_recipe(seg, pics, recipe, side, view, kind, index, subject, detector):
    from fizgig.dataset.prep import load_image
    out = []
    if view not in ("combined", "combined_overlay", "raw", "weighted", "overlay", "redacted", "original"):
        raise ValueError("Unknown mask preview mode")
    row = None
    if view in ("raw", "weighted", "overlay"):
        if kind not in ("include", "exclude", "redact") or not isinstance(index, int) or not 0 <= index < len(recipe[kind]):
            raise ValueError("Choose a mask prompt to inspect")
        row = recipe[kind][index]
    for p in pics:
        img = load_image(p)
        m, hard, redact, detected, note = picture_details(seg, img, recipe, subject, detector)
        a = np.asarray(flatten(img), dtype=np.float32)
        details = []
        for k in ("include", "exclude", "redact"):
            for i, r in enumerate(recipe[k]):
                d = detected.get(r["prompt"], {})
                mask = d.get("mask")
                scores = d.get("scores", [])
                details.append({"kind": k, "index": i, "prompt": r["prompt"], "scores": scores,
                                "instances": len(scores), "cover": float(mask.mean()) if mask is not None else 0.0})
        if row is not None:
            weight = detected.get(row["prompt"], {}).get("mask", np.zeros(m.shape, bool)).astype(np.float32)
            if view != "raw":
                weight *= row.get("strength", 1.0)
            tint = np.array([90, 170, 255] if kind == "include" else [245, 110, 100], np.float32)
        else:
            weight, tint = m, np.array([90, 170, 255], np.float32)
        if view == "redacted":
            result = flatten(Image.fromarray(recipes.redacted_pixels(img, redact, recipe["redaction"]["color"])))
        elif view == "original":
            result = flatten(img)
        elif view in ("raw", "weighted", "combined"):
            result = Image.fromarray(np.rint(weight * 255).astype(np.uint8), "L")
        else:
            alpha = weight[..., None] * 0.55
            result = Image.fromarray(np.rint(a * (1 - alpha) + tint * alpha).astype(np.uint8))
        result.thumbnail((side, side))
        out.append({"name": os.path.basename(p), "image": result, "cover": float(m.mean()),
                    "hard_cover": float(hard.mean()), "redact_cover": float(redact.mean()),
                    "layers": details, "note": note})
    return out
