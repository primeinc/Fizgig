"""Sequence Studio spike contracts, independent of GPU/model loading.

Source images remain unchanged. Indexed guides are pixel-frame coordinates,
not VAE token offsets. Only the experimental caller supplies frame_index.
"""
from pathlib import Path
import json
import os
import re

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".avif"}
MAX_CAPTION_IMAGES = 8


def caption_inputs(body, upload_root):
    """Validate the ordered set of images supplied to the existing caption worker."""
    if not isinstance(body, dict):
        raise ValueError("Sequence caption request must be a JSON object.")
    paths = body.get("paths")
    if not isinstance(paths, list) or not 1 <= len(paths) <= MAX_CAPTION_IMAGES:
        raise ValueError("Choose between one and eight images for a caption request.")
    root = Path(upload_root).resolve()
    out = []
    for path in paths:
        if not isinstance(path, str) or not path:
            raise ValueError("Invalid image path.")
        try:
            p = Path(path).resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            raise ValueError("An uploaded image is missing; upload it again.") from exc
        if not p.is_relative_to(root) or not p.is_file() or p.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError("Sequence captioning requires an uploaded image.")
        out.append(str(p))
    instruction = body.get("instruction")
    if not isinstance(instruction, str) or not instruction.strip() or len(instruction) > 12000:
        raise ValueError("Enter a caption instruction of at most 12000 characters.")
    tokens = body.get("max_tokens", 384)
    if type(tokens) is not int or not 64 <= tokens <= 2048:
        raise ValueError("Caption token limit must be an integer from 64 to 2048.")
    return out, instruction.strip(), tokens


def result_path(job_dir, request_id):
    if not isinstance(request_id, str) or not re.fullmatch(r"[0-9a-f]{32}", request_id):
        raise ValueError("Invalid sequence caption request ID.")
    return Path(job_dir) / "sequence-results" / (request_id + ".json")


def write_result(path, result):
    """Publish a complete result; never write caption sidecars next to images."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)
    os.replace(tmp, p)


def read_result(job_dir, request_id):
    p = result_path(job_dir, request_id)
    try:
        with p.open(encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def indexed_guides(spec, frames, ref_mode):
    """Validate explicit guides and distinguish reference slots from time anchors.

    Returns (pixel_index or None, spec) in supplied order. None is a visual
    reference, never a temporal anchor. Reject malformed/missing guides rather
    than silently rendering without them.
    """
    if type(frames) is not int or frames < 1:
        raise ValueError("Invalid clip length.")
    if not isinstance(spec, list) or not spec:
        raise ValueError("Sequence guides must be a nonempty list.")
    seen, refs, entries = set(), set(), []
    for k in spec:
        if not isinstance(k, dict) or not isinstance(k.get("path"), str) or not os.path.isfile(k["path"]) or Path(k["path"]).suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError("A sequence guide image is missing; upload it again.")
        if "frame_index" in k:
            idx = k["frame_index"]
            if type(idx) is not int or not 0 <= idx < frames:
                raise ValueError("Anchor index must be an integer inside the requested clip.")
            if idx in seen:
                raise ValueError("Two anchors cannot occupy the same output frame.")
            seen.add(idx)
        else:
            idx = None
            slot = k.get("slot")
            if not ref_mode or slot not in ("ref1", "ref2") or slot in refs:
                raise ValueError("Visual references require distinct ref1/ref2 slots and the reference checkpoint.")
            refs.add(slot)
        entries.append((idx, k))
    if not seen:
        raise ValueError("At least one temporal guide is required.")
    return entries
