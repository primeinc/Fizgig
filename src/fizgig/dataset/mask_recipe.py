"""Dataset SAM recipes and weighted mask composition, independent of model inference."""
import json
import math
import os
import re
import tempfile

import numpy as np


FILENAME = "fizgig_masks.json"
REDACTION_FILENAME = "fizgig_redaction.json"
VERSION = 1
MAX_ROWS = 64
DEFAULT = {"version": VERSION, "method": "sam3.1", "person_kind": "person", "subject_only": False,
           "include": [{"prompt": "person", "strength": 1.0}], "exclude": [], "redact": [],
           "redaction": {"color": "#000000", "padding": 4, "exclude_loss": True}}


def normalize_rows(value, kind):
    """Validate structured rows; accept the old comma-separated UI values at the boundary."""
    if isinstance(value, str):
        value = [{"prompt": p.strip()} for p in value.replace("\n", ",").split(",") if p.strip()]
    if value is None:
        value = []
    if not isinstance(value, list) or len(value) > MAX_ROWS:
        raise ValueError(f"{kind}: expected at most {MAX_ROWS} prompt rows")
    out = []
    for row in value:
        if isinstance(row, str):
            row = {"prompt": row}
        if not isinstance(row, dict):
            raise ValueError(f"{kind}: invalid prompt row")
        prompt = row.get("prompt", "")
        if not isinstance(prompt, str):
            raise ValueError(f"{kind}: prompt must be text")
        prompt = prompt.strip()
        if not prompt:
            continue
        if len(prompt) > 256:
            raise ValueError(f"{kind}: prompt is too long")
        item = {"prompt": prompt}
        if kind != "redact":
            try:
                strength = float(row.get("strength", 1.0))
            except (TypeError, ValueError):
                raise ValueError(f"{kind}: invalid strength") from None
            if not math.isfinite(strength) or not 0 <= strength <= 1:
                raise ValueError(f"{kind}: strength must be between 0 and 1")
            item["strength"] = strength
            if kind == "exclude" and row.get("hard"):
                item["hard"] = True
                item["strength"] = 1.0
        out.append(item)
    return out


def normalize(value):
    if not isinstance(value, dict) or value.get("version", VERSION) != VERSION:
        raise ValueError("Unsupported mask recipe")
    redaction = value.get("redaction") or {}
    if not isinstance(redaction, dict):
        raise ValueError("Invalid redaction settings")
    color = str(redaction.get("color", "#000000"))
    if not re.fullmatch(r"#[0-9a-fA-F]{6}", color):
        raise ValueError("Redaction color must be #RRGGBB")
    try:
        raw_padding = float(redaction.get("padding", 4))
        padding = int(raw_padding)
        if raw_padding != padding:
            raise ValueError("Redaction padding must be a whole number")
    except (ValueError, TypeError, OverflowError):
        raise ValueError("Invalid redaction padding") from None
    if not 0 <= padding <= 256:
        raise ValueError("Redaction padding must be 0–256 pixels")
    method = value.get("method", "sam3.1")
    if method not in ("sam3.1", "person"):
        raise ValueError("Unknown mask method")
    person_kind = str(value.get("person_kind", "person"))
    from fizgig.dataset.automask import KINDS
    if person_kind not in KINDS:
        raise ValueError("Unknown person finder mask")
    return {"version": VERSION, "method": method, "person_kind": person_kind,
            "subject_only": bool(value.get("subject_only")),
            "include": normalize_rows(value.get("include", []), "include"),
            "exclude": normalize_rows(value.get("exclude", []), "exclude"),
            "redact": normalize_rows(value.get("redact", []), "redact"),
            "redaction": {"color": color.lower(), "padding": padding,
                          "exclude_loss": bool(redaction.get("exclude_loss", True))}}


def prompts(recipe):
    return list(dict.fromkeys(row["prompt"] for kind in ("include", "exclude", "redact") for row in recipe[kind]))


def needs_derived(recipe):
    return bool(recipe["redact"])


def layers(found, shape):
    """Union instances of each prompt, while retaining instance scores for diagnostics."""
    result = {}
    for f in found:
        p = f["prompt"]
        if p not in result:
            result[p] = {"mask": np.zeros(shape, bool), "scores": []}
        result[p]["mask"] |= np.asarray(f["mask"], dtype=bool)
        result[p]["scores"].append(float(f["score"]))
    return result


def compose(recipe, detected, shape, subject=None):
    """Max inclusion, strongest relative exclusion, hard exclusion last. Return weights, hard and redaction maps."""
    include = np.zeros(shape, np.float32) if recipe["include"] else np.ones(shape, np.float32)
    exclude = np.zeros(shape, np.float32)
    hard = np.zeros(shape, bool)
    redact = np.zeros(shape, bool)
    empty = np.zeros(shape, bool)
    for kind, dest in (("include", include), ("exclude", exclude)):
        for row in recipe[kind]:
            raw = detected.get(row["prompt"], {}).get("mask", empty)
            if kind == "exclude" and row.get("hard"):
                hard |= raw
            else:
                np.maximum(dest, raw * row["strength"], out=dest)
    for row in recipe["redact"]:
        redact |= detected.get(row["prompt"], {}).get("mask", empty)
    # Subject restriction applies to learning, not redaction: sensitive objects anywhere in frame must be covered.
    if subject is not None:
        include *= subject
    if redact.any() and recipe["redaction"]["padding"]:
        import cv2
        p = recipe["redaction"]["padding"]
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * p + 1, 2 * p + 1))
        redact = cv2.dilate(redact.astype(np.uint8), kernel).astype(bool)
    if recipe["redaction"]["exclude_loss"]:
        hard |= redact
    mask = include * (1 - exclude)
    mask[hard] = 0
    return mask, hard, redact


def redacted_pixels(img, mask, color):
    """Opaque replacement, including hidden RGB of transparent source pixels."""
    rgb = tuple(int(color[i:i+2], 16) for i in (1, 3, 5))
    out = np.asarray(img).copy()
    out[mask, :3] = rgb
    if out.shape[-1] == 4:
        out[mask, 3] = 255
    return out

def recipe_path(folder):
    if not folder or not os.path.isdir(folder):
        raise ValueError("Choose an existing training folder first.")
    return os.path.join(folder, FILENAME)


def read_recipe(folder):
    path = recipe_path(folder)
    try:
        with open(path, encoding="utf-8") as f:
            return normalize(json.load(f))
    except FileNotFoundError:
        return None


def _write_json_file(path, data):
    """Atomic replacement, including concurrent writers' distinct temp files."""
    directory = os.path.dirname(path)
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".mask-recipe-", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            f.write("\n")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return data


def write_recipe_file(path, recipe):
    return _write_json_file(path, normalize(recipe))


def redaction_info(folder):
    """A generated dataset is not a source for new automatic masks. Only resolve a sibling source."""
    path = os.path.join(folder, REDACTION_FILENAME)
    if not os.path.lexists(path):
        return None
    source_folder = ""
    try:
        with open(path, encoding="utf-8") as f:
            info = json.load(f)
        name = info.get("source", "")
        if (info.get("version") == VERSION and isinstance(name, str) and name not in ("", ".", "..")
                and name == os.path.basename(name) and "/" not in name and "\\" not in name):
            candidate = os.path.join(os.path.dirname(os.path.abspath(folder)), name)
            if os.path.isdir(candidate) and not os.path.samefile(candidate, folder):
                source_folder = candidate
    except (OSError, ValueError, AttributeError):
        pass  # still a derived dataset; a damaged manifest must not permit regeneration
    return {"source_folder": source_folder}


def require_source(folder):
    if redaction_info(folder) is not None:
        raise ValueError("This is a redacted dataset. Generate masks from the original source dataset instead.")


def save_redaction(folder, source, recipe):
    return _write_json_file(os.path.join(folder, REDACTION_FILENAME),
                            {"version": VERSION, "source": os.path.basename(os.path.abspath(source)),
                             "recipe": normalize(recipe)})


def save_recipe(folder, recipe):
    return write_recipe_file(recipe_path(folder), recipe)


def preset_dir():
    from fizgig.user_data import PRESETS_DIR
    return os.path.join(PRESETS_DIR, "mask_recipes")


def preset_path(name):
    name = str(name or "").strip()
    if (not name or name.startswith(".") or name.endswith(".") or len(name) > 100
            or any(ord(c) < 32 or c in '<>:"/\\\\|?*' for c in name)
            or name.split(".")[0].upper() in {"CON", "PRN", "AUX", "NUL", *("COM"+str(i) for i in range(1, 10)),
                                               *("LPT"+str(i) for i in range(1, 10))}):
        raise ValueError("Choose a valid preset name.")
    return os.path.join(preset_dir(), name + ".json")


def presets():
    try:
        return sorted((n[:-5] for n in os.listdir(preset_dir()) if n.endswith(".json")), key=str.casefold)
    except FileNotFoundError:
        return []


def load_preset(name):
    with open(preset_path(name), encoding="utf-8") as f:
        return normalize(json.load(f))


def save_preset(name, recipe, overwrite=False):
    path = preset_path(name)
    if os.path.exists(path) and not overwrite:
        return False
    write_recipe_file(path, recipe)
    return True


def delete_preset(name):
    try:
        os.remove(preset_path(name))
    except FileNotFoundError:
        pass
