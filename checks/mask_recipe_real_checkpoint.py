"""Exercise the installed SAM 3.1 checkpoint on a real picture, without a fake detector."""
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image
import requests
import torch
from huggingface_hub import HfApi

from fizgig.dataset import mask_recipe as recipes, masks, sammask
from fizgig.utils import hf_public

# Public-domain NASA photograph in scikit-image's immutable v0.25.2 tree.
IMAGE_REV = "e8a42ba85aaf5fd9322ef9ca51bc21063b22fcae"
IMAGE_BLOB = "834cda0012478c5edc8d43bade96d315dedeaab4"


def main():
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    output = Path("mask-real-evidence").resolve()
    source = output / "source"
    source.mkdir(parents=True, exist_ok=True)
    pic = source / "astronaut.png"
    response = requests.get(f"https://raw.githubusercontent.com/scikit-image/scikit-image/{IMAGE_REV}/skimage/data/astronaut.png",
                            timeout=60)
    response.raise_for_status()
    payload = response.content
    blob = hashlib.sha1(f"blob {len(payload)}".encode() + bytes([0]) + payload).hexdigest()
    assert blob == IMAGE_BLOB, (blob, IMAGE_BLOB)
    pic.write_bytes(payload)
    (source / "astronaut.txt").write_text("a person in an astronaut suit")
    with Image.open(pic) as im:
        original = np.array(im.convert("RGB"))
        assert original.shape == (512, 512, 3)

    info = HfApi().model_info(sammask.REPO, files_metadata=True, token=False)
    revision = info.sha
    assert revision and len(revision) == 40
    entry = next(x for x in info.siblings if x.rfilename == sammask.FILE)
    expected_digest = entry.lfs.sha256
    print("CHECKPOINT_SOURCE", sammask.REPO, revision, sammask.FILE, expected_digest, flush=True)
    model = hf_public.download(repo_id=sammask.REPO, filename=sammask.FILE, revision=revision,
                               local_dir=str(output / "model"), token=False)
    assert sammask._model_digest(model) == expected_digest
    recipe = recipes.normalize({"include": [{"prompt": "person", "strength": 1}]})
    start = time.monotonic()
    first, _ = sammask.preview_recipe(str(source), recipe, model, names=[pic.name], n=1, side=512, view="raw",
                                      kind="include", index=0)
    elapsed = time.monotonic() - start
    raw = np.array(first[0]["image"])
    layer = first[0]["layers"][0]
    assert layer["instances"] > 0 and 0.05 < layer["cover"] < 0.98, layer
    assert set(np.unique(raw)) <= {0, 255} and raw.max() == 255
    first[0]["image"].save(output / "raw-person.png")
    print("REAL_DETECTION", layer, "seconds", round(elapsed, 2), flush=True)

    # Prove that both recomposition and redaction reuse the actual detection after model unload.
    sammask.unload()
    def forbidden(*args, **kwargs):
        raise AssertionError("Cached strength adjustment unexpectedly loaded SAM")
    sammask.segmenter = forbidden
    recipe["include"][0]["strength"] = .4
    second, _ = sammask.preview_recipe(str(source), recipe, model, names=[pic.name], n=1, side=512)
    weighted = np.array(second[0]["image"])
    assert np.array_equal(weighted, np.rint(raw.astype(np.float32) * .4).astype(np.uint8))
    second[0]["image"].save(output / "weighted-person.png")

    redact_recipe = recipes.normalize({"redact": [{"prompt": "person"}],
                                       "redaction": {"color": "#123456", "padding": 0, "exclude_loss": True}})
    result = sammask.make_folder(str(source), [], [], model, recipe=redact_recipe, overwrite=True)
    derived = Path(result["output_folder"])
    assert pic.read_bytes() == payload and (source / "astronaut.txt").exists()
    assert not (derived / "astronaut.txt").exists()
    redacted = np.array(Image.open(derived / "astronaut.png").convert("RGB"))
    assert np.all(redacted[raw == 255] == (0x12, 0x34, 0x56))
    assert np.array_equal(redacted[raw == 0], original[raw == 0])
    hard = np.array(masks.hard_mask(derived / "astronaut-masklabel.png"))
    assert np.array_equal(hard, raw)
    Image.fromarray(redacted).save(output / "redacted-person.png")
    evidence = {"model": sammask.REPO, "revision": revision, "file": sammask.FILE, "sha256": expected_digest,
                "image_revision": IMAGE_REV, "image_blob": IMAGE_BLOB, "detection_seconds": elapsed,
                "instances": layer["instances"], "scores": layer["scores"], "coverage": layer["cover"],
                "cached_recomposition": True, "cached_redaction": True, "device": "cpu",
                "torch": torch.__version__}
    (output / "results.json").write_text(json.dumps(evidence, indent=2))
    print("MASK_REAL_CHECKPOINT_PASS", json.dumps(evidence), flush=True)


if __name__ == "__main__":
    main()
