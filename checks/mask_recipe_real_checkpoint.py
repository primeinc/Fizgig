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

    # Pinned from the repository metadata retrieved by run 46499506299.
    revision = "7bb8374780a725b4353ed31f3a9395c9742b5621"
    expected_digest = "9ba99c92703c2e8b4f47de2d34a539bb8e18923049e238b780d70dbe6368eb03"
    print("CHECKPOINT_SOURCE", sammask.REPO, revision, sammask.FILE, expected_digest, flush=True)
    model = hf_public.download(repo_id=sammask.REPO, filename=sammask.FILE, revision=revision,
                               local_dir=str(output / "model"), token=False)
    assert sammask._model_digest(model) == expected_digest
    recipe = recipes.normalize({"include": [{"prompt": "person", "strength": 1},
                                             {"prompt": "face", "strength": .8}],
                                "exclude": [{"prompt": "face", "strength": .25}]})
    seg = sammask.segmenter(model)
    detector = seg.model.detector
    # Verify the optimized path against the original production detector's full forward.
    from torch.nn import functional as F
    from fizgig.sam3.segment import SIZE
    img = torch.from_numpy(original).float() / 255.0
    frame = F.interpolate(img.permute(2, 0, 1)[None], size=(SIZE, SIZE), mode="bilinear")
    with torch.no_grad():
        emb, mask = seg.encode("person")
        previous = detector(frame, text_embeddings=emb, text_mask=mask, orig_size=(512, 512))
        keep = previous["scores"][0].sigmoid() > .5
        old_boxes = previous["boxes"][0][keep].clone()
        old_scores = previous["scores"][0][keep].clone()
        old_masks = previous["masks"][0][keep].clone()
        del previous
    shared_trunks = []
    original_detect = detector.forward_from_trunk

    def tracked(trunk, emb, mask):
        shared_trunks.append((id(trunk), trunk.data_ptr()))
        det = original_detect(trunk, emb, mask)
        if len(shared_trunks) == 1:
            keep = det["scores"][0].sigmoid() > .5
            torch.testing.assert_close(det["boxes"][0][keep] * 512, old_boxes)
            torch.testing.assert_close(det["scores"][0][keep], old_scores)
            resized = F.interpolate(det["masks"][0][keep][None], size=(512, 512), mode="bilinear",
                                    align_corners=False)[0]
            torch.testing.assert_close(resized, old_masks)
        return det

    detector.forward_from_trunk = tracked
    start = time.monotonic()
    first, _ = sammask.preview_recipe(str(source), recipe, model, names=[pic.name], n=1, side=512, view="raw",
                                      kind="include", index=0)
    elapsed = time.monotonic() - start
    assert len(shared_trunks) == 2 and shared_trunks[0] == shared_trunks[1], shared_trunks
    raw = np.array(first[0]["image"])
    layer, face_layer = first[0]["layers"][:2]
    assert layer["instances"] > 0 and 0.05 < layer["cover"] < 0.98, layer
    assert face_layer["instances"] > 0 and 0.001 < face_layer["cover"] < 0.3, face_layer
    assert set(np.unique(raw)) <= {0, 255} and raw.max() == 255
    first[0]["image"].save(output / "raw-person.png")
    face_preview, _ = sammask.preview_recipe(str(source), recipe, model, names=[pic.name], n=1, side=512, view="raw",
                                             kind="include", index=1)
    face = np.array(face_preview[0]["image"])
    assert face.max() == 255 and np.any((raw == 255) & (face == 255))
    face_preview[0]["image"].save(output / "raw-face.png")
    print("REAL_DETECTION", layer, face_layer, "seconds", round(elapsed, 2), flush=True)

    # Prove that both recomposition and redaction reuse the actual detection after model unload.
    detector.forward_from_trunk = original_detect
    del seg, detector, original_detect, tracked
    sammask.unload()
    def forbidden(*args, **kwargs):
        raise AssertionError("Cached strength adjustment unexpectedly loaded SAM")
    sammask.segmenter = forbidden
    recipe["include"][0]["strength"] = .4
    second, _ = sammask.preview_recipe(str(source), recipe, model, names=[pic.name], n=1, side=512)
    weighted = np.array(second[0]["image"])
    expected = np.maximum((raw == 255).astype(np.float32) * .4, (face == 255).astype(np.float32) * .8)
    expected *= 1 - (face == 255).astype(np.float32) * .25
    np.testing.assert_array_equal(weighted, np.rint(expected * 255).astype(np.uint8))
    second[0]["image"].save(output / "weighted-person.png")

    redact_recipe = recipes.normalize({"redact": [{"prompt": "face"}],
                                       "redaction": {"color": "#123456", "padding": 0, "exclude_loss": True}})
    result = sammask.make_folder(str(source), [], [], model, recipe=redact_recipe, overwrite=True)
    derived = Path(result["output_folder"])
    assert pic.read_bytes() == payload and (source / "astronaut.txt").exists()
    assert not (derived / "astronaut.txt").exists()
    redacted = np.array(Image.open(derived / "astronaut.png").convert("RGB"))
    assert np.all(redacted[face == 255] == (0x12, 0x34, 0x56))
    assert np.array_equal(redacted[face == 0], original[face == 0])
    hard = np.array(masks.hard_mask(derived / "astronaut-masklabel.png"))
    assert np.array_equal(hard, face)
    Image.fromarray(redacted).save(output / "redacted-face.png")
    evidence = {"model": sammask.REPO, "revision": revision, "file": sammask.FILE, "sha256": expected_digest,
                "image_revision": IMAGE_REV, "image_blob": IMAGE_BLOB, "detection_seconds": elapsed,
                "instances": layer["instances"], "scores": layer["scores"], "coverage": layer["cover"],
                "face_instances": face_layer["instances"], "face_scores": face_layer["scores"],
                "face_coverage": face_layer["cover"], "shared_detection_trunk": True, "legacy_detector_parity": True,
                "cached_recomposition": True, "cached_redaction": True, "device": "cpu",
                "torch": torch.__version__}
    (output / "results.json").write_text(json.dumps(evidence, indent=2))
    print("MASK_REAL_CHECKPOINT_PASS", json.dumps(evidence), flush=True)


if __name__ == "__main__":
    main()
