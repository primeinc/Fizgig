"""SAM 3.1 masks (Image Prep's masks from words): the words typed, the downloaded model file, and the checkpoint's
key conversion - no model, no GPU."""
import torch

from fizgig.dataset import sammask
from fizgig.sam3.segment import _split_state_dict


def test_words_split_on_commas_and_lines():
    assert sammask.split_words(" person, hair ,\nthe dog,, ") == ["person", "hair", "the dog"]
    assert sammask.split_words("") == []


def test_model_is_the_downloaded_file_in_the_models_folder(tmp_path):
    assert sammask.find_model(str(tmp_path)) == ""
    (tmp_path / sammask.NAME).write_bytes(b"x")
    assert sammask.find_model(str(tmp_path)) == str(tmp_path / sammask.NAME)


def test_checkpoint_keys_split_into_model_and_text_encoder():
    enc = "detector.backbone.language_backbone.encoder."
    sd = {enc + "positional_embedding": torch.zeros(32, 4), enc + "token_embedding.weight": torch.zeros(10, 4),
          enc + "ln_final.weight": torch.zeros(4), enc + "ln_final.bias": torch.zeros(4),
          "detector.backbone.language_backbone.resizer.weight": torch.zeros(2, 4),
          "tracker.model.x.in_proj_weight": torch.arange(6.0)[:, None],
          "tracker.model.y.attn.freqs_cis": torch.zeros(1)}
    for i in range(24):
        r = f"{enc}transformer.resblocks.{i}."
        for n in ("ln_1", "ln_2", "mlp.c_fc", "mlp.c_proj", "attn.out_proj"):
            sd[r + n + ".weight"], sd[r + n + ".bias"] = torch.zeros(4), torch.zeros(4)
        sd[r + "attn.in_proj_weight"], sd[r + "attn.in_proj_bias"] = torch.arange(12.0)[:, None], torch.zeros(12)
    model, clip = _split_state_dict(sd)
    assert "detector.backbone.language_backbone.resizer.weight" in model             # the resizer stays in the model
    assert [k for k in model if k.startswith("tracker.x.")] == ["tracker.x.q_proj.weight", "tracker.x.k_proj.weight",
                                                                "tracker.x.v_proj.weight"]
    assert model["tracker.x.k_proj.weight"].flatten().tolist() == [2.0, 3.0]
    assert not any("freqs_cis" in k for k in model)
    assert clip["text_model.encoder.layers.3.self_attn.v_proj.weight"].flatten().tolist() == [8.0, 9.0, 10.0, 11.0]
    assert "text_model.final_layer_norm.weight" in clip and len(clip) == 4 + 24 * 16


def test_multiple_text_prompts_share_one_image_trunk_and_keep_detection_contract():
    from types import SimpleNamespace
    import numpy as np
    from fizgig.sam3.segment import SAM3Segmenter

    calls, token = [], object()

    def trunk(image):
        assert tuple(image.shape) == (1, 3, 1008, 1008)
        calls.append("trunk")
        return token

    class Detector:
        backbone = {"vision_backbone": SimpleNamespace(trunk=trunk),
                    "language_backbone": {"resizer": lambda emb: emb + 10}}

        def forward_from_trunk(self, shared, emb, mask):
            assert shared is token and bool(mask[0, 0])
            calls.append(int(emb.item()))
            return {"scores": torch.tensor([[2., 3., -5.]]) if emb.item() != 13 else torch.full((1, 3), -5.),
                    "boxes": torch.tensor([[[0., 0., .5, .5], [.5, .5, 1., 1.], [0., 0., 1., 1.]]]),
                    "masks": torch.tensor([[[[1., 1.], [-1., -1.]], [[-1., -1.], [1., 1.]], [[1., 1.], [1., 1.]]]])}

    seg = object.__new__(SAM3Segmenter)
    seg.device, seg.dtype = torch.device("cpu"), torch.float32
    seg.model = SimpleNamespace(detector=Detector())
    seg.encode = lambda p: (torch.tensor([{"person": 1, "face": 2, "missing": 3}[p]]), torch.ones(1, 1))
    seg._refine = lambda img, coarse, box, h, w, refine: coarse > 0
    image = np.zeros((8, 12, 3), np.uint8)
    result = seg.masks(image, ["person", "face", "person", "missing"], max_each=1)
    assert calls == ["trunk", 11, 12, 13]
    assert [x["prompt"] for x in result] == ["person", "face"]
    assert all(x["box"] == [6., 4., 12., 8.] for x in result)
    assert all(x["score"] == float(torch.sigmoid(torch.tensor(3.))) for x in result)
    assert all(x["mask"].shape == (8, 12) and x["mask"][4:].all() and not x["mask"][:4].any() for x in result)
    calls.clear()
    assert seg.masks(image, []) == [] and not calls
    assert len(seg.masks(image, ["person"])) == 2
    assert calls == ["trunk", 11]
