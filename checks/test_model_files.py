"""Model files: a Preferences row pointing at another model's file is found by its header and moved to the right one."""
import json
import os
import struct

from fizgig.scripts import fetch_models as fm

FLUX2 = [512, 32, 3, 3]          # Klein 9B's (and Flux 3's, Fibo 2.0's) VAE
FLUX1 = [512, 16, 3, 3]          # Z-Image's


def _vae(path, shape):
    hdr = json.dumps({"decoder.conv_in.weight": {"dtype": "F16", "shape": shape, "data_offsets": [0, 2]}}).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr)) + hdr + b"\0\0")
    return str(path)


def test_klein_then_zimage_ae_is_renamed_and_zimage_fetches_its_own(tmp_path):
    """Klein downloaded first saved FLUX.2 as ae.safetensors, then Z-Image linked it: the file becomes
    flux2-vae.safetensors with Klein's row on it, and Z-Image's rows are cleared for its own download."""
    ae = _vae(tmp_path / "ae.safetensors", FLUX2)
    prefs = {"vae": ae, "zimage_vae": ae, "zimage_base_vae": ae, "other": "x"}
    assert fm.repair_links(prefs, str(tmp_path), log=lambda m: None)
    flux2 = str(tmp_path / "flux2-vae.safetensors")
    assert os.path.isfile(flux2) and not os.path.exists(ae)
    assert prefs == {"vae": flux2, "zimage_vae": "", "zimage_base_vae": "", "other": "x"}
    assert not fm.repair_links(prefs, str(tmp_path), log=lambda m: None)          # nothing left to do


def test_klein_then_zimage_with_flux2_vae_already_there(tmp_path):
    """The same with Flux 3's flux2-vae.safetensors already downloaded: Klein moves to it, and the stray ae is left
    for Z-Image's download to replace (no row points at it)."""
    ae = _vae(tmp_path / "ae.safetensors", FLUX2)
    flux2 = _vae(tmp_path / "flux2-vae.safetensors", FLUX2)
    prefs = {"vae": ae, "zimage_vae": ae, "flux3_vae": flux2}
    assert fm.repair_links(prefs, str(tmp_path), log=lambda m: None)
    assert prefs == {"vae": flux2, "zimage_vae": "", "flux3_vae": flux2}
    w = fm.Weight("zimage_vae", "r", "split_files/vae/ae.safetensors", 0.0, "")
    w.signature = ("decoder.conv_in.weight", tuple(FLUX1))
    assert fm.is_other_file(ae, w.signature)        # fetch_weight downloads over it instead of linking it


def test_zimage_then_klein_klein_moves_to_a_flux2_file(tmp_path):
    """Z-Image downloaded first saved FLUX.1 as ae.safetensors, then Klein linked it: Klein's row goes to a FLUX.2
    file another model has (else it is cleared); Z-Image's stays."""
    ae = _vae(tmp_path / "ae.safetensors", FLUX1)
    elsewhere = _vae(tmp_path / "fibo_vae.safetensors", FLUX2)
    prefs = {"vae": ae, "zimage_vae": ae, "flux3_vae": elsewhere}
    assert fm.repair_links(prefs, str(tmp_path), log=lambda m: None)
    assert prefs == {"vae": elsewhere, "zimage_vae": ae, "flux3_vae": elsewhere}
    prefs = {"vae": ae, "zimage_vae": ae}
    assert fm.repair_links(prefs, str(tmp_path), log=lambda m: None)
    assert prefs == {"vae": "", "zimage_vae": ae}


def test_adapter_keeps_model_file_signature():
    from fizgig.families.description import ModelFile
    signature = ("decoder.conv_in.weight", (512, 16, 3, 3))
    f = ModelFile("demo_vae", "VAE", repo="owner/repo", path="vae/ae.safetensors", size_gb=0.3, signature=signature)
    assert fm._weight_from_file(f).signature == signature


def test_every_catalog_weight_keeps_its_model_file_signature():
    """Each downloadable file a family describes with a signature carries it into the catalog the downloader and
    discovery use."""
    from fizgig.families.registry import FAMILIES as descriptions
    signed = {f.pref_key: tuple(f.signature) for key, d in descriptions.items() if key in fm.FAMILIES
              for f in d.model_files if f.signature and f.repo and f.path}
    assert signed
    weights = {w.pref_key: w for w in fm.discovery_candidates()}
    assert {key: tuple(weights[key].signature) for key in signed if key in weights} == signed


def test_all_fetches_every_catalog_family_and_the_helpers(monkeypatch):
    """--all is every family the catalog declares, read when it runs: a family added to it is included."""
    import sys
    import pytest
    asked = {}

    def fetch(families, **_):
        asked["families"] = families
        return True

    monkeypatch.setattr(fm, "FAMILIES", {**fm.FAMILIES, "future_family": []})
    monkeypatch.setattr(fm, "fetch", fetch)
    monkeypatch.setattr(sys, "argv", ["fetch_models", "--all", "--dry-run"])
    with pytest.raises(SystemExit) as done:
        fm.main()
    assert done.value.code == 0
    assert sorted(asked["families"]) == sorted([*fm.FAMILIES, "tools"])
    assert "future_family" in asked["families"]


def test_files_it_cannot_tell_apart_are_left_alone(tmp_path):
    """A file without the tensor (another format), an unreadable one, or the right one: no change."""
    other = tmp_path / "diffusers_vae.safetensors"
    hdr = json.dumps({"something.else": {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]}}).encode()
    other.write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\0\0")
    junk = tmp_path / "junk.safetensors"
    junk.write_bytes(b"not a model")
    right = _vae(tmp_path / "mine.safetensors", FLUX2)
    prefs = {"vae": str(other), "zimage_vae": str(junk), "flux3_vae": right}
    before = dict(prefs)
    assert not fm.repair_links(prefs, str(tmp_path), log=lambda m: None)
    assert prefs == before


def test_pinned_conversion_publishes_only_valid_finished_model(tmp_path, monkeypatch):
    """A converted artifact need not be safetensors until conversion finishes."""
    import sys
    from types import ModuleType
    from fizgig.families.description import ModelFile
    from fizgig.utils import hf_public

    revision = "a" * 40
    model = ModelFile("demo_vae", "VAE", repo="owner/repo", path="raw/model.pt",
                      local_name="converted.safetensors", revision=revision,
                      convert="test_fizgig_conversion:convert",
                      signature=("decoder.conv_in.weight", tuple(FLUX2)))
    w = fm._weight_from_file(model)
    assert (w.revision, w.convert, w.signature) == (revision, model.convert, model.signature)
    models = tmp_path / "models"
    source = models / "raw" / "model.pt"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"not safetensors before conversion")
    calls = []
    def download(**kwargs):
        calls.append(kwargs)
        return str(source)
    monkeypatch.setattr(hf_public, "download", download)
    monkeypatch.setattr(fm, "EMIT_PROGRESS", False)
    monkeypatch.setattr(fm, "find_weight", lambda *a, **kw: None)
    converter = ModuleType("test_fizgig_conversion")
    def convert(src, dst):
        assert src == str(source)
        _vae(dst, FLUX2)
    converter.convert = convert
    monkeypatch.setitem(sys.modules, converter.__name__, converter)
    prefs = {}
    assert fm.fetch_weight(w, str(models), prefs, log=lambda _: None)
    assert calls[0]["revision"] == revision
    dest = models / "converted.safetensors"
    assert prefs[w.pref_key] == str(dest)
    assert dest.is_file() and not source.exists()
    assert not fm.is_other_file(dest, w.signature)


def test_failed_conversion_does_not_replace_existing_destination(tmp_path, monkeypatch):
    import sys
    from types import ModuleType
    from fizgig.families.description import ModelFile
    from fizgig.utils import hf_public
    models = tmp_path / "models"
    models.mkdir()
    dest = models / "converted.safetensors"
    _vae(dest, FLUX2)
    before = dest.read_bytes()
    source = models / "model.pt"
    source.write_bytes(b"source")
    model = ModelFile("demo_vae", "VAE", repo="owner/repo", path="model.pt",
                      local_name=dest.name, convert="test_fizgig_bad_conversion:convert")
    w = fm._weight_from_file(model)
    monkeypatch.setattr(hf_public, "download", lambda **kw: str(source))
    monkeypatch.setattr(fm, "EMIT_PROGRESS", False)
    monkeypatch.setattr(fm, "find_weight", lambda *a, **kw: None)
    converter = ModuleType("test_fizgig_bad_conversion")
    def convert(src, dst):
        with open(dst, "wb") as out:
            out.write(b"invalid output")
    converter.convert = convert
    monkeypatch.setitem(sys.modules, converter.__name__, converter)
    prefs = {}
    assert not fm.fetch_weight(w, str(models), prefs, log=lambda _: None)
    assert dest.read_bytes() == before and source.exists()
    assert w.pref_key not in prefs
