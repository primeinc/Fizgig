"""Regression tests for isolated upstream callable-contract maintenance.

Source changes are exact hunks from shootthesound/Fizgig:
f8b801217febf117b9f3906e654b1b006dc0aee3 (batching; its own tests retained),
531004f2b152ec19398358f5e202b64f23d020dc (EMA),
6cad4c2dde64c7b524d1a7ac137aa1d57693bbc1 (preview speed model).
"""
import sys
import threading

import pytest
import torch

from fizgig.families import form, launch
from fizgig.families.registry import get
from fizgig.training.ema import EMAWeights


def test_ema_cpu_fallback_preserves_update_and_checkpoint():
    net = torch.nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        net.weight.fill_(1.0)
    ema = EMAWeights(net, 0.98, ramp=10, on_cpu=True)
    assert not ema.on_cpu  # parameters are already CPU resident
    with torch.no_grad():
        net.weight.fill_(3.0)
    ema.update()
    ema.sync()
    expected = 1.0 * (2 / 11) + 3.0 * (1 - 2 / 11)
    assert torch.allclose(ema.shadow[0], torch.full_like(net.weight, expected))
    state = ema.state_dict()
    other = EMAWeights(net, 0.98)
    other.load_state_dict(state)
    assert other.n == 1 and torch.equal(other.shadow[0], ema.shadow[0])
    ema.swap_in()
    assert torch.allclose(net.weight, torch.full_like(net.weight, expected))
    ema.swap_out()
    assert torch.equal(net.weight, torch.full_like(net.weight, 3.0))


def test_ema_async_staging_waits_before_reading_shadow(monkeypatch):
    """Exercise real worker thread/order on CPU; CUDA event and pinned-memory
    allocation are doubles, so this does not claim CUDA transfer verification."""
    net = torch.nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        net.weight.fill_(1)
    monkeypatch.setattr(torch.nn.Parameter, "is_cuda", property(lambda self: True))
    empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda *a, **kw: empty(*a, **{k: v for k, v in kw.items()
                                                                      if k != "pin_memory"}))
    event_ready, worker_entered = threading.Event(), threading.Event()

    class Event:
        def record(self):
            pass

        def synchronize(self):
            worker_entered.set()
            assert event_ready.wait(3), "test failed to release the simulated CUDA transfer"

    monkeypatch.setattr(torch.cuda, "Event", Event)
    ema = EMAWeights(net, 0.98, on_cpu=True)
    try:
        assert ema.on_cpu
        with torch.no_grad():
            net.weight.fill_(3)
        ema.update()
        assert worker_entered.wait(3)
        assert torch.equal(ema.shadow[0], torch.ones_like(net.weight))
        event_ready.set()
        saved = ema.state_dict()
        expected = torch.full_like(net.weight, 1.0 * (2 / 11) + 3.0 * (1 - 2 / 11))
        assert ema._job is None and torch.allclose(saved["shadow"][0], expected)
        # Reuse the same staging buffers only after the previous update.
        with torch.no_grad():
            net.weight.fill_(5)
        ema.update()
        ema.swap_in()
        assert torch.allclose(net.weight, expected * (3 / 12) + 5 * (1 - 3 / 12))
        ema.swap_out()
        assert torch.equal(net.weight, torch.full_like(net.weight, 5))
    finally:
        event_ready.set()
        ema.sync()
        ema._pool.shutdown(wait=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="actual CUDA transfer requires a GPU")
def test_ema_cuda_offload_matches_gpu():
    net = torch.nn.Linear(2, 1, bias=False, device="cuda")
    normal, offload = EMAWeights(net, .98), EMAWeights(net, .98, on_cpu=True)
    try:
        assert offload.on_cpu and offload.shadow[0].device.type == "cpu"
        for i in range(1, 6):
            with torch.no_grad():
                net.weight.fill_(float(i))
            normal.update()
            offload.update()
        offload.sync()
        torch.testing.assert_close(normal.shadow[0].cpu(), offload.shadow[0], rtol=1e-5, atol=1e-6)
        raw = net.weight.detach().clone()
        offload.swap_in()
        torch.testing.assert_close(net.weight.cpu(), offload.shadow[0])
        offload.swap_out()
        torch.testing.assert_close(net.weight, raw)
    finally:
        offload.sync()
        offload._pool.shutdown(wait=True)


def test_missing_turbo_is_named_and_blocks_launch_only_when_previews_enabled(tmp_path):
    desc = get("minimax")
    speed = desc.preview_speed()
    assert speed is not None
    missing = str(tmp_path / "moved-turbo.safetensors")
    models = {}
    for mf in desc.model_files:
        f = tmp_path / f"{mf.pref_key}.safetensors"
        f.touch()
        models[mf.pref_key] = str(f)
    models[speed.pref_key] = missing
    v = {**form.DEFAULTS, "LORA_NAME": "test", "LORA_OUTPUT_DIR": str(tmp_path / "out"),
         "DATASET_CONFIG": str(tmp_path / "d.toml"), "SAMPLE_ENABLED": True}

    def problems(values, paths):
        inp = form.inputs(desc, values, models=paths, python=sys.executable,
                          repo_dir=str(tmp_path), image_folder="", cache_root=str(tmp_path / "cache"),
                          samples_dir=str(tmp_path / "samples"))
        return [p for p in launch.start_problems(desc, inp)
                if p.startswith("Samples:") and missing in p]

    state = form.state(desc, v, speed_file=False, speed_missing=missing)
    assert missing in state["notes"]["TURBO_MISSING"]
    assert len(problems(v, models)) == 1
    assert problems({**v, "SAMPLE_ENABLED": False}, models) == []
    assert problems(v, {**models, speed.pref_key: ""}) == []
    assert "TURBO_MISSING" in form.state(desc, v, speed_file=True)["hidden"]
