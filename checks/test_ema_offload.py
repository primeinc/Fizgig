"""Regression guards for the production CPU-EMA wiring from upstream issue #422."""
import ast
from pathlib import Path

import pytest
import torch

from fizgig.training.ema import EMAWeights


def test_both_production_ema_modes_receive_the_native_offload_decision():
    # Static integration guard: do not copy the upstream EMA implementation without
    # its caller changes. CPU CI cannot execute the CUDA trainer.
    path = Path(__file__).resolve().parents[1] / "src/fizgig/families/train.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "train_family")
    calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "EMAWeights"]
    assert len(calls) == 2
    for call in calls:
        kw = {k.arg: k.value for k in call.keywords}
        assert isinstance(kw.get("on_cpu"), ast.Name) and kw["on_cpu"].id == "ema_on_cpu"
    assert any(isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "ema_on_cpu"
               for t in n.targets) and ast.unparse(n.value) == "bool(quant.adapter_ema(run_plan))"
               for n in ast.walk(fn))
    merge = next(n for n in ast.walk(fn) if isinstance(n, ast.FunctionDef) and n.name == "_share_combine")
    sync = next(n.lineno for n in ast.walk(merge) if isinstance(n, ast.Call)
                and ast.unparse(n.func) == "ema.sync")
    access = min(n.lineno for n in ast.walk(merge) if isinstance(n, ast.Attribute)
                 and ast.unparse(n) == "ema.shadow")
    assert sync < access


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("ramp", [2, 10])
def test_requested_cpu_ema_matches_native_average_and_restores_raw_weights(device, ramp):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required for pinned asynchronous EMA staging")
    net = torch.nn.Linear(3, 2, bias=True, device=device)
    plain = EMAWeights(net, 0.98, ramp=ramp)
    offload = EMAWeights(net, 0.98, ramp=ramp, on_cpu=True)
    assert offload.on_cpu == (device == "cuda")
    assert all(s.device.type == "cpu" for s in offload.shadow)
    with torch.no_grad():
        for i in range(3):
            for p in net.parameters():
                p.add_(i + 1)
            plain.update()
            offload.update()
    a, b = plain.state_dict(), offload.state_dict()
    assert a["n"] == b["n"] == 3
    for x, y in zip(a["shadow"], b["shadow"]):
        torch.testing.assert_close(x, y)
    raw = [p.detach().clone() for p in net.parameters()]
    offload.swap_in()
    for p, y in zip(net.parameters(), b["shadow"]):
        torch.testing.assert_close(p.detach().cpu(), y.to(p.dtype))
    offload.swap_out()
    for p, x in zip(net.parameters(), raw):
        torch.testing.assert_close(p, x)
