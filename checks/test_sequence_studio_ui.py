"""Execute the actual fork Sequence Studio UI in Node and verify integration."""
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_sequence_studio_real_controller():
    r = subprocess.run(["node", "checks/sequence_studio_contract.cjs"], cwd=ROOT,
                       capture_output=True, text=True, check=False, timeout=30)
    assert r.returncode == 0, r.stdout + "\n" + r.stderr
    assert "Sequence Studio behavioral assertions passed:" in r.stdout


def test_studio_tab_navigation_does_not_pause_a_background_queue():
    app = (ROOT / "src/fizgig/web/static/app.js").read_text(encoding="utf-8")
    # Pauses are explicit controls or GPU arbitration, not a tab-change side effect.
    show_tab = app.split("function showTab(name) {", 1)[1].split("function ", 1)[0]
    assert 'api("/api/studio/queue/pause"' not in show_tab
    assert "You left Studio." not in show_tab


def test_studio_saved_render_browser_contract():
    result = subprocess.run(
        ["node", "checks/studio_runs_contract.cjs"],
        cwd=ROOT, text=True, capture_output=True, timeout=30, check=False)
    assert result.returncode == 0, result.stdout + "\\n" + result.stderr
    assert "Studio runs behavioral assertions passed" in result.stdout


def test_sequence_studio_loaded_and_bound():
    static = ROOT / "src/fizgig/web/static"
    html = (static / "index.html").read_text(encoding="utf-8")
    app = (static / "app.js").read_text(encoding="utf-8")
    script = (static / "fork/sequence-studio.js").read_text(encoding="utf-8")
    assert html.index('src="/fork/sequence-studio.js"') < html.index('src="/app.js"')
    assert 'data-tab="sequence"' in html and 'id="tab-sequence"' in html
    assert 'window.FizgigSequenceStudio.wire()' in app
    assert 'window.FizgigSequenceStudio.open()' in app
    ids = re.findall(r'id="([^"]+)"', html)
    refs = set(re.findall(r'\$\("(seq[^"]+|tab-sequence)"\)', script))
    assert refs and all(ids.count(i) == 1 for i in refs)


def test_sequence_uses_real_family_switch_and_layout_capabilities():
    from fizgig.families import get
    from fizgig.web import studio

    layout = lambda name: studio.layout(get(name), {}, lambda _prefs, _key: "")
    h3, vimoo = layout("minimax"), layout("vimoo")
    assert not vimoo["video"]["first_frame_ready"]
    assert h3["video"]["first_frame_ready"]
    assert h3["kind"] == vimoo["kind"] == "video"
    hv, vv = h3["video"], vimoo["video"]
    assert hv["frame_slots"] == ["first", "last"]
    assert hv["indexed_guides"] and hv["pieces"]
    assert (hv["clip"]["offset"], hv["clip"]["step"], hv["clip"]["fps"]) == (5, 17, 24)
    assert vv["frame_slots"] == ["first"]
    assert not vv["indexed_guides"] and not vv["pieces"] and not vv["sound"]
    assert (vv["clip"]["offset"], vv["clip"]["step"], vv["clip"]["fps"]) == (1, 4, 24)
    assert vv["clip"]["edge_multiple"] == 32
    assert vv["base_steps"] == 50
    static = ROOT / "src/fizgig/web/static"
    html = (static / "index.html").read_text(encoding="utf-8")
    app = (static / "app.js").read_text(encoding="utf-8")
    assert re.search(r'<select id="seqFamily" class="[^"]*family-pick', html)
    assert 'Math.max(40, V.base_steps || 0)' in app
