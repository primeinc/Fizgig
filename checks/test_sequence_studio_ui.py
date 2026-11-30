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
