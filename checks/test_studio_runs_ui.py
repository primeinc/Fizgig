"""Execute saved Studio/Sequence render history UI against browser and API doubles."""
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_studio_runs_browser_contract():
    result = subprocess.run(
        ["node", "checks/studio_runs_contract.cjs"],
        cwd=ROOT, text=True, capture_output=True, timeout=30, check=False)
    assert result.returncode == 0, result.stdout + "\n" + result.stderr
    assert "Studio runs behavioral assertions passed" in result.stdout


def test_studio_runs_integrated_with_native_app():
    static = ROOT / "src/fizgig/web/static"
    html = (static / "index.html").read_text(encoding="utf-8")
    app = (static / "app.js").read_text(encoding="utf-8")
    assert 'src="/fork/studio-runs.js"' in html
    assert html.index('src="/fork/studio-runs.js"') < html.index('src="/app.js"')
    for name in ("studioRunsList", "studioRunsStatus", "studioRunsMore", "sideActivity",
                 "sideActivityBadge", "sideActivityProgress", "sideActivityList"):
        assert html.count('id="'+name+'"') == 1
    assert "window.FizgigStudioRuns.open()" in app
    assert "window.FizgigStudioRuns.activity(r)" in app
