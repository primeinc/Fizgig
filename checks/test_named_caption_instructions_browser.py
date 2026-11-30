"""Run the real editor in Chromium with the production HTTP handler and isolated user data.

No GPU/model downloads. Chrome is already present on the Linux CI runner. Other local hosts
can run the CPU suite without a browser; set FIZGIG_TEST_CHROME to opt into this smoke check.
"""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import pytest


ROOT = Path(__file__).resolve().parents[1]
SERVER = r"""
from http.server import ThreadingHTTPServer
from pathlib import Path
import sys

from PIL import Image
from fizgig.web import server
from fizgig.families.registry import get

root = Path(server.user_data.USER_DATA)
root.mkdir(parents=True, exist_ok=True)
if not Path(server.PREFS_FILE).exists():
    data = root / "photos"
    data.mkdir()
    Image.new("RGB", (512, 512), "white").save(data / "one.png")
    (data / "one.txt").write_text("A white square.", encoding="utf-8")
    prefs = {"welcome_v8_hidden": "1", "update_check": "0",
             "lora_output_dir": str(root / "out"), "cache_dir": str(root / "cache")}
    for mf in get("zimage").model_files:
        weight = root / (mf.pref_key + ".safetensors")
        weight.write_bytes(b"0")
        prefs[mf.pref_key] = str(weight)
    encoder = root / "qwen.safetensors"
    encoder.write_bytes(b"0")
    prefs["krea2_text_encoder"] = str(encoder)
    server._write_json(server.PREFS_FILE, prefs)
    server.save_state({"family": "zimage", "image_folder": str(data)})
# Hold the actual queue: exercise persistence without starting a GPU worker.
server.webqueue._q["held"] = True
httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
Path(sys.argv[1]).write_text(str(httpd.server_address[1]))
httpd.serve_forever()
"""


def test_named_caption_instructions_in_real_browser(tmp_path):
    chrome = os.environ.get("FIZGIG_TEST_CHROME") or next(
        (p for name in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser")
         if (p := shutil.which(name))), None)
    if not chrome:
        if os.environ.get("GITHUB_ACTIONS") == "true":
            pytest.fail("CI browser smoke check requires the runner's installed Chromium/Chrome")
        pytest.skip("No Chrome/Chromium installed")
    env = {**os.environ, "FIZGIG_USER_DATA": str(tmp_path / "user"),
           "PYTHONPATH": str(ROOT / "src")}
    # Start a new server process twice: the restart check must read the actual persisted preferences/state.
    for phase in ("exercise", "restart"):
        port_file = tmp_path / (phase + ".port")
        log_file = tmp_path / (phase + ".log")
        with log_file.open("w+") as log:
            proc = subprocess.Popen([sys.executable, "-u", "-c", SERVER, str(port_file)],
                                    cwd=ROOT / "src", env=env, stdout=log, stderr=log)
            try:
                deadline = time.monotonic() + 20
                while not port_file.exists() and proc.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.05)
                assert port_file.exists(), log_file.read_text()
                url = "http://127.0.0.1:" + port_file.read_text() + "/"
                result = subprocess.run(["node", str(ROOT / "checks/caption_instructions_browser.cjs"),
                                         chrome, url, str(tmp_path / ("chrome-" + phase)), phase],
                                        cwd=ROOT, text=True, capture_output=True, timeout=70)
                assert result.returncode == 0, result.stdout + result.stderr + log_file.read_text()[-12000:]
                assert "Actual browser:" in result.stdout if phase == "exercise" else "Restart restored" in result.stdout
                print(result.stdout.strip())
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
