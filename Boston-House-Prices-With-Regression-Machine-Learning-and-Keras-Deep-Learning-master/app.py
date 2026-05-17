from pathlib import Path
import os
import subprocess
import sys
import threading
import logging
from flask import Flask, jsonify, render_template, request, send_from_directory, make_response

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "dashboard_data.json"
SCRIPT_FILE = BASE_DIR / "Boston_ANN_vs_LinearRegression_Comparison.py"

app = Flask(__name__, template_folder="templates", static_folder="static")

# Silence per-request polling logs in terminal.
logging.getLogger("werkzeug").setLevel(logging.ERROR)

run_state = {
    "process": None,
    "running": False,
    "return_code": None,
    "mode": None,
    "logs": [],
}
run_lock = threading.Lock()


def _append_log(line: str):
    run_state["logs"].append(line.rstrip("\n"))
    if len(run_state["logs"]) > 300:
        run_state["logs"] = run_state["logs"][-300:]


def _watch_process(proc: subprocess.Popen):
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            with run_lock:
                _append_log(line)
        code = proc.wait()
    except Exception as exc:
        with run_lock:
            _append_log(f"[dashboard] Runner error: {exc}")
        code = -1

    with run_lock:
        run_state["return_code"] = code
        run_state["running"] = False
        run_state["process"] = None


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/data")
def api_data():
    if not DATA_FILE.exists():
        return jsonify({
            "error": "dashboard_data.json not found. Run Boston_ANN_vs_LinearRegression_Comparison.py first."
        }), 404

    return send_from_directory(BASE_DIR, DATA_FILE.name, mimetype="application/json")


@app.route("/plots/<path:filename>")
def plots(filename: str):
    response = make_response(send_from_directory(BASE_DIR, filename))
    # Prevent browser caching of graph images so fresh data always shows
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response


@app.route("/api/run", methods=["POST"])
def api_run():
    mode = (request.get_json(silent=True) or {}).get("mode", "fast")
    fast_mode = True  # Default to fast mode for better UX
    if mode == "full":
        fast_mode = False

    with run_lock:
        if run_state["running"]:
            return jsonify({"error": "Analysis is already running."}), 409

        if not SCRIPT_FILE.exists():
            return jsonify({"error": f"Script not found: {SCRIPT_FILE.name}"}), 404

        run_state["logs"] = []
        run_state["return_code"] = None
        run_state["mode"] = "fast" if fast_mode else "full"

        env = os.environ.copy()
        env["DASHBOARD_FAST"] = "1" if fast_mode else "0"
        env["PYTHONUNBUFFERED"] = "1"

        proc = subprocess.Popen(
            [sys.executable, str(SCRIPT_FILE)],
            cwd=str(BASE_DIR),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )

        run_state["process"] = proc
        run_state["running"] = True
        _append_log(f"[dashboard] Started analysis in {run_state['mode']} mode (FAST_MODE={env['DASHBOARD_FAST']})")

        watcher = threading.Thread(target=_watch_process, args=(proc,), daemon=True)
        watcher.start()

    return jsonify({"ok": True, "mode": run_state["mode"]})


@app.route("/api/status")
def api_status():
    with run_lock:
        return jsonify({
            "running": run_state["running"],
            "return_code": run_state["return_code"],
            "mode": run_state["mode"],
            "logs": run_state["logs"][-40:],
            "has_data": DATA_FILE.exists(),
        })


if __name__ == "__main__":
    host = "127.0.0.1"
    port = 5000
    print(f"Dashboard URL: http://{host}:{port}")
    app.run(host=host, port=port, debug=True)
