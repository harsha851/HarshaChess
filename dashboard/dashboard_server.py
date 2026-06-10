"""
dashboard_server.py
Flask server that exposes training metrics to the React dashboard.
Reads TensorBoard event files (or a JSON log) and serves metrics as JSON.

Endpoints:
  GET /api/metrics          — all scalar metrics over all iterations
  GET /api/status           — current iteration, total games, buffer size
  GET /api/latest           — latest values of all tracked metrics
  POST /api/log             — append a metric entry (called by trainer.py)

Run: python dashboard/dashboard_server.py
"""

import json
import os
import time
from pathlib import Path
from flask import Flask, jsonify, request
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

LOG_FILE = Path("data/training_log.jsonl")
LOG_FILE.parent.mkdir(parents=True, exist_ok=True)


def _read_log() -> list[dict]:
    if not LOG_FILE.exists():
        return []
    entries = []
    with open(LOG_FILE) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return entries


@app.route("/api/metrics")
def get_metrics():
    """Return all logged metric series."""
    entries = _read_log()
    series: dict[str, list] = {}
    for e in entries:
        for key, val in e.items():
            if key in ("iteration", "timestamp"):
                continue
            if key not in series:
                series[key] = []
            series[key].append({"x": e.get("iteration", 0), "y": val})
    return jsonify(series)


@app.route("/api/status")
def get_status():
    entries = _read_log()
    if not entries:
        return jsonify({"iteration": 0, "total_games": 0, "buffer_size": 0, "running": False})
    latest = entries[-1]
    return jsonify({
        "iteration":   latest.get("iteration", 0),
        "total_games": latest.get("total_games", 0),
        "buffer_size": latest.get("buffer_size", 0),
        "running":     True,
        "last_update": latest.get("timestamp", ""),
    })


@app.route("/api/latest")
def get_latest():
    entries = _read_log()
    if not entries:
        return jsonify({})
    latest = entries[-1]
    return jsonify(latest)


@app.route("/api/log", methods=["POST"])
def log_metrics():
    data = request.get_json()
    if not data:
        return jsonify({"error": "no data"}), 400
    data["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    with open(LOG_FILE, "a") as f:
        f.write(json.dumps(data) + "\n")
    return jsonify({"ok": True})


@app.route("/api/reset", methods=["POST"])
def reset_log():
    if LOG_FILE.exists():
        LOG_FILE.unlink()
    return jsonify({"ok": True})


if __name__ == "__main__":
    print("[Dashboard] Server running at http://localhost:5050")
    app.run(port=5050, debug=False)
