from __future__ import annotations
from flask import Flask, jsonify, request, send_from_directory
from pathlib import Path
from .experiment import EXPERIMENTS, RUNS, LOCK, all_runs, create_run, _run_path
from .config import ROOT, PROCESSED_ROOT

app=Flask(__name__,static_folder=None)
FRONTEND=ROOT/"frontend"

@app.get("/")
def index(): return send_from_directory(FRONTEND,"index.html")

@app.get("/api/health")
def health():
    ready=(PROCESSED_ROOT/"manifest.json").exists()
    return jsonify({"status":"ok","service":"FedAnalytics","api_version":"2.0","experiments":5,"experiment_variants":len(EXPERIMENTS),"training_engine_ready":True,"dataset_ready":ready,"device":"CPU","metrics_policy":"Only measured training metrics are recorded; no synthetic research metrics."})

@app.get("/api/experiments/definitions")
def definitions(): return jsonify({"experiments":EXPERIMENTS})

@app.get("/api/dashboard")
def dashboard():
    runs=all_runs()
    baseline=None
    for r in runs:
        if r.get("experiment")=="E1_iid_baseline" and r.get("status")=="completed":
            baseline=r.get("centralized_baseline") or {"run_id":r.get("run_id"),"final_accuracy":r.get("result",{}).get("final_accuracy"),"final_loss":r.get("result",{}).get("final_loss"),"elapsed_seconds":r.get("elapsed_seconds"),"results_source":"measured_training"};break
    return jsonify({"runs":runs,"centralized_baseline":baseline,"results_source":"measured_training_or_empty"})

@app.post("/api/experiments/start")
def start():
    payload=request.get_json(silent=True) or {}
    if not (PROCESSED_ROOT/"manifest.json").exists():
        return jsonify({"error":"ABO dataset is not prepared. Run setup_data.bat or setup_data.sh, then restart the app.","code":"DATASET_NOT_READY"}),409
    try: run=create_run(payload)
    except (ValueError,TypeError) as e: return jsonify({"error":str(e)}),400
    return jsonify({"run_id":run["run_id"],"status":run["status"],"config":run["config"]}),202

@app.get("/api/experiments/<run_id>/status")
def status(run_id):
    with LOCK: run=RUNS.get(run_id)
    if run is None:
        p=_run_path(run_id)/"run.json"
        if p.exists():
            import json;run=json.loads(p.read_text(encoding="utf-8"))
        else:return jsonify({"error":"Unknown run_id","run_id":run_id}),404
    return jsonify(run)

@app.get("/api/experiments/<run_id>/files/<path:filename>")
def run_file(run_id,filename):
    folder=_run_path(run_id).resolve()
    target=(folder/filename).resolve()
    if folder not in target.parents:return jsonify({"error":"Invalid path"}),400
    if not target.exists():return jsonify({"error":"File not found"}),404
    return send_from_directory(folder,filename,as_attachment=True)
