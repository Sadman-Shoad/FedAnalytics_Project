from __future__ import annotations
import json, os, threading, time, uuid, traceback
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import tensorflow as tf
from .config import RUNS_ROOT, MODELS_ROOT, SEED, BATCH_SIZE
from .data import load_data, partition_clients, make_tf_dataset
from .model import create_model, compile_model, get_weights, set_weights
from .privacy import calibrate_noise

LOCK=threading.RLock()
RUNS={}
EXPERIMENTS={
 "E1_iid_baseline":{"id":"E1","name":"IID centralized vs FedAvg","partition_type":"iid","num_clients":5,"use_dp":False,"local_epochs":1},
 "E2_non_iid":{"id":"E2","name":"Non-IID Dirichlet partition alpha=0.5","partition_type":"dirichlet","alpha":0.5,"num_clients":5,"use_dp":False,"local_epochs":1},
 "E2_non_iid_a0.1":{"id":"E2","name":"Non-IID Dirichlet partition alpha=0.1","partition_type":"dirichlet","alpha":0.1,"num_clients":5,"use_dp":False,"local_epochs":1},
 "E2_non_iid_a0.5":{"id":"E2","name":"Non-IID Dirichlet partition alpha=0.5","partition_type":"dirichlet","alpha":0.5,"num_clients":5,"use_dp":False,"local_epochs":1},
 "E3_scale_5":{"id":"E3","name":"Scalability: 5 clients","partition_type":"iid","num_clients":5,"use_dp":False,"local_epochs":1},
 "E3_scale_10":{"id":"E3","name":"Scalability: 10 clients","partition_type":"iid","num_clients":10,"use_dp":False,"local_epochs":1},
 "E3_scale_20":{"id":"E3","name":"Scalability: 20 clients","partition_type":"iid","num_clients":20,"use_dp":False,"local_epochs":1},
 "E4_dp_eps_0.5":{"id":"E4","name":"Differential privacy epsilon 0.5","partition_type":"iid","num_clients":5,"use_dp":True,"target_epsilon":0.5,"local_epochs":1},
 "E4_dp_eps_1.0":{"id":"E4","name":"Differential privacy epsilon 1.0","partition_type":"iid","num_clients":5,"use_dp":True,"target_epsilon":1.0,"local_epochs":1},
 "E4_dp_eps_2.0":{"id":"E4","name":"Differential privacy epsilon 2.0","partition_type":"iid","num_clients":5,"use_dp":True,"target_epsilon":2.0,"local_epochs":1},
 "E4_dp_eps_4.0":{"id":"E4","name":"Differential privacy epsilon 4.0","partition_type":"iid","num_clients":5,"use_dp":True,"target_epsilon":4.0,"local_epochs":1},
 "E4_dp_eps_8.0":{"id":"E4","name":"Differential privacy epsilon 8.0","partition_type":"iid","num_clients":5,"use_dp":True,"target_epsilon":8.0,"local_epochs":1},
 "E5_comms_E1":{"id":"E5","name":"Communication cost: E=1, C=1.0","partition_type":"iid","num_clients":5,"use_dp":False,"local_epochs":1,"client_fraction":1.0},
 "E5_comms_E2":{"id":"E5","name":"Communication cost: E=2, C=1.0","partition_type":"iid","num_clients":5,"use_dp":False,"local_epochs":2,"client_fraction":1.0},
 "E5_comms_E5":{"id":"E5","name":"Communication cost: E=5, C=1.0","partition_type":"iid","num_clients":5,"use_dp":False,"local_epochs":5,"client_fraction":1.0},
 "E5_comms_E1_C0.5":{"id":"E5","name":"Communication cost: E=1, C=0.5","partition_type":"iid","num_clients":5,"use_dp":False,"local_epochs":1,"client_fraction":0.5},
 "E5_comms_E2_C0.5":{"id":"E5","name":"Communication cost: E=2, C=0.5","partition_type":"iid","num_clients":5,"use_dp":False,"local_epochs":2,"client_fraction":0.5},
 "E5_comms_E5_C0.5":{"id":"E5","name":"Communication cost: E=5, C=0.5","partition_type":"iid","num_clients":5,"use_dp":False,"local_epochs":5,"client_fraction":0.5},
}


def utcnow(): return datetime.now(timezone.utc).isoformat()
def _run_path(run_id): return RUNS_ROOT/run_id

def _persist(run):
    p=_run_path(run["run_id"]); p.mkdir(parents=True,exist_ok=True)
    (p/"run.json").write_text(json.dumps(run,indent=2,default=str),encoding="utf-8")
    metrics=run.get("metrics",[])
    if metrics:
        import csv
        with (p/"metrics.csv").open("w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=list(metrics[0].keys()));w.writeheader();w.writerows(metrics)

def all_runs():
    with LOCK:
        runs=[dict(r) for r in RUNS.values()]
    # include runs from earlier server sessions
    for p in RUNS_ROOT.glob("*/run.json"):
        try:
            item=json.loads(p.read_text(encoding="utf-8"))
            if not any(r.get("run_id")==item.get("run_id") for r in runs): runs.append(item)
        except Exception: pass
    runs.sort(key=lambda r:r.get("started_at", ""))
    return runs

def create_run(payload):
    key=payload.get("experiment")
    if key not in EXPERIMENTS: raise ValueError(f"Unknown experiment key. Allowed: {', '.join(EXPERIMENTS)}")
    cfg=dict(EXPERIMENTS[key])
    rounds=payload.get("num_rounds",10)
    if not isinstance(rounds,int) or isinstance(rounds,bool) or not 1<=rounds<=100: raise ValueError("num_rounds must be an integer from 1 to 100")
    cfg.update({"experiment":key,"num_rounds":rounds,"seed":int(payload.get("seed",SEED)),"batch_size":int(payload.get("batch_size",BATCH_SIZE)),"image_size":160,"model":"MobileNetV2 frozen ImageNet backbone + classifier head","device":"CPU","engine":"Flower Simulation Runtime","results_source":"measured_training"})
    if "num_clients" in payload: cfg["num_clients"]=int(payload["num_clients"])
    if "local_epochs" in payload: cfg["local_epochs"]=int(payload["local_epochs"])
    if "alpha" in payload: cfg["alpha"]=float(payload["alpha"])
    if "target_epsilon" in payload and cfg["use_dp"]:
        cfg["target_epsilon"]=float(payload["target_epsilon"])
        if not 0.1 <= cfg["target_epsilon"] <= 20: raise ValueError("target_epsilon must be between 0.1 and 20")
    if cfg["num_clients"]<2 or cfg["num_clients"]>20: raise ValueError("num_clients must be between 2 and 20")
    if not 0 < float(cfg.get("client_fraction",1.0)) <= 1: raise ValueError("client_fraction must be in (0, 1]")
    run={"run_id":uuid.uuid4().hex[:12],"experiment":key,"name":cfg["name"],"status":"queued","started_at":utcnow(),"completed_at":None,"config":cfg,"metrics":[],"error":None,"result":{},"override":{"num_rounds":rounds}}
    with LOCK: RUNS[run["run_id"]]=run
    _persist(run)
    thread=threading.Thread(target=_run, args=(run["run_id"],), daemon=True)
    thread.start()
    return run

def _update(run_id, **changes):
    with LOCK:
        run=RUNS[run_id];run.update(changes);_persist(run)

def _append_metric(run_id, metric):
    with LOCK:
        run=RUNS[run_id];run["metrics"].append(metric);_persist(run)

def _run(run_id):
    start=time.time()
    try:
        with LOCK: run=RUNS[run_id];cfg=dict(run["config"])
        _update(run_id,status="running",engine_status="loading_dataset")
        manifest,train_records,test_records=load_data()
        if len(train_records)<cfg["num_clients"]*2: raise RuntimeError("Too few training images for selected client count")
        tf.keras.utils.set_random_seed(cfg["seed"])
        tf.config.threading.set_intra_op_parallelism_threads(2)
        tf.config.threading.set_inter_op_parallelism_threads(2)
        clients=partition_clients(train_records,cfg["num_clients"],cfg["partition_type"],cfg.get("alpha",0.5),cfg["seed"])
        if cfg["use_dp"]:
            min_client=min(len(c) for c in clients)
            batch=cfg["batch_size"]
            steps_per_epoch=max(1,min_client//batch)
            total_steps=steps_per_epoch*cfg["local_epochs"]*cfg["num_rounds"]
            privacy=calibrate_noise(cfg["target_epsilon"], min(1e-5,1/(max(len(train_records),1)**1.1)), min(batch/min_client,1.0), total_steps)
            cfg["privacy_accounting"]=privacy
            cfg["privacy_unit"]="example-level within each simulated client; not organization/client-level DP"
            cfg["l2_norm_clip"]=1.0
            _update(run_id,config=cfg)
        model=create_model(len(manifest["classes"]),pretrained=True)
        # Ensure the pretrained model is downloaded once on the coordinator before Flower workers start.
        initial_weights=get_weights(model)
        test_ds=make_tf_dataset(test_records,training=False,batch_size=cfg["batch_size"])
        test_count=len(test_records)
        # E1 trains a centralized comparator from the exact same initial global weights and fixed split.
        if cfg["id"] == "E1":
            central=create_model(len(manifest["classes"]),pretrained=False)
            set_weights(central,initial_weights)
            compile_model(central,learning_rate=0.001)
            central_ds=make_tf_dataset(train_records,training=True,batch_size=cfg["batch_size"])
            central_start=time.time()
            central.fit(central_ds,epochs=cfg["num_rounds"]*cfg["local_epochs"],verbose=0)
            central.compile(loss="sparse_categorical_crossentropy",metrics=["accuracy"])
            central_loss,central_acc=central.evaluate(test_ds,verbose=0)
            central_result={"accuracy":float(central_acc),"loss":float(central_loss),"final_accuracy":float(central_acc),"final_loss":float(central_loss),"elapsed_seconds":round(time.time()-central_start,2),"epochs":cfg["num_rounds"]*cfg["local_epochs"],"test_samples":test_count,"results_source":"measured_centralized_training"}
            _update(run_id,centralized_baseline=central_result)
            central.save(_run_path(run_id)/"centralized_baseline.keras")
        # Flower's simulation API performs actual federated rounds and weighted FedAvg.
        import flwr as fl
        from flwr.common import ndarrays_to_parameters
        from flwr.server.strategy import FedAvg
        from flwr.server import ServerConfig
        from flwr.simulation import start_simulation
        run_start=time.time()
        traffic={"bytes_sent":0,"bytes_received":0}
        client_local_cfg={"rounds":cfg["num_rounds"],"local_epochs":cfg["local_epochs"],"batch_size":cfg["batch_size"],"use_dp":cfg["use_dp"],"privacy":cfg.get("privacy_accounting"),"learning_rate":0.001}
        # Flower clients need local records and config; the closure intentionally keeps client data local to simulated client processes.
        def client_fn(cid):
            idx=int(cid); records=clients[idx]
            class Client(fl.client.NumPyClient):
                def get_parameters(self,config):
                    local=create_model(len(manifest["classes"]),pretrained=False)
                    return get_weights(local)
                def fit(self,parameters,config):
                    local=create_model(len(manifest["classes"]),pretrained=False)
                    set_weights(local,parameters)
                    dp_cfg=None
                    if client_local_cfg["use_dp"]:
                        # Use calibrated noise and per-example clipping. DP optimizer clips gradients per microbatch.
                        dp_cfg={"batch_size":client_local_cfg["batch_size"],"l2_norm_clip":1.0,"noise_multiplier":client_local_cfg["privacy"]["noise_multiplier"]}
                    compile_model(local,client_local_cfg["learning_rate"],dp_cfg)
                    ds=make_tf_dataset(records,training=True,batch_size=client_local_cfg["batch_size"],dp=client_local_cfg["use_dp"])
                    local.fit(ds,epochs=client_local_cfg["local_epochs"],verbose=0)
                    weights=get_weights(local)
                    sent=sum(w.nbytes for w in parameters); received=sum(w.nbytes for w in weights)
                    return weights,len(records),{"bytes_sent":int(sent),"bytes_received":int(received),"local_samples":len(records)}
                def evaluate(self,parameters,config):
                    local=create_model(len(manifest["classes"]),pretrained=False);set_weights(local,parameters)
                    local.compile(loss="sparse_categorical_crossentropy",metrics=["accuracy"])
                    ds=make_tf_dataset(records,training=False,batch_size=cfg["batch_size"])
                    loss,acc=local.evaluate(ds,verbose=0)
                    return float(loss),len(records),{"accuracy":float(acc)}
            return Client().to_client()
        def evaluate_global(server_round, parameters, config):
            # FedAvg passes NumPy arrays to evaluate_fn (already decoded).
            set_weights(model,parameters)
            model.compile(loss="sparse_categorical_crossentropy",metrics=["accuracy"])
            loss,acc=model.evaluate(test_ds,verbose=0)
            metric={"round":int(server_round),"accuracy":float(acc),"loss":float(loss),"num_clients":int(traffic.get("active_clients",cfg["num_clients"])),"configured_clients":cfg["num_clients"],"bytes_sent":int(traffic["bytes_sent"]),"bytes_received":int(traffic["bytes_received"]),"elapsed_seconds":round(time.time()-run_start,2),"metric_source":"measured_global_test_set","communication_measurement":"serialized Flower model tensor payloads; excludes transport framing and protocol overhead"}
            if cfg["use_dp"]: metric["epsilon_target"]=cfg["target_epsilon"]
            _append_metric(run_id,metric)
            return float(loss),{"accuracy":float(acc)}
        def fit_config(server_round): return {"server_round":server_round}
        class TrackingFedAvg(FedAvg):
            def aggregate_fit(self, server_round, results, failures):
                # Count serialized tensor payload bytes in both directions; protocol framing is excluded.
                down_bytes=sum(len(tensor) for tensor in ndarrays_to_parameters(initial_weights).tensors) * len(results)
                up_bytes=sum(sum(len(tensor) for tensor in fit_res.parameters.tensors) for _,fit_res in results)
                aggregated=super().aggregate_fit(server_round,results,failures)
                traffic["bytes_sent"] += int(down_bytes)
                traffic["bytes_received"] += int(up_bytes)
                traffic["active_clients"] = len(results)
                return aggregated
        client_fraction=float(cfg.get("client_fraction",1.0))
        min_fit=max(2,int(np.ceil(cfg["num_clients"]*client_fraction)))
        strategy=TrackingFedAvg(fraction_fit=client_fraction,min_fit_clients=min_fit,min_available_clients=cfg["num_clients"],fraction_evaluate=0.0,initial_parameters=ndarrays_to_parameters(initial_weights),evaluate_fn=evaluate_global,on_fit_config_fn=fit_config,accept_failures=False)
        # Set a conservative single-thread CPU resource profile; Ray/Flower simulation supports Linux and is experimental on Windows.
        start_simulation(client_fn=client_fn,num_clients=cfg["num_clients"],config=ServerConfig(num_rounds=cfg["num_rounds"]),strategy=strategy,client_resources={"num_cpus":1,"num_gpus":0.0})
        with LOCK: final_metrics=list(RUNS[run_id]["metrics"])
        final=final_metrics[-1] if final_metrics else {}
        _update(run_id,status="completed",completed_at=utcnow(),elapsed_seconds=round(time.time()-start,2),result={"final_accuracy":final.get("accuracy"),"final_loss":final.get("loss"),"test_samples":test_count,"classes":manifest["classes"],"privacy":cfg.get("privacy_accounting"),"results_source":"measured_training"},engine_status="completed")
        # Save final global weights to a named artifact; use final evaluated weights.
        if final_metrics:
            model.compile(loss="sparse_categorical_crossentropy",metrics=["accuracy"])
            model.save(_run_path(run_id)/"global_model.keras")
    except Exception as e:
        traceback.print_exc()
        _update(run_id,status="failed",completed_at=utcnow(),elapsed_seconds=round(time.time()-start,2),error=f"{type(e).__name__}: {e}",engine_status="failed")
