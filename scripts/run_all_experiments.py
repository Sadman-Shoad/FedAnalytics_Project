"""Run the complete E1-E5 matrix against a running local FedAnalytics API."""
from __future__ import annotations
import argparse, json, time, urllib.error, urllib.request

BASE='http://127.0.0.1:5000'

def call(path,method='GET',payload=None,timeout=60):
    data=None if payload is None else json.dumps(payload).encode()
    req=urllib.request.Request(BASE+path,data=data,method=method,headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=timeout) as r:return json.loads(r.read().decode())

def main():
    p=argparse.ArgumentParser();p.add_argument('--rounds',type=int,default=10);p.add_argument('--seeds',default='42',help='comma-separated seeds; use 42,43,44 for repeated runs');p.add_argument('--poll-seconds',type=float,default=3);args=p.parse_args()
    seeds=[int(x.strip()) for x in args.seeds.split(',') if x.strip()]
    variants=[
      ('E1_iid_baseline',{}),('E2_non_iid_a0.1',{}),('E2_non_iid_a0.5',{}),
      ('E3_scale_5',{}),('E3_scale_10',{}),('E3_scale_20',{}),
      ('E4_dp_eps_0.5',{}),('E4_dp_eps_1.0',{}),('E4_dp_eps_2.0',{}),('E4_dp_eps_4.0',{}),('E4_dp_eps_8.0',{}),
      ('E5_comms_E1',{}),('E5_comms_E2',{}),('E5_comms_E5',{}),
      ('E5_comms_E1_C0.5',{}),('E5_comms_E2_C0.5',{}),('E5_comms_E5_C0.5',{}),
    ]
    try: health=call('/api/health')
    except Exception as e: raise SystemExit(f'Cannot connect to {BASE}. Start run.bat/run.sh first. Details: {e}')
    if not health.get('dataset_ready'): raise SystemExit('Dataset not ready. Run setup_data.bat/setup_data.sh first.')
    total=len(variants)*len(seeds);done=0
    print(f'Starting {total} runs ({len(variants)} variants x {len(seeds)} seeds, {args.rounds} rounds each). CPU execution can take many hours.')
    for seed in seeds:
      for experiment,overrides in variants:
        done+=1;payload={'experiment':experiment,'num_rounds':args.rounds,'seed':seed,**overrides}
        print(f'[{done}/{total}] {experiment} seed={seed} rounds={args.rounds}',flush=True)
        try:
          run=call('/api/experiments/start','POST',payload)
          run_id=run['run_id']
          while True:
            time.sleep(args.poll_seconds)
            state=call(f'/api/experiments/{run_id}/status')
            if state.get('status') in {'completed','failed'}:
              print(f"    {state['status']} · final accuracy={state.get('result',{}).get('final_accuracy')} · elapsed={state.get('elapsed_seconds')}s")
              if state.get('error'): print('    ERROR:',state['error'])
              break
        except urllib.error.HTTPError as e:
          print('    HTTP error:',e.code,e.read().decode(errors='replace'))
        except Exception as e: print('    Run error:',repr(e))
    print('Matrix submission complete. Open the dashboard or inspect results/runs/<run_id>/ and each metrics.csv.')
if __name__=='__main__':main()
