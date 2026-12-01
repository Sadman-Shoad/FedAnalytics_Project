from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from fedanalytics.api import app

def test_health():
 r=app.test_client().get('/api/health'); assert r.status_code==200; assert r.json['service']=='FedAnalytics'

def test_definitions_has_e1_to_e5():
 d=app.test_client().get('/api/experiments/definitions').json['experiments']; assert {'E1','E2','E3','E4','E5'} <= {v['id'] for v in d.values()}

def test_unknown_experiment_rejected():
 r=app.test_client().post('/api/experiments/start',json={'experiment':'fake','num_rounds':1}); assert r.status_code in (400,409)

def test_frontend_served():
 r=app.test_client().get('/'); assert r.status_code==200; assert b'FedAnalytics' in r.data
