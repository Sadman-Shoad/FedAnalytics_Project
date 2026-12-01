# API contract

- `GET /api/health`: service and dataset readiness.
- `GET /api/experiments/definitions`: E1–E5 variants.
- `GET /api/dashboard`: persisted runs and centralized baseline summary when present.
- `POST /api/experiments/start`: JSON such as `{"experiment":"E2_non_iid","num_rounds":10,"seed":42,"num_clients":5,"alpha":0.5}`; returns `run_id`.
- `GET /api/experiments/<run_id>/status`: run status, config, per-round metrics, error and result.
- `GET /api/experiments/<run_id>/files/metrics.csv`: download run metrics.

Statuses: `queued`, `running`, `completed`, `failed`. Frontend reset resets only the view, not server records.
