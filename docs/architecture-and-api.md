# FedAnalytics architecture and API contract (v1)

## Status and design constraints

This package includes the existing dashboard, Flask API, official ABO dataset setup script, MobileNetV2 training pipeline, Flower FedAvg simulation, DP-SGD option, run persistence, and E1–E5 matrix launcher. It does not generate synthetic accuracy, loss, epsilon, or communication figures. The DP accounting/sampling assumptions and full target-OS dependency smoke test still require validation before publication.

## Research architecture

1. **Presentation:** supplied `frontend/index.html` (HTML/CSS/JS retained; no framework migration).
2. **API:** Flask, same-origin JSON endpoints, input validation, run status and dashboard aggregation.
3. **Data:** reproducibly selected ABO small images, five proposal categories, manifest with image path/category/hash/split, fixed global train/validation/test split and documented client partitions.
4. **Model:** ImageNet-pretrained MobileNetV2 with frozen feature extractor and trainable classifier head. Input size and preprocessing are fixed across centralized and federated comparisons.
5. **Federated engine:** Flower clients and FedAvg server strategy. Client datasets remain local to simulated clients; only model parameters/updates and sample counts cross the simulation boundary. This is a single-machine simulation, not deployment across independent organizations.
6. **Privacy:** TensorFlow Privacy DP-SGD on the trainable head, with per-example clipping, Gaussian noise and a supported accountant. Log target epsilon separately from measured epsilon. Store delta, clipping norm, noise multiplier, sampling rate, batch size, local steps, and accountant configuration. Do not label a target epsilon as achieved privacy.
7. **Evaluation/results:** held-out global test set never used for training or tuning; per-round metrics, wall time, serialized upload/download byte counts, config, seed, software versions, warnings and error trace; JSON/CSV and plot exports.
8. **Business analysis:** existing value-model view remains conceptual; business revenue/sharing assumptions must be labelled illustrative and kept separate from measured model metrics.

## Data and experimental controls

- Dataset plan from the proposal: 400 images each from `CELLULAR_PHONE_CASE`, `SHOES`, `CHAIR`, `BACKPACK`, and `WATCH` (approximately 2,000 total).
- Keep a fixed global held-out test set for all centralized and federated runs; split before creating client partitions. The proposal's phrasing about each client's local 80/20 split needs to be reconciled with a global test set to prevent test leakage. Implement a global train/validation/test manifest and distribute only the training portion among clients.
- E1: centralized baseline versus IID FedAvg.
- E2: non-IID Dirichlet partition with alpha 0.1 and 0.5; report client class distributions and repeated seeds.
- E3: 5, 10, and 20 clients; report per-client sample counts so the effects of fragmentation and sample-count changes are visible.
- E4: target epsilon 0.5, 1, 2, 4, 8; report the *accounted* epsilon and delta for each completed run, and record failed/unachievable configurations honestly.
- E5: vary local epochs E and client fraction C; report measured serialized bytes and accuracy. The final sweep values must be pre-registered in the run configuration before the full study.
- Use multiple seeds for final reported comparisons and confidence intervals. A one-seed smoke test is only for engineering verification.
- CPU-only support: keep the MobileNetV2 backbone frozen; make image size, batch size, number of rounds, and client fraction configurable. Do not change these between compared arms unless the experiment explicitly manipulates them.

## API contract

All JSON responses are UTF-8. Errors have a non-2xx HTTP status and an `error` string; no endpoint silently invents results.

### `GET /api/health`
Returns `status`, `service`, `api_version`, `experiments` (number of experiment families, consumed by the existing frontend), `experiment_variants`, and `training_engine_ready`.

### `GET /api/experiments/definitions`
Returns `{"experiments": {<experiment_key>: <definition>}}`.

### `GET /api/dashboard`
Returns `{"runs": [...], "centralized_baseline": <object-or-null>, "results_source": <string>}`. Each run contains `run_id`, `experiment`, `status`, ISO-8601 `started_at`, `config`, `metrics`, and `result` (with `history`, `final_accuracy`, and `elapsed_seconds` when available). Empty results are represented as an empty array, not fabricated records.

### `POST /api/experiments/start`
Request:

```json
{
  "experiment": "E2_non_iid",
  "num_rounds": 20,
  "target_epsilon": 1.0,
  "use_dp": false,
  "seed": 42,
  "num_clients": 10,
  "client_fraction": 1.0,
  "local_epochs": 1,
  "partition_type": "dirichlet",
  "dirichlet_alpha": 0.5
}
```

The preserved UI sends `experiment` and `num_rounds`; the API also supports seed, client count, local epochs, alpha, and DP epsilon overrides. Response on success: `202` with `run_id`, `status`, and normalized `config`. Errors include `400` for invalid input and `409 DATASET_NOT_READY` if the dataset manifest is absent.

### `GET /api/experiments/{run_id}/status`
Returns `run_id`, `status` (`queued`, `running`, `completed`, `failed`, or `interrupted`), `experiment`, normalized `config`, `metrics` (append-only round records), optional `result`, and optional `error`. Each metric has `round`, `accuracy`, `loss`, `num_clients`, `bytes_sent`, `bytes_received`, and elapsed time where available. `accuracy` is global held-out test accuracy unless explicitly labelled otherwise.

### Round metric semantics

- `round`: one-based completed global communication round.
- `accuracy` / `loss`: global held-out test set evaluation after aggregation.
- `num_clients`: clients that actually completed and contributed in that round.
- `bytes_sent` / `bytes_received`: cumulative serialized model-update bytes in the simulation, with the serialization method documented. These are not network-interface packet counts.
- DP fields (when applicable): `target_epsilon`, `achieved_epsilon`, `delta`, `noise_multiplier`, `max_grad_norm`, `accountant`, and `privacy_unit`.

### Run reset semantics

The existing Reset button only resets the browser display and polling state. It must not imply that a server-side run was cancelled or deleted. Server-side cancellation and deletion will be separate explicit endpoints if needed.

## Compatibility and privacy limitations

- Python 3.10/3.11 is the intended environment; the package pins TensorFlow CPU, TensorFlow Privacy, Flower and Ray versions. Installation and end-to-end simulation still need to be smoke-tested on the user's target OS; native Windows Ray/Flower support is experimental.
- Example-level DP protects individual training examples under the configured adjacency assumptions. It does not automatically provide organization/client-level DP.
- ABO product images are public research data; this experiment measures DP-SGD's privacy–utility behaviour, not the real-world confidentiality of sensitive corporate data.
- Secure aggregation is out of scope, matching the proposal. FL without secure aggregation does not make individual updates cryptographically hidden from the server.
