<<<<<<< HEAD
# FedAnalytics — full research project

## One-click start
**Windows:** Install Python 3.11, then double-click `run.bat`. It creates `.venv`, installs libraries, downloads official ABO archives, prepares the dataset, and launches the dashboard. The small-image archive is about 3 GB plus listings and extracted storage.

**Linux:** `chmod +x run.sh setup_data.sh && ./run.sh`

Dashboard: http://127.0.0.1:5000

Requirements: Python 3.11 recommended, internet on first run, several GB free disk space, CPU-only supported (8 GB RAM minimum; 16 GB recommended for 20 clients).

Contents include your original `frontend/index.html`, Flask API, MobileNetV2 model, dataset loader and partitioning, Flower simulation/FedAvg, DP noise calibration, official dataset setup script, `run.bat`/`run.sh`, tests, and API/implementation docs.

Research cautions: no synthetic accuracy values are generated. The DP accountant sampling assumptions must be aligned with the optimizer before formal epsilon claims. The simulation is not client-level DP or secure aggregation. Communication values are model-array payload estimates. See `docs/IMPLEMENTATION.md`.
=======
# FedAnalytics_Project

>>>>>>> origin/main
