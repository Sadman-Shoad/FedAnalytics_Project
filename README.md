# FedAnalytics Project

A federated learning research platform for image classification using the Amazon Berkeley Objects (ABO) dataset. The project provides a web dashboard for configuring experiments, starting training runs, and viewing their results.

## Features

- Flask-based backend and web dashboard
- Federated learning experiments using Flower and FedAvg
- MobileNetV2 image-classification model with a frozen ImageNet backbone and trainable classifier head
- IID and non-IID data partitioning experiments
- Experiments comparing client counts, privacy parameters, and local training epochs
- Differential privacy mechanisms and privacy accounting
- Experiment status tracking and downloadable result files
- CPU-based execution support

## Project Requirements

- Python 3.11
- Windows 10/11 or Ubuntu 22.04+
- Internet access for downloading the dataset and model weights
- Several GB of free disk space
- At least 8 GB RAM recommended; 16 GB is preferable for larger client simulations

CPU training can be slow. Start with a small number of clients and training rounds when testing the application.

## Dataset Setup

This project uses the **Amazon Berkeley Objects (ABO)** dataset.

Dataset source: https://amazon-berkeley-objects.s3.amazonaws.com/index.html

Download and extract the ABO listings archive and small-image archive. Place the extracted data in the following structure:

```text
FedAnalytics_Project/
├── data/
│   └── raw/
│       ├── metadata/
│       │   ├── listings_*.json.gz
│       │   └── images.csv or images.csv.gz
│       └── small/
│           └── extracted image files
```

The setup script reads the local metadata and image files, selects five product categories, verifies the images, and prepares the processed dataset.

The five categories are:

1. CELLULAR_PHONE_CASE
2. SHOES
3. CHAIR
4. BACKPACK
5. WATCH

The script selects up to 400 verified images per category and creates a stratified 80/20 training and testing split. It requires at least 20 verified images in each category.

The prepared dataset is saved under `data/processed/`.

**Important:** The dataset archives must be downloaded and extracted before running the setup script. The script does not automatically download the raw archives.

Dataset license: CC BY 4.0. Attribute Amazon.com and cite the ABO CVPR 2022 paper when using the dataset.

## Installation and Running

### Windows

1. Install Python 3.11.
2. Download or clone this repository.
3. Make sure the ABO dataset has been extracted into `data/raw/` using the structure above.
4. Open the project folder.
5. Double-click `run.bat`.

Alternatively, run:

```bat
run.bat
```

The startup script creates a virtual environment if necessary, installs dependencies, checks the environment and dataset, prepares the dataset if needed, and starts the Flask application.

### Linux

Install Python 3.10 or 3.11 and make sure the ABO dataset is available in `data/raw/`.

Run:

```bash
chmod +x run.sh
./run.sh
```

The script creates a virtual environment, installs dependencies, checks the environment, prepares the dataset if needed, and starts the application.

### Dashboard

After the server starts, open:

http://127.0.0.1:5000

The first training run may download the pretrained ImageNet weights used by MobileNetV2.

## Running Experiments

The dashboard provides experiment configurations for the following research areas:

| Experiment | Purpose |
|---|---|
| E1 – IID Baseline | Establish a baseline using IID data |
| E2 – Non-IID | Study the effect of non-IID client data |
| E3 – Client Count | Compare 5, 10, and 20 clients |
| E4 – Privacy | Compare privacy settings with epsilon values of 0.5, 1, 2, 4, and 8 |
| E5 – Local Epochs | Compare 1, 2, and 5 local training epochs |

Experiments can be started through the web dashboard. The API provides endpoints for starting experiments, checking their status, and retrieving results.

To run the sequential experiment sweep:

**Windows:**

```bat
run_all_experiments.bat
```

**Linux:**

```bash
./run_all_experiments.sh 10 42,43,44
```

The full experiment matrix can be computationally expensive. Begin with smaller runs before attempting the complete sweep.

## Project Structure

```text
FedAnalytics_Project/
│
├── app.py
├── run.bat
├── run.sh
├── requirements.txt
│
├── frontend/
│   └── index.html
│
├── fedanalytics/
│   ├── api.py
│   ├── config.py
│   ├── data.py
│   ├── experiment.py
│   ├── model.py
│   └── privacy.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
├── results/
├── logs/
│
├── scripts/
│   ├── check_dataset.py
│   ├── check_environment.py
│   ├── setup_data.py
│   └── run_all_experiments.py
│
├── schemas/
├── docs/
└── tests/
```

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Serves the dashboard |
| GET | `/api/health` | Checks application and dataset status |
| GET | `/api/experiments/definitions` | Returns experiment configurations |
| GET | `/api/dashboard` | Returns experiment runs and baseline information |
| POST | `/api/experiments/start` | Starts a new experiment |
| GET | `/api/experiments/{run_id}/status` | Checks an experiment's status |
| GET | `/api/experiments/{run_id}/files/{filename}` | Downloads an experiment result file |

## Research Limitations

Please consider the following limitations when interpreting results:

- The differential privacy accountant currently assumes Poisson-subsampled Gaussian steps, while the optimizer uses shuffled minibatches. This mismatch must be resolved or validated before making formal epsilon guarantees.
- The implemented privacy mechanism is example-level privacy within simulated clients, not client-level or organization-level differential privacy.
- Secure aggregation is not implemented.
- Communication measurements estimate model-array payload sizes, not complete network transport overhead.
- Flower Ray simulation may have compatibility issues on native Windows. WSL2 is an alternative if simulation fails.

These limitations are important when presenting or interpreting formal privacy and communication-efficiency claims.

## Documentation

Additional technical details are available in:

- `docs/IMPLEMENTATION.md`
- `docs/API_CONTRACT.md`
- `docs/architecture-and-api.md`

## Testing

Run the test suite using:

```bash
python -m pytest
```

## License and Dataset Attribution

The ABO dataset is licensed under CC BY 4.0. Follow its attribution requirements and cite the original Amazon Berkeley Objects CVPR 2022 publication when using the dataset.

This repository's code and research materials should be evaluated according to their own applicable licenses and attribution requirements.