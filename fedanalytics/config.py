from pathlib import Path
import os
ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.getenv("FEDANALYTICS_DATA", ROOT / "data"))
RAW_ROOT = DATA_ROOT / "raw" / "abo"
PROCESSED_ROOT = DATA_ROOT / "processed"
RESULTS_ROOT = ROOT / "results"
RUNS_ROOT = RESULTS_ROOT / "runs"
MODELS_ROOT = ROOT / "models"
IMAGE_SIZE = int(os.getenv("FEDANALYTICS_IMAGE_SIZE", "160"))
BATCH_SIZE = int(os.getenv("FEDANALYTICS_BATCH_SIZE", "16"))
SEED = int(os.getenv("FEDANALYTICS_SEED", "42"))
DEFAULT_CLIENTS = int(os.getenv("FEDANALYTICS_CLIENTS", "5"))
DEFAULT_LOCAL_EPOCHS = int(os.getenv("FEDANALYTICS_LOCAL_EPOCHS", "1"))
