import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("BER_DATA_DIR", ROOT / "data_parquet"))
OUT_DIR = Path(os.getenv("BER_OUT_DIR", ROOT / "output"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = OUT_DIR / "lgbm_model.txt"
CONFIG_PATH = OUT_DIR / "model_config.pkl"

# Inference thresholds
T_KEEP = float(os.getenv("BER_T_KEEP", "0.90"))
T_TOP = float(os.getenv("BER_T_TOP", "0.90"))
MAX_MATCHES = int(os.getenv("BER_MAX_MATCHES", "10"))