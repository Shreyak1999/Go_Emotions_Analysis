from pathlib import Path
import os

# ====================
# Hugging Face Cache Fix
# ====================
HF_CACHE_DIR = os.path.join(os.getcwd(), "hf_cache")
os.environ["HF_HOME"] = HF_CACHE_DIR
os.environ["TRANSFORMERS_CACHE"] = HF_CACHE_DIR

# Make sure the folder exists
os.makedirs(HF_CACHE_DIR, exist_ok=True)

# ====================
# Paths
# ====================
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw" / "go_emotions_dataset.csv"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

TRAIN_PATH = PROCESSED_DATA_DIR / "train.csv"
VAL_PATH = PROCESSED_DATA_DIR / "val.csv"
TEST_PATH = PROCESSED_DATA_DIR / "test.csv"

LABEL_MAP_PATH = DATA_DIR / "label_map.json"
MODEL_DIR = PROJECT_ROOT / "models"

# ====================
# Training Configurations
# ====================
TRAIN_SIZE = 0.8
VAL_SIZE = 0.1
TEST_SIZE = 0.1
RANDOM_STATE = 42

# ====================
# Model
# ====================
MODEL_NAME = "distilbert-base-uncased"
NUM_LABELS = 28

MAX_LENGTH = 128
BATCH_SIZE = 32
EPOCHS = 5
LEARNING_RATE = 2e-5