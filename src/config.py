import os
from pathlib import Path

WORKSPACE_DIR = Path("/workspace")
WEIGHTS_DIR = WORKSPACE_DIR / "weights"
INPUT_PATH = WORKSPACE_DIR / "input.pickle"
OUTPUT_PATH = WORKSPACE_DIR / "output.json"

LOCAL_WEIGHTS_DIR = Path(__file__).resolve().parent.parent / "weights"
LOCAL_INPUT_PATH = Path(__file__).resolve().parent.parent / "data" / "example-input.pickle"
LOCAL_OUTPUT_DIR = Path(__file__).resolve().parent.parent / "out"

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEV_HOLDOUT_PATH = DATA_DIR / "dev-holdout.json"
TRAIN_PARALLEL_PATH = DATA_DIR / "train-parallel.jsonl"
CORPUS_STATS_PATH = DATA_DIR / "corpus-stats.json"
DEV_COPY_BASELINE_PATH = DATA_DIR / "dev-copy-baseline.json"

PARALLEL_CSV_PATH = Path(__file__).resolve().parent.parent / "dataset" / "ab-ru-parallel.csv"
DEFAULT_DEV_HOLDOUT_SIZE = 3000

MODEL_ID = "google/gemma-4-E2B-it"

DEFAULT_MAX_NEW_TOKENS = 512
MAX_NEW_TOKENS_CAP = 512
MIN_NEW_TOKENS = 64
TOKENS_PER_SOURCE_WORD = 2.0

GENERATION_DO_SAMPLE = False
GENERATION_TEMPERATURE = 0.2
GENERATION_TOP_P = 0.95
GENERATION_TOP_K = 64

ENABLE_REFINE = os.environ.get("ENABLE_REFINE", "0") == "1"
REFINE_MAX_NEW_TOKENS_RATIO = 1.1
REFINE_MIN_SOURCE_CHARS = int(os.environ.get("REFINE_MIN_SOURCE_CHARS", "999999"))

CUDA_EMPTY_CACHE_BETWEEN_ITEMS = os.environ.get("CUDA_EMPTY_CACHE_BETWEEN_ITEMS", "1") == "1"

CONTEST_ITEM_COUNT = 515
CONTEST_TIME_BUDGET_SEC = 30 * 60
DEFAULT_INFERENCE_BATCH_SIZE = int(os.environ.get("INFERENCE_BATCH_SIZE", "8"))
