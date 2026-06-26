"""NLLB training and inference configuration (local only — not in contest Docker)."""

from pathlib import Path

# Base models (Hugging Face).
NLLB_MODEL_600M = "facebook/nllb-200-distilled-600M"
NLLB_MODEL_1_3B = "facebook/nllb-200-distilled-1.3B"
DEFAULT_NLLB_MODEL = NLLB_MODEL_600M

SRC_LANG_CODE = "rus_Cyrl"
TGT_LANG_CODE = "abk_Cyrl"
# Seed embeddings for new abk_Cyrl from closest NLLB Cyrillic neighbor.
ABK_SEED_LANG_CODE = "rus_Cyrl"

CHECKPOINTS_DIR = Path(__file__).resolve().parent.parent / "checkpoints"
DEFAULT_NLLB_CHECKPOINT_DIR = CHECKPOINTS_DIR / "nllb-200-distilled-600M"
DEFAULT_FINETUNED_DIR = CHECKPOINTS_DIR / "nllb-ru-ab-finetuned"

PROBE_SAMPLE_SIZE = 100
PROBE_NUM_BEAMS = 5
PROBE_MAX_LENGTH = 256

# Contest inference (day 5 — aligned with Lezgin NLLB fine-tunes, exa/AlidarAsvarov).
INFERENCE_NUM_BEAMS = 5
INFERENCE_MAX_SOURCE_LENGTH = 256
INFERENCE_MAX_NEW_TOKENS = 256
INFERENCE_MAX_NEW_TOKENS_BASE = 32
INFERENCE_NEW_TOKENS_PER_SRC_TOKEN = 3
INFERENCE_MAX_NEW_TOKENS_MIN = 32

# Training hyperparameters (day 3 baseline — tune on day 4).
TRAIN_LEARNING_RATE = 2e-5
TRAIN_PER_DEVICE_BATCH_SIZE = 8
TRAIN_GRADIENT_ACCUMULATION_STEPS = 2
TRAIN_NUM_EPOCHS = 3
TRAIN_MAX_SOURCE_LENGTH = 256
TRAIN_MAX_TARGET_LENGTH = 256
TRAIN_WARMUP_RATIO = 0.06
TRAIN_WEIGHT_DECAY = 0.01
TRAIN_SAVE_TOTAL_LIMIT = 2
TRAIN_EVAL_STEPS = 500
TRAIN_LOGGING_STEPS = 50
TRAIN_FP16 = True
# M2M100 + Transformers 5.x: label smoothing triggers decoder_inputs_embeds conflict.
TRAIN_LABEL_SMOOTHING = 0.0
TRAIN_BIDIRECTIONAL_PROB = 0.5
