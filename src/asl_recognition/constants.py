from pathlib import Path

SEED = 19644
CLASSES = tuple([chr(code) for code in range(ord("A"), ord("Z") + 1)] + ["DELETE", "NOTHING", "SPACE"])
KAGGLE_SLUG = "grassknoted/asl-alphabet"
ROOT = Path(__file__).resolve().parents[2]

