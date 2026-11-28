"""Central filesystem locations. Each can be overridden with an environment variable."""
import os
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = BACKEND_DIR.parent

DATASET_DIR = Path(os.environ.get("ISL_DATASET_DIR", BACKEND_DIR / "data" / "dataset"))
CHECKPOINT_DIR = Path(os.environ.get("ISL_CHECKPOINT_DIR", BACKEND_DIR / "ml" / "checkpoints"))
REPORT_DIR = Path(os.environ.get("ISL_REPORT_DIR", BACKEND_DIR / "ml" / "reports"))
SIGN_ASSETS_DIR = Path(os.environ.get("ISL_SIGN_ASSETS_DIR", PROJECT_DIR / "assets" / "signs"))
FRONTEND_DIST = PROJECT_DIR / "frontend" / "dist"

ISOLATED_CKPT = CHECKPOINT_DIR / "isolated.pt"
CTC_CKPT = CHECKPOINT_DIR / "ctc.pt"
ALPHABET_CKPT = CHECKPOINT_DIR / "alphabet.pt"  # hand-shape-only fingerspelling classifier

for _d in (DATASET_DIR, CHECKPOINT_DIR, REPORT_DIR):
    _d.mkdir(parents=True, exist_ok=True)
