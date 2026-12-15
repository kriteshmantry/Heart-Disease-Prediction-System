"""Vercel build step: copy the API code and the trained model from the repo root into this folder,
so the deployed function contains one copy of the real code instead of a duplicate kept by hand."""
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

shutil.copytree(ROOT / "src", HERE / "src", dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
(HERE / "models").mkdir(exist_ok=True)
shutil.copy2(ROOT / "models" / "model.joblib", HERE / "models" / "model.joblib")   # fails loudly if missing
print("copy_source: copied src/ and models/model.joblib")
