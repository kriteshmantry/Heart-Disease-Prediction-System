"""Stage 5: train, tune and compare Logistic Regression, Random Forest, XGBoost and an SVM.

Everything here uses the TRAINING split only (80%). The test split is reserved for Stage 6.
Run from the project root:  python -m src.train
"""
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import fbeta_score, make_scorer
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from xgboost import XGBClassifier

from src.preprocess import build_preprocessor, clean, split_xy

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models" / "candidates"
RESULTS_JSON = ROOT / "reports" / "cv_results.json"

RANDOM_STATE = 42
TEST_SIZE = 0.2
INDICATOR_COLS = ("ca", "thal", "slope")   # the "was missing" flag experiment (never chol/fbs, see EDA)
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

# Recall first: a missed sick patient is worse than a false alarm. F2 weighs recall 2x precision.
SCORING = {
    "f2": make_scorer(fbeta_score, beta=2),
    "recall": "recall",
    "precision": "precision",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "accuracy": "accuracy",
}
SELECT_BY = "f2"


def load_clean() -> pd.DataFrame:
    from src.load_data import read_raw
    return clean(read_raw())


def get_split(df: pd.DataFrame):
    """The one fixed 80/20 split used by every stage. Stratified: same disease rate in both parts."""
    X, y = split_xy(df)
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)


def candidates() -> dict:
    """Each model as (pipeline, hyperparameter grid). The grid also tries both preprocessor variants."""
    prep_options = [build_preprocessor(), build_preprocessor(INDICATOR_COLS)]
    return {
        "logistic_regression": (
            Pipeline([("prep", build_preprocessor()), ("model", LogisticRegression(max_iter=2000))]),
            {"prep": prep_options, "model__C": [0.01, 0.1, 1.0, 10.0]},
        ),
        "random_forest": (
            Pipeline([("prep", build_preprocessor()),
                      ("model", RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=1))]),
            {"prep": prep_options, "model__max_depth": [None, 5, 8], "model__min_samples_leaf": [1, 3, 5]},
        ),
        "xgboost": (
            Pipeline([("prep", build_preprocessor()),
                      ("model", XGBClassifier(eval_metric="logloss", subsample=0.8, random_state=RANDOM_STATE,
                                              n_jobs=1))]),
            {"prep": prep_options, "model__max_depth": [2, 3, 4],
             "model__learning_rate": [0.03, 0.1], "model__n_estimators": [200, 400]},
        ),
        # An SVM gives a score, not a probability: Platt scaling (a logistic curve fitted on held-out folds)
        # turns the score into one. ensemble=False keeps a single SVM trained on all training rows.
        "svm": (
            Pipeline([("prep", build_preprocessor(impute="iterative")),
                      ("model", CalibratedClassifierCV(SVC(), method="sigmoid", ensemble=False))]),
            {"prep": [build_preprocessor(impute="iterative"), build_preprocessor(INDICATOR_COLS, impute="iterative")],
             "model__estimator__C": [0.1, 0.3, 1.0, 3.0, 10.0],
             "model__estimator__gamma": ["scale", 0.01, 0.03, 0.1]},
        ),
    }


def has_flags(prep) -> bool:
    return any(name == "missing" for name, *_ in prep.transformers)


def best_without_flags(cv_results: dict) -> int:
    """GridSearchCV refit rule: best F2 among configs WITHOUT missing flags.

    The flags are scored (the experiment) but never shipped: `ca`/`thal` are missing for ~all
    non-Cleveland patients, so a flag mostly encodes the hospital, and app users always fill
    every field, so the flag would be 0 for every real prediction.
    """
    flags = np.array([has_flags(p) for p in cv_results["param_prep"]])
    return int(np.argmax(np.where(flags, -np.inf, cv_results[f"mean_test_{SELECT_BY}"])))


def summarize(search: GridSearchCV) -> dict:
    r, i = search.cv_results_, search.best_index_
    params = {k: v for k, v in search.best_params_.items() if k != "prep"}
    params["missing_flags"] = has_flags(search.best_params_["prep"])
    flags = np.array([has_flags(p) for p in r["param_prep"]])
    return {
        "best_params": params,
        "cv": {m: {"mean": round(float(r[f"mean_test_{m}"][i]), 4), "std": round(float(r[f"std_test_{m}"][i]), 4)}
               for m in SCORING},
        # Best F2 reachable with and without the missing-value flags: the experiment's answer.
        "missing_flag_experiment": {
            "best_f2_without_flags": round(float(r[f"mean_test_{SELECT_BY}"][~flags].max()), 4),
            "best_f2_with_flags": round(float(r[f"mean_test_{SELECT_BY}"][flags].max()), 4),
        },
        "configs_tried": len(r["params"]),
    }


def main():
    df = load_clean()
    X_train, X_test, y_train, y_test = get_split(df)
    print(f"Train: {len(X_train)} patients ({y_train.mean():.1%} disease) | "
          f"Test (held out): {len(X_test)} ({y_test.mean():.1%} disease)\n")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    results = {"train_size": len(X_train), "test_size": len(X_test), "cv_folds": CV.n_splits,
               "selected_by": SELECT_BY, "models": {}}
    for name, (pipe, grid) in candidates().items():
        t = time.time()
        search = GridSearchCV(pipe, grid, scoring=SCORING, refit=best_without_flags, cv=CV, n_jobs=-1)
        search.fit(X_train, y_train)
        results["models"][name] = summarize(search) | {"seconds": round(time.time() - t, 1)}
        joblib.dump(search.best_estimator_, MODELS_DIR / f"{name}.joblib")   # refit on all training rows
        print(f"{name}: done in {time.time() - t:.0f}s, best {results['models'][name]['best_params']}")

    RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON.write_text(json.dumps(results, indent=2))

    table = pd.DataFrame({n: {m: f"{v['cv'][m]['mean']:.3f} +/- {v['cv'][m]['std']:.3f}" for m in SCORING}
                          for n, v in results["models"].items()}).T
    print("\n5-fold cross-validation on the training set (mean +/- std), no missing flags:")
    print(table.to_string())
    best = max(results["models"], key=lambda n: results["models"][n]["cv"][SELECT_BY]["mean"])
    print(f"\nHighest CV {SELECT_BY}: {best}. Final choice and threshold come in Stage 6 (evaluation).")


if __name__ == "__main__":
    main()
