"""Stage 6: pick the final model, tune its decision threshold, and test it ONCE on the held-out 20%.

Run after `python -m src.train`, from the project root:  python -m src.evaluate
"""
import json
from datetime import date

import pandas as pd

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import clone
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report, confusion_matrix,
                             f1_score, fbeta_score, precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import cross_val_predict

from src.preprocess import FEATURES
from src.train import CV, MODELS_DIR, RESULTS_JSON, ROOT, SELECT_BY, get_split, load_clean

MODEL_PATH = ROOT / "models" / "model.joblib"
METRICS_JSON = ROOT / "reports" / "metrics.json"
FIG_DIR = ROOT / "reports" / "figures"

TARGET_RECALL = 0.90
HIGH_RISK = 0.60   # risk bands: Low < threshold <= Moderate < 0.60 <= High
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9a9a9a"


def pick_model() -> str:
    """The candidate with the best cross-validated F2 from Stage 5 (chosen before seeing the test set)."""
    models = json.loads(RESULTS_JSON.read_text())["models"]
    return max(models, key=lambda n: models[n]["cv"][SELECT_BY]["mean"])


def tune_threshold(y_true, proba, target_recall=TARGET_RECALL) -> float:
    """Highest threshold that still catches >= target_recall of sick patients (fewest false alarms at that recall)."""
    best = 0.0
    for t in np.unique(proba):
        if recall_score(y_true, proba >= t) >= target_recall:
            best = t
    return float(best)


def scores(y_true, proba, threshold) -> dict:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return {"threshold": round(threshold, 4),
            "recall": round(recall_score(y_true, pred), 4),
            "precision": round(precision_score(y_true, pred), 4),
            "f1": round(f1_score(y_true, pred), 4),
            "f2": round(fbeta_score(y_true, pred, beta=2), 4),
            "accuracy": round(accuracy_score(y_true, pred), 4),
            "roc_auc": round(roc_auc_score(y_true, proba), 4),
            "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}}


def plot_confusion(y_true, proba, threshold, path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, t, title in [(axes[0], 0.5, "Default threshold 0.50"), (axes[1], threshold, f"Tuned threshold {threshold:.2f}")]:
        ConfusionMatrixDisplay.from_predictions(y_true, (proba >= t).astype(int), display_labels=["No disease", "Disease"],
                                                cmap="Blues", colorbar=False, ax=ax)
        ax.set_title(title)
    fig.suptitle("Test set (184 held-out patients)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_roc_pr(y_true, proba, threshold, path):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2))
    fpr, tpr, thr = roc_curve(y_true, proba)
    a1.plot([0, 1], [0, 1], ls="--", lw=1, color=GRAY)
    a1.plot(fpr, tpr, lw=2, color=BLUE)
    i = np.argmin(np.abs(thr - threshold))
    a1.scatter(fpr[i], tpr[i], s=60, color=ORANGE, zorder=3, edgecolor="white", linewidth=2)
    a1.annotate(f"threshold {threshold:.2f}", (fpr[i], tpr[i]), xytext=(12, -14), textcoords="offset points")
    a1.set(title=f"ROC curve (AUC {roc_auc_score(y_true, proba):.3f})",
           xlabel="False positive rate", ylabel="True positive rate (recall)")

    prec, rec, thr = precision_recall_curve(y_true, proba)
    a2.axhline(y_true.mean(), ls="--", lw=1, color=GRAY)
    a2.plot(rec, prec, lw=2, color=BLUE)
    j = np.argmin(np.abs(thr - threshold))
    a2.scatter(rec[j], prec[j], s=60, color=ORANGE, zorder=3, edgecolor="white", linewidth=2)
    a2.annotate(f"threshold {threshold:.2f}", (rec[j], prec[j]), xytext=(-90, -20), textcoords="offset points")
    a2.set(title="Precision-recall curve", xlabel="Recall", ylabel="Precision", ylim=(0.4, 1.02))
    for a in (a1, a2):
        a.grid(alpha=0.3)
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_shap_summary(bundle, X_test, path):
    """Global view: mean |SHAP| per form field on the test set (one-hot columns added back together)."""
    from src.explain import LABELS, field_of, make_explainer
    explainer, prep = make_explainer(bundle), bundle["pipeline"][:-1]
    sv = explainer(prep.transform(X_test)).values
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    fields = [field_of(c) for c in prep.get_feature_names_out()]
    per_field = pd.DataFrame(sv, columns=fields).T.groupby(level=0).sum().T   # per patient, per field
    imp = per_field.abs().mean().sort_values()
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh([LABELS[f] for f in imp.index], imp.values, color=BLUE, height=0.6)
    ax.set(title="What the model relies on (test set)", xlabel="Mean |SHAP| (change in predicted probability)")
    ax.grid(axis="x", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    X_train, X_test, y_train, y_test = get_split(load_clean())
    name = pick_model()
    pipe = joblib.load(MODELS_DIR / f"{name}.joblib")   # already refit on all training rows in Stage 5
    print(f"Final model: {name}")

    # Threshold from out-of-fold training probabilities: the test set plays no part in choosing it.
    oof = cross_val_predict(clone(pipe), X_train, y_train, cv=CV, method="predict_proba")[:, 1]
    threshold = tune_threshold(y_train, oof)
    if threshold >= HIGH_RISK:
        raise ValueError(f"Threshold {threshold:.2f} >= {HIGH_RISK}: the Moderate risk band would be empty")
    print(f"Tuned threshold: {threshold:.3f} (out-of-fold recall {recall_score(y_train, oof >= threshold):.3f})")

    # The one and only look at the test set.
    proba = pipe.predict_proba(X_test)[:, 1]
    at_default, at_tuned = scores(y_test, proba, 0.5), scores(y_test, proba, threshold)
    print("\nTest set, tuned threshold:\n" + classification_report(y_test, (proba >= threshold).astype(int),
                                                                   target_names=["No disease", "Disease"]))

    # Fairness: does it catch disease as well in women as in men? (only ~40 women in test: read with care)
    by_sex = {}
    for code, label in [(0, "female"), (1, "male")]:
        m = (X_test["sex"] == code).to_numpy()
        by_sex[label] = {"patients": int(m.sum()), "with_disease": int(y_test[m].sum()),
                         "recall": round(recall_score(y_test[m], proba[m] >= threshold), 4),
                         "precision": round(precision_score(y_test[m], proba[m] >= threshold, zero_division=0), 4)}

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_confusion(y_test, proba, threshold, FIG_DIR / "confusion_matrix.png")
    plot_roc_pr(y_test, proba, threshold, FIG_DIR / "roc_pr_curves.png")

    metrics = {"model": name, "target_recall": TARGET_RECALL, "threshold": round(threshold, 4),
               "risk_bands": {"low": f"< {threshold:.2f}", "moderate": f"{threshold:.2f} - {HIGH_RISK:.2f}",
                              "high": f">= {HIGH_RISK:.2f}"},
               "out_of_fold_train": scores(y_train, oof, threshold),
               "test_default_0.5": at_default, "test_tuned": at_tuned, "test_by_sex": by_sex,
               "test_size": len(y_test)}
    METRICS_JSON.write_text(json.dumps(metrics, indent=2))
    # SHAP background: 100 training patients that define the "average patient" for explanations.
    background = pipe[:-1].transform(X_train.sample(100, random_state=42))
    bundle = {"pipeline": pipe, "threshold": threshold, "high_risk": HIGH_RISK, "features": FEATURES,
              "model_name": name, "model_version": date.today().isoformat(), "background": background}
    joblib.dump(bundle, MODEL_PATH)
    plot_shap_summary(bundle, X_test, FIG_DIR / "shap_summary.png")

    print(f"Default 0.50 -> recall {at_default['recall']:.3f}, precision {at_default['precision']:.3f}")
    print(f"Tuned {threshold:.2f} -> recall {at_tuned['recall']:.3f}, precision {at_tuned['precision']:.3f}")
    print(f"By sex: {by_sex}")
    print(f"\nSaved {MODEL_PATH.relative_to(ROOT)} and {METRICS_JSON.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
