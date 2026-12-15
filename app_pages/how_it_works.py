"""How it works: the build steps, the model comparison, the test results and the limits. Numbers come from reports/."""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
metrics = json.loads((ROOT / "reports" / "metrics.json").read_text())
cv = json.loads((ROOT / "reports" / "cv_results.json").read_text())
t, d = metrics["test_tuned"], metrics["test_default_0.5"]
tc, dc = t["confusion"], d["confusion"]
NAMES = {"logistic_regression": "Logistic Regression", "random_forest": "Random Forest", "xgboost": "XGBoost",
         "svm": "SVM"}

STEPS = [
    ("Load", "920 patient records from four hospitals go into PostgreSQL, so every later step reads the same data."),
    ("Clean", "Text categories become numeric codes, impossible zeros in cholesterol and blood pressure become "
              "missing values, and duplicates are dropped. 918 patients remain."),
    ("Hold out", f"A fifth of the patients ({metrics['test_size']}) are set aside and not looked at again until the "
                 "final test."),
    ("Train", "Logistic Regression, Random Forest, XGBoost and an SVM (support vector machine) are tuned with 5-fold "
              "cross-validation and ranked by F2, a score that counts catching sick patients twice as much as "
              "avoiding false alarms."),
    ("Set the cut-off", f"The risk level that counts as \"flag this patient\" is lowered from 50% to "
                        f"{metrics['threshold']:.0%}, so the model catches at least {metrics['target_recall']:.0%} of "
                        "sick patients in training."),
    ("Test once", f"The chosen model meets the {metrics['test_size']} held-out patients for the first time."),
    ("Explain", "SHAP splits every estimate into how much each answer pushed it up or down."),
]

st.title("How it works")
st.markdown("What happens between entering 13 measurements and seeing a risk estimate, and how well the model does "
            "on patients it has never seen. Open a tab below for the detail you want.")

st.subheader("From patient records to a risk estimate")
st.markdown("\n".join(f"{i}. **{name}.** {text}" for i, (name, text) in enumerate(STEPS, 1)))
st.info("The hospital each patient came from is deliberately not used. Missing values mostly reveal the hospital (the "
        "Swiss hospital never recorded cholesterol and 93% of its patients had disease), so a model that saw them "
        "would learn the hospital instead of the patient.", icon=":material/info:")

models, results, drivers, data, limits = st.tabs(
    ["Models compared", "Test results", "What the model relies on", "The data", "Limits"])

with models:
    rows = [{"Model": NAMES.get(n, n) + (" (chosen)" if n == metrics["model"] else ""),
             **{k: m["cv"][k]["mean"] for k in ("f2", "recall", "precision", "roc_auc", "accuracy")}}
            for n, m in cv["models"].items()]
    fmt = lambda label: st.column_config.NumberColumn(label, format="%.3f")
    st.dataframe(pd.DataFrame(rows), hide_index=True, column_config={
        "f2": fmt("F2"), "recall": fmt("Recall"), "precision": fmt("Precision"), "roc_auc": fmt("ROC-AUC"),
        "accuracy": fmt("Accuracy")})
    st.caption(f"Average over {cv['cv_folds']}-fold cross-validation on the {cv['train_size']} training patients. "
               "Higher is better.")
    params = cv["models"][metrics["model"]]["best_params"]
    st.markdown(
        "**Recall** is the share of sick patients the model flags. **Precision** is the share of flagged patients who "
        "are really sick. **F2** combines them but weights recall twice as much, because in screening a missed "
        "patient costs far more than a follow-up test. **ROC-AUC** measures how well the scores rank sick patients "
        "above healthy ones, whatever the cut-off.\n\n"
        f"The {NAMES[metrics['model']]} won on F2. Its chosen settings: "
        + ", ".join(f"`{k.split('__')[-1]} = {v}`" for k, v in params.items() if k.startswith("model__")) + ".")

with results:
    st.markdown(f"The chosen model at the {metrics['threshold']:.0%} cut-off, on the {metrics['test_size']} patients "
                "it never saw during training.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Sick patients caught", f"{tc['tp']} of {tc['tp'] + tc['fn']}", border=True)
    c2.metric("Sick patients missed", tc["fn"], border=True)
    c3.metric("False alarms", tc["fp"], border=True)
    c4.metric("ROC-AUC", f"{t['roc_auc']:.2f}", border=True)
    st.markdown(f"Lowering the cut-off from 50% to {metrics['threshold']:.0%} found {dc['fn'] - tc['fn']} more sick "
                f"patients ({dc['fn']} missed became {tc['fn']}) for {tc['fp'] - dc['fp']} more false alarms.")
    st.image(FIG / "confusion_matrix.png", width=900,
             caption=f"Who was flagged at each cut-off. Missed sick patients drop from {dc['fn']} to {tc['fn']}; "
                     f"false alarms rise from {dc['fp']} to {tc['fp']}.")
    st.image(FIG / "roc_pr_curves.png", width=900,
             caption=f"ROC curve (area {t['roc_auc']:.3f}) and precision-recall curve, with the chosen cut-off marked.")

    st.markdown("**By sex**")
    st.dataframe(pd.DataFrame([{"Group": g.title(), "Patients": s["patients"], "With heart disease": s["with_disease"],
                                "Recall": s["recall"], "Precision": s["precision"]}
                               for g, s in metrics["test_by_sex"].items()]),
                 hide_index=True, column_config={"Recall": fmt("Recall"), "Precision": fmt("Precision")})
    st.caption("With so few women in the test set, their numbers are too uncertain to compare fairly.")

with drivers:
    st.markdown(
        "SHAP (SHapley Additive exPlanations) splits each estimate into one contribution per answer. It starts from "
        "the average estimate for 100 reference patients and asks how much each answer moved this patient away from "
        "it. The contributions always add up to the estimate.\n\n"
        "Averaged over the test patients, chest pain type matters most, followed by the number of major vessels "
        "narrowed, sex, chest pain during exercise and ST depression. Cholesterol and blood pressure, often thought "
        "of first, carry little weight in this data.")
    st.image(FIG / "shap_summary.png", width=700,
             caption="Average size of each measurement's effect on the estimate, as a probability (0.10 = 10 points).")

with data:
    st.markdown(
        "The UCI Heart Disease dataset: 920 patients examined at four hospitals in Cleveland, Hungary, Switzerland "
        "and Long Beach, California, in the 1980s. Each patient's diagnosis comes from an angiogram, the X-ray test "
        "that shows narrowed arteries directly. The model learns to predict that result from the 13 cheaper "
        "measurements.")
    left, right = st.columns(2)
    left.image(FIG / "target_balance.png", caption="Just over half the patients have heart disease.")
    right.image(FIG / "missing_values.png", caption="Missing values per column, before cleaning.")
    st.image(FIG / "disease_rate_by_category.png", width=900, caption="Disease rate for each answer to the category questions.")
    st.image(FIG / "numeric_by_target.png", width=900,
             caption="How the numeric measurements differ between patients with and without heart disease.")

with limits:
    st.markdown(
        "- Only 194 of the 918 patients are women, too few to judge the model fairly for them.\n"
        "- The data was collected in the 1980s at four hospitals and may not reflect patients today.\n"
        "- The estimate depends on test results (ECG, exercise test, fluoroscopy) that only a clinic can provide.\n"
        "- The model finds patterns in this data. Its explanations describe the model, not medical causes.\n"
        "- It has not been validated for clinical use and must not be used to diagnose or treat anyone.")
