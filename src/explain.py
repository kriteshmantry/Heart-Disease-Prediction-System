"""SHAP explanations, grouped back to the 13 form fields."""
import numpy as np
import pandas as pd
import shap

from src.preprocess import FEATURES

LABELS = {
    "age": "Age", "sex": "Sex", "cp": "Chest pain type", "trestbps": "Resting blood pressure",
    "chol": "Cholesterol", "fbs": "Fasting blood sugar", "restecg": "Resting ECG", "thalach": "Max heart rate",
    "exang": "Exercise-induced angina", "oldpeak": "ST depression", "slope": "ST slope",
    "ca": "Major vessels", "thal": "Thalassemia",
}


def make_explainer(bundle):
    # model_output="probability": contributions are in probability units and add up to the prediction.
    return shap.TreeExplainer(bundle["pipeline"][-1], bundle["background"], model_output="probability")


def field_of(column: str) -> str:
    """'cat__cp_3.0' -> 'cp', 'num__thalach' -> 'thalach'."""
    name = column.split("__", 1)[1]
    return name if name in FEATURES else name.rsplit("_", 1)[0]


def explain(explainer, pipeline, patient: pd.DataFrame) -> tuple[float, pd.Series]:
    """Returns (base value, contribution per form field) for one patient."""
    prep = pipeline[:-1]
    sv = explainer(prep.transform(patient))
    values, base = sv.values[0], sv.base_values[0]
    if values.ndim == 2:            # some shap versions return both classes: keep "disease"
        values, base = values[:, 1], base[1]
    fields = [field_of(c) for c in prep.get_feature_names_out()]
    return float(np.ravel(base)[0]), pd.Series(values, index=fields).groupby(level=0).sum()
