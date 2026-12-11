"""Risk bands and rule-based wellness suggestions. Plain rules on the inputs, no model involved."""


def risk_band(probability: float, threshold: float, high: float) -> str:
    """Low below the tuned threshold, so every patient the model flags is at least Moderate."""
    if probability >= high:
        return "High"
    return "Moderate" if probability >= threshold else "Low"


def suggestions(p: dict) -> list[str]:
    tips = []
    if p["chol"] >= 240:
        tips.append("Cholesterol is above the high-risk threshold (240 mg/dl): a heart-healthy diet "
                    "and consistent exercise could help.")
    elif p["chol"] >= 200:
        tips.append("Cholesterol is borderline high (200-239 mg/dl): worth keeping an eye on diet and activity.")
    if p["trestbps"] >= 140:
        tips.append("Resting blood pressure is high (140+ mm Hg): reducing salt, staying active "
                    "and regular checks are recommended.")
    elif p["trestbps"] >= 130:
        tips.append("Resting blood pressure is elevated (130-139 mm Hg): monitor it regularly.")
    if p["fbs"] == 1:
        tips.append("Fasting blood sugar is above 120 mg/dl: consider having your blood sugar checked.")
    if p["exang"] == 1:
        tips.append("Chest pain during exercise should be discussed with a doctor.")
    if p["oldpeak"] >= 2:
        tips.append("ST depression of 2 or more is a notable ECG finding: a cardiology follow-up is advisable.")
    return tips or ["No risk flags in these values: keep up the healthy habits."]
