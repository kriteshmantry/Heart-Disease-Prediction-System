# Stage 7 Blueprint: the Streamlit app (`app.py`)

The app is yours to design. This document covers **what it must do** and **which ready-made pieces you can call**. The look, wording, layout and extra features are up to you.

The back-end is already built and tested. `app.py` only needs to: collect inputs → call the helpers → show the results.

---

## 1. What's already available

| File | What you call | What it gives you |
|---|---|---|
| `models/model.joblib` | `joblib.load(...)` | a dictionary (the "bundle"), see §3 |
| `src/suggestions.py` | `risk_band(prob, threshold, high)` | `"Low"`, `"Moderate"` or `"High"` |
| | `suggestions(patient_dict)` | a list of wellness tip strings |
| `src/explain.py` | `make_explainer(bundle)` | a SHAP explainer (slow to build, so cache it) |
| | `explain(explainer, pipeline, patient_df)` | `(base_value, contributions)` where contributions is a pandas Series: one number per form field |
| | `LABELS` | readable names, e.g. `"cp" → "Chest pain type"` |
| `src/db.py` | `log_prediction(patient, prob, band, bundle)` | saves one row to the `predictions` table and returns its id. The table is created automatically. |

If `models/model.joblib` is missing, run `python -m src.train` and then `python -m src.evaluate`.

---

## 2. Page flow (the minimum)

```
Title + subtitle
Patient Information form (13 inputs, 2 columns)
[Predict button]
──────────── after submit ────────────
Prediction: risk badge + probability
What drove this prediction (SHAP bar chart)
Personalized Suggestions (bullet list)
Disclaimer + "Created by <your name>"
```

The original video used this order. You can reorder it, add tabs or a sidebar, or split it into pages.

---

## 3. The model bundle

```python
bundle = joblib.load("models/model.joblib")
bundle["pipeline"]       # preprocessing + Random Forest: raw inputs in, probability out
bundle["threshold"]      # 0.448: from here up it's "Moderate"
bundle["high_risk"]      # 0.60: from here up it's "High"
bundle["features"]       # the 13 column names, in the order the model expects
bundle["model_name"]     # "random_forest"
bundle["model_version"]  # the date the model was built
bundle["background"]     # 100 sample patients that SHAP compares against (you don't touch this)
```

---

## 4. The 13 inputs

The model expects **these exact column names and numeric codes**. You can show users any friendly label you like, but you must send the code.

| Column | Suggested label | Widget | Codes / range | Video default |
|---|---|---|---|---|
| `age` | Age | number | 1–120 | 50 |
| `sex` | Sex | select | 0 = Female, 1 = Male | 0 |
| `cp` | Chest pain type | select | 0 = Typical angina, 1 = Atypical angina, 2 = Non-anginal pain, 3 = Asymptomatic | 0 |
| `trestbps` | Resting blood pressure (mm Hg) | number | 50–250 | 130 |
| `chol` | Cholesterol (mg/dl) | number | 50–700 | 250 |
| `fbs` | Fasting blood sugar > 120 mg/dl? | select | 0 = No, 1 = Yes | 0 |
| `restecg` | Resting ECG | select | 0 = Normal, 1 = ST-T abnormality, 2 = LV hypertrophy | 0 |
| `thalach` | Max heart rate | number | 50–250 | 150 |
| `exang` | Exercise-induced angina? | select | 0 = No, 1 = Yes | 0 |
| `oldpeak` | ST depression | number (step 0.1) | -3.0 to 7.0 | 1.0 |
| `slope` | ST slope | select | 0 = Upsloping, 1 = Flat, 2 = Downsloping | 0 |
| `ca` | Major vessels (fluoroscopy) | select | 0–3 | 0 |
| `thal` | Thalassemia | select | 1 = Normal, 2 = Fixed defect, 3 = Reversible defect | 1 |

**Keep the widget limits inside these ranges.** The database rejects values outside them (CHECK constraints), so the form should stop them first.

**A tip for select boxes:** show the words but return the code.
```python
cp = st.selectbox("Chest pain type", [0, 1, 2, 3],
                  format_func=lambda c: ["Typical angina", "Atypical angina", "Non-anginal pain", "Asymptomatic"][c])
```

`docs/feature_dictionary.md` explains what each field means medically, which is useful for help text (`help=` on each widget).

---

## 5. The core logic (the parts that must be exactly right)

```python
import joblib
import pandas as pd
import streamlit as st

from src.db import log_prediction
from src.explain import LABELS, explain, make_explainer
from src.suggestions import risk_band, suggestions


@st.cache_resource            # load once, not on every click
def load_model():
    bundle = joblib.load("models/model.joblib")
    return bundle, make_explainer(bundle)


bundle, explainer = load_model()

# ... your form fills `patient`, a dict with the 13 keys from §4 ...

df = pd.DataFrame([patient])[bundle["features"]].astype(float)   # right column order, numeric
prob = float(bundle["pipeline"].predict_proba(df)[0, 1])
band = risk_band(prob, bundle["threshold"], bundle["high_risk"])
base, contrib = explain(explainer, bundle["pipeline"], df)
tips = suggestions(patient)

try:
    log_prediction(patient, prob, band, bundle)
except Exception:
    st.warning("Couldn't save this prediction to the database; the result above is still valid.")
```

**Rules:**
- **Column order matters.** Always use `[bundle["features"]]`.
- **Logging must never block the result.** Show the prediction first, then log it inside `try/except`.
- **Don't hard-code 0.45 or 0.60.** Read them from the bundle, so retraining can't leave the app out of date.

---

## 6. Showing the results

**Risk badge.** These Streamlit calls color it for you:
- `st.success` for Low
- `st.warning` for Moderate
- `st.error` for High

You can use your own HTML/CSS badge instead.

**Probability.** Show `f"{prob:.3f}"` or a percentage. Consider `st.progress(prob)` or `st.metric`.

**SHAP: "What drove this prediction"**
- `contrib` holds one number per field, in probability units. `+0.08` means "this field raised the estimated risk by 8 percentage points compared with an average patient".
- `base` is the average patient's risk (about 0.55). `base + contrib.sum()` equals `prob`.
- **Suggested display:**
  - Take the top 5 by absolute size: `contrib.reindex(contrib.abs().sort_values(ascending=False).index)[:5]`.
  - Draw a horizontal bar chart: red (`#ec4647`) for positive values (raises risk), blue (`#257de0`) for negative values (lowers risk).
  - Add a plain sentence per bar, e.g. *"Chest pain type lowered risk by 0.07"*.
- Use `LABELS[field]` for readable names.
- Add a caption: *"This shows what influenced the model's estimate, not medical causes."*
- For a matplotlib chart on the dark theme, use a transparent background and light text: `fig.patch.set_alpha(0)`, then `ax.tick_params(colors="white")`.

**Suggestions.** Loop over `tips` and write each as a bullet. There is always at least one.

**Disclaimer (keep it visible).** For example: *"For educational and demo purposes only. Not for medical decisions or diagnosis. Consult a licensed healthcare professional."* Then add *"— Created by <your name>"*.

---

## 7. Things to know before you design

- **The video's default patient gets 0.22 (Low) with our model**, not 0.347 (Moderate). Our model was trained on different data (920 patients vs 303), so expect different numbers.
- **In this data, "Asymptomatic" chest pain (code 3) is the strongest sign of disease** and "Typical angina" (0) is among the lowest. This surprises people, so a `help=` note on that field is worth adding.
- The model is weaker for women (only 194 of 918 training patients). Saying so near the result is a nice honesty touch.
- `.streamlit/config.toml` already sets the dark theme with red primary color `#ff4b4b`. Change it freely.

---

## 8. Ideas to make it yours (optional)

From the plan, §12:
- **Prediction history page:** read the `predictions` table with `pd.read_sql("SELECT * FROM predictions ORDER BY created_at DESC", engine)` (`engine` comes from `src.db`), then show it as a table, a risk-band chart, and a CSV download.
- **Model performance page:** show `reports/metrics.json` and the images in `reports/figures/`.
- **What-if sliders:** change one value and watch the risk move.
- **PDF report download**, **batch CSV prediction**, **plain-language summary** of the SHAP result.
- Multi-page apps: put files in a `pages/` folder next to `app.py`.

---

## 9. Run and check

```powershell
docker start hdp-postgres
.\.venv\Scripts\streamlit.exe run app.py
```

Open http://localhost:8501.

**Done when:**
- [ ] All 13 inputs exist, with limits matching §4.
- [ ] Predict shows the badge, the probability, the SHAP chart, the suggestions and the disclaimer.
- [ ] Cholesterol 250 shows the high-cholesterol tip, and cholesterol 239 shows the borderline tip instead.
- [ ] A new row appears in Postgres after each prediction:
  `docker exec hdp-postgres psql -U postgres -d hdp -c "SELECT id, probability, risk_band FROM predictions ORDER BY id DESC LIMIT 5;"`
- [ ] With the database stopped (`docker stop hdp-postgres`), the app still shows a prediction plus a warning.
