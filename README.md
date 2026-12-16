# Heart Disease Prediction System

[![Tests](https://github.com/kriteshmantry/Heart-Disease-Prediction-System/actions/workflows/tests.yml/badge.svg)](https://github.com/kriteshmantry/Heart-Disease-Prediction-System/actions/workflows/tests.yml)

Estimates a patient's risk of heart disease from 13 routine clinical measurements. It uses the UCI Heart Disease dataset (920 patients, 4 hospitals) and compares Logistic Regression, Random Forest, XGBoost and an SVM with **recall-first** evaluation: missing a sick patient costs more than a false alarm. The final model:

- catches **94% of sick patients** on a held-out test set, at 81% precision (ROC-AUC 0.91)
- explains each prediction with **SHAP**
- logs every prediction to **PostgreSQL**

**Stack:** Python · Pandas · scikit-learn · XGBoost · SHAP · PostgreSQL · SQLAlchemy · FastAPI · Next.js · Streamlit · Docker · pytest

> **Live demo:** [website](https://heart-disease-prediction-system-kriteshmantry.vercel.app) · [Streamlit app](https://hdp-risk-check.streamlit.app) · [prediction API](https://hdp-api-kriteshmantry.vercel.app/health). Nothing entered online is saved. Hosting is described in [docs/deployment.md](docs/deployment.md).
>
> **Two front ends:**
> - **Streamlit app:** a risk check with plain-language results, ECG strips illustrated from the patient's values, and an optional breakdown of how the model reached each number ([docs/app.md](docs/app.md)).
> - **Next.js website:** the project showcase and a live risk estimate, backed by a FastAPI prediction service ([docs/website.md](docs/website.md)).

![Website home page](docs/images/website_home.png)

| Website: live risk estimate | Streamlit app: risk check |
|---|---|
| <img src="docs/images/website_result.png" alt="Website risk estimate with SHAP bars and ECG strips" width="420"> | <img src="docs/images/app_check.png" alt="Streamlit risk check with result, SHAP chart, ECG strips and suggestions" width="420"> |

Both show the sample patient: a 4% estimate (low risk), what moved it, ECG strips drawn from the values entered, and suggestions.

---

## Results

### Model comparison: 5-fold cross-validation on the training set (734 patients)

| Model | F2 | Recall | Precision | ROC-AUC | Accuracy |
|---|---|---|---|---|---|
| Logistic Regression | 0.835 ± 0.022 | 0.842 | 0.809 | 0.873 | 0.800 |
| Random Forest | 0.855 ± 0.021 | 0.867 | 0.810 | 0.873 | 0.812 |
| XGBoost | 0.839 ± 0.027 | 0.847 | 0.807 | 0.874 | 0.802 |
| **SVM** (RBF kernel, iterative imputation) | **0.865 ± 0.026** | **0.877** | **0.823** | **0.881** | **0.826** |

Models were ranked by **F2**, which weights recall twice as much as precision. The SVM was chosen on these training-set scores, *before* its test results were seen. It replaced the Random Forest in December 2026; [docs/model_switch_svm.md](docs/model_switch_svm.md) explains why.

### Final model on the untouched test set (184 patients)

The decision threshold was tuned to **0.44** using out-of-fold predictions on the training set only, aiming for 90% recall.

| | Threshold 0.50 | **Tuned 0.44** | Previous model (Random Forest, tuned 0.45) |
|---|---|---|---|
| Recall | 0.912 | **0.941** | 0.922 |
| Precision | 0.823 | **0.807** | 0.790 |
| Accuracy | 0.842 | **0.842** | 0.821 |
| Missed sick patients | 9 | **6** | 8 |
| False alarms | 20 | **23** | 25 |
| ROC-AUC | 0.914 | **0.914** | 0.907 |

The test set had already been used once, for the Random Forest, so the SVM's numbers are a second look at the same 184 patients. Nothing was tuned on them.

![Confusion matrices](reports/figures/confusion_matrix.png)
![ROC and precision-recall curves](reports/figures/roc_pr_curves.png)

### What the model relies on (SHAP)

![SHAP feature importance](reports/figures/shap_summary.png)

Chest pain type and the number of major vessels narrowed drive most predictions, followed by sex, exercise-induced angina and ST depression. This matches what the exploratory analysis found. Cholesterol and blood pressure matter much less in this dataset.

The SVM has no tree structure, so the explanations use **Permutation SHAP**, which works for any model. It takes about a second per patient and its contributions still add up exactly to the estimate.

---

## How it works

```
Kaggle CSV ──► PostgreSQL (patients_raw) ──► clean() ──► stratified 80/20 split
                                                              │
                            ┌─────────────────────────────────┘
                            ▼
   Pipeline: impute → scale / one-hot → model      (fit inside each CV fold: no leakage)
                            │
   GridSearchCV × 4 models, ranked by F2  ──►  SVM
                            │
   Threshold tuned on out-of-fold probabilities  ──►  0.44
                            │
   One-time test on the held-out 20%  ──►  model.joblib (+ threshold + SHAP background)
                            │
   App: form ──► probability + risk band + SHAP + suggestions ──► PostgreSQL (predictions)
```

**Data decisions worth knowing:**
- **Combining 4 hospitals and recoding.** The source file has 920 patients from 4 hospitals with text categories. They are mapped to the numeric codes of the classic 303-row Cleveland format. Cholesterol and blood pressure values of `0` are really missing and are treated as such. 2 duplicate rows are dropped.
- **No hospital or "was-missing" features.** The hospital column, and flags marking missing values, are deliberately left out. Missingness mostly identifies *which hospital* a patient came from: the Swiss hospital has 100% missing cholesterol and 93% disease. A model using it would learn the hospital, not the patient.
- **Risk bands:** Low below 0.44, Moderate from 0.44 to 0.60, High at 0.60 and above. Every patient the model flags is shown as at least Moderate.
- **Limitation:** only 194 of the 918 patients are women. Test recall for women was 6 of 8 (the Random Forest caught 7 of 8): too few cases to judge fairly.

Each stage is explained in detail in [`docs/`](docs/):
- [feature dictionary](docs/feature_dictionary.md)
- [cleaning & preprocessing cheatsheet](docs/cleaning_preprocessing_cheatsheet.md)
- [training](docs/stage5_training.md)
- [evaluation](docs/stage6_evaluation.md)
- [switching to the SVM](docs/model_switch_svm.md)
- [app blueprint](docs/app_blueprint.md) and [the app as built](docs/app.md)
- [website](docs/website.md)
- [deployment](docs/deployment.md)

The exploratory analysis is in [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb).

---

## Project structure

```
src/
  db.py            SQLAlchemy engine + `predictions` table (CHECK constraints) + log_prediction()
  load_data.py     CSV → PostgreSQL `patients_raw`
  preprocess.py    clean(), feature groups, ColumnTransformer
  train.py         GridSearchCV for LR / RF / XGBoost / SVM → reports/cv_results.json
  evaluate.py      model choice, threshold tuning, test set, SHAP summary → models/model.joblib
  explain.py       per-patient SHAP contributions, grouped back to the 13 form fields
  suggestions.py   risk bands + rule-based wellness tips
  api.py           FastAPI prediction service used by the website
  ecg.py           illustrative ECG strips drawn to scale from the form's values
app.py             Streamlit app entry point (navigation, disclaimer)
app_pages/         Streamlit pages: risk check, how it works; form fields; styles
website/           Next.js site: showcase + live risk estimate
tests/             pytest suite (49 tests)
deploy/vercel-api/ the prediction API packaged for Vercel
notebooks/         EDA
reports/           metrics JSON + figures
docs/              stage-by-stage explanations
```

---

## Run it yourself

**1. Environment and database** (needs Python 3.12+ and Docker)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env   # then set your Postgres password in .env
docker run --name hdp-postgres -e POSTGRES_PASSWORD=<password> -e POSTGRES_DB=hdp -p 5432:5432 -v hdp-pgdata:/var/lib/postgresql/data -d postgres:16
```

**2. Data.** Download `heart_disease_uci.csv` from [Kaggle](https://www.kaggle.com/datasets/redwankarimsony/heart-disease-data) into `data/raw/`.

**3. Pipeline**
```powershell
python -m src.load_data     # CSV → Postgres
python -m src.preprocess    # cleaned CSV → data/processed/
python -m src.train         # cross-validated comparison
python -m src.evaluate      # final model, threshold, test results, figures
pytest -q
```

Without Postgres, the project falls back to a local SQLite file (`hdp.db`).

GitHub Actions runs the tests on every push ([`.github/workflows/tests.yml`](.github/workflows/tests.yml)). The dataset and the trained model aren't in the repo, so the 14 tests that need them are skipped there and run locally once you've done steps 2 and 3.

**4. Streamlit app**
```powershell
streamlit run app.py                        # then open http://localhost:8501
```

**5. Website**
```powershell
python -m uvicorn src.api:app --port 8000   # prediction API
cd website; npm install; npm run dev        # then open http://localhost:3000
```

---

## Dataset

UCI Heart Disease (Janosi, Steinbrunn, Pfisterer, Detrano, 1988): [UCI repository](https://archive.ics.uci.edu/ml/datasets/Heart+Disease), via [Kaggle](https://www.kaggle.com/datasets/redwankarimsony/heart-disease-data). Patients come from Cleveland, Hungary, Switzerland and Long Beach VA. The target is any angiographic disease (`num > 0`).

## Disclaimer

Educational project only. This is not a medical device; do not use it for medical decisions or diagnosis. Consult a licensed healthcare professional.
