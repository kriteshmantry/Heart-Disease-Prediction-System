# Heart Disease Prediction System — Implementation Plan

> Built from a 45-second reel (Instagram, @darshcoded). I pulled every frame at 1 fps, zoomed into the screens it shows (the Kaggle page, VS Code, and the Streamlit app), and transcribed the voiceover. Section 1 lists everything the video contains. Sections 2–11 turn it into a step-by-step build. Section 12 adds extra feature ideas. Section 13 lists the docs and links needed to build every part.

---

## 1. What the video contains

### 1.1 Timeline

| Time | On screen | What is said / shown |
|---|---|---|
| 0–4 s | Heart and chest X-ray visuals. Title card: **"Heart Disease Prediction System — Python, XGBoost, Pandas, PostgreSQL, SQLAlchemy, Streamlit"** | The creator says this was the only project on their resume when an AI startup hired them. |
| 5–14 s | **Step 1: data** — the Kaggle page "UCI Heart Disease Data" | Use the UCI heart disease dataset (free on Kaggle). It has patient data such as age, cholesterol, blood pressure and chest pain type, plus whether each patient has heart disease. |
| 14–19 s | **Step 2: clean** — VS Code, project folder `hdp_system`, file `data/raw/heart.csv` | Check for missing values, encode the categorical columns, and scale the numeric features. |
| 19–24 s | **Step 3: train** | Start with Logistic Regression as the baseline, then try Random Forest and XGBoost, and compare all three. |
| 24–31 s | **Step 4: eval** | Don't stop at accuracy: missing a sick patient is far worse than a false alarm, so look at recall, precision and the confusion matrix. |
| 31–36 s | **Step 5: Streamlit** (the caption misspells it "steamlit", and the voiceover says "steam app") — the running app at `localhost:8501` | Wrap the model in a simple Streamlit app: someone enters a patient's details and gets a prediction. |
| 36–45 s | Call to action | Comment "project" to get the code. *(The code isn't public, so this plan rebuilds it from the video.)* |

### 1.2 Details on the Kaggle page (Step 1)
- **Dataset:** "UCI Heart Disease Data — Heart Disease Data Set from UCI data repository". Usability 9.41, 460 upvotes, 391 public notebooks.
- **File:** `heart_disease_uci.csv` (79.35 kB). It has **16 columns** and 920 rows from 4 hospitals.
- **Columns:** `id`, `age`, `sex`, `dataset` (where the data was collected: Cleveland 33%, Hungary 32%, then Switzerland and VA Long Beach), `cp` (chest pain type: asymptomatic 54%, non-anginal 22%, …), `trestbps` (resting blood pressure, max ≈ 200), `chol` (cholesterol, range 0–603), `fbs` (fasting blood sugar), `restecg` (normal 60%, lv hypertrophy 20%, other 20%), `thalch` (max heart rate, 60–202), `exang` (exercise-induced angina), `oldpeak` (ST depression, −2.6 to 6.2), `slope` (flat 38%), `ca` (major vessels, 0–3), `thal` (normal / fixed defect / reversable defect), `num` (target: 0 = no disease, 1–4 = disease stages).
- **Missing values visible on screen:** `thal` **53% null**, `slope` **34% null**, `fbs` 10% null, `exang` 6% null. `chol` also has a spike at **0**, which is a missing value in disguise.
- **Sex split:** 79% male, 21% female. This matters for the fairness idea in §12.

### 1.3 Details in the VS Code shot (Step 2)
- Project root `hdp_system/`, raw data in `data/raw/heart.csv`. `.pyc` files show the project is a Python package, and the git "M" marker shows it's under version control.
- That `heart.csv` is **all numbers with 14 columns** (`age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal, target`, e.g. `63,1,3,145,233,1,0,150,0,2.3,0,0,1,1`). This is the 303-row Cleveland version, already encoded.
- ⚠️ **Mismatch:** the video *shows* the 920-row text-valued Kaggle file but *uses* the 303-row numeric one. This plan reconciles the two in §5.

### 1.4 Details of the Streamlit app (Step 5)
- Runs at `localhost:8501`, dark theme. Page title **"Heart Disease Prediction System ❤️"** in red/pink, then a divider.
- Subtitle: *"Enter patient information to estimate heart disease risk and receive simple wellness suggestions."*
- Section **"Patient Information"**: a two-column form with 13 inputs. Defaults as seen on screen:

| Left column | Default | Right column | Default |
|---|---|---|---|
| Age (number ±) | 50 | Resting ECG (0–2) | 0 |
| Sex (1 = male, 0 = female) (dropdown) | 0 | Max Heart Rate | 150 |
| Chest Pain Type (0–3) (dropdown) | 0 | Exercise-Induced Angina? (1 = yes, 0 = no) | 0 |
| Resting Blood Pressure (number ±) | 130 | ST Depression | 1.00 |
| Cholesterol (mg/dl) (number ±) | 250 | Slope (0–2) | 0 |
| Fasting Blood Sugar > 120? (1 = yes, 0 = no) (dropdown) | 0 | Major Vessels (0–3) | 0 |
| | | Thal (1–3) | 1 |

- A red button **"Predict Heart Disease Risk ❤️"**.
- **Prediction** section: a coloured badge **"Moderate Risk of Heart Disease"** (amber/yellow), then **"Estimated Risk Probability: `0.347`"** (the number is shown in green monospace).
- **Personalized Suggestions**: rule-based bullets, e.g. *"Cholesterol is above the high-risk threshold — a heart-healthy diet and consistent exercise could help."* (The default cholesterol of 250 triggers it.)
- **Disclaimer**: educational and demo use only, not for medical decisions or diagnosis, consult a licensed healthcare professional, then a "— Created by …" credit line. **Put your own name in your version.**

---

## 2. Tech stack (same as the video)

| Layer | Tool | Role |
|---|---|---|
| Language | Python 3.11+ | Your default is 3.14. If a wheel fails to install, use 3.12. |
| Data | Pandas, NumPy | Loading, cleaning, feature prep |
| ML | scikit-learn | Logistic Regression, Random Forest, Pipeline, metrics |
| ML | XGBoost | Gradient-boosted trees, the third model |
| Database | PostgreSQL | Stores the raw dataset and every prediction the app makes |
| ORM | SQLAlchemy (+ `psycopg2-binary`) | Table models and the DB connection |
| App | Streamlit | The web UI |
| Persistence | joblib | Saves the trained pipeline |
| Plots | matplotlib | Confusion matrices, ROC/PR curves |
| Explainability | SHAP | Per-patient "why this risk" chart + global feature importance (Phase 5b) |

The video's title card lists PostgreSQL and SQLAlchemy but never says what they're for. This plan gives them two concrete jobs: holding the source data that training reads, and logging every app prediction. With those, both technologies are real parts of the project and not just resume keywords.

---

## 3. Folder structure

Mirrors the `hdp_system/` + `data/raw/` layout seen in VS Code.

```
hdp_system/
├── data/
│   ├── raw/heart_disease_uci.csv      # Kaggle download, never edited
│   └── processed/heart_clean.csv      # output of cleaning (for inspection)
├── models/
│   ├── model.joblib                   # best pipeline (preprocess + model)
│   └── metrics.json                   # all 3 models' scores + chosen threshold
├── reports/figures/                   # confusion matrices, ROC/PR curves
├── notebooks/01_eda.ipynb             # exploration only
├── src/
│   ├── db.py                          # engine, session, ORM tables
│   ├── load_data.py                   # CSV -> Postgres
│   ├── preprocess.py                  # cleaning + ColumnTransformer
│   ├── train.py                       # train/compare LR, RF, XGB; save best
│   └── suggestions.py                 # rule-based wellness tips + risk bands
├── tests/
├── app.py                             # Streamlit app
├── requirements.txt
├── .env.example                       # DATABASE_URL=postgresql+psycopg2://...
└── README.md
```

---

## 4. Phase 0 — Setup

1. `cd hdp_system`, `git init`, then `python -m venv .venv` and activate it.
2. `requirements.txt`: `pandas numpy scikit-learn xgboost sqlalchemy psycopg2-binary streamlit joblib matplotlib python-dotenv pytest shap`. SHAP's prebuilt packages can lag behind new Python versions, so if it won't install on 3.14, use Python 3.12 for the project.
3. Start PostgreSQL. Docker Desktop is already installed on your machine, so one command is enough:
   ```powershell
   docker run --name hdp-postgres -e POSTGRES_PASSWORD=<pick-one> -e POSTGRES_DB=hdp -p 5432:5432 -d postgres:16
   ```
4. Copy `.env.example` to `.env`, set `DATABASE_URL`, and add `.env` to `.gitignore`.
   - Fallback: if `DATABASE_URL` isn't set, use `sqlite:///hdp.db`. The project then runs anywhere, since SQLAlchemy makes switching databases a one-line change.

**Done when:** `python -c "import xgboost, sklearn, streamlit, sqlalchemy"` runs without errors and you can connect to the database.

---

## 5. Phase 1 — Data (video Step 1)

1. Download `heart_disease_uci.csv` from Kaggle (redwankarimsony/heart-disease-data) into `data/raw/`.
2. `src/load_data.py`: read the CSV with pandas and write it to a Postgres table `patients_raw` with `df.to_sql(..., if_exists="replace")`.
3. From here on, training reads from Postgres (`pd.read_sql("select * from patients_raw", engine)`), not from the CSV.
4. **Data decision (resolves the mismatch in §1.3):** use all **920 rows** and clean them into the same numeric codes the app uses. This has three advantages:
   - you do the "check missing / encode" work the video talks about,
   - you get 3× more data than the 303-row file,
   - the app's input codes still line up.

**EDA (`notebooks/01_eda.ipynb`):**
- target balance (`num > 0` is ≈ 55% positive, roughly balanced)
- a null count per column (should match §1.2)
- histograms of the numeric columns
- disease rate by `cp`, `sex` and `exang`
- a correlation heatmap

Save 3–4 of the plots for the README.

---

## 6. Phase 2 — Cleaning & preprocessing (video Step 2)

`src/preprocess.py`

### 6.1 Cleaning (row level, deterministic)
| Step | Rule |
|---|---|
| Target | `target = (num > 0).astype(int)`, then drop `num` |
| Drop columns | `id` (not a feature). `dataset` is dropped as a feature because it's the hospital, not the patient, and disease rates differ a lot by site, so the model would learn the site instead of the patient. Keep it aside for the cross-site idea in §12. |
| Disguised missing values | `chol == 0` → NaN, `trestbps == 0` → NaN |
| Rename | `thalch` → `thalach` (the classic name used in the app) |
| Encode to the app's codes | `sex`: Male=1, Female=0 · `cp`: typical angina=0, atypical angina=1, non-anginal=2, asymptomatic=3 · `fbs`/`exang`: TRUE=1, FALSE=0 · `restecg`: normal=0, st-t abnormality=1, lv hypertrophy=2 · `slope`: upsloping=0, flat=1, downsloping=2 · `thal`: normal=1, fixed defect=2, reversable defect=3 |
| Duplicates | Drop exact duplicate rows |

### 6.2 Preprocessing (learned, so it lives inside the model pipeline)
Use a `ColumnTransformer` inside an sklearn `Pipeline`, fitted **on the training split only**. This avoids leakage.
- **Numeric** (`age, trestbps, chol, thalach, oldpeak, ca`): `SimpleImputer(median)`, then `StandardScaler` (the "scale your numeric features" step).
- **Categorical** (`cp, restecg, slope, thal`): `SimpleImputer(most_frequent)`, then `OneHotEncoder(handle_unknown="ignore")` (the "encode the categorical columns" step).
- **Binary** (`sex, fbs, exang`): `SimpleImputer(most_frequent)` only.
- **`thal` (53% missing) and `ca`:** run one experiment that adds `SimpleImputer(add_indicator=True)`, so "was missing" becomes a feature, and keep it if CV recall improves.

The saved `model.joblib` is the **whole pipeline**, so the app passes raw form values straight in, with no duplicated preprocessing code.

---

## 7. Phase 3 — Training (video Step 3)

`src/train.py`
1. `train_test_split(test_size=0.2, stratify=y, random_state=42)`. The test set is not touched until the final report.
2. Three pipelines that share the same preprocessor:
   - `LogisticRegression(max_iter=1000)` is the **baseline**.
   - `RandomForestClassifier(n_estimators=300, random_state=42)`.
   - `XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, eval_metric="logloss")`.
3. Score each model with **5-fold stratified cross-validation** on the training set: recall, precision, F1, ROC-AUC and accuracy.
4. Light tuning with `GridSearchCV` (`scoring="recall"` or F2) on 2–3 key parameters per model. Keep it small, because the dataset is small.
5. Write a **comparison table** to `models/metrics.json` and print it ("compare all three").

---

## 8. Phase 4 — Evaluation (video Step 4: "don't stop at accuracy")

1. **Primary metric is recall:** a missed sick patient (false negative) costs more than a false alarm.
2. **Pick the model** with the best **F2 score** (weights recall twice as much as precision) on cross-validation, as long as precision stays at or above about 0.70.
3. **Tune the decision threshold** (don't assume 0.5). Use out-of-fold CV probabilities (`cross_val_predict(method="predict_proba")`) and pick the lowest threshold that keeps recall ≥ 0.90. Save it in `metrics.json`. Never tune on the test set.
4. **Final report on the held-out test set**, for all three models:
   - a confusion matrix plot (`ConfusionMatrixDisplay`), saved to `reports/figures/`
   - a `classification_report` (precision, recall, F1)
   - ROC and precision–recall curves
5. Write a 3–4 line conclusion for the README, e.g. "XGBoost: recall 0.9x, precision 0.8x at threshold 0.3x; LR baseline: …". Use your real numbers.

---

## 9. Phase 5 — Streamlit app (video Step 5)

`app.py`. Rebuild the layout from §1.4:

1. `st.set_page_config(page_title="Heart Disease Prediction System", page_icon="❤️")` with the dark theme (`.streamlit/config.toml`: `base="dark"`, `primaryColor="#ff4b4b"`).
2. Red title, divider, the subtitle caption, then a **"Patient Information"** header.
3. `st.form` with `col1, col2 = st.columns(2)` and the 13 inputs, using the exact labels, ranges and defaults from the §1.4 table. Use `number_input` for continuous fields and `selectbox` for coded fields.
4. A **"Predict Heart Disease Risk ❤️"** submit button. Load the model once with `@st.cache_resource`, then call `model.predict_proba(df)[0, 1]`.
5. **Prediction** section: a risk badge plus *Estimated Risk Probability: `0.347`*.
   - Bands: **Low < tuned threshold** (green), **Moderate: threshold up to 0.60** (amber), **High ≥ 0.60** (red).
   - Anchor "Moderate" at the recall-tuned threshold. That way, any patient the model flags positive is never shown as "Low".
6. **Personalized Suggestions** (`src/suggestions.py`, plain rules on the inputs):
   - Cholesterol ≥ 240 → above the high-risk threshold; diet and exercise could help *(the bullet shown in the video)*
   - Cholesterol 200–239 → borderline
   - Resting BP ≥ 140 → high; ≥ 130 → elevated
   - Fasting blood sugar > 120 → have blood sugar checked
   - Exercise-induced angina → talk to a doctor about chest pain during exertion
   - ST depression ≥ 2 → notable on the ECG
   - No flags → keep up the healthy habits
7. **Disclaimer** block plus "— Created by <your name>".
8. **Log every prediction to Postgres** (see §10).

Run it with `streamlit run app.py` and open `localhost:8501`.

---

## 9b. Phase 5b — Explainability with SHAP

SHAP gives each feature a score for how much it pushed this patient's risk up or down compared with the average patient. The scores add up exactly to the prediction.

**Training side (`src/train.py`)**
1. After choosing the best model, save a background sample alongside it: about 100 rows of preprocessed training data (`pipe[:-1].transform(X_train)`), stored as `models/shap_background.joblib`. These rows define the "average patient".
2. Create a global summary plot (`shap.plots.beeswarm`) on the test set and save it to `reports/figures/shap_summary.png` for the README.

**App side (`app.py`, under the Prediction badge)**
1. Pick the explainer for the winning model:
   - XGBoost or Random Forest: `shap.TreeExplainer(model, background, model_output="probability")`. This explains the probability directly instead of log-odds.
   - Logistic Regression: `shap.LinearExplainer(model, background)`.

   Cache it with `@st.cache_resource`.
2. Explain the **model step**, not the pipeline: `x = pipe[:-1].transform(patient_df)`, then `sv = explainer(x)`.
3. Get the feature names from `pipe[:-1].get_feature_names_out()`. Then **add the one-hot columns back together** (`cp_0…cp_3` → "Chest pain type", and the same for `restecg`, `slope` and `thal`), so the user sees one bar per form field.
4. Show a section **"What drove this prediction"**:
   - the top 5 contributions as a horizontal bar chart, red for raises risk and green for lowers it (`st.pyplot(fig)`)
   - one line per bar, e.g. "Asymptomatic chest pain raised risk by +0.18"
5. Add a caption: *"This shows what influenced the model's estimate, not medical causes."*

**Tests**
- The SHAP values plus the base value equal the predicted probability (within 1e-3).
- The grouped feature names map onto the 13 form fields.

**Effort:** about half a day, once Phase 5 works.

---

## 10. Phase 6 — Database layer (PostgreSQL + SQLAlchemy)

`src/db.py`, written as SQLAlchemy 2.0 ORM:
- `patients_raw`: created by `load_data.py` (from `to_sql`).
- `predictions`: `id` (pk), `created_at` (timestamptz, default now), the 13 input columns with proper types and `CHECK` ranges (e.g. `age BETWEEN 1 AND 120`), `probability` (float, 0–1), `risk_band` (text), `model_name`, `model_version`, `threshold`.
- Create the tables with `Base.metadata.create_all(engine)`. That's enough for this size; add Alembic only if the schema starts changing.
- The app writes one row per prediction inside a session. If the DB is down, show `st.warning` and still return the prediction, so logging never blocks the user.

---

## 11. Phase 7 — Tests, docs, deploy

- **Tests (`pytest`):**
  - cleaning maps every text category to the right code, and `chol == 0` becomes NaN
  - each suggestion rule fires at its boundary (239 vs 240)
  - the saved model returns a probability in [0, 1] for the app's default inputs
  - the risk-band function returns the right band at each edge
- **README:** problem, dataset link, pipeline diagram, the 3-model comparison table, confusion matrix image, app screenshot or GIF, how to run, disclaimer.
- **Deploy:** Streamlit Community Cloud for the app and a free hosted Postgres (Neon or Supabase) through `DATABASE_URL` in Streamlit secrets. Put the live link on your resume.

**Suggested order and time:** Setup + data (day 1) → EDA + cleaning (day 2) → training + evaluation (days 3–4) → app + SHAP + DB (days 5–6) → tests, README, deploy (day 7).

---

## 12. Extra ideas & features (inspired by the video)

### High impact (strongly recommended)
1. **"Why this prediction?" explanations.** Now part of the core plan as Phase 5b (§9b).
2. **Human-readable inputs.** The video's form exposes raw codes ("Chest Pain Type (0–3)", "Thal (1–3)"). Use labelled dropdowns instead (Typical angina / Atypical / Non-anginal / Asymptomatic …), with `help=` tooltips explaining each medical term, and map them to codes behind the scenes. This is a real UX upgrade over the original.
3. **Live threshold slider ("sensitivity mode").** A sidebar slider that moves the decision threshold and updates recall, precision and the confusion matrix live. It demonstrates the video's point about missing sick patients interactively.
4. **Model comparison page.** A second Streamlit page with the LR / RF / XGB metrics table, confusion matrices and ROC/PR curves, plus a dropdown to choose which model the predictor uses.
5. **Prediction history dashboard.** A page that reads the `predictions` table from Postgres: recent predictions, risk-band distribution, average probability over time, and CSV export. This makes PostgreSQL visibly useful.
6. **Probability calibration.** Wrap the model in `CalibratedClassifierCV` and show a reliability plot, so a displayed "0.347" really means about 35%. This is needed because the app shows the raw probability.
7. **Fairness check.** The data is 79% male (visible on the Kaggle page). Report recall separately for female vs male patients and by age group. If recall is lower for women, say so in the README. Few student projects do this.

### Medium effort
8. **What-if simulator.** Sliders for the modifiable factors (cholesterol, BP, blood sugar) that show how the risk would change: "lowering cholesterol to 190 drops risk from 0.35 to 0.27".
9. **Batch prediction.** Upload a CSV of patients, get predictions for all of them, and download the results.
10. **PDF report.** A downloadable one-page summary with the inputs, risk, explanation, suggestions and disclaimer.
11. **Cross-hospital generalization test.** Train on Cleveland + Hungary, test on Switzerland + VA (using the `dataset` column you set aside). Shows how the model behaves on data from a hospital it has never seen.
12. **Missing-data study.** Compare dropping `thal`/`ca`, imputing them, and imputing with missing-indicators. Report the effect on recall in a short table.
13. **Input validation and outlier warnings.** Flag implausible entries (e.g. BP 300, max heart rate above 220 minus age) before predicting.

### Engineering polish (stretch)
14. **FastAPI `/predict` endpoint** that reuses the same `model.joblib`, so the model can serve other clients too.
15. **Docker Compose** (app + Postgres) for a one-command run with `docker compose up`.
16. **Experiment tracking** with MLflow: log every training run's parameters, metrics and artifacts.
17. **GitHub Actions CI** that runs the tests and a quick training smoke test on every push.
18. **Multi-class severity.** Predict the `num` stage (0–4) instead of yes/no, as a secondary model.
19. **Plain-language summary.** Turn the SHAP output into two sentences a non-expert can read, using templates or an LLM call.

### Resume bullets (fill in your real numbers)
- *Built an end-to-end heart disease risk prediction system (Python, scikit-learn, XGBoost, PostgreSQL/SQLAlchemy, Streamlit) on the 920-patient UCI dataset, with missing-value handling, categorical encoding and leakage-safe pipelines.*
- *Compared Logistic Regression, Random Forest and XGBoost with stratified 5-fold CV and prioritized recall; tuned the decision threshold to reach XX% recall at YY% precision on held-out data.*
- *Shipped a Streamlit app with SHAP explanations, rule-based wellness suggestions and Postgres-backed prediction history; deployed at <link>.*

---

## 13. Resources

All links checked on 2026-12-11.

### Data (Phase 1)
- **Kaggle — UCI Heart Disease Data** (the file to train on, `heart_disease_uci.csv`): https://www.kaggle.com/datasets/redwankarimsony/heart-disease-data
- **UCI Machine Learning Repository — Heart Disease** (original source; use it to look up what columns mean): https://archive.ics.uci.edu/dataset/45/heart+disease
  - ⚠️ UCI's raw files have no header row and use `?` for missing values. They also number some codes differently (`cp` 1–4, `slope` 1–3, `thal` 3/6/7). Keep the codes from §6.1 and don't mix the two conventions.

### Setup & database (Phases 0, 1, 6)
- PostgreSQL Docker image: https://hub.docker.com/_/postgres
- PostgreSQL docs: https://www.postgresql.org/docs/
- SQLAlchemy 2.0 ORM quickstart: https://docs.sqlalchemy.org/en/20/orm/quickstart.html
- psycopg2 (Postgres driver): https://www.psycopg.org/docs/

### Data handling (Phases 1–2)
- pandas user guide: https://pandas.pydata.org/docs/user_guide/index.html
- `DataFrame.to_sql` (CSV → Postgres): https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.to_sql.html
- `pandas.read_sql` (Postgres → training): https://pandas.pydata.org/docs/reference/api/pandas.read_sql.html

### Cleaning & preprocessing (Phase 2)
- Pipelines and `ColumnTransformer`: https://scikit-learn.org/stable/modules/compose.html
- Missing values (`SimpleImputer`, `add_indicator`): https://scikit-learn.org/stable/modules/impute.html
- Encoding and scaling (`OneHotEncoder`, `StandardScaler`): https://scikit-learn.org/stable/modules/preprocessing.html

### Training (Phase 3)
- Supervised learning overview (Logistic Regression, Random Forest): https://scikit-learn.org/stable/supervised_learning.html
- XGBoost docs (`XGBClassifier`): https://xgboost.readthedocs.io
- Cross-validation and `GridSearchCV`: https://scikit-learn.org/stable/modules/cross_validation.html

### Evaluation (Phase 4)
- Metrics (recall, precision, F-beta, confusion matrix, ROC/PR): https://scikit-learn.org/stable/modules/model_evaluation.html
- Decision-threshold tuning: https://scikit-learn.org/stable/modules/classification_threshold.html. Its built-in `TunedThresholdClassifierCV` can replace the manual threshold search in §8 step 3.
- Saving the model (joblib): https://scikit-learn.org/stable/model_persistence.html
- matplotlib (plots): https://matplotlib.org/stable/users/index.html

### App & deploy (Phases 5, 7)
- Streamlit docs: https://docs.streamlit.io
- Deploying to Streamlit Community Cloud: https://docs.streamlit.io/deploy/streamlit-community-cloud
- Hosted Postgres, pick one: Neon https://neon.com/docs · Supabase https://supabase.com/docs/guides/database/overview

### Medical reference for the suggestion rules (Phase 5)
Cite these in the README so the cut-offs aren't made up.
- American Heart Association, blood pressure readings: https://www.heart.org/en/health-topics/high-blood-pressure/understanding-blood-pressure-readings
- American Heart Association, cholesterol: https://www.heart.org/en/health-topics/cholesterol/about-cholesterol

### Extras (§12)
- SHAP (explanations): https://shap.readthedocs.io
- Probability calibration: https://scikit-learn.org/stable/modules/calibration.html

---

*Disclaimer for the project itself: this is an educational ML project, not a medical device. Keep the disclaimer visible in the app.*
