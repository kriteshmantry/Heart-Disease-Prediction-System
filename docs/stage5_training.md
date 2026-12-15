# Stage 5 — Training & Comparing the Three Models

> **Update, December 2026:** an SVM (support vector machine) with iterative imputation was added as a fourth candidate. It beat all three models below on F2 (0.865) and is now the shipped model. This page records the original three-model comparison; [model_switch_svm.md](model_switch_svm.md) covers the SVM, its settings and its results.

What was done in Stage 5, why, and what the results mean. The code is [`src/train.py`](../src/train.py) and the raw results are in [`reports/cv_results.json`](../reports/cv_results.json).

Run it yourself (from the project root, with the Postgres container running):

```powershell
.venv\Scripts\python -m src.train
```

It takes about 20 seconds.

---

## 1. The goal of this stage

The video's Step 3: **"Start with Logistic Regression as your baseline, then try Random Forest and XGBoost, and compare all three."**

Stage 5 trains, tunes and compares the three models using **only the training data**. Choosing the final model, tuning the decision threshold and the one-time test on held-out patients are Stage 6 (evaluation).

---

## 2. What happens, in order

```
Postgres (patients_raw, 920 rows)
   │  read_raw()          → rows sorted by id
   │  clean()             → 918 rows, 13 features + target   (Stage 4)
   ▼
train_test_split (stratified, 80/20, random_state=42)
   ├── TRAIN: 734 patients (55.3% disease) ── used for everything below
   └── TEST:  184 patients (55.4% disease) ── locked away until Stage 6
        │
        ▼  for each model: Logistic Regression, Random Forest, XGBoost
   Pipeline = [ preprocessor (impute → scale → one-hot) → model ]
        │
        ▼
   GridSearchCV: try every combination of settings (and flags on/off)
        │   each combination scored with 5-fold stratified cross-validation
        │   on 6 metrics: F2, recall, precision, F1, ROC-AUC, accuracy
        ▼
   pick the best combination by F2 (without missing flags)
   → refit it on all 734 training patients → save to models/candidates/<model>.joblib
        │
        ▼
   write scores to reports/cv_results.json and print the comparison table
```

---

## 3. The concepts, explained

### 3.1 Train/test split
- **Why:** a model always looks good on the data it learned from. To estimate how it will do on *new* patients, 20% (184 patients) is hidden and never used for training or tuning.
- **`stratify=y`:** makes both parts have the same disease rate (55.3% vs 55.4%). Without it, a random split could give, say, 60% in one part and 48% in the other, which would distort the scores.
- **`random_state=42`:** fixes the shuffle so the split is **identical every run**. Stage 6 calls the same `get_split()` and gets exactly the same 184 test patients. (42 is just a convention; any fixed number works.)

### 3.2 Pipeline (preprocessor + model as one object)
Each model is wrapped together with the Stage 4 preprocessor:

```python
Pipeline([("prep", build_preprocessor()), ("model", LogisticRegression())])
```

- When the pipeline is fitted, the imputer and scaler learn their medians and means **only from the rows they are trained on**.
- During cross-validation that means only from the 4 training folds, never from the fold being scored. This is what prevents **data leakage** (cheat sheet A6).
- The saved file contains both steps, so the app can pass raw form values straight in.

### 3.3 Cross-validation (5-fold, stratified)
One train/validation split gives a noisy score: you might get lucky or unlucky with which patients land where. Cross-validation repeats the measurement:

```
Training set (734) split into 5 folds:
 Round 1: [VAL] [ train ] [ train ] [ train ] [ train ]
 Round 2: [ train ] [VAL] [ train ] [ train ] [ train ]
 ...
 Round 5: [ train ] [ train ] [ train ] [ train ] [VAL]
 → 5 scores → report mean ± standard deviation
```

- Every training patient is used for validation exactly once.
- **Stratified** folds keep the 55% disease rate in each fold.
- **mean ± std:** the mean is the expected score. The std (standard deviation) is how much it varied between folds, i.e. how much to trust differences. If two models differ by less than about one std, the difference is likely noise.

### 3.4 The three models

| Model | How it works, in plain words | Strengths | Weaknesses |
|---|---|---|---|
| **Logistic Regression** (the baseline) | Gives each feature a weight, adds them up into a score, and squashes the score into a probability between 0 and 1 with the sigmoid curve. | Simple, fast, easy to explain ("each extra blocked vessel raises the odds by X"); a strong baseline on small data. | Only learns straight-line effects; it can't combine features in complex ways unless you build those combinations yourself. |
| **Random Forest** | Builds 300 decision trees, each on a random sample of patients and features, and averages their votes. A decision tree is a flowchart of yes/no questions ("ca ≥ 1? → cp = asymptomatic? → …"). | Captures interactions and non-linear patterns; robust; little tuning needed. | Less interpretable; a larger file (~3 MB). |
| **XGBoost** (gradient boosting) | Also builds many trees, but **in sequence**: each new tree focuses on correcting the mistakes of the trees before it. The learning rate controls how much each tree contributes. | Often the strongest on tabular data. | Overfits easily on small data unless kept shallow and slow, which is what the tuning picked. |

### 3.5 Hyperparameters and grid search
- **Parameters** are what the model *learns* (e.g. Logistic Regression's weights).
- **Hyperparameters** are the settings *you* choose before training (e.g. tree depth).
- **`GridSearchCV`** tries **every combination** in a grid and scores each one with 5-fold cross-validation.

| Model | Hyperparameter | What it controls | Values tried | Best |
|---|---|---|---|---|
| Logistic Regression | `C` | Inverse of regularization strength. Small C = simpler model with weights pushed toward 0; large C = fits the data more closely. | 0.01, 0.1, 1, 10 | **10** |
| Random Forest | `max_depth` | How many questions deep each tree can go (None = unlimited) | None, 5, 8 | **8** |
| | `min_samples_leaf` | Minimum patients at the end of a branch; higher values give smoother, less overfit trees | 1, 3, 5 | **5** |
| XGBoost | `max_depth` | Depth of each tree | 2, 3, 4 | **2** |
| | `learning_rate` | How much each new tree corrects the previous ones (smaller = more careful) | 0.03, 0.1 | **0.03** |
| | `n_estimators` | Number of trees | 200, 400 | **200** |
| All three | `prep` | Preprocessor without vs with missing-value flags | both | **without** (see §4) |

Configurations tried: Logistic Regression 8, Random Forest 18, XGBoost 24. Each was fitted 5 times (once per fold), **250 fits in total**.

**What the chosen settings say:** Random Forest and XGBoost both picked the **most cautious** options in their grids (smoothest leaves, shallowest trees, slowest learning). That's typical for a small dataset: complex models start memorizing noise.

### 3.6 The metrics
Every metric comes from the four outcomes in a **confusion matrix**:

|  | Model says "disease" | Model says "healthy" |
|---|---|---|
| **Actually has disease** | True Positive (TP) ✅ | **False Negative (FN): a missed sick patient** ❌❌ |
| **Actually healthy** | False Positive (FP): a false alarm ❌ | True Negative (TN) ✅ |

| Metric | Formula | Question it answers |
|---|---|---|
| **Recall** (sensitivity) | TP / (TP + FN) | Of the patients who **are** sick, what share did we catch? **Our priority.** |
| **Precision** | TP / (TP + FP) | Of the patients we **flagged**, what share are actually sick? |
| **F1** | Harmonic mean of precision and recall | One number that balances both equally |
| **F2** | Like F1, but **recall counts twice as much** as precision | Our selection metric: it matches "missing a sick patient is worse than a false alarm" |
| **ROC-AUC** | Area under the ROC curve (0.5 = coin flip, 1.0 = perfect) | How well the model **ranks** sick patients above healthy ones, at any threshold |
| **Accuracy** | (TP + TN) / everyone | Share of correct answers. **Misleading on its own:** it treats a missed sick patient the same as a false alarm, which is the video's point. |

**Why F2 to select:** recall alone can be gamed by flagging everyone (100% recall, useless precision). F2 rewards high recall but still punishes a flood of false alarms.

---

## 4. The missing-value flag experiment (and why the flags were not shipped)

The plan said to test adding 0/1 "was missing" flags for `ca`, `thal` and `slope` (cheat sheet A12). The grid tried every model both ways:

| Model | Best F2 without flags | Best F2 with flags | Difference |
|---|---|---|---|
| Logistic Regression | 0.835 | 0.848 | +0.013 |
| Random Forest | 0.855 | 0.852 | −0.002 |
| XGBoost | 0.839 | 0.841 | +0.002 |

**The flags were not used for the saved models**, even where they scored slightly higher, for two reasons:
1. **They mostly encode the hospital.** `ca` is missing for 96–99% of patients from every hospital *except* Cleveland (2%), and `thal` follows a similar pattern (EDA §3). A "ca was missing" flag is therefore close to "not from Cleveland". The small gain for Logistic Regression is likely the model using that hospital signal, the same trap as the cholesterol flag.
2. **They would never fire in the app.** The Streamlit form makes the user fill every field, so at prediction time every flag would be 0. The model would be scored on a pattern it can never use in practice.

The code enforces this with a custom refit rule, `best_without_flags()`: `GridSearchCV` still *scores* flagged configurations (so the experiment is recorded), but the model it saves is always the best one **without** flags.

---

## 5. Results

5-fold cross-validation on the 734 training patients, best settings per model, **no missing flags**:

| Model | **F2** | **Recall** | Precision | F1 | ROC-AUC | Accuracy |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.835 ± 0.022 | 0.842 ± 0.020 | 0.809 ± 0.058 | 0.824 ± 0.034 | 0.873 ± 0.044 | 0.800 ± 0.046 |
| **Random Forest** | **0.855 ± 0.021** | **0.867 ± 0.018** | 0.810 ± 0.047 | **0.837 ± 0.030** | 0.873 ± 0.048 | **0.812 ± 0.040** |
| XGBoost | 0.839 ± 0.027 | 0.847 ± 0.030 | 0.807 ± 0.041 | 0.826 ± 0.028 | **0.874 ± 0.044** | 0.802 ± 0.035 |

### What this means
1. **Random Forest leads on the metric we care about**: F2 0.855 and recall 0.867. It catches about **87 of every 100 sick patients**, and about 81% of the patients it flags are really sick.
2. **But the three models are very close.** The gaps (≤ 0.02 in F2) are about **one standard deviation**, so the ranking could change with a different split. All three rank patients about equally well (ROC-AUC ≈ 0.87).
3. **The baseline holds up.** Logistic Regression, the simplest model, is within about 0.02 of the best. That's common on small, clean tabular datasets, and it's a good interview talking point: the fancier models aren't automatically better.
4. **These scores use the default 0.5 threshold.** Lowering the threshold in Stage 6 will raise recall further, at some cost in precision.

### Honest caveats
- **Slight optimism.** The scores come from the same folds that were used to *choose* the settings, so they're a little optimistic. The untouched test set in Stage 6 gives the unbiased number.
- **Some best values sit at the edge of their grid** (Logistic Regression `C=10`, Random Forest `min_samples_leaf=5`, XGBoost `max_depth=2`, `learning_rate=0.03`, `n_estimators=200`). Extending the grids could move the scores slightly, but with gaps this small it won't change the story. It's an optional extension, not a requirement.

---

## 6. Files produced

| File | What it is | In git? |
|---|---|---|
| `src/train.py` | The training script | ✅ |
| `tests/test_train.py` | Tests: the split is 80/20, stratified and repeatable with no overlap; every model trains and outputs valid probabilities; the refit rule never picks a flagged config | ✅ |
| `reports/cv_results.json` | All scores, best settings, the flag experiment, timings | ✅ |
| `models/candidates/logistic_regression.joblib` (5 KB) | Best LR pipeline, refit on all training data | ❌ (rebuilt by `python -m src.train`) |
| `models/candidates/random_forest.joblib` (3 MB) | Best RF pipeline | ❌ |
| `models/candidates/xgboost.joblib` (240 KB) | Best XGBoost pipeline | ❌ |

---

## 7. Syntax used in this stage

| Syntax | What it does |
|---|---|
| `train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)` | Fixed, stratified 80/20 split |
| `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` | Defines 5 stratified folds for cross-validation |
| `Pipeline([("prep", ...), ("model", ...)])` | Preprocessor + model as one object |
| `LogisticRegression(C=..., max_iter=2000)` | Linear model; `max_iter` gives the solver enough steps to finish |
| `RandomForestClassifier(n_estimators=300, max_depth=..., min_samples_leaf=..., random_state=42)` | Forest of 300 trees |
| `XGBClassifier(max_depth=..., learning_rate=..., n_estimators=..., subsample=0.8, eval_metric="logloss")` | Boosted trees; `subsample=0.8` trains each tree on 80% of rows to reduce overfitting |
| `make_scorer(fbeta_score, beta=2)` | Turns the F2 formula into a scorer `GridSearchCV` can use |
| `GridSearchCV(pipe, grid, scoring={...}, refit=..., cv=CV, n_jobs=-1)` | Tries every grid combination with CV; `scoring` dict = several metrics at once; `refit` = how to pick the winner (a metric name or a function); `n_jobs=-1` = use all CPU cores |
| `{"model__C": [...]}` | Grid key format: `<step name>__<parameter>` reaches inside the pipeline |
| `{"prep": [prep_a, prep_b]}` | A grid can swap a whole pipeline step |
| `search.fit(X_train, y_train)` | Runs the whole search |
| `search.best_params_`, `search.best_estimator_`, `search.cv_results_` | Winning settings, the winning model refit on all training data, every score for every configuration |
| `joblib.dump(model, path)` / `joblib.load(path)` | Save / load a trained pipeline |

---

## 8. What's next: Stage 6 (evaluation)

1. **Pick the final model.** Random Forest leads on F2 but by a small margin. Compare the three on their out-of-fold predictions.
2. **Tune the decision threshold** below 0.5 to push recall to about 90%, using cross-validation predictions, never the test set.
3. **Test once on the 184 held-out patients:** confusion matrices, classification report, ROC and precision–recall curves for all three.
4. **Fairness check:** recall for women vs men.
5. **Save the final model** as `models/model.joblib` plus `metrics.json` for the app.
