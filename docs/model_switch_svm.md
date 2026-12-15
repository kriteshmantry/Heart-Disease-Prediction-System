# Switching the model from Random Forest to SVM: prerequisites and impact

**Status:** done (15 December 2026). The app, website and API now use the SVM.

This file covers why the switch was made, what was needed before retraining, what changed in each part of the
project, and the results. Sections 1–7 were written before the switch, as the proposal; section 0 has the outcome.

---

## 0. Outcome

### Cross-validation on the 734 training patients (the numbers that chose the model)

| Model | F2 | Recall | Precision | ROC-AUC | Accuracy |
|---|---|---|---|---|---|
| Random Forest (previous) | 0.855 | 0.867 | 0.810 | 0.873 | 0.812 |
| **SVM** (C = 3, gamma = 0.03, iterative imputation) | **0.865** | **0.877** | **0.823** | **0.881** | **0.826** |

The missing-value flags still made no difference for the SVM (best F2 0.865 with them, 0.865 without), so they stay
out.

### Cut-off

Tuned on out-of-fold training predictions for 90% recall: **0.437** (shown as 44%), down from 0.448. On the training
folds it gives recall 0.902, precision 0.803, accuracy 0.823, with 90 false alarms instead of the forest's 109.

### Test set (184 patients, a second look)

| | SVM, tuned 0.44 | Random Forest, tuned 0.45 |
|---|---|---|
| Sick patients caught | **96 of 102** (0.941) | 94 of 102 (0.922) |
| Sick patients missed | **6** | 8 |
| False alarms | **23** | 25 |
| Precision | **0.807** | 0.790 |
| Accuracy | **0.842** | 0.821 |
| ROC-AUC | **0.914** | 0.907 |
| Women: sick caught | 6 of 8 | 7 of 8 |

Better on every overall number, by small margins, as expected. One more woman with heart disease was missed. With
only 8 such women in the test set, that's one patient, so it can't show whether the SVM is worse for women. It is
reported here and in the README rather than left out.

### What else changed

- **What the model relies on.** Chest pain type is still first. The number of major vessels narrowed is now a
  clear second (about 10 points on average), ahead of sex, chest pain during exercise and ST depression.
- **The sample patient** (50, female, typical angina) now gets **4%** instead of 22%. The SVM is more confident that
  this patient is low risk, mostly because of 0 narrowed vessels, female sex and typical angina.
- **Probability calibration.** scikit-learn 1.10 deprecates `SVC(probability=True)` and removes it in 1.11, so the SVM
  is wrapped in `CalibratedClassifierCV(SVC(), method="sigmoid", ensemble=False)`, which is the same Platt scaling.
- **Explanations** take about 1 second per estimate (Permutation SHAP, fixed seed), and still add up exactly.
- **Evaluation** takes about 3.5 minutes, almost all of it the SHAP summary over 184 test patients.

---

## 1. Why switch

All numbers below come from the **training split only** (734 patients). The held-out test set was not used for any of
this.

### The comparison (5 × 5 repeated cross-validation, every model set to catch 90% of sick patients)

| Model | ROC-AUC | Precision | Accuracy | False alarms (of 734) |
|---|---|---|---|---|
| Random forest (current) | 0.874 | 77.6% | 80.2% | 106 |
| **SVM + iterative imputation** | 0.881 | **80.2%** | **82.3%** | **90** |
| Ensemble LR+RF+XGB+SVM + iterative imputation | 0.886 | 79.8% | 81.9% | 93 |
| Ensemble LR+RF+XGB (average) | 0.879 | 78.7% | — | 99 |
| Logistic regression | 0.874 | 78.3% | — | 101 |
| XGBoost | 0.877 | 77.0% | — | 110 |

Tuning the random forest itself (1000 trees, balanced classes, calibration, a heart-rate feature) changed nothing
beyond about ±0.3 points.

### The tuned SVM under the project's own selection rule

Stage 5 ranks models by cross-validated **F2** (recall counts twice as much as precision). A tuned SVM wins that
ranking without any change to the rule:

| 5-fold CV, training set | F2 | Recall | Precision | ROC-AUC | Accuracy |
|---|---|---|---|---|---|
| Random forest (current) | 0.855 | 0.867 | 0.810 | 0.873 | 0.812 |
| **SVM + iterative imputation** (C = 3, gamma = 0.03) | **0.867** | **0.879** | **0.824** | **0.881** | **0.827** |

### Why not just move the cut-off?

Raising the random forest's cut-off buys precision by missing sick patients:

| Catches (recall) | Precision | Accuracy | Sick patients missed | False alarms |
|---|---|---|---|---|
| 95% | 73.1% | 77.9% | 20 | 142 |
| **90% (now)** | 77.6% | 80.2% | 40 | 106 |
| 85% | 79.7% | 79.8% | 60 | 88 |
| 80% | 82.2% | 79.4% | 81 | 70 |

The SVM reaches about the same precision as the 85% row **while still catching 90%**. So the model should change,
not the cut-off.

---

## 2. What the new model is

- **SVM (support vector machine) with an RBF kernel.** It separates sick from healthy patients with a smooth, curved
  boundary in the 22-column input space. It's a single model, not an ensemble.
- **Probabilities via Platt scaling.** An SVM gives a score, not a probability. `CalibratedClassifierCV` fits a small
  logistic curve on that score, using 5-fold cross-validation, to turn it into a probability. The risk bands
  and the 90%-recall cut-off work on that probability as before.
- **Iterative imputation for missing numbers.** Today, a missing number is filled with the training median. Iterative imputation instead predicts it from the patient's other
  values. Categories keep the most-frequent fill.

The missing-value flags stay out, for the same reason as before: they mostly reveal which hospital a patient came
from.

---

## 3. Prerequisites (checked on 15 December 2026)

| Needed | Status |
|---|---|
| Raw data `data/raw/heart_disease_uci.csv` | Present |
| PostgreSQL container `hdp-postgres` running (training reads the patients from it) | Running |
| Python packages | Nothing new: `SVC` and `IterativeImputer` are in scikit-learn 1.10, `PermutationExplainer` in SHAP 0.54 |
| Time | Training about 1–2 minutes; evaluation about 3–4 minutes (SHAP summary over 184 test patients) |
| Disk | Model file stays small (an SVM stores its support vectors, a few hundred rows) |

Nothing needs to be installed or downloaded.

---

## 4. What changes, file by file

### Training and evaluation

| File | Change |
|---|---|
| `src/preprocess.py` | `build_preprocessor()` gets an option to use iterative imputation for numbers |
| `src/train.py` | Adds an `svm` candidate with a small grid (C, gamma). LR, RF and XGBoost stay in the comparison |
| `src/evaluate.py` | No logic change: it already picks the best F2, tunes the cut-off on out-of-fold predictions and tests once |
| `src/explain.py` | Swaps `TreeExplainer` (trees only) for `PermutationExplainer` (works for any model) |

### Explanations (the "what moved this estimate" bars)

| | Random forest now | SVM after |
|---|---|---|
| SHAP method | Tree SHAP: exact, built for trees | Permutation SHAP: model-agnostic, estimated by trying orderings of the answers |
| Time per estimate | Instant | About **1 second** (measured: 1.0 s) |
| Do the bars add up to the estimate? | Yes | Yes (measured gap 0.00000) |
| Exact Shapley values? | Yes | Close estimates; small answers may shift by a fraction of a point between runs |

Kernel SHAP was also measured: 8.4 s per estimate with 100 reference patients, 1.7 s with 20. Permutation SHAP is
the fastest of the three.

### App, website and API

| Part | Effect |
|---|---|
| Streamlit risk check | Each estimate takes about a second longer. The result, bars, ECG strips and suggestions look the same |
| "How the model reached this number" (`app_pages/check.py`) | Rewritten: it currently describes 300 trees being averaged ("The trees combine"). It will describe the SVM's boundary and Platt scaling instead |
| How it works page and website text | "Logistic Regression, Random Forest and XGBoost" becomes "… and an SVM"; the model name map gets an `svm` entry |
| Website `/predict` | Same request and response format, about 1 second slower. The "Estimating…" button state already covers the wait |
| API `/health` | Reports `"model": "svm"` and the new version date |
| History page | Old rows keep `model_name = random_forest`; new rows say `svm`. The model version column tells them apart |
| Database | No schema change |
| ECG strips | Unchanged: they're drawn from the inputs, not the model |

### Reports and docs (all regenerated or rewritten)

- `reports/cv_results.json`, `reports/metrics.json` and the three figures (confusion matrices, ROC/PR curves, SHAP
  summary). The website copies these automatically through `scripts/sync-data.mjs`.
- `README.md`: the results tables, the headline numbers ("catches 92%…", "ROC-AUC 0.91"), the pipeline diagram, the
  cut-off (0.45 today) and the risk-band text, and the screenshots.
- `docs/stage5_training.md`, `docs/stage6_evaluation.md`, `docs/app.md`, `docs/website.md`,
  `docs/cleaning_preprocessing_cheatsheet.md` (imputation), plus this file updated with the final numbers.

### Tests

| Test | Change |
|---|---|
| `test_app.py`: sample patient gets about 22% | The SVM gives the sample patient a different number; the expected value is updated |
| `test_app_helpers.py`: SHAP bars add up | Kept; tolerance stays 1e-3 |
| `test_train.py` | Covers the new candidate |
| GitHub Actions | Unaffected: model-dependent tests are still skipped there |

---

## 5. What stays the same

- The 13 form fields, the API request and response shape, and the database table.
- The 90% recall target and the method for choosing the cut-off (out-of-fold, training split only).
- Risk bands: low below the cut-off, moderate up to 60%, high from 60%. **The cut-off value itself will change** from
  0.45 to whatever the SVM needs for 90% recall.
- The F2 selection rule. The SVM is chosen by the same rule that chose the random forest.

---

## 6. Honest caveats

- **The gain is real but small.** Precision rises about 2.6 points and accuracy about 2, or roughly 15 fewer false
  alarms out of 734. On the 184-patient test set that's about 3–4 fewer false alarms.
- **The estimate is slightly optimistic.** The SVM was found by trying about 20 ideas on the same training data. The
  true gain is probably a little smaller.
- **The test set has already been used once**, for the random forest. The SVM's test numbers will be reported as a
  second look, with that caveat in the docs. They must not be used to tune anything.
- **Less transparent globally.** A forest can be described as "300 trees, each a few questions deep". An SVM is
  harder to describe in one sentence, so the per-patient SHAP bars carry more of the explaining.
- **The new test numbers could come out lower than today's** (recall 0.922, precision 0.790), because 184 patients
  is a small, noisy sample. If they do, they'll be reported as they are.

---

## 7. Order of work, once approved

1. Add the iterative-imputation option and the SVM candidate; run `python -m src.train`.
2. Run `python -m src.evaluate`: new model, cut-off, test results, figures.
3. Switch `src/explain.py` to Permutation SHAP.
4. Update the app's technical explanation and the model-name text on the app and website.
5. Update the tests, then run all 49 locally.
6. Rewrite the README and the stage docs with the new numbers; retake the screenshots.
7. Check the app, website and API in the browser.

**Rollback:** git keeps the previous code. Going back is a revert, then `python -m src.train` and
`python -m src.evaluate`, which rebuild the same random forest (fixed random seed).
