# Stage 6: Evaluation: choosing the final model and testing it

> **Update, December 2026:** the shipped model is now an SVM, chosen by the same F2 rule. Its cut-off is 0.44 and its test results are recall 0.941, precision 0.807, accuracy 0.842 and ROC-AUC 0.914. This page records the original Random Forest evaluation; [model_switch_svm.md](model_switch_svm.md) has the SVM's.

**Script:** `src/evaluate.py`. Run it after Stage 5 with `python -m src.evaluate`.
**Outputs:**
- `models/model.joblib`: the final model the app will load. It is not in git; the command above rebuilds it.
- `reports/metrics.json`: every number in this document.
- `reports/figures/confusion_matrix.png` and `reports/figures/roc_pr_curves.png`.

Stage 5 trained three models and compared them using only the training data. Stage 6 answers three questions:
1. Which model do we ship?
2. At what probability do we call a patient "at risk"?
3. How well does it really work on patients it has never seen?

---

## 1. Choosing the model, before looking at the test set

The script reads `reports/cv_results.json` and takes the model with the highest cross-validated **F2**:

| Model | CV F2 |
|---|---|
| **Random Forest** | **0.855** |
| XGBoost | 0.839 |
| Logistic Regression | 0.835 |

The choice is made **before** the test set is touched. If we tested all three and picked the best test score, the test set would become one more tuning step. Its score would then be optimistic, because we picked a winner partly by luck. Keeping the test set as a one-time check is what makes the final number honest.

We use the Random Forest exactly as Stage 5 saved it: settings `max_depth=8` and `min_samples_leaf=5`, refit on all 734 training patients.

## 2. Tuning the decision threshold

A classifier outputs a **probability**, for example 0.62. To turn that into "disease / no disease" we need a cut-off. The default is 0.50, but nothing makes 0.50 special.

**Why lower it?** In screening, a **missed sick patient** (a false negative) is far worse than a false alarm (a false positive), which only costs a follow-up test. A lower cut-off flags more people, so it catches more sick patients (higher recall) and raises more false alarms (lower precision).

**The goal:** catch at least **90%** of sick patients (recall ≥ 0.90), with as few false alarms as possible.

**How we found the threshold, without using the test set:**
1. `cross_val_predict` splits the 734 training patients into 5 folds. It predicts each patient using a model trained on the other 4 folds. These are called **out-of-fold** probabilities: every patient gets a prediction from a model that never saw them.
2. We try every possible cut-off and keep the **highest** one that still reaches 90% recall. The highest such cut-off gives the fewest false alarms (`tune_threshold`).

**Result: threshold = 0.448**, shown as 0.45. On the training folds it gives recall 0.901 and precision 0.771.

**Risk bands the app will show:**

| Band | Probability |
|---|---|
| Low | below 0.45 |
| Moderate | 0.45 to 0.60 |
| High | 0.60 and above |

The script stops with an error if the threshold ever reaches 0.60, because the Moderate band would then be empty.

## 3. The one-time test (184 held-out patients)

The test set has 102 patients with disease and 82 without.

| | Default 0.50 | **Tuned 0.45** |
|---|---|---|
| Recall (sick patients caught) | 0.873 (89 of 102) | **0.922 (94 of 102)** |
| Precision (flagged patients who were sick) | 0.824 | 0.790 |
| F2 | 0.862 | **0.892** |
| F1 | 0.848 | 0.851 |
| Accuracy | 0.826 | 0.821 |
| ROC-AUC | 0.907 | 0.907 |
| Missed sick patients (false negatives) | 13 | **8** |
| False alarms (false positives) | 19 | 25 |

**How to read this:** lowering the threshold found **5 more sick patients**, at the cost of 6 more false alarms. Accuracy barely changed. This trade-off is exactly what we wanted.

The test results are close to the cross-validation results (recall 0.92 vs 0.90, ROC-AUC 0.91 vs 0.87), so the model was not overfit to the training data. The test score is slightly better, which is normal luck with only 184 patients and not a sign of a problem.

**ROC-AUC does not change with the threshold.** It measures how well the model *ranks* patients, sick above healthy, across every possible cut-off. An AUC of 0.907 means that, for a randomly chosen sick patient and a randomly chosen healthy one, the model gives the sick patient the higher probability about 91% of the time.

### The figures
- **`confusion_matrix.png`** shows two 2×2 grids side by side, one at 0.50 and one at 0.45.
  - Rows are the truth and columns are the prediction.
  - The bottom-left cell is the missed sick patients: it drops from 13 to 8.
- **`roc_pr_curves.png`**
  - **ROC curve:** recall against false-alarm rate, across every threshold. The dashed diagonal is random guessing, and the orange dot is our threshold.
  - **Precision-recall curve:** shows the trade-off directly. Moving right catches more sick patients but lowers precision. The dashed line is the 55% disease rate, which is what you would get by flagging everyone.

## 4. Fairness check: women vs men

| Group | Test patients | With disease | Recall | Precision |
|---|---|---|---|---|
| Women | 35 | 8 | 0.875 (7 of 8) | 0.636 |
| Men | 149 | 94 | 0.926 | 0.806 |

**Honest reading:**
- The model misses 1 of 8 sick women. Only 8 cases is far too few to claim a real gap: one patient changes recall by 12.5 points.
- Precision for women is lower because heart disease is much rarer among women in this data (26% vs 63%), so a larger share of the women flagged are false alarms.
- **The real limitation is the data.** Only 194 of the 918 patients are women. This is worth stating openly in the README and the app disclaimer.

## 5. What gets saved for the app

`models/model.joblib` holds a dictionary:

| Key | What it is |
|---|---|
| `pipeline` | preprocessing + Random Forest, so it takes raw form values and returns a probability |
| `threshold` | 0.448 |
| `high_risk` | 0.60 |
| `features` | the 13 input columns, in order |
| `model_name` | `"random_forest"` |
| `model_version` | the date the model was built |
| `background` | 100 preprocessed training patients: the "average patient" that SHAP explanations compare against |

The script also saves `reports/figures/shap_summary.png`, which shows how much each form field moves the prediction on average across the test set.

The app (Stage 7) loads this one file. The threshold travels together with the model, so the two can never get out of sync.

## 6. Tests added

`tests/test_evaluate.py`:
- `tune_threshold` returns the highest cut-off that meets the recall target, and the next one up misses it.
- `scores` builds a confusion matrix that adds up correctly.

All 16 tests in the project pass.

## Key terms

| Term | Meaning |
|---|---|
| Held-out test set | Data kept aside and used once at the end, for an honest score |
| Threshold | The probability above which we predict "disease" |
| Out-of-fold prediction | A prediction for a patient made by a model that did not train on them |
| Recall / sensitivity | Share of sick patients the model catches |
| Precision | Share of flagged patients who are actually sick |
| False negative | A sick patient predicted healthy: the costly mistake here |
| ROC-AUC | How well the model ranks sick above healthy, regardless of threshold |
