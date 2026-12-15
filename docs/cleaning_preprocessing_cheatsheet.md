# Data Cleaning & Preprocessing: Prerequisites and Syntax Sheet

A companion to [`src/preprocess.py`](../src/preprocess.py). Part A covers the concepts you need first. Part B is a syntax sheet of every command the code uses, plus the inspection commands from the EDA notebook. Part C walks through our code step by step, Part D lists common mistakes, and Part E has self-check questions.

---

## Part A: Prerequisites

Read these in order. Each one ends with why it matters in this project.

### A1. Python basics you'll see
| Concept | Example | Meaning |
|---|---|---|
| dict | `{"Male": 1, "Female": 0}` | Lookup table from key to value. Used for every text-to-number mapping. |
| list | `["age", "chol"]` | Ordered collection. Used for groups of column names. |
| tuple | `(X, y)` | Fixed-size group. Functions return several values this way. |
| f-string | `f"{n} rows"` | Puts variables inside text. |
| type hints | `def clean(raw: pd.DataFrame) -> pd.DataFrame:` | Says what goes in and out. Python doesn't enforce them, but they make code readable. |

### A2. pandas DataFrame and Series
- A **DataFrame** is a table: rows (patients) × columns (measurements). A **Series** is one column.
- Every column has a **dtype** (data type): `int64` (whole numbers), `float64` (decimals, and the only number type that can hold NaN), `str`/`object` (text), `bool`.
- The **index** is the row label (0, 1, 2, …).
- **Why it matters:** our raw data mixes text (`"asymptomatic"`), true/false values and numbers. Models only accept numbers, so cleaning converts everything to `float64`.

### A3. Missing values
- pandas shows a missing number as **`NaN`** ("Not a Number"). Data coming back from a database can use **`None`** instead. `isna()` treats both as missing.
- **Disguised missing values** are real-looking numbers that actually mean "not measured". A cholesterol of **0** is impossible, so those 172 zeros are missing values.
- **Why it matters:** if you leave the zeros in, the model learns that "cholesterol 0" is a real reading, and because those patients are mostly Swiss and sick, it learns something false.

### A4. Feature types
| Type | Meaning | Our columns | How we prepare it |
|---|---|---|---|
| **Numeric (continuous)** | A measurement on a scale | `age, trestbps, chol, thalach, oldpeak` | Fill gaps with the median, then scale |
| **Numeric (discrete count)** | Whole-number counts | `ca` (0–3 vessels) | Same as numeric: the order 0 < 1 < 2 < 3 is meaningful |
| **Categorical (nominal)** | Labels with **no order** | `cp, restecg, slope, thal` | Fill gaps with the most common value, then one-hot encode |
| **Binary** | Exactly two values, 0/1 | `sex, fbs, exang` | Fill gaps with the most common value. Already 0/1, so nothing else to do. |
| **Target (label)** | What we predict | `target` (0 = healthy, 1 = disease) | Never used as an input |

**Nominal vs ordinal:** chest pain types are coded 0–3, but "3" isn't "three times" "1". The codes are just names. If you feed them in as plain numbers, a linear model assumes an order that doesn't exist. That's why we one-hot encode them.

### A5. Target and binary classification
- The original `num` column runs from 0 to 4 (disease severity). We predict **yes/no**: `target = 1 if num > 0 else 0`. This is **binary classification**.

### A6. Train/test split and data leakage (the most important concept)
- We hold back about 20% of patients as a **test set** that the model never sees during training. That's how we measure real-world performance.
- **Data leakage** happens when information from the test set sneaks into training. Example: computing the median cholesterol from **all** 918 patients, then using it to fill gaps in the training data. The training data now "knows" something about the test patients, and the scores come out too optimistic.
- **The rule:** anything *learned from the data* (medians, means, standard deviations, the list of categories) is learned from the **training split only**.
- That's why our code has two separate parts:
  - **`clean()`** contains only fixed rules (`0 → NaN`, `"Male" → 1`, `num > 0 → 1`). Nothing is learned, so it's safe to run on all data before splitting.
  - **`build_preprocessor()`** learns medians and scales, so it is only *fitted* later, on the training split.

### A7. `fit`, `transform`, `fit_transform`
Every scikit-learn preprocessing tool has the same three methods:
| Method | What it does | Imputer example |
|---|---|---|
| `fit(X_train)` | **Learns** from data | Computes the median of each column |
| `transform(X)` | **Applies** what was learned | Fills NaNs with those stored medians |
| `fit_transform(X_train)` | Both at once | Use **only** on training data |

On test data or new patients you call **only `transform`**. Calling `fit` on them again is leakage.

### A8. Imputation (filling missing values)
| Strategy | Fills with | When to use |
|---|---|---|
| `median` | Middle value | Numbers with outliers or skew (cholesterol has values up to 603). Outliers don't move it. |
| `mean` | Average | Numbers with a symmetric distribution and no outliers |
| `most_frequent` | Most common value (the mode) | Categories and 0/1 columns |
| `constant` | A value you choose | When "missing" should become its own category |

### A9. Scaling (standardization)
- `StandardScaler` converts each value to **z = (x − mean) / std**. Afterwards each column has mean 0 and standard deviation 1.
- **Why:** cholesterol is in the hundreds and ST depression is around 0–6. Logistic Regression would otherwise treat bigger numbers as more important, and it trains faster on scaled data.
- **Tree models (Random Forest, XGBoost) don't need scaling**, because they split on thresholds. Scaling does no harm, though, so we keep one shared preprocessor for the tree models and Logistic Regression.
- **The SVM does need scaling**: it measures distances between patients, so a column in large units would dominate. Its preprocessor also fills missing numbers with **iterative imputation**, which predicts each missing value from the patient's other numbers instead of using the median.

### A10. One-hot encoding
Each category becomes its own 0/1 column:
```
cp = 3 (asymptomatic)  →  cp_0=0, cp_1=0, cp_2=0, cp_3=1
```
- No false order is implied, and each category gets its own weight in the model.
- `handle_unknown="ignore"`: if the app ever sends a code that wasn't in training, all the `cp_*` columns become 0 instead of crashing.

### A11. Pipeline and ColumnTransformer
- A **Pipeline** chains steps, e.g. impute, then scale. Calling `fit` on it fits each step in order.
- A **ColumnTransformer** sends **different columns to different pipelines** and glues the results back together side by side.
- **Why it matters:** the whole preprocessor plus the model gets saved as **one object** in Stage 5. The app hands it the 13 raw form values and gets a prediction back, with no duplicated cleaning code and no chance of the app preparing data differently from training.

### A12. Missing indicators, and the trap in this dataset
- `MissingIndicator` adds a 0/1 column for "this value was missing". Sometimes missingness carries real signal, for example when a test is only ordered for sick patients.
- **The trap:** in this dataset, missing cholesterol mostly means "Swiss hospital", and Swiss patients are 93% sick (see EDA section 3). A "cholesterol missing" flag would teach the model to recognize the hospital, not the patient. So the flag is optional and only allowed for `ca`, `thal` and `slope`, to be tested in Stage 5.

---

## Part B: Syntax sheet

`df` = a DataFrame, `s` = a Series (one column).

### B1. Inspecting data (EDA and debugging)
| Syntax | What it does | Example / note |
|---|---|---|
| `pd.read_csv(path)` | Load a CSV into a DataFrame | `pd.read_csv("data/raw/heart_disease_uci.csv")` |
| `pd.read_sql(query, engine)` | Load the result of a SQL query | `pd.read_sql("SELECT * FROM patients_raw ORDER BY id", engine)` |
| `df.shape` | (rows, columns) | `(920, 16)` |
| `df.head(n)` | First n rows (default 5) | Quick look |
| `df.dtypes` | Type of each column | Look for `object` columns that should be numbers |
| `df.info()` | dtypes + non-null counts | One-shot overview |
| `df.describe()` | count, mean, std, min, quartiles, max | Spots impossible values (chol min = 0!) |
| `df.isna().sum()` | Missing count per column | |
| `df.isna().mean() * 100` | Missing **%** per column | `.mean()` of True/False = the share that is True |
| `s.value_counts()` | Count of each distinct value | `df["cp"].value_counts()` |
| `s.unique()` / `s.nunique()` | Distinct values / how many | Finds typos in categories |
| `df.duplicated().sum()` | Number of repeated rows | Found 2 |
| `df.groupby(col)[other].mean()` | Average of `other` per group | Disease rate per chest-pain type |

### B2. Selecting and changing data
| Syntax | What it does | Example / note |
|---|---|---|
| `df["col"]` | One column (a Series) | `df["chol"]` |
| `df[["a", "b"]]` | Several columns (a DataFrame) | `df[FEATURES]`. Note the **double** brackets. |
| `df.copy()` | Independent copy | We never modify the caller's DataFrame |
| `s == 0` | Boolean mask (True where the condition holds) | `df["chol"] == 0` |
| `df.loc[mask, "col"] = value` | Set values where the mask is True | `df.loc[df["chol"] == 0, "chol"] = np.nan`. **Always use `.loc` for this** (see D1). |
| `df.drop(columns=[...])` | Remove columns | `df.drop(columns=["id", "num"])` |
| `df.rename(columns={old: new})` | Rename columns | `{"thalch": "thalach"}` |
| `s.map(dict)` | Replace each value using a dict. **Values not in the dict become NaN.** | `df["sex"].map({"Male": 1, "Female": 0})` |
| `s.replace(old, new)` | Replace specific values; values not listed stay as they are | `df["chol"].replace(0, np.nan)` |
| `(s > 0).astype(int)` | True/False → 1/0 | `target = (df["num"] > 0).astype(int)` |
| `df.astype(float)` | Change dtype | Makes every feature numeric (and able to hold NaN) |
| `s.notna()` / `s.isna()` | True where present / missing | Used to detect unknown categories |
| `mask.any()` | Is at least one value True? | |
| `df.drop_duplicates()` | Remove repeated rows (keeps the first) | 920 → 918 |
| `df.reset_index(drop=True)` | Renumber rows 0…n−1 | After dropping rows |
| `np.nan` | The missing-value constant | Needs `import numpy as np` |
| `df.to_csv(path, index=False)` | Save to CSV | `index=False` avoids an extra unnamed column |

### B3. scikit-learn preprocessing
| Syntax | What it does | Key parameters |
|---|---|---|
| `SimpleImputer(strategy="median")` | Fills NaN with each column's median (learned in `fit`) | `strategy`: `"mean"`, `"median"`, `"most_frequent"`, `"constant"` (+ `fill_value=`) |
| `StandardScaler()` | z-score each column (mean 0, std 1) | `with_mean`, `with_std` (both True by default) |
| `OneHotEncoder(handle_unknown="ignore")` | One 0/1 column per category | `handle_unknown="ignore"` avoids crashes on unseen codes; `drop="first"` drops one column per feature |
| `MissingIndicator(features="all")` | 0/1 "was missing" column per input | `"all"` = a flag for every listed column (the default only flags columns that had gaps during `fit`) |
| `Pipeline([("name", step), ...])` | Run steps in order | The last step can be a model (Stage 5) |
| `ColumnTransformer([(name, transformer, columns), ...])` | Different transformers for different columns, results side by side | `sparse_threshold=0` = always return a normal (dense) array; `remainder="drop"` (default) drops unlisted columns |
| `obj.fit(X)` | Learn | Training data only |
| `obj.transform(X)` | Apply | Any data |
| `obj.fit_transform(X)` | Learn + apply | Training data only |
| `obj.get_feature_names_out()` | Names of the output columns | e.g. `num__age`, `cat__cp_3.0`, `bin__sex` |
| `pipe[:-1]` / `pipe[-1]` | Pipeline slicing: all steps except the model / just the model | Used for SHAP later |

### B4. Coming in Stage 5 (preview)
| Syntax | What it does |
|---|---|
| `train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)` | 80/20 split that keeps the same disease rate in both parts, and gives the same split every run |
| `Pipeline([("prep", build_preprocessor()), ("model", LogisticRegression())])` | Preprocessor + model as one object |

---

## Part C: How `src/preprocess.py` works, step by step

### `clean(raw)`: fixed rules, safe before splitting
| Step | Code | Why |
|---|---|---|
| 1 | `df = raw.copy()` | Don't modify the caller's data |
| 2 | `df[TARGET] = (df["num"] > 0).astype(int)` | Stages 1–4 become "disease" |
| 3 | `df.drop(columns=["id", "num"])` | `id` is not a feature; `num` would give away the answer |
| 4 | `df.rename(columns={"thalch": "thalach"})` | Match the classic name used by the app |
| 5 | `df.loc[df["chol"] == 0, "chol"] = np.nan` (same for `trestbps`) | Disguised missing values become real ones |
| 6 | `for col, mapping in CODES.items(): df[col] = df[col].map(mapping)` | Text → the app's numeric codes |
| 7 | `unknown = before & df[col].isna()` → `raise ValueError` | `map` silently turns unrecognized values into NaN. We catch that instead of hiding a typo. |
| 8 | `df[FEATURES] = df[FEATURES].astype(float)` | Every feature numeric; NaN allowed |
| 9 | `df.drop_duplicates().reset_index(drop=True)` | 920 → 918 rows |

`dataset` (the hospital) stays in the cleaned table but is **not** in `FEATURES`, so the model never sees it. We keep it for the cross-hospital test.

### `build_preprocessor()`: learned rules, fitted on training data only
```
                       ┌─ num: median impute → StandardScaler ─┐  6 columns
13 raw form features ──┼─ cat: mode impute  → OneHotEncoder  ──┼─ 13 columns (cp 4 + restecg 3 + slope 3 + thal 3)
                       ├─ bin: mode impute                    ─┤  3 columns
                       └─ missing (optional): 0/1 flags       ─┘  + 1 per indicator column
                                                                   = 22 columns into the model
```

### `split_xy(df)`
Returns `X` (the 13 features) and `y` (the target).

### `prepare()`
Reads from Postgres, cleans, and saves `data/processed/heart_clean.csv`. Run it with `python -m src.preprocess`.

---

## Part D: Common mistakes

1. **Chained assignment:** `df[df["chol"] == 0]["chol"] = np.nan` **does nothing**: it changes a temporary copy. Always use `df.loc[mask, "col"] = value`.
2. **Fitting on all data before splitting** (`imputer.fit(X)` and then splitting) is leakage. Split first, then fit the pipeline on the training part.
3. **Label-encoding nominal categories** (feeding `cp` as 0–3 into Logistic Regression) invents an order. One-hot encode instead.
4. **Forgetting disguised missing values:** `isna()` won't catch zeros. Use `describe()` and look at the minimum values.
5. **`map` with an incomplete dict** silently creates NaN. Check for unknown values, as `clean()` does.
6. **Scaling the target:** never transform `y`. Only `X` goes through the preprocessor.
7. **Preparing data differently in the app:** if the app scales or encodes data itself, it will drift from training. Save the whole pipeline and pass raw values in.

---

## Part E: Check yourself

Answers are under each question.

1. Why is replacing `chol == 0` with NaN in `clean()` safe, while filling NaN with the median must wait until after the split?
   > The first is a fixed rule (nothing learned from the data). The second learns a statistic (the median), so learning it from test rows would leak information.
2. Why one-hot encode `cp` but not `ca`?
   > `cp` codes are names with no order. `ca` is a count of vessels, where 2 really is more than 1.
3. What does `handle_unknown="ignore"` protect against?
   > The app sending a category code never seen in training. The encoder outputs all zeros instead of crashing.
4. Why don't we add a "cholesterol was missing" flag?
   > It would mostly identify the Swiss hospital (100% missing cholesterol, 93% disease), so the model would learn the hospital, not the patient.
5. How many columns come out of `build_preprocessor()` for our 13 features, and why?
   > 22: 6 numeric + 13 one-hot (4 + 3 + 3 + 3) + 3 binary.
