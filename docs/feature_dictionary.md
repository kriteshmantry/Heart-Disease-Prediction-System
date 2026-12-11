# Feature Dictionary: What Each Column Means

The 13 input features the model uses, their medical meaning, and how each is typed for the model. Companion to [cleaning_preprocessing_cheatsheet.md](cleaning_preprocessing_cheatsheet.md).

## Numeric features (measurements on a scale)

| Column | Full name | What it literally means | Units / range in our data |
|---|---|---|---|
| `age` | Age | The patient's age. Heart disease risk rises with age. | Years, 28–77 |
| `trestbps` | **Rest**ing **B**lood **P**ressure **S**ystolic | The top blood pressure number, measured when the patient was admitted. Systolic is the pressure while the heart is pumping. Normal is below 120; 140+ counts as high. | mm Hg (millimetres of mercury), ~80–200 |
| `chol` | Serum cholesterol | Total cholesterol in the blood. Cholesterol is a fatty substance, and too much can clog arteries. Under 200 is desirable; 240+ is high. | mg/dl (milligrams per decilitre), ~85–603 |
| `thalach` | **Thal**lium test **ach**ieved max heart rate | The highest heart rate reached during an exercise stress test, where the patient walks or runs on a treadmill while monitored. A healthy heart can push higher; a diseased heart often can't. A rough expected maximum is 220 − age. | Beats per minute, 60–202 |
| `oldpeak` | ST depression ("old peak") | On an ECG (the heart's electrical trace), the "ST segment" is a short flat stretch after each heartbeat spike. If exercise makes it **drop** below its resting level, the heart muscle may not be getting enough blood. Bigger numbers are more worrying. | Millimetres on the ECG strip, −2.6 to 6.2 (a negative value means it went up instead) |
| `ca` | Number of major vessels coloured by fluoroscopy | In an X-ray test, dye is injected and doctors count how many of the 3 major heart arteries show up as narrowed or blocked. More blocked vessels means more disease. | Count, 0–3. It's a count, so we treat it as a number, not a category. |

**How they're prepared:** missing values are filled with the median, then scaled (standardized).

## Categorical features (labels with no natural order, so they're one-hot encoded)

| Column | Full name | Codes and their meaning |
|---|---|---|
| `cp` | **C**hest **P**ain type | **0 = typical angina:** classic heart-related chest pain, triggered by exertion and relieved by rest.<br>**1 = atypical angina:** chest pain that only partly fits the heart pattern.<br>**2 = non-anginal pain:** chest pain probably not from the heart (e.g. muscle or stomach).<br>**3 = asymptomatic:** no chest pain. Counter-intuitively, this group has the **highest** disease rate (79%), because in this study these were people referred for testing for other reasons, and "silent" heart disease is common. |
| `restecg` | **Rest**ing **ECG** result | The heart's electrical trace taken at rest.<br>**0 = normal.**<br>**1 = ST-T wave abnormality:** irregular patterns that can signal poor blood flow.<br>**2 = left ventricular hypertrophy:** the heart's main pumping chamber has thickened, often from long-term high blood pressure. |
| `slope` | Slope of the peak-exercise ST segment | How that ST segment behaves at peak exercise.<br>**0 = upsloping:** usually normal (38% disease).<br>**1 = flat:** worrying (77%).<br>**2 = downsloping:** most worrying (78%). |
| `thal` | Thallium stress test result | A scan with a radioactive tracer (thallium) that shows blood flow into the heart muscle.<br>**1 = normal:** good blood flow everywhere.<br>**2 = fixed defect:** an area gets no blood at rest *or* during exercise, usually scar tissue from a past heart attack.<br>**3 = reversable defect:** blood flow is fine at rest but drops during exercise, a sign of a narrowed artery (80% disease rate). |

These are categories, not numbers, because the codes are just labels. For example, "3 = asymptomatic" isn't three times "1 = atypical angina". One-hot encoding gives each label its own 0/1 column, so the model can't assume a fake order.

**How they're prepared:** missing values are filled with the most common value, then one-hot encoded.

## Binary features (yes/no, stored as 1/0)

| Column | Full name | Meaning |
|---|---|---|
| `sex` | Sex | **1 = male, 0 = female.** Men had a 63% disease rate in this data and women 26%. |
| `fbs` | **F**asting **B**lood **S**ugar > 120 mg/dl | Blood sugar measured after not eating. **1 = above 120** (a sign of diabetes or pre-diabetes, which damages blood vessels), **0 = 120 or below.** |
| `exang` | **Ex**ercise-induced **ang**ina | **1 = the patient got chest pain during the exercise test**, 0 = didn't. One of the strongest signals: 84% of these patients had disease. |

**How they're prepared:** missing values are filled with the most common value. They're already 0/1, so nothing else is needed.

## Columns that are *not* inputs

| Column | Meaning | Why it's excluded |
|---|---|---|
| `num` | The diagnosis from an angiogram: 0 = no disease, 1–4 = how many vessels are >50% narrowed | This is the **answer**. We turn it into `target` (0/1), the thing being predicted. |
| `target` | 1 = heart disease, 0 = none | The label the model learns to predict |
| `id` | Row number | Carries no medical meaning |
| `dataset` | The hospital (Cleveland, Hungary, Switzerland, VA Long Beach) | It describes where the data was collected, not the patient. Disease rates range from 36% to 93% by hospital, so including it would teach the model the hospital. We keep it only for the cross-hospital test. |

## How it fits together

Many of these columns come from the same two tests:
- **Exercise stress test:** `thalach` (how high the heart rate went), `exang` (pain during it), `oldpeak` and `slope` (what the ECG did).
- **Imaging:** `thal` (blood-flow scan) and `ca` (X-ray dye test).

That's why the exercise and imaging columns predict much better than cholesterol or blood pressure: they directly measure how the heart copes under strain.

*Disease rates quoted here come from this dataset's EDA (`notebooks/01_eda.ipynb`), not from general medical statistics.*
