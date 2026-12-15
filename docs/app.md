# The Streamlit App

The app is a three-page Streamlit interface over the trained model.

- **Risk check:** a clinician-style form for the 13 measurements. It gives the risk estimate, explains what drove it, and shows wellness suggestions.
- **History:** every saved estimate, from this app and the website, newest first.
- **How it works:** the project's technical side for anyone who wants it. It covers the build steps, the model comparison, the test results, what the model relies on, the data, and the limits.

It follows the plan in [app_blueprint.md](app_blueprint.md) and reuses the same helpers as the website's API. The app, the API and the tests therefore all compute a prediction the same way.

```powershell
streamlit run app.py      # from the project root, then open http://localhost:8501
```

---

## Files

| File | What it does |
|---|---|
| `app.py` | Entry point. Sets up the page, loads the stylesheet, adds the top navigation, and shows the disclaimer and credit on every page. |
| `app_pages/check.py` | The risk check page: the form, the result, and the optional technical breakdown. |
| `app_pages/history.py` | The history page: saved estimates from the `predictions` table. |
| `app_pages/fields.py` | The 13 form fields (labels, units, limits, options, help text), shared by the risk check and history pages. |
| `app_pages/how_it_works.py` | The technical page. Every number on it is read from `reports/metrics.json` and `reports/cv_results.json`. |
| `src/ecg.py` | Draws the illustrative ECG strips as SVG and writes their captions (`strips()`). The website's API uses the same function. |
| `app_pages/style.css` | The few styles the theme can't set: condensed headings, the ECG-paper header, and the risk monitor. |
| `.streamlit/config.toml` | The theme: colours, font, borders and corner radius. |
| `tests/test_app.py` | Runs the app headlessly with Streamlit's `AppTest`. |

---

## Design: a medical look

The app uses the same visual identity as the website, so the two read as one product.

- **ECG paper.** The page background is the pale pink of ECG paper. The header has the paper's 1 mm and 5 mm grid, with a heartbeat trace (P wave, QRS spike, T wave) running along the bottom.
- **Cardiac red and clinical blue.** Red (`#c41e3a`) is used for actions and for anything that raises risk. Blue (`#2463c9`) is used for anything that lowers risk.
- **Risk bands.** Each band has its own colour: green for low, amber for moderate and red for high. Each badge also says the band in words, so the meaning never depends on colour alone.
- **A bedside-monitor readout.** The estimate is shown as one large number with its band, above a scale. The scale marks the 44% and 60% cut-offs and where this patient falls.
- **One typeface.** The app uses Archivo, loaded from Google Fonts, with condensed headings.

The theme is set in `.streamlit/config.toml`. The extra styles live in one small CSS file.

The ECG trace is drawn with CSS rather than inline SVG, because `st.html` removes SVG elements when it cleans up HTML.

---

## The ECG, illustrated

Each result includes two ECG strips drawn from the values entered. They show what the ECG-related fields look like on a real trace. They are drawings, not the patient's ECG, and the caption says so.

**They are drawn to the real ECG scale,** so they can be read the way a clinician reads paper:
- The paper runs at **25 mm per second**. One small square is 0.04 s wide and one large square is 0.2 s wide.
- The gain is **10 mm per millivolt**. One small square is 0.1 mV tall.
- Each strip starts with the standard **1 mV calibration pulse**: a step 10 mm tall and 5 mm wide.
- Each strip is 4 seconds long.

**The rest strip** uses *Resting ECG* (`restecg`):

| Code | What's drawn |
|---|---|
| 0 Normal | A normal P wave, QRS spike and T wave |
| 1 ST-T wave abnormality | The ST segment sits 0.5 mm low and the T wave is upside down |
| 2 Left ventricular hypertrophy | Extra-tall R spikes and deep S waves from a thickened heart wall |

The data has no resting heart rate, so this strip is drawn at 75 bpm, and the caption says so.

**The peak-exercise strip** uses the exercise-test fields:
- **Maximum heart rate (`thalach`)** sets the beat spacing: 1500 ÷ bpm millimetres between beats. At fast rates everything except the QRS shortens, as on a real ECG.
- **ST depression (`oldpeak`)** sets how far the ST segment sits below the dashed baseline, 80 ms after the QRS. A negative value is drawn above the baseline.
- **ST slope (`slope`)** sets the segment's shape:
  - upsloping starts lower and rises
  - flat stays level
  - downsloping starts higher and falls
- The ST segment is drawn in red, so the eye goes straight to what these fields measure.

`tests/test_ecg.py` checks the drawing's accuracy:
- beat spacing matches the heart rate
- the ST segment ends at exactly the ST depression and slopes the right way
- each beat returns to the baseline

---

## Making it easy to use

- **Grouped like a patient chart.** The 13 fields are grouped as Patient, Symptoms, At rest, Exercise test and Imaging. They are not in dataset column order.
- **Plain-language labels.** Labels use everyday words, with units, such as "Resting blood pressure (mm Hg)". Codes like `trestbps` never appear in the form.
- **An explanation for every field.** The question mark next to a field explains it from [feature_dictionary.md](feature_dictionary.md). One example: in this data, having no chest pain ("asymptomatic") went with the *highest* disease rate.
- **Input controls that fit the field.**
  - Short choices are radio buttons, so all options are visible in one tap.
  - Long choices are dropdowns.
  - Numbers have fixed limits, so values the database would reject can't be entered.
- **Starts filled in.** The form begins with the video's sample patient, and "Reset to sample patient" brings it back.
- **The result sits beside the form** on wide screens. A confirmation line under the button ("Estimate ready: 4%, low risk") tells phone users the result is below.
- **A result in sentences first.** Before any chart, the result is spelled out, for example: "An average patient scores 55%. This patient's answers bring the estimate to 4%…"
- **Entries are kept between pages.** If you leave the risk check page and come back, the form shows the last patient you checked again.
- **A database outage doesn't block the result.** The prediction is saved after the result is on screen. If saving fails, a short notice says so and the result stays.

---

## The technical details: shown only when asked

Technical content sits behind one click, so curious users can find it and casual users aren't buried in it.

**On the result: the "How the model reached this number" panel.** It walks through the estimate in four steps:

1. **Your answers become model input.** It shows the actual 22-column row the model receives. Numbers are standardised, and each category becomes its own yes/no (one-hot) column.
2. **Distance becomes a probability.** The model is an SVM: a curved boundary between patients with and without heart disease, fixed by its support vectors. The patient's distance from that boundary is turned into a probability by Platt scaling, a small logistic curve fitted during training.
3. **SHAP splits the estimate.** A table lists every one of the 13 answers with:
   - the code sent to the model
   - its effect in percentage points
   - a running total from the average patient (about 55%) to this patient's estimate

   The effects add up to the estimate. They come from Permutation SHAP, which tries the answers in many orders; it works for any model and takes about a second.
4. **The risk band.** It explains why the cut-off is 43.7% rather than 50%: the cut-off is tuned so the model flags at least 90% of patients with heart disease.

**The "How it works" page.** It starts with the seven build steps as a numbered list, plus a note on why the hospital is left out. Five tabs follow:

| Tab | Contents |
|---|---|
| Models compared | Cross-validation scores for all four models, what recall, precision, F2 and ROC-AUC mean, and the chosen settings |
| Test results | Patients caught, missed and false alarms, the cut-off trade-off, the confusion matrices, the ROC and precision-recall curves, and results by sex |
| What the model relies on | What SHAP is, plus the SHAP importance chart |
| The data | Where the data came from, plus the EDA figures |
| Limits | What the model can't be trusted for |

---

## The History page

It lists every estimate saved to the `predictions` table, from this app and the website alike, newest first.

- **Totals at the top:** how many estimates there are, and how many fall in each risk band.
- **A band filter:** Low, Moderate and High buttons, so you can show only high-risk estimates, for example.
- **A readable table:**
  - the time, in local time
  - the estimated risk as a bar
  - the band
  - every answer in words with its unit ("Non-anginal pain", "130 mm Hg"), never as a code
  - the model version
- **Download as CSV:** saves the rows shown, with the answers as the model's codes, ready for analysis.
- **Clear empty and error states:**
  - with nothing saved yet, it links to the risk check
  - with the database down, it says how to start it (`docker start hdp-postgres`) instead of failing

It shows the newest 1,000 estimates. That is plenty for a demo; paging would be the upgrade if the table grows.

**Privacy:** the table holds no names, only the 13 measurements and the result. Anyone who can open the app can see this page. That is fine locally, but a public deployment would need a login on this page, or should leave the page out.

---

## How a prediction flows

```
form (13 answers)
  └─► estimate():  DataFrame in bundle["features"] order
        ├─► pipeline.predict_proba   → probability
        ├─► risk_band()              → Low / Moderate / High   (cut-offs read from the bundle)
        └─► explain()                → SHAP contribution per field, sorted by size
  └─► shown on screen
  └─► log_prediction()  → PostgreSQL `predictions`   (after the result; failure only shows a notice)
```

- The model and the SHAP explainer load once per server, through `st.cache_resource`.
- The last result is kept in `st.session_state`, so it survives switching pages.

---

## Tests

`tests/test_app.py` runs the real app with Streamlit's `AppTest`. The database is replaced by a stub, so the tests don't need Postgres.

- The sample patient gets about 4%, Low. The SHAP effects add up to the estimate, the row is handed to the database, and the technical panel exists.
- With the database failing, the result still appears and the "couldn't be saved" notice shows.
- The "How it works" page loads without errors.
- History, using a throwaway SQLite database:
  - two saved estimates show newest first, with the right totals and answers in words
  - an empty database shows the "No estimates saved yet" message
  - an unreachable database shows the warning instead of an error

```powershell
pytest tests/test_app.py -q
```
