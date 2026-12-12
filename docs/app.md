# The Streamlit App

The app is a two-page Streamlit interface over the trained model.

- **Risk check:** a clinician-style form for the 13 measurements. It gives the risk estimate, explains what drove it, and shows wellness suggestions.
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
| `app_pages/how_it_works.py` | The technical page. Every number on it is read from `reports/metrics.json` and `reports/cv_results.json`. |
| `app_pages/style.css` | The few styles the theme can't set: condensed headings, the ECG-paper header, and the risk monitor. |
| `.streamlit/config.toml` | The theme: colours, font, borders and corner radius. |
| `tests/test_app.py` | Runs the app headlessly with Streamlit's `AppTest`. |

---

## Design: a medical look

The app uses the same visual identity as the website, so the two read as one product.

- **ECG paper.** The page background is the pale pink of ECG paper. The header has the paper's 1 mm and 5 mm grid, with a heartbeat trace (P wave, QRS spike, T wave) running along the bottom.
- **Cardiac red and clinical blue.** Red (`#c41e3a`) is used for actions and for anything that raises risk. Blue (`#2463c9`) is used for anything that lowers risk.
- **Risk bands.** Each band has its own colour: green for low, amber for moderate and red for high. Each badge also says the band in words, so the meaning never depends on colour alone.
- **A bedside-monitor readout.** The estimate is shown as one large number with its band, above a scale. The scale marks the 45% and 60% cut-offs and where this patient falls.
- **One typeface.** The app uses Archivo, loaded from Google Fonts, with condensed headings.

The theme is set in `.streamlit/config.toml`. The extra styles live in one small CSS file.

The ECG trace is drawn with CSS rather than inline SVG, because `st.html` removes SVG elements when it cleans up HTML.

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
- **The result sits beside the form** on wide screens. A confirmation line under the button ("Estimate ready: 22%, low risk") tells phone users the result is below.
- **A result in sentences first.** Before any chart, the result is spelled out, for example: "An average patient scores 55%. This patient's answers bring the estimate to 22%. Pushed it up most: cholesterol (250 mg/dl)…"
- **Entries are kept between pages.** If you leave the risk check page and come back, the form shows the last patient you checked again.
- **A database outage doesn't block the result.** The prediction is saved after the result is on screen. If saving fails, a short notice says so and the result stays.

---

## The technical details: shown only when asked

Technical content sits behind one click, so curious users can find it and casual users aren't buried in it.

**On the result: the "How the model reached this number" panel.** It walks through the estimate in four steps:

1. **Your answers become model input.** It shows the actual 22-column row the model receives. Numbers are standardised, and each category becomes its own yes/no (one-hot) column.
2. **The trees combine.** The model is a random forest of 300 trees, each at most 8 levels deep. Their averaged estimate is the probability.
3. **SHAP splits the estimate.** A table lists every one of the 13 answers with:
   - the code sent to the model
   - its effect in percentage points
   - a running total from the average patient (about 55%) to this patient's estimate

   The effects add up to the estimate.
4. **The risk band.** It explains why the cut-off is 44.8% rather than 50%: the cut-off is tuned so the model flags at least 90% of patients with heart disease.

**The "How it works" page.** It starts with the seven build steps as a numbered list, plus a note on why the hospital is left out. Five tabs follow:

| Tab | Contents |
|---|---|
| Models compared | Cross-validation scores for all three models, what recall, precision, F2 and ROC-AUC mean, and the chosen settings |
| Test results | Patients caught, missed and false alarms, the cut-off trade-off, the confusion matrices, the ROC and precision-recall curves, and results by sex |
| What the model relies on | What SHAP is, plus the SHAP importance chart |
| The data | Where the data came from, plus the EDA figures |
| Limits | What the model can't be trusted for |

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

- The sample patient gets about 22%, Low. The SHAP effects add up to the estimate, the row is handed to the database, and the technical panel exists.
- With the database failing, the result still appears and the "couldn't be saved" notice shows.
- The "How it works" page loads without errors.

```powershell
pytest tests/test_app.py -q
```
