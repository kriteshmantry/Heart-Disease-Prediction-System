"""Risk check: the 13-field form, the estimate, and (on request) how the model reached it."""
import json
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

from src.db import log_prediction
from src.ecg import REST_BPM, exercise_shape, rest_shape, strip_svg
from src.explain import explain, make_explainer
from src.suggestions import risk_band, suggestions

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, RED, BLUE = "#1a2238", "#5b6275", "#c41e3a", "#2463c9"
YES_NO = {0: "No", 1: "Yes"}

# The video's sample patient. Codes match the training data (docs/feature_dictionary.md).
SAMPLE = dict(age=50, sex=0, cp=0, trestbps=130, chol=250, fbs=0, restecg=0, thalach=150, exang=0, oldpeak=1.0,
              slope=0, ca=0, thal=1)

# Limits match the CHECK constraints on the predictions table (src/db.py).
GROUPS = {
    "Patient": {
        "age": dict(label="Age", unit="years", min=1, max=120, help="Heart disease risk rises with age."),
        "sex": dict(label="Sex", options={0: "Female", 1: "Male"},
                    help="The model is less certain for women: only 194 of the 918 patients it learned from were women."),
    },
    "Symptoms": {
        "cp": dict(label="Chest pain type",
                   options={0: "Typical angina", 1: "Atypical angina", 2: "Non-anginal pain", 3: "Asymptomatic"},
                   help="Typical angina is chest pain brought on by exertion and eased by rest. Asymptomatic means no "
                        "chest pain. In this data the asymptomatic group had the highest disease rate (79%), because "
                        "many were referred for testing for other reasons and had silent disease."),
        "exang": dict(label="Chest pain during exercise", options=YES_NO,
                      help="Did the patient get chest pain during the treadmill test? 84% of those who did had heart disease."),
    },
    "At rest": {
        "trestbps": dict(label="Resting blood pressure", unit="mm Hg", min=50, max=250,
                         help="The top blood pressure number at rest. Below 120 is normal; 140 or more is high."),
        "chol": dict(label="Cholesterol", unit="mg/dl", min=50, max=700,
                     help="Total cholesterol in the blood. Under 200 is desirable; 240 or more is high."),
        "fbs": dict(label="Fasting blood sugar above 120 mg/dl", options=YES_NO,
                    help="Blood sugar measured after not eating. Above 120 mg/dl can be a sign of diabetes."),
        "restecg": dict(label="Resting ECG",
                        options={0: "Normal", 1: "ST-T wave abnormality", 2: "Left ventricular hypertrophy"},
                        help="The heart's electrical trace at rest. Left ventricular hypertrophy means the main "
                             "pumping chamber has thickened, often from long-term high blood pressure."),
    },
    "Exercise test": {
        "thalach": dict(label="Maximum heart rate", unit="bpm", min=50, max=250,
                        help="The highest heart rate reached on the treadmill. A rough expected maximum is 220 minus age."),
        "oldpeak": dict(label="ST depression", unit="mm", min=-3.0, max=7.0, step=0.1, format="%.1f",
                        help="How far the ST segment of the ECG drops during exercise compared with rest. Bigger drops "
                             "are more worrying. A negative value means it rose."),
        "slope": dict(label="ST slope at peak exercise", options={0: "Upsloping", 1: "Flat", 2: "Downsloping"},
                      help="How the ST segment moves at peak exercise. Upsloping is usually normal; flat or "
                           "downsloping is more worrying."),
    },
    "Imaging": {
        "ca": dict(label="Major vessels narrowed", options={0: "0", 1: "1", 2: "2", 3: "3"},
                   help="How many of the 3 major heart arteries looked narrowed on an X-ray dye test (fluoroscopy)."),
        "thal": dict(label="Thallium stress test", options={1: "Normal", 2: "Fixed defect", 3: "Reversible defect"},
                     help="A scan of blood flow into the heart muscle. A fixed defect is usually scar from a past heart "
                          "attack; a reversible defect means blood flow drops only during exercise."),
    },
}
FIELDS = {name: f for group in GROUPS.values() for name, f in group.items()}


@st.cache_resource(show_spinner="Loading the model…")
def load_model():
    bundle = joblib.load(ROOT / "models" / "model.joblib")
    return bundle, make_explainer(bundle)


@st.cache_data
def reports():
    read = lambda name: json.loads((ROOT / "reports" / name).read_text())
    return read("metrics.json"), read("cv_results.json")


def estimate(patient: dict) -> dict:
    bundle, explainer = load_model()
    df = pd.DataFrame([patient])[bundle["features"]].astype(float)
    prob = float(bundle["pipeline"].predict_proba(df)[0, 1])
    base, contrib = explain(explainer, bundle["pipeline"], df)
    return {"patient": patient, "prob": prob, "band": risk_band(prob, bundle["threshold"], bundle["high_risk"]),
            "base": float(base), "contrib": contrib.reindex(contrib.abs().sort_values(ascending=False).index)}


def shown(field: str, value) -> str:
    """The answer as the user saw it: the option's words, or the number with its unit."""
    f = FIELDS[field]
    return f["options"][value] if "options" in f else f"{value:g} {f['unit']}"


def pct(x: float) -> str:
    return f"{x:.0%}"


def field_input(name: str, f: dict):
    label = f"{f['label']} ({f['unit']})" if "unit" in f else f["label"]
    if "options" not in f:
        st.number_input(label, min_value=f["min"], max_value=f["max"], step=f.get("step", 1), format=f.get("format"),
                        key=name, help=f["help"])
    elif all(len(v) <= 8 for v in f["options"].values()):
        st.radio(label, list(f["options"]), format_func=f["options"].get, horizontal=True, key=name, help=f["help"])
    else:
        st.selectbox(label, list(f["options"]), format_func=f["options"].get, key=name, help=f["help"])


def reset():
    st.session_state.update(SAMPLE)
    st.session_state.pop("result", None)


def monitor_html(prob: float, band: str, t: float, hi: float) -> str:
    return f"""
<div class="hdp-monitor hdp-{band.lower()}" role="group" aria-label="Estimated risk {pct(prob)}, {band} risk">
  <div class="hdp-label">Estimated risk</div>
  <div class="hdp-row"><span class="hdp-value">{pct(prob)}</span><span class="hdp-band">{band} risk</span></div>
  <div class="hdp-track" aria-hidden="true">
    <span class="hdp-zone low" style="width:{t * 100:.1f}%"></span>
    <span class="hdp-zone moderate" style="width:{(hi - t) * 100:.1f}%"></span>
    <span class="hdp-zone high"></span>
    <span class="hdp-marker" style="left:{prob * 100:.1f}%"></span>
  </div>
  <div class="hdp-ticks" aria-hidden="true">
    <span style="left:0">0%</span><span style="left:{t * 100:.1f}%">{pct(t)}</span>
    <span style="left:{hi * 100:.1f}%">{pct(hi)}</span><span style="left:100%">100%</span>
  </div>
  <p class="hdp-note">Low below {pct(t)}, moderate from {pct(t)} to {pct(hi)}, high from {pct(hi)}.</p>
</div>"""


def summary(r: dict) -> str:
    c, p = r["contrib"], r["patient"]
    named = lambda fs: ", ".join(f"{FIELDS[f]['label'].lower()} ({shown(f, p[f])})" for f in fs)
    up = [f for f in c.index if c[f] >= 0.005][:2]
    down = [f for f in c.index if c[f] <= -0.005][:2]
    lines = [f"An average patient in the training data scores **{pct(r['base'])}**. "
             f"This patient's answers bring the estimate to **{pct(r['prob'])}**."]
    if up:
        lines.append(f"Pushed it up most: {named(up)}.")
    if down:
        lines.append(f"Pulled it down most: {named(down)}.")
    return "  \n".join(lines)


def drivers_chart(r: dict, n: int = 6) -> alt.LayerChart:
    top = r["contrib"].head(n)
    d = pd.DataFrame({"Answer": [f"{FIELDS[f]['label']}: {shown(f, r['patient'][f])}" for f in top.index],
                      "Points": (top.to_numpy() * 100).round(1)})
    d["Effect"] = ["Raises risk" if v > 0 else "Lowers risk" for v in d["Points"]]
    d["Label"] = [f"{v:+.1f}".replace("-", "−") for v in d["Points"]]
    m = max(d["Points"].abs().max(), 1.0) * 1.35

    base = alt.Chart(d).encode(
        y=alt.Y("Answer:N", sort=None, title=None, axis=alt.Axis(labelLimit=240, labelOverlap=False)))
    bars = base.mark_bar(size=14, cornerRadiusEnd=4).encode(
        x=alt.X("Points:Q", title="Change in estimated risk (percentage points)", scale=alt.Scale(domain=[-m, m])),
        color=alt.Color("Effect:N", scale=alt.Scale(domain=["Raises risk", "Lowers risk"], range=[RED, BLUE]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=[alt.Tooltip("Answer:N"), alt.Tooltip("Label:N", title="Points"), alt.Tooltip("Effect:N")],
    )
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=MUTED).encode(x="x:Q")
    right = base.transform_filter("datum.Points > 0").mark_text(align="left", dx=5, color=INK).encode(x="Points:Q", text="Label:N")
    left = base.transform_filter("datum.Points <= 0").mark_text(align="right", dx=-5, color=INK).encode(x="Points:Q", text="Label:N")
    return (bars + zero + right + left).properties(height=alt.Step(36))


def technical(r: dict, bundle: dict):
    metrics, cv = reports()
    pipe, p, c = bundle["pipeline"], r["patient"], r["contrib"]
    forest = pipe.named_steps["model"]
    t, hi = bundle["threshold"], bundle["high_risk"]

    st.markdown(f"**The model.** A random forest of {forest.n_estimators} decision trees, each at most "
                f"{forest.max_depth} questions deep, trained on {cv['train_size']} patients. Each tree makes its own "
                f"estimate and the model reports their average. Model version {bundle['model_version']}.")

    st.markdown(f"**1. Your answers become model input.** Numbers are standardised (0 is the training average, 1 is "
                f"one standard deviation above it). Each category becomes its own yes/no column, so the 13 answers "
                f"become {forest.n_features_in_} columns.")
    df = pd.DataFrame([p])[bundle["features"]].astype(float)
    names = [n.split("__", 1)[1].removesuffix(".0") for n in pipe[:-1].get_feature_names_out()]
    st.dataframe(pd.DataFrame(pipe[:-1].transform(df), columns=names).round(2), hide_index=True)

    st.markdown(f"**2. The trees combine.** Averaged across all {forest.n_estimators} trees, the estimate is "
                f"**{r['prob']:.1%}**.")

    st.markdown(f"**3. SHAP splits the estimate.** SHAP compares this patient with 100 reference patients from the "
                f"training data. Starting from their average ({r['base']:.1%}), it credits each answer with its share "
                f"of the difference, so the effects add up to the estimate.")
    st.dataframe(pd.DataFrame({
        "Measurement": [FIELDS[f]["label"] for f in c.index],
        "Answer": [shown(f, p[f]) for f in c.index],
        "Code sent": [str(p[f]) for f in c.index],
        "Effect (points)": c.to_numpy() * 100,
        "Running total (%)": (r["base"] + c.cumsum().to_numpy()) * 100,
    }), hide_index=True, column_config={
        "Effect (points)": st.column_config.NumberColumn(format="%+.1f"),
        "Running total (%)": st.column_config.NumberColumn(format="%.1f"),
    })
    st.caption(f"{r['base']:.1%} average patient {c.sum() * 100:+.1f} points from the answers = {r['prob']:.1%}")

    st.markdown(f"**4. The risk band.** Below {t:.1%} counts as low. That cut-off was chosen during training so the "
                f"model flags at least {metrics['target_recall']:.0%} of patients with heart disease; the usual 50% "
                f"would miss more of them. From {pct(hi)} counts as high.")


def ecg_section(p: dict):
    st.subheader("The ECG values, illustrated")
    st.caption("Drawn to scale on ECG paper from the values entered. Each small square is 0.04 seconds wide and "
               "0.1 mV tall; the step at the start of each strip is the standard 1 mV size marker. This shows what "
               "the values mean. It is not this patient's real ECG.")
    rest = {0: "a normal trace",
            1: "an ST-T wave abnormality, so the ST segment sits slightly low and the T wave is upside down",
            2: "left ventricular hypertrophy, so the spikes are extra tall from a thickened heart wall"}[p["restecg"]]
    st.image(strip_svg(REST_BPM, **rest_shape(p["restecg"])), width="stretch", alt="Illustrated resting ECG strip",
             caption=f"At rest: {rest}. Drawn at {REST_BPM} bpm, because the data has no resting heart rate.")
    d = p["oldpeak"]
    level = "on the baseline" if d == 0 else f"{abs(d):.1f} mm {'below' if d > 0 else 'above'} the dashed baseline"
    st.image(strip_svg(p["thalach"], highlight_st=True, **exercise_shape(d, p["slope"], p["restecg"])),
             width="stretch", alt="Illustrated ECG strip at peak exercise",
             caption=f"At peak exercise: {p['thalach']} bpm. The ST segment (red) is {level} and "
                     f"{FIELDS['slope']['options'][p['slope']].lower()}.")


def show_result(r: dict):
    bundle, _ = load_model()
    st.html(monitor_html(r["prob"], r["band"], bundle["threshold"], bundle["high_risk"]))
    st.markdown(summary(r))

    st.subheader("What moved this estimate")
    st.caption(f"How far each answer pushed the estimate up or down from the average patient ({pct(r['base'])}). "
               "The six biggest are shown.")
    st.altair_chart(drivers_chart(r), width="stretch")
    st.caption("This shows what influenced the model, not medical causes.")

    ecg_section(r["patient"])

    st.subheader("Suggestions")
    st.markdown("\n".join(f"- {s}" for s in suggestions(r["patient"])))
    if r["patient"]["sex"] == 0:
        st.caption("The model is less certain for women: only 194 of the 918 patients it learned from were women.")

    with st.expander("How the model reached this number", icon=":material/science:"):
        technical(r, bundle)
    st.page_link("app_pages/how_it_works.py", label="See how the model was built and tested", icon=":material/menu_book:")


# ---- Page ----
start = st.session_state.get("result", {}).get("patient", SAMPLE)
for k in SAMPLE:   # widget values are dropped when you leave the page, so restore the last patient
    st.session_state.setdefault(k, start[k])

st.html("""
<header class="hdp-hero">
  <h1>Heart disease risk check</h1>
  <p>Enter a patient's 13 routine test results to see their estimated risk of heart disease, which results moved
  it most, and simple wellness suggestions.</p>
  <div class="hdp-trace" aria-hidden="true"></div>
</header>""")

form_col, result_col = st.columns([5, 4], gap="large")

with form_col:
    with st.form("patient"):
        for title, fields in GROUPS.items():
            st.markdown(f"#### {title}")
            cols = st.columns(2)
            for i, (name, f) in enumerate(fields.items()):
                with cols[i % 2]:
                    field_input(name, f)
        st.caption("The values filled in are a sample patient. The question mark next to each field explains what it means.")
        with st.container(horizontal=True):
            submitted = st.form_submit_button("Estimate risk", type="primary", icon=":material/monitor_heart:")
            st.form_submit_button("Reset to sample patient", type="tertiary", on_click=reset)
    if submitted:
        st.session_state.result = estimate({k: st.session_state[k] for k in SAMPLE})
        r = st.session_state.result
        st.success(f"Estimate ready: {pct(r['prob'])}, {r['band'].lower()} risk.", icon=":material/check_circle:")

with result_col:
    if "result" in st.session_state:
        show_result(st.session_state.result)
    else:
        with st.container(border=True):
            st.markdown("**No estimate yet**")
            st.markdown("Fill in the patient's results and select **Estimate risk**. You can start from the sample "
                        "patient that is already filled in.")

if submitted:   # after the result is on screen, so a slow or stopped database never holds it up
    r = st.session_state.result
    try:
        log_prediction(r["patient"], r["prob"], r["band"], load_model()[0])
    except Exception:
        st.toast("This estimate couldn't be saved to the database. The result is still valid.", icon=":material/warning:")
