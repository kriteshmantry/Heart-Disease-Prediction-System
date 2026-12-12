"use client";

import Image from "next/image";
import { useRef, useState } from "react";

type Contribution = { field: string; label: string; value: number };
type Strip = { title: string; svg: string; caption: string };
type Result = {
  probability: number;
  risk_band: "Low" | "Moderate" | "High";
  threshold: number;
  high_risk: number;
  base_value: number;
  contributions: Contribution[];
  suggestions: string[];
  ecg: Strip[];
};

type Option = [value: number, label: string];
type Field =
  | { name: string; label: string; kind: "number"; min: number; max: number; step?: number; unit?: string; hint?: string }
  | { name: string; label: string; kind: "choice"; options: Option[]; hint?: string };

const YES_NO: Option[] = [[0, "No"], [1, "Yes"]];

// The video's defaults. Codes match the model's training data (see docs/feature_dictionary.md).
const DEFAULTS: Record<string, string> = {
  age: "50", sex: "0", cp: "0", trestbps: "130", chol: "250", fbs: "0", restecg: "0",
  thalach: "150", exang: "0", oldpeak: "1.0", slope: "0", ca: "0", thal: "1",
};

const GROUPS: { title: string; fields: Field[] }[] = [
  {
    title: "Patient",
    fields: [
      { name: "age", label: "Age", kind: "number", min: 1, max: 120, unit: "years" },
      { name: "sex", label: "Sex", kind: "choice", options: [[0, "Female"], [1, "Male"]] },
    ],
  },
  {
    title: "Symptoms",
    fields: [
      {
        name: "cp", label: "Chest pain type", kind: "choice",
        options: [[0, "Typical angina"], [1, "Atypical angina"], [2, "Non-anginal pain"], [3, "Asymptomatic"]],
        hint: "In this data, patients with no chest pain symptoms (asymptomatic) had the highest disease rate.",
      },
      { name: "exang", label: "Chest pain during exercise", kind: "choice", options: YES_NO },
    ],
  },
  {
    title: "At rest",
    fields: [
      { name: "trestbps", label: "Blood pressure", kind: "number", min: 50, max: 250, unit: "mm Hg" },
      { name: "chol", label: "Cholesterol", kind: "number", min: 50, max: 700, unit: "mg/dl" },
      { name: "fbs", label: "Fasting blood sugar above 120 mg/dl", kind: "choice", options: YES_NO },
      {
        name: "restecg", label: "Resting ECG", kind: "choice",
        options: [[0, "Normal"], [1, "ST-T wave abnormality"], [2, "Left ventricular hypertrophy"]],
      },
    ],
  },
  {
    title: "Exercise test",
    fields: [
      { name: "thalach", label: "Max heart rate", kind: "number", min: 50, max: 250, unit: "bpm" },
      { name: "oldpeak", label: "ST depression", kind: "number", min: -3, max: 7, step: 0.1, unit: "mm",
        hint: "How far the ST segment drops during exercise compared with rest." },
      { name: "slope", label: "ST slope at peak exercise", kind: "choice",
        options: [[0, "Upsloping"], [1, "Flat"], [2, "Downsloping"]] },
    ],
  },
  {
    title: "Imaging",
    fields: [
      { name: "ca", label: "Major vessels seen on fluoroscopy", kind: "choice", options: [[0, "0"], [1, "1"], [2, "2"], [3, "3"]] },
      { name: "thal", label: "Thallium stress test", kind: "choice",
        options: [[1, "Normal"], [2, "Fixed defect"], [3, "Reversible defect"]] },
    ],
  },
];

const pct = (x: number) => `${Math.round(x * 100)}%`;
const pts = (x: number) => `${x > 0 ? "+" : x < 0 ? "−" : ""}${Math.abs(x * 100).toFixed(1)} pts`;

export default function Predictor() {
  const [values, setValues] = useState(DEFAULTS);
  const [result, setResult] = useState<Result | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const readoutRef = useRef<HTMLElement>(null);

  const set = (name: string, v: string) => setValues((s) => ({ ...s, [name]: v }));

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const body = Object.fromEntries(Object.entries(values).map(([k, v]) => [k, Number(v)]));
      const r = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (r.status === 422) {
        const detail = (await r.json()).detail?.[0];
        throw new Error(`Check the ${detail?.loc?.at(-1) ?? "entered"} value: ${detail?.msg ?? "it is out of range"}.`);
      }
      if (!r.ok) throw new Error("The prediction service isn't reachable right now. Try again in a minute.");
      setResult(await r.json());
      // On narrow screens the result sits below the form: bring it into view.
      const top = readoutRef.current?.getBoundingClientRect().top ?? 0;
      if (top > window.innerHeight * 0.6) {
        const smooth = !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
        readoutRef.current?.scrollIntoView({ behavior: smooth ? "smooth" : "auto", block: "start" });
      }
    } catch (err) {
      setError(err instanceof TypeError ? "The prediction service isn't reachable right now. Try again in a minute."
        : (err as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="predictor">
      <form className="chart" onSubmit={submit}>
        {GROUPS.map((g) => (
          <fieldset key={g.title} className="group">
            <legend>{g.title}</legend>
            {g.fields.map((f) => (
              <div key={f.name} className="field">
                {f.kind === "number" ? (
                  <label>
                    <span className="field-label">{f.label}</span>
                    <span className="number">
                      <input type="number" name={f.name} required min={f.min} max={f.max} step={f.step ?? 1}
                        value={values[f.name]} onChange={(e) => set(f.name, e.target.value)}
                        aria-describedby={f.hint ? `${f.name}-hint` : undefined} />
                      {f.unit && <span className="unit">{f.unit}</span>}
                    </span>
                  </label>
                ) : f.options.length <= 4 && f.options.every(([, l]) => l.length < 14) ? (
                  <div role="radiogroup" aria-labelledby={`${f.name}-label`}>
                    <span id={`${f.name}-label`} className="field-label">{f.label}</span>
                    <span className="segmented">
                      {f.options.map(([v, l]) => (
                        <label key={v}>
                          <input type="radio" name={f.name} value={v} checked={values[f.name] === String(v)}
                            onChange={() => set(f.name, String(v))} />
                          <span>{l}</span>
                        </label>
                      ))}
                    </span>
                  </div>
                ) : (
                  <label>
                    <span className="field-label">{f.label}</span>
                    <select name={f.name} value={values[f.name]} onChange={(e) => set(f.name, e.target.value)}
                      aria-describedby={f.hint ? `${f.name}-hint` : undefined}>
                      {f.options.map(([v, l]) => <option key={v} value={v}>{l}</option>)}
                    </select>
                  </label>
                )}
                {f.hint && <p id={`${f.name}-hint`} className="hint">{f.hint}</p>}
              </div>
            ))}
          </fieldset>
        ))}
        <div className="actions">
          <button type="submit" disabled={busy}>{busy ? "Estimating…" : "Estimate risk"}</button>
          <button type="button" className="quiet" onClick={() => { setValues(DEFAULTS); setResult(null); setError(null); }}>
            Reset values
          </button>
        </div>
      </form>

      <section ref={readoutRef} className="readout" aria-live="polite" aria-label="Result">
        {error && <p className="error" role="alert">{error}</p>}
        {!result && !error && (
          <div className="empty">
            <p className="empty-title">No estimate yet</p>
            <p>Fill in the chart and select <strong>Estimate risk</strong>. The defaults are a sample patient you can start from.</p>
          </div>
        )}
        {result && <ResultView r={result} />}
      </section>
    </div>
  );
}

function ResultView({ r }: { r: Result }) {
  const top = r.contributions.slice(0, 6);
  const max = Math.max(...top.map((c) => Math.abs(c.value)), 0.01);
  return (
    <>
      <div className={`monitor band-${r.risk_band.toLowerCase()}`}>
        <span className="monitor-label">Estimated risk</span>
        <span className="monitor-value">{pct(r.probability)}</span>
        <span className="band">{r.risk_band} risk</span>
      </div>

      <div className="scale" aria-hidden="true">
        <div className="scale-track">
          <span className="zone low" style={{ width: pct(r.threshold) }} />
          <span className="zone moderate" style={{ width: pct(r.high_risk - r.threshold) }} />
          <span className="zone high" />
          <span className="marker" style={{ left: pct(r.probability) }} />
        </div>
        <div className="scale-ticks">
          <span style={{ left: "0%" }}>0</span>
          <span style={{ left: pct(r.threshold) }}>{pct(r.threshold)}</span>
          <span style={{ left: pct(r.high_risk) }}>{pct(r.high_risk)}</span>
          <span style={{ left: "100%" }}>100%</span>
        </div>
      </div>
      <p className="scale-note">
        Low below {pct(r.threshold)}, moderate from {pct(r.threshold)} to {pct(r.high_risk)}, high from {pct(r.high_risk)}.
      </p>

      <h3>What moved this estimate</h3>
      <p className="small">
        Starting from an average patient at {pct(r.base_value)}, each answer pushed the estimate up or down by this many
        percentage points.
      </p>
      <ul className="drivers">
        {top.map((c) => (
          <li key={c.field}>
            <span className="driver-label">{c.label}</span>
            <span className="driver-bar">
              <span className={c.value >= 0 ? "up" : "down"}
                style={{ width: `${(Math.abs(c.value) / max) * 50}%` }} />
            </span>
            <span className="driver-value">{pts(c.value)}</span>
          </li>
        ))}
      </ul>
      <p className="small">This shows what influenced the model, not medical causes.</p>

      <h3>The ECG values, illustrated</h3>
      <p className="small">
        Drawn to scale on ECG paper from the values entered. Each small square is 0.04 seconds wide and 0.1 mV tall;
        the step at the start of each strip is the standard 1 mV size marker. This shows what the values mean. It is
        not this patient&apos;s real ECG.
      </p>
      {r.ecg.map((s) => (
        <figure key={s.title} className="strip">
          {/* Drawn by the API (src/ecg.py) from the inputs; shown as an image, so the SVG can't run scripts. */}
          <Image src={`data:image/svg+xml;utf8,${encodeURIComponent(s.svg)}`} alt={`Illustrated ECG strip, ${s.title.toLowerCase()}`}
            width={600} height={180} unoptimized />
          <figcaption>{s.caption}</figcaption>
        </figure>
      ))}

      <h3>Suggestions</h3>
      <ul className="tips">
        {r.suggestions.map((s) => <li key={s}>{s}</li>)}
      </ul>
    </>
  );
}
