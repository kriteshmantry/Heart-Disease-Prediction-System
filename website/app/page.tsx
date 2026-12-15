import Image from "next/image";
import cv from "@/data/cv_results.json";
import metrics from "@/data/metrics.json";
import Predictor from "./Predictor";

const REPO = "https://github.com/kriteshmantry/Heart-Disease-Prediction-System";

// One heartbeat (P wave, QRS spike, T wave) repeated across the width: the hero's only animation.
function ecgPath(width: number, beat = 240, base = 70) {
  const b = (x: number) =>
    `L${x + 30},${base} q12,-12 24,0 L${x + 84},${base} l6,8 l10,-62 l10,72 l8,-18 L${x + 150},${base} q20,-22 40,0 L${x + beat},${base}`;
  let d = `M0,${base}`;
  for (let x = 0; x < width; x += beat) d += " " + b(x);
  return d;
}

const MODEL_NAMES: Record<string, string> = {
  logistic_regression: "Logistic Regression",
  random_forest: "Random Forest",
  xgboost: "XGBoost",
  svm: "SVM",
};

const STEPS = [
  ["Load", "920 patient records from four hospitals go into PostgreSQL, so every later step reads the same data."],
  ["Clean", "Text categories become numeric codes, impossible zeros in cholesterol and blood pressure become missing values, and duplicates are dropped. 918 patients remain."],
  ["Hold out", "A fifth of the patients (184) are set aside and not looked at again until the final test."],
  ["Train", "Logistic Regression, Random Forest, XGBoost and an SVM (support vector machine) are tuned with 5-fold cross-validation and ranked by F2, a score that counts catching sick patients twice as much as avoiding false alarms."],
  ["Set the cut-off", "The risk level that counts as \"flag this patient\" is lowered from 50% to 44%, so the model catches at least 90% of sick patients in training."],
  ["Test once", "The chosen model meets the 184 held-out patients for the first time."],
  ["Explain", "SHAP splits every estimate into how much each answer pushed it up or down."],
] as const;

export default function Home() {
  const t = metrics.test_tuned;
  const d = metrics["test_default_0.5"];
  const models = Object.entries(cv.models);
  const best = metrics.model;

  return (
    <>
      <a className="skip" href="#try">Skip to the risk estimate</a>
      <header className="top">
        <nav aria-label="Main">
          <span className="wordmark">Heart Disease Prediction System</span>
          <ul>
            <li><a href="#try">Try it</a></li>
            <li><a href="#how">How it works</a></li>
            <li><a href="#results">Results</a></li>
            <li><a href={REPO}>Source code</a></li>
          </ul>
        </nav>
      </header>

      <main>
        <section className="hero">
          <div className="wrap">
            <h1>Estimate heart disease risk from 13 routine measurements.</h1>
            <p className="lede">
              A machine learning model trained on 918 patients from four hospitals. Enter a patient&apos;s numbers and
              see the estimated risk, what pushed it up or down, and simple wellness suggestions.
            </p>
            <p className="hero-stats">
              Catches <strong>{Math.round(t.recall * 100)}%</strong> of patients with heart disease on data it had
              never seen, at <strong>{Math.round(t.precision * 100)}%</strong> precision.
            </p>
            <a className="cta" href="#try">Estimate a patient&apos;s risk</a>
          </div>
          <svg className="trace" viewBox="0 0 1440 120" preserveAspectRatio="xMinYMid slice" aria-hidden="true">
            <path d={ecgPath(1440)} pathLength={1} />
          </svg>
        </section>

        <section id="try" className="try">
          <div className="wrap">
            <h2>Try it</h2>
            <p className="section-lede">
              Each field is one of the 13 measurements the model was trained on. The values filled in are a sample patient.
            </p>
            <Predictor />
            <p className="disclaimer">
              For education and demonstration only. This is not a medical device and must not be used for diagnosis or
              treatment decisions. Talk to a licensed healthcare professional about your heart health.
            </p>
          </div>
        </section>

        <section id="how" className="how">
          <div className="wrap">
            <h2>How it works</h2>
            <ol className="steps">
              {STEPS.map(([title, text]) => (
                <li key={title}>
                  <h3>{title}</h3>
                  <p>{text}</p>
                </li>
              ))}
            </ol>
            <p className="aside">
              The hospital each patient came from is deliberately not used. Missing values mostly reveal the hospital
              (the Swiss hospital never recorded cholesterol and 93% of its patients had disease), so a model that saw
              them would learn the hospital instead of the patient.
            </p>
          </div>
        </section>

        <section id="results" className="results">
          <div className="wrap">
            <h2>Results</h2>

            <h3>Four models compared</h3>
            <p className="section-lede">Five-fold cross-validation on the 734 training patients. Higher is better.</p>
            <div className="table-scroll">
              <table>
                <thead>
                  <tr>
                    <th scope="col">Model</th>
                    <th scope="col">F2</th>
                    <th scope="col">Recall</th>
                    <th scope="col">Precision</th>
                    <th scope="col">ROC-AUC</th>
                    <th scope="col">Accuracy</th>
                  </tr>
                </thead>
                <tbody>
                  {models.map(([name, m]) => (
                    <tr key={name} className={name === best ? "chosen" : undefined}>
                      <th scope="row">{MODEL_NAMES[name] ?? name}{name === best && <span className="tag">chosen</span>}</th>
                      <td>{m.cv.f2.mean.toFixed(3)}</td>
                      <td>{m.cv.recall.mean.toFixed(3)}</td>
                      <td>{m.cv.precision.mean.toFixed(3)}</td>
                      <td>{m.cv.roc_auc.mean.toFixed(3)}</td>
                      <td>{m.cv.accuracy.mean.toFixed(3)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <h3>Final test on {metrics.test_size} unseen patients</h3>
            <dl className="vitals">
              <div><dt>Sick patients caught</dt><dd>{t.confusion.tp} of {t.confusion.tp + t.confusion.fn}</dd></div>
              <div><dt>Sick patients missed</dt><dd>{t.confusion.fn}</dd></div>
              <div><dt>False alarms</dt><dd>{t.confusion.fp}</dd></div>
              <div><dt>ROC-AUC</dt><dd>{t.roc_auc.toFixed(2)}</dd></div>
            </dl>
            <p>
              Lowering the cut-off from 50% to {Math.round(metrics.threshold * 100)}% found {d.confusion.fn - t.confusion.fn} more
              sick patients ({d.confusion.fn} missed became {t.confusion.fn}) for {t.confusion.fp - d.confusion.fp} more false alarms.
              In screening, a missed patient costs far more than a follow-up test.
            </p>

            <figure>
              <Image src="/figures/confusion_matrix.png" alt="Confusion matrices at the default 50% and tuned 44% cut-offs. Missed sick patients drop from 9 to 6; false alarms rise from 20 to 23."
                width={1350} height={600} sizes="(max-width: 960px) 100vw, 960px" />
            </figure>
            <figure>
              <Image src="/figures/roc_pr_curves.png" alt="ROC curve with an area of 0.914 and precision-recall curve, with the 44% cut-off marked on both."
                width={1500} height={630} sizes="(max-width: 960px) 100vw, 960px" />
            </figure>

            <h3>What the model relies on</h3>
            <p>
              Chest pain type matters most, followed by the number of major vessels narrowed, sex, chest pain during exercise and ST depression.
              Cholesterol and blood pressure, often thought of first, carry little weight in this data.
            </p>
            <figure className="narrow">
              <Image src="/figures/shap_summary.png" alt="Average influence of each measurement on the estimate. Chest pain type is largest at about 12 points, then major vessels at about 10; fasting blood sugar is smallest."
                width={1050} height={750} sizes="(max-width: 700px) 100vw, 700px" />
            </figure>

            <h3>Limits worth knowing</h3>
            <ul className="limits">
              <li>Only 194 of the 918 patients are women. The model caught 7 of 8 sick women in the test, too few to judge it fairly.</li>
              <li>The data was collected in the 1980s at four hospitals and may not reflect patients today.</li>
              <li>The estimate depends on test results (ECG, exercise test, fluoroscopy) that only a clinic can provide.</li>
            </ul>
          </div>
        </section>
      </main>

      <footer className="foot">
        <div className="wrap">
          <p>
            Built with Python, scikit-learn, XGBoost, SHAP, PostgreSQL, FastAPI and Next.js. Data: UCI Heart Disease
            dataset (Janosi, Steinbrunn, Pfisterer and Detrano, 1988).
          </p>
          <p>Created by Kritesh Mantry. <a href={REPO}>View the source on GitHub</a>.</p>
        </div>
      </footer>
    </>
  );
}
