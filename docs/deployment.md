# Deployment: putting the project online

The project runs in three places, all free, all updated automatically from the `main` branch on GitHub.

| Piece | Live address | Host | Updates on push? |
|---|---|---|---|
| Website | https://heart-disease-prediction-system-kriteshmantry.vercel.app | Vercel, project `heart-disease-prediction-system` | Yes |
| Prediction API | https://hdp-api-kriteshmantry.vercel.app (try `/health`) | Vercel, project `hdp-api` | Yes |
| Streamlit app | https://hdp-risk-check.streamlit.app | Streamlit Community Cloud | Yes |

```
Visitor ──► website (Vercel, Next.js) ──/api/*──► prediction API (Vercel, FastAPI + the SVM)

Visitor ──► Streamlit app (Streamlit Community Cloud), which loads the SVM itself
```

The website never talks to the model directly. Its `/api/*` requests are forwarded on the server to the API, the
same way they are locally, so the browser never needs the API's address.

---

## Public mode: nothing visitors enter is saved

Locally, every estimate is saved to PostgreSQL. Online that would mean storing strangers' health measurements, so
the hosted copies run in **public mode**, switched on by one setting:

```
HDP_PUBLIC=1
```

| | Local (default) | Online (`HDP_PUBLIC=1`) |
|---|---|---|
| Estimates saved to the database | Yes | No |
| Note under the form | — | "Nothing you enter here is saved." |

The switch is read by `public()` in [`src/db.py`](../src/db.py) each time it's needed, not once at start-up. That
matters on Streamlit Community Cloud, where the setting arrives as a secret after the server has started.
`app.py` copies the secret into the environment on every run.

Tests cover both routes: `test_public_mode_saves_nothing` (app and API) and
`test_streamlit_secret_turns_on_public_mode`.

---

## The model file

`models/model.joblib` (112 KB) is committed so the hosts can load it. Everything else in `models/` (the four
candidate models from Stage 5) stays out of git and is rebuilt by `python -m src.train`.

**After retraining**, commit the new `models/model.joblib` and push. All three hosts redeploy with it.

The hosts install the same library versions the model was trained with (scikit-learn 1.10, SHAP 0.54, Python 3.14).
A pickled scikit-learn model must be loaded with the version that saved it.

---

## Prediction API on Vercel

The API lives in [`deploy/vercel-api/`](../deploy/vercel-api), which is the project's **Root Directory** on Vercel.

| File | What it does |
|---|---|
| `pyproject.toml` | Only the libraries the API needs, pinned. Python 3.14. Points Vercel at `main:app`. |
| `copy_source.py` | The build step. Copies `src/` and `models/model.joblib` from the repo root into the folder, so there's one copy of the code, not a duplicate to keep in step. |
| `main.py` | `from src.api import app`, the entrypoint Vercel runs. |

Why a separate folder: the root `requirements.txt` also has Streamlit, XGBoost, Jupyter and plotting libraries. Vercel
limits a Python function to 500 MB, and the API needs none of those.

| Setting | Value |
|---|---|
| Framework | FastAPI |
| Root Directory | `deploy/vercel-api` |
| Environment variable | `HDP_PUBLIC=1` |
| Deployment Protection | Preview deployments only |

The first request after a quiet spell takes a few seconds while Vercel starts the function and loads the model. After
that an estimate takes about a second, most of it the SHAP explanation.

## Website on Vercel

| Setting | Value |
|---|---|
| Framework | Next.js |
| Root Directory | `website` |
| Environment variable | `API_URL=https://hdp-api-kriteshmantry.vercel.app` |
| Deployment Protection | Preview deployments only |

`API_URL` is read when the site is built, so changing it needs a redeploy. The results and figures on the page come
from `website/data/` and `website/public/figures/`, which `scripts/sync-data.mjs` refreshes from `reports/` before each
build.

**Deployment Protection.** New Vercel projects put a Vercel login in front of every deployment. Both projects are set
to protect **preview deployments only**: the two production addresses above are public, and the preview built for each
commit still needs your Vercel login. Change it under each project's Settings → Deployment Protection.

## Streamlit app on Community Cloud

| Setting | Value |
|---|---|
| Repository / branch | `kriteshmantry/Heart-Disease-Prediction-System`, `main` |
| Main file | `app.py` |
| Python | 3.14 |
| Secrets | `HDP_PUBLIC = "1"` |

It installs the root `requirements.txt`. To change a setting: open the app, select **Manage app** (bottom right),
then **⋮** → **Settings**. After changing secrets, use **⋮** → **Reboot app**.

---

## Checking a deployment

```powershell
Invoke-RestMethod https://hdp-api-kriteshmantry.vercel.app/health
```

This should report `"model": "svm"` and the model version. Then open the website, select **Estimate risk** for the
sample patient (4%, low risk), and check that the Streamlit app says "Nothing you enter here is saved." under the form.
