# The website: showcase + live risk estimate

The website is the public face of the project. One page does two jobs:
1. **Showcase:** what the project is, how it was built, and the honest results.
2. **Live estimate:** a visitor fills in 13 measurements and gets a risk estimate, what drove it, and suggestions.

The Streamlit app (still to come) is a separate, simpler front end to the same model.

---

## How the pieces fit

```
Browser ──► Next.js site (website/)          port 3000
              │  /api/predict  (rewritten by next.config.ts)
              ▼
            FastAPI (src/api.py)              port 8000
              │  loads models/model.joblib once
              │  predict → risk band → SHAP → suggestions
              ▼
            PostgreSQL `predictions` table   (written after the response is sent)
```

**Why a separate Python API?** The model, SHAP and the preprocessing are Python. The site is JavaScript. A small API is the clean boundary between them, and the API reuses the helpers built earlier unchanged: `risk_band`, `suggestions`, `explain` and `log_prediction`.

**Why the rewrite?** The browser only ever talks to the website's own address (`/api/predict`). Next.js forwards those calls to the API, so the browser never needs the API's address and there are no cross-origin (CORS) problems.

---

## The API (`src/api.py`)

| Endpoint | What it does |
|---|---|
| `GET /health` | Returns the model name and version; useful to check the deployment is up |
| `POST /predict` | Takes the 13 inputs and returns the probability, risk band, cut-offs, SHAP contributions (largest first), suggestions, and two illustrative ECG strips (`ecg`: a list of `{title, svg, caption}`) |
| `GET /docs` | FastAPI's automatic interactive documentation |

**Input validation is the trust boundary.** The `Patient` model (Pydantic) rejects anything outside the allowed codes and ranges with a `422` error before it reaches the model. The ranges are the same as the database's CHECK constraints, so a value the API accepts can always be stored.

**Saving never slows the answer.** Each prediction is written to Postgres in a *background task*, after the response has gone back. If the database is down, the visitor still gets the result and the server logs one warning line. Before this change, a stopped database made every estimate take about 8 seconds, because Windows retries a refused connection.

**The model loads once,** at startup (`lru_cache` + the `lifespan` hook). A missing `models/model.joblib` makes the API fail at startup with a clear error, instead of failing on the first visitor.

**The ECG strips are drawn by the API.** The API calls `strips()` from `src/ecg.py`, the same function the Streamlit app uses. The website and the app therefore show identical drawings and captions, and the drawing logic exists only once. [app.md](app.md#the-ecg-illustrated) explains what each strip shows and how it is drawn to scale. The site displays each strip as an image (an SVG `data:` URL via `next/image` with `unoptimized`), so the SVG can never run scripts on the page.

**Tests:** `tests/test_api.py`
- a full prediction, checking that the SHAP values add up to the probability and that both ECG strips come back with the right caption
- four kinds of invalid input are rejected
- a database failure still returns a result

---

## The site (`website/`)

| File | Role |
|---|---|
| `app/page.tsx` | The page: hero, "Try it", "How it works", "Results", footer. A server component, rendered to static HTML at build time. |
| `app/Predictor.tsx` | The form and the result panel. The only client-side (interactive) component. |
| `app/globals.css` | All styling: one file with design tokens at the top |
| `app/layout.tsx` | The font and the page title and description |
| `next.config.ts` | The `/api/*` → Python API rewrite |
| `scripts/sync-data.mjs` | Copies `reports/metrics.json`, `reports/cv_results.json` and three figures into the site before `dev` and `build` |
| `data/`, `public/figures/` | Those copies. They're committed, so a host that only sees `website/` can still build. |

**The numbers on the page are never typed by hand.** The results table, the "94 of 102" figures and the hero's "92%" are all read from the copied JSON. Retrain the model and run `npm run build`, and the site updates itself.

### Design

- **Concept: ECG paper.** The background of the hero and the patient form is the pink 1 mm / 5 mm grid of a real ECG printout. One ECG trace draws itself across the hero once on page load. That is the page's only automatic animation, and it is switched off for visitors who ask for reduced motion.
- **Type:** a single family, Archivo. It is used condensed and heavy for headlines and the big risk readout, and at normal width for reading.
- **Color:**

  | Role | Color |
  |---|---|
  | Paper | `#fdf6f3` |
  | Grid | `#f7ddd7` and `#efbcb3` |
  | Ink | `#1a2238` |
  | Raises risk / buttons | cardiac red `#c41e3a` |
  | Lowers risk | blue `#2463c9` |

  The risk bands use green, amber and red, always with their name written next to them, so color is never the only signal.
- **The result panel reads like a bedside monitor:**
  - a large percentage
  - the risk band
  - a 0–100% scale showing the 45% and 60% cut-offs and where this patient falls
  - a diverging bar chart of the six biggest SHAP contributions, in percentage points
  - two ECG strips drawn to scale from the entered values (rest and peak exercise), with the ST segment in red
- **The result panel scrolls with the page.** It used to stay pinned while the form scrolled. With the ECG strips it is taller than the screen, and a pinned panel that tall would hide its own bottom half.
- **Accessibility:**
  - real form controls: radio groups and selects
  - visible keyboard focus
  - a skip link
  - `aria-live` on the result so screen readers announce it
  - touch targets at least 44 px
  - the layout works down to 375 px wide

---

## Run it locally

Two terminals:

```powershell
# 1. API, from hdp_system/
.venv\Scripts\python.exe -m uvicorn src.api:app --port 8000
```
```powershell
# 2. Website, from hdp_system/website/
npm install
npm run dev
```

Open http://localhost:3000. Start Docker Desktop and run `docker start hdp-postgres` if you want predictions saved; the site works without it.

---

## Deploying (later)

| Piece | Where | Settings |
|---|---|---|
| Website | Vercel (free) | Root directory `website`, environment variable `API_URL=<your API's URL>` |
| API | Render or Railway (free tier), started with `uvicorn src.api:app --host 0.0.0.0 --port $PORT` | `ALLOWED_ORIGINS=<your site's URL>`, `DATABASE_URL=<hosted Postgres URL>` |
| Database | Neon or Supabase (free Postgres) | the connection URL goes into the API's `DATABASE_URL` |

**One decision is still needed: the model file.** `models/model.joblib` is not in git, so a hosted API can't load it. Either commit that one file (it's small; this is the simplest option), or have the host run `python -m src.train` and `python -m src.evaluate` at build time. That second option also needs the raw data.
