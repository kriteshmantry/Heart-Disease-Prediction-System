# Heart Disease Prediction System

Predicts heart disease risk from 13 patient measurements using the UCI Heart Disease dataset (920 patients), compares Logistic Regression, Random Forest and XGBoost with a recall-first evaluation, and serves the best model in a Streamlit app with SHAP explanations and PostgreSQL-backed prediction logging.

**Stack:** Python · Pandas · scikit-learn · XGBoost · SHAP · PostgreSQL · SQLAlchemy · Streamlit

> Work in progress. See [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) for the full plan.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env   # then set your Postgres password
docker run --name hdp-postgres -e POSTGRES_PASSWORD=<password> -e POSTGRES_DB=hdp -p 5432:5432 -d postgres:16
```

## Disclaimer

Educational project only. Not a medical device; do not use it for medical decisions.
