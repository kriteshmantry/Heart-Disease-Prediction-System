"""History: every estimate saved to the database, from this app and the website, newest first."""
from datetime import datetime

import pandas as pd
import streamlit as st
from sqlalchemy import inspect, select

from app_pages.fields import FIELDS
from src.db import Prediction, engine

BANDS = ["Low", "Moderate", "High"]
LIMIT = 1000   # shortcut: shows the newest 1,000 only; add paging if the table grows past that


def load():
    """The newest saved estimates, an empty frame if none were ever saved, or None if the database is down."""
    try:
        with st.spinner("Loading saved estimates…"):
            if not inspect(engine).has_table(Prediction.__tablename__):
                return pd.DataFrame()
            with engine.connect() as c:
                return pd.read_sql(select(Prediction).order_by(Prediction.id.desc()).limit(LIMIT), c)
    except Exception:
        return None


def readable(rows: pd.DataFrame) -> pd.DataFrame:
    """The rows as people read them: local time, the risk, then each answer in words or with its unit."""
    view = pd.DataFrame({
        "When": pd.to_datetime(rows["created_at"], utc=True).dt.tz_convert(datetime.now().astimezone().tzinfo),
        "Estimated risk": rows["probability"],
        "Risk band": rows["risk_band"],
    })
    for name, f in FIELDS.items():
        label = f"{f['label']} ({f['unit']})" if "unit" in f else f["label"]
        view[label] = rows[name].map(f["options"]) if "options" in f else rows[name]
    view["Model version"] = rows["model_version"]
    return view


st.title("Prediction history")
st.markdown("Every estimate made in this app or on the website is saved to the database. The newest are first.")

df = load()
if df is None:
    st.warning("The prediction database isn't reachable, so the history can't be shown. If it runs in Docker, "
               "start it with `docker start hdp-postgres` and reload this page.", icon=":material/database:")
elif df.empty:
    with st.container(border=True):
        st.markdown("**No estimates saved yet**")
        st.markdown("Estimates appear here as soon as someone makes one.")
        st.page_link("app_pages/check.py", label="Make an estimate", icon=":material/monitor_heart:")
else:
    counts = df["risk_band"].value_counts()
    cols = st.columns(4)
    cols[0].metric("Estimates", len(df), border=True)
    for col, band in zip(cols[1:], BANDS):
        col.metric(f"{band} risk", int(counts.get(band, 0)), border=True)
    if len(df) == LIMIT:
        st.caption(f"Showing the newest {LIMIT:,} estimates.")

    picked = st.pills("Show", BANDS, selection_mode="multi", default=BANDS)
    rows = df[df["risk_band"].isin(picked)]
    if rows.empty:
        st.info("No estimates match. Pick at least one risk band above.")
    else:
        st.dataframe(readable(rows), hide_index=True, column_config={
            "When": st.column_config.DatetimeColumn(format="D MMM YYYY, h:mm a"),
            "Estimated risk": st.column_config.ProgressColumn(format="percent", min_value=0.0, max_value=1.0),
        })
        st.download_button("Download as CSV", rows.to_csv(index=False), file_name="predictions.csv",
                           mime="text/csv", icon=":material/download:")
        st.caption("The download has the rows shown above, with each answer as the model's code "
                   "(docs/feature_dictionary.md explains the codes).")
