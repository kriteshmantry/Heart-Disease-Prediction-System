"""Streamlit app. Run from the project root:  streamlit run app.py"""
import os
from pathlib import Path

import streamlit as st

# Streamlit Community Cloud passes settings as secrets, not environment variables: copy the public-mode
# switch across so src.db.public() sees it (online, estimates aren't saved).
try:
    if "HDP_PUBLIC" in st.secrets:
        os.environ["HDP_PUBLIC"] = str(st.secrets["HDP_PUBLIC"])
except Exception:   # no secrets file, as when running locally
    pass

REPO = "https://github.com/kriteshmantry/Heart-Disease-Prediction-System"

st.set_page_config(page_title="Heart Disease Risk Check", page_icon=":material/cardiology:", layout="wide")
st.html(Path(__file__).parent / "app_pages" / "style.css")

page = st.navigation([
    st.Page("app_pages/check.py", title="Risk check", icon=":material/monitor_heart:", default=True),
    st.Page("app_pages/how_it_works.py", title="How it works", icon=":material/menu_book:"),
], position="top")
page.run()

st.divider()
st.caption("For education and demonstration only. This is not a medical device and must not be used for diagnosis "
           "or treatment decisions. Talk to a licensed healthcare professional about your heart health.")
st.caption(f"Created by Kritesh Mantry. [Source code on GitHub]({REPO})")
