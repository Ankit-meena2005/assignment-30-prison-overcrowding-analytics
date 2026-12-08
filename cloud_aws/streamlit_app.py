"""Streamlit Cloud Dashboard for Assignment 30: Undertrial Detention & Prison Overcrowding."""
from pathlib import Path
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
st.set_page_config(page_title="Assignment 30: Prison Overcrowding Analytics", layout="wide")
st.title("Assignment 30: Undertrial Detention & Prison Overcrowding in India")
st.caption("Ankit Meena (12413049, B.Tech DSA, IIIT Sonepat) | Verified NCRB PSI Data + Cloud Pipeline")
c1, c2, c3 = st.columns(3)
c1.metric("Occupancy Rate (2024)", "112.7%", "-18.7 pp vs 2022")
c2.metric("Undertrial Share (2024)", "72.6%", "76.2% in 2023")
c3.metric("Released on Bail (2023)", "93.9%", "Sec 479 BNSS Active")
st.dataframe(pd.read_csv(ROOT / "data" / "assignment_30_prison_dataset.csv"), use_container_width=True)
