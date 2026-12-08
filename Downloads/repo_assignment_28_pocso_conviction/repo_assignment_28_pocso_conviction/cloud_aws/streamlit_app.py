"""Streamlit Cloud Dashboard for Assignment 28: Rape & POCSO Conviction Rate."""
from pathlib import Path
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
st.set_page_config(page_title="Assignment 28: Rape & POCSO Conviction Analytics", layout="wide")
st.title("Assignment 28: Conviction Rate in Rape & POCSO Act Cases")
st.caption("Ankit Meena (12413049, B.Tech DSA, IIIT Sonepat) | Verified NCRB Data + Cloud Pipeline")
c1, c2, c3 = st.columns(3)
c1.metric("Overall IPC Conviction (2023)", "54.0%", "72% Charge-Sheeting")
c2.metric("Rape Conviction Rate (2023)", "27-28%", "-26.5 pp gap vs IPC")
c3.metric("Exclusive POCSO Pendency (Mar 2023)", "1,31,886", "+7.6% YoY")
st.dataframe(pd.read_csv(ROOT / "data" / "assignment_28_pocso_dataset.csv"), use_container_width=True)
