from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Zippto Night Owl Dashboard", layout="wide")

DATA_DIR = Path(r"C:\zippto_night_owl").resolve().parent
M1_DIR = DATA_DIR / "m1_outputs"
M2_DIR = DATA_DIR / "m2_outputs"
M3_DIR = DATA_DIR / "m3_outputs"
M4_DIR = DATA_DIR / "m4_outputs"

@st.cache_data
def load_data():
    delivered = pd.read_parquet(M1_DIR / "orders_delivered_clean.parquet")
    post = delivered[delivered["since_launch"]].copy()
    post["on_time"] = post["delivered_minutes"] <= post["promised_minutes"]
    post["band"] = np.where(post["is_night"], "Night (00–04 IST)", "Day (04–24 IST)")
    post["week_start"] = (
        post["created_at_ist"].dt.tz_convert(None).dt.to_period("W-SUN").apply(lambda p: p.start_time.date())
    )
    m2_band = pd.read_csv(M2_DIR / "m2_night_vs_day.csv")
    m2_city = pd.read_csv(M2_DIR / "m2_night_by_city.csv")
    m3 = pd.read_csv(M3_DIR / "m3_answers_and_queries.csv")
    m4_summary = pd.read_csv(M4_DIR / "m4_experiment_summary.csv")
    m4_weekly = pd.read_csv(M4_DIR / "m4_weekly_novelty.csv")
    return post, m2_band, m2_city, m3, m4_summary, m4_weekly

post, m2_band, m2_city, m3, m4_summary, m4_weekly = load_data()

st.title("Zippto Night Owl — Unit Economics & Experiment Dashboard")
st.caption("Post-launch window: 28 Sep – 22 Nov 2026 | Source: C:\\zippto_night_owl cleaned outputs")

# --- Sidebar Filters ---
st.sidebar.header("Filters")
cities = sorted(post["city_clean"].unique())
selected_cities = st.sidebar.multiselect("City", cities, default=cities)
bands = ["Night (00–04 IST)", "Day (04–24 IST)"]
selected_bands = st.sidebar.multiselect("Order Band", bands, default=bands)

filtered = post[post["city_clean"].isin(selected_cities) & post["band"].isin(selected_bands)]

# --- KPI Row ---
c1, c2, c3, c4 = st.columns(4)
c1.metric("Delivered Orders", f"{len(filtered):,}")
c2.metric("Gross GMV", f"₹{filtered['gmv'].sum():,.0f}")
c3.metric("Avg Order Value", f"₹{filtered['gmv'].mean():,.2f}" if len(filtered) else "₹0.00")
c4.metric("On-Time %", f"{filtered['on_time'].mean() * 100:.2f}%" if len(filtered) else "0.00%")

# --- Unit Economics ---
st.subheader("Contribution Margin (Since Launch)")
col_a, col_b = st.columns(2)
with col_a:
    fig_band = px.bar(
        m2_band, x="band", y="cm_per_order", color="band",
        text_auto=".2f", title="Q6: CM per Order (Night vs Day, INR)",
    )
    st.plotly_chart(fig_band, use_container_width=True)
with col_b:
    fig_city = px.bar(
        m2_city, x="city_clean", y="cm_per_night_order", color="cm_per_night_order",
        text_auto=".2f", title="Q7: Night CM per Order by City (INR)",
    )
    st.plotly_chart(fig_city, use_container_width=True)

# --- Experiment & Novelty ---
st.subheader("M4 Experiment Readout & Weekly Novelty")
st.dataframe(m4_summary, use_container_width=True, hide_index=True)

fig_nov = px.line(
    m4_weekly, x="week_start", y="orders_per_user", color="experiment_group",
    markers=True, title="Weekly Night Orders per Active User (free_delivery vs control)",
)
st.plotly_chart(fig_nov, use_container_width=True)

# --- Q1–Q12 Answer Table ---
with st.expander("View All 12 Business Questions (Q1–Q12)"):
    st.dataframe(m3, use_container_width=True, hide_index=True)