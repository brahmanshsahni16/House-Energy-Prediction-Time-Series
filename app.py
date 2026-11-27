import json
from datetime import date, time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from train import BASE_COLS, HERE, RH_COLS, T_COLS, build_row, load_data

st.set_page_config(page_title="Appliance Energy Predictor", page_icon="⚡", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(HERE / "model.joblib")


@st.cache_data
def load_df():
    return load_data()


@st.cache_data
def load_metrics():
    return json.loads((HERE / "metrics.json").read_text())


if not (HERE / "model.joblib").exists():
    st.error("model.joblib not found. Run `python train.py` first.")
    st.stop()

bundle, m, df = load_model(), load_metrics(), load_df()
med = df.median(numeric_only=True)

st.title("⚡ Appliance Energy Predictor")
st.caption("Predicts next 10-min appliance energy (Wh) from room sensors, weather, time and recent consumption.")

with st.sidebar:
    st.header("Model")
    st.write(f"**In use:** {m['best']}")
    best = m["results"][m["best"]]
    c1, c2, c3 = st.columns(3)
    c1.metric("R²", best["R2"])
    c2.metric("MAE", best["MAE"])
    c3.metric("RMSE", best["RMSE"])
    st.dataframe(pd.DataFrame(m["results"]).T, width="stretch")
    st.caption(m.get("mode", "Honest: next 10-min value, chronological split"))

tab_pred, tab_eda = st.tabs(["🔮 Predict", "📊 Explore"])

with tab_pred:
    with st.form("predict"):
        st.subheader("When")
        c1, c2, c3 = st.columns(3)
        d = c1.date_input("Date", date(2016, 3, 15))
        t = c2.time_input("Time", time(18, 0), step=600)
        lights = c3.number_input("Lights (Wh)", 0, 70, 0, step=10)

        st.subheader("Outdoor weather")
        wc = st.columns(len(BASE_COLS) - 1)
        weather = {c: col.number_input(c, value=round(float(med[c]), 1)) for c, col in zip(BASE_COLS[1:], wc)}

        st.subheader("Room sensors")
        rooms_on = st.multiselect("Available rooms (sensors can be missing)", list(range(1, 10)), default=[1, 2, 3])
        rooms = {}
        rc = st.columns(3)
        for n, i in enumerate(rooms_on):
            with rc[n % 3]:
                a, b = st.columns(2)
                rooms[i] = (a.number_input(f"T{i} °C", value=round(float(med[T_COLS[i - 1]]), 1)),
                            b.number_input(f"RH_{i} %", value=round(float(med[RH_COLS[i - 1]]), 1)))

        st.subheader("Recent consumption (Wh)")
        lc = st.columns(6) * 2  # 12 inputs in two rows
        recent = [col.number_input(f"{10 * (k + 1)} min ago", 0, 1200, 60, step=10) for k, col in enumerate(lc)]

        go = st.form_submit_button("Predict", type="primary")

    if go:
        if not rooms:
            st.warning("Select at least one room.")
        else:
            X = build_row(f"{d} {t}", lights, weather, rooms, recent)[bundle["columns"]]
            pred = float(np.mean([np.expm1(mdl.predict(X)) for mdl in bundle["models"]]))
            delta = pred - recent[0]
            st.metric("Predicted appliance energy", f"{pred:.0f} Wh", f"{delta:+.0f} Wh vs 10 min ago")
            st.caption(f"Using {len(rooms)}/9 room sensors · ±{best['MAE']:.0f} Wh typical error")

with tab_eda:
    st.subheader("Actual vs predicted (test set)")
    test = pd.DataFrame(m["test"]).assign(date=lambda x: pd.to_datetime(x["date"])).set_index("date")
    days = st.slider("Days to show", 1, 30, 7)
    st.line_chart(test.iloc[: days * 144], height=300)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Distribution of consumption")
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.hist(df["Appliances"], bins=40)
        ax.set_xlabel("Wh")
        st.pyplot(fig)
    with c2:
        st.subheader("Correlation with Appliances")
        corr = df.drop(columns="date").corr()["Appliances"].drop("Appliances").sort_values()
        fig, ax = plt.subplots(figsize=(6, 6))
        corr.plot.barh(ax=ax)
        st.pyplot(fig)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Average by hour")
        st.bar_chart(df.groupby(df["date"].dt.hour)["Appliances"].mean())
    with c2:
        st.subheader("Average by weekday")
        wd = df.groupby(df["date"].dt.dayofweek)["Appliances"].mean()
        wd.index = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        st.bar_chart(wd, sort=False)
