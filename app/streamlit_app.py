from __future__ import annotations

import requests
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import sys
st.write(sys.executable)

import os
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")


st.set_page_config(page_title="Rossmann Forecast", layout="wide")
st.title("Rossmann Forecast (FastAPI + LightGBM)")

st.write("This UI calls the FastAPI `/predict` endpoint and shows the forecast results.")

# Inputs
col1, col2, col3 = st.columns(3)

with col1:
    store_id = st.number_input("Store ID", min_value=1, value=1, step=1)

with col2:
    horizon = st.number_input("Horizon (days)", min_value=1, max_value=90, value=42, step=1)

with col3:
    st.write("")
    st.write("")
    run_btn = st.button("Generate Forecast", type="primary")

# Health check (nice UX)
with st.expander("API status", expanded=False):
    try:
        r = requests.get(f"{API_URL}/health", timeout=2)
        st.code(r.json())
    except Exception as e:
        st.error(f"API not reachable at {API_URL}. Start it with: python -m uvicorn api.main:app --reload")

if run_btn:
    try:
        payload = {"store_id": int(store_id), "horizon": int(horizon)}
        resp = requests.post(f"{API_URL}/predict", json=payload, timeout=30)
        if resp.status_code != 200:
            st.error(f"API error {resp.status_code}: {resp.text}")
        else:
            data = resp.json()
            preds = pd.DataFrame(data["predictions"])

            st.subheader("Forecast Output")
            st.dataframe(preds, use_container_width=True)

            # Plot
            st.subheader("Forecast Plot")
            preds["date"] = pd.to_datetime(preds["date"])
            preds = preds.sort_values("date")

            plt.figure(figsize=(12, 4))
            plt.plot(preds["date"], preds["pred_sales"])
            plt.title(f"Store {store_id} - Next {horizon} Days Forecast")
            plt.xticks(rotation=30)
            st.pyplot(plt)

            # Download
            csv_bytes = preds.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download forecast CSV",
                data=csv_bytes,
                file_name=f"forecast_store{store_id}_{horizon}d.csv",
                mime="text/csv",
            )

    except Exception as e:
        st.exception(e)