# source .venv/bin/activate
import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(page_title="Human State Awareness Dashboard", layout="wide")

st.title("🧠 Human State Awareness Dashboard")
st.caption("Proof-of-concept EMG Cognitive Load & Fatigue Estimation System")

df = pd.read_csv("sample_emg_state_dataset.csv")

col1,col2,col3,col4 = st.columns(4)

sample = df.sample(1).iloc[0]

activation = min(100, int(sample["rms"]*140))
focus = max(0, min(100, 100 - abs(sample["zero_crossings"]-90)))
fatigue = 75 if sample["state"]=="Fatigued" else np.random.randint(5,40)

col1.metric("Muscle Activation", f"{activation}%")
col2.metric("Focus Stability", f"{int(focus)}%")
col3.metric("Fatigue Risk", f"{fatigue}%")
col4.metric("Current State", sample["state"])

st.subheader("Feature Trends")
st.line_chart(df[["rms","mav"]].head(200))

st.subheader("State Distribution")
st.bar_chart(df["state"].value_counts())

st.subheader("Current Feature Snapshot")
st.dataframe(pd.DataFrame(sample).T, use_container_width=True)

st.info("Replace the synthetic dataset with live EMG serial-stream features from Arduino to convert this into a real-time system.")
