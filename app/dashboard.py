# app/dashboard.py

import mlflow
import pandas as pd
import streamlit as st

st.set_page_config(page_title="📊 Evaluation Dashboard", layout="wide")
st.title("📈 Full Chatbot Evaluation by Question")

# Find all experiments that start with "eval_"
client = mlflow.tracking.MlflowClient()
experiments = [exp for exp in client.search_experiments() if exp.name.startswith("eval_")]

if not experiments:
    st.warning("No evaluation experiments found.")
    st.stop()

# Show options
exp_names = [exp.name for exp in experiments]
selected_exp_name = st.selectbox("Select an experiment to view:", exp_names)

experiment = client.get_experiment_by_name(selected_exp_name)
runs = client.search_runs(experiment_ids=[experiment.experiment_id], order_by=["start_time DESC"])

if not runs:
    st.warning("No runs recorded for this experiment.")
    st.stop()

# Convert runs to DataFrame
data = []
for run in runs:
    params = run.data.params
    metrics = run.data.metrics
    data.append({
        "question": params.get("question"),
        "prompt_version": params.get("prompt_version"),
        "chunk_size": int(params.get("chunk_size", 0)),
        "chunk_overlap": int(params.get("chunk_overlap", 0)),
        "lc_is_correct": metrics.get("lc_is_correct", 0)
    })

df = pd.DataFrame(data)

# Show full table
st.subheader("📋 Individual results by question")
st.dataframe(df)

# Grouping for analysis
grouped = df.groupby(["prompt_version", "chunk_size"]).agg(
    mean_correct=("lc_is_correct", "mean"),
    question_count=("question", "count")
).reset_index()

st.subheader("📊 Performance by configuration")
st.dataframe(grouped)

# Chart
grouped["config"] = grouped["prompt_version"] + " | " + grouped["chunk_size"].astype(str)
st.bar_chart(grouped.set_index("config")["mean_correct"])
