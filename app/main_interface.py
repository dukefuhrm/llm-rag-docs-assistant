# app/main_interface.py
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
st.set_page_config(page_title="📚 Chatbot GenAI + Metrics", layout="wide")

import pandas as pd
import mlflow
import json
from app.rag_pipeline import load_vectorstore_from_disk, build_chain



modo = st.sidebar.radio("Select a view:", ["🤖 Chatbot", "📊 Metrics"])

vectordb = load_vectorstore_from_disk()
chain = build_chain(vectordb)

if modo == "🤖 Chatbot":
    st.title("🤖 Human Resources Assistant")
    question = st.text_input("What would you like to ask?")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    if question:
        with st.spinner("Searching documents..."):
            result = chain.invoke({"question": question, "chat_history": st.session_state.chat_history})
            st.session_state.chat_history.append((question, result["answer"]))

    if st.session_state.chat_history:
        for q, a in reversed(st.session_state.chat_history):
            st.markdown(f"**👤 User:** {q}")
            st.markdown(f"**🤖 Bot:** {a}")
            st.markdown("---")

elif modo == "📊 Metrics":
    st.title("📈 Evaluation Results")

    client = mlflow.tracking.MlflowClient()
    experiments = [exp for exp in client.search_experiments() if exp.name.startswith("eval_")]

    if not experiments:
        st.warning("No evaluation experiments found.")
        st.stop()

    exp_names = [exp.name for exp in experiments]
    selected_exp = st.selectbox("Select an experiment:", exp_names)

    experiment = client.get_experiment_by_name(selected_exp)
    runs = client.search_runs(experiment_ids=[experiment.experiment_id], order_by=["start_time DESC"])

    if not runs:
        st.warning("No runs recorded.")
        st.stop()

    # Build dataframe
    data = []
    for run in runs:
        params = run.data.params
        metrics = run.data.metrics
        data.append({
            "Question": params.get("question"),
            "Prompt": params.get("prompt_version"),
            "Chunk Size": int(params.get("chunk_size", 0)),
            "Correct (LC)": metrics.get("lc_is_correct", 0)
        })

    df = pd.DataFrame(data)
    st.dataframe(df)

    # Grouped
    st.subheader("📊 Average by configuration")
    grouped = df.groupby(["Prompt", "Chunk Size"]).agg({"Correct (LC)": "mean"}).reset_index()
    grouped.rename(columns={"Correct (LC)": "Accuracy"}, inplace=True)
    grouped["config"] = grouped["Prompt"] + " | " + grouped["Chunk Size"].astype(str)
    st.bar_chart(grouped.set_index("config")["Accuracy"])
