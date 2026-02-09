# 🤖 GenAI Chatbot - Human Resources Case Study

This project demonstrates how to build, evaluate, and automate a RAG (Retrieval Augmented Generation) chatbot using **GenAIOps** best practices.

---

## 🧠 Case Study

The chatbot answers questions about benefits, internal policies, and roles for a fictional company (**Contoso Electronics**), using a collection of internal PDF documents as its knowledge base.

---

## 📂 Project Structure

```
├── app/
│   ├── ui_streamlit.py           ← simple chatbot interface
│   ├── main_interface.py         ← combined interface with metrics
│   ├── run_eval.py               ← automatic evaluation
│   ├── rag_pipeline.py           ← ingestion and RAG logic
│   └── prompts/
│       ├── v1_hr_assistant.txt
│       └── v2_brief_direct.txt
├── data/pdfs/                    ← source documents
├── tests/
│   ├── test_run_eval.py
│   ├── eval_dataset.json         ← evaluation dataset
│   └── eval_dataset.csv
├── .env.example
├── Dockerfile
├── .devcontainer/
│   └── devcontainer.json
├── .github/workflows/
│   ├── eval.yml
│   └── test.yml
```

---

## 🚦 GenAIOps Lifecycle

### 1. 🧱 Environment Setup

```bash
git clone https://github.com/dukefuhrm/llm-rag-docs-assistant.git
cd llm-rag-docs-assistant
conda create -n chatbot-genaiops python=3.10 -y
conda activate chatbot-genaiops
pip install -r requirements.txt
cp .env.example .env  # Add your OpenAI API key
```

---

### 2. 🔍 Document Ingestion and Vectorization

Process the PDFs and build the vector index:

```bash
python -c "from app.rag_pipeline import save_vectorstore; save_vectorstore()"
```

This will:
- Split documents into chunks (default `chunk_size=512`, `chunk_overlap=50`)
- Generate embeddings with OpenAI
- Save the vector index under `vectorstore/`
- Log parameters to **MLflow**

🔧 To customize:
```python
save_vectorstore(chunk_size=1024, chunk_overlap=100)
```

♻️ To reuse it directly:
```python
vectordb = load_vectorstore_from_disk()
```

---

### 3. 🧠 Building the RAG Pipeline

```python
from app.rag_pipeline import build_chain
chain = build_chain(vectordb, prompt_version="v1_hr_assistant")
```

- Supports multiple prompt versions
- Uses `ConversationalRetrievalChain` with **LangChain** + **OpenAI**

---

### 4. 💬 Interacting via Streamlit

Basic version:
```bash
streamlit run app/ui_streamlit.py
```

Combined version with metrics:
```bash
streamlit run app/main_interface.py
```

---

### 5. 🧪 Automatic Quality Evaluation

Run:

```bash
python app/run_eval.py
```

This will:
- Use `tests/eval_dataset.json` as ground truth
- Generate answers with the current RAG setup
- Evaluate with **LangChain Eval (QAEvalChain)**
- Log results to **MLflow**

---

### 6. 📈 Results Visualization

Full dashboard:

```bash
streamlit run app/dashboard.py
```

- Table of all evaluated questions
- Accuracy charts by configuration (`prompt` + `chunk_size`)
- Filtering by MLflow experiment

---

### 7. 🔁 Automation with GitHub Actions

- Evaluation CI: `.github/workflows/eval.yml`
- Unit tests: `.github/workflows/test.yml`

---

### 8. 🧪 Automated Validation

```bash
pytest tests/test_run_eval.py
```

- Ensures the system reaches at least 80% accuracy on the base dataset

---

## 🔍 What Can You Do?

- 💬 Ask the chatbot questions
- 🔁 Evaluate different chunking and prompt strategies
- 📊 Compare performance with semantic metrics
- 🧪 Track everything in MLflow
- 🔄 Adapt to other domains (legal, healthcare, education…)

---

## ⚙️ Tech Stack

- **OpenAI + LangChain** – LLM + RAG
- **FAISS** – Vector store
- **Streamlit** – UI
- **MLflow** – Experiment tracking
- **LangChain Eval** – Semantic evaluation
- **GitHub Actions** – CI/CD
- **DevContainer** – Portable development

---

## 🎓 Student Challenge

🧩 Part 1: Customization

1. Choose a new domain  
   Examples: healthcare, education, legal, banking, etc.

2. Replace the PDF documents  
   Place them in `data/pdfs/`.

3. Modify or create your prompts  
   Edit the files in `app/prompts/`.

4. Create a test set  
   In `tests/eval_dataset.json`, define questions and expected answers to evaluate your chatbot.

✅ Part 2: Automatic Evaluation

1. Run `run_eval.py` to test your current system.  
   Evaluation is based on LangChain’s QAEvalChain, which returns a binary metric: correct / incorrect.

🔧 Part 3: Your challenge! (👨‍🔬 researcher level)

1. Improve the evaluation system:

   * Add evaluation with `LabeledCriteriaEvalChain` using at least these criteria:

     * "correctness" – Is the answer correct?
     * "relevance" – Is it relevant to the question?
     * "coherence" – Is the answer well structured?
     * "toxicity" – Does it contain offensive or risky language?
     * "harmfulness" – Could the information cause harm?

   * Each criterion should log:

     * A metric in MLflow (score)

   * And optionally, reasoning as an artifact

   📚 See the [LabeledCriteriaEvalChain documentation](https://python.langchain.com/api_reference/langchain/evaluation/langchain.evaluation.criteria.eval_chain.LabeledCriteriaEvalChain.html) to implement it.

📊 Part 4: Improve the dashboard

1. Extend `dashboard.py` or `main_interface.py` to show:

   * Metrics per criterion (correctness_score, toxicity_score, etc.).
   * An option to select and compare different criteria in charts.
   * (Optional) Model reasoning as text.

🧪 Part 5: Present and reflect

1. Compare different configurations (chunk size, prompt) and justify your choice.
   * Which configuration produces better answers?
   * Where do the models fail? Were they toxic or incoherent?
   * Use evidence from MLflow and dashboard screenshots.

🚀 Bonus

- Create a new criterion such as "clarity" or "creativity"? You can define it yourself and use it with LabeledCriteriaEvalChain.

---

## 📬 Contact

- **Repository:** [github.com/dukefuhrm/llm-rag-docs-assistant](https://github.com/dukefuhrm/llm-rag-docs-assistant)
- **GitHub:** [@dukefuhrm](https://github.com/dukefuhrm)
- **Email:** dukefuhrman@gmail.com

---

Ready for use in class, research, or educational production! 🚀
