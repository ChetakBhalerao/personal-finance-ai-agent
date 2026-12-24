# 💰 Personal Finance & Insurance AI Agent

[![Run Pytest Suite](https://github.com)](https://github.com)
![Python](https://shields.io)
![Streamlit](https://shields.io)
![LangGraph](https://shields.io)
![Ollama](https://shields.io)

A **100% local, privacy-first Personal Finance & Insurance AI Assistant** built with **Streamlit**, **LangGraph**, **Ollama**, **Pandas**, and **ChromaDB**. Ask natural-language questions about your monthly expenses and health insurance policies from a single unified interface—without sending sensitive financial or policy documents to external cloud APIs.

---

## ✨ Key Features

- **Unified LangGraph Intent Router (`agent_graph.py` & `llm_service.py`):** Uses local `llama3.2:3b` to classify incoming questions into structured intents and dynamically routes queries between deterministic Pandas analytics and Insurance RAG.
- **Zero-Hallucination Expense Analytics (`expense_analyzer.py` & `ai_finance_agent.py`):** Executes all aggregations, category breakdowns, highest-spend month lookups, and month-over-month comparisons in Python/Pandas rather than relying on LLM arithmetic.
- **Table-Aware Insurance Policy RAG (`insurance_rag.py`):** Extracts both raw text and structured tables from insurance PDFs using PyMuPDF, generates local embeddings via `nomic-embed-text`, persists vectors in ChromaDB, and answers Family Floater & policy schedule queries with page citations.
- **Privacy-First PII Masking (`pii_masking.py`):** Automatically redacts Email IDs, Indian PAN numbers, Aadhaar numbers, Mobile numbers, and Card/Policy numbers prior to UI display or vector indexing while preserving INR currency amounts.
- **Automated CI Testing (`tests/` & `.github/workflows/tests.yml`):** Fast offline `pytest` suite mocking Ollama and ChromaDB, executed automatically on every push and pull request via GitHub Actions.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    User([User Query in Streamlit]) --> Graph[LangGraph StateGraph]
    Graph --> Classify[Ollama Intent Classifier<br/>llama3.2:3b JSON Mode]
    
    Classify -->|Expense Intents| PandasNode[Pandas Expense Analytics<br/>ai_finance_agent.py]
    Classify -->|insurance_query| RAGNode[Insurance RAG Pipeline<br/>insurance_rag.py]
    Classify -->|unknown| FallbackNode[Fallback Handler]

    PandasNode --> Data[(Uploaded CSV / Excel<br/>PII Masked)]
    RAGNode --> VectorDB[(ChromaDB Persistent Store<br/>nomic-embed-text)]

    PandasNode --> Response([Unified Streamlit Response<br/>Answer + Detected Intent + Tool Used])
    RAGNode --> Response
    FallbackNode --> Response
