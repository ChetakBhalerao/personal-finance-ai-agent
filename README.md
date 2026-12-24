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






personal-finance-ai-agent/
├── .github/
│   └── workflows/
│       └── tests.yml              # GitHub Actions CI workflow running pytest
├── tests/
│   ├── conftest.py                # Pytest root path configuration
│   ├── test_agent_graph.py        # LangGraph routing & tool dispatch tests
│   ├── test_expense_analyzer.py   # Pandas cleaning & aggregation tests
│   ├── test_insurance_rag.py      # Chunking & ChromaDB RAG retrieval tests
│   └── test_pii_masking.py        # Indian PII redaction & currency safety tests
├── agent_graph.py                 # LangGraph state machine & conditional routing
├── ai_finance_agent.py            # Deterministic Pandas financial query handlers
├── app.py                         # Multi-page Streamlit UI (Dashboard, Upload, AI Assistant)
├── expense_analyzer.py            # Data normalization & expense metric helpers
├── insurance_rag.py               # PyMuPDF table extraction, ChromaDB indexing & RAG QA
├── llm_service.py                 # Ollama structured JSON intent classification
├── pii_masking.py                 # Regex-based Indian PII sanitization
├── requirements.txt               # Python dependencies
└── .gitignore                     # Excludes .venv, chroma_db, and personal documents




