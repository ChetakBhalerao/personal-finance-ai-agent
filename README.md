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


PDF Upload (PyMuPDF)
   │
   ▼
Text & Table Extraction + Presidio PII Masking
   │
   ├──► 1. Structured Policy Schedule Extraction (Ollama JSON + Pydantic Validation)
   │         └─► Saved to structured_policy.json (exact numbers, dates, plan type)
   │
   └──► 2. Semantic Chunking & Embedding (nomic-embed-text)
             └─► Stored in ChromaDB (clauses, exclusions, waiting periods)
   │
   ▼
LangGraph Router (agent_graph.py)
   ├─► Schedule Lookup (sum insured, expiry, premium, members) ──► Deterministic Structured Lookup
   └─► Policy Clause Lookup (exclusions, waiting period, cashless) ──► ChromaDB RAG



# 💰 Personal Finance & Insurance AI Agent

![Python](https://shields.io)
![Streamlit](https://shields.io)
![LangGraph](https://shields.io)
![DuckDB](https://shields.io)
![Ollama](https://shields.io)

A **100% local, privacy-first Personal Finance & Insurance AI Assistant** built with **Python, Streamlit, LangGraph, DuckDB, Ollama, Microsoft Presidio, Pydantic, and ChromaDB**. Ingest bank/credit card statements directly via the Gmail API, model transactions into a local DuckDB Star Schema, and query both spending analytics and health insurance policies from a unified interface—without sending sensitive documents to external cloud APIs.

---

## ✨ Key Features

- **Automated Gmail OAuth2 Statement Ingestion (`gmail_fetcher.py`):** Authenticates locally via `gmail.readonly` OAuth2, filters bank statement emails, tracks processed message IDs (`processed_emails.json`) for idempotency, and downloads PDF attachments.
- **Layout-Aware Multi-Account PDF Parser (`statement_parser.py`):** Unlocks password-protected Axis Bank Credit Card, Savings (One Glance), and Auto Loan PDFs using PyMuPDF coordinate clustering and visual row reconstruction.
- **Dual-Mode Presidio PII Guardrails (`pii_masking.py`):**
  - *Policy Mode (`mask_sensitive_data`):* Two-pass redaction masking Indian PAN, Aadhaar, mobile numbers, addresses, and person names while preserving INR coverage figures.
  - *Statement Mode (`mask_statement_description`):* Redacts UPI handles, bank account numbers, and 12-digit reference IDs while preserving clean payee/merchant names for *"Who did I pay?"* lookups.
- **DuckDB Dimensional Warehouse (`warehouse.py`):** Models parsed transactions and validated policy schedules into a local Star Schema (`fact_transactions`, `dim_account`, `dim_date`, `dim_policy`) with SHA-256 `txn_hash` primary keys for deterministic deduplication.
- **LangGraph Intent Router & Zero-Hallucination Analytics (`agent_graph.py`, `ai_finance_agent.py`, `insurance_rag.py`):** Uses local `llama3.2:3b` to classify 8 financial/insurance intents and routes queries to deterministic Python/Pandas aggregations, Pydantic-validated policy schedule lookups, or ChromaDB (`nomic-embed-text`) RAG with page citations.
- **Automated Evals & SQL Reconciliation (`evals/run_evals.py`):** Benchmarks PII masking regexes, synthetic finance calculations, Pydantic Family Floater rollups, live DuckDB SQL-to-agent reconciliation, and `llama3.2:3b` intent routing accuracy (`17/17 — 100%`).

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    Gmail[Gmail API OAuth2<br/>gmail_fetcher.py] --> Parser[PyMuPDF Statement Parser<br/>statement_parser.py]
    PDFUpload[Insurance PDF Upload] --> PolicyExt[Pydantic Schedule Extractor & Chunker<br/>policy_extractor.py / insurance_rag.py]

    Parser --> PIIStmt[Presidio Statement Masking<br/>Masks UPI/Account IDs, Keeps Payees]
    PolicyExt --> PIIPol[Presidio Two-Pass Policy Masking<br/>Masks PAN/Aadhaar/Names, Keeps INR]

    PIIStmt --> DuckDB[(DuckDB Star Schema<br/>fact_transactions / dim_account / dim_date)]
    PIIPol --> DimPol[(DuckDB dim_policy)]
    PIIPol --> Chroma[(ChromaDB Vector Store<br/>nomic-embed-text)]

    User([User Query in Streamlit]) --> Graph[LangGraph Router<br/>llama3.2:3b Intent Classifier]
    Graph -->|Expense & Payee Intents| Pandas[Deterministic Pandas & SQL Analytics]
    Graph -->|Schedule Lookups| DimPol
    Graph -->|Clause & Exclusion Queries| Chroma

    DuckDB --> Pandas
    Pandas --> Response([Grounded Answer + Route Trace])
    DimPol --> Response
    Chroma --> Response
