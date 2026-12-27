# 💰 Personal Finance & Insurance AI Agent

![Python](https://shields.io)
![Streamlit](https://shields.io)
![LangGraph](https://shields.io)
![DuckDB](https://shields.io)
![Ollama](https://shields.io)

A **100% local, privacy-first Personal Finance & Insurance AI Assistant** built with **Python, Streamlit, LangGraph, DuckDB, Ollama, Microsoft Presidio, Pydantic, and ChromaDB**. It ingests bank and credit card statements directly via the Gmail API, models transactions and insurance schedules into a local DuckDB Star Schema, and answers natural-language questions across spending analytics and health insurance policies—without sending sensitive financial documents to external cloud APIs.

---

## ✨ End-to-End Capabilities

- **Automated Gmail OAuth2 Ingestion (`src/ingestion/gmail_fetcher.py`):** Authenticates locally via `gmail.readonly` OAuth2, filters bank statement emails, tracks processed message IDs (`processed_emails.json`) for idempotency, and downloads encrypted PDF attachments.
- **Layout-Aware Multi-Account PDF Parser (`src/ingestion/statement_parser.py`):** Unlocks password-protected Axis Bank Credit Card, Savings (*One Glance*), and Auto Loan statements using PyMuPDF coordinate clustering and visual row reconstruction.
- **Dual-Mode Presidio PII Guardrails (`src/privacy/pii_masking.py`):**
  - *Policy Mode (`mask_sensitive_data`):* Two-pass redaction masking Indian PAN, Aadhaar, mobile numbers, street addresses, and person names while preserving INR coverage figures.
  - *Statement Mode (`mask_statement_description`):* Redacts UPI handles, bank account numbers, and 12-digit transaction reference IDs while keeping clean payee/merchant names intact for *"Who did I pay?"* lookups.
- **DuckDB Dimensional Warehouse (`src/warehouse/warehouse.py`):** Models parsed transactions and validated policy schedules into a local Star Schema (`fact_transactions`, `dim_account`, `dim_date`, `dim_policy`) using SHA-256 `txn_hash` primary keys for deterministic deduplication across overlapping statement cycles.
- **LangGraph Intent Router & Zero-Hallucination Analytics (`src/agent/` & `src/insurance/`):** Uses local `llama3.2:3b` in JSON mode to classify 8 financial/insurance intents and routes queries to:
  1. **Deterministic Pandas & SQL Analytics (`ai_finance_agent.py`)** for totals, monthly trends, category breakdowns, month-over-month comparisons, and grouped UPI payee lookups.
  2. **Pydantic-Validated Schedule Lookups (`policy_extractor.py`)** for exact Family Floater sum insured rollups (`Base + Booster+ + Safeguard+`), expiry dates, and gross premiums.
  3. **Table-Aware Insurance RAG (`insurance_rag.py`)** backed by `nomic-embed-text` and ChromaDB for open-ended policy exclusions, waiting periods, and cashless network clauses with page citations.
- **Automated Evals & SQL Reconciliation (`evals/run_evals.py`):** Benchmarks PII redaction guardrails, synthetic finance calculations, Pydantic validation rules, live DuckDB SQL-to-agent reconciliation, and `llama3.2:3b` intent routing accuracy (`17/17 — 100%`).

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
```

---

## Project Structure

---

## Project Structure

```text



personal-finance-ai-agent/
├── .github/
│   └── workflows/
│       └── tests.yml               # CI workflow running pytest & offline evals
├── src/
│   ├── ingestion/
│   │   ├── gmail_fetcher.py        # OAuth2 Gmail statement downloader
│   │   └── statement_parser.py     # PyMuPDF Credit Card, Savings & Loan parser
│   ├── warehouse/
│   │   ├── warehouse.py            # DuckDB Star Schema DDL, upserts & SQL queries
│   │   └── statement_loader.py     # Unified DataFrame loader for UI & LangGraph
│   ├── privacy/
│   │   └── pii_masking.py          # Dual-mode Presidio + custom Indian PII recognizers
│   ├── insurance/
│   │   ├── policy_extractor.py     # Pydantic schedule schema & dynamic table parser
│   │   └── insurance_rag.py        # Hybrid keyword + semantic ChromaDB RAG pipeline
│   └── agent/
│       ├── llm_service.py          # Ollama llama3.2:3b JSON intent classifier
│       ├── expense_analyzer.py     # Data cleaning & Pandas aggregation helpers
│       ├── ai_finance_agent.py     # Deterministic finance & UPI payee query engine
│       └── agent_graph.py          # LangGraph StateGraph orchestrator
├── evals/
│   ├── golden_cases.json           # 100% synthetic guardrail & routing test cases
│   └── run_evals.py                # Offline + DuckDB SQL recon + live Ollama evals
├── tests/
│   ├── test_agent_graph.py
│   ├── test_expense_analyzer.py
│   ├── test_insurance_rag.py
│   ├── test_pii_masking.py
│   └── test_policy_extractor.py
├── app.py                          # Streamlit Dashboard, Document Upload & AI Assistant
├── pyproject.toml                  # Pytest pythonpath configuration
├── requirements.txt                # Project dependencies
└── .gitignore                      # Excludes local DBs, PDFs, OAuth tokens & .env
```





🗄️ DuckDB Star Schema (finance.duckdb)


Table	Type	Key Columns	Purpose
fact_transactions
	Fact	txn_hash (PK), account_key (FK), date_key (FK), txn_date, description, clean_payee, category, txn_type, amount	Deduplicated debit/credit ledger across all accounts
dim_account
	Dimension	account_key (PK), bank, account_type, statement_period, due_date, latest_due_or_balance, minimum_due	Tracks bank accounts, credit card dues, and loan balances
dim_date
	Dimension	date_key (PK), full_date, year, quarter, month, month_name, day_of_week	Calendar hierarchy for fast time-series rollups
dim_policy
	Dimension	policy_key (PK), product_name, plan_type, policy_expiry_date, base_sum_insured, total_sum_insured, insured_member_count	Stores Pydantic-validated health insurance schedul




🚀 End-to-End Setup & Usage


1. Clone & Install Dependencies

```bash
git clone https://github.com<YOUR_GITHUB_USERNAME>/personal-finance-ai-agent.git
cd personal-finance-ai-agent

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

2. Configure Local Ollama Models

Download and start Ollama, then pull the local chat and embedding models:
```bash
ollama pull llama3.2:3b
ollama pull nomic-embed-text
ollama serve
```

3. Configure Environment & Gmail OAuth2 (Optional for Auto-Sync)

Create a .env file in the project root for password-protected PDF statements:
```env
AXIS_PDF_PASSWORD=your_statement_password
```
To enable one-click Sync Axis Statements from Gmail:
1. Enable the Gmail API in Google Cloud Console.
2. Create an OAuth 2.0 Desktop Client ID, download the JSON file as credentials.json, and place it in the project root.
3. Run python src/ingestion/gmail_fetcher.py once to complete browser consent and generate token.json.

4. Launch the Streamlit Application

```bash
streamlit run app.py
```
• Dashboard: View latest monthly spend, live Credit Card outstanding from DuckDB, indexed insurance chunks, monthly spend trends, and category bar charts.
• Upload Documents: Upload CSV/Excel expense sheets or health insurance PDFs for table-aware ChromaDB indexing and Pydantic schedule validation.
• AI Assistant: Ask natural-language questions across all data sources:
	• "Who did I pay in November 2026?"
	• "How much did I spend on Food & Groceries?"
	• "Compare October and November 2026 expenses."
	• "What is my total family floater sum insured?"
	• "Does my policy cover air ambulance or pre-existing diseases?"

🧪 Running Tests & Evaluation Benchmarks

```bash
# 1. Run unit tests (offline, mocked LLM/ChromaDB)
pytest -v

# 2. Run offline guardrails, synthetic math & local DuckDB SQL reconciliation
python evals/run_evals.py

# 3. Run full end-to-end evals including live Ollama intent classification
python evals/run_evals.py --live
```
