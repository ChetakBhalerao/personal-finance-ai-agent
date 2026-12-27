import pandas as pd
import pytest

import agent_graph


@pytest.fixture
def expense_df():
    return pd.DataFrame({
        "Date": ["2026-08-01", "2026-08-15", "2026-09-05"],
        "Category": ["Food", "Rent", "Food"],
        "Amount": [1200.0, 15000.0, 1800.0],
    })


def test_routes_expense_intent_to_pandas(monkeypatch, expense_df):
    monkeypatch.setattr(
        agent_graph,
        "understand_question",
        lambda q: {
            "intent": "monthly_expense",
            "month": 8,
            "year": 2026,
            "category": None,
        },
    )

    result = agent_graph.run_finance_agent("Expenses in August 2026?", df=expense_df)

    assert result["intent"] == "monthly_expense"
    assert result["route_used"] == "Expense Analytics (Pandas)"
    assert "16,200.00" in result["answer"]


def test_routes_insurance_intent_to_rag(monkeypatch):
    monkeypatch.setattr(
        agent_graph,
        "understand_question",
        lambda q: {"intent": "insurance_query", "month": None, "year": None, "category": None},
    )
    monkeypatch.setattr(
        agent_graph,
        "answer_structured_policy_question",
        lambda q: "- **Base Sum Insured:** INR 10,00,000 (Page 3)",
    )

    result = agent_graph.run_finance_agent("What is my sum insured?", df=None)

    assert result["intent"] == "insurance_query"
    assert result["route_used"] == "Insurance Structured Store + ChromaDB RAG"
    assert "10,00,000" in result["answer"]


def test_routes_unknown_intent_to_fallback(monkeypatch):
    monkeypatch.setattr(
        agent_graph,
        "understand_question",
        lambda q: {"intent": "unknown"},
    )

    result = agent_graph.run_finance_agent("Tell me a joke")

    assert result["route_used"] == "Fallback"
    assert "expenses" in result["answer"].lower()
