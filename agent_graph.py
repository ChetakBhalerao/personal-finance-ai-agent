from typing import Any, TypedDict
from langgraph.graph import END, START, StateGraph

from ai_finance_agent import ask_finance_agent
from llm_service import understand_question


class FinanceState(TypedDict):
    question: str
    df: Any
    intent: str
    classification: dict
    answer: str


def classify_question(state: FinanceState):
    """Use Ollama to identify the question intent."""
    result = understand_question(state["question"])
    return {
        "intent": result.get("intent", "unknown"),
        "classification": result
    }


def route_question(state: FinanceState):
    """Select the correct financial calculation path."""
    intent = state["intent"]
    supported_intents = {
        "monthly_expense",
        "last_month_expense",
        "total_expense",
        "highest_expense_month",
        "highest_category",
        "category_expense",
        "compare_months",
    }
    if intent in supported_intents:
        return "finance_calculation"
    return "unsupported"


def finance_calculation(state: FinanceState):
    """Execute the financial calculation."""
    answer = ask_finance_agent(state["question"], state["df"],classification=state["classification"])
    return {"answer": answer}


def unsupported_question(state: FinanceState):
    """Return a fallback message for unsupported intents."""
    return {
        "answer": (
            "I can currently answer questions about "
            "expenses, categories, and monthly comparisons."
        )
    }


builder = StateGraph(FinanceState)

builder.add_node("classify", classify_question)
builder.add_node("finance_calculation", finance_calculation)
builder.add_node("unsupported", unsupported_question)

builder.add_edge(START, "classify")
builder.add_conditional_edges(
    "classify",
    route_question,
    {
        "finance_calculation": "finance_calculation",
        "unsupported": "unsupported",
    },
)
builder.add_edge("finance_calculation", END)
builder.add_edge("unsupported", END)

finance_graph = builder.compile()


def run_finance_agent(question, df):
    result = finance_graph.invoke({
        "question": question,
        "df": df,
        "intent": "",
        "classification": {},
        "answer": "",
    })
    return result["answer"]
