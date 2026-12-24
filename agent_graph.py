from typing import Any, TypedDict
from langgraph.graph import END, START, StateGraph

from ai_finance_agent import ask_finance_agent
from insurance_rag import ask_insurance_question
from llm_service import understand_question
from insurance_rag import answer_structured_policy_question



class FinanceState(TypedDict):
    question: str
    df: Any
    intent: str
    classification: dict
    route_used: str
    answer: str


def insurance_rag_node(state: FinanceState):
    """Answer via validated Pydantic policy schedule first, falling back to ChromaDB RAG."""
    answer = answer_structured_policy_question(state["question"])
    return {
        "route_used": "Insurance Structured Store + ChromaDB RAG",
        "answer": answer,
    }

def classify_question(state: FinanceState):
    """Use Ollama to identify the question intent."""
    result = understand_question(state["question"])
    return {
        "intent": result.get("intent", "unknown"),
        "classification": result,
    }


def route_question(state: FinanceState):
    """Route to Expense Analytics (Pandas), Insurance RAG (ChromaDB), or fallback."""
    intent = state["intent"]
    expense_intents = {
        "monthly_expense",
        "last_month_expense",
        "total_expense",
        "highest_expense_month",
        "highest_category",
        "category_expense",
        "compare_months",
    }
    if intent in expense_intents:
        return "finance_calculation"
    if intent == "insurance_query":
        return "insurance_rag"
    return "unsupported"


def finance_calculation(state: FinanceState):
    """Execute the Pandas financial calculation."""
    df = state.get("df")
    if df is None or df.empty:
        return {
            "route_used": "Expense Analytics (Pandas)",
            "answer": "Please upload an expense CSV or Excel file first to analyze your expenses.",
        }

    answer = ask_finance_agent(
        state["question"],
        df,
        classification=state["classification"],
    )
    return {
        "route_used": "Expense Analytics (Pandas)",
        "answer": answer,
    }


def insurance_rag_node(state: FinanceState):
    """Retrieve relevant insurance chunks from ChromaDB and answer via Ollama."""
    answer = ask_insurance_question(state["question"])
    return {
        "route_used": "Insurance RAG (ChromaDB + Ollama)",
        "answer": answer,
    }


def unsupported_question(state: FinanceState):
    """Return a fallback message for unsupported intents."""
    return {
        "route_used": "Fallback",
        "answer": (
            "I can answer questions about your **expenses** (totals, categories, monthly trends, comparisons) "
            "or your **insurance policy** (sum insured, coverage, exclusions, policy schedule)."
        ),
    }


builder = StateGraph(FinanceState)

builder.add_node("classify", classify_question)
builder.add_node("finance_calculation", finance_calculation)
builder.add_node("insurance_rag", insurance_rag_node)
builder.add_node("unsupported", unsupported_question)

builder.add_edge(START, "classify")
builder.add_conditional_edges(
    "classify",
    route_question,
    {
        "finance_calculation": "finance_calculation",
        "insurance_rag": "insurance_rag",
        "unsupported": "unsupported",
    },
)
builder.add_edge("finance_calculation", END)
builder.add_edge("insurance_rag", END)
builder.add_edge("unsupported", END)

finance_graph = builder.compile()


def run_finance_agent(question, df=None):
    result = finance_graph.invoke({
        "question": question,
        "df": df,
        "intent": "",
        "classification": {},
        "route_used": "",
        "answer": "",
    })
    return result
