import json
from pathlib import Path

from typing import Optional
import pandas as pd
from warehouse import query_warehouse_expenses
STATEMENTS_STORE_PATH = Path("./structured_statements.json")


def load_statements_summary() -> dict:
    """Return flattened debit expenses DataFrame and latest credit card due from structured_statements.json."""
    if not STATEMENTS_STORE_PATH.exists():
        return {"df": pd.DataFrame(), "cc_outstanding": 0.0, "statement_count": 0}

    raw = json.loads(STATEMENTS_STORE_PATH.read_text(encoding="utf-8"))
    rows = []
    latest_cc_due = 0.0

    for stmt in raw:
        if stmt.get("account_type") == "CREDIT_CARD":
            due = float(stmt.get("total_due_or_closing_balance") or 0.0)
            if due > 0:
                latest_cc_due = due

        for txn in stmt.get("transactions", []):
            # Count DEBIT outflows as expenses; exclude internal Credit Card bill payments to avoid double counting
            if txn.get("txn_type") == "DEBIT" and txn.get("category") != "Credit Card Payment":
                rows.append({
                    "Date": txn["date"],
                    "Category": txn["category"],
                    "Amount": float(txn["amount"]),
                    "Description": txn.get("description", ""),
                    "Source": f"{stmt['bank'].upper()} {stmt['account_type']}",
                })

    df = pd.DataFrame(rows)
    if not df.empty:
        df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
        df = df.dropna(subset=["Date"])

    return {
        "df": df,
        "cc_outstanding": latest_cc_due,
        "statement_count": len(raw),
    }


def get_combined_expense_df(uploaded_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Combine manually uploaded CSV/Excel expenses with parsed bank/card statements."""
    stmt_df = load_statements_summary()["df"]
    frames = []

    if uploaded_df is not None and not uploaded_df.empty:
        temp = uploaded_df.copy()
        if "Description" not in temp.columns:
            temp["Description"] = ""
        frames.append(temp)

    if not stmt_df.empty:
        frames.append(stmt_df[["Date", "Category", "Amount", "Description"]])

    if not frames:
        return pd.DataFrame(columns=["Date", "Category", "Amount", "Description"])

    return pd.concat(frames, ignore_index=True)
