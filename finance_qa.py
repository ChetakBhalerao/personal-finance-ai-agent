import pandas as pd
from expense_analyzer import prepare_expenses


def answer_finance_question(question, df):
    """Answer common financial questions using expense data."""
    if df is None or df.empty:
        return "Please upload an expense Excel file first."

    data = prepare_expenses(df)
    question = question.lower().strip()

    if data.empty:
        return "No valid expense transactions were found."

    # Calculate total spending
    if "total" in question and ("expense" in question or "spend" in question):
        total = data["Amount"].sum()
        return f"Your total expenses are ₹{total:,.2f}."

    # Calculate last month's spending
    if "last month" in question:
        last_month = pd.Timestamp.today().to_period("M") - 1
        filtered = data[data["Date"].dt.to_period("M") == last_month]
        total = filtered["Amount"].sum()
        return (
            f"Your expenses for {last_month} "
            f"were ₹{total:,.2f}."
        )

    # Identify highest spending category
    if "highest" in question or "top category" in question:
        category_totals = (
            data.groupby("Category")["Amount"]
            .sum()
            .sort_values(ascending=False)
        )
        if category_totals.empty:
            return "No category data is available."

        category = category_totals.index[0]
        amount = category_totals.iloc[0]
        return (
            f"Your highest spending category is "
            f"{category}, with expenses of ₹{amount:,.2f}."
        )

    # Spending by category
    categories = data["Category"].dropna().unique()
    for category in categories:
        if str(category).lower() in question:
            filtered = data[
                data["Category"].str.lower() == str(category).lower()
            ]
            total = filtered["Amount"].sum()
            return (
                f"Your total spending on {category} "
                f"is ₹{total:,.2f}."
            )

    return (
        "I can currently answer questions about total expenses, "
        "last month's spending, highest spending category, "
        "and spending by category."
    )
