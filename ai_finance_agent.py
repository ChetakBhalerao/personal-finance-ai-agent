import pandas as pd
from llm_service import understand_question
from expense_analyzer import prepare_expenses


def ask_finance_agent(question, df, classification=None):
    data = prepare_expenses(df)
    if data.empty:
        return "No valid expense data found."
    #reuse the classification from Langgraph when available, otherwise classify the question
    if classification is not None:
        result = classification
    else:
        # LLM understands the question
        result = understand_question(question)
    intent = result.get("intent")
    category = result.get("category")
    month = result.get("month")
    year = result.get("year")

    # Python calculates the answer
    if intent == "highest_expense_month":
        monthly_totals = (
            data.groupby(data["Date"].dt.to_period("M"))["Amount"]
            .sum()
            .sort_values(ascending=False)
        )
        if monthly_totals.empty:
            return "No expense data available to determine the highest expense month."

        highest_month = monthly_totals.index[0]
        highest_amount = monthly_totals.iloc[0]
        month_name = pd.Timestamp(highest_month.start_time).strftime("%B %Y")

        return (
            f"The month with the highest expenses is {month_name} "
            f"with a total of ₹{highest_amount:,.2f}."
        )
    elif intent in ("compare_months", "compare months"):
        try:
            month1 = int(result.get("month1"))
            month2 = int(result.get("month2"))

            year1 = result.get("year1")
            year2 = result.get("year2")
            current_year = pd.Timestamp.today().year

            year1 = int(year1) if year1 is not None else current_year
            year2 = int(year2) if year2 is not None else current_year

            if not (1 <= month1 <= 12 and 1 <= month2 <= 12):
                return "Please provide two valid months."

            if not (1900 <= year1 <= 2100 and 1900 <= year2 <= 2100):
                return "Please provide valid years."
        except (TypeError, ValueError):
            return "Please specify two months to compare."

        first = data[
            (data["Date"].dt.month == month1)
            & (data["Date"].dt.year == year1)
        ]
        second = data[
            (data["Date"].dt.month == month2)
            & (data["Date"].dt.year == year2)
        ]

        # Optional category filter
        if isinstance(category, str) and category.strip():
            category_name = category.strip().casefold()
            first = first[
                first["Category"].astype(str).str.strip().str.casefold()
                == category_name
            ]
            second = second[
                second["Category"].astype(str).str.strip().str.casefold()
                == category_name
            ]

        if first.empty or second.empty:
            return (
                "I couldn't find matching transactions for both periods. "
                "Please check the uploaded data."
            )

        total1 = first["Amount"].sum()
        total2 = second["Amount"].sum()

        difference = total2 - total1
        percentage = (
            (difference / total1) * 100
            if total1 != 0
            else None
        )

        name1 = pd.Timestamp(year=year1, month=month1, day=1).strftime("%B %Y")
        name2 = pd.Timestamp(year=year2, month=month2, day=1).strftime("%B %Y")

        scope = (
            f"{category.strip()} expenses"
            if isinstance(category, str) and category.strip()
            else "expenses"
        )

        if difference > 0:
            trend = "increased"
        elif difference < 0:
            trend = "decreased"
        else:
            trend = "remained unchanged"

        answer = (
            f"{scope.capitalize()} comparison:\n\n"
            f"- {name1}: ₹{total1:,.2f}\n"
            f"- {name2}: ₹{total2:,.2f}\n"
            f"- Difference: ₹{abs(difference):,.2f}\n"
            f"- Spending {trend}"
        )

        if percentage is not None:
            answer += f" by {abs(percentage):.2f}%."
        else:
            answer += "."

        return answer


    elif intent == "monthly_expense":
        try:
            month = int(month)
            if not 1 <= month <= 12:
                return "Please specify a valid month."

            if year is None:
                year = pd.Timestamp.today().year
            else:
                year = int(year)

            if not 1900 <= year <= 2100:
                return "Please specify a valid year."
        except (TypeError, ValueError):
            return "Please specify a valid month and year."

        filtered = data[
            (data["Date"].dt.month == month) & (data["Date"].dt.year == year)
        ]

        if isinstance(category, str) and category.strip():
            filtered = filtered[
                filtered["Category"].astype(str).str.casefold()
                == category.strip().casefold()
            ]

        total = filtered["Amount"].sum()
        month_name = pd.Timestamp(year=year, month=month, day=1).strftime("%B")
        category_label = (
            f" for {category.strip()}"
            if isinstance(category, str) and category.strip()
            else ""
        )

        return (
            f"Your expenses{category_label} in {month_name} {year} "
            f"were ₹{total:,.2f}."
        )

    elif intent == "last_month_expense":
        last_month = pd.Timestamp.today().to_period("M") - 1
        filtered = data[data["Date"].dt.to_period("M") == last_month]
        total = filtered["Amount"].sum()
        return (
            f"Your expenses for {last_month} "
            f"were ₹{total:,.2f}."
        )

    elif intent == "total_expense":
        total = data["Amount"].sum()
        return f"Your total expenses are ₹{total:,.2f}."

    elif intent == "highest_category":
        totals = (
            data.groupby("Category")["Amount"]
            .sum()
            .sort_values(ascending=False)
        )
        if totals.empty:
            return "No category data available."

        return (
            f"Your highest spending category is "
            f"{totals.index[0]} with ₹{totals.iloc[0]:,.2f}."
        )

    elif intent == "category_expense":
        if not isinstance(category, str) or not category.strip():
            return "Please specify an expense category."

        filtered = data[
            data["Category"]
            .astype(str)
            .str.casefold()
            == category.strip().casefold()
        ]
        if filtered.empty:
            return f"No expenses found for category '{category}'."

        total = filtered["Amount"].sum()
        return (
            f"Your total spending on {category} "
            f"is ₹{total:,.2f}."
        )

    else:
        return (
            "I couldn't understand that question yet. "
            "Try asking about total expenses, last month's "
            "expenses, or spending by category."
        )
