import pandas as pd


def prepare_expenses(df):
    """Validate and prepare expense transactions."""
    df = df.copy()
    # Normalize column names
    df.columns = (
        df.columns
        .astype(str)
        .str.strip()
        .str.replace(r"\s+", "", regex=True)
        .str.lower()
    )

    # Map column names to standard names
    df = df.rename(
        columns={
            "date": "Date",
            "category": "Category",
            "amount": "Amount",
        }
    )

    required_columns = {"Date", "Category", "Amount"}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing required columns: {', '.join(sorted(missing))}"
        )

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce")
    df = df.dropna(subset=["Date", "Amount"])
    # Normalize category names by stripping whitespace
    df["Category"] = (
        df["Category"]
        .fillna("Uncategorized")
        .astype(str)
        .str.title()
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )
    df = df[df["Amount"] > 0]
    return df


def get_monthly_expenses(df):
    """Calculate total expenses for each month."""
    df = prepare_expenses(df)
    df["Month"] = df["Date"].dt.to_period("M").astype(str)
    return (
        df.groupby("Month", as_index=False)["Amount"]
        .sum()
        .sort_values("Month")
    )


def get_category_expenses(df):
    """Calculate total expenses by category."""
    df = prepare_expenses(df)
    return (
        df.groupby("Category", as_index=False)["Amount"]
        .sum()
        .sort_values("Amount", ascending=False)
    )


def get_last_month_expenses(df):
    """Calculate expenses for the previous calendar month."""
    df = prepare_expenses(df)
    today = pd.Timestamp.today()
    last_month = today.to_period("M") - 1
    monthly_df = df[df["Date"].dt.to_period("M") == last_month]
    return monthly_df["Amount"].sum()
