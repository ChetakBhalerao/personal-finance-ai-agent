import pandas as pd


def prepare_expenses(df):
    """Validate and prepare expense transactions while preserving optional Description."""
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
            "description": "Description",
        }
    )

    required_columns = {"Date", "Category", "Amount"}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing required columns: {', '.join(sorted(missing))}"
        )

    # Preserve Description if present, otherwise default to empty string
    if "Description" in df.columns:
        df["Description"] = df["Description"].fillna("").astype(str).str.strip()
    else:
        df["Description"] = ""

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
    """Calculate expenses for the latest available month in the dataset."""
    df = prepare_expenses(df)
    if df.empty:
        return 0.0
    latest_month = df["Date"].max().to_period("M")
    monthly_df = df[df["Date"].dt.to_period("M") == latest_month]
    return monthly_df["Amount"].sum()
