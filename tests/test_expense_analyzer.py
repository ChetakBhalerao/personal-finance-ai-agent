import pandas as pd
import pytest

from expense_analyzer import (
    get_category_expenses,
    get_monthly_expenses,
    prepare_expenses,
)


@pytest.fixture
def sample_expenses_df():
    return pd.DataFrame({
        "  Date ": ["2026-08-05", "2026-08-20", "2026-09-10", "invalid-date", "2026-09-15"],
        "Category": [" food ", "TRAVEL", "Food", "Shopping", "Utilities"],
        "Amount": [500, 1500, 750, 1000, -200],  # negative and invalid date should drop
    })


def test_prepare_expenses_cleans_and_filters(sample_expenses_df):
    cleaned = prepare_expenses(sample_expenses_df)

    assert list(cleaned.columns) == ["Date", "Category", "Amount", "Description"]
    assert len(cleaned) == 3
    assert set(cleaned["Category"]) == {"Food", "Travel"}


def test_prepare_expenses_raises_on_missing_columns():
    bad_df = pd.DataFrame({"Date": ["2026-08-01"], "Amount": [100]})
    with pytest.raises(ValueError, match="Missing required columns"):
        prepare_expenses(bad_df)


def test_get_monthly_and_category_expenses(sample_expenses_df):
    monthly = get_monthly_expenses(sample_expenses_df)
    assert dict(zip(monthly["Month"], monthly["Amount"])) == {
        "2026-08": 2000.0,
        "2026-09": 750.0,
    }

    by_category = get_category_expenses(sample_expenses_df)
    assert by_category.iloc[0]["Category"] == "Travel"
    assert by_category.iloc[0]["Amount"] == 1500.0
