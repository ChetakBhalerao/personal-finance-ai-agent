import hashlib
import re
from pathlib import Path
from typing import List, Optional

import duckdb
import pandas as pd

DB_PATH = Path("./finance.duckdb")


def get_connection() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(str(DB_PATH))
    _init_schema(con)
    return con


def _init_schema(con: duckdb.DuckDBPyConnection) -> None:
    con.execute("""
        CREATE TABLE IF NOT EXISTS dim_account (
            account_key VARCHAR PRIMARY KEY,
            bank VARCHAR NOT NULL,
            account_type VARCHAR NOT NULL,
            source_file VARCHAR,
            statement_period VARCHAR,
            due_date VARCHAR,
            latest_due_or_balance DOUBLE DEFAULT 0.0,
            minimum_due DOUBLE,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS dim_date (
            date_key INTEGER PRIMARY KEY,
            full_date DATE NOT NULL,
            year INTEGER NOT NULL,
            quarter INTEGER NOT NULL,
            month INTEGER NOT NULL,
            month_name VARCHAR NOT NULL,
            day_of_week VARCHAR NOT NULL
        );

        CREATE TABLE IF NOT EXISTS fact_transactions (
            txn_hash VARCHAR PRIMARY KEY,
            account_key VARCHAR NOT NULL REFERENCES dim_account(account_key),
            date_key INTEGER NOT NULL REFERENCES dim_date(date_key),
            txn_date DATE NOT NULL,
            description VARCHAR NOT NULL,
            clean_payee VARCHAR NOT NULL,
            category VARCHAR NOT NULL,
            txn_type VARCHAR NOT NULL,
            amount DOUBLE NOT NULL
        );

        CREATE TABLE IF NOT EXISTS dim_policy (
            policy_key VARCHAR PRIMARY KEY,
            product_name VARCHAR,
            plan_type VARCHAR,
            policy_start_date VARCHAR,
            policy_expiry_date VARCHAR,
            base_sum_insured DOUBLE NOT NULL,
            total_sum_insured DOUBLE NOT NULL,
            gross_premium DOUBLE,
            insured_member_count INTEGER DEFAULT 1,
            addons_json VARCHAR,
            source_page INTEGER DEFAULT 1,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
    """)


def _extract_clean_payee(desc: str) -> str:
    text = str(desc).strip()
    if text.upper().startswith("UPI/") and text.count("/") >= 3:
        parts = [p.strip() for p in text.split("/")]
        if len(parts) >= 4 and parts[3]:
            return parts[3]
    return text


def _make_txn_hash(account_key: str, dt_iso: str, desc: str, txn_type: str, amount: float) -> str:
    payload = f"{account_key}|{dt_iso}|{desc.strip()}|{txn_type}|{amount:.2f}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def upsert_parsed_statements(statements: list) -> int:
    """Load ParsedStatement models into dim_account, dim_date, and fact_transactions."""
    if not statements:
        return 0

    con = get_connection()
    inserted_txns = 0

    for stmt in statements:
        bank = stmt.bank.upper()
        acct_type = stmt.account_type
        account_key = f"{bank}_{acct_type}"

        con.execute(
            """
            INSERT INTO dim_account (
                account_key, bank, account_type, source_file,
                statement_period, due_date, latest_due_or_balance, minimum_due, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, now())
            ON CONFLICT (account_key) DO UPDATE SET
                source_file = EXCLUDED.source_file,
                statement_period = COALESCE(EXCLUDED.statement_period, dim_account.statement_period),
                due_date = COALESCE(EXCLUDED.due_date, dim_account.due_date),
                latest_due_or_balance = CASE
                    WHEN EXCLUDED.latest_due_or_balance > 0 THEN EXCLUDED.latest_due_or_balance
                    ELSE dim_account.latest_due_or_balance
                END,
                minimum_due = COALESCE(EXCLUDED.minimum_due, dim_account.minimum_due),
                updated_at = now()
            """,
            [
                account_key,
                bank,
                acct_type,
                stmt.source_file,
                stmt.statement_period,
                stmt.due_date,
                float(stmt.total_due_or_closing_balance or 0.0),
                stmt.minimum_due,
            ],
        )

        for txn in stmt.transactions:
            parsed_dt = pd.to_datetime(txn.date, dayfirst=True, errors="coerce")
            if pd.isna(parsed_dt):
                continue

            dt_date = parsed_dt.date()
            date_key = int(parsed_dt.strftime("%Y%m%d"))

            con.execute(
                """
                INSERT OR IGNORE INTO dim_date (
                    date_key, full_date, year, quarter, month, month_name, day_of_week
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    date_key,
                    dt_date,
                    int(parsed_dt.year),
                    int(parsed_dt.quarter),
                    int(parsed_dt.month),
                    parsed_dt.strftime("%B"),
                    parsed_dt.strftime("%A"),
                ],
            )

            amt = float(txn.amount)
            txn_hash = _make_txn_hash(account_key, dt_date.isoformat(), txn.description, txn.txn_type, amt)
            clean_payee = _extract_clean_payee(txn.description)

            before_count = con.execute("SELECT COUNT(*) FROM fact_transactions").fetchone()[0]
            con.execute(
                """
                INSERT OR IGNORE INTO fact_transactions (
                    txn_hash, account_key, date_key, txn_date,
                    description, clean_payee, category, txn_type, amount
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    txn_hash,
                    account_key,
                    date_key,
                    dt_date,
                    txn.description,
                    clean_payee,
                    txn.category,
                    txn.txn_type,
                    amt,
                ],
            )
            after_count = con.execute("SELECT COUNT(*) FROM fact_transactions").fetchone()[0]
            inserted_txns += (after_count - before_count)

    con.close()
    return inserted_txns


def upsert_policy_schedule(policy) -> None:
    """Persist validated InsurancePolicySchema into dim_policy."""
    con = get_connection()
    policy_key = re.sub(r"\W+", "_", (policy.product_name or "DEFAULT_POLICY").upper()).strip("_")
    addons_json = "[" + ", ".join(a.model_dump_json() for a in policy.addons) + "]"

    con.execute(
        """
        INSERT INTO dim_policy (
            policy_key, product_name, plan_type, policy_start_date, policy_expiry_date,
            base_sum_insured, total_sum_insured, gross_premium, insured_member_count,
            addons_json, source_page, updated_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, now())
        ON CONFLICT (policy_key) DO UPDATE SET
            plan_type = EXCLUDED.plan_type,
            policy_start_date = EXCLUDED.policy_start_date,
            policy_expiry_date = EXCLUDED.policy_expiry_date,
            base_sum_insured = EXCLUDED.base_sum_insured,
            total_sum_insured = EXCLUDED.total_sum_insured,
            gross_premium = EXCLUDED.gross_premium,
            insured_member_count = EXCLUDED.insured_member_count,
            addons_json = EXCLUDED.addons_json,
            source_page = EXCLUDED.source_page,
            updated_at = now()
        """,
        [
            policy_key,
            policy.product_name,
            policy.plan_type,
            policy.policy_start_date,
            policy.policy_expiry_date,
            float(policy.base_sum_insured),
            float(policy.total_sum_insured or policy.base_sum_insured),
            policy.gross_premium,
            int(policy.insured_member_count),
            addons_json,
            int(policy.source_page),
        ],
    )
    con.close()


def query_warehouse_expenses() -> dict:
    """Query Star Schema for all expense outflows and latest Credit Card outstanding."""
    if not DB_PATH.exists():
        return {"df": pd.DataFrame(), "cc_outstanding": 0.0, "account_count": 0}

    con = get_connection()
    df = con.execute("""
        SELECT
            f.txn_date AS Date,
            f.category AS Category,
            f.amount AS Amount,
            f.description AS Description,
            f.clean_payee AS CleanPayee,
            a.bank || ' ' || a.account_type AS Source
        FROM fact_transactions f
        JOIN dim_account a ON f.account_key = a.account_key
        WHERE f.txn_type = 'DEBIT'
          AND f.category <> 'Credit Card Payment'
        ORDER BY f.txn_date
    """).df()

    cc_row = con.execute("""
        SELECT COALESCE(SUM(latest_due_or_balance), 0.0)
        FROM dim_account
        WHERE account_type = 'CREDIT_CARD'
    """).fetchone()
    cc_outstanding = float(cc_row[0]) if cc_row else 0.0

    acct_count = con.execute("SELECT COUNT(*) FROM dim_account").fetchone()[0]
    con.close()

    if not df.empty:
        df["Date"] = pd.to_datetime(df["Date"])

    return {
        "df": df,
        "cc_outstanding": cc_outstanding,
        "account_count": int(acct_count),
    }
