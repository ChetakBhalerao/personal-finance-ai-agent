import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
for pkg in ("", "src", "src/ingestion", "src/warehouse", "src/privacy", "src/insurance", "src/agent"):
    sys.path.insert(0, str(ROOT_DIR / pkg))


import pandas as pd
from pydantic import ValidationError

from ai_finance_agent import ask_finance_agent
from pii_masking import mask_sensitive_data, mask_statement_description
from policy_extractor import InsurancePolicySchema


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame([
        {"Date": "2026-10-10", "Category": "Shopping", "Amount": 3000.0, "Description": "AMAZON PAY INDIA"},
        {"Date": "2026-11-05", "Category": "Transfers / UPI", "Amount": 950.0, "Description": "UPI/P2A/[MASKED_ACCOUNT]/ANITA DESHMUKH/UPI/HDFC"},
        {"Date": "2026-11-12", "Category": "Transfers / UPI", "Amount": 500.0, "Description": "UPI/P2A/[MASKED_ACCOUNT]/ANITA DESHMUKH/Paymen/HDFC"},
        {"Date": "2026-11-20", "Category": "Food & Groceries", "Amount": 3200.0, "Description": "SWIGGY INSTAMART"},
    ])


def run_offline_evals(cases: dict) -> tuple[int, int]:
    passed = 0
    total = 0

    print("=== 1. PII Guardrail Evals (Synthetic) ===")
    for case in cases["pii_cases"]:
        total += 1
        fn = mask_statement_description if case["mode"] == "statement" else mask_sensitive_data
        out = fn(case["input"])
        ok = all(s in out for s in case["must_contain"]) and all(s not in out for s in case["must_not_contain"])
        print(f"  [{'PASS' if ok else 'FAIL'}] {case['name']}")
        if not ok:
            print(f"         Output: {out}")
        passed += int(ok)

    print("\n=== 2. Deterministic Finance & Payee Evals (Synthetic) ===")
    df = _sample_df()
    for case in cases["finance_math_cases"]:
        total += 1
        ans = ask_finance_agent("eval query", df, classification=case["classification"])
        ok = all(sub in ans for sub in case["expected_substrings"])
        print(f"  [{'PASS' if ok else 'FAIL'}] {case['name']}")
        if not ok:
            print(f"         Answer: {ans}")
        passed += int(ok)

    print("\n=== 3. Pydantic Policy Validation Evals ===")
    total += 1
    valid_policy = InsurancePolicySchema(
        product_name="ReAssure 2.0",
        plan_type="Family Floater",
        base_sum_insured="INR 10,00,000",
        addons=[{"name": "Booster+", "amount": "10,00,000"}, {"name": "Safeguard+", "amount": "56,600"}],
        insured_member_count=3,
        source_page=3,
    )
    ok_valid = valid_policy.total_sum_insured == 2056600.0
    print(f"  [{'PASS' if ok_valid else 'FAIL'}] family_floater_sum_insured_rollup (₹{valid_policy.total_sum_insured:,.0f})")
    passed += int(ok_valid)

    total += 1
    try:
        InsurancePolicySchema(base_sum_insured=1000000, total_sum_insured=500000)
        ok_reject = False
    except ValidationError:
        ok_reject = True
    print(f"  [{'PASS' if ok_reject else 'FAIL'}] reject_total_less_than_base")
    passed += int(ok_reject)

    return passed, total


def run_dynamic_warehouse_eval() -> tuple[int, int]:
    """Dynamically compute ground truth from local finance.duckdb and verify agent output."""
    from warehouse import DB_PATH, get_connection, query_warehouse_expenses

    if not DB_PATH.exists():
        print("\n=== 4. Dynamic Warehouse Recon Evals (Skipped: finance.duckdb not found) ===")
        return 0, 0

    print("\n=== 4. Dynamic Warehouse Recon Evals (Live SQL Ground Truth) ===")
    wh = query_warehouse_expenses()
    df = wh["df"]
    if df.empty:
        print("  [SKIP] finance.duckdb has no debit transactions yet.")
        return 0, 0

    con = get_connection()
    passed = 0
    total = 0

    # Recon 1: Total expenses across all synced statements matches SQL SUM()
    total += 1
    sql_total = con.execute("""
        SELECT COALESCE(SUM(amount), 0.0)
        FROM fact_transactions
        WHERE txn_type = 'DEBIT' AND category <> 'Credit Card Payment'
    """).fetchone()[0]
    expected_total_str = f"₹{sql_total:,.2f}"
    ans_total = ask_finance_agent("total", df, classification={"intent": "total_expense"})
    ok_total = expected_total_str in ans_total
    print(f"  [{'PASS' if ok_total else 'FAIL'}] dynamic_total_expense == {expected_total_str}")
    passed += int(ok_total)

    # Recon 2: Top payee in the latest month matches SQL GROUP BY clean_payee
    latest_row = con.execute("""
        SELECT d.year, d.month, d.month_name
        FROM fact_transactions f
        JOIN dim_date d ON f.date_key = d.date_key
        WHERE f.txn_type = 'DEBIT' AND f.category <> 'Credit Card Payment'
        ORDER BY f.txn_date DESC
        LIMIT 1
    """).fetchone()

    if latest_row:
        yr, mo, mo_name = latest_row
        top_payee_row = con.execute("""
            SELECT f.clean_payee, COUNT(*) AS cnt, SUM(f.amount) AS total
            FROM fact_transactions f
            JOIN dim_date d ON f.date_key = d.date_key
            WHERE d.year = ? AND d.month = ?
              AND f.txn_type = 'DEBIT' AND f.category <> 'Credit Card Payment'
            GROUP BY 1
            ORDER BY 3 DESC
            LIMIT 1
        """, [yr, mo]).fetchone()

        if top_payee_row:
            total += 1
            payee_name, txn_cnt, payee_sum = top_payee_row
            expected_payee_str = f"₹{payee_sum:,.2f} ({int(txn_cnt)} txn)"
            ans_payee = ask_finance_agent(
                "who did I pay",
                df,
                classification={"intent": "payee_lookup", "month": mo, "year": yr, "payee": None},
            )
            ok_payee = (payee_name in ans_payee) and (expected_payee_str in ans_payee)
            print(f"  [{'PASS' if ok_payee else 'FAIL'}] dynamic_top_payee_{mo_name}_{yr} == {expected_payee_str}")
            passed += int(ok_payee)

    con.close()
    return passed, total


def run_live_llm_evals(cases: dict) -> tuple[int, int]:
    from llm_service import understand_question

    passed = 0
    total = 0
    print("\n=== 5. Live Ollama Intent Routing Evals (llama3.2:3b) ===")
    for case in cases["intent_routing_cases"]:
        total += 1
        res = understand_question(case["question"])
        got = res.get("intent")
        ok = got == case["expected_intent"]
        print(f"  [{'PASS' if ok else 'FAIL'}] '{case['question']}' -> expected={case['expected_intent']}, got={got}")
        passed += int(ok)
    return passed, total


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="Also run live Ollama intent classification evals")
    args = parser.parse_args()

    golden = json.loads((Path(__file__).parent / "golden_cases.json").read_text(encoding="utf-8"))
    p_off, t_off = run_offline_evals(golden)
    p_wh, t_wh = run_dynamic_warehouse_eval()

    p_live, t_live = (0, 0)
    if args.live:
        p_live, t_live = run_live_llm_evals(golden)

    total_passed = p_off + p_wh + p_live
    total_cases = t_off + t_wh + t_live
    pct = (total_passed / total_cases) * 100 if total_cases else 0.0
    print(f"\nSummary: {total_passed}/{total_cases} passed ({pct:.1f}%)")
    sys.exit(0 if total_passed == total_cases else 1)
