import json
import os
import re
from pathlib import Path
from typing import List, Literal, Optional, cast

import pymupdf
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from pii_masking import mask_statement_description
from warehouse import upsert_parsed_statements


load_dotenv()

STATEMENTS_STORE_PATH = Path("./structured_statements.json")


class StatementTransaction(BaseModel):
    date: str
    description: str
    amount: float
    txn_type: Literal["DEBIT", "CREDIT"]
    category: str = "Other"


class ParsedStatement(BaseModel):
    bank: str
    account_type: Literal["CREDIT_CARD", "SAVINGS", "LOAN"]
    source_file: str
    statement_period: Optional[str] = None
    due_date: Optional[str] = None
    total_due_or_closing_balance: float = 0.0
    minimum_due: Optional[float] = None
    total_debits: float = 0.0
    total_credits: float = 0.0
    transactions: List[StatementTransaction] = Field(default_factory=list)


def unlock_pdf(doc: pymupdf.Document, raw_password: str) -> bool:
    """Unlock encrypted PDF by testing exact, UPPERCASE, and lowercase variants."""
    if not doc.is_encrypted:
        return True
    cleaned = raw_password.strip()
    if not cleaned:
        return False
    for variant in dict.fromkeys([cleaned, cleaned.upper(), cleaned.lower()]):
        if doc.authenticate(variant):
            return True
    return False


def _clean_amt(text: str) -> float:
    if not text:
        return 0.0
    cleaned = re.sub(r"[^\d.]", "", str(text).replace(",", ""))
    return float(cleaned) if cleaned else 0.0


def _categorize(desc: str) -> str:
    d = desc.lower()
    if any(k in d for k in ["swiggy", "zomato", "restaurant", "cafe", "blinkit", "zepto", "bigbasket", "dmart"]):
        return "Food & Groceries"
    if any(k in d for k in ["medical", "medico", "pharmacy", "hospital", "apollo", "medplus", "clinic"]):
        return "Healthcare & Medical"
    if any(k in d for k in ["uber", "ola", "irctc", "makemytrip", "indigo", "petrol", "fuel", "shell", "hpcl", "bpcl"]):
        return "Travel & Fuel"
    if any(k in d for k in ["amazon", "flipkart", "myntra", "ajio", "decathlon"]):
        return "Shopping"
    if any(k in d for k in ["airtel", "jio", "bescom", "msedcl", "mngl", "electricity", "broadband", "billpay", "utilities"]):
        return "Bills & Utilities"
    if any(k in d for k in ["instalment", "emi", "loan", "pmnt rcvd", "_emi_"]):
        return "Loan EMI"
    if any(k in d for k in ["creditcard payment", "credit card", "mb payment"]):
        return "Credit Card Payment"
    if any(k in d for k in ["upi", "neft", "imps", "ach", "salary", "int.pd"]):
        return "Transfers / UPI"
    return "Other"


def _reconstruct_visual_lines(page: pymupdf.Page, y_tolerance: float = 3.0) -> List[str]:
    """Group PDF words by vertical Y-coordinate without merging tightly spaced (10pt) rows."""
    words = cast(List[tuple], page.get_text("words"))
    if not words:
        return []

    # Sort strictly by Y first, then X, and cluster within y_tolerance (avoids round() boundary jumps)
    words_sorted = sorted(words, key=lambda w: (float(w[1]), float(w[0])))
    lines: List[List[tuple]] = []
    current_line: List[tuple] = [words_sorted[0]]
    current_y = float(words_sorted[0][1])

    for w in words_sorted[1:]:
        word_y = float(w[1])
        if abs(word_y - current_y) <= y_tolerance:
            current_line.append(w)
        else:
            lines.append(sorted(current_line, key=lambda item: float(item[0])))
            current_line = [w]
            current_y = word_y
    lines.append(sorted(current_line, key=lambda item: float(item[0])))

    return [" ".join(str(item[4]) for item in line) for line in lines]


def _parse_credit_card(doc: pymupdf.Document, bank: str, filename: str) -> ParsedStatement:
    """Parse Axis Credit Card statement rows (10pt vertical spacing)."""
    visual_lines: List[str] = []
    for page in doc:
        visual_lines.extend(_reconstruct_visual_lines(page, y_tolerance=3.0))

    full_visual_text = "\n".join(visual_lines)
    txns: List[StatementTransaction] = []

    cc_row_regex = re.compile(
        r"^(\d{2}/\d{2}/\d{4})\s+(.+?)\s+([\d,]+\.\d{2})\s+(Dr|Cr)\b",
        re.IGNORECASE,
    )
    skip_prefixes = (
        "statement generation",
        "payment due date",
        "statement period",
        "previous balance",
        "total payment due",
        "minimum payment due",
    )

    for line in visual_lines:
        stripped = line.strip()
        if any(stripped.lower().startswith(p) for p in skip_prefixes):
            continue
        m = cc_row_regex.match(stripped)
        if not m:
            continue
        dt, desc, amt_str, flag = m.groups()
        amt = _clean_amt(amt_str)
        if amt <= 0:
            continue
        t_type = "CREDIT" if flag.lower() == "cr" else "DEBIT"
        txns.append(
            StatementTransaction(
                date=dt,
                description=desc.strip(),
                amount=amt,
                txn_type=t_type,
                category=_categorize(desc),
            )
        )

    due_amt = 0.0
    min_due = None
    due_date = None
    period = None

    period_m = re.search(r"(\d{2}/\d{2}/\d{4}\s*-\s*\d{2}/\d{2}/\d{4})", full_visual_text)
    if period_m:
        period = period_m.group(1)

    header_text = "\n".join(visual_lines[:25])
    header_dr = re.findall(r"\b([\d,]+\.\d{2})\s+Dr\b", header_text)
    if header_dr:
        due_amt = _clean_amt(header_dr[0])
        if len(header_dr) > 1:
            min_due = _clean_amt(header_dr[1])

    header_dates = re.findall(r"\b(\d{2}/\d{2}/\d{4})\b", header_text)
    if len(header_dates) >= 3:
        due_date = header_dates[2]

    total_debits = round(sum(t.amount for t in txns if t.txn_type == "DEBIT"), 2)
    total_credits = round(sum(t.amount for t in txns if t.txn_type == "CREDIT"), 2)

    return ParsedStatement(
        bank=bank,
        account_type="CREDIT_CARD",
        source_file=filename,
        statement_period=period,
        due_date=due_date,
        total_due_or_closing_balance=due_amt if due_amt > 0 else total_debits,
        minimum_due=min_due,
        total_debits=total_debits,
        total_credits=total_credits,
        transactions=txns,
    )


def _parse_loan_statement(doc: pymupdf.Document, bank: str, filename: str) -> ParsedStatement:
    """Parse Auto/Personal Loan schedule rows across all pages using visual line reconstruction."""
    txns: List[StatementTransaction] = []
    closing_bal = 0.0

    page1_text = cast(str, doc[0].get_text("text"))
    bal_m = re.search(r"Outstanding Balance\s*:\s*INR\s*([\d,]+\.\d{2})", page1_text, re.IGNORECASE)
    if bal_m:
        closing_bal = _clean_amt(bal_m.group(1))

    # Matches: DD-MM-YYYY DD-MM-YYYY <Particulars> <Increased_Amt> <Decreased_Amt>
    loan_row_re = re.compile(
        r"^(\d{2}-\d{2}-\d{4})\s+\d{2}-\d{2}-\d{4}\s+(.+?)\s+([\d,]+\.\d{2})\s+([\d,]+\.\d{2})$"
    )

    for page in doc:
        for line in _reconstruct_visual_lines(page, y_tolerance=3.5):
            m = loan_row_re.match(line.strip())
            if not m:
                continue
            dt, particulars, inc_str, dec_str = m.groups()
            inc_amt = _clean_amt(inc_str)
            dec_amt = _clean_amt(dec_str)

            if dec_amt > 0:
                txns.append(
                    StatementTransaction(
                        date=dt,
                        description=particulars.strip(),
                        amount=dec_amt,
                        txn_type="DEBIT",
                        category="Loan EMI",
                    )
                )
            elif inc_amt > 0:
                txns.append(
                    StatementTransaction(
                        date=dt,
                        description=particulars.strip(),
                        amount=inc_amt,
                        txn_type="CREDIT",
                        category="Loan Disbursal / Due",
                    )
                )

    total_debits = round(sum(t.amount for t in txns if t.txn_type == "DEBIT"), 2)
    total_credits = round(sum(t.amount for t in txns if t.txn_type == "CREDIT"), 2)

    return ParsedStatement(
        bank=bank,
        account_type="LOAN",
        source_file=filename,
        total_due_or_closing_balance=closing_bal,
        total_debits=total_debits,
        total_credits=total_credits,
        transactions=txns,
    )


def _parse_savings_statement(doc: pymupdf.Document, bank: str, filename: str) -> ParsedStatement:
    """Parse Axis One Glance Savings statements (handles 3-column Debit | Credit | Balance with 0.00 placeholders)."""
    txns: List[StatementTransaction] = []
    closing_bal = 0.0

    page1_text = cast(str, doc[0].get_text("text"))
    assets_m = re.search(r"Savings Account\(s\)\s+INR\s+([\d,]+\.\d{2})", page1_text)
    if assets_m:
        closing_bal = _clean_amt(assets_m.group(1))

    row_date_re = re.compile(r"^(\d{2}[-/]\d{2}[-/]\d{2,4}|\d{2}[-/][A-Za-z]{3}[-/]\d{2,4})$")
    money_re = re.compile(r"^[\d,]+\.\d{2}$")
    skip_page_markers = ("interest earned summary", "legends used in the statement", "discrepancy found by him")

    for page in doc:
        page_lower = page.get_text("text").lower()
        if any(marker in page_lower for marker in skip_page_markers):
            continue

        words = [w for w in page.get_text("words") if 180 < float(w[1]) < 765]
        if not words:
            continue

        words_sorted = sorted(words, key=lambda w: (float(w[1]), float(w[0])))
        # Date column sits at x0 ≈ 35.0; keeping x0 < 65 avoids inline dates inside descriptions (x0 >= 95)
        anchors = [w for w in words_sorted if float(w[0]) < 65 and row_date_re.match(w[4].strip())]
        if not anchors:
            continue

        for idx, anchor in enumerate(anchors):
            y_start = float(anchor[1]) - 3.5
            y_end = max(y_start, float(anchors[idx + 1][1]) - 3.5) if idx + 1 < len(anchors) else 765.0
            block_words = [w for w in words_sorted if y_start <= float(w[1]) < y_end]

            block_text = " ".join(w[4] for w in block_words)
            if any(k in block_text.lower() for k in ("opening balance", "closing balance", "transaction total")):
                cl_m = re.search(r"closing balance[^\d]*([\d,]+\.\d{2})", block_text, re.IGNORECASE)
                if cl_m:
                    closing_bal = _clean_amt(cl_m.group(1))
                continue

            money_words = sorted(
                [w for w in block_words if float(w[0]) > 280 and money_re.match(w[4].strip())],
                key=lambda w: float(w[0]),
            )
            if len(money_words) < 2:
                continue

            # Axis One Glance prints 3 right-aligned numbers: [Debit, Credit, Balance] (unused column is 0.00)
            if len(money_words) >= 3:
                debit_val = _clean_amt(money_words[-3][4])
                credit_val = _clean_amt(money_words[-2][4])
                bal = _clean_amt(money_words[-1][4])
                amt_x_cutoff = float(money_words[-3][0]) - 5.0

                if debit_val > 0:
                    amt, t_type = debit_val, "DEBIT"
                elif credit_val > 0:
                    amt, t_type = credit_val, "CREDIT"
                else:
                    continue
            else:
                # Fallback if only 2 numbers are present on a row
                amt = _clean_amt(money_words[-2][4])
                bal = _clean_amt(money_words[-1][4])
                amt_x_cutoff = float(money_words[-2][0]) - 5.0
                if amt <= 0:
                    continue
                bal_cx = (float(money_words[-1][0]) + float(money_words[-1][2])) / 2.0
                amt_cx = (float(money_words[-2][0]) + float(money_words[-2][2])) / 2.0
                t_type = "CREDIT" if (bal_cx - amt_cx) < 95 else "DEBIT"

            desc_words = [
                w[4] for w in block_words
                if float(w[0]) > float(anchor[2]) + 4.0 and float(w[0]) < amt_x_cutoff
            ]
            desc = re.sub(r"\s+", " ", " ".join(desc_words)).strip() or "Savings Transaction"
            closing_bal = bal

            txns.append(
                StatementTransaction(
                    date=anchor[4].strip(),
                    description=desc,
                    amount=amt,
                    txn_type=t_type,
                    category=_categorize(desc),
                )
            )

    total_debits = round(sum(t.amount for t in txns if t.txn_type == "DEBIT"), 2)
    total_credits = round(sum(t.amount for t in txns if t.txn_type == "CREDIT"), 2)

    return ParsedStatement(
        bank=bank,
        account_type="SAVINGS",
        source_file=filename,
        total_due_or_closing_balance=closing_bal,
        total_debits=total_debits,
        total_credits=total_credits,
        transactions=txns,
    )


def parse_statement_pdf(pdf_path: Path, bank: str, password: str) -> ParsedStatement:
    doc = pymupdf.open(pdf_path)
    if not unlock_pdf(doc, password):
        raise ValueError(f"Failed to unlock {pdf_path.name}. Check {bank.upper()}_PDF_PASSWORD in .env.")

    first_page_lower = doc[0].get_text("text").lower()

    if "credit card number" in first_page_lower or "available credit limit" in first_page_lower:
        return _parse_credit_card(doc, bank, pdf_path.name)
    if "auto loan" in first_page_lower or "increased by (inr)" in first_page_lower:
        return _parse_loan_statement(doc, bank, pdf_path.name)
    return _parse_savings_statement(doc, bank, pdf_path.name)


def parse_all_downloaded_statements(statements_dir: Path = Path("statements")) -> List[ParsedStatement]:
    results: List[ParsedStatement] = []
    if not statements_dir.exists():
        return results

    for bank_dir in statements_dir.iterdir():
        if not bank_dir.is_dir():
            continue
        bank = bank_dir.name
        pwd = os.getenv(f"{bank.upper()}_PDF_PASSWORD", "")
        for pdf_file in sorted(bank_dir.glob("*.pdf")):
            parsed = parse_statement_pdf(pdf_file, bank=bank, password=pwd)
            for txn in parsed.transactions:
                txn.description = mask_statement_description(txn.description)
            results.append(parsed)


    STATEMENTS_STORE_PATH.write_text(
        json.dumps([s.model_dump() for s in results], indent=2),
        encoding="utf-8",
    )
    inserted = upsert_parsed_statements(results)
    print(f"DuckDB warehouse synced: {inserted} new transaction(s) inserted.")

    return results


if __name__ == "__main__":
    parsed_list = parse_all_downloaded_statements()
    for stmt in parsed_list:
        print(
            f"[{stmt.bank.upper()} | {stmt.account_type}] {stmt.source_file} -> "
            f"Transactions: {len(stmt.transactions)} | Debits: ₹{stmt.total_debits:,.2f} | "
            f"Credits: ₹{stmt.total_credits:,.2f} | Due/Balance: ₹{stmt.total_due_or_closing_balance:,.2f}"
        )
