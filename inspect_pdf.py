import os
import re
from pathlib import Path
import fitz
from dotenv import load_dotenv

load_dotenv()

def mask_digits(text: str) -> str:
    return re.sub(r"\d", "9", text)

pwd = os.getenv("AXIS_PDF_PASSWORD", "")
for pdf_path in sorted(Path("statements/axis").glob("*.pdf")):
    doc = fitz.open(pdf_path)
    if doc.is_encrypted:
        for v in dict.fromkeys([pwd.strip(), pwd.strip().upper(), pwd.strip().lower()]):
            if doc.authenticate(v):
                break

    print(f"\n================ {pdf_path.name} (Pages: {len(doc)}) ================")
    for page_idx in range(min(2, len(doc))):
        page = doc[page_idx]
        tables = page.find_tables()
        print(f"--- Page {page_idx + 1} | Tables detected: {len(tables.tables)} ---")
        for t_idx, tab in enumerate(tables.tables[:2]):
            rows = tab.extract()
            print(f"Table {t_idx + 1} ({len(rows)} rows) sample:")
            for r in rows[:5]:
                print("  ", [mask_digits((c or "").replace("\n", " ")) for c in r])

        print("Raw text lines sample (lines 10 to 35):")
        lines = [l for l in page.get_text("text").splitlines() if l.strip()]
        for l in lines[10:35]:
            print("  ", mask_digits(l))
