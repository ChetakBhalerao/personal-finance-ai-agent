import json
import re
from pathlib import Path
from typing import List, Optional

import ollama
from pydantic import BaseModel, Field, field_validator, model_validator

CHAT_MODEL = "llama3.2:3b"
STRUCTURED_STORE_PATH = Path("./structured_policy.json")


def _clean_number(value) -> Optional[float]:
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return float(value)
    without_currency = re.sub(r"(?i)\b(?:rs\.?|inr)\b|₹", "", str(value))
    cleaned = re.sub(r"[^\d.]", "", without_currency).strip(".")
    return float(cleaned) if cleaned else None


class PolicyAddon(BaseModel):
    name: str
    amount: float

    @field_validator("amount", mode="before")
    @classmethod
    def parse_addon_amount(cls, value):
        parsed = _clean_number(value)
        return parsed if parsed is not None else 0.0


class InsurancePolicySchema(BaseModel):
    product_name: Optional[str] = None
    plan_type: Optional[str] = None
    policy_start_date: Optional[str] = None
    policy_expiry_date: Optional[str] = None
    base_sum_insured: float = Field(..., gt=0)
    addons: List[PolicyAddon] = Field(default_factory=list)
    total_sum_insured: Optional[float] = None
    gross_premium: Optional[float] = None
    insured_member_count: int = Field(default=1, ge=1)
    source_page: int = Field(default=1, ge=1)

    @field_validator("base_sum_insured", "total_sum_insured", "gross_premium", mode="before")
    @classmethod
    def parse_indian_currency(cls, value):
        return _clean_number(value)

    @field_validator("source_page", mode="before")
    @classmethod
    def default_source_page(cls, value):
        return int(value) if value is not None else 1

    @model_validator(mode="after")
    def validate_coverage_totals(self):
        if self.total_sum_insured is not None and self.total_sum_insured < self.base_sum_insured:
            raise ValueError(
                f"Validation failed: total_sum_insured ({self.total_sum_insured}) "
                f"cannot be less than base_sum_insured ({self.base_sum_insured})."
            )

        addon_sum = sum(
            item.amount
            for item in self.addons
            if not any(tag in item.name.lower() for tag in ["maternity", "m-iracle", "opd", "consumable"])
        )
        expected_total = self.base_sum_insured + addon_sum
        all_addons_total = self.base_sum_insured + sum(item.amount for item in self.addons)

        if self.total_sum_insured is not None:
            if (
                abs(self.total_sum_insured - expected_total) < 1.0
                or abs(self.total_sum_insured - all_addons_total) < 1.0
                or (self.base_sum_insured <= self.total_sum_insured <= all_addons_total)
            ):
                return self

        if self.addons:
            self.total_sum_insured = expected_total
        elif self.total_sum_insured is None:
            self.total_sum_insured = self.base_sum_insured
        return self


def _merge_chunks_by_page(pages: list[dict]) -> list[dict]:
    """Combine chunks from the same page while removing 150-char overlap duplicates."""
    grouped: dict[int, list[str]] = {}
    seen_lines: dict[int, set[str]] = {}

    for item in pages:
        page_num = item["page"]
        grouped.setdefault(page_num, [])
        seen_lines.setdefault(page_num, set())

        for line in item["text"].splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if stripped not in seen_lines[page_num]:
                seen_lines[page_num].add(stripped)
                grouped[page_num].append(line)

    return [{"page": p, "text": "\n".join(lines)} for p, lines in sorted(grouped.items())]


def _count_insured_members(text: str) -> int:
    """Scan all insured-member table sections across pages and return the highest valid member count."""
    pattern = re.compile(
        r"(?:details of (?:persons )?insured|insured (?:person|member)s? details|member details)"
        r"(.*?)(?:for the purpose|declaration|nominee|premium|notes?:|$)",
        flags=re.IGNORECASE | re.DOTALL,
    )
    best_count = 1
    for match in pattern.finditer(text):
        section = match.group(1)
        roles = re.findall(
            r"\b(?:applicant|self|proposer|spouse|husband|wife|son|daughter|child|father|mother|dependent)\b",
            section.lower(),
        )
        if len(roles) > best_count:
            best_count = len(roles)
    return best_count


def _parse_schedule_table_dynamically(text: str, base_si: float) -> Optional[dict]:
    """Dynamically map pipe-separated table headers and subtotal columns for any insurer."""
    lines = [line.strip() for line in text.splitlines() if "|" in line]
    for idx, line in enumerate(lines):
        cells = [c.strip() for c in line.split("|")]
        nums = [_clean_number(c) for c in cells]

        numeric_indices = [i for i, n in enumerate(nums) if n is not None and n >= 1000]
        if len(numeric_indices) < 2 or nums[numeric_indices[0]] != base_si:
            continue

        headers = []
        for back in range(1, min(4, idx + 1)):
            candidate = [h.strip() for h in lines[idx - back].split("|")]
            if len(candidate) == len(cells) and any(re.search(r"[A-Za-z]", h) for h in candidate):
                headers = candidate
                break

        addons = []
        detected_total = None
        running_sum = base_si

        for col_i in numeric_indices[1:]:
            val = nums[col_i]
            if not val or val <= 0:
                continue

            raw_header = headers[col_i] if col_i < len(headers) else ""
            clean_header = re.sub(r"\s*\(INR\)|\s*\(Rs\.?\)", "", raw_header, flags=re.IGNORECASE).strip()
            header_lower = clean_header.lower()

            is_total_by_header = "total" in header_lower or "sum insured (" in header_lower
            is_total_by_math = len(addons) >= 1 and abs(val - running_sum) < 1.0

            if is_total_by_header or is_total_by_math:
                detected_total = val
                continue

            short_name = clean_header if clean_header else f"Additional Coverage {len(addons) + 1}"
            addons.append({"name": short_name, "amount": val})
            running_sum += val

        if addons or detected_total is not None:
            return {"addons": addons, "total_sum_insured": detected_total}

    return None


def extract_structured_policy(pages: list[dict]) -> InsurancePolicySchema:
    """Extract and validate structured fields from any Policy Certificate / Schedule."""
    merged_pages = _merge_chunks_by_page(pages)

    priority_pages = [
        p for p in merged_pages[:12]
        if any(
            kw in p["text"].lower()
            for kw in ["base sum insured", "basic sum insured", "sum insured (inr)", "sum insured (rs"]
        )
    ]
    schedule_pages = priority_pages if priority_pages else [
        p for p in merged_pages[:12]
        if any(
            kw in p["text"].lower()
            for kw in ["sum insured", "policy schedule", "insurance certificate", "premium receipt"]
        )
    ]
    if not schedule_pages:
        schedule_pages = merged_pages[:3]

    schedule_context = "\n\n".join(
        f"--- Page {p['page']} ---\n{p['text']}" for p in schedule_pages[:2]
    )

    system_prompt = """Extract insurance schedule fields from the text into valid JSON.
Schema:
{
  "product_name": "<string or null>",
  "plan_type": "<Individual | Family Floater | Multi-Individual | null>",
  "policy_start_date": "<DD/MM/YYYY or null>",
  "policy_expiry_date": "<DD/MM/YYYY or null>",
  "base_sum_insured": <number>,
  "addons": [{"name": "<bonus or rider name>", "amount": <number>}],
  "total_sum_insured": <number or null>,
  "gross_premium": <number or null>,
  "insured_member_count": <integer >= 1>,
  "source_page": <integer>
}
Rules: Read ONLY numbers and labels present in the text. Convert comma-formatted currency amounts to plain numbers. Return ONLY valid JSON."""

    response = ollama.chat(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": schedule_context},
        ],
        format="json",
        options={"temperature": 0, "num_gpu": 0},
    )

    raw_data = json.loads(response.message.content)
    base_val = _clean_number(raw_data.get("base_sum_insured"))

    if base_val:
        llm_addon_names = [
            a.get("name") for a in (raw_data.get("addons") or [])
            if isinstance(a, dict) and a.get("name")
        ]
        table_override = _parse_schedule_table_dynamically(schedule_context, base_val)
        if table_override:
            for idx, addon in enumerate(table_override["addons"]):
                if addon["name"].startswith("Additional Coverage") and idx < len(llm_addon_names):
                    addon["name"] = llm_addon_names[idx]
            raw_data["addons"] = table_override["addons"]
            if table_override["total_sum_insured"] is not None:
                raw_data["total_sum_insured"] = table_override["total_sum_insured"]

    raw_data["insured_member_count"] = _count_insured_members(schedule_context)

    if not raw_data.get("source_page") and schedule_pages:
        raw_data["source_page"] = schedule_pages[0]["page"]

    validated_policy = InsurancePolicySchema(**raw_data)
    STRUCTURED_STORE_PATH.write_text(validated_policy.model_dump_json(indent=2), encoding="utf-8")
    return validated_policy


def load_structured_policy() -> Optional[InsurancePolicySchema]:
    if not STRUCTURED_STORE_PATH.exists():
        return None
    return InsurancePolicySchema.model_validate_json(
        STRUCTURED_STORE_PATH.read_text(encoding="utf-8")
    )
