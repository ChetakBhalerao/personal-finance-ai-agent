import json
import re
from pathlib import Path
from typing import List, Optional

import ollama
from pydantic import BaseModel, Field, field_validator, model_validator

CHAT_MODEL = "llama3.2:3b"
STRUCTURED_STORE_PATH = Path("./structured_policy.json")


class PolicyAddon(BaseModel):
    name: str
    amount: float

    @field_validator("amount", mode="before")
    @classmethod
    def parse_addon_amount(cls, value):
        if isinstance(value, (int, float)):
            return float(value)
        without_currency = re.sub(r"(?i)\b(?:rs\.?|inr)\b|₹", "", str(value))
        cleaned = re.sub(r"[^\d.]", "", without_currency).strip(".")
        return float(cleaned) if cleaned else 0.0


class InsurancePolicySchema(BaseModel):
    product_name: Optional[str] = Field(default=None, description="Insurance plan or product name")
    plan_type: Optional[str] = Field(default=None, description="e.g., Family Floater or Individual")
    policy_start_date: Optional[str] = Field(default=None, description="DD/MM/YYYY")
    policy_expiry_date: Optional[str] = Field(default=None, description="DD/MM/YYYY")
    base_sum_insured: float = Field(..., gt=0, description="Base Sum Insured in INR")
    addons: List[PolicyAddon] = Field(default_factory=list, description="Safeguard+, Booster+, M-iracle, etc.")
    total_sum_insured: Optional[float] = Field(default=None, description="Combined total sum insured in INR")
    gross_premium: Optional[float] = Field(default=None, description="Gross premium paid in INR")
    insured_member_count: int = Field(default=1, ge=1, description="Number of covered members")
    source_page: int = Field(default=1, ge=1)

    @field_validator("base_sum_insured", "total_sum_insured", "gross_premium", mode="before")
    @classmethod
    def parse_indian_currency(cls, value):
        if value is None or value == "":
            return None
        if isinstance(value, (int, float)):
            return float(value)
        # Strip currency labels (Rs., INR, ₹) before removing non-numeric characters
        without_currency = re.sub(r"(?i)\b(?:rs\.?|inr)\b|₹", "", str(value))
        cleaned = re.sub(r"[^\d.]", "", without_currency).strip(".")
        if not cleaned:
            return None
        return float(cleaned)

    @model_validator(mode="after")
    def validate_coverage_totals(self):
        addon_sum = sum(item.amount for item in self.addons if item.name.lower() != "m-iracle")
        expected_total = self.base_sum_insured + addon_sum

        if self.total_sum_insured is None:
            self.total_sum_insured = expected_total
        elif self.total_sum_insured < self.base_sum_insured:
            raise ValueError(
                f"Validation failed: total_sum_insured ({self.total_sum_insured}) "
                f"cannot be less than base_sum_insured ({self.base_sum_insured})."
            )
        return self


def extract_structured_policy(pages: list[dict]) -> InsurancePolicySchema:
    """Extract and validate structured fields from the Policy Certificate / Schedule pages."""
    schedule_pages = [
        p for p in pages[:10]
        if any(
            kw in p["text"].lower()
            for kw in ["sum insured", "policy schedule", "insurance certificate", "premium receipt"]
        )
    ]
    if not schedule_pages:
        schedule_pages = pages[:4]

    schedule_context = "\n\n".join(
        f"--- Page {p['page']} ---\n{p['text']}" for p in schedule_pages[:3]
    )

    system_prompt = """You are a precise insurance schedule data extractor.
Extract structured fields from the provided Policy Certificate / Schedule text into valid JSON.

Return ONLY a JSON object matching this exact schema:
{
  "product_name": "string or null",
  "plan_type": "Family Floater or Individual",
  "policy_start_date": "DD/MM/YYYY or null",
  "policy_expiry_date": "DD/MM/YYYY or null",
  "base_sum_insured": 1000000,
  "addons": [
    {"name": "Safeguard+", "amount": 56600},
    {"name": "Booster+", "amount": 1000000}
  ],
  "total_sum_insured": 2056600,
  "gross_premium": 14138.0,
  "insured_member_count": 2,
  "source_page": 3
}

Rules:
- Convert Indian formatted numbers like "10,00,000" or "INR 20,56,600" into plain numbers (1000000, 2056600).
- Do not include masked placeholders like [MASKED_PERSON] or [MASKED_CARD].
- If a field is not present, return null (or [] for addons).
- Return ONLY valid JSON."""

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
    validated_policy = InsurancePolicySchema(**raw_data)

    STRUCTURED_STORE_PATH.write_text(validated_policy.model_dump_json(indent=2), encoding="utf-8")
    return validated_policy


def load_structured_policy() -> Optional[InsurancePolicySchema]:
    """Load previously validated policy JSON if available."""
    if not STRUCTURED_STORE_PATH.exists():
        return None
    return InsurancePolicySchema.model_validate_json(
        STRUCTURED_STORE_PATH.read_text(encoding="utf-8")
    )
