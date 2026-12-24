import json
import pytest
from pydantic import ValidationError

import insurance_rag
import policy_extractor
from policy_extractor import InsurancePolicySchema, PolicyAddon

def test_parses_indian_formatted_currency_strings():
    policy = InsurancePolicySchema(
        product_name="Aspire Platinum+",
        plan_type="Family Floater",
        policy_start_date="19/05/2025",
        policy_expiry_date="18/05/2026",
        base_sum_insured="INR 10,00,000",
        addons=[
            {"name": "Safeguard+", "amount": 56600},
            {"name": "Booster+", "amount": 1000000},
        ],
        total_sum_insured="₹20,56,600.00",
        gross_premium="Rs. 14,138.00",
        insured_member_count=2,
        source_page=3,
    )

    assert policy.base_sum_insured == 1000000.0
    assert policy.total_sum_insured == 2056600.0
    assert policy.gross_premium == 14138.0


def test_auto_computes_total_sum_insured_when_omitted():
    policy = InsurancePolicySchema(
        base_sum_insured=1000000,
        addons=[
            PolicyAddon(name="Safeguard+", amount=56600),
            PolicyAddon(name="Booster+", amount=1000000),
            PolicyAddon(name="M-iracle", amount=24000),  # separate maternity benefit excluded
        ],
    )

    assert policy.total_sum_insured == 2056600.0


def test_validation_fails_when_total_less_than_base():
    with pytest.raises(ValidationError, match="cannot be less than base_sum_insured"):
        InsurancePolicySchema(
            base_sum_insured=1000000,
            total_sum_insured=500000,
        )


def test_validation_fails_on_non_positive_base_sum_insured():
    with pytest.raises(ValidationError):
        InsurancePolicySchema(base_sum_insured=0)


def test_extract_structured_policy_mocks_ollama_and_saves_json(monkeypatch, tmp_path):
    temp_json_path = tmp_path / "structured_policy.json"
    monkeypatch.setattr(policy_extractor, "STRUCTURED_STORE_PATH", temp_json_path)

    mock_llm_payload = {
        "product_name": "Aspire",
        "plan_type": "Family Floater",
        "policy_start_date": "19/05/2025",
        "policy_expiry_date": "18/05/2026",
        "base_sum_insured": "10,00,000",
        "addons": [{"name": "Booster+", "amount": 1000000}],
        "total_sum_insured": "20,00,000",
        "gross_premium": "14,138.00",
        "insured_member_count": 2,
        "source_page": 3,
    }

    class DummyMessage:
        content = json.dumps(mock_llm_payload)

    class DummyResponse:
        message = DummyMessage()

    monkeypatch.setattr(policy_extractor.ollama, "chat", lambda **kwargs: DummyResponse())

    pages = [
        {"page": 1, "text": "Welcome Letter"},
        {"page": 3, "text": "Aspire Insurance Certificate\nBase Sum Insured INR 10,00,000"},
    ]

    extracted = policy_extractor.extract_structured_policy(pages)

    assert temp_json_path.exists()
    assert extracted.base_sum_insured == 1000000.0
    assert extracted.total_sum_insured == 2000000.0

    reloaded = policy_extractor.load_structured_policy()
    assert reloaded is not None
    assert reloaded.policy_expiry_date == "18/05/2026"


def test_answer_structured_policy_question_deterministic_and_rag_fallback(monkeypatch):
    sample_policy = InsurancePolicySchema(
        product_name="Aspire",
        plan_type="Family Floater",
        policy_start_date="19/05/2025",
        policy_expiry_date="18/05/2026",
        base_sum_insured=1000000,
        addons=[
            PolicyAddon(name="Safeguard+", amount=56600),
            PolicyAddon(name="Booster+", amount=1000000),
        ],
        total_sum_insured=2056600,
        gross_premium=14138.0,
        insured_member_count=2,
        source_page=3,
    )

    monkeypatch.setattr(insurance_rag, "load_structured_policy", lambda: sample_policy)
    monkeypatch.setattr(
        insurance_rag,
        "ask_insurance_question",
        lambda q: "- Air ambulance is covered up to Base Sum Insured (Page 26).",
    )

    # 1. Coverage lookup -> answered deterministically from validated schema
    coverage_ans = insurance_rag.answer_structured_policy_question(
        "What is the total family floater sum insured?"
    )
    assert "Family Floater" in coverage_ans
    assert "1,000,000" in coverage_ans
    assert "2,056,600" in coverage_ans
    assert "Page 3" in coverage_ans

    # 2. Expiry lookup -> answered deterministically from validated schema
    expiry_ans = insurance_rag.answer_structured_policy_question("When does my policy expire?")
    assert "18/05/2026" in expiry_ans

    # 3. Premium lookup -> answered deterministically from validated schema
    premium_ans = insurance_rag.answer_structured_policy_question("How much premium did I pay?")
    assert "14,138.00" in premium_ans

    # 4. Open-ended clause question -> routes to ChromaDB RAG fallback
    clause_ans = insurance_rag.answer_structured_policy_question("Is air ambulance covered?")
    assert "Page 26" in clause_ans
