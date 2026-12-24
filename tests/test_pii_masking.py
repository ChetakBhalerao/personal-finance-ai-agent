from pii_masking import mask_sensitive_data


def test_masks_person_email_pan_aadhaar_mobile_and_card():
    sample = (
        "Policyholder: Rahul Sharma | Email: rahul.sharma@example.com | "
        "PAN: ABCDE1234F | Aadhaar: 2345 6789 0123 | "
        "Mobile: +91 9876543210 | Card: 4532-1234-5678-9012"
    )
    masked = mask_sensitive_data(sample)

    assert "[MASKED_PERSON]" in masked
    assert "[MASKED_EMAIL]" in masked
    assert "[MASKED_PAN]" in masked
    assert "[MASKED_AADHAAR]" in masked
    assert "[MASKED_MOBILE]" in masked
    assert "[MASKED_CARD]" in masked
    assert "Rahul Sharma" not in masked
    assert "ABCDE1234F" not in masked


def test_masks_indian_address_and_pincode():
    address_block = (
        "Policyholder Address:\n"
        "Flat 402, Sunshine Heights, Magarpatta Road\n"
        "Hadapsar, Pune, Maharashtra - 411028"
    )
    masked = mask_sensitive_data(address_block)

    assert "[MASKED_ADDRESS]" in masked
    assert "[MASKED_PIN]" in masked
    assert "411028" not in masked
    assert "Magarpatta Road" not in masked


def test_preserves_indian_currency_and_policy_terms():
    text = (
        "Plan Opted: Family Floater | Base Sum Insured: INR 10,00,000 | "
        "Booster+ Total Coverage: ₹20,56,600.50 | Unformatted: 500000"
    )
    masked = mask_sensitive_data(text)

    assert "Family Floater" in masked
    assert "Booster+" in masked
    assert "10,00,000" in masked
    assert "20,56,600.50" in masked
    assert "500000" in masked
