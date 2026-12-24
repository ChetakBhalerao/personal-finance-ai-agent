from pii_masking import mask_sensitive_data


def test_masks_email_pan_aadhaar_mobile_and_card():
    sample = (
        "Email: rahul.sharma@example.com | PAN: ABCDE1234F | "
        "Aadhaar: 2345 6789 0123 | Mobile: +91 9876543210 | "
        "Card: 4532-1234-5678-9012"
    )
    masked = mask_sensitive_data(sample)

    assert "[MASKED_EMAIL]" in masked
    assert "[MASKED_PAN]" in masked
    assert "[MASKED_AADHAAR]" in masked
    assert "[MASKED_MOBILE]" in masked
    assert "[MASKED_CARD]" in masked
    assert "ABCDE1234F" not in masked
    assert "9876543210" not in masked


def test_preserves_indian_currency_amounts():
    text = "Base Sum Insured: INR 10,00,000 | Total Coverage: ₹20,56,600.50"
    masked = mask_sensitive_data(text)

    assert "10,00,000" in masked
    assert "20,56,600.50" in masked
