import re


def mask_sensitive_data(text):
    text = str(text)

    patterns = {
        "Email": (
            r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
            "[MASKED_EMAIL]",
        ),
        "PAN": (
            r"\b[A-Z]{5}[0-9]{4}[A-Z]\b",
            "[MASKED_PAN]",
        ),
        "Aadhaar": (
            r"\b[2-9][0-9]{3}\s?[0-9]{4}\s?[0-9]{4}\b",
            "[MASKED_AADHAAR]",
        ),
        "Mobile": (
            r"(?<!\d)(?:\+91[-\s]?)?[6-9]\d{9}(?!\d)",
            "[MASKED_MOBILE]",
        ),
        "Credit Card": (
            r"\b(?:\d[-\s]*?){13,19}\b",
            "[MASKED_CARD]",
        ),
    }

    for pattern, replacement in patterns.values():
        text = re.sub(pattern, replacement, text)

    return text
