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
            r"(?<![\d,./-])\b[2-9][0-9]{3}\s[0-9]{4}\s[0-9]{4}\b(?![\d,./-])",
            "[MASKED_AADHAAR]",
        ),
        "Mobile": (
            r"(?<![\d,./-])(?:\+91[-\s]?)?[6-9]\d{9}(?![\d,./-])",
            "[MASKED_MOBILE]",
        ),
        "Credit Card": (
            r"(?<![\d,./-])\b(?:\d{4}[-\s]?){3}\d{1,7}\b(?![\d,./-])",
            "[MASKED_CARD]",
        ),
                "Indian PIN Code": (
            r"(?<!\d)\b[1-9][0-9]{5}\b(?!\d)",
            "[MASKED_PIN]",
        ),
        "Address Line": (
            r"(?i)\b(?:flat|plot|house|apt|apartment|sector|phase|road|rd|street|st|lane|nagar|vihar|colony|society|chawl|taluka|dist|district)\b[^\n]{0,80}",
            "[MASKED_ADDRESS]",
        )

    }

    for pattern, replacement in patterns.values():
        text = re.sub(pattern, replacement, text)

    return text
