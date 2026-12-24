from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig

# Configure lightweight local spaCy engine (fast on CPU, ~12 MB model)
_nlp_configuration = {
    "nlp_engine_name": "spacy",
    "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}],
    "ner_model_configuration": {
        "labels_to_ignore": ["MONEY", "CARDINAL", "ORDINAL", "QUANTITY", "PERCENT", "DATE", "TIME"],
    },
}

_nlp_engine = NlpEngineProvider(nlp_configuration=_nlp_configuration).create_engine()

# Custom Indian PII & Address Recognizers
_pan_recognizer = PatternRecognizer(
    supported_entity="IN_PAN",
    patterns=[
        Pattern(
            name="in_pan_pattern",
            regex=r"\b[A-Z]{5}[0-9]{4}[A-Z]\b",
            score=0.95,
        )
    ],
)

_aadhaar_recognizer = PatternRecognizer(
    supported_entity="IN_AADHAAR",
    patterns=[
        Pattern(
            name="in_aadhaar_pattern",
            regex=r"(?<![\d,./-])\b[2-9][0-9]{3}[\s-]?[0-9]{4}[\s-]?[0-9]{4}\b(?![\d,./-])",
            score=0.95,
        )
    ],
)

_mobile_recognizer = PatternRecognizer(
    supported_entity="IN_MOBILE",
    patterns=[
        Pattern(
            name="in_mobile_pattern",
            regex=r"(?<![\d,./-])(?:\+91[-\s]?)?[6-9]\d{9}(?![\d,./-])",
            score=0.9,
        )
    ],
)

_card_or_policy_recognizer = PatternRecognizer(
    supported_entity="IN_CARD_OR_ID",
    patterns=[
        Pattern(
            name="card_or_long_id_pattern",
            regex=r"(?<![\d,./-])\b(?:\d{4}[-\s]?){3}\d{1,7}\b(?![\d,./-])",
            score=0.85,
        )
    ],
)

# 6-digit Indian PIN code with address context so plain 6-digit amounts (e.g., 500000) are untouched
_pincode_recognizer = PatternRecognizer(
    supported_entity="IN_PINCODE",
    patterns=[
        Pattern(
            name="in_pincode_pattern",
            regex=r"(?<![\d,./-])\b[1-9][0-9]{5}\b(?![\d,./-])",
            score=0.35,
        )
    ],
    context=[
        "pin",
        "pincode",
        "postal",
        "address",
        "state",
        "district",
        "city",
        "maharashtra",
        "karnataka",
        "delhi",
        "tamil nadu",
        "gujarat",
        "telangana",
        "pune",
        "mumbai",
        "bengaluru",
        "bangalore",
        "hyderabad",
        "chennai",
    ],
)
# Common Indian street, housing society, flat, sector, and landmark address lines
_address_line_recognizer = PatternRecognizer(
    supported_entity="IN_ADDRESS",
    patterns=[
        Pattern(
            name="in_street_society_pattern",
            regex=(
                r"(?i)\b(?:flat|fl|house|h\.?\s*no|plot|apt|apartment|bldg|building|"
                r"wing|tower|floor|sector|phase|block|road|rd|street|st|lane|marg|"
                r"nagar|vihar|colony|society|soc|enclave|residency|heights|park|"
                r"complex|chawl|taluka|tal|dist|district|post|po|near|opp|opposite)\b"
                r"[^\n]{0,80}"
            ),
            score=0.85,
        )
    ],
)

# Initialize Analyzer once at module load
_analyzer = AnalyzerEngine(nlp_engine=_nlp_engine, supported_languages=["en"])
for _recognizer in (
    _pan_recognizer,
    _aadhaar_recognizer,
    _mobile_recognizer,
    _card_or_policy_recognizer,
    _pincode_recognizer,
    _address_line_recognizer,
):
    _analyzer.registry.add_recognizer(_recognizer)

_anonymizer = AnonymizerEngine()

# Domain terms that spaCy NER might occasionally confuse with person or place names
_DOMAIN_ALLOW_LIST = [
    "INR",
    "Rs",
    "Family Floater",
    "Base Sum Insured",
    "Sum Insured",
    "Booster+",
    "Safeguard+",
    "ReAssure+",
    "ReAssureX",
    "M-iracle",
    "Aspire",
    "Platinum+",
    "Policy Schedule",
    "Certificate of Insurance",
    "Cashless",
    "AYUSH",
    "List I",
    "List II",
    "List III",
    "List IV",
    "Annexure I",
]

_TARGET_ENTITIES = [
    "PERSON",
    "LOCATION",
    "EMAIL_ADDRESS",
    "IN_PAN",
    "IN_AADHAAR",
    "IN_MOBILE",
    "IN_CARD_OR_ID",
    "IN_PINCODE",
    "IN_ADDRESS",
]

_OPERATORS = {
    "PERSON": OperatorConfig("replace", {"new_value": "[MASKED_PERSON]"}),
    "LOCATION": OperatorConfig("replace", {"new_value": "[MASKED_LOCATION]"}),
    "EMAIL_ADDRESS": OperatorConfig("replace", {"new_value": "[MASKED_EMAIL]"}),
    "IN_PAN": OperatorConfig("replace", {"new_value": "[MASKED_PAN]"}),
    "IN_AADHAAR": OperatorConfig("replace", {"new_value": "[MASKED_AADHAAR]"}),
    "IN_MOBILE": OperatorConfig("replace", {"new_value": "[MASKED_MOBILE]"}),
    "IN_CARD_OR_ID": OperatorConfig("replace", {"new_value": "[MASKED_CARD]"}),
    "IN_PINCODE": OperatorConfig("replace", {"new_value": "[MASKED_PIN]"}),
    "IN_ADDRESS": OperatorConfig("replace", {"new_value": "[MASKED_ADDRESS]"}),
}


def mask_sensitive_data(text):
    """Detect and mask person names, Indian addresses, emails, and ID numbers locally."""
    if text is None:
        return ""

    text = str(text)
    if not text.strip():
        return text

    results = _analyzer.analyze(
        text=text,
        entities=_TARGET_ENTITIES,
        language="en",
        allow_list=_DOMAIN_ALLOW_LIST,
        score_threshold=0.65,
    )

    anonymized = _anonymizer.anonymize(
        text=text,
        analyzer_results=results,
        operators=_OPERATORS,
    )
    return anonymized.text
