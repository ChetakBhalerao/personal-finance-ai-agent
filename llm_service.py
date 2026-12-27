import json
from ollama import chat

MODEL_NAME = "llama3.2:3b"


def understand_question(question):
    """
    Use the LLM to classify the user's question into intent, month, year, and category.
    """
    system_prompt = """
You are a financial and insurance question classification assistant.

Identify the user's intent, month, year, and category.

Supported intents:
- last_month_expense
- total_expense
- highest_category
- highest_expense_month
- category_expense
- monthly_expense
- compare_months
- insurance_query
- payee_lookup
- unknown

Return ONLY valid JSON.

Examples:

Question: which month had the highest expenses?
Response:
{
  "intent": "highest_expense_month",
  "month": null,
  "year": null,
  "category": null
}

Question: Compare August and September 2026 expenses.
Response:
{
  "intent": "compare_months",
  "month1": 8,
  "year1": 2026,
  "month2": 9,
  "year2": 2026,
  "category": null
}

Question: What were my expenses in August 2026?
Response:
{
  "intent": "monthly_expense",
  "month": 8,
  "year": 2026,
  "category": null
}

Question: How much did I spend on Food in August 2026?
Response:
{
  "intent": "category_expense",
  "month": 8,
  "year": 2026,
  "category": "Food"
}

Question: What is the total family floater sum insured?
Response:
{
  "intent": "insurance_query",
  "month": null,
  "year": null,
  "category": null
}

Question: Does my policy cover air ambulance or pre-existing diseases?
Response:
{
  "intent": "insurance_query",
  "month": null,
  "year": null,
  "category": null
}

Question: What is my policy expiry date or Booster+ sum insured?
Response:
{
  "intent": "insurance_query",
  "month": null,
  "year": null,
  "category": null
}
Question: How much did I pay Chetak Bhalerao?
Response:
{
  "intent": "payee_lookup",
  "month": null,
  "year": null,
  "category": null,
  "payee": "Chetak Bhalerao"
}

Question: Who did I pay in November 2026?
Response:
{
  "intent": "payee_lookup",
  "month": 11,
  "year": 2026,
  "category": null,
  "payee": null
}

Rules:
- Use "insurance_query" for any question about health insurance, sum insured, family floater, policy coverage, exclusions, waiting period, claims, premium receipt, or policy schedule.
- January = 1, February = 2, ..., December = 12.
- If a year is not specified, return year as null.
- Return only the JSON object, do not include any additional text or explanation.
- Do not calculate financial amounts or invent missing information.
- Use "payee_lookup" when the user asks who they paid, lists recipients/merchants, or asks how much was paid to a specific person or merchant (set "payee" to the person/merchant name, or null if asking broadly "who did I pay").
"""

    response = chat(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ],
        format="json",
        options={
            "temperature": 0,
            "num_gpu": 0,
        },
    )

    try:
        return json.loads(response.message.content)
    except json.JSONDecodeError:
        return {
            "intent": "unknown",
            "month": None,
            "year": None,
            "category": None,
            "payee": None,
        }
