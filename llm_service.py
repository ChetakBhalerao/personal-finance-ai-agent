import json

from ollama import chat


MODEL_NAME = "llama3.2:3b"


def understand_question(question):
    """
    Use the LLM to classify the user's question into intent, month, year, and category.
    """
    print("ollama calling with question:", question)
    system_prompt = """
You are a financial question classification assistant.

Identify the user's intent, month, year, and category.

Supported intents:

- last_month_expense
- total_expense
- highest_category
- highest_expense_month
- category_expense
- monthly_expense
- compare_months
- unknown

Return ONLY valid JSON.

Examples:

question: which month had the highest expenses?
Response:
{
  "intent": "highest_expense_month",
  "month": null,
  "year": null, 
  "category": null
}

question: Compare August and September 2026 expenses.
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

Question: What were my expenses last month?
Response:
{
  "intent": "last_month_expense",
  "month": null,
  "year": null,
  "category": null
}

Question: What is my total expense?
Response:
{
  "intent": "total_expense",
  "month": null,
  "year": null,
  "category": null
}

Question: Which category has the highest expenses?
Response:
{
  "intent": "highest_category",
  "month": null,
  "year": null,
  "category": null
}

Rules:

January = 1, February = 2, ..., December = 12.
If a year is not specified, return year as null.
If the user asks which month had the highest,maximum ,or most expenses without specifying compare, return intent as "highest_expense_month".
if one year applies to both months, use the same year for both months.
If the user specifies a month without a year, return year as null.
return only the JSON object, do not include any additional text or explanation.
Do not calculate financial amounts.
Do not invent missing information.
"""

    response = chat(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ],
        format="json",
        options={"temperature": 0},
    )

    result = json.loads(response.message.content)
    return result