import os
from google import genai
from dotenv import load_dotenv
from typing import Tuple, Any

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY not set in .env")

client = genai.Client(api_key=GEMINI_API_KEY)

# Valid model — confirmed from your API key
MODEL = os.getenv("MODEL_NAME", "gemini-2.0-flash")


def generate_pandas_code(user_query: str, column_info: dict) -> Tuple[bool, str]:
    prompt = f"""You are a pandas code generator.
Given a DataFrame called `df` with specific columns, write Python pandas code to answer the user's question.

RULES:
- Always assign final result to variable named `result`
- Use only: df.groupby, df.sort_values, df.head, df.tail, df.filter, df.mean, df.sum, df.value_counts, df[condition], df.rename
- Never use: import, open, os, sys, exec, eval
- Return ONLY the Python code, no explanation, no markdown backticks, no ```python fences
- Keep code to 1-5 lines maximum
- If question involves top N items, use .head(N) after sorting

DataFrame info:
- Columns: {column_info.get('columns')}
- Data types: {column_info.get('dtypes')}
- Sample rows: {column_info.get('preview')}

User question: {user_query}

Write pandas code (assign to `result`):"""

    try:
        response = client.models.generate_content(model=MODEL, contents=prompt)
        code = response.text.strip()
        code = code.replace("```python", "").replace("```", "").strip()
        return True, code
    except Exception as e:
        return False, f"Gemini error: {str(e)}"


def generate_insight(user_query: str, result: Any) -> Tuple[bool, str]:
    prompt = f"""You are a data analyst. Given a query result, write 2-3 sentence insight.
Be specific with numbers. Mention top values, percentages, trends if visible.
Keep it concise and business-friendly.

User asked: "{user_query}"
Result data: {str(result)[:2000]}

Write insight (2-3 sentences only):"""

    try:
        response = client.models.generate_content(model=MODEL, contents=prompt)
        return True, response.text.strip()
    except Exception as e:
        return False, f"Gemini error: {str(e)}"


def detect_chart_type(user_query: str, result: Any) -> str:
    query_lower = user_query.lower()
    if any(w in query_lower for w in ["trend", "over time", "monthly", "yearly", "daily"]):
        return "line"
    if any(w in query_lower for w in ["share", "percent", "distribution", "breakdown"]):
        return "pie"
    return "bar"