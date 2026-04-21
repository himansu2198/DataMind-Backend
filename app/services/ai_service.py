import os
import requests
from dotenv import load_dotenv
from typing import Tuple, Any

load_dotenv()

HF_API_KEY = os.getenv("HF_API_KEY")
if not HF_API_KEY:
    raise ValueError("HF_API_KEY not set in .env")

API_URL = "https://router.huggingface.co/hf-inference/models/microsoft/Phi-3-mini-4k-instruct/v1/chat/completions"
HEADERS = {
    "Authorization": f"Bearer {HF_API_KEY}",
    "Content-Type": "application/json"
}


def detect_intent(query: str) -> str:
    q = query.lower()

    scalar_triggers = [
        "average", "avg", "mean", "total", "sum", "count",
        "how many", "number of", "no of", "no.", "minimum", "maximum",
        "min ", "max ", "median", "percentage of", "ratio of"
    ]
    if any(t in q for t in scalar_triggers):
        if "by " not in q and "per " not in q:
            return "scalar"

    text_triggers = [
        "which", "who", "what is the best", "what is the worst",
        "highest", "lowest", "most", "least", "best", "worst",
        "name of", "tell me"
    ]
    if any(t in q for t in text_triggers):
        return "text"

    grouped_triggers = [
        "by ", "per ", "group", "compare", "top ", "bottom ",
        "breakdown", "distribution", "trend", "over time",
        "monthly", "yearly", "daily", "weekly", "category",
        "region", "segment", "rank"
    ]
    if any(t in q for t in grouped_triggers):
        return "grouped"

    return "table"


def fallback_logic(query: str, intent: str, column_info: dict) -> str:
    q = query.lower()
    cols = [c.lower() for c in column_info.get("columns", [])]

    def find_col(keywords):
        for kw in keywords:
            for c in cols:
                if kw in c:
                    return c
        return None

    sales_col    = find_col(["sales", "revenue", "amount", "price", "total", "purchase"])
    product_col  = find_col(["product", "item", "name", "title"])
    customer_col = find_col(["customer", "client", "buyer", "customer_name"])
    date_col     = find_col(["date", "month", "year", "time", "day"])
    cat_col      = find_col(["category", "type", "segment", "region"])

    s = sales_col    or (cols[1] if len(cols) > 1 else cols[0])
    p = product_col  or cols[0]
    c = customer_col or cols[0]
    g = cat_col      or p

    # ── SCALAR ──
    if intent == "scalar":
        if "average" in q or "avg" in q or "mean" in q:
            return f'result = df["{s}"].mean()'
        if "total" in q or "sum" in q:
            if "product" in q or "item" in q:
                return f'result = df["{p}"].nunique()'
            if "customer" in q:
                return f'result = df["{c}"].nunique()'
            return f'result = df["{s}"].sum()'
        if "count" in q or "how many" in q or "number of" in q or "no of" in q:
            if "product" in q or "item" in q:
                return f'result = df["{p}"].nunique()'
            if "customer" in q:
                return f'result = df["{c}"].nunique()'
            return f'result = len(df)'
        if "max" in q or "maximum" in q:
            return f'result = df["{s}"].max()'
        if "min" in q or "minimum" in q:
            return f'result = df["{s}"].min()'
        if "median" in q:
            return f'result = df["{s}"].median()'
        return f'result = df["{s}"].sum()'

    # ── TEXT ──
    if intent == "text":
        # Customer queries — return name string, no chart
        if "customer" in q and ("highest" in q or "most" in q or "best" in q):
            return f'result = df.groupby("{c}")["{s}"].sum().idxmax()'
        if "customer" in q and ("lowest" in q or "least" in q or "worst" in q):
            return f'result = df.groupby("{c}")["{s}"].sum().idxmin()'

        # Product queries
        if ("product" in q or "item" in q) and ("highest" in q or "most" in q or "best" in q):
            return f'_r = df.groupby("{p}")["{s}"].sum(); result = f"{{_r.idxmax()}} has the highest {s} with {{_r.max():,.2f}}"'
        if ("product" in q or "item" in q) and ("lowest" in q or "least" in q or "worst" in q):
            return f'_r = df.groupby("{p}")["{s}"].sum(); result = f"{{_r.idxmin()}} has the lowest {s} with {{_r.min():,.2f}}"'

        # Category queries
        if "category" in q and ("highest" in q or "most" in q):
            return f'_r = df.groupby("{g}")["{s}"].sum(); result = f"{{_r.idxmax()}} has the highest {s}"'
        if "category" in q and ("lowest" in q or "least" in q):
            return f'_r = df.groupby("{g}")["{s}"].sum(); result = f"{{_r.idxmin()}} has the lowest {s}"'

        # Generic highest/lowest fallback
        if "highest" in q or "most" in q or "best" in q:
            return f'_r = df.groupby("{p}")["{s}"].sum(); result = f"{{_r.idxmax()}} has the highest {s} with {{_r.max():,.2f}}"'
        if "lowest" in q or "least" in q or "worst" in q:
            return f'_r = df.groupby("{p}")["{s}"].sum(); result = f"{{_r.idxmin()}} has the lowest {s} with {{_r.min():,.2f}}"'

        return f'_r = df.groupby("{p}")["{s}"].sum(); result = f"{{_r.idxmax()}} leads with {{_r.max():,.2f}} in {s}"'

    # ── GROUPED ──
    if intent == "grouped":
        if "top" in q:
            n = 5
            for word in q.split():
                if word.isdigit():
                    n = int(word)
                    break
            return f'result = df.groupby("{p}")["{s}"].sum().sort_values(ascending=False).head({n}).reset_index()'
        if date_col and any(w in q for w in ["monthly", "over time", "trend", "daily", "weekly", "yearly"]):
            return f'result = df.groupby("{date_col}")["{s}"].sum().reset_index()'
        if "customer" in q:
            return f'result = df.groupby("{c}")["{s}"].sum().sort_values(ascending=False).reset_index()'
        if "category" in q or cat_col:
            grp = cat_col or g
            return f'result = df.groupby("{grp}")["{s}"].sum().sort_values(ascending=False).reset_index()'
        return f'result = df.groupby("{p}")["{s}"].sum().sort_values(ascending=False).reset_index()'

    # ── TABLE ──
    return 'result = df.head(10)'


def _ask(system: str, user: str, max_tokens: int = 200) -> str:
    payload = {
        "model": "microsoft/Phi-3-mini-4k-instruct",
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user}
        ],
        "max_tokens": max_tokens,
        "stream": False
    }
    response = requests.post(API_URL, headers=HEADERS, json=payload, timeout=30)
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"].strip()


def generate_pandas_code(user_query: str, column_info: dict) -> Tuple[bool, str]:
    intent = detect_intent(user_query)

    system = f"""You are a pandas code generator.
Return ONLY raw Python code. No explanation. No markdown. No backticks.
Always assign result to variable named `result`.
Query intent is: {intent}
- scalar  → result must be a single number
- text    → result must be a Python string (name or sentence)
- grouped → result must be a DataFrame with .reset_index()
- table   → result = df.head(10)
Never use: import, open, os, sys, exec, eval."""

    user = f"""DataFrame `df`:
Columns: {column_info.get('columns')}
Dtypes: {column_info.get('dtypes')}
Sample: {column_info.get('preview')}

Question: {user_query}
Code (assign to result, intent={intent}):"""

    try:
        code = _ask(system, user, max_tokens=150)
        code = code.replace("```python", "").replace("```", "").strip()
        lines = [l for l in code.splitlines() if l.strip()]
        code = "\n".join(lines[:6])
        if not code or "result" not in code or len(code) < 8:
            return True, fallback_logic(user_query, intent, column_info)
        return True, code
    except Exception:
        return True, fallback_logic(user_query, intent, column_info)


def generate_insight(user_query: str, result: Any) -> Tuple[bool, str]:
    if isinstance(result, (int, float)):
        return True, f"The result is **{result:,.4f}**." if isinstance(result, float) else f"The result is **{result:,}**."
    if isinstance(result, str):
        return True, result

    system = "You are a data analyst. Write 2-3 sentences of insight. Be specific with numbers. No bullet points."
    user = f"""Question: "{user_query}"
Data: {str(result)[:1000]}
Insight:"""

    try:
        insight = _ask(system, user, max_tokens=150)
        return True, insight
    except Exception as e:
        return False, f"AI error: {str(e)}"


def detect_chart_type(user_query: str, result: Any) -> str:
    if not isinstance(result, (list, dict)):
        return "none"
    if not result:
        return "none"

    q = user_query.lower()
    if any(w in q for w in ["trend", "over time", "monthly", "yearly", "daily", "week"]):
        return "line"
    if any(w in q for w in ["distribution", "percentage", "share", "breakdown", "ratio"]):
        return "pie"
    if any(w in q for w in ["by", "group", "compare", "top", "category", "region", "rank", "customer"]):
        return "bar"
    return "bar"