import pandas as pd
import numpy as np
import os
from typing import Any, Dict, Tuple, Optional

_dataframe: Optional[pd.DataFrame] = None

# Windows-safe cache path
_CACHE_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "datamind_cache.parquet")
_CACHE_PATH = os.path.abspath(_CACHE_PATH)


def store_dataframe(df: pd.DataFrame):
    global _dataframe
    _dataframe = df
    try:
        df.to_parquet(_CACHE_PATH, index=False)
    except Exception as e:
        print(f"[warn] Could not cache to disk: {e}")


def get_dataframe() -> Optional[pd.DataFrame]:
    global _dataframe
    if _dataframe is None and os.path.exists(_CACHE_PATH):
        try:
            _dataframe = pd.read_parquet(_CACHE_PATH)
        except Exception as e:
            print(f"[warn] Could not load cache: {e}")
    return _dataframe


def get_column_info() -> Dict:
    """Return column names + dtypes for AI context."""
    df = get_dataframe()
    if df is None:
        return {}
    return {
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "shape": df.shape,
        "preview": df.head(3).to_dict(orient="records")
    }


def execute_pandas_code(code: str) -> Tuple[bool, Any, str]:
    """
    Safely execute AI-generated pandas code.
    Returns (success, result, error_message)
    """
    df = get_dataframe()
    if df is None:
        return False, None, "No CSV uploaded yet"

    safe_globals = {
        "__builtins__": {},
        "df": df.copy(),
        "pd": pd,
        "np": np,
    }

    blocked = ["import", "open(", "os.", "sys.", "exec(", "eval(", "__"]
    for pattern in blocked:
        if pattern in code:
            return False, None, f"Blocked pattern detected: {pattern}"

    try:
        local_vars = {}
        exec(code, safe_globals, local_vars)

        result = local_vars.get("result")
        if result is None:
            return False, None, "Code must assign output to 'result' variable"

        if isinstance(result, pd.DataFrame):
            return True, result.to_dict(orient="records"), None
        elif isinstance(result, pd.Series):
            return True, result.reset_index().to_dict(orient="records"), None
        else:
            return True, result, None

    except Exception as e:
        return False, None, str(e)