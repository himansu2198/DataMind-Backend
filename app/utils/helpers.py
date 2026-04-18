import pandas as pd
from io import BytesIO

def parse_csv(file_bytes: bytes) -> pd.DataFrame:
    """Parse uploaded CSV bytes into DataFrame."""
    try:
        df = pd.read_csv(BytesIO(file_bytes))
        # Clean column names — strip spaces, lowercase
        df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
        return df
    except Exception as e:
        raise ValueError(f"CSV parse failed: {str(e)}")

def df_summary(df: pd.DataFrame) -> dict:
    """Return summary stats for frontend display."""
    return {
        "rows": len(df),
        "columns": len(df.columns),
        "column_names": list(df.columns),
        "preview": df.head(5).to_dict(orient="records")
    }