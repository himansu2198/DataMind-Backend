import json
import numpy as np
from fastapi import APIRouter, HTTPException
from app.models.schema import QueryRequest, QueryResponse
from app.services.pandas_service import execute_pandas_code, get_column_info
from app.services.ai_service import generate_pandas_code, detect_chart_type

router = APIRouter()


def convert_numpy(obj):
    """Convert numpy types to Python natives for JSON serialization."""
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


@router.post("/query", response_model=QueryResponse)
async def run_query(request: QueryRequest):
    col_info = get_column_info()
    if not col_info:
        raise HTTPException(status_code=400, detail="No CSV uploaded. Upload a file first.")

    # Step 1: Generate pandas code via AI
    success, code_or_error = generate_pandas_code(request.query, col_info)
    if not success:
        return QueryResponse(success=False, error=f"AI code gen failed: {code_or_error}")

    # Step 2: Execute safely
    exec_success, result, error = execute_pandas_code(code_or_error)
    if not exec_success:
        return QueryResponse(success=False, error=f"Execution error: {error}")

    # Step 3: Convert pandas/numpy → pure Python
    if hasattr(result, "to_dict"):
        result = result.to_dict()

    # Deep convert all numpy types
    result = json.loads(json.dumps(result, default=convert_numpy))

    # Step 4: Detect chart type + columns
    chart_type = detect_chart_type(request.query, result)
    columns = list(result[0].keys()) if result and isinstance(result, list) else []

    return QueryResponse(
        success=True,
        data=result,
        columns=columns,
        chart_type=chart_type
    )