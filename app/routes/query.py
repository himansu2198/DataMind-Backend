from fastapi import APIRouter, HTTPException
from app.models.schema import QueryRequest, QueryResponse
from app.services.pandas_service import execute_pandas_code, get_column_info
from app.services.ai_service import generate_pandas_code, detect_chart_type

router = APIRouter()

@router.post("/query", response_model=QueryResponse)
async def run_query(request: QueryRequest):
    """Natural language → pandas code → execute → return result."""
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

    # Step 3: Detect chart type
    chart_type = detect_chart_type(request.query, result)

    # Step 4: Get column names for chart
    columns = list(result[0].keys()) if result and isinstance(result, list) else []

    return QueryResponse(
        success=True,
        data=result,
        columns=columns,
        chart_type=chart_type
    )