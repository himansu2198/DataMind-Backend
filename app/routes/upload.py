from fastapi import APIRouter, UploadFile, File, HTTPException
from app.services.pandas_service import store_dataframe, get_column_info
from app.utils.helpers import parse_csv, df_summary

router = APIRouter()

@router.post("/upload")
async def upload_csv(file: UploadFile = File(...)):
    """Upload CSV → parse → store in memory → return preview."""
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files allowed")

    try:
        contents = await file.read()
        df = parse_csv(contents)
        store_dataframe(df)
        summary = df_summary(df)
        return {
            "success": True,
            "message": f"CSV loaded: {summary['rows']} rows, {summary['columns']} columns",
            **summary
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))