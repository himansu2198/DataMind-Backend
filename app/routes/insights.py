from fastapi import APIRouter
from app.models.schema import InsightRequest, InsightResponse
from app.services.ai_service import generate_insight

router = APIRouter()

@router.post("/insights", response_model=InsightResponse)
async def get_insights(request: InsightRequest):
    """Generate AI insight text from query result."""
    success, insight = generate_insight(request.query, request.result)
    if not success:
        return InsightResponse(success=False, error=insight)
    return InsightResponse(success=True, insight=insight)