"""
Detections API Routes - FastAPI
TODO: Migrate from Flask to FastAPI (stub for now)
"""
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.database import get_db
from app.auth_utils import get_current_user
from app.models import User

router = APIRouter()


@router.get("/")
async def list_detections(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """List all detections"""
    # TODO: Implement detection listing
    return {"message": "Detections endpoint - to be implemented", "detections": []}


@router.get("/{detection_id}")
async def get_detection(
    detection_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Get detection details"""
    # TODO: Implement detection retrieval
    return {"message": f"Get detection {detection_id} - to be implemented"}
