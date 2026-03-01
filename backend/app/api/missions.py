"""
Missions API Routes - FastAPI
TODO: Migrate from Flask to FastAPI (stub for now)
"""
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from typing import List

from app.database import get_db
from app.auth_utils import get_current_user
from app.models import User

router = APIRouter()


@router.get("/")
async def list_missions(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """List all missions for the current user"""
    # TODO: Implement mission listing
    return {"message": "Missions endpoint - to be implemented", "missions": []}


@router.post("/")
async def create_mission(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Create a new mission"""
    # TODO: Implement mission creation
    return {"message": "Mission creation - to be implemented"}


@router.get("/{mission_id}")
async def get_mission(
    mission_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Get mission details"""
    # TODO: Implement mission retrieval
    return {"message": f"Get mission {mission_id} - to be implemented"}
