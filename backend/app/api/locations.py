"""
Locations API Routes - FastAPI (Google Maps Integration)
TODO: Migrate from Flask to FastAPI (stub for now)
"""
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.database import get_db
from app.auth_utils import get_current_user
from app.models import User

router = APIRouter()


@router.get("/")
async def get_locations(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Get locations as GeoJSON"""
    # TODO: Implement location retrieval
    return {"message": "Locations endpoint - to be implemented", "type": "FeatureCollection", "features": []}


@router.get("/heatmap")
async def get_heatmap_data(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Get heatmap data"""
    # TODO: Implement heatmap data
    return {"message": "Heatmap endpoint - to be implemented", "data": []}
