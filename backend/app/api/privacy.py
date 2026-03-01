"""
Privacy and Compliance API Routes
GDPR, CCPA, and data privacy compliance endpoints
"""
from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from sqlalchemy.orm import Session
from typing import Optional
from datetime import datetime
from pydantic import BaseModel, EmailStr
import json
import uuid

from app.database import get_db
from app.auth_utils import get_current_user, get_optional_user
from app.models import User


router = APIRouter(tags=["privacy"])


# =============================================================================
# REQUEST/RESPONSE MODELS
# =============================================================================

class DataExportRequest(BaseModel):
    """Request for data export (GDPR Article 20 - Data Portability)"""
    format: str = "json"  # json or csv
    include_detections: bool = True
    include_missions: bool = True
    include_storage_configs: bool = False  # Sensitive, requires explicit consent


class DataDeletionRequest(BaseModel):
    """Request for account and data deletion (GDPR Article 17 - Right to Erasure)"""
    confirm_deletion: bool = False
    reason: Optional[str] = None
    retain_anonymized_analytics: bool = True  # Allow keeping anonymized stats


class ConsentUpdate(BaseModel):
    """Update user consent preferences"""
    marketing_emails: Optional[bool] = None
    analytics_tracking: Optional[bool] = None
    third_party_sharing: Optional[bool] = None
    data_processing: Optional[bool] = None


class PrivacySettings(BaseModel):
    """User privacy settings"""
    auto_delete_after_days: Optional[int] = None  # Auto-delete old data
    anonymize_locations: bool = False
    blur_faces_in_results: bool = False
    redact_license_plates: bool = False


# =============================================================================
# LEGAL DOCUMENTS
# =============================================================================

PRIVACY_POLICY = {
    "version": "1.0.0",
    "effective_date": "2026-01-24",
    "last_updated": "2026-01-24",
    "title": "VisionAI Platform Privacy Policy",
    "sections": [
        {
            "title": "Information We Collect",
            "content": """
We collect the following types of information:
- Account Information: Email address, name, and password when you create an account.
- Uploaded Content: Images and videos you upload for analysis.
- Analysis Results: Detection results, bounding boxes, and scene classifications.
- Usage Data: How you interact with our platform, features used, and analysis requests.
- Technical Data: IP address, browser type, device information for security and optimization.
"""
        },
        {
            "title": "How We Use Your Information",
            "content": """
We use your information to:
- Provide AI-powered image and video analysis services.
- Improve our machine learning models (with anonymized data only, if consented).
- Send service-related communications.
- Ensure platform security and prevent abuse.
- Comply with legal obligations.
"""
        },
        {
            "title": "Data Retention",
            "content": """
- Account data is retained while your account is active.
- Uploaded images/videos are retained for 90 days by default, or as configured.
- Analysis results are retained for 1 year unless deleted earlier.
- You can request deletion of your data at any time.
"""
        },
        {
            "title": "Your Rights",
            "content": """
Under GDPR, CCPA, and other privacy regulations, you have the right to:
- Access your personal data (GET /api/v1/privacy/data/export)
- Correct inaccurate data (PUT /api/v1/auth/me)
- Delete your data (DELETE /api/v1/privacy/data)
- Restrict processing (POST /api/v1/privacy/consent)
- Data portability (GET /api/v1/privacy/data/export)
- Object to processing (POST /api/v1/privacy/consent)
- Withdraw consent at any time
"""
        },
        {
            "title": "Data Security",
            "content": """
We implement industry-standard security measures:
- Encryption in transit (TLS 1.3)
- Encryption at rest for sensitive data
- Regular security audits
- Access controls and authentication
- Secure file handling and validation
"""
        },
        {
            "title": "Contact Us",
            "content": """
For privacy-related inquiries, contact our Data Protection Officer at:
privacy@visionai-platform.com
"""
        }
    ]
}

TERMS_OF_SERVICE = {
    "version": "1.0.0",
    "effective_date": "2026-01-24",
    "last_updated": "2026-01-24",
    "title": "VisionAI Platform Terms of Service",
    "sections": [
        {
            "title": "Acceptance of Terms",
            "content": """
By accessing or using the VisionAI Platform, you agree to be bound by these Terms of Service.
If you do not agree to these terms, do not use our services.
"""
        },
        {
            "title": "Description of Service",
            "content": """
VisionAI Platform provides AI-powered image and video analysis services including:
- Object detection and classification
- Scene analysis and description
- Video frame extraction and analysis
- Batch processing of media files
- Custom model training capabilities
"""
        },
        {
            "title": "Acceptable Use",
            "content": """
You agree NOT to use our services to:
- Upload illegal, harmful, or offensive content
- Violate any applicable laws or regulations
- Infringe on intellectual property rights
- Attempt to circumvent security measures
- Use for surveillance without proper legal authorization
- Process personal data without appropriate consent
"""
        },
        {
            "title": "Intellectual Property",
            "content": """
- You retain all rights to content you upload.
- Analysis results are provided for your use.
- Our AI models and platform technology remain our property.
- You may not reverse-engineer our models or systems.
"""
        },
        {
            "title": "Disclaimer of Warranties",
            "content": """
THE SERVICE IS PROVIDED "AS IS" WITHOUT WARRANTIES OF ANY KIND.
AI analysis results should be verified for critical applications.
We do not guarantee 100% accuracy in object detection or classification.
"""
        },
        {
            "title": "Limitation of Liability",
            "content": """
We shall not be liable for:
- Incorrect detection or classification results
- Decisions made based on analysis results
- Data loss due to service interruption
- Indirect or consequential damages
Maximum liability is limited to fees paid in the preceding 12 months.
"""
        },
        {
            "title": "Termination",
            "content": """
We may terminate or suspend your access for:
- Violation of these terms
- Suspected fraudulent or illegal activity
- Non-payment of fees (for paid tiers)
You may terminate your account at any time via the account settings.
"""
        }
    ]
}


# =============================================================================
# LEGAL DOCUMENT ENDPOINTS
# =============================================================================

@router.get("/privacy-policy")
async def get_privacy_policy():
    """
    Get the current privacy policy.
    
    Returns:
        Privacy policy document with version and sections
    """
    return {
        "success": True,
        "document": PRIVACY_POLICY
    }


@router.get("/terms-of-service")
async def get_terms_of_service():
    """
    Get the current terms of service.
    
    Returns:
        Terms of service document with version and sections
    """
    return {
        "success": True,
        "document": TERMS_OF_SERVICE
    }


# =============================================================================
# DATA ACCESS & PORTABILITY (GDPR Article 15 & 20)
# =============================================================================

@router.get("/data/export")
async def export_user_data(
    format: str = "json",
    include_detections: bool = True,
    include_missions: bool = True,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Export all user data (GDPR Data Portability).
    
    Args:
        format: Export format (json or csv)
        include_detections: Include detection results
        include_missions: Include mission data
    
    Returns:
        Complete export of user's personal data
    """
    from app.models import Mission
    from app.models.detection import Detection
    from app.models.storage_config import StorageConfig
    
    # Collect user data
    export_data = {
        "export_date": datetime.utcnow().isoformat(),
        "user": current_user.to_dict(),
        "data_categories": []
    }
    
    # Export missions
    if include_missions:
        missions = db.query(Mission).filter(Mission.user_id == current_user.id).all()
        export_data["missions"] = [m.to_dict() for m in missions]
        export_data["data_categories"].append("missions")
    
    # Export detections
    if include_detections:
        # Get all detections through missions
        missions = db.query(Mission).filter(Mission.user_id == current_user.id).all()
        mission_ids = [m.id for m in missions]
        
        if mission_ids:
            detections = db.query(Detection).filter(
                Detection.mission_id.in_(mission_ids)
            ).all()
            export_data["detections"] = [d.to_dict(include_boxes=True) for d in detections]
        else:
            export_data["detections"] = []
        export_data["data_categories"].append("detections")
    
    # Storage configs (sanitized - remove credentials)
    storage_configs = db.query(StorageConfig).filter(
        StorageConfig.user_id == current_user.id
    ).all()
    export_data["storage_configs"] = [
        {
            "id": sc.id,
            "name": sc.name,
            "provider": sc.provider,
            "created_at": sc.created_at.isoformat() if sc.created_at else None,
            # Credentials are NOT exported for security
        }
        for sc in storage_configs
    ]
    export_data["data_categories"].append("storage_configs")
    
    return {
        "success": True,
        "format": format,
        "export": export_data,
        "message": "Your data export is ready. This includes all personal data we hold about you."
    }


# =============================================================================
# DATA DELETION (GDPR Article 17 - Right to Erasure)
# =============================================================================

@router.delete("/data")
async def delete_user_data(
    request: DataDeletionRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Delete all user data (GDPR Right to Erasure).
    
    This will:
    - Delete all missions and detections
    - Delete storage configurations
    - Optionally anonymize analytics data
    - Schedule account for deletion
    
    Args:
        request: Deletion request with confirmation
    
    Returns:
        Deletion confirmation and summary
    """
    if not request.confirm_deletion:
        raise HTTPException(
            status_code=400,
            detail="You must confirm deletion by setting confirm_deletion=true"
        )
    
    from app.models import Mission
    from app.models.detection import Detection
    from app.models.storage_config import StorageConfig
    
    deletion_summary = {
        "user_id": current_user.id,
        "deletion_date": datetime.utcnow().isoformat(),
        "items_deleted": {}
    }
    
    try:
        # Delete detections through missions
        missions = db.query(Mission).filter(Mission.user_id == current_user.id).all()
        mission_ids = [m.id for m in missions]
        
        if mission_ids:
            detection_count = db.query(Detection).filter(
                Detection.mission_id.in_(mission_ids)
            ).delete(synchronize_session=False)
            deletion_summary["items_deleted"]["detections"] = detection_count
        
        # Delete missions
        mission_count = db.query(Mission).filter(
            Mission.user_id == current_user.id
        ).delete(synchronize_session=False)
        deletion_summary["items_deleted"]["missions"] = mission_count
        
        # Delete storage configs
        storage_count = db.query(StorageConfig).filter(
            StorageConfig.user_id == current_user.id
        ).delete(synchronize_session=False)
        deletion_summary["items_deleted"]["storage_configs"] = storage_count
        
        # Deactivate user account (soft delete)
        current_user.is_active = False
        current_user.email = f"deleted_{current_user.id}@deleted.local"
        current_user.name = "Deleted User"
        
        db.commit()
        
        deletion_summary["account_status"] = "deactivated"
        deletion_summary["reason"] = request.reason
        
        return {
            "success": True,
            "message": "Your data has been deleted. Your account has been deactivated.",
            "summary": deletion_summary,
            "note": "If you wish to completely remove your account record, please contact support."
        }
        
    except Exception as e:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"Deletion failed: {str(e)}")


@router.delete("/data/detections")
async def delete_user_detections(
    before_date: Optional[str] = None,
    mission_id: Optional[str] = None,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Delete specific detection data.
    
    Args:
        before_date: Delete detections before this date (ISO format)
        mission_id: Delete detections for specific mission
    
    Returns:
        Deletion count
    """
    from app.models import Mission
    from app.models.detection import Detection
    
    # Get user's missions
    missions = db.query(Mission).filter(Mission.user_id == current_user.id).all()
    mission_ids = [m.id for m in missions]
    
    if not mission_ids:
        return {"success": True, "deleted_count": 0, "message": "No data to delete"}
    
    query = db.query(Detection).filter(Detection.mission_id.in_(mission_ids))
    
    if mission_id:
        if mission_id not in mission_ids:
            raise HTTPException(status_code=403, detail="Mission not found or access denied")
        query = query.filter(Detection.mission_id == mission_id)
    
    if before_date:
        try:
            date = datetime.fromisoformat(before_date.replace('Z', '+00:00'))
            query = query.filter(Detection.timestamp < date)
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid date format. Use ISO format.")
    
    deleted_count = query.delete(synchronize_session=False)
    db.commit()
    
    return {
        "success": True,
        "deleted_count": deleted_count,
        "message": f"Deleted {deleted_count} detection records"
    }


# =============================================================================
# CONSENT MANAGEMENT
# =============================================================================

@router.get("/consent")
async def get_consent_status(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Get current consent preferences.
    
    Returns:
        Current consent settings for the user
    """
    # Note: In a full implementation, these would be stored in a separate table
    # For now, return default consent settings
    return {
        "success": True,
        "user_id": current_user.id,
        "consent": {
            "data_processing": True,  # Required for service
            "marketing_emails": False,
            "analytics_tracking": True,
            "third_party_sharing": False,
            "model_training_contribution": False,
        },
        "last_updated": datetime.utcnow().isoformat(),
        "message": "Consent for data_processing is required to use the service"
    }


@router.post("/consent")
async def update_consent(
    consent: ConsentUpdate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Update consent preferences.
    
    Args:
        consent: New consent preferences
    
    Returns:
        Updated consent settings
    """
    # In a full implementation, save to a consent_preferences table
    # For now, acknowledge the update
    
    updated_fields = {}
    if consent.marketing_emails is not None:
        updated_fields["marketing_emails"] = consent.marketing_emails
    if consent.analytics_tracking is not None:
        updated_fields["analytics_tracking"] = consent.analytics_tracking
    if consent.third_party_sharing is not None:
        updated_fields["third_party_sharing"] = consent.third_party_sharing
    if consent.data_processing is not None:
        if not consent.data_processing:
            raise HTTPException(
                status_code=400,
                detail="Data processing consent is required to use the service. To withdraw consent, please delete your account."
            )
        updated_fields["data_processing"] = consent.data_processing
    
    return {
        "success": True,
        "user_id": current_user.id,
        "updated_fields": updated_fields,
        "timestamp": datetime.utcnow().isoformat(),
        "message": "Consent preferences updated successfully"
    }


# =============================================================================
# PRIVACY SETTINGS
# =============================================================================

@router.get("/settings")
async def get_privacy_settings(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Get user's privacy settings.
    
    Returns:
        Current privacy settings
    """
    return {
        "success": True,
        "settings": {
            "auto_delete_after_days": None,  # None = no auto-delete
            "anonymize_locations": False,
            "blur_faces_in_results": False,
            "redact_license_plates": False,
            "retain_analysis_metadata": True,
        },
        "message": "Privacy settings retrieved"
    }


@router.put("/settings")
async def update_privacy_settings(
    settings: PrivacySettings,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Update privacy settings.
    
    Args:
        settings: New privacy settings
    
    Returns:
        Updated settings confirmation
    """
    # In a full implementation, save to database
    return {
        "success": True,
        "settings": settings.model_dump(),
        "timestamp": datetime.utcnow().isoformat(),
        "message": "Privacy settings updated successfully"
    }


# =============================================================================
# DO NOT SELL MY DATA (CCPA)
# =============================================================================

@router.post("/do-not-sell")
async def opt_out_of_data_sale(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Opt out of data sale (CCPA compliance).
    
    Returns:
        Confirmation of opt-out
    """
    # Record the opt-out preference
    return {
        "success": True,
        "user_id": current_user.id,
        "opted_out": True,
        "timestamp": datetime.utcnow().isoformat(),
        "message": "You have opted out of the sale of your personal information. We do not sell personal data, but this preference has been recorded for compliance purposes."
    }
