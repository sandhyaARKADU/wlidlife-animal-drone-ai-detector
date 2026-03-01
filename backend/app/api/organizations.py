"""
Organizations and API Keys API Routes
Multi-tenancy, team management, and API key management
"""
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from typing import Optional, List
from datetime import datetime, timedelta
from pydantic import BaseModel, EmailStr
import re

from app.database import get_db
from app.auth_utils import get_current_user, require_role
from app.models import User, Organization, OrganizationMember, APIKey, UsageRecord, TIER_LIMITS


router = APIRouter(tags=["organizations"])


# =============================================================================
# REQUEST/RESPONSE MODELS
# =============================================================================

class CreateOrganizationRequest(BaseModel):
    name: str
    slug: Optional[str] = None
    description: Optional[str] = None


class UpdateOrganizationRequest(BaseModel):
    name: Optional[str] = None
    description: Optional[str] = None


class InviteMemberRequest(BaseModel):
    email: EmailStr
    role: str = "member"


class CreateAPIKeyRequest(BaseModel):
    name: str
    scopes: List[str] = ["read"]
    expires_in_days: Optional[int] = None
    rate_limit_per_minute: int = 60


# =============================================================================
# ORGANIZATION ENDPOINTS
# =============================================================================

@router.post("")
async def create_organization(
    request: CreateOrganizationRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Create a new organization.
    The creating user becomes the owner.
    """
    # Generate slug from name if not provided
    slug = request.slug or re.sub(r'[^a-z0-9]+', '-', request.name.lower()).strip('-')
    
    # Check if slug is unique
    existing = db.query(Organization).filter(Organization.slug == slug).first()
    if existing:
        raise HTTPException(status_code=400, detail=f"Organization slug '{slug}' already exists")
    
    # Get tier limits
    tier = 'free'
    limits = TIER_LIMITS[tier]
    
    # Create organization
    org = Organization(
        name=request.name,
        slug=slug,
        description=request.description,
        tier=tier,
        monthly_image_limit=limits['monthly_image_limit'],
        monthly_video_minutes_limit=limits['monthly_video_minutes_limit'],
        max_users=limits['max_users'],
        max_storage_gb=limits['max_storage_gb'],
        features=limits['features'],
    )
    db.add(org)
    db.flush()
    
    # Add creator as owner
    member = OrganizationMember(
        organization_id=org.id,
        user_id=current_user.id,
        role='owner',
        status='active',
        joined_at=datetime.utcnow(),
    )
    db.add(member)
    
    db.commit()
    db.refresh(org)
    
    return {
        "success": True,
        "organization": org.to_dict(),
        "message": f"Organization '{org.name}' created successfully"
    }


@router.get("")
async def list_organizations(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    List organizations the current user belongs to.
    """
    memberships = db.query(OrganizationMember).filter(
        OrganizationMember.user_id == current_user.id,
        OrganizationMember.status == 'active'
    ).all()
    
    organizations = []
    for membership in memberships:
        org_data = membership.organization.to_dict()
        org_data['my_role'] = membership.role
        organizations.append(org_data)
    
    return {
        "success": True,
        "organizations": organizations
    }


@router.get("/{org_id}")
async def get_organization(
    org_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Get organization details.
    """
    # Check membership
    membership = db.query(OrganizationMember).filter(
        OrganizationMember.organization_id == org_id,
        OrganizationMember.user_id == current_user.id,
        OrganizationMember.status == 'active'
    ).first()
    
    if not membership:
        raise HTTPException(status_code=404, detail="Organization not found or access denied")
    
    org = membership.organization
    
    # Get member count
    member_count = db.query(OrganizationMember).filter(
        OrganizationMember.organization_id == org_id,
        OrganizationMember.status == 'active'
    ).count()
    
    org_data = org.to_dict()
    org_data['member_count'] = member_count
    org_data['my_role'] = membership.role
    
    return {
        "success": True,
        "organization": org_data
    }


@router.put("/{org_id}")
async def update_organization(
    org_id: str,
    request: UpdateOrganizationRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Update organization (admin/owner only).
    """
    # Check admin membership
    membership = db.query(OrganizationMember).filter(
        OrganizationMember.organization_id == org_id,
        OrganizationMember.user_id == current_user.id,
        OrganizationMember.role.in_(['owner', 'admin']),
        OrganizationMember.status == 'active'
    ).first()
    
    if not membership:
        raise HTTPException(status_code=403, detail="Admin or owner access required")
    
    org = membership.organization
    
    if request.name:
        org.name = request.name
    if request.description is not None:
        org.description = request.description
    
    db.commit()
    
    return {
        "success": True,
        "organization": org.to_dict()
    }


# =============================================================================
# MEMBER MANAGEMENT
# =============================================================================

@router.get("/{org_id}/members")
async def list_members(
    org_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    List organization members.
    """
    # Check membership
    membership = db.query(OrganizationMember).filter(
        OrganizationMember.organization_id == org_id,
        OrganizationMember.user_id == current_user.id,
        OrganizationMember.status == 'active'
    ).first()
    
    if not membership:
        raise HTTPException(status_code=404, detail="Organization not found or access denied")
    
    members = db.query(OrganizationMember).filter(
        OrganizationMember.organization_id == org_id
    ).all()
    
    member_list = []
    for m in members:
        member_data = m.to_dict()
        member_data['user'] = {
            'id': m.user.id,
            'email': m.user.email,
            'name': m.user.name,
        }
        member_list.append(member_data)
    
    return {
        "success": True,
        "members": member_list
    }


@router.post("/{org_id}/members")
async def invite_member(
    org_id: str,
    request: InviteMemberRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Invite a new member to the organization (admin/owner only).
    """
    # Check admin membership
    membership = db.query(OrganizationMember).filter(
        OrganizationMember.organization_id == org_id,
        OrganizationMember.user_id == current_user.id,
        OrganizationMember.role.in_(['owner', 'admin']),
        OrganizationMember.status == 'active'
    ).first()
    
    if not membership:
        raise HTTPException(status_code=403, detail="Admin or owner access required")
    
    org = membership.organization
    
    # Check member limit
    current_member_count = db.query(OrganizationMember).filter(
        OrganizationMember.organization_id == org_id,
        OrganizationMember.status.in_(['active', 'pending'])
    ).count()
    
    if org.max_users > 0 and current_member_count >= org.max_users:
        raise HTTPException(
            status_code=400, 
            detail=f"Organization has reached maximum member limit ({org.max_users})"
        )
    
    # Find user by email
    invited_user = db.query(User).filter(User.email == request.email).first()
    
    if not invited_user:
        # In production, would send an email invitation
        raise HTTPException(status_code=404, detail="User not found. They must create an account first.")
    
    # Check if already a member
    existing = db.query(OrganizationMember).filter(
        OrganizationMember.organization_id == org_id,
        OrganizationMember.user_id == invited_user.id
    ).first()
    
    if existing:
        raise HTTPException(status_code=400, detail="User is already a member")
    
    # Create membership
    new_member = OrganizationMember(
        organization_id=org_id,
        user_id=invited_user.id,
        role=request.role,
        status='active',  # In production, might be 'pending' until accepted
        invited_by=current_user.id,
        joined_at=datetime.utcnow(),
    )
    db.add(new_member)
    db.commit()
    
    return {
        "success": True,
        "member": new_member.to_dict(),
        "message": f"User {request.email} added to organization"
    }


@router.delete("/{org_id}/members/{user_id}")
async def remove_member(
    org_id: str,
    user_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Remove a member from the organization (admin/owner only).
    """
    # Check admin membership
    my_membership = db.query(OrganizationMember).filter(
        OrganizationMember.organization_id == org_id,
        OrganizationMember.user_id == current_user.id,
        OrganizationMember.role.in_(['owner', 'admin']),
        OrganizationMember.status == 'active'
    ).first()
    
    if not my_membership:
        raise HTTPException(status_code=403, detail="Admin or owner access required")
    
    # Find target membership
    target_membership = db.query(OrganizationMember).filter(
        OrganizationMember.organization_id == org_id,
        OrganizationMember.user_id == user_id
    ).first()
    
    if not target_membership:
        raise HTTPException(status_code=404, detail="Member not found")
    
    # Cannot remove owner
    if target_membership.role == 'owner':
        raise HTTPException(status_code=400, detail="Cannot remove the owner")
    
    db.delete(target_membership)
    db.commit()
    
    return {
        "success": True,
        "message": "Member removed from organization"
    }


# =============================================================================
# API KEY MANAGEMENT
# =============================================================================

@router.get("/{org_id}/api-keys")
async def list_api_keys(
    org_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    List API keys for an organization.
    """
    # Check membership
    membership = db.query(OrganizationMember).filter(
        OrganizationMember.organization_id == org_id,
        OrganizationMember.user_id == current_user.id,
        OrganizationMember.role.in_(['owner', 'admin']),
        OrganizationMember.status == 'active'
    ).first()
    
    if not membership:
        raise HTTPException(status_code=403, detail="Admin or owner access required")
    
    api_keys = db.query(APIKey).filter(
        APIKey.organization_id == org_id,
        APIKey.is_active == True
    ).all()
    
    return {
        "success": True,
        "api_keys": [k.to_dict() for k in api_keys]
    }


@router.post("/{org_id}/api-keys")
async def create_api_key(
    org_id: str,
    request: CreateAPIKeyRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Create a new API key.
    The full key is only shown once upon creation.
    """
    # Check admin membership
    membership = db.query(OrganizationMember).filter(
        OrganizationMember.organization_id == org_id,
        OrganizationMember.user_id == current_user.id,
        OrganizationMember.role.in_(['owner', 'admin']),
        OrganizationMember.status == 'active'
    ).first()
    
    if not membership:
        raise HTTPException(status_code=403, detail="Admin or owner access required")
    
    org = membership.organization
    
    # Check API key limit
    limits = TIER_LIMITS.get(org.tier, TIER_LIMITS['free'])
    max_keys = limits.get('max_api_keys', 1)
    
    current_key_count = db.query(APIKey).filter(
        APIKey.organization_id == org_id,
        APIKey.is_active == True
    ).count()
    
    if max_keys > 0 and current_key_count >= max_keys:
        raise HTTPException(
            status_code=400,
            detail=f"Organization has reached maximum API key limit ({max_keys})"
        )
    
    # Generate key
    full_key, key_prefix, key_hash = APIKey.generate_key()
    
    # Calculate expiration
    expires_at = None
    if request.expires_in_days:
        expires_at = datetime.utcnow() + timedelta(days=request.expires_in_days)
    
    # Create API key
    api_key = APIKey(
        organization_id=org_id,
        created_by=current_user.id,
        name=request.name,
        key_prefix=key_prefix,
        key_hash=key_hash,
        scopes=request.scopes,
        rate_limit_per_minute=request.rate_limit_per_minute,
        expires_at=expires_at,
    )
    db.add(api_key)
    db.commit()
    db.refresh(api_key)
    
    # Return with full key (only shown once)
    response = api_key.to_dict()
    response['key'] = full_key  # Only returned on creation
    
    return {
        "success": True,
        "api_key": response,
        "message": "API key created. Save the key now - it won't be shown again!"
    }


@router.delete("/{org_id}/api-keys/{key_id}")
async def revoke_api_key(
    org_id: str,
    key_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Revoke an API key.
    """
    # Check admin membership
    membership = db.query(OrganizationMember).filter(
        OrganizationMember.organization_id == org_id,
        OrganizationMember.user_id == current_user.id,
        OrganizationMember.role.in_(['owner', 'admin']),
        OrganizationMember.status == 'active'
    ).first()
    
    if not membership:
        raise HTTPException(status_code=403, detail="Admin or owner access required")
    
    api_key = db.query(APIKey).filter(
        APIKey.id == key_id,
        APIKey.organization_id == org_id
    ).first()
    
    if not api_key:
        raise HTTPException(status_code=404, detail="API key not found")
    
    api_key.is_active = False
    api_key.revoked_at = datetime.utcnow()
    db.commit()
    
    return {
        "success": True,
        "message": "API key revoked"
    }


# =============================================================================
# USAGE & BILLING
# =============================================================================

@router.get("/{org_id}/usage")
async def get_usage(
    org_id: str,
    period: Optional[str] = None,  # YYYY-MM format
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Get usage statistics for the current billing period.
    """
    # Check membership
    membership = db.query(OrganizationMember).filter(
        OrganizationMember.organization_id == org_id,
        OrganizationMember.user_id == current_user.id,
        OrganizationMember.status == 'active'
    ).first()
    
    if not membership:
        raise HTTPException(status_code=404, detail="Organization not found or access denied")
    
    org = membership.organization
    
    # Default to current month
    if not period:
        period = datetime.utcnow().strftime('%Y-%m')
    
    # Get usage records
    records = db.query(UsageRecord).filter(
        UsageRecord.organization_id == org_id,
        UsageRecord.billing_period == period
    ).all()
    
    # Aggregate by type
    usage_by_type = {}
    total_cost = 0
    
    for record in records:
        usage_type = record.usage_type
        if usage_type not in usage_by_type:
            usage_by_type[usage_type] = {
                'quantity': 0,
                'cost_units': 0,
            }
        usage_by_type[usage_type]['quantity'] += record.quantity
        usage_by_type[usage_type]['cost_units'] += record.cost_units
        total_cost += record.cost_units
    
    # Calculate limits and percentages
    image_usage = usage_by_type.get('image_analysis', {}).get('quantity', 0)
    video_usage = usage_by_type.get('video_analysis', {}).get('quantity', 0)
    
    return {
        "success": True,
        "period": period,
        "usage": usage_by_type,
        "summary": {
            "images_analyzed": image_usage,
            "images_limit": org.monthly_image_limit,
            "images_percent": (image_usage / org.monthly_image_limit * 100) if org.monthly_image_limit > 0 else 0,
            "video_minutes": video_usage,
            "video_minutes_limit": org.monthly_video_minutes_limit,
            "video_percent": (video_usage / org.monthly_video_minutes_limit * 100) if org.monthly_video_minutes_limit > 0 else 0,
            "total_cost_units": total_cost,
        },
        "tier": org.tier,
        "limits": {
            "monthly_image_limit": org.monthly_image_limit,
            "monthly_video_minutes_limit": org.monthly_video_minutes_limit,
        }
    }


@router.get("/{org_id}/usage/history")
async def get_usage_history(
    org_id: str,
    months: int = Query(6, ge=1, le=24),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Get usage history for past billing periods.
    """
    # Check membership
    membership = db.query(OrganizationMember).filter(
        OrganizationMember.organization_id == org_id,
        OrganizationMember.user_id == current_user.id,
        OrganizationMember.status == 'active'
    ).first()
    
    if not membership:
        raise HTTPException(status_code=404, detail="Organization not found or access denied")
    
    # Get all usage records grouped by period
    from sqlalchemy import func
    
    results = db.query(
        UsageRecord.billing_period,
        UsageRecord.usage_type,
        func.sum(UsageRecord.quantity).label('total_quantity'),
        func.sum(UsageRecord.cost_units).label('total_cost')
    ).filter(
        UsageRecord.organization_id == org_id
    ).group_by(
        UsageRecord.billing_period,
        UsageRecord.usage_type
    ).order_by(
        UsageRecord.billing_period.desc()
    ).all()
    
    # Organize by period
    history = {}
    for row in results:
        period = row.billing_period
        if period not in history:
            history[period] = {}
        history[period][row.usage_type] = {
            'quantity': row.total_quantity,
            'cost_units': row.total_cost,
        }
    
    return {
        "success": True,
        "history": history
    }
