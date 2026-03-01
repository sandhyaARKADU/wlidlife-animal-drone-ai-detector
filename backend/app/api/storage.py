"""
Storage API Routes - FastAPI
Complete implementation for storage provider management and file operations
"""
import json
import uuid
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, File, UploadFile, Form, Query
from sqlalchemy.orm import Session
from pydantic import BaseModel, Field
from datetime import datetime

from app.database import get_db
from app.auth_utils import get_current_user, get_optional_user
from app.models import User
from app.services.storage import StorageFactory, StorageFile

router = APIRouter(tags=["Storage"])


# Pydantic models for request/response
class StorageConfigCreate(BaseModel):
    provider: str = Field(..., description="Storage provider: s3, gdrive, azure, local")
    name: str = Field(..., description="Configuration name")
    config: dict = Field(..., description="Provider-specific configuration")


class StorageConfigResponse(BaseModel):
    id: str
    user_id: str
    provider: str
    name: str
    is_active: bool
    last_synced: Optional[str] = None
    created_at: str
    updated_at: str


class FileListResponse(BaseModel):
    files: List[dict]
    path: str
    total: int


@router.get("/providers")
async def list_providers():
    """Get list of supported storage providers"""
    return {
        "providers": [
            {
                "id": "s3",
                "name": "AWS S3",
                "description": "Amazon Simple Storage Service",
                "requires_auth": True,
                "config_fields": ["access_key_id", "secret_access_key", "bucket", "region"]
            },
            {
                "id": "gdrive",
                "name": "Google Drive",
                "description": "Google Drive cloud storage",
                "requires_auth": True,
                "config_fields": ["client_id", "client_secret", "access_token", "refresh_token", "folder_id"]
            },
            {
                "id": "azure",
                "name": "Azure Blob Storage",
                "description": "Microsoft Azure Blob Storage",
                "requires_auth": True,
                "config_fields": ["account_name", "account_key", "container", "connection_string"]
            },
            {
                "id": "local",
                "name": "Local Storage",
                "description": "Local filesystem storage",
                "requires_auth": False,
                "config_fields": ["base_path"]
            }
        ]
    }


@router.get("/configs")
async def list_storage_configs(
    current_user: User = Depends(get_optional_user),
    db: Session = Depends(get_db)
):
    """List all storage configurations for the current user"""
    try:
        # Import here to avoid circular imports
        from app.models import StorageConfig
        
        # If no user is logged in, return empty configs
        if not current_user:
            return {
                "success": True,
                "configs": [],
                "message": "No user logged in - showing no configs"
            }
        
        configs = db.query(StorageConfig).filter(
            StorageConfig.user_id == current_user.id
        ).all()
        
        return {
            "success": True,
            "configs": [config.to_dict(include_config=False) for config in configs]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error listing configs: {str(e)}")


@router.post("/configs")
async def create_storage_config(
    config_data: StorageConfigCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Create a new storage configuration"""
    try:
        from app.models import StorageConfig
        
        # Validate provider
        valid_providers = ['s3', 'gdrive', 'azure', 'local']
        if config_data.provider not in valid_providers:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid provider. Must be one of: {', '.join(valid_providers)}"
            )
        
        # Check for duplicate name
        existing = db.query(StorageConfig).filter(
            StorageConfig.user_id == current_user.id,
            StorageConfig.provider == config_data.provider,
            StorageConfig.name == config_data.name
        ).first()
        
        if existing:
            raise HTTPException(
                status_code=400,
                detail=f"Configuration with name '{config_data.name}' already exists for provider '{config_data.provider}'"
            )
        
        # Validate config based on provider
        _validate_storage_config(config_data.provider, config_data.config)
        
        # Create storage config
        storage_config = StorageConfig(
            id=str(uuid.uuid4()),
            user_id=current_user.id,
            provider=config_data.provider,
            name=config_data.name,
            is_active=True
        )
        storage_config.set_config(config_data.config)
        
        db.add(storage_config)
        db.commit()
        db.refresh(storage_config)
        
        return {
            "success": True,
            "config": storage_config.to_dict(include_config=False),
            "message": "Storage configuration created successfully"
        }
    except HTTPException:
        raise
    except Exception as e:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"Error creating config: {str(e)}")


@router.get("/configs/{config_id}")
async def get_storage_config(
    config_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Get a specific storage configuration"""
    try:
        from app.models import StorageConfig
        
        config = db.query(StorageConfig).filter(
            StorageConfig.id == config_id,
            StorageConfig.user_id == current_user.id
        ).first()
        
        if not config:
            raise HTTPException(status_code=404, detail="Storage configuration not found")
        
        return {
            "success": True,
            "config": config.to_dict(include_config=True)
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting config: {str(e)}")


@router.delete("/configs/{config_id}")
async def delete_storage_config(
    config_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Delete a storage configuration"""
    try:
        from app.models import StorageConfig
        
        config = db.query(StorageConfig).filter(
            StorageConfig.id == config_id,
            StorageConfig.user_id == current_user.id
        ).first()
        
        if not config:
            raise HTTPException(status_code=404, detail="Storage configuration not found")
        
        db.delete(config)
        db.commit()
        
        return {
            "success": True,
            "message": "Storage configuration deleted successfully"
        }
    except HTTPException:
        raise
    except Exception as e:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"Error deleting config: {str(e)}")


@router.get("/configs/{config_id}/list")
async def list_storage_files(
    config_id: str,
    path: str = Query("", description="Path/folder to list"),
    extensions: Optional[str] = Query(None, description="Comma-separated file extensions to filter"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """List files from a storage configuration"""
    try:
        from app.models import StorageConfig
        
        config = db.query(StorageConfig).filter(
            StorageConfig.id == config_id,
            StorageConfig.user_id == current_user.id,
            StorageConfig.is_active == True
        ).first()
        
        if not config:
            raise HTTPException(status_code=404, detail="Storage configuration not found or inactive")
        
        # Get storage service
        storage_config_dict = config.get_config()
        storage_service = StorageFactory.get_service(
            storage_type=config.provider,
            **storage_config_dict
        )
        
        # Parse extensions filter
        ext_list = [ext.strip() for ext in extensions.split(',')] if extensions else None
        
        # List files
        files = storage_service.list_files(path=path, extensions=ext_list)
        
        return {
            "success": True,
            "files": [file.to_dict() for file in files],
            "path": path,
            "total": len(files)
        }
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error listing files: {str(e)}")


@router.post("/configs/{config_id}/import")
async def import_from_storage(
    config_id: str,
    file_paths: List[str] = Form(..., description="List of file paths to import"),
    mission_id: str = Form(..., description="Mission ID to associate with"),
    current_user: User = Depends(get_optional_user),
    db: Session = Depends(get_db)
):
    """Import files from storage and trigger analysis"""
    try:
        from app.models import StorageConfig
        from app.models import Mission
        
        config = db.query(StorageConfig).filter(
            StorageConfig.id == config_id,
            StorageConfig.user_id == current_user.id if current_user else None,
            StorageConfig.is_active == True
        ).first()
        
        if not config:
            raise HTTPException(status_code=404, detail="Storage configuration not found or inactive")
        
        # Get or create mission
        mission = db.query(Mission).filter(Mission.id == mission_id).first()
        if not mission and current_user:
            # Map storage provider to valid Mission ENUM values
            # Mission ENUM: 'upload', 's3', 'gdrive', 'azure', 'local'
            provider_map = {'google_drive': 'gdrive', 'gcs': 'local'}
            mission_source_type = provider_map.get(config.provider, config.provider)
            
            mission = Mission(
                id=mission_id,
                user_id=current_user.id,
                name=f"Import from {config.name}",
                source_type=mission_source_type,
                status='processing'
            )
            db.add(mission)
            db.flush()
        
        # Get storage service
        storage_config_dict = config.get_config()
        storage_service = StorageFactory.get_service(
            storage_type=config.provider,
            **storage_config_dict
        )
        
        imported_files = []
        errors = []
        
        for file_path in file_paths:
            try:
                # Download file to memory
                file_data = storage_service.download_to_memory(file_path)
                
                # TODO: Trigger analysis pipeline
                # For now, just return file info
                file_info = storage_service.get_file_metadata(file_path)
                
                imported_files.append({
                    "path": file_path,
                    "name": file_info.name if file_info else file_path.split('/')[-1],
                    "size": len(file_data),
                    "status": "imported"
                })
            except Exception as e:
                errors.append({
                    "path": file_path,
                    "error": str(e)
                })
        
        # Update last_synced
        config.last_synced = datetime.utcnow()
        db.commit()
        
        return {
            "success": True,
            "imported": imported_files,
            "errors": errors,
            "total_imported": len(imported_files),
            "total_errors": len(errors)
        }
    except HTTPException:
        raise
    except Exception as e:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"Error importing files: {str(e)}")


@router.get("/configs/{config_id}/files/{file_path:path}")
async def get_file_metadata(
    config_id: str,
    file_path: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Get metadata for a specific file"""
    try:
        from app.models import StorageConfig
        
        config = db.query(StorageConfig).filter(
            StorageConfig.id == config_id,
            StorageConfig.user_id == current_user.id,
            StorageConfig.is_active == True
        ).first()
        
        if not config:
            raise HTTPException(status_code=404, detail="Storage configuration not found")
        
        storage_config_dict = config.get_config()
        storage_service = StorageFactory.get_service(
            storage_type=config.provider,
            **storage_config_dict
        )
        
        file_info = storage_service.get_file_metadata(file_path)
        
        if not file_info:
            raise HTTPException(status_code=404, detail="File not found")
        
        return {
            "success": True,
            "file": file_info.to_dict()
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting file metadata: {str(e)}")


@router.get("/configs/{config_id}/files/{file_path:path}/url")
async def get_file_url(
    config_id: str,
    file_path: str,
    expires_in: int = Query(3600, description="URL expiry in seconds"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Get a signed/public URL for a file"""
    try:
        from app.models import StorageConfig
        
        config = db.query(StorageConfig).filter(
            StorageConfig.id == config_id,
            StorageConfig.user_id == current_user.id,
            StorageConfig.is_active == True
        ).first()
        
        if not config:
            raise HTTPException(status_code=404, detail="Storage configuration not found")
        
        storage_config_dict = config.get_config()
        storage_service = StorageFactory.get_service(
            storage_type=config.provider,
            **storage_config_dict
        )
        
        url = storage_service.get_file_url(file_path, expiry_seconds=expires_in)
        
        return {
            "success": True,
            "url": url,
            "expires_in": expires_in
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting file URL: {str(e)}")


def _validate_storage_config(provider: str, config: dict):
    """Validate storage configuration based on provider"""
    if provider == 's3':
        required = ['access_key_id', 'secret_access_key', 'bucket']
        missing = [field for field in required if field not in config]
        if missing:
            raise HTTPException(
                status_code=400,
                detail=f"Missing required fields for S3: {', '.join(missing)}"
            )
    elif provider == 'gdrive':
        required = ['client_id', 'client_secret']
        missing = [field for field in required if field not in config]
        if missing:
            raise HTTPException(
                status_code=400,
                detail=f"Missing required fields for Google Drive: {', '.join(missing)}"
            )
    elif provider == 'azure':
        if 'connection_string' not in config and ('account_name' not in config or 'account_key' not in config):
            raise HTTPException(
                status_code=400,
                detail="Azure config requires either 'connection_string' or both 'account_name' and 'account_key'"
            )
    elif provider == 'local':
        if 'base_path' not in config:
            raise HTTPException(
                status_code=400,
                detail="Local storage requires 'base_path' field"
            )
