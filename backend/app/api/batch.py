"""
Batch Processing API Routes
Endpoints for bulk uploads, S3 imports, job management, and batch analysis with progress tracking
"""
from fastapi import APIRouter, Depends, File, UploadFile, HTTPException, Form, Query, BackgroundTasks
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session
from typing import Optional, List
from datetime import datetime
from pydantic import BaseModel
import json

from app.database import get_db
from app.auth_utils import get_current_user, get_optional_user
from app.models import User
from app.services.batch.processor import BatchProcessor, get_batch_processor, BatchJobStatus
from app.services.batch.poller import StoragePoller, get_storage_poller
from app.services.batch.scheduler import BatchScheduler, get_batch_scheduler
from app.utils.security import InputValidator, FileValidationError

router = APIRouter(tags=["batch"])


# Pydantic models for request validation
class S3ImportRequest(BaseModel):
    storage_config_id: str
    paths: List[str]
    mission_id: Optional[str] = None
    recursive: bool = False
    extensions: Optional[List[str]] = None
    max_files: int = 100
    frame_interval: float = 1.0
    max_frames: int = 30


class GoogleDriveImportRequest(BaseModel):
    storage_config_id: str
    folder_id: str
    mission_id: Optional[str] = None
    recursive: bool = False
    extensions: Optional[List[str]] = None
    max_files: int = 100
    frame_interval: float = 1.0
    max_frames: int = 30


class AnalysisOptionsRequest(BaseModel):
    sensitivity: str = 'medium'
    prefer_speed: bool = False
    prefer_detail: bool = False
    frame_interval: float = 1.0
    max_frames: int = 30


# ============================================================================
# BULK UPLOAD ENDPOINTS (NEW)
# ============================================================================

@router.post("/upload")
async def submit_bulk_upload(
    files: List[UploadFile] = File(...),
    mission_id: Optional[str] = Form(None),
    sensitivity: str = Form('medium'),
    frame_interval: float = Form(1.0),
    max_frames: int = Form(30),
    current_user: User = Depends(get_optional_user),
    db: Session = Depends(get_db)
):
    """
    Submit multiple files for async batch processing.
    Returns job_id immediately for progress tracking.
    
    Supports both images (JPG, PNG, WebP, etc.) and videos (MP4, AVI, MOV, etc.).
    
    Args:
        files: List of files to analyze
        mission_id: Optional mission ID (auto-generated if not provided)
        sensitivity: Detection sensitivity (low, medium, high)
        frame_interval: For videos - seconds between frame extractions
        max_frames: For videos - maximum frames to analyze per video
    
    Returns:
        job_id for tracking progress
    """
    try:
        # Generate mission ID if not provided
        if not mission_id:
            mission_id = f"bulk-{datetime.utcnow().strftime('%Y%m%d-%H%M%S')}"
        
        user_id = current_user.id if current_user else 'guest-user-uuid-0001'
        
        # Validate and read all files
        files_data = []
        validation_errors = []
        
        for file in files:
            try:
                # Validate each file (allow both images and videos)
                content, safe_filename = await InputValidator.validate_upload_file(
                    file, file_type='any'
                )
                files_data.append((safe_filename, content))
            except FileValidationError as e:
                validation_errors.append({"filename": file.filename, "error": e.message})
                continue
        
        if not files_data:
            raise HTTPException(
                status_code=400, 
                detail=f"No valid files to process. Errors: {validation_errors}"
            )
        
        # Analysis options
        analysis_options = {
            'sensitivity': sensitivity,
            'frame_interval': frame_interval,
            'max_frames': max_frames
        }
        
        # Submit job (async)
        processor = get_batch_processor()
        job_id = await processor.submit_batch_job(
            db=db,
            files_data=files_data,
            mission_id=mission_id,
            user_id=user_id,
            source_type='local_upload',
            analysis_options=analysis_options
        )
        
        response = {
            "success": True,
            "job_id": job_id,
            "mission_id": mission_id,
            "total_files": len(files_data),
            "status": "queued",
            "message": f"Batch job submitted with {len(files_data)} files. Use /jobs/{job_id} to track progress."
        }
        
        if validation_errors:
            response["validation_errors"] = validation_errors
            response["skipped_files"] = len(validation_errors)
        
        return response
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/s3-import")
async def submit_s3_import(
    storage_config_id: str = Form(...),
    paths: str = Form(...),  # JSON array of paths
    mission_id: Optional[str] = Form(None),
    recursive: bool = Form(False),
    extensions: Optional[str] = Form(None),  # Comma-separated
    max_files: int = Form(100),
    sensitivity: str = Form('medium'),
    frame_interval: float = Form(1.0),
    max_frames: int = Form(30),
    current_user: User = Depends(get_optional_user),
    db: Session = Depends(get_db)
):
    """
    Submit S3 import job for async processing.
    Returns job_id immediately for progress tracking.
    
    Args:
        storage_config_id: Storage configuration ID
        paths: JSON array of S3 paths/prefixes to import
        mission_id: Optional mission ID
        recursive: Whether to import recursively
        extensions: Comma-separated list of extensions (default: all images/videos)
        max_files: Maximum files to import
        sensitivity: Detection sensitivity
        frame_interval: For videos - seconds between frame extractions
        max_frames: For videos - maximum frames per video
    
    Returns:
        job_id for tracking progress
    """
    try:
        # Parse paths
        try:
            path_list = json.loads(paths)
            if not isinstance(path_list, list):
                path_list = [paths]
        except json.JSONDecodeError:
            path_list = [paths]
        
        # Parse extensions
        ext_list = [e.strip() for e in extensions.split(',')] if extensions else None
        
        # Generate mission ID if not provided
        if not mission_id:
            mission_id = f"s3-import-{datetime.utcnow().strftime('%Y%m%d-%H%M%S')}"
        
        user_id = current_user.id if current_user else 'guest-user-uuid-0001'
        
        # Analysis options
        analysis_options = {
            'sensitivity': sensitivity,
            'frame_interval': frame_interval,
            'max_frames': max_frames
        }
        
        # Submit job (async)
        processor = get_batch_processor()
        job_id = await processor.submit_s3_import_job(
            db=db,
            storage_config_id=storage_config_id,
            paths=path_list,
            mission_id=mission_id,
            user_id=user_id,
            recursive=recursive,
            extensions=ext_list,
            max_files=max_files,
            analysis_options=analysis_options
        )
        
        return {
            "success": True,
            "job_id": job_id,
            "mission_id": mission_id,
            "storage_config_id": storage_config_id,
            "paths": path_list,
            "status": "queued",
            "message": f"S3 import job submitted. Use /jobs/{job_id} to track progress."
        }
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/gdrive-import")
async def submit_gdrive_import(
    storage_config_id: str = Form(...),
    folder_id: str = Form(...),
    mission_id: Optional[str] = Form(None),
    recursive: bool = Form(False),
    extensions: Optional[str] = Form(None),  # Comma-separated
    max_files: int = Form(100),
    sensitivity: str = Form('medium'),
    frame_interval: float = Form(1.0),
    max_frames: int = Form(30),
    current_user: User = Depends(get_optional_user),
    db: Session = Depends(get_db)
):
    """
    Submit Google Drive import job for async processing.
    Returns job_id immediately for progress tracking.
    
    Args:
        storage_config_id: Storage configuration ID for Google Drive
        folder_id: Google Drive folder ID to import from
        mission_id: Optional mission ID
        recursive: Whether to import subfolders recursively
        extensions: Comma-separated list of extensions (default: all images/videos)
        max_files: Maximum files to import
        sensitivity: Detection sensitivity
        frame_interval: For videos - seconds between frame extractions
        max_frames: For videos - maximum frames per video
    
    Returns:
        job_id for tracking progress
    """
    try:
        # Parse extensions
        ext_list = [e.strip() for e in extensions.split(',')] if extensions else None
        
        # Generate mission ID if not provided
        if not mission_id:
            mission_id = f"gdrive-import-{datetime.utcnow().strftime('%Y%m%d-%H%M%S')}"
        
        user_id = current_user.id if current_user else 'guest-user-uuid-0001'
        
        # Analysis options
        analysis_options = {
            'sensitivity': sensitivity,
            'frame_interval': frame_interval,
            'max_frames': max_frames
        }
        
        # Submit job using the storage import method with folder_id as path
        processor = get_batch_processor()
        job_id = await processor.submit_s3_import_job(
            db=db,
            storage_config_id=storage_config_id,
            paths=[folder_id],  # Use folder ID as the path
            mission_id=mission_id,
            user_id=user_id,
            recursive=recursive,
            extensions=ext_list,
            max_files=max_files,
            analysis_options=analysis_options
        )
        
        return {
            "success": True,
            "job_id": job_id,
            "mission_id": mission_id,
            "storage_config_id": storage_config_id,
            "folder_id": folder_id,
            "status": "queued",
            "message": f"Google Drive import job submitted. Use /jobs/{job_id} to track progress."
        }
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# JOB MANAGEMENT ENDPOINTS
# ============================================================================

@router.get("/jobs")
async def list_jobs(
    status: Optional[str] = Query(None, description="Filter by status"),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    current_user: User = Depends(get_optional_user),
    db: Session = Depends(get_db)
):
    """
    List all batch jobs with optional filtering.
    
    Args:
        status: Filter by status (pending, queued, processing, completed, failed, cancelled)
        limit: Maximum results (default 50, max 200)
        offset: Pagination offset
    
    Returns:
        List of job summaries
    """
    user_id = current_user.id if current_user else None
    
    processor = get_batch_processor()
    jobs = processor.list_jobs(
        db=db,
        user_id=user_id,
        status=status,
        limit=limit,
        offset=offset
    )
    
    return {
        "success": True,
        "jobs": jobs,
        "total": len(jobs),
        "limit": limit,
        "offset": offset
    }


@router.get("/jobs/{job_id}")
async def get_job_status(
    job_id: str,
    current_user: User = Depends(get_optional_user),
    db: Session = Depends(get_db)
):
    """
    Get the current status and progress of a batch job.
    Use this endpoint for polling progress updates.
    
    Args:
        job_id: Batch job ID
    
    Returns:
        Job status with progress information
    """
    processor = get_batch_processor()
    result = processor.get_job_status(db, job_id)
    
    if not result:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    
    return {
        "success": True,
        "job_id": result.job_id,
        "status": result.status.value,
        "progress_percent": result.progress_percent,
        "current_file": result.current_file,
        "total_files": result.total_files,
        "processed_files": result.processed_files,
        "failed_files": result.failed_files,
        "image_count": result.image_count,
        "video_count": result.video_count,
        "video_frames_total": result.video_frames_total,
        "video_frames_processed": result.video_frames_processed,
        "detection_count": result.detection_count,
        "started_at": result.started_at.isoformat() if result.started_at else None,
        "completed_at": result.completed_at.isoformat() if result.completed_at else None,
        "duration_seconds": result.duration_seconds,
        "errors": result.errors
    }


@router.get("/jobs/{job_id}/results")
async def get_job_results(
    job_id: str,
    include_detections: bool = Query(True, description="Include full detection data"),
    current_user: User = Depends(get_optional_user),
    db: Session = Depends(get_db)
):
    """
    Get the full results of a completed batch job.
    
    Args:
        job_id: Batch job ID
        include_detections: Whether to include full detection data
    
    Returns:
        Job results with all detections
    """
    processor = get_batch_processor()
    result = processor.get_job_results(db, job_id, include_detections=include_detections)
    
    if not result:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    
    return {
        "success": True,
        **result
    }


@router.get("/jobs/{job_id}/files")
async def get_job_files(
    job_id: str,
    current_user: User = Depends(get_optional_user),
    db: Session = Depends(get_db)
):
    """
    Get per-file status for a batch job.
    
    Args:
        job_id: Batch job ID
    
    Returns:
        List of files with their individual status
    """
    from app.models import BatchJob, BatchJobFile
    
    job = db.query(BatchJob).filter(BatchJob.id == job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    
    # Get files from the BatchJobFile table if available
    files = db.query(BatchJobFile).filter(BatchJobFile.batch_job_id == job_id).all()
    
    if files:
        return {
            "success": True,
            "job_id": job_id,
            "files": [f.to_dict() for f in files]
        }
    
    # Fall back to file_details JSON if no separate records
    file_details = job.file_details or []
    
    return {
        "success": True,
        "job_id": job_id,
        "files": file_details
    }


@router.delete("/jobs/{job_id}")
async def cancel_job(
    job_id: str,
    current_user: User = Depends(get_optional_user),
    db: Session = Depends(get_db)
):
    """
    Cancel a running or queued batch job.
    
    Args:
        job_id: Batch job ID
    
    Returns:
        Success status
    """
    processor = get_batch_processor()
    cancelled = processor.cancel_job(db, job_id)
    
    if not cancelled:
        raise HTTPException(
            status_code=400, 
            detail=f"Job {job_id} not found or already completed"
        )
    
    return {
        "success": True,
        "job_id": job_id,
        "status": "cancelled",
        "message": "Job cancelled successfully"
    }


# ============================================================================
# LEGACY ENDPOINTS (Backward Compatibility)
# ============================================================================

@router.post("/analyze")
async def batch_analyze(
    background_tasks: BackgroundTasks,
    files: List[UploadFile] = File(...),
    mission_id: str = Form(None),
    current_user: User = Depends(get_optional_user),
    db: Session = Depends(get_db)
):
    """
    [LEGACY] Batch analyze multiple uploaded images (synchronous).
    For async processing with progress tracking, use POST /batch/upload instead.
    
    Args:
        files: List of image files to analyze
        mission_id: Optional mission ID (auto-generated if not provided)
    
    Returns:
        Batch processing results with detections
    """
    try:
        # Generate mission ID if not provided
        if not mission_id:
            mission_id = f"batch-{datetime.utcnow().strftime('%Y%m%d-%H%M%S')}"
        
        # Validate and read all files
        files_data = []
        validation_errors = []
        
        for file in files:
            try:
                content, safe_filename = await InputValidator.validate_upload_file(
                    file, file_type='any'
                )
                files_data.append((safe_filename, content))
            except FileValidationError as e:
                validation_errors.append({"filename": file.filename, "error": e.message})
                continue
        
        if not files_data:
            raise HTTPException(
                status_code=400,
                detail=f"No valid files to process. Errors: {validation_errors}"
            )
        
        # Process batch (synchronous for backward compatibility)
        processor = get_batch_processor()
        result = await processor.process_uploaded_batch(
            db=db,
            files_data=files_data,
            mission_id=mission_id
        )
        
        return {
            "success": True,
            "job_id": result.job_id,
            "status": result.status.value,
            "total_files": result.total_files,
            "processed_files": result.processed_files,
            "failed_files": result.failed_files,
            "detections": result.detections,
            "errors": result.errors,
            "duration_seconds": result.duration_seconds,
            "message": f"Processed {result.processed_files} of {result.total_files} files"
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/storage/{storage_config_id}")
async def process_storage_batch(
    storage_config_id: str,
    background_tasks: BackgroundTasks,
    path: str = Form(''),
    max_files: int = Form(100),
    extensions: Optional[str] = Form(None),
    current_user: User = Depends(get_optional_user),
    db: Session = Depends(get_db)
):
    """
    [LEGACY] Process a batch of files from cloud storage (synchronous).
    For async processing with progress tracking, use POST /batch/s3-import instead.
    
    Args:
        storage_config_id: ID of the storage configuration
        path: Path/prefix in storage to process
        max_files: Maximum files to process
        extensions: Comma-separated list of extensions
    
    Returns:
        Batch job information
    """
    try:
        ext_list = extensions.split(',') if extensions else None
        
        processor = get_batch_processor()
        result = await processor.process_storage_batch(
            db=db,
            storage_config_id=storage_config_id,
            path=path,
            extensions=ext_list,
            max_files=max_files
        )
        
        return {
            "success": result.status != BatchJobStatus.FAILED,
            "job_id": result.job_id,
            "status": result.status.value,
            "total_files": result.total_files,
            "processed_files": result.processed_files,
            "failed_files": result.failed_files,
            "errors": result.errors,
            "duration_seconds": result.duration_seconds
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# STORAGE POLLING ENDPOINTS
# ============================================================================

@router.post("/poll/{storage_config_id}")
async def poll_storage(
    storage_config_id: str,
    path: str = Form(''),
    max_files: int = Form(50),
    only_new: bool = Form(True),
    current_user: User = Depends(get_optional_user),
    db: Session = Depends(get_db)
):
    """
    Poll a storage source for new files and process them.
    
    Args:
        storage_config_id: Storage configuration ID
        path: Path/prefix to poll
        max_files: Maximum files to process
        only_new: Only process new files (not seen before)
    
    Returns:
        Poll results
    """
    try:
        poller = get_storage_poller()
        result = await poller.poll_storage(
            db=db,
            storage_config_id=storage_config_id,
            path=path,
            max_files=max_files,
            only_new=only_new
        )
        
        return {
            "success": len(result.errors) == 0,
            "storage_config_id": result.storage_config_id,
            "provider": result.provider,
            "new_files_count": result.new_files_count,
            "processed_count": result.processed_count,
            "errors": result.errors,
            "poll_time": result.poll_time.isoformat()
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# SCHEDULER ENDPOINTS
# ============================================================================

@router.get("/scheduler/tasks")
async def list_scheduler_tasks(
    current_user: User = Depends(get_optional_user)
):
    """List all scheduled tasks."""
    scheduler = get_batch_scheduler()
    tasks = scheduler.list_tasks()
    
    return {
        "tasks": [
            {
                "id": t.id,
                "name": t.name,
                "interval_seconds": t.interval_seconds,
                "is_active": t.is_active,
                "last_run": t.last_run.isoformat() if t.last_run else None,
                "next_run": t.next_run.isoformat() if t.next_run else None,
                "run_count": t.run_count
            }
            for t in tasks
        ],
        "scheduler_running": scheduler.is_running()
    }


@router.post("/scheduler/tasks")
async def create_scheduler_task(
    task_id: str = Form(...),
    name: str = Form(...),
    interval_seconds: int = Form(300),
    current_user: User = Depends(get_optional_user)
):
    """Create a new scheduled polling task."""
    scheduler = get_batch_scheduler()
    
    if scheduler.get_task(task_id):
        raise HTTPException(
            status_code=400,
            detail=f"Task {task_id} already exists"
        )
    
    task = scheduler.add_polling_task(
        task_id=task_id,
        name=name,
        interval_seconds=interval_seconds
    )
    
    return {
        "success": True,
        "task": {
            "id": task.id,
            "name": task.name,
            "interval_seconds": task.interval_seconds,
            "is_active": task.is_active,
            "next_run": task.next_run.isoformat()
        }
    }


@router.put("/scheduler/tasks/{task_id}/pause")
async def pause_scheduler_task(
    task_id: str,
    current_user: User = Depends(get_optional_user)
):
    """Pause a scheduled task"""
    scheduler = get_batch_scheduler()
    
    if not scheduler.pause_task(task_id):
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found")
    
    return {"success": True, "task_id": task_id, "status": "paused"}


@router.put("/scheduler/tasks/{task_id}/resume")
async def resume_scheduler_task(
    task_id: str,
    current_user: User = Depends(get_optional_user)
):
    """Resume a paused task"""
    scheduler = get_batch_scheduler()
    
    if not scheduler.resume_task(task_id):
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found")
    
    return {"success": True, "task_id": task_id, "status": "active"}


@router.delete("/scheduler/tasks/{task_id}")
async def delete_scheduler_task(
    task_id: str,
    current_user: User = Depends(get_optional_user)
):
    """Delete a scheduled task"""
    scheduler = get_batch_scheduler()
    
    if not scheduler.remove_task(task_id):
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found")
    
    return {"success": True, "task_id": task_id, "message": "Task deleted"}
