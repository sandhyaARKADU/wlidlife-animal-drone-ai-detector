"""
Batch Worker - Celery tasks for batch image/video processing
Handles async processing of uploaded files and cloud storage imports
"""
import os
import sys
import uuid
import json
import traceback
from datetime import datetime, timedelta
from typing import Optional, List, Dict, Any, Tuple

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from celery import shared_task, current_task
from celery.exceptions import SoftTimeLimitExceeded

from workers.celery_app import celery_app


def get_db_session():
    """Get a database session for worker tasks"""
    from app.database import SessionLocal
    return SessionLocal()


def get_orchestrator():
    """Lazy load analysis orchestrator"""
    from app.core.analysis_orchestrator import AnalysisOrchestrator
    return AnalysisOrchestrator()


def get_video_service():
    """Lazy load video processing service"""
    from app.services.video_processing_service import get_video_processing_service
    return get_video_processing_service()


# File type constants
IMAGE_EXTENSIONS = {'jpg', 'jpeg', 'png', 'gif', 'webp', 'bmp'}
VIDEO_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'webm'}


def get_file_type(filename: str) -> str:
    """Determine if file is image or video"""
    ext = filename.split('.')[-1].lower() if '.' in filename else ''
    if ext in VIDEO_EXTENSIONS:
        return 'video'
    return 'image'


def is_supported_file(filename: str) -> bool:
    """Check if file type is supported"""
    ext = filename.split('.')[-1].lower() if '.' in filename else ''
    return ext in IMAGE_EXTENSIONS or ext in VIDEO_EXTENSIONS


@celery_app.task(bind=True, name='workers.batch_worker.process_batch_files')
def process_batch_files(
    self,
    job_id: str,
    files_data_encoded: List[Dict[str, Any]],
    mission_id: str,
    user_id: str = 'guest-user-uuid-0001',
    analysis_options: Optional[Dict[str, Any]] = None
):
    """
    Process a batch of uploaded files.
    
    Args:
        job_id: Batch job ID
        files_data_encoded: List of dicts with 'filename' and 'data_base64'
        mission_id: Mission ID to associate detections with
        user_id: User ID
        analysis_options: Optional analysis configuration
    """
    import base64
    from app.models import BatchJob
    from app.models.detection import Detection
    
    db = get_db_session()
    orchestrator = get_orchestrator()
    video_service = get_video_service()
    
    try:
        # Update status to processing
        job = db.query(BatchJob).filter(BatchJob.id == job_id).first()
        if job:
            job.status = 'processing'
            job.celery_task_id = self.request.id
            db.commit()
        
        # Decode files data
        files_data = []
        for item in files_data_encoded:
            filename = item['filename']
            data = base64.b64decode(item['data_base64'])
            files_data.append((filename, data))
        
        detections = []
        errors = []
        processed_count = 0
        failed_count = 0
        detection_count = 0
        video_frames_total = 0
        video_frames_processed = 0
        
        total_files = len(files_data)
        
        for idx, (filename, file_data) in enumerate(files_data):
            # Check for task cancellation/revocation
            if self.request.called_directly:
                break
            
            # Update progress
            progress_percent = ((idx + 1) / total_files) * 100
            self.update_state(
                state='PROGRESS',
                meta={
                    'current': idx + 1,
                    'total': total_files,
                    'percent': progress_percent,
                    'current_file': filename,
                    'processed': processed_count,
                    'failed': failed_count,
                }
            )
            
            # Update database progress
            if job:
                job.current_file = filename
                job.progress_percent = progress_percent
                job.processed_files = processed_count
                job.failed_files = failed_count
                db.commit()
            
            file_type = get_file_type(filename)
            
            try:
                if file_type == 'video':
                    # Process video
                    result = process_video_file(
                        db, orchestrator, video_service,
                        filename, file_data, mission_id, job_id, analysis_options
                    )
                    
                    video_frames_total += result.get('frames_total', 0)
                    video_frames_processed += result.get('frames_analyzed', 0)
                    
                    for det in result.get('detections', []):
                        detections.append({
                            'file_name': filename,
                            'file_type': 'video',
                            'frame_number': det.get('frame_number'),
                            'detection_id': det.get('id'),
                        })
                        detection_count += 1
                    
                    processed_count += 1
                    
                else:
                    # Process image
                    result = orchestrator.analyze(file_data)
                    
                    # Save detection
                    detection = Detection(
                        id=str(uuid.uuid4()),
                        mission_id=mission_id,
                        species=result.species,
                        count=result.count,
                        confidence=result.confidence,
                        behavior=result.behavior,
                        description=result.description,
                        scene_summary=result.scene_summary,
                        ecological_assessment=result.ecological_assessment,
                        primary_objects=result.primary_objects,
                        environment=result.environment,
                        notable_features=result.notable_features,
                        analysis_mode=result.analysis_method.value,
                        source_file=filename,
                        batch_job_id=job_id,
                        timestamp=datetime.utcnow()
                    )
                    db.add(detection)
                    db.commit()
                    
                    detections.append({
                        'file_name': filename,
                        'file_type': 'image',
                        'detection_id': detection.id,
                    })
                    
                    processed_count += 1
                    detection_count += 1
                    
            except SoftTimeLimitExceeded:
                raise
            except Exception as e:
                print(f"Error processing {filename}: {str(e)}")
                traceback.print_exc()
                errors.append({
                    'file_name': filename,
                    'file_type': file_type,
                    'error': str(e)
                })
                failed_count += 1
            
            # Update progress in database
            if job:
                job.video_frames_total = video_frames_total
                job.video_frames_processed = video_frames_processed
                job.detection_count = detection_count
                job.processed_files = processed_count
                job.failed_files = failed_count
                db.commit()
        
        # Complete job
        completed_at = datetime.utcnow()
        if job:
            job.status = 'completed'
            job.processed_files = processed_count
            job.failed_files = failed_count
            job.detection_count = detection_count
            job.progress_percent = 100.0
            job.completed_at = completed_at
            job.current_file = None
            db.commit()
        
        # Update mission
        from app.models import Mission
        mission = db.query(Mission).filter(Mission.id == mission_id).first()
        if mission:
            mission.status = 'completed'
            mission.processed_frames = processed_count
            mission.completed_at = completed_at
            db.commit()
        
        return {
            'status': 'completed',
            'job_id': job_id,
            'processed_files': processed_count,
            'failed_files': failed_count,
            'detection_count': detection_count,
            'detections': detections,
            'errors': errors,
        }
        
    except SoftTimeLimitExceeded:
        # Handle timeout
        if job:
            job.status = 'failed'
            job.error_message = 'Task exceeded time limit'
            job.completed_at = datetime.utcnow()
            db.commit()
        raise
        
    except Exception as e:
        print(f"Batch job {job_id} failed: {str(e)}")
        traceback.print_exc()
        if job:
            job.status = 'failed'
            job.error_message = str(e)
            job.completed_at = datetime.utcnow()
            db.commit()
        raise
        
    finally:
        db.close()


@celery_app.task(bind=True, name='workers.batch_worker.process_storage_import')
def process_storage_import(
    self,
    job_id: str,
    storage_config_id: str,
    paths: List[str],
    mission_id: str,
    user_id: str = 'guest-user-uuid-0001',
    recursive: bool = False,
    extensions: Optional[List[str]] = None,
    max_files: int = 100,
    analysis_options: Optional[Dict[str, Any]] = None
):
    """
    Process files from cloud storage (S3, Azure, GCS, Google Drive).
    
    Args:
        job_id: Batch job ID
        storage_config_id: Storage configuration ID
        paths: List of storage paths/prefixes to import
        mission_id: Mission ID
        user_id: User ID
        recursive: Whether to import recursively
        extensions: File extensions to filter
        max_files: Maximum files to import
        analysis_options: Optional analysis configuration
    """
    import base64
    from app.models import BatchJob
    from app.models.storage_config import StorageConfig
    from app.services.storage import StorageFactory
    
    db = get_db_session()
    
    try:
        # Update status
        job = db.query(BatchJob).filter(BatchJob.id == job_id).first()
        if job:
            job.status = 'processing'
            job.celery_task_id = self.request.id
            db.commit()
        
        # Get storage config
        storage_config = db.query(StorageConfig).filter(
            StorageConfig.id == storage_config_id
        ).first()
        
        if not storage_config:
            raise ValueError(f"Storage config {storage_config_id} not found")
        
        # Get storage service
        storage_service = StorageFactory.get_service(
            storage_type=storage_config.provider,
            **storage_config.get_config()
        )
        
        # Collect files from all paths
        all_files = []
        allowed_extensions = extensions or list(IMAGE_EXTENSIONS | VIDEO_EXTENSIONS)
        
        for path in paths:
            files = storage_service.list_files(
                path=path,
                extensions=allowed_extensions,
                recursive=recursive
            )
            all_files.extend(files)
            
            if len(all_files) >= max_files:
                all_files = all_files[:max_files]
                break
        
        # Update total files
        if job:
            job.total_files = len(all_files)
            db.commit()
        
        # Download files and encode for processing
        files_data_encoded = []
        for idx, file_info in enumerate(all_files):
            # Update progress for download phase
            progress = (idx / len(all_files)) * 50  # First 50% is downloading
            self.update_state(
                state='DOWNLOADING',
                meta={
                    'current': idx + 1,
                    'total': len(all_files),
                    'percent': progress,
                    'current_file': f"Downloading: {file_info.name}",
                }
            )
            
            if job:
                job.progress_percent = progress
                job.current_file = f"Downloading: {file_info.name}"
                db.commit()
            
            try:
                file_data = storage_service.download_to_memory(file_info.path)
                files_data_encoded.append({
                    'filename': file_info.name,
                    'data_base64': base64.b64encode(file_data).decode('utf-8')
                })
            except Exception as e:
                print(f"Error downloading {file_info.name}: {e}")
        
        db.close()
        
        # Process downloaded files using the batch processor task
        return process_batch_files(
            job_id=job_id,
            files_data_encoded=files_data_encoded,
            mission_id=mission_id,
            user_id=user_id,
            analysis_options=analysis_options
        )
        
    except Exception as e:
        print(f"Storage import job {job_id} failed: {str(e)}")
        traceback.print_exc()
        if job:
            job.status = 'failed'
            job.error_message = str(e)
            job.completed_at = datetime.utcnow()
            db.commit()
        db.close()
        raise


def process_video_file(
    db,
    orchestrator,
    video_service,
    filename: str,
    video_data: bytes,
    mission_id: str,
    batch_job_id: str,
    analysis_options: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Process a video file, extracting and analyzing frames."""
    from app.models.detection import Detection
    
    options = analysis_options or {}
    interval = options.get('frame_interval', 1.0)
    max_frames = options.get('max_frames', 30)
    
    # Get video metadata
    metadata = video_service.get_video_metadata(video_data, filename)
    
    # Extract and analyze frames
    detections = []
    frames_total = 0
    frames_analyzed = 0
    
    for frame in video_service.extract_frames(
        video_data,
        interval_seconds=interval,
        max_frames=max_frames,
        filename=filename
    ):
        frames_total += 1
        
        try:
            # Analyze frame
            result = orchestrator.analyze(frame.frame_data)
            
            # Save detection
            detection = Detection(
                id=str(uuid.uuid4()),
                mission_id=mission_id,
                species=result.species,
                count=result.count,
                confidence=result.confidence,
                behavior=result.behavior,
                description=result.description,
                scene_summary=result.scene_summary,
                ecological_assessment=result.ecological_assessment,
                primary_objects=result.primary_objects,
                batch_job_id=batch_job_id,
                environment=result.environment,
                notable_features=result.notable_features,
                analysis_mode=result.analysis_method.value,
                source_file=filename,
                frame_number=frame.frame_number,
                timestamp=datetime.utcnow()
            )
            db.add(detection)
            
            detections.append({
                'id': detection.id,
                'frame_number': frame.frame_number,
                'timestamp': frame.timestamp,
            })
            
            frames_analyzed += 1
            
        except Exception as e:
            print(f"Error analyzing frame {frame.frame_number} of {filename}: {e}")
    
    db.commit()
    
    return {
        'metadata': metadata.to_dict() if hasattr(metadata, 'to_dict') else {},
        'frames_total': frames_total,
        'frames_analyzed': frames_analyzed,
        'detections': detections
    }


@celery_app.task(name='workers.batch_worker.cleanup_old_jobs')
def cleanup_old_jobs(days: int = 30):
    """
    Clean up old completed/failed batch jobs.
    Runs periodically via Celery Beat.
    """
    from app.models import BatchJob
    
    db = get_db_session()
    
    try:
        cutoff_date = datetime.utcnow() - timedelta(days=days)
        
        # Find old jobs
        old_jobs = db.query(BatchJob).filter(
            BatchJob.completed_at < cutoff_date,
            BatchJob.status.in_(['completed', 'failed', 'cancelled'])
        ).all()
        
        deleted_count = 0
        for job in old_jobs:
            db.delete(job)
            deleted_count += 1
        
        db.commit()
        
        return {
            'status': 'success',
            'deleted_jobs': deleted_count,
            'cutoff_date': cutoff_date.isoformat()
        }
        
    except Exception as e:
        print(f"Cleanup failed: {e}")
        db.rollback()
        raise
        
    finally:
        db.close()


@celery_app.task(bind=True, name='workers.batch_worker.cancel_job')
def cancel_job(self, job_id: str):
    """
    Cancel a running batch job.
    """
    from app.models import BatchJob
    
    db = get_db_session()
    
    try:
        job = db.query(BatchJob).filter(BatchJob.id == job_id).first()
        
        if not job:
            return {'status': 'not_found', 'job_id': job_id}
        
        if job.status in ['completed', 'failed', 'cancelled']:
            return {'status': 'already_finished', 'job_id': job_id}
        
        # Revoke the Celery task if it exists
        if job.celery_task_id:
            celery_app.control.revoke(job.celery_task_id, terminate=True)
        
        # Update job status
        job.status = 'cancelled'
        job.completed_at = datetime.utcnow()
        db.commit()
        
        return {'status': 'cancelled', 'job_id': job_id}
        
    except Exception as e:
        print(f"Cancel job failed: {e}")
        raise
        
    finally:
        db.close()
