"""
WebSocket API - Real-time progress updates for batch jobs
Provides WebSocket endpoints for live job status tracking
"""
import asyncio
import json
from typing import Dict, Set
from datetime import datetime

from fastapi import APIRouter, WebSocket, WebSocketDisconnect, Depends
from sqlalchemy.orm import Session

from app.database import get_db, SessionLocal

router = APIRouter(tags=["WebSocket"])


class ConnectionManager:
    """
    Manages WebSocket connections for batch job progress updates.
    Supports multiple clients subscribing to the same job.
    """
    
    def __init__(self):
        # job_id -> set of WebSocket connections
        self.active_connections: Dict[str, Set[WebSocket]] = {}
        # WebSocket -> job_id mapping for cleanup
        self.connection_jobs: Dict[WebSocket, str] = {}
    
    async def connect(self, websocket: WebSocket, job_id: str):
        """Accept connection and register for job updates"""
        await websocket.accept()
        
        if job_id not in self.active_connections:
            self.active_connections[job_id] = set()
        
        self.active_connections[job_id].add(websocket)
        self.connection_jobs[websocket] = job_id
        
        print(f"[WS] Client connected to job {job_id}. Total: {len(self.active_connections[job_id])}")
    
    def disconnect(self, websocket: WebSocket):
        """Remove connection on disconnect"""
        job_id = self.connection_jobs.pop(websocket, None)
        
        if job_id and job_id in self.active_connections:
            self.active_connections[job_id].discard(websocket)
            
            # Cleanup empty job sets
            if not self.active_connections[job_id]:
                del self.active_connections[job_id]
            
            print(f"[WS] Client disconnected from job {job_id}")
    
    async def send_job_update(self, job_id: str, message: dict):
        """Send update to all clients watching a job"""
        if job_id not in self.active_connections:
            return
        
        dead_connections = set()
        
        for websocket in self.active_connections[job_id]:
            try:
                await websocket.send_json(message)
            except Exception as e:
                print(f"[WS] Error sending to client: {e}")
                dead_connections.add(websocket)
        
        # Cleanup dead connections
        for ws in dead_connections:
            self.disconnect(ws)
    
    async def broadcast(self, message: dict):
        """Broadcast to all connected clients"""
        for job_id in list(self.active_connections.keys()):
            await self.send_job_update(job_id, message)
    
    def get_subscriber_count(self, job_id: str) -> int:
        """Get number of subscribers for a job"""
        return len(self.active_connections.get(job_id, set()))


# Global connection manager
manager = ConnectionManager()


def get_job_status_data(db: Session, job_id: str) -> dict:
    """Get current job status from database"""
    from app.models import BatchJob
    
    job = db.query(BatchJob).filter(BatchJob.id == job_id).first()
    
    if not job:
        return {
            "type": "error",
            "message": f"Job {job_id} not found"
        }
    
    return {
        "type": "job_update",
        "job_id": job.id,
        "status": job.status,
        "progress_percent": job.progress_percent or 0,
        "current_file": job.current_file,
        "total_files": job.total_files or 0,
        "processed_files": job.processed_files or 0,
        "failed_files": job.failed_files or 0,
        "detection_count": job.detection_count or 0,
        "video_frames_total": job.video_frames_total or 0,
        "video_frames_processed": job.video_frames_processed or 0,
        "started_at": job.started_at.isoformat() if job.started_at else None,
        "completed_at": job.completed_at.isoformat() if job.completed_at else None,
        "error_message": job.error_message,
        "timestamp": datetime.utcnow().isoformat()
    }


@router.websocket("/ws/batch/{job_id}")
async def batch_job_websocket(
    websocket: WebSocket,
    job_id: str
):
    """
    WebSocket endpoint for batch job progress updates.
    
    Connects to receive real-time updates for a specific batch job.
    Sends periodic updates until job completes or client disconnects.
    
    Message format:
    {
        "type": "job_update",
        "job_id": "...",
        "status": "processing",
        "progress_percent": 45.5,
        "current_file": "image_001.jpg",
        "total_files": 100,
        "processed_files": 45,
        "failed_files": 0,
        "detection_count": 123,
        ...
    }
    """
    await manager.connect(websocket, job_id)
    
    db = SessionLocal()
    
    try:
        # Send initial status
        initial_status = get_job_status_data(db, job_id)
        await websocket.send_json(initial_status)
        
        # If job is already completed, send final status and close
        if initial_status.get("status") in ["completed", "failed", "cancelled"]:
            await websocket.send_json({
                "type": "job_complete",
                "job_id": job_id,
                "final_status": initial_status.get("status"),
                "message": "Job has already finished"
            })
            return
        
        # Poll for updates while job is active
        poll_interval = 1.0  # seconds
        max_idle_time = 3600  # 1 hour timeout
        idle_count = 0
        last_status = initial_status.get("status")
        
        while True:
            try:
                # Check for incoming messages (with short timeout)
                try:
                    message = await asyncio.wait_for(
                        websocket.receive_json(),
                        timeout=poll_interval
                    )
                    
                    # Handle client messages
                    if message.get("type") == "ping":
                        await websocket.send_json({"type": "pong"})
                    elif message.get("type") == "cancel":
                        # Client requested cancellation
                        from app.services.batch.processor import get_batch_processor
                        processor = get_batch_processor()
                        processor.cancel_job(db, job_id)
                        await websocket.send_json({
                            "type": "job_cancelled",
                            "job_id": job_id,
                            "message": "Cancellation requested"
                        })
                    
                except asyncio.TimeoutError:
                    # No message received, continue with polling
                    pass
                
                # Get current job status
                db.expire_all()  # Refresh from database
                status_data = get_job_status_data(db, job_id)
                
                # Send update
                await websocket.send_json(status_data)
                
                # Check if job is complete
                current_status = status_data.get("status")
                if current_status in ["completed", "failed", "cancelled"]:
                    await websocket.send_json({
                        "type": "job_complete",
                        "job_id": job_id,
                        "final_status": current_status,
                        "message": f"Job {current_status}"
                    })
                    break
                
                # Check for idle timeout (no status change)
                if current_status == last_status:
                    idle_count += 1
                    if idle_count * poll_interval >= max_idle_time:
                        await websocket.send_json({
                            "type": "timeout",
                            "message": "Connection timed out due to inactivity"
                        })
                        break
                else:
                    idle_count = 0
                    last_status = current_status
                
            except WebSocketDisconnect:
                break
            except Exception as e:
                print(f"[WS] Error in job {job_id} websocket: {e}")
                try:
                    await websocket.send_json({
                        "type": "error",
                        "message": str(e)
                    })
                except:
                    pass
                break
                
    finally:
        db.close()
        manager.disconnect(websocket)


@router.websocket("/ws/jobs")
async def all_jobs_websocket(websocket: WebSocket):
    """
    WebSocket endpoint for monitoring all active batch jobs.
    Useful for admin dashboards.
    """
    await websocket.accept()
    
    db = SessionLocal()
    
    try:
        while True:
            try:
                # Check for incoming messages
                try:
                    message = await asyncio.wait_for(
                        websocket.receive_json(),
                        timeout=2.0
                    )
                    
                    if message.get("type") == "ping":
                        await websocket.send_json({"type": "pong"})
                    
                except asyncio.TimeoutError:
                    pass
                
                # Get all active jobs
                from app.models import BatchJob
                
                db.expire_all()
                active_jobs = db.query(BatchJob).filter(
                    BatchJob.status.in_(["pending", "queued", "processing"])
                ).all()
                
                jobs_data = [
                    {
                        "job_id": job.id,
                        "status": job.status,
                        "progress_percent": job.progress_percent or 0,
                        "total_files": job.total_files or 0,
                        "processed_files": job.processed_files or 0,
                        "current_file": job.current_file,
                        "source_type": job.source_type,
                    }
                    for job in active_jobs
                ]
                
                await websocket.send_json({
                    "type": "jobs_update",
                    "active_count": len(jobs_data),
                    "jobs": jobs_data,
                    "timestamp": datetime.utcnow().isoformat()
                })
                
            except WebSocketDisconnect:
                break
            except Exception as e:
                print(f"[WS] Error in all-jobs websocket: {e}")
                break
                
    finally:
        db.close()


# Helper function for Celery workers to notify WebSocket clients
async def notify_job_progress(job_id: str, status_data: dict):
    """
    Called by Celery workers to push updates to WebSocket clients.
    This requires running in an async context.
    """
    await manager.send_job_update(job_id, status_data)


def get_connection_manager() -> ConnectionManager:
    """Get the global connection manager"""
    return manager
