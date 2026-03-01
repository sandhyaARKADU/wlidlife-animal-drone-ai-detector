"""
Environment Analysis & Comparison API Routes - FastAPI
General environment analysis and image comparison endpoints
"""
from fastapi import APIRouter, Depends, File, UploadFile, HTTPException, Form, Query
from sqlalchemy.orm import Session
from typing import Optional
from datetime import datetime

from app.database import get_db
from app.auth_utils import get_current_user, get_optional_user
from app.models import User, Detection, BoundingBox, Mission, Location
from app.services.ai_service import AIService, AnalysisOptions
from app.services.environment_comparison_service import EnvironmentComparisonService
from app.services.persistence_service import PersistenceService
from app.utils.security import InputValidator, FileValidationError
from app.observability.logging import get_logger

router = APIRouter(prefix="/api/v1/environment", tags=["Environment"])
logger = get_logger(__name__)


@router.post("/analyze/image")
async def analyze_environment_image(
    file: UploadFile = File(...),
    mission_id: str = Form(...),
    min_confidence: float = Form(0.3),
    sensitivity: str = Form('medium'),
    analysis_mode: str = Form('llm'),
    storage_source: Optional[str] = Form(None),
    storage_file_path: Optional[str] = Form(None),
    current_user: User = Depends(get_optional_user),
    db: Session = Depends(get_db)
):
    """
    Analyze an image for comprehensive environment assessment.
    
    Enhanced analysis includes:
    - Wildlife and vegetation detection
    - Ecosystem health assessment
    - Climate indicators
    - Human impact evaluation
    - Air quality indicators
    - Biodiversity assessment
    
    All analysis data is persisted to database.
    """
    try:
        # Get user ID with guest fallback
        user_id = current_user.id if current_user else 'guest-user-uuid-0001'
        
        # Get or create mission
        mission = db.query(Mission).filter(
            Mission.id == mission_id,
            Mission.user_id == user_id
        ).first()
        
        if not mission:
            mission = Mission(
                id=mission_id,
                user_id=user_id,
                name=f"Environment Analysis {datetime.utcnow().strftime('%Y-%m-%d %H:%M')}",
                source_type='upload',
                status='processing'
            )
            db.add(mission)
            db.flush()
        
        # Read image data
        image_data = await file.read()
        
        # Analyze with AI service
        ai_service = AIService()
        options = AnalysisOptions(
            min_confidence=min_confidence,
            sensitivity=sensitivity,
            extract_gps=True
        )
        result = ai_service.analyze_image(image_data, options)
        
        # Create detection record
        detection = Detection(
            mission_id=mission_id,
            species=result.species,
            count=result.count,
            confidence=result.confidence,
            behavior=result.behavior,
            description=result.description,
            source_file=file.filename,
            timestamp=datetime.utcnow()
        )
        
        db.add(detection)
        db.flush()
        
        # Create bounding boxes
        for box_data in result.bounding_boxes:
            bbox = BoundingBox(
                detection_id=detection.id,
                xmin=box_data['xmin'],
                ymin=box_data['ymin'],
                xmax=box_data['xmax'],
                ymax=box_data['ymax'],
                label=box_data['label'],
                confidence=box_data['confidence']
            )
            db.add(bbox)
        
        # Extract GPS if available
        gps_data = ai_service.extract_gps_from_image(image_data)
        if gps_data:
            location = Location(
                detection_id=detection.id,
                latitude=gps_data['latitude'],
                longitude=gps_data['longitude'],
                altitude=gps_data.get('altitude')
            )
            db.add(location)
        
        # Save comprehensive analysis using persistence service
        persistence_service = PersistenceService(db)
        saved_data = persistence_service.save_analysis(
            detection_result=result,
            mission_id=mission_id,
            source_file=file.filename,
            storage_source=storage_source,
            storage_file_path=storage_file_path,
            frame_number=None,
            analysis_mode=analysis_mode,
            sensitivity=sensitivity,
            detection_id=detection.id
        )
        
        db.commit()
        
        return {
            "success": True,
            "detection": detection.to_dict(include_boxes=True, include_location=True),
            "environment_analysis": saved_data.get('environment_analysis'),
            "analysis": {
                "scene_summary": result.scene_summary,
                "primary_objects": result.primary_objects,
                "environment": result.environment,
                "notable_features": result.notable_features,
                "ecological_assessment": result.ecological_assessment,
                "confidence": result.confidence,
                "bounding_boxes": result.bounding_boxes
            },
            "message": "Environment analysis completed and saved successfully"
        }
        
    except Exception as e:
        db.rollback()
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/compare/images")
async def compare_environment_images(
    file1: UploadFile = File(...),
    file2: UploadFile = File(...),
    label1: str = Form("Before"),
    label2: str = Form("After"),
    min_confidence: float = Form(0.3),
    sensitivity: str = Form('medium'),
    mission_id: Optional[str] = Form(None),
    current_user: User = Depends(get_optional_user),
    db: Session = Depends(get_db)
):
    """
    Compare two images to detect environmental changes.
    
    Returns:
    - Detailed analysis of both images (including detected_objects, scene_classification, time_of_day)
    - List of detected changes
    - Change severity and confidence scores
    - Overall change score (0-1)
    - Summary of changes
    
    All comparison data is persisted to database.
    """
    try:
        # Read both images
        image1_data = await file1.read()
        image2_data = await file2.read()

        # Validate image resolution and format for both files
        try:
            InputValidator.validate_image_resolution(image1_data)
            InputValidator.validate_image_resolution(image2_data)
        except FileValidationError as e:
            raise HTTPException(status_code=400, detail=str(e))

        logger.info(
            f"environment_compare_request: label1={label1}, label2={label2}, file1_size={len(image1_data)}, file2_size={len(image2_data)}, mission_id={mission_id}"
        )

        # Create comparison service
        comparison_service = EnvironmentComparisonService()
        options = AnalysisOptions(
            min_confidence=min_confidence,
            sensitivity=sensitivity,
            extract_gps=True
        )

        # Compare images
        comparison_result = comparison_service.compare_images(
            image1_data,
            image2_data,
            label1,
            label2,
            options
        )

        # Save comparison to database
        persistence_service = PersistenceService(db)
        saved_comparison = persistence_service.save_comparison(
            comparison_result=comparison_result,
            mission_id=mission_id,
            source_file1=file1.filename,
            source_file2=file2.filename,
            label1=label1,
            label2=label2
        )

        logger.info(
            "environment_compare_success: changes_count=%d, overall_change_score=%.2f",
            len(comparison_result.changes),
            comparison_result.overall_change_score
        )

        return {
            "success": True,
            "comparison": comparison_result.to_dict(),
            "saved_comparison": saved_comparison.get('comparison'),
            "message": "Image comparison completed and saved successfully"
        }

    except HTTPException:
        raise
    except Exception as e:
        db.rollback()
        logger.exception(f"environment_compare_error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/analyze/video")
async def analyze_environment_video(
    file: UploadFile = File(...),
    mission_id: str = Form(...),
    frame_interval: float = Form(2.0),
    min_confidence: float = Form(0.3),
    sensitivity: str = Form('medium'),
    analysis_mode: str = Form('llm'),
    current_user: User = Depends(get_optional_user),
    db: Session = Depends(get_db)
):
    """
    Analyze a video for environment assessment.
    Extracts frames and analyzes each for comprehensive environmental data.
    
    Enhanced with:
    - Keyframe detection
    - Scene change detection
    - Temporal analysis
    - Video summary generation
    
    All frame analyses are persisted to database.
    """
    try:
        # Get user ID with guest fallback
        user_id = current_user.id if current_user else 'guest-user-uuid-0001'
        
        # Verify mission
        mission = db.query(Mission).filter(
            Mission.id == mission_id,
            Mission.user_id == user_id
        ).first()
        
        if not mission:
            mission = Mission(
                id=mission_id,
                user_id=user_id,
                name=f"Video Analysis {datetime.utcnow().strftime('%Y-%m-%d %H:%M')}",
                source_type='upload',
                status='processing'
            )
            db.add(mission)
            db.flush()
        
        # Read video data
        video_data = await file.read()
        
        # Analyze video
        ai_service = AIService()
        options = AnalysisOptions(
            min_confidence=min_confidence,
            frame_interval=frame_interval,
            sensitivity=sensitivity
        )
        
        # Extract and analyze frames
        from app.services.processing import ProcessingService
        processing_service = ProcessingService()
        
        detections = []
        all_results = []
        persistence_service = PersistenceService(db)
        
        for frame_info in processing_service.extract_frames_from_video(video_data, frame_interval):
            frame_data = frame_info['frame_data']
            frame_number = frame_info['frame_number']
            
            try:
                # Analyze frame
                result = ai_service.analyze_image(frame_data, options)
                result.frame_number = frame_number
                
                all_results.append(result)
                
                # Save analysis to database
                try:
                    saved_data = persistence_service.save_analysis(
                        detection_result=result,
                        mission_id=mission_id,
                        source_file=file.filename,
                        frame_number=frame_number,
                        analysis_mode=analysis_mode,
                        sensitivity=sensitivity
                    )
                    
                    # Get detection from saved data
                    if saved_data.get('detection'):
                        detections.append(saved_data['detection'])
                        
                except Exception as e:
                    print(f"Error saving frame {frame_number} analysis: {e}")
                    # Continue processing other frames
                    continue
                
            except Exception as e:
                print(f"Error analyzing frame {frame_number}: {e}")
                continue
        
        # Generate video summary
        video_summary = _generate_video_summary(all_results)
        
        db.commit()
        
        return {
            "success": True,
            "detections": detections,
            "video_summary": video_summary,
            "total_frames_analyzed": len(all_results),
            "total_detections": len(detections),
            "message": f"Analyzed {len(all_results)} frames, saved {len(detections)} detections"
        }
        
    except Exception as e:
        db.rollback()
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/analyses")
async def list_environment_analyses(
    mission_id: Optional[str] = Query(None),
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0),
    current_user: User = Depends(get_optional_user),
    db: Session = Depends(get_db)
):
    """Get history of environment analyses"""
    try:
        persistence_service = PersistenceService(db)
        analyses = persistence_service.get_analysis_history(
            mission_id=mission_id,
            limit=limit,
            offset=offset
        )
        
        return {
            "success": True,
            "analyses": analyses,
            "total": len(analyses)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/comparisons")
async def list_environment_comparisons(
    mission_id: Optional[str] = Query(None),
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    current_user: User = Depends(get_optional_user),
    db: Session = Depends(get_db)
):
    """Get history of environment comparisons"""
    try:
        persistence_service = PersistenceService(db)
        comparisons = persistence_service.get_comparison_history(
            mission_id=mission_id,
            limit=limit,
            offset=offset
        )
        
        return {
            "success": True,
            "comparisons": comparisons,
            "total": len(comparisons)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


def _generate_video_summary(results):
    """Generate summary from video frame analyses"""
    if not results:
        return {
            "summary": "No frames analyzed",
            "key_findings": [],
            "environmental_trends": {}
        }
    
    # Aggregate data across frames
    all_species = {}
    all_environments = []
    all_features = set()
    
    for result in results:
        # Aggregate species
        animals = result.primary_objects.get('animals', [])
        for animal in animals:
            species = animal.get('species', 'Unknown')
            all_species[species] = all_species.get(species, 0) + animal.get('count', 0)
        
        # Aggregate environments
        if result.environment:
            all_environments.append(result.environment)
        
        # Aggregate features
        if result.notable_features:
            all_features.update(result.notable_features)
    
    # Generate summary
    summary_parts = [
        f"Analyzed {len(results)} frames from video.",
        f"Detected {len(all_species)} different species.",
        f"Found {len(all_features)} notable features across the video."
    ]
    
    return {
        "summary": " ".join(summary_parts),
        "key_findings": list(all_features)[:10],  # Top 10 features
        "species_detected": all_species,
        "environmental_trends": {
            "total_frames": len(results),
            "frames_with_detections": len([r for r in results if r.count > 0])
        }
    }
