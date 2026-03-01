"""
AI Analysis API Routes - FastAPI
Unified analysis endpoint with automatic method selection via Decision Engine
"""
from fastapi import APIRouter, Depends, File, UploadFile, HTTPException, Form
from sqlalchemy.orm import Session
from typing import Optional
from datetime import datetime
import uuid

from app.database import get_db
from app.auth_utils import get_current_user, get_optional_user
from app.models import User, Detection, BoundingBox, Mission, Location, EnvironmentAnalysis
from app.core.analysis_orchestrator import (
    AnalysisOrchestrator, 
    AnalysisOptions, 
    AnalysisResult,
    get_orchestrator
)
from app.core.decision_engine import AnalysisMethod
from app.utils.security import InputValidator, FileValidationError

router = APIRouter(prefix="/api/v1/analyze", tags=["analysis"])


def _generate_video_summary(
    frame_results: list,
    all_objects: dict,
    all_categories: set,
    video_metadata: dict
) -> dict:
    """Generate a comprehensive summary from video analysis results."""
    if not frame_results:
        return {
            "overall_description": "No frames could be analyzed from the video.",
            "key_observations": [],
            "scene_type": "unknown",
            "confidence": 0
        }
    
    # Collect scene summaries
    scene_summaries = [r.get('scene_summary') or r.get('description', '') for r in frame_results if r.get('scene_summary') or r.get('description')]
    
    # Get most common scene type
    scene_types = [r.get('environment', {}).get('scene_type', 'unknown') for r in frame_results]
    scene_types = [s for s in scene_types if s and s != 'unknown']
    primary_scene = max(set(scene_types), key=scene_types.count) if scene_types else 'mixed'
    
    # Calculate average confidence
    confidences = [r.get('confidence', 0) for r in frame_results]
    avg_confidence = sum(confidences) / len(confidences) if confidences else 0
    
    # Generate key observations
    key_observations = []
    
    # Animals detected
    if 'animals' in all_objects and all_objects['animals']:
        species_counts = {}
        for animal in all_objects['animals']:
            species = animal.get('species', 'unknown')
            count = animal.get('count', 1)
            species_counts[species] = species_counts.get(species, 0) + count
        for species, count in sorted(species_counts.items(), key=lambda x: x[1], reverse=True)[:5]:
            key_observations.append(f"{species}: {count} detected")
    
    # People detected
    if 'people' in all_objects and all_objects['people']:
        total_people = sum(p.get('count', 1) for p in all_objects['people'])
        key_observations.append(f"People: {total_people} detected")
    
    # Other objects
    if 'objects' in all_objects and all_objects['objects']:
        obj_counts = {}
        for obj in all_objects['objects']:
            name = obj.get('name', 'object')
            obj_counts[name] = obj_counts.get(name, 0) + obj.get('count', 1)
        for name, count in sorted(obj_counts.items(), key=lambda x: x[1], reverse=True)[:5]:
            key_observations.append(f"{name}: {count} detected")
    
    # Build overall description
    duration = video_metadata.get('duration', 0)
    num_frames = len(frame_results)
    
    if scene_summaries:
        # Use first meaningful summary as base
        base_summary = scene_summaries[0][:200] if scene_summaries else "Video footage"
    else:
        base_summary = "Video footage analyzed"
    
    overall_description = f"{base_summary}. Analysis covered {num_frames} frames over {duration:.1f} seconds."
    
    if all_categories:
        overall_description += f" Detected categories: {', '.join(sorted(all_categories)[:10])}."
    
    return {
        "overall_description": overall_description,
        "key_observations": key_observations[:10],
        "scene_type": primary_scene,
        "confidence": round(avg_confidence, 3),
        "frames_with_detections": sum(1 for r in frame_results if r.get('objects_count', 0) > 0),
        "duration_seconds": duration
    }


def _get_key_frame_indices(total_frames: int, analysis_quality: str) -> set:
    """
    Determine which frame indices should receive detailed (LLM) analysis.
    
    Args:
        total_frames: Total number of frames to analyze
        analysis_quality: 'fast', 'balanced', or 'detailed'
    
    Returns:
        Set of frame indices that are key frames
    """
    if total_frames == 0:
        return set()
    
    if analysis_quality == 'fast':
        # Only first and last frames get LLM analysis
        return {0, max(0, total_frames - 1)}
    
    elif analysis_quality == 'detailed':
        # All frames get detailed analysis
        return set(range(total_frames))
    
    else:  # 'balanced' - default
        # First, last, and every 4th frame (roughly 25% of frames)
        key_frames = {0, max(0, total_frames - 1)}  # First and last
        
        # Add evenly distributed middle frames
        if total_frames > 4:
            step = max(2, total_frames // 5)  # About 20% of frames
            for i in range(step, total_frames - 1, step):
                key_frames.add(i)
        
        return key_frames


def _get_frame_analysis_options(
    sensitivity: str,
    analysis_quality: str,
    is_key_frame: bool,
    analysis_mode: str = 'general',
    enable_anomaly_detection: bool = False
) -> AnalysisOptions:
    """
    Get analysis options for a video frame based on quality mode and key frame status.
    
    Args:
        sensitivity: Detection sensitivity (low, medium, high)
        analysis_quality: 'fast', 'balanced', or 'detailed'
        is_key_frame: Whether this is a key frame requiring detailed analysis
        analysis_mode: 'general', 'survey', 'cctv', 'environmental'
        enable_anomaly_detection: Whether to detect anomalies
    
    Returns:
        AnalysisOptions configured for this frame
    """
    if analysis_quality == 'fast':
        # Fast mode: ML-only for non-key frames, hybrid for key frames
        return AnalysisOptions(
            sensitivity=sensitivity,
            prefer_speed=not is_key_frame,  # Key frames don't prefer speed
            prefer_detail=False,
            detect_all_objects=True,
            detailed_analysis=is_key_frame,
            analysis_mode=analysis_mode,
            enable_anomaly_detection=enable_anomaly_detection and is_key_frame
        )
    
    elif analysis_quality == 'detailed':
        # Detailed mode: LLM/Hybrid for all frames
        return AnalysisOptions(
            sensitivity=sensitivity,
            prefer_speed=False,
            prefer_detail=True,  # Always prefer detail
            detect_all_objects=True,
            detailed_analysis=True,
            analysis_mode=analysis_mode,
            enable_anomaly_detection=enable_anomaly_detection
        )
    
    else:  # 'balanced' - default
        # Balanced mode: Let Decision Engine decide, but key frames get more detail
        return AnalysisOptions(
            sensitivity=sensitivity,
            prefer_speed=False,  # Don't force speed mode
            prefer_detail=is_key_frame,  # Key frames prefer detail
            detect_all_objects=True,
            detailed_analysis=is_key_frame,
            analysis_mode=analysis_mode,
            enable_anomaly_detection=enable_anomaly_detection and is_key_frame
        )


def _deduplicate_objects(all_objects: dict) -> dict:
    """Deduplicate and aggregate objects from multiple frames."""
    result = {}
    
    # Animals - group by species
    if 'animals' in all_objects and all_objects['animals']:
        species_map = {}
        for animal in all_objects['animals']:
            species = animal.get('species', 'unknown')
            if species not in species_map:
                species_map[species] = {
                    'species': species,
                    'count': 0,
                    'behaviors': set()
                }
            species_map[species]['count'] = max(species_map[species]['count'], animal.get('count', 1))
            if animal.get('behavior'):
                species_map[species]['behaviors'].add(animal['behavior'])
        
        result['animals'] = [
            {
                'species': v['species'],
                'count': v['count'],
                'behaviors': list(v['behaviors'])[:3]
            }
            for v in sorted(species_map.values(), key=lambda x: x['count'], reverse=True)
        ]
    
    # People - aggregate
    if 'people' in all_objects and all_objects['people']:
        max_count = max(p.get('count', 1) for p in all_objects['people'])
        activities = set()
        for p in all_objects['people']:
            if p.get('activity'):
                activities.add(p['activity'])
        result['people'] = [{
            'count': max_count,
            'activities': list(activities)[:5]
        }]
    
    # Objects - group by name
    if 'objects' in all_objects and all_objects['objects']:
        obj_map = {}
        for obj in all_objects['objects']:
            name = obj.get('name', 'object')
            if name not in obj_map:
                obj_map[name] = {
                    'name': name,
                    'category': obj.get('category', 'other'),
                    'count': 0
                }
            obj_map[name]['count'] = max(obj_map[name]['count'], obj.get('count', 1))
        
        result['objects'] = sorted(obj_map.values(), key=lambda x: x['count'], reverse=True)[:20]
    
    # Trees - take max
    if 'trees' in all_objects and isinstance(all_objects['trees'], dict):
        result['trees'] = all_objects['trees']
    
    return result


def save_detection_result(
    db: Session,
    result: AnalysisResult,
    mission_id: str,
    filename: str,
    frame_number: Optional[int] = None,
    analysis_mode: str = 'general'
) -> Detection:
    """
    Save detection result to database.
    
    Args:
        db: Database session
        result: AnalysisResult from orchestrator
        mission_id: Mission ID
        filename: Source filename
        frame_number: Frame number for video
        analysis_mode: Analysis mode used
    
    Returns:
        Saved Detection object
    """
    # Create detection record with extended fields including new generalized fields
    detection_data = {
        'id': str(uuid.uuid4()),
        'mission_id': mission_id,
        'species': result.species,
        'count': result.count,
        'confidence': result.confidence,
        'behavior': result.behavior,
        'description': result.description,
        'scene_brief': result.scene_brief,
        'scene_classification': result.scene_classification,
        'scene_summary': result.scene_summary,
        'ecological_assessment': result.ecological_assessment,
        'primary_objects': result.primary_objects,
        'environment': result.environment,
        'notable_features': result.notable_features,
        'high_confidence_counts': result.high_confidence_counts,
        'objects_count': result.objects_count,
        'detected_categories': result.detected_categories,
        'analysis_mode': analysis_mode,
        'decision_method': result.analysis_method.value,
        'image_complexity': result.image_info.complexity if result.image_info else None,
        'source_file': filename,
        'frame_number': frame_number,
        'timestamp': datetime.utcnow()
    }
    
    # Add new generalized fields if Detection model supports them
    # These fields are added conditionally to maintain backward compatibility
    try:
        detection_data['scene_overview'] = result.scene_overview
        detection_data['time_of_day'] = result.time_of_day
        detection_data['lighting_conditions'] = result.lighting_conditions
        detection_data['scene_explanation'] = result.scene_explanation
        detection_data['detected_objects'] = result.detected_objects
        detection_data['anomalies'] = result.anomalies_detected
    except AttributeError:
        pass  # New fields not yet in AnalysisResult, skip
    
    detection = Detection(**detection_data)
    
    db.add(detection)
    db.flush()  # Get detection ID
    
    # Create bounding boxes
    for box_data in result.bounding_boxes:
        bbox = BoundingBox(
            id=str(uuid.uuid4()),
            detection_id=detection.id,
            xmin=box_data.get('xmin', 0),
            ymin=box_data.get('ymin', 0),
            xmax=box_data.get('xmax', 0),
            ymax=box_data.get('ymax', 0),
            label=box_data.get('label', ''),
            confidence=box_data.get('confidence', 0),
            category=box_data.get('category', 'other')
        )
        db.add(bbox)
    
    return detection


def save_environment_analysis(
    db: Session,
    result: AnalysisResult,
    mission_id: str,
    detection_id: str,
    filename: str,
    sensitivity: str
) -> EnvironmentAnalysis:
    """
    Save environment analysis to database.
    """
    # Extract ecosystem health from environment
    environment = result.environment or {}
    ecosystem_health = environment.get('ecosystem_health', {})
    human_impact = environment.get('human_impact', {})
    
    env_analysis = EnvironmentAnalysis(
        id=str(uuid.uuid4()),
        mission_id=mission_id,
        detection_id=detection_id,
        scene_summary=result.scene_summary,
        ecological_assessment=result.ecological_assessment,
        confidence=result.confidence,
        primary_objects=result.primary_objects,
        environment=result.environment,
        notable_features=result.notable_features,
        ecosystem_health_score=ecosystem_health.get('overall_score'),
        ecosystem_threats=ecosystem_health.get('threats', []),
        ecosystem_positive_indicators=ecosystem_health.get('positive_indicators', []),
        human_impact_presence=human_impact.get('presence', False),
        human_impact_types=human_impact.get('types', []),
        human_impact_severity=human_impact.get('severity'),
        source_file=filename,
        analysis_mode=result.analysis_method.value,
        sensitivity=sensitivity,
        timestamp=datetime.utcnow()
    )
    
    db.add(env_analysis)
    return env_analysis


@router.post("/image")
async def analyze_image(
    file: UploadFile = File(...),
    mission_id: str = Form(...),
    sensitivity: str = Form('medium'),
    prefer_speed: bool = Form(False),
    prefer_detail: bool = Form(False),
    analysis_mode: str = Form('general'),
    enable_anomaly_detection: bool = Form(False),
    current_user: User = Depends(get_optional_user),
    db: Session = Depends(get_db)
):
    """
    Analyze an image for comprehensive object detection.
    
    The analysis method (ML, LLM, or Hybrid) is automatically selected
    by the Decision Engine based on image characteristics and analysis mode.
    
    Args:
        file: Image file (JPEG/PNG)
        mission_id: Mission ID to associate with
        sensitivity: Detection sensitivity (low, medium, high)
        prefer_speed: If True, prioritize faster ML analysis
        prefer_detail: If True, prioritize detailed LLM analysis
        analysis_mode: Analysis mode - 'general', 'survey', 'cctv', 'environmental'
        enable_anomaly_detection: If True, enable anomaly detection
    
    Returns:
        Detection results with comprehensive object detection including:
        - Scene overview and explanation
        - Time of day and lighting analysis
        - Detected objects with counts and confidence
        - Anomalies (if detection enabled)
    """
    try:
        # Validate and read the uploaded file
        try:
            image_data, safe_filename = await InputValidator.validate_upload_file(
                file, file_type='image'
            )
        except FileValidationError as e:
            raise HTTPException(status_code=400, detail=f"File validation failed: {e.message}")
        
        # Validate image resolution (prevents OOM from extremely large images)
        try:
            InputValidator.validate_image_resolution(image_data)
        except FileValidationError as e:
            raise HTTPException(status_code=413, detail=f"Image validation failed: {e.message}")
        
        # Get or create mission
        user_id = current_user.id if current_user else 'guest-user-uuid-0001'
        
        mission = db.query(Mission).filter(Mission.id == mission_id).first()
        
        if not mission:
            # Auto-create mission
            mission = Mission(
                id=mission_id,
                user_id=user_id,
                name=f"Analysis {datetime.utcnow().strftime('%Y-%m-%d %H:%M')}",
                source_type='upload',
                status='processing'
            )
            db.add(mission)
            db.flush()
        
        # Create analysis options with new parameters
        options = AnalysisOptions(
            sensitivity=sensitivity,
            prefer_speed=prefer_speed,
            prefer_detail=prefer_detail,
            extract_gps=True,
            detect_all_objects=True,
            analysis_mode=analysis_mode,
            enable_anomaly_detection=enable_anomaly_detection
        )
        
        # Use orchestrator - it will automatically decide the best method
        orchestrator = get_orchestrator()
        result = orchestrator.analyze(image_data, options)
        
        # Save detection to database
        detection = save_detection_result(
            db, result, mission_id, safe_filename, 
            analysis_mode=analysis_mode
        )
        
        # Save environment analysis
        env_analysis = save_environment_analysis(
            db, result, mission_id, detection.id, safe_filename, sensitivity
        )
        
        # Generate annotated image with bounding boxes
        from app.services.processing import ProcessingService
        processing_service = ProcessingService()
        
        annotated_image_base64 = None
        original_image_base64 = None
        
        try:
            # Create annotated image with detection boxes
            if result.bounding_boxes:
                annotated_image_base64 = processing_service.annotate_image_with_detections(
                    image_data,
                    result.bounding_boxes,
                    return_base64=True
                )
            
            # Also include original image as base64 for comparison
            original_image_base64 = processing_service.image_to_base64(image_data)
        except Exception as e:
            print(f"Image annotation failed: {e}")
        
        # Extract GPS if available
        try:
            from app.services.ai_service import AIService
            ai_service = AIService()
            gps_data = ai_service.extract_gps_from_image(image_data)
            if gps_data:
                location = Location(
                    id=str(uuid.uuid4()),
                    detection_id=detection.id,
                    latitude=gps_data['latitude'],
                    longitude=gps_data['longitude'],
                    altitude=gps_data.get('altitude')
                )
                db.add(location)
        except Exception as e:
            print(f"GPS extraction failed: {e}")
        
        # Update mission status
        mission.status = 'completed'
        mission.processed_frames = (mission.processed_frames or 0) + 1
        mission.completed_at = datetime.utcnow()
        
        db.commit()
        db.refresh(detection)
        
        # Get detection dict from database (now includes all fields)
        detection_dict = detection.to_dict(include_boxes=True, include_location=True)
        
        # Ensure enhanced fields are included (in case DB doesn't have them yet)
        if not detection_dict.get('scene_brief'):
            detection_dict['scene_brief'] = result.scene_brief
        if not detection_dict.get('scene_classification'):
            detection_dict['scene_classification'] = result.scene_classification
        if not detection_dict.get('high_confidence_counts'):
            detection_dict['high_confidence_counts'] = result.high_confidence_counts
        if not detection_dict.get('objects_count'):
            detection_dict['objects_count'] = result.objects_count
        if not detection_dict.get('detected_categories'):
            detection_dict['detected_categories'] = result.detected_categories
        
        # Add new generalized fields from result
        detection_dict['scene_overview'] = result.scene_overview
        detection_dict['time_of_day'] = result.time_of_day
        detection_dict['lighting_conditions'] = result.lighting_conditions
        detection_dict['scene_explanation'] = result.scene_explanation
        detection_dict['detected_objects'] = result.detected_objects
        detection_dict['anomalies_detected'] = result.anomalies_detected
        
        return {
            "success": True,
            "detection": detection_dict,
            "environment_analysis_id": env_analysis.id,
            "analysis_method": result.analysis_method.value,
            "analysis_mode": analysis_mode,
            "anomaly_detection_enabled": enable_anomaly_detection,
            "decision_factors": result.analysis_metadata.get('decision_factors', {}),
            "images": {
                "original": original_image_base64,
                "annotated": annotated_image_base64,
            },
            "message": f"Image analysis completed using {result.analysis_method.value.upper()} mode ({analysis_mode} analysis)"
        }
        
    except Exception as e:
        import traceback
        db.rollback()
        print(f"ERROR in analyze_image: {str(e)}")
        print(f"STACK TRACE: {traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/video")
async def analyze_video(
    file: UploadFile = File(...),
    mission_id: str = Form(...),
    frame_interval: float = Form(0.5),
    max_frames: int = Form(30),
    sensitivity: str = Form('medium'),
    analysis_quality: str = Form('balanced'),
    analysis_mode: str = Form('general'),
    enable_anomaly_detection: bool = Form(False),
    current_user: User = Depends(get_optional_user),
    db: Session = Depends(get_db)
):
    """
    Analyze a video for comprehensive object detection (extracts frames and analyzes each).
    
    The analysis method is automatically selected for each frame, with key frames
    receiving more detailed LLM analysis.
    
    Args:
        file: Video file
        mission_id: Mission ID
        frame_interval: Seconds between frame extractions (default 0.5 = 2 frames/sec)
        max_frames: Maximum frames to analyze (default 30)
        sensitivity: Detection sensitivity
        analysis_quality: Quality mode - 'fast' (ML only), 'balanced' (smart hybrid), 'detailed' (LLM on key frames)
        analysis_mode: Analysis mode - 'general', 'survey', 'cctv', 'environmental'
        enable_anomaly_detection: If True, enable anomaly detection for each frame
    
    Returns:
        Video analysis with detections, summary, anomalies, and metadata
    """
    try:
        # Validate and read the uploaded video file
        try:
            video_data, safe_filename = await InputValidator.validate_upload_file(
                file, file_type='video'
            )
        except FileValidationError as e:
            raise HTTPException(status_code=400, detail=f"File validation failed: {e.message}")
        
        user_id = current_user.id if current_user else 'guest-user-uuid-0001'
        
        # Get or create mission
        mission = db.query(Mission).filter(Mission.id == mission_id).first()
        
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
        
        # Get video metadata and extract frames
        from app.services.processing import ProcessingService
        processing_service = ProcessingService()
        
        # Get video info
        video_metadata = processing_service.get_video_metadata(video_data)
        
        orchestrator = get_orchestrator()
        frame_results = []
        all_objects = {}  # Aggregate objects across frames
        all_categories = set()
        total_object_count = 0
        analysis_methods_used = []
        
        frames_to_analyze = list(processing_service.extract_frames_from_video(
            video_data, 
            frame_interval,  # float interval for sub-second extraction (0.5 = 2fps)
            max_frames,
            enable_dedup=True,  # Enable frame deduplication
            similarity_threshold=0.92  # Skip frames >92% similar
        ))
        
        total_frames = len(frames_to_analyze)
        
        # Get dedup stats from last frame (contains cumulative skipped count)
        skipped_similar_frames = frames_to_analyze[-1].get('skipped_similar', 0) if frames_to_analyze else 0
        
        # Determine key frames for detailed analysis (first, last, and evenly distributed middle frames)
        key_frame_indices = _get_key_frame_indices(total_frames, analysis_quality)
        
        for frame_info in frames_to_analyze:
            frame_data = frame_info['frame_data']
            frame_number = frame_info['frame_number']
            timestamp = frame_info.get('timestamp', 0)
            timestamp_formatted = frame_info.get('timestamp_formatted', f"{timestamp:.2f}s")
            extraction_index = frame_info.get('extraction_index', 0)
            
            # Determine analysis options based on quality mode and whether this is a key frame
            is_key_frame = extraction_index in key_frame_indices
            options = _get_frame_analysis_options(
                sensitivity=sensitivity,
                analysis_quality=analysis_quality,
                is_key_frame=is_key_frame,
                analysis_mode=analysis_mode,
                enable_anomaly_detection=enable_anomaly_detection
            )
            
            try:
                # Analyze frame - method determined by quality mode and key frame status
                result = orchestrator.analyze(frame_data, options)
                
                # Track analysis method
                analysis_methods_used.append(result.analysis_method.value)
                
                # Save detection to database
                detection = save_detection_result(
                    db, result, mission_id, safe_filename, frame_number,
                    analysis_mode=analysis_mode
                )
                
                # Generate annotated frame image with bounding boxes
                annotated_frame_base64 = None
                original_frame_base64 = None
                thumbnail_base64 = None
                
                try:
                    # Always include original frame
                    original_frame_base64 = processing_service.image_to_base64(frame_data)
                    
                    # Create annotated frame if there are detections
                    if result.bounding_boxes:
                        annotated_frame_base64 = processing_service.annotate_image_with_detections(
                            frame_data,
                            result.bounding_boxes,
                            return_base64=True
                        )
                    
                    # Create thumbnail for frame selector
                    thumbnail_base64 = processing_service.create_thumbnail_base64(
                        frame_data,
                        size=(160, 120)
                    )
                except Exception as img_err:
                    print(f"Frame image processing error: {img_err}")
                
                # Build frame result with timestamp info and images
                frame_result = {
                    **detection.to_dict(include_boxes=True),
                    'scene_brief': result.scene_brief,
                    'scene_classification': result.scene_classification,
                    'high_confidence_counts': result.high_confidence_counts,
                    # New generalized fields
                    'scene_overview': result.scene_overview,
                    'time_of_day': result.time_of_day,
                    'lighting_conditions': result.lighting_conditions,
                    'scene_explanation': result.scene_explanation,
                    'detected_objects': result.detected_objects,
                    'anomalies_detected': result.anomalies_detected,
                    # Frame metadata
                    'frame_timestamp': timestamp,
                    'frame_timestamp_formatted': timestamp_formatted,
                    'extraction_index': extraction_index,
                    'analysis_method': result.analysis_method.value,
                    'is_key_frame': is_key_frame,
                    'images': {
                        'original': original_frame_base64,
                        'annotated': annotated_frame_base64,
                        'thumbnail': thumbnail_base64,
                    },
                }
                frame_results.append(frame_result)
                
                # Aggregate objects across frames
                if result.primary_objects:
                    for category, items in result.primary_objects.items():
                        if isinstance(items, list):
                            if category not in all_objects:
                                all_objects[category] = []
                            all_objects[category].extend(items)
                        elif isinstance(items, dict) and 'total_count' in items:
                            if category not in all_objects:
                                all_objects[category] = items
                            else:
                                all_objects[category]['total_count'] = max(
                                    all_objects[category].get('total_count', 0),
                                    items.get('total_count', 0)
                                )
                
                # Aggregate categories
                if result.detected_categories:
                    all_categories.update(result.detected_categories)
                
                total_object_count += result.objects_count or 0
                
            except Exception as e:
                print(f"Error analyzing frame {frame_number}: {e}")
                continue
        
        # Generate video summary
        video_summary = _generate_video_summary(
            frame_results,
            all_objects,
            all_categories,
            video_metadata
        )
        
        # Determine most common analysis method
        primary_method = max(set(analysis_methods_used), key=analysis_methods_used.count) if analysis_methods_used else 'hybrid'
        
        # Update mission
        mission.status = 'completed'
        mission.processed_frames = len(frame_results)
        mission.completed_at = datetime.utcnow()
        
        db.commit()
        
        # Count key frames that received detailed analysis
        key_frames_analyzed = sum(1 for f in frame_results if f.get('is_key_frame', False))
        
        # Collect anomalies from all frames
        all_anomalies = []
        for fr in frame_results:
            frame_anomalies = fr.get('anomalies_detected', [])
            if frame_anomalies:
                for anomaly in frame_anomalies:
                    anomaly['frame_index'] = fr.get('extraction_index', 0)
                    anomaly['frame_timestamp'] = fr.get('frame_timestamp', 0)
                    all_anomalies.append(anomaly)
        
        return {
            "success": True,
            "video_metadata": {
                "filename": safe_filename,
                "duration_seconds": video_metadata.get('duration', 0),
                "fps": video_metadata.get('fps', 0),
                "resolution": f"{video_metadata.get('width', 0)}x{video_metadata.get('height', 0)}",
                "total_frames": video_metadata.get('total_frames', 0),
            },
            "analysis_summary": {
                "frames_analyzed": len(frame_results),
                "unique_frames": len(frame_results),
                "similar_frames_skipped": skipped_similar_frames,
                "key_frames_analyzed": key_frames_analyzed,
                "frame_interval_seconds": frame_interval,
                "total_objects_detected": total_object_count,
                "unique_categories": list(all_categories),
                "primary_analysis_method": primary_method,
                "analysis_quality": analysis_quality,
                "analysis_mode": analysis_mode,
                "anomaly_detection_enabled": enable_anomaly_detection,
                "total_anomalies_detected": len(all_anomalies),
                "deduplication_enabled": True,
            },
            "video_summary": video_summary,
            "aggregated_objects": _deduplicate_objects(all_objects),
            "anomalies": all_anomalies if all_anomalies else None,
            "detections": frame_results,
            "message": f"Analyzed {len(frame_results)} unique frames ({skipped_similar_frames} similar frames skipped, {key_frames_analyzed} with detailed AI analysis) from {video_metadata.get('duration', 0):.1f}s video using {analysis_mode} mode"
        }
        
    except Exception as e:
        db.rollback()
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/batch")
async def batch_analyze(
    files: list[UploadFile] = File(...),
    mission_id: str = Form(...),
    sensitivity: str = Form('medium'),
    prefer_speed: bool = Form(False),
    current_user: User = Depends(get_optional_user),
    db: Session = Depends(get_db)
):
    """
    Batch analyze multiple images.
    
    The analysis method is automatically selected for each image.
    
    Args:
        files: List of image files
        mission_id: Mission ID
        sensitivity: Detection sensitivity
        prefer_speed: If True, prioritize faster analysis
    
    Returns:
        List of all detections
    """
    try:
        user_id = current_user.id if current_user else 'guest-user-uuid-0001'
        
        # Get or create mission
        mission = db.query(Mission).filter(Mission.id == mission_id).first()
        
        if not mission:
            mission = Mission(
                id=mission_id,
                user_id=user_id,
                name=f"Batch Analysis {datetime.utcnow().strftime('%Y-%m-%d %H:%M')}",
                source_type='upload',
                status='processing'
            )
            db.add(mission)
            db.flush()
        
        # Create options
        options = AnalysisOptions(
            sensitivity=sensitivity,
            prefer_speed=prefer_speed,
            detect_all_objects=True
        )
        
        orchestrator = get_orchestrator()
        all_detections = []
        validation_errors = []
        
        for file in files:
            try:
                # Validate each file
                try:
                    image_data, safe_filename = await InputValidator.validate_upload_file(
                        file, file_type='image'
                    )
                except FileValidationError as e:
                    validation_errors.append({"filename": file.filename, "error": e.message})
                    continue
                
                result = orchestrator.analyze(image_data, options)
                
                if result.count > 0 or result.objects_count > 0:
                    detection = save_detection_result(
                        db, result, mission_id, safe_filename
                    )
                    all_detections.append({
                        **detection.to_dict(include_boxes=True),
                        'analysis_method': result.analysis_method.value
                    })
                    
            except Exception as e:
                print(f"Error analyzing {file.filename}: {e}")
                validation_errors.append({"filename": file.filename, "error": str(e)})
                continue
        
        # Update mission
        mission.status = 'completed'
        mission.processed_frames = len(all_detections)
        mission.completed_at = datetime.utcnow()
        
        db.commit()
        
        return {
            "success": True,
            "detections": all_detections,
            "total_processed": len(files),
            "total_with_detections": len(all_detections),
            "validation_errors": validation_errors if validation_errors else None,
            "message": f"Batch analysis complete: {len(all_detections)} detections from {len(files)} images (analysis method auto-selected)"
        }
        
    except Exception as e:
        db.rollback()
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/history")
async def get_analysis_history(
    limit: int = 50,
    offset: int = 0,
    mission_id: Optional[str] = None,
    current_user: User = Depends(get_optional_user),
    db: Session = Depends(get_db)
):
    """
    Get analysis history.
    
    Args:
        limit: Maximum number of results
        offset: Offset for pagination
        mission_id: Optional mission ID filter
    
    Returns:
        List of past analyses
    """
    try:
        query = db.query(Detection)
        
        if mission_id:
            query = query.filter(Detection.mission_id == mission_id)
        
        detections = query.order_by(
            Detection.timestamp.desc()
        ).limit(limit).offset(offset).all()
        
        return {
            "success": True,
            "detections": [d.to_dict(include_boxes=True) for d in detections],
            "total": len(detections),
            "limit": limit,
            "offset": offset
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/methods")
async def get_analysis_methods():
    """
    Get information about available analysis methods and modes.
    
    Returns:
        List of analysis methods, modes, and their characteristics
    """
    return {
        "methods": [
            {
                "id": "ml",
                "name": "Machine Learning",
                "description": "Fast object detection using YOLO11 model. Best for simple scenes with known object types.",
                "speed": "fast",
                "detail_level": "basic",
                "auto_selected_when": "Simple images, urban scenes, or when speed is preferred"
            },
            {
                "id": "llm",
                "name": "Vision AI (LLM)",
                "description": "Detailed analysis using Google Gemini Vision. Best for complex scenes requiring rich descriptions.",
                "speed": "slower",
                "detail_level": "comprehensive",
                "auto_selected_when": "Complex scenes, images with text, or when detail is preferred"
            },
            {
                "id": "hybrid",
                "name": "Hybrid (ML + LLM)",
                "description": "Combines ML bounding boxes with LLM descriptions. Best balance of accuracy and detail.",
                "speed": "medium",
                "detail_level": "high",
                "auto_selected_when": "Complex scenes with many objects, or unknown scene types"
            }
        ],
        "analysis_modes": [
            {
                "id": "general",
                "name": "General Analysis",
                "description": "Comprehensive image analysis detecting all object types including buildings, vehicles, nature, people, infrastructure, and more.",
                "categories_detected": ["buildings", "vehicles", "people", "trees", "water_bodies", "roads", "traffic_lights", "animals", "birds", "agriculture", "religious_structures", "coastal_features"]
            },
            {
                "id": "survey",
                "name": "Survey Analysis",
                "description": "Specialized for infrastructure surveys - power lines, roads, bridges. Includes anomaly detection for damage, obstructions, and maintenance issues.",
                "categories_detected": ["power_lines", "roads", "bridges", "towers", "vegetation_encroachment", "structural_damage", "obstructions"],
                "anomaly_detection": True
            },
            {
                "id": "cctv",
                "name": "CCTV/Security Analysis",
                "description": "Optimized for security footage - people detection, activity analysis, crowd monitoring, and anomaly detection.",
                "categories_detected": ["people", "vehicles", "crowd_density", "activities", "access_points", "unusual_objects"],
                "anomaly_detection": True
            },
            {
                "id": "environmental",
                "name": "Environmental Analysis",
                "description": "Focus on ecological and environmental assessment - wildlife, vegetation health, water quality, and ecosystem indicators.",
                "categories_detected": ["wildlife", "vegetation", "water_bodies", "ecosystem_health", "human_impact", "conservation_concerns"]
            }
        ],
        "auto_selection": "The Decision Engine automatically selects the best method based on image characteristics and analysis mode. Analysis mode affects the depth and focus of detection."
    }
