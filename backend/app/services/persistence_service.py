"""
Persistence Service
Unified service for persisting all analysis data to database
"""
from typing import Optional, Dict, List, Any
from sqlalchemy.orm import Session
from datetime import datetime
import uuid

from app.services.ai_service import DetectionResult
from app.services.environment_comparison_service import ComparisonResult


class PersistenceService:
    """Service for persisting analysis data to database"""
    
    def __init__(self, db: Session):
        self.db = db
    
    def save_analysis(
        self,
        detection_result: DetectionResult,
        mission_id: str,
        source_file: Optional[str] = None,
        storage_source: Optional[str] = None,
        storage_file_path: Optional[str] = None,
        frame_number: Optional[int] = None,
        analysis_mode: str = 'llm',
        sensitivity: str = 'medium',
        detection_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Save comprehensive environment analysis to database.
        
        Args:
            detection_result: DetectionResult from AI service
            mission_id: Mission ID
            source_file: Source filename
            storage_source: Storage provider (local, s3, gdrive, azure)
            storage_file_path: Path in storage
            frame_number: Frame number if from video
            analysis_mode: Analysis mode used (llm, ml)
            sensitivity: Sensitivity level
            detection_id: Optional existing detection ID to link
        
        Returns:
            Dictionary with saved analysis data
        """
        try:
            from app.models import EnvironmentAnalysis, Detection, BoundingBox, Location, Mission
            
            # Get or create mission
            mission = self.db.query(Mission).filter(Mission.id == mission_id).first()
            if not mission:
                mission = Mission(
                    id=mission_id,
                    user_id='guest-user-uuid-0001',  # Default guest user
                    name=f"Analysis {datetime.utcnow().strftime('%Y-%m-%d %H:%M')}",
                    source_type='upload',
                    status='processing'
                )
                self.db.add(mission)
                self.db.flush()
            
            # Helper to truncate strings safely
            def truncate(s: str, max_len: int) -> str:
                if s and len(s) > max_len:
                    return s[:max_len-3] + '...'
                return s or ''
            
            # Create or update detection if detection_id provided
            if detection_id:
                detection = self.db.query(Detection).filter(Detection.id == detection_id).first()
            else:
                detection = Detection(
                    id=str(uuid.uuid4()),
                    mission_id=mission_id,
                    species=truncate(detection_result.species, 100),
                    count=detection_result.count,
                    confidence=detection_result.confidence,
                    behavior=truncate(detection_result.behavior, 100),
                    description=detection_result.description,
                    source_file=truncate(source_file, 255) if source_file else None,
                    frame_number=frame_number,
                    timestamp=detection_result.timestamp or datetime.utcnow(),
                    scene_summary=detection_result.scene_summary,
                    ecological_assessment=detection_result.ecological_assessment,
                    primary_objects=detection_result.primary_objects,
                    environment=detection_result.environment,
                    notable_features=detection_result.notable_features,
                    analysis_mode=analysis_mode
                )
                self.db.add(detection)
                self.db.flush()
            
            # Extract ecosystem health from environment data
            # Guard: LLM may return environment as a string instead of dict
            environment = detection_result.environment or {}
            if not isinstance(environment, dict):
                environment = {}
            ecosystem_health = environment.get('ecosystem_health', {})
            if not isinstance(ecosystem_health, dict):
                ecosystem_health = {}
            human_impact = environment.get('human_impact', {})
            if not isinstance(human_impact, dict):
                human_impact = {}
            
            # Create environment analysis
            env_analysis = EnvironmentAnalysis(
                id=str(uuid.uuid4()),
                mission_id=mission_id,
                detection_id=detection.id,
                scene_summary=detection_result.scene_summary,
                ecological_assessment=detection_result.ecological_assessment,
                confidence=detection_result.confidence,
                primary_objects=detection_result.primary_objects,
                environment=detection_result.environment,
                notable_features=detection_result.notable_features,
                ecosystem_health_score=ecosystem_health.get('overall_score'),
                ecosystem_threats=ecosystem_health.get('threats', []),
                ecosystem_positive_indicators=ecosystem_health.get('positive_indicators', []),
                human_impact_presence=human_impact.get('presence', False),
                human_impact_types=human_impact.get('types', []),
                human_impact_severity=human_impact.get('severity'),
                source_file=source_file,
                storage_source=storage_source,
                storage_file_path=storage_file_path,
                frame_number=frame_number,
                analysis_mode=analysis_mode,
                sensitivity=sensitivity,
                timestamp=detection_result.timestamp or datetime.utcnow()
            )
            
            self.db.add(env_analysis)
            
            # Save bounding boxes
            for box_data in detection_result.bounding_boxes:
                bbox = BoundingBox(
                    id=str(uuid.uuid4()),
                    detection_id=detection.id,
                    xmin=box_data.get('xmin', 0),
                    ymin=box_data.get('ymin', 0),
                    xmax=box_data.get('xmax', 0),
                    ymax=box_data.get('ymax', 0),
                    label=truncate(box_data.get('label', ''), 100),
                    confidence=box_data.get('confidence', 0),
                    category=truncate(box_data.get('category', ''), 50)
                )
                self.db.add(bbox)
            
            self.db.commit()
            self.db.refresh(env_analysis)
            self.db.refresh(detection)
            
            return {
                'environment_analysis': env_analysis.to_dict(),
                'detection': detection.to_dict(include_boxes=True),
                'success': True
            }
            
        except Exception as e:
            self.db.rollback()
            raise Exception(f"Error saving analysis: {str(e)}")
    
    def save_comparison(
        self,
        comparison_result: ComparisonResult,
        mission_id: Optional[str] = None,
        source_file1: Optional[str] = None,
        source_file2: Optional[str] = None,
        label1: str = 'Before',
        label2: str = 'After'
    ) -> Dict[str, Any]:
        """
        Save comparison result to database.
        
        Args:
            comparison_result: ComparisonResult from comparison service
            mission_id: Optional mission ID
            source_file1: First image filename
            source_file2: Second image filename
            label1: Label for first image
            label2: Label for second image
        
        Returns:
            Dictionary with saved comparison data
        """
        try:
            from app.models import EnvironmentAnalysis, EnvironmentComparison
            
            # Generate mission ID if not provided
            if not mission_id:
                mission_id = str(uuid.uuid4())
            
            # Save both analyses first
            analysis1_data = self.save_analysis(
                comparison_result.image1_analysis,
                mission_id,
                source_file=source_file1
            )
            analysis1_id = analysis1_data['environment_analysis']['id']
            
            analysis2_data = self.save_analysis(
                comparison_result.image2_analysis,
                mission_id,
                source_file=source_file2
            )
            analysis2_id = analysis2_data['environment_analysis']['id']
            
            # Convert changes to dict format
            changes_dict = []
            for change in comparison_result.changes:
                changes_dict.append({
                    'type': change.type.value if hasattr(change.type, 'value') else str(change.type),
                    'category': change.category,
                    'description': change.description,
                    'before_value': change.before_value,
                    'after_value': change.after_value,
                    'severity': change.severity.value if hasattr(change.severity, 'value') else str(change.severity),
                    'confidence': change.confidence,
                    'location': change.location
                })
            
            # Create comparison record
            comparison = EnvironmentComparison(
                id=str(uuid.uuid4()),
                mission_id=mission_id,
                analysis1_id=analysis1_id,
                analysis2_id=analysis2_id,
                label1=label1,
                label2=label2,
                changes=changes_dict,
                summary=comparison_result.summary,
                overall_change_score=comparison_result.overall_change_score,
                change_categories=comparison_result.change_categories,
                source_file1=source_file1,
                source_file2=source_file2
            )
            
            self.db.add(comparison)
            self.db.commit()
            self.db.refresh(comparison)
            
            return {
                'comparison': comparison.to_dict(),
                'analysis1': analysis1_data,
                'analysis2': analysis2_data,
                'success': True
            }
            
        except Exception as e:
            self.db.rollback()
            raise Exception(f"Error saving comparison: {str(e)}")
    
    def link_analysis_to_file(
        self,
        analysis_id: str,
        storage_source: str,
        storage_file_path: str
    ) -> bool:
        """
        Link an analysis to a storage file.
        
        Args:
            analysis_id: Environment analysis ID
            storage_source: Storage provider
            storage_file_path: Path in storage
        
        Returns:
            True if successful
        """
        try:
            from app.models.environment_analysis import EnvironmentAnalysis
            
            analysis = self.db.query(EnvironmentAnalysis).filter(
                EnvironmentAnalysis.id == analysis_id
            ).first()
            
            if not analysis:
                return False
            
            analysis.storage_source = storage_source
            analysis.storage_file_path = storage_file_path
            analysis.updated_at = datetime.utcnow()
            
            self.db.commit()
            return True
            
        except Exception:
            self.db.rollback()
            return False
    
    def get_analysis_history(
        self,
        mission_id: Optional[str] = None,
        limit: int = 100,
        offset: int = 0
    ) -> List[Dict[str, Any]]:
        """
        Get analysis history.
        
        Args:
            mission_id: Optional mission ID filter
            limit: Maximum number of results
            offset: Offset for pagination
        
        Returns:
            List of analysis dictionaries
        """
        try:
            from app.models.environment_analysis import EnvironmentAnalysis
            
            query = self.db.query(EnvironmentAnalysis)
            
            if mission_id:
                query = query.filter(EnvironmentAnalysis.mission_id == mission_id)
            
            analyses = query.order_by(
                EnvironmentAnalysis.timestamp.desc()
            ).limit(limit).offset(offset).all()
            
            return [analysis.to_dict() for analysis in analyses]
            
        except Exception as e:
            raise Exception(f"Error getting analysis history: {str(e)}")
    
    def get_comparison_history(
        self,
        mission_id: Optional[str] = None,
        limit: int = 50,
        offset: int = 0
    ) -> List[Dict[str, Any]]:
        """
        Get comparison history.
        
        Args:
            mission_id: Optional mission ID filter
            limit: Maximum number of results
            offset: Offset for pagination
        
        Returns:
            List of comparison dictionaries
        """
        try:
            from app.models.environment_analysis import EnvironmentComparison
            
            query = self.db.query(EnvironmentComparison)
            
            if mission_id:
                query = query.filter(EnvironmentComparison.mission_id == mission_id)
            
            comparisons = query.order_by(
                EnvironmentComparison.created_at.desc()
            ).limit(limit).offset(offset).all()
            
            return [comparison.to_dict() for comparison in comparisons]
            
        except Exception as e:
            raise Exception(f"Error getting comparison history: {str(e)}")
