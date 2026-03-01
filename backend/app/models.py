"""
EcoScan Drone AI - Database Models
Defines SQLAlchemy ORM models for all database tables
"""
import uuid
from datetime import datetime
from sqlalchemy import (
    Column, String, Integer, Boolean, DateTime, ForeignKey, 
    Float, Text, Enum, JSON
)
from sqlalchemy.orm import relationship
from app.database import Base


class User(Base):
    __tablename__ = "users"
    
    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    email = Column(String(255), unique=True, nullable=False, index=True)
    password_hash = Column(String(255), nullable=False)
    name = Column(String(100))
    role = Column(Enum("admin", "analyst", "viewer"), default="viewer", index=True)
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    missions = relationship("Mission", back_populates="user")
    storage_configs = relationship("StorageConfig", back_populates="user")


class Mission(Base):
    __tablename__ = "missions"
    
    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id = Column(String(36), ForeignKey("users.id"), index=True)
    name = Column(String(255), nullable=False)
    description = Column(Text)
    status = Column(Enum("pending", "processing", "completed", "failed"), 
                    default="pending", index=True)
    source_type = Column(Enum("upload", "s3", "gdrive", "azure", "gcs", "local"), 
                        default="upload", nullable=False)
    source_path = Column(String(500))
    total_frames = Column(Integer, default=0)
    processed_frames = Column(Integer, default=0)
    error_message = Column(Text)
    created_at = Column(DateTime, default=datetime.utcnow, index=True)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    completed_at = Column(DateTime, nullable=True)
    
    # Relationships
    user = relationship("User", back_populates="missions")
    detections = relationship("Detection", back_populates="mission", cascade="all, delete-orphan")
    mangrove_detections = relationship("MangroveDetection", back_populates="mission", cascade="all, delete-orphan")
    media_assets = relationship("MediaAsset", back_populates="mission", cascade="all, delete-orphan")


class Detection(Base):
    __tablename__ = "detections"
    
    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    mission_id = Column(String(36), ForeignKey("missions.id"), nullable=False, index=True)
    batch_job_id = Column(String(36), ForeignKey("batch_jobs.id"), index=True)
    species = Column(String(100), nullable=False, index=True)
    count = Column(Integer, default=1)
    confidence = Column(Float, nullable=False, index=True)
    behavior = Column(String(100))
    description = Column(Text)
    scene_brief = Column(Text)
    scene_classification = Column(String(100))
    scene_summary = Column(Text)
    ecological_assessment = Column(Text)
    primary_objects = Column(JSON)
    environment = Column(JSON)
    notable_features = Column(JSON)
    high_confidence_counts = Column(JSON)
    objects_count = Column(Integer)
    detected_categories = Column(JSON)
    analysis_mode = Column(String(20), default="llm", index=True)
    decision_method = Column(String(20), nullable=True)
    image_complexity = Column(Float, nullable=True)
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)
    frame_number = Column(Integer)
    thumbnail_path = Column(String(500))
    source_file = Column(String(255))
    created_at = Column(DateTime, default=datetime.utcnow)
    # New generalized fields
    scene_overview = Column(Text)
    time_of_day = Column(String(100))
    lighting_conditions = Column(String(100))
    scene_explanation = Column(Text)
    detected_objects = Column(JSON)
    anomalies = Column(JSON)
    
    # Relationships
    mission = relationship("Mission", back_populates="detections")
    batch_job = relationship("BatchJob")
    location = relationship("Location", back_populates="detection", uselist=False, cascade="all, delete-orphan")
    bounding_boxes = relationship("BoundingBox", back_populates="detection", cascade="all, delete-orphan")
    
    def to_dict(self, include_boxes=False, include_location=False):
        """Convert Detection object to dictionary for API response"""
        data = {
            "id": self.id,
            "mission_id": self.mission_id,
            "species": self.species,
            "count": self.count,
            "confidence": self.confidence,
            "behavior": self.behavior,
            "description": self.description,
            "scene_brief": self.scene_brief,
            "scene_classification": self.scene_classification,
            "scene_summary": self.scene_summary,
            "ecological_assessment": self.ecological_assessment,
            "primary_objects": self.primary_objects,
            "environment": self.environment,
            "notable_features": self.notable_features,
            "high_confidence_counts": self.high_confidence_counts,
            "objects_count": self.objects_count,
            "detected_categories": self.detected_categories,
            "analysis_mode": self.analysis_mode,
            "decision_method": self.decision_method,
            "image_complexity": self.image_complexity,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "frame_number": self.frame_number,
            "thumbnail_path": self.thumbnail_path,
            "source_file": self.source_file,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "scene_overview": self.scene_overview,
            "time_of_day": self.time_of_day,
            "lighting_conditions": self.lighting_conditions,
            "scene_explanation": self.scene_explanation,
            "detected_objects": self.detected_objects,
            "anomalies": self.anomalies,
        }
        
        if include_boxes and self.bounding_boxes:
            data["bounding_boxes"] = [
                {
                    "id": box.id,
                    "xmin": box.xmin,
                    "ymin": box.ymin,
                    "xmax": box.xmax,
                    "ymax": box.ymax,
                    "label": box.label,
                    "confidence": box.confidence,
                    "category": box.category
                }
                for box in self.bounding_boxes
            ]
        
        if include_location and self.location:
            data["location"] = {
                "id": self.location.id,
                "latitude": self.location.latitude,
                "longitude": self.location.longitude,
                "altitude": self.location.altitude,
                "accuracy": self.location.accuracy,
                "heading": self.location.heading,
                "address": self.location.address,
                "region": self.location.region,
                "country": self.location.country,
                "created_at": self.location.created_at.isoformat() if self.location.created_at else None
            }
        
        return data


class Location(Base):
    __tablename__ = "locations"
    
    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    detection_id = Column(String(36), ForeignKey("detections.id"), unique=True, nullable=False, index=True)
    latitude = Column(Float, nullable=False)
    longitude = Column(Float, nullable=False)
    altitude = Column(Float)
    accuracy = Column(Float)
    heading = Column(Float)
    address = Column(String(500))
    region = Column(String(100))
    country = Column(String(100))
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    detection = relationship("Detection", back_populates="location")


class BoundingBox(Base):
    __tablename__ = "bounding_boxes"
    
    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    detection_id = Column(String(36), ForeignKey("detections.id"), nullable=False, index=True)
    xmin = Column(Float, nullable=False)
    ymin = Column(Float, nullable=False)
    xmax = Column(Float, nullable=False)
    ymax = Column(Float, nullable=False)
    label = Column(String(100))
    confidence = Column(Float)
    category = Column(String(50), index=True)
    
    # Relationships
    detection = relationship("Detection", back_populates="bounding_boxes")


class StorageConfig(Base):
    __tablename__ = "storage_configs"
    
    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id = Column(String(36), ForeignKey("users.id"), nullable=False, index=True)
    provider = Column(Enum("s3", "gdrive", "azure", "gcs", "local"), nullable=False, index=True)
    name = Column(String(100), nullable=False)
    config_encrypted = Column(Text, nullable=False)
    is_active = Column(Boolean, default=True)
    last_synced = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    user = relationship("User", back_populates="storage_configs")
    
    __table_args__ = (
        {"mysql_charset": "utf8mb4", "mysql_collate": "utf8mb4_unicode_ci"},
    )


class MediaAsset(Base):
    __tablename__ = "media_assets"
    
    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    mission_id = Column(String(36), ForeignKey("missions.id"), nullable=False, index=True)
    filename = Column(String(255), nullable=False)
    original_filename = Column(String(255))
    file_type = Column(Enum("image", "video"), nullable=False, index=True)
    mime_type = Column(String(100))
    file_size = Column(Integer)
    storage_path = Column(String(500), nullable=False)
    thumbnail_path = Column(String(500))
    storage_provider = Column(Enum("local", "s3", "gdrive", "azure", "gcs"), default="local")
    status = Column(Enum("pending", "processing", "completed", "failed"), default="pending", index=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    mission = relationship("Mission", back_populates="media_assets")


class Area(Base):
    __tablename__ = "areas"
    
    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    name = Column(String(255), nullable=False)
    description = Column(Text)
    area_type = Column(String(50), index=True)
    center_latitude = Column(Float)
    center_longitude = Column(Float)
    boundary_coordinates = Column(JSON)
    total_area_sqm = Column(Float)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    mangrove_detections = relationship("MangroveDetection", back_populates="area")


class MangroveDetection(Base):
    __tablename__ = "mangrove_detections"
    
    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    mission_id = Column(String(36), ForeignKey("missions.id"), nullable=False, index=True)
    area_id = Column(String(36), ForeignKey("areas.id"), index=True)
    tree_count = Column(Integer, default=0)
    canopy_density = Column(Float)
    health_status = Column(String(50), index=True)
    health_score = Column(Float)
    confidence = Column(Float, nullable=False, index=True)
    diseases_detected = Column(JSON)
    disease_severity = Column(String(20))
    leaf_color_distribution = Column(JSON)
    defoliation_percentage = Column(Float)
    water_level = Column(String(50))
    human_impact = Column(JSON)
    storm_damage = Column(JSON)
    description = Column(Text)
    source_file = Column(String(255))
    analysis_mode = Column(String(20), default="llm", index=True)
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    mission = relationship("Mission", back_populates="mangrove_detections")
    area = relationship("Area", back_populates="mangrove_detections")
    mangrove_bounding_boxes = relationship("MangroveBoundingBox", back_populates="mangrove_detection", cascade="all, delete-orphan")


class MangroveBoundingBox(Base):
    __tablename__ = "mangrove_bounding_boxes"
    
    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    mangrove_detection_id = Column(String(36), ForeignKey("mangrove_detections.id"), nullable=False, index=True)
    xmin = Column(Float, nullable=False)
    ymin = Column(Float, nullable=False)
    xmax = Column(Float, nullable=False)
    ymax = Column(Float, nullable=False)
    label = Column(String(100))
    confidence = Column(Float)
    category = Column(String(50), index=True)
    
    # Relationships
    mangrove_detection = relationship("MangroveDetection", back_populates="mangrove_bounding_boxes")


class BatchJob(Base):
    __tablename__ = "batch_jobs"
    
    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    created_by = Column(String(36), ForeignKey("users.id"), index=True)
    mission_id = Column(String(36), ForeignKey("missions.id"), index=True)
    storage_config_id = Column(String(36), ForeignKey("storage_configs.id"), index=True)
    name = Column(String(255), nullable=False)
    description = Column(Text)
    status = Column(Enum("pending", "processing", "completed", "failed", "queued", "cancelled"), 
                    default="pending", index=True)
    job_type = Column(String(50), nullable=False, index=True)
    source_type = Column(String(50))
    storage_path = Column(Text)
    config_extensions = Column(String(255))
    total_files = Column(Integer, default=0)
    image_count = Column(Integer, default=0)
    video_count = Column(Integer, default=0)
    total_items = Column(Integer, default=0)
    processed_items = Column(Integer, default=0)
    failed_files = Column(Integer, default=0)
    error_count = Column(Integer, default=0)
    error_message = Column(Text)
    analysis_options = Column(Text)
    started_at = Column(DateTime)
    completed_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, index=True)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    celery_task_id = Column(String(100))
    
    # Relationships
    user = relationship("User")
    mission = relationship("Mission")
    storage_config = relationship("StorageConfig")
    files = relationship("BatchJobFile", back_populates="batch_job", cascade="all, delete-orphan")


class BatchJobFile(Base):
    __tablename__ = "batch_job_files"
    
    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    batch_job_id = Column(String(36), ForeignKey("batch_jobs.id"), nullable=False, index=True)
    filename = Column(String(255), nullable=False)
    original_filename = Column(String(255))
    file_type = Column(String(50))
    file_size = Column(Integer)
    storage_path = Column(String(500))
    status = Column(Enum("pending", "downloading", "processing", "completed", "failed"), 
                    default="pending", index=True)
    error_message = Column(Text)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    batch_job = relationship("BatchJob", back_populates="files")


class EnvironmentAnalysis(Base):
    __tablename__ = "environment_analyses"
    
    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    mission_id = Column(String(36), ForeignKey("missions.id"), nullable=False, index=True)
    detection_id = Column(String(36), ForeignKey("detections.id"), index=True)
    
    # Scene Analysis
    scene_summary = Column(Text, nullable=False)
    ecological_assessment = Column(Text)
    confidence = Column(Float, nullable=False, default=0.0)
    
    # Primary Objects (JSON)
    primary_objects = Column(JSON)
    
    # Environment Data (JSON)
    environment = Column(JSON)
    
    # Notable Features (JSON array)
    notable_features = Column(JSON)
    
    # Ecosystem Health
    ecosystem_health_score = Column(Float)
    ecosystem_threats = Column(JSON)
    ecosystem_positive_indicators = Column(JSON)
    
    # Human Impact
    human_impact_presence = Column(Boolean, default=False)
    human_impact_types = Column(JSON)
    human_impact_severity = Column(String(20))
    
    # Metadata
    source_file = Column(String(255))
    storage_source = Column(String(50))
    storage_file_path = Column(String(500))
    frame_number = Column(Integer)
    analysis_mode = Column(String(10))
    sensitivity = Column(String(10))
    
    # Timestamps
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    mission = relationship("Mission")
    detection = relationship("Detection")
    
    def to_dict(self):
        """Convert EnvironmentAnalysis object to dictionary for API response"""
        return {
            'id': self.id,
            'mission_id': self.mission_id,
            'detection_id': self.detection_id,
            'scene_summary': self.scene_summary,
            'ecological_assessment': self.ecological_assessment,
            'confidence': self.confidence,
            'primary_objects': self.primary_objects,
            'environment': self.environment,
            'notable_features': self.notable_features,
            'ecosystem_health_score': self.ecosystem_health_score,
            'ecosystem_threats': self.ecosystem_threats,
            'ecosystem_positive_indicators': self.ecosystem_positive_indicators,
            'human_impact_presence': self.human_impact_presence,
            'human_impact_types': self.human_impact_types,
            'human_impact_severity': self.human_impact_severity,
            'source_file': self.source_file,
            'storage_source': self.storage_source,
            'storage_file_path': self.storage_file_path,
            'frame_number': self.frame_number,
            'analysis_mode': self.analysis_mode,
            'sensitivity': self.sensitivity,
            'timestamp': self.timestamp.isoformat() if self.timestamp else None,
            'created_at': self.created_at.isoformat(),
            'updated_at': self.updated_at.isoformat()
        }


class EnvironmentComparison(Base):
    __tablename__ = "environment_comparisons"
    
    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    mission_id = Column(String(36), ForeignKey("missions.id"), index=True)
    
    # References to analyses being compared
    analysis1_id = Column(String(36), ForeignKey("environment_analyses.id"), nullable=False, index=True)
    analysis2_id = Column(String(36), ForeignKey("environment_analyses.id"), nullable=False, index=True)
    
    # Comparison Labels
    label1 = Column(String(100), default='Before')
    label2 = Column(String(100), default='After')
    
    # Comparison Results (JSON)
    changes = Column(JSON)
    summary = Column(Text)
    overall_change_score = Column(Float)
    change_categories = Column(JSON)
    
    # Metadata
    source_file1 = Column(String(255))
    source_file2 = Column(String(255))
    
    # Timestamps
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    mission = relationship("Mission")
    
    def to_dict(self):
        return {
            "id": self.id,
            "mission_id": self.mission_id,
            "analysis1_id": self.analysis1_id,
            "analysis2_id": self.analysis2_id,
            "label1": self.label1,
            "label2": self.label2,
            "changes": self.changes,
            "summary": self.summary,
            "overall_change_score": self.overall_change_score,
            "change_categories": self.change_categories,
            "source_file1": self.source_file1,
            "source_file2": self.source_file2,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }


# =============================================================================
# ORGANIZATION MODELS
# =============================================================================

class Organization(Base):
    __tablename__ = "organizations"
    
    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    name = Column(String(255), nullable=False, index=True)
    slug = Column(String(255), unique=True, nullable=False, index=True)
    description = Column(Text)
    tier = Column(String(50), default="free", index=True)
    monthly_image_limit = Column(Integer, default=1000)
    monthly_video_minutes_limit = Column(Integer, default=60)
    max_users = Column(Integer, default=5)
    max_storage_gb = Column(Integer, default=10)
    features = Column(JSON, default=lambda: [])
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    members = relationship("OrganizationMember", back_populates="organization")
    api_keys = relationship("APIKey", back_populates="organization")
    usage_records = relationship("UsageRecord", back_populates="organization")
    
    def to_dict(self):
        return {
            "id": self.id,
            "name": self.name,
            "slug": self.slug,
            "description": self.description,
            "tier": self.tier,
            "monthly_image_limit": self.monthly_image_limit,
            "monthly_video_minutes_limit": self.monthly_video_minutes_limit,
            "max_users": self.max_users,
            "max_storage_gb": self.max_storage_gb,
            "features": self.features,
            "is_active": self.is_active,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat()
        }


class OrganizationMember(Base):
    __tablename__ = "organization_members"
    
    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    organization_id = Column(String(36), ForeignKey("organizations.id"), nullable=False, index=True)
    user_id = Column(String(36), ForeignKey("users.id"), nullable=False, index=True)
    role = Column(String(50), default="member")  # owner, admin, member
    status = Column(String(50), default="active")  # active, invited, suspended
    joined_at = Column(DateTime, default=datetime.utcnow)
    invited_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    organization = relationship("Organization", back_populates="members")
    user = relationship("User")


class APIKey(Base):
    __tablename__ = "api_keys"
    
    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    organization_id = Column(String(36), ForeignKey("organizations.id"), nullable=False, index=True)
    created_by = Column(String(36), ForeignKey("users.id"), nullable=False, index=True)
    name = Column(String(255), nullable=False)
    key_prefix = Column(String(16), nullable=False, unique=True, index=True)
    key_hash = Column(String(255), nullable=False)
    scopes = Column(JSON, default=lambda: ["read"])
    rate_limit_per_minute = Column(Integer, default=60)
    expires_at = Column(DateTime, nullable=True)
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    organization = relationship("Organization", back_populates="api_keys")
    creator = relationship("User")
    
    @classmethod
    def generate_key(cls):
        """Generate a secure API key with prefix and hash"""
        import secrets
        import hashlib
        
        full_key = secrets.token_urlsafe(32)
        key_prefix = full_key[:16]
        key_hash = hashlib.sha256(full_key.encode()).hexdigest()
        
        return full_key, key_prefix, key_hash
    
    def to_dict(self):
        return {
            "id": self.id,
            "organization_id": self.organization_id,
            "created_by": self.created_by,
            "name": self.name,
            "key_prefix": self.key_prefix,
            "scopes": self.scopes,
            "rate_limit_per_minute": self.rate_limit_per_minute,
            "expires_at": self.expires_at.isoformat() if self.expires_at else None,
            "is_active": self.is_active,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat()
        }


class UsageRecord(Base):
    __tablename__ = "usage_records"
    
    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    organization_id = Column(String(36), ForeignKey("organizations.id"), nullable=False, index=True)
    user_id = Column(String(36), ForeignKey("users.id"), nullable=False, index=True)
    api_key_id = Column(String(36), ForeignKey("api_keys.id"), nullable=True, index=True)
    endpoint = Column(String(255), nullable=False, index=True)
    method = Column(String(10), nullable=False)
    status_code = Column(Integer, nullable=False)
    request_size = Column(Integer, nullable=True)
    response_size = Column(Integer, nullable=True)
    processing_time = Column(Float, nullable=True)
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)
    user_agent = Column(String(500), nullable=True)
    ip_address = Column(String(45), nullable=True)
    
    # Relationships
    organization = relationship("Organization", back_populates="usage_records")
    user = relationship("User")
    api_key = relationship("APIKey")


# Tier limits configuration
TIER_LIMITS = {
    "free": {
        "monthly_image_limit": 1000,
        "monthly_video_minutes_limit": 60,
        "max_users": 5,
        "max_storage_gb": 10,
        "max_api_keys": 1,
        "features": ["basic_analysis", "image_upload", "batch_processing"],
        "rate_limit_per_minute": 60
    },
    "pro": {
        "monthly_image_limit": 10000,
        "monthly_video_minutes_limit": 600,
        "max_users": 20,
        "max_storage_gb": 100,
        "max_api_keys": 5,
        "features": ["advanced_analysis", "image_upload", "batch_processing", "video_processing"],
        "rate_limit_per_minute": 300
    },
    "enterprise": {
        "monthly_image_limit": 100000,
        "monthly_video_minutes_limit": 6000,
        "max_users": 100,
        "max_storage_gb": 1000,
        "max_api_keys": 20,
        "features": ["advanced_analysis", "image_upload", "batch_processing", "video_processing", "custom_models"],
        "rate_limit_per_minute": 1000
    }
}
