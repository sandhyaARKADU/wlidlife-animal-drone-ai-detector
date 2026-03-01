-- MySQL Create Tables Script for EcoScan Drone AI
-- This script creates all the necessary tables for the application

-- Users table
CREATE TABLE IF NOT EXISTS users (
    id VARCHAR(36) NOT NULL,
    email VARCHAR(255) NOT NULL,
    password_hash VARCHAR(255) NOT NULL,
    name VARCHAR(100),
    role VARCHAR(7),
    is_active BOOLEAN,
    created_at DATETIME,
    updated_at DATETIME,
    PRIMARY KEY (id),
    UNIQUE KEY ix_users_email (email),
    KEY ix_users_role (role)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- Missions table
CREATE TABLE IF NOT EXISTS missions (
    id VARCHAR(36) NOT NULL,
    user_id VARCHAR(36),
    name VARCHAR(255) NOT NULL,
    description TEXT,
    status VARCHAR(10),
    source_type VARCHAR(6) NOT NULL,
    source_path VARCHAR(500),
    total_frames INTEGER,
    processed_frames INTEGER,
    error_message TEXT,
    created_at DATETIME,
    updated_at DATETIME,
    completed_at DATETIME,
    PRIMARY KEY (id),
    KEY ix_missions_status (status),
    KEY ix_missions_created_at (created_at),
    KEY ix_missions_user_id (user_id),
    CONSTRAINT fk_missions_user_id FOREIGN KEY (user_id) REFERENCES users (id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- Detections table
CREATE TABLE IF NOT EXISTS detections (
    id VARCHAR(36) NOT NULL,
    mission_id VARCHAR(36) NOT NULL,
    batch_job_id VARCHAR(36),
    species VARCHAR(100) NOT NULL,
    count INTEGER,
    confidence FLOAT NOT NULL,
    behavior VARCHAR(100),
    description TEXT,
    scene_summary TEXT,
    ecological_assessment TEXT,
    primary_objects JSON,
    environment JSON,
    notable_features JSON,
    analysis_mode VARCHAR(20),
    decision_method VARCHAR(20),
    image_complexity FLOAT,
    timestamp DATETIME,
    frame_number INTEGER,
    thumbnail_path VARCHAR(500),
    source_file VARCHAR(255),
    created_at DATETIME,
    PRIMARY KEY (id),
    KEY ix_detections_timestamp (timestamp),
    KEY ix_detections_species (species),
    KEY ix_detections_mission_id (mission_id),
    KEY ix_detections_analysis_mode (analysis_mode),
    KEY ix_detections_confidence (confidence),
    KEY ix_detections_batch_job (batch_job_id),
    CONSTRAINT fk_detections_mission_id FOREIGN KEY (mission_id) REFERENCES missions (id),
    CONSTRAINT fk_detections_batch_job FOREIGN KEY (batch_job_id) REFERENCES batch_jobs (id) ON DELETE SET NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- Locations table
CREATE TABLE IF NOT EXISTS locations (
    id VARCHAR(36) NOT NULL,
    detection_id VARCHAR(36) NOT NULL,
    latitude FLOAT NOT NULL,
    longitude FLOAT NOT NULL,
    altitude FLOAT,
    accuracy FLOAT,
    heading FLOAT,
    address VARCHAR(500),
    region VARCHAR(100),
    country VARCHAR(100),
    created_at DATETIME,
    PRIMARY KEY (id),
    UNIQUE KEY ix_locations_detection_id (detection_id),
    CONSTRAINT fk_locations_detection_id FOREIGN KEY (detection_id) REFERENCES detections (id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- Bounding boxes table
CREATE TABLE IF NOT EXISTS bounding_boxes (
    id VARCHAR(36) NOT NULL,
    detection_id VARCHAR(36) NOT NULL,
    xmin FLOAT NOT NULL,
    ymin FLOAT NOT NULL,
    xmax FLOAT NOT NULL,
    ymax FLOAT NOT NULL,
    label VARCHAR(100),
    confidence FLOAT,
    category VARCHAR(50),
    PRIMARY KEY (id),
    KEY ix_bounding_boxes_category (category),
    KEY ix_bounding_boxes_detection_id (detection_id),
    CONSTRAINT fk_bounding_boxes_detection_id FOREIGN KEY (detection_id) REFERENCES detections (id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- Storage configs table
CREATE TABLE IF NOT EXISTS storage_configs (
    id VARCHAR(36) NOT NULL,
    user_id VARCHAR(36) NOT NULL,
    provider VARCHAR(6) NOT NULL,
    name VARCHAR(100) NOT NULL,
    config_encrypted TEXT NOT NULL,
    is_active BOOLEAN,
    last_synced DATETIME,
    created_at DATETIME,
    updated_at DATETIME,
    PRIMARY KEY (id),
    KEY ix_storage_configs_provider (provider),
    KEY ix_storage_configs_user_id (user_id),
    CONSTRAINT fk_storage_configs_user_id FOREIGN KEY (user_id) REFERENCES users (id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- Media assets table
CREATE TABLE IF NOT EXISTS media_assets (
    id VARCHAR(36) NOT NULL,
    mission_id VARCHAR(36) NOT NULL,
    filename VARCHAR(255) NOT NULL,
    original_filename VARCHAR(255),
    file_type VARCHAR(5) NOT NULL,
    mime_type VARCHAR(100),
    file_size INTEGER,
    storage_path VARCHAR(500) NOT NULL,
    thumbnail_path VARCHAR(500),
    storage_provider VARCHAR(6),
    status VARCHAR(10),
    created_at DATETIME,
    PRIMARY KEY (id),
    KEY ix_media_assets_status (status),
    KEY ix_media_assets_mission_id (mission_id),
    KEY ix_media_assets_file_type (file_type),
    CONSTRAINT fk_media_assets_mission_id FOREIGN KEY (mission_id) REFERENCES missions (id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- Areas table
CREATE TABLE IF NOT EXISTS areas (
    id VARCHAR(36) NOT NULL,
    name VARCHAR(255) NOT NULL,
    description TEXT,
    area_type VARCHAR(50),
    center_latitude FLOAT,
    center_longitude FLOAT,
    boundary_coordinates JSON,
    total_area_sqm FLOAT,
    created_at DATETIME,
    updated_at DATETIME,
    PRIMARY KEY (id),
    KEY ix_areas_area_type (area_type)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- Mangrove detections table
CREATE TABLE IF NOT EXISTS mangrove_detections (
    id VARCHAR(36) NOT NULL,
    mission_id VARCHAR(36) NOT NULL,
    area_id VARCHAR(36),
    tree_count INTEGER,
    canopy_density FLOAT,
    health_status VARCHAR(50),
    health_score FLOAT,
    confidence FLOAT NOT NULL,
    diseases_detected JSON,
    disease_severity VARCHAR(20),
    leaf_color_distribution JSON,
    defoliation_percentage FLOAT,
    water_level VARCHAR(50),
    human_impact JSON,
    storm_damage JSON,
    description TEXT,
    source_file VARCHAR(255),
    analysis_mode VARCHAR(20),
    timestamp DATETIME,
    created_at DATETIME,
    PRIMARY KEY (id),
    KEY ix_mangrove_detections_health_status (health_status),
    KEY ix_mangrove_detections_analysis_mode (analysis_mode),
    KEY ix_mangrove_detections_confidence (confidence),
    KEY ix_mangrove_detections_area_id (area_id),
    KEY ix_mangrove_detections_mission_id (mission_id),
    KEY ix_mangrove_detections_timestamp (timestamp),
    CONSTRAINT fk_mangrove_detections_mission_id FOREIGN KEY (mission_id) REFERENCES missions (id),
    CONSTRAINT fk_mangrove_detections_area_id FOREIGN KEY (area_id) REFERENCES areas (id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- Mangrove bounding boxes table
CREATE TABLE IF NOT EXISTS mangrove_bounding_boxes (
    id VARCHAR(36) NOT NULL,
    mangrove_detection_id VARCHAR(36) NOT NULL,
    xmin FLOAT NOT NULL,
    ymin FLOAT NOT NULL,
    xmax FLOAT NOT NULL,
    ymax FLOAT NOT NULL,
    label VARCHAR(100),
    confidence FLOAT,
    category VARCHAR(50),
    PRIMARY KEY (id),
    KEY ix_mangrove_bounding_boxes_mangrove_detection_id (mangrove_detection_id),
    KEY ix_mangrove_bounding_boxes_category (category),
    CONSTRAINT fk_mangrove_bounding_boxes_mangrove_detection_id FOREIGN KEY (mangrove_detection_id) REFERENCES mangrove_detections (id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- Batch jobs table
CREATE TABLE IF NOT EXISTS batch_jobs (
    id VARCHAR(36) NOT NULL,
    created_by VARCHAR(36),
    mission_id VARCHAR(36),
    storage_config_id VARCHAR(36),
    name VARCHAR(255) NOT NULL,
    description TEXT,
    status VARCHAR(15) DEFAULT 'pending',
    job_type VARCHAR(50) NOT NULL,
    source_type VARCHAR(50),
    storage_path TEXT,
    config_extensions VARCHAR(255),
    total_files INTEGER DEFAULT 0,
    image_count INTEGER DEFAULT 0,
    video_count INTEGER DEFAULT 0,
    total_items INTEGER DEFAULT 0,
    processed_items INTEGER DEFAULT 0,
    failed_files INTEGER DEFAULT 0,
    error_count INTEGER DEFAULT 0,
    error_message TEXT,
    analysis_options TEXT,
    started_at DATETIME,
    completed_at DATETIME,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    updated_at DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    celery_task_id VARCHAR(100),
    PRIMARY KEY (id),
    KEY ix_batch_jobs_created_at (created_at),
    KEY ix_batch_jobs_status (status),
    KEY ix_batch_jobs_created_by (created_by),
    KEY ix_batch_jobs_job_type (job_type),
    KEY ix_batch_jobs_mission_id (mission_id),
    KEY ix_batch_jobs_storage_config_id (storage_config_id),
    CONSTRAINT fk_batch_jobs_created_by FOREIGN KEY (created_by) REFERENCES users (id) ON DELETE SET NULL,
    CONSTRAINT fk_batch_jobs_mission_id FOREIGN KEY (mission_id) REFERENCES missions (id) ON DELETE SET NULL,
    CONSTRAINT fk_batch_jobs_storage_config_id FOREIGN KEY (storage_config_id) REFERENCES storage_configs (id) ON DELETE SET NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- Batch job files table
CREATE TABLE IF NOT EXISTS batch_job_files (
    id VARCHAR(36) NOT NULL,
    batch_job_id VARCHAR(36) NOT NULL,
    filename VARCHAR(255) NOT NULL,
    original_filename VARCHAR(255),
    file_type VARCHAR(50),
    file_size INTEGER,
    storage_path VARCHAR(500),
    status VARCHAR(20),
    error_message TEXT,
    created_at DATETIME,
    updated_at DATETIME,
    PRIMARY KEY (id),
    KEY ix_batch_job_files_batch_job_id (batch_job_id),
    KEY ix_batch_job_files_status (status),
    CONSTRAINT fk_batch_job_files_batch_job_id FOREIGN KEY (batch_job_id) REFERENCES batch_jobs (id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- Print success message
SELECT '✅ All tables created successfully!' as message;
