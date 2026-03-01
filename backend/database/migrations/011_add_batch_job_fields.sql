-- Add missing fields to batch_jobs table
ALTER TABLE batch_jobs
ADD COLUMN mission_id VARCHAR(36),
ADD COLUMN storage_config_id VARCHAR(36),
ADD COLUMN source_type VARCHAR(50),
ADD COLUMN storage_path TEXT,
ADD COLUMN config_extensions VARCHAR(255),
ADD COLUMN total_files INT DEFAULT 0,
ADD COLUMN image_count INT DEFAULT 0,
ADD COLUMN video_count INT DEFAULT 0,
ADD COLUMN failed_files INT DEFAULT 0,
ADD COLUMN analysis_options TEXT,
ADD COLUMN started_at DATETIME,
ADD COLUMN created_by VARCHAR(36);

-- Add foreign key constraints
ALTER TABLE batch_jobs
ADD CONSTRAINT fk_batch_jobs_mission_id FOREIGN KEY (mission_id) REFERENCES missions(id),
ADD CONSTRAINT fk_batch_jobs_storage_config_id FOREIGN KEY (storage_config_id) REFERENCES storage_configs(id);

-- Add batch_job_id to detections table
ALTER TABLE detections
ADD COLUMN batch_job_id VARCHAR(36),
ADD CONSTRAINT fk_detections_batch_job_id FOREIGN KEY (batch_job_id) REFERENCES batch_jobs(id);

-- Update status enum to include queued and cancelled
ALTER TABLE batch_jobs
MODIFY COLUMN status ENUM('pending', 'processing', 'completed', 'failed', 'queued', 'cancelled') DEFAULT 'pending';
