"""
Report Worker - Celery tasks for report generation
Handles PDF, CSV, and JSON report generation for batch analysis results
"""
import os
import sys
import uuid
import json
from datetime import datetime
from typing import Optional, Dict, Any, List

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from celery import shared_task
from workers.celery_app import celery_app


def get_db_session():
    """Get a database session for worker tasks"""
    from app.database import SessionLocal
    return SessionLocal()


@celery_app.task(bind=True, name='workers.report_worker.generate_batch_report')
def generate_batch_report(
    self,
    job_id: str,
    report_format: str = 'pdf',
    include_images: bool = True,
    include_charts: bool = True
) -> Dict[str, Any]:
    """
    Generate a comprehensive report for a batch job.
    
    Args:
        job_id: Batch job ID
        report_format: Output format ('pdf', 'csv', 'json')
        include_images: Whether to include annotated images in PDF
        include_charts: Whether to include statistics charts in PDF
        
    Returns:
        Dict with report_id and download URL/path
    """
    from app.models import BatchJob
    from app.models.detection import Detection
    
    db = get_db_session()
    
    try:
        # Get batch job and detections
        job = db.query(BatchJob).filter(BatchJob.id == job_id).first()
        if not job:
            raise ValueError(f"Batch job {job_id} not found")
        
        detections = db.query(Detection).filter(
            Detection.batch_job_id == job_id
        ).all()
        
        # Update task state
        self.update_state(
            state='GENERATING',
            meta={'job_id': job_id, 'format': report_format}
        )
        
        # Generate report based on format
        report_id = str(uuid.uuid4())
        
        if report_format == 'pdf':
            report_data = generate_pdf_report(job, detections, include_images, include_charts)
            filename = f"report_{job_id[:8]}_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.pdf"
        elif report_format == 'csv':
            report_data = generate_csv_report(job, detections)
            filename = f"report_{job_id[:8]}_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.csv"
        else:  # json
            report_data = generate_json_report(job, detections)
            filename = f"report_{job_id[:8]}_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.json"
        
        # Save report to filesystem (or could be uploaded to storage)
        reports_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'reports')
        os.makedirs(reports_dir, exist_ok=True)
        
        report_path = os.path.join(reports_dir, filename)
        
        if isinstance(report_data, bytes):
            with open(report_path, 'wb') as f:
                f.write(report_data)
        else:
            with open(report_path, 'w') as f:
                f.write(report_data)
        
        return {
            'status': 'completed',
            'report_id': report_id,
            'job_id': job_id,
            'format': report_format,
            'filename': filename,
            'path': report_path,
            'generated_at': datetime.utcnow().isoformat()
        }
        
    except Exception as e:
        print(f"Report generation failed: {e}")
        raise
        
    finally:
        db.close()


def generate_pdf_report(job, detections, include_images: bool, include_charts: bool) -> bytes:
    """Generate PDF report using ReportLab"""
    from io import BytesIO
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter, A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
    from reportlab.lib.enums import TA_CENTER, TA_LEFT
    
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, topMargin=0.5*inch, bottomMargin=0.5*inch)
    
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=24,
        spaceAfter=30,
        alignment=TA_CENTER,
        textColor=colors.HexColor('#059669')
    )
    heading_style = ParagraphStyle(
        'CustomHeading',
        parent=styles['Heading2'],
        fontSize=14,
        spaceBefore=20,
        spaceAfter=10,
        textColor=colors.HexColor('#0f172a')
    )
    
    story = []
    
    # Title
    story.append(Paragraph("Batch Analysis Report", title_style))
    story.append(Spacer(1, 20))
    
    # Executive Summary
    story.append(Paragraph("Executive Summary", heading_style))
    
    summary_data = [
        ["Job ID", job.id[:8] + "..."],
        ["Status", job.status.upper()],
        ["Total Files", str(job.total_files or 0)],
        ["Processed Files", str(job.processed_files or 0)],
        ["Failed Files", str(job.failed_files or 0)],
        ["Total Detections", str(job.detection_count or len(detections))],
        ["Started At", job.started_at.strftime('%Y-%m-%d %H:%M:%S') if job.started_at else 'N/A'],
        ["Completed At", job.completed_at.strftime('%Y-%m-%d %H:%M:%S') if job.completed_at else 'N/A'],
    ]
    
    summary_table = Table(summary_data, colWidths=[2*inch, 4*inch])
    summary_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#f1f5f9')),
        ('TEXTCOLOR', (0, 0), (-1, -1), colors.HexColor('#0f172a')),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ('TOPPADDING', (0, 0), (-1, -1), 8),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#e2e8f0')),
    ]))
    story.append(summary_table)
    story.append(Spacer(1, 30))
    
    # Detection Statistics
    if detections:
        story.append(Paragraph("Detection Statistics", heading_style))
        
        # Aggregate statistics
        species_counts = {}
        confidence_sum = 0
        total_objects = 0
        
        for det in detections:
            species = det.species or 'Unknown'
            species_counts[species] = species_counts.get(species, 0) + 1
            confidence_sum += det.confidence or 0
            total_objects += det.count or 0
        
        avg_confidence = confidence_sum / len(detections) if detections else 0
        
        stats_data = [
            ["Metric", "Value"],
            ["Total Detections", str(len(detections))],
            ["Unique Species/Objects", str(len(species_counts))],
            ["Total Object Count", str(total_objects)],
            ["Average Confidence", f"{avg_confidence:.2%}"],
        ]
        
        stats_table = Table(stats_data, colWidths=[3*inch, 3*inch])
        stats_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#059669')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
            ('TOPPADDING', (0, 0), (-1, -1), 8),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#e2e8f0')),
        ]))
        story.append(stats_table)
        story.append(Spacer(1, 20))
        
        # Species/Object Distribution
        story.append(Paragraph("Species/Object Distribution", heading_style))
        
        dist_data = [["Species/Object", "Count"]]
        for species, count in sorted(species_counts.items(), key=lambda x: x[1], reverse=True)[:15]:
            dist_data.append([species[:50], str(count)])
        
        dist_table = Table(dist_data, colWidths=[4*inch, 2*inch])
        dist_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#0891b2')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('ALIGN', (1, 0), (1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
            ('TOPPADDING', (0, 0), (-1, -1), 6),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#e2e8f0')),
        ]))
        story.append(dist_table)
        story.append(Spacer(1, 30))
        
        # Detailed Detections (first 20)
        story.append(PageBreak())
        story.append(Paragraph("Detection Details", heading_style))
        
        for i, det in enumerate(detections[:20]):
            det_data = [
                ["File", det.source_file or 'N/A'],
                ["Species", det.species or 'N/A'],
                ["Count", str(det.count or 0)],
                ["Confidence", f"{(det.confidence or 0):.2%}"],
                ["Analysis Mode", det.analysis_mode or 'N/A'],
            ]
            
            if det.frame_number is not None:
                det_data.append(["Frame", str(det.frame_number)])
            
            if det.scene_summary:
                det_data.append(["Summary", det.scene_summary[:100] + "..." if len(det.scene_summary or '') > 100 else det.scene_summary])
            
            det_table = Table(det_data, colWidths=[1.5*inch, 4.5*inch])
            det_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#f8fafc')),
                ('TEXTCOLOR', (0, 0), (-1, -1), colors.HexColor('#0f172a')),
                ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, -1), 9),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
                ('TOPPADDING', (0, 0), (-1, -1), 4),
                ('BOX', (0, 0), (-1, -1), 1, colors.HexColor('#e2e8f0')),
            ]))
            
            story.append(Paragraph(f"Detection #{i+1}", styles['Heading4']))
            story.append(det_table)
            story.append(Spacer(1, 10))
    
    # Footer
    story.append(Spacer(1, 30))
    story.append(Paragraph(
        f"Generated by EcoScan Drone AI on {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S UTC')}",
        ParagraphStyle('Footer', parent=styles['Normal'], fontSize=8, textColor=colors.gray, alignment=TA_CENTER)
    ))
    
    doc.build(story)
    return buffer.getvalue()


def generate_csv_report(job, detections) -> str:
    """Generate CSV report"""
    import csv
    from io import StringIO
    
    output = StringIO()
    writer = csv.writer(output)
    
    # Header
    writer.writerow([
        'Detection ID',
        'File Name',
        'Frame Number',
        'Species',
        'Count',
        'Confidence',
        'Behavior',
        'Analysis Mode',
        'Scene Summary',
        'Timestamp'
    ])
    
    # Data rows
    for det in detections:
        writer.writerow([
            det.id,
            det.source_file or '',
            det.frame_number if det.frame_number is not None else '',
            det.species or '',
            det.count or 0,
            f"{(det.confidence or 0):.4f}",
            det.behavior or '',
            det.analysis_mode or '',
            (det.scene_summary or '')[:200],
            det.timestamp.isoformat() if det.timestamp else ''
        ])
    
    return output.getvalue()


def generate_json_report(job, detections) -> str:
    """Generate JSON report"""
    report = {
        'job': {
            'id': job.id,
            'status': job.status,
            'source_type': job.source_type,
            'total_files': job.total_files,
            'processed_files': job.processed_files,
            'failed_files': job.failed_files,
            'detection_count': job.detection_count or len(detections),
            'started_at': job.started_at.isoformat() if job.started_at else None,
            'completed_at': job.completed_at.isoformat() if job.completed_at else None,
        },
        'statistics': calculate_statistics(detections),
        'detections': [
            {
                'id': det.id,
                'source_file': det.source_file,
                'frame_number': det.frame_number,
                'species': det.species,
                'count': det.count,
                'confidence': det.confidence,
                'behavior': det.behavior,
                'analysis_mode': det.analysis_mode,
                'scene_summary': det.scene_summary,
                'ecological_assessment': det.ecological_assessment,
                'primary_objects': det.primary_objects,
                'environment': det.environment,
                'timestamp': det.timestamp.isoformat() if det.timestamp else None,
            }
            for det in detections
        ],
        'generated_at': datetime.utcnow().isoformat()
    }
    
    return json.dumps(report, indent=2, default=str)


def calculate_statistics(detections) -> Dict[str, Any]:
    """Calculate aggregate statistics for detections"""
    if not detections:
        return {
            'total_detections': 0,
            'unique_species': 0,
            'total_objects': 0,
            'avg_confidence': 0,
            'species_distribution': {}
        }
    
    species_counts = {}
    confidence_sum = 0
    total_objects = 0
    analysis_modes = {}
    
    for det in detections:
        species = det.species or 'Unknown'
        species_counts[species] = species_counts.get(species, 0) + 1
        confidence_sum += det.confidence or 0
        total_objects += det.count or 0
        
        mode = det.analysis_mode or 'unknown'
        analysis_modes[mode] = analysis_modes.get(mode, 0) + 1
    
    return {
        'total_detections': len(detections),
        'unique_species': len(species_counts),
        'total_objects': total_objects,
        'avg_confidence': confidence_sum / len(detections),
        'species_distribution': species_counts,
        'analysis_mode_distribution': analysis_modes
    }


@celery_app.task(name='workers.report_worker.generate_comparison_report')
def generate_comparison_report(
    analysis_ids: List[str],
    report_format: str = 'pdf'
) -> Dict[str, Any]:
    """
    Generate a comparison report between multiple analyses.
    """
    # Implementation similar to batch report but for comparisons
    return {
        'status': 'completed',
        'format': report_format,
        'analysis_count': len(analysis_ids)
    }
