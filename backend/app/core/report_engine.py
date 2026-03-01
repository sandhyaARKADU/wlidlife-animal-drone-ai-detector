"""
Report Engine - Comprehensive report generation for batch analysis results
Supports PDF, CSV, and JSON export formats with statistics and visualizations
"""
import os
import json
import uuid
from datetime import datetime
from typing import Optional, Dict, Any, List
from io import BytesIO, StringIO
import csv

from sqlalchemy.orm import Session


class ReportEngine:
    """
    Generates comprehensive reports from batch job analyses.
    Supports multiple export formats with statistics and visualizations.
    """
    
    REPORTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'reports')
    
    def __init__(self):
        os.makedirs(self.REPORTS_DIR, exist_ok=True)
    
    def generate_batch_report(
        self,
        db: Session,
        job_id: str,
        report_format: str = 'pdf',
        include_images: bool = True,
        include_charts: bool = True
    ) -> Dict[str, Any]:
        """
        Generate a comprehensive report for a batch job.
        
        Args:
            db: Database session
            job_id: Batch job ID
            report_format: Output format ('pdf', 'csv', 'json')
            include_images: Whether to include annotated images in PDF
            include_charts: Whether to include statistics charts in PDF
            
        Returns:
            Dict with report metadata and file path
        """
        from app.models import BatchJob
        from app.models.detection import Detection
        
        # Get batch job and detections
        job = db.query(BatchJob).filter(BatchJob.id == job_id).first()
        if not job:
            raise ValueError(f"Batch job {job_id} not found")
        
        detections = db.query(Detection).filter(
            Detection.batch_job_id == job_id
        ).all()
        
        # Generate report based on format
        report_id = str(uuid.uuid4())
        timestamp = datetime.utcnow().strftime('%Y%m%d_%H%M%S')
        
        if report_format == 'pdf':
            report_data = self._generate_pdf(job, detections, include_images, include_charts)
            filename = f"report_{job_id[:8]}_{timestamp}.pdf"
            content_type = 'application/pdf'
        elif report_format == 'csv':
            report_data = self._generate_csv(job, detections)
            filename = f"report_{job_id[:8]}_{timestamp}.csv"
            content_type = 'text/csv'
        else:  # json
            report_data = self._generate_json(job, detections)
            filename = f"report_{job_id[:8]}_{timestamp}.json"
            content_type = 'application/json'
        
        # Save report
        report_path = os.path.join(self.REPORTS_DIR, filename)
        
        if isinstance(report_data, bytes):
            with open(report_path, 'wb') as f:
                f.write(report_data)
        else:
            with open(report_path, 'w') as f:
                f.write(report_data)
        
        return {
            'report_id': report_id,
            'job_id': job_id,
            'format': report_format,
            'filename': filename,
            'path': report_path,
            'content_type': content_type,
            'size_bytes': len(report_data) if isinstance(report_data, bytes) else len(report_data.encode()),
            'detections_count': len(detections),
            'generated_at': datetime.utcnow().isoformat()
        }
    
    def generate_report_bytes(
        self,
        db: Session,
        job_id: str,
        report_format: str = 'pdf',
        include_images: bool = True,
        include_charts: bool = True
    ) -> tuple:
        """
        Generate report and return as bytes (for direct download).
        
        Returns:
            Tuple of (bytes, content_type, filename)
        """
        from app.models import BatchJob
        from app.models.detection import Detection
        
        job = db.query(BatchJob).filter(BatchJob.id == job_id).first()
        if not job:
            raise ValueError(f"Batch job {job_id} not found")
        
        detections = db.query(Detection).filter(
            Detection.batch_job_id == job_id
        ).all()
        
        timestamp = datetime.utcnow().strftime('%Y%m%d_%H%M%S')
        
        if report_format == 'pdf':
            data = self._generate_pdf(job, detections, include_images, include_charts)
            filename = f"report_{job_id[:8]}_{timestamp}.pdf"
            content_type = 'application/pdf'
        elif report_format == 'csv':
            data = self._generate_csv(job, detections)
            if isinstance(data, str):
                data = data.encode('utf-8')
            filename = f"report_{job_id[:8]}_{timestamp}.csv"
            content_type = 'text/csv'
        else:
            data = self._generate_json(job, detections)
            if isinstance(data, str):
                data = data.encode('utf-8')
            filename = f"report_{job_id[:8]}_{timestamp}.json"
            content_type = 'application/json'
        
        return data, content_type, filename
    
    def _generate_pdf(self, job, detections, include_images: bool, include_charts: bool) -> bytes:
        """Generate PDF report using ReportLab"""
        try:
            from reportlab.lib import colors
            from reportlab.lib.pagesizes import A4
            from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
            from reportlab.lib.units import inch
            from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
            from reportlab.lib.enums import TA_CENTER, TA_LEFT
        except ImportError:
            # Fallback to JSON if reportlab not available
            return self._generate_json(job, detections).encode('utf-8')
        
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
            ["Status", (job.status or 'unknown').upper()],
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
        
        # Statistics
        if detections:
            story.append(Paragraph("Detection Statistics", heading_style))
            stats = self._calculate_statistics(detections)
            
            stats_data = [
                ["Metric", "Value"],
                ["Total Detections", str(stats['total_detections'])],
                ["Unique Species/Objects", str(stats['unique_species'])],
                ["Total Object Count", str(stats['total_objects'])],
                ["Average Confidence", f"{stats['avg_confidence']:.2%}"],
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
            
            # Species Distribution
            story.append(Paragraph("Species/Object Distribution", heading_style))
            
            dist_data = [["Species/Object", "Count"]]
            for species, count in sorted(stats['species_distribution'].items(), key=lambda x: x[1], reverse=True)[:15]:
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
            
            # Detailed Detections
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
                    summary_text = det.scene_summary[:100] + "..." if len(det.scene_summary or '') > 100 else det.scene_summary
                    det_data.append(["Summary", summary_text])
                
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
        footer_style = ParagraphStyle(
            'Footer',
            parent=styles['Normal'],
            fontSize=8,
            textColor=colors.gray,
            alignment=TA_CENTER
        )
        story.append(Paragraph(
            f"Generated by EcoScan Drone AI on {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S UTC')}",
            footer_style
        ))
        
        doc.build(story)
        return buffer.getvalue()
    
    def _generate_csv(self, job, detections) -> str:
        """Generate CSV report"""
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
            'Ecological Assessment',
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
                (det.ecological_assessment or '')[:200],
                det.timestamp.isoformat() if det.timestamp else ''
            ])
        
        return output.getvalue()
    
    def _generate_json(self, job, detections) -> str:
        """Generate JSON report"""
        stats = self._calculate_statistics(detections)
        
        report = {
            'report_metadata': {
                'generated_at': datetime.utcnow().isoformat(),
                'generator': 'EcoScan Drone AI Report Engine',
                'version': '1.0.0'
            },
            'job': {
                'id': job.id,
                'status': job.status,
                'source_type': job.source_type,
                'total_files': job.total_files,
                'processed_files': job.processed_files,
                'failed_files': job.failed_files,
                'image_count': job.image_count,
                'video_count': job.video_count,
                'detection_count': job.detection_count or len(detections),
                'started_at': job.started_at.isoformat() if job.started_at else None,
                'completed_at': job.completed_at.isoformat() if job.completed_at else None,
            },
            'statistics': stats,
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
                    'notable_features': det.notable_features,
                    'timestamp': det.timestamp.isoformat() if det.timestamp else None,
                }
                for det in detections
            ]
        }
        
        return json.dumps(report, indent=2, default=str)
    
    def _calculate_statistics(self, detections) -> Dict[str, Any]:
        """Calculate aggregate statistics for detections"""
        if not detections:
            return {
                'total_detections': 0,
                'unique_species': 0,
                'total_objects': 0,
                'avg_confidence': 0,
                'species_distribution': {},
                'analysis_mode_distribution': {}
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


# Singleton instance
_report_engine: Optional[ReportEngine] = None


def get_report_engine() -> ReportEngine:
    """Get singleton ReportEngine instance"""
    global _report_engine
    if _report_engine is None:
        _report_engine = ReportEngine()
    return _report_engine
