"""
AI Service - Enhanced Gemini Vision Integration for Universal Detection
Improved to detect ANY object in images with comprehensive analysis
"""
import base64
import io
import os
import json
import tempfile
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime

# Optional imports - these are only needed when actually processing images
_PIL_AVAILABLE = False
_CV2_AVAILABLE = False
_NUMPY_AVAILABLE = False

try:
    from PIL import Image
    _PIL_AVAILABLE = True
except ImportError:
    Image = None

try:
    import cv2
    _CV2_AVAILABLE = True
except ImportError:
    cv2 = None

try:
    import numpy as np
    _NUMPY_AVAILABLE = True
except ImportError:
    np = None


@dataclass
class DetectionResult:
    """Comprehensive scene detection result from AI analysis"""
    scene_summary: str
    primary_objects: Dict
    environment: Dict
    notable_features: List[str]
    ecological_assessment: str
    confidence: float
    bounding_boxes: List[Dict]
    frame_number: Optional[int] = None
    timestamp: Optional[datetime] = None
    
    # Extended fields for universal detection
    detected_categories: Optional[List[str]] = None
    objects_count: Optional[int] = None
    analysis_metadata: Optional[Dict] = None
    
    # Legacy fields for backward compatibility
    @property
    def species(self) -> str:
        """Get primary species for backward compatibility (max 100 chars)"""
        result = 'None'
        
        animals = self.primary_objects.get('animals', [])
        if animals and len(animals) > 0:
            result = animals[0].get('species', 'Various')
        elif self.primary_objects.get('trees', {}).get('total_count', 0) > 0:
            tree_types = self.primary_objects.get('trees', {}).get('types', [])
            if tree_types:
                result = tree_types[0].get('tree_type', 'Trees')
            else:
                result = 'Trees'
        else:
            # Check other objects
            other_objects = self.primary_objects.get('objects', [])
            if other_objects and len(other_objects) > 0:
                result = other_objects[0].get('name', 'Objects')
        
        # Truncate to fit database column (100 chars max)
        if len(result) > 100:
            result = result[:97] + '...'
        return result
    
    @property
    def count(self) -> int:
        """Get primary object count for backward compatibility"""
        animals = self.primary_objects.get('animals', [])
        if animals and len(animals) > 0:
            return animals[0].get('count', 0)
        trees = self.primary_objects.get('trees', {})
        if trees.get('total_count', 0) > 0:
            return trees.get('total_count', 0)
        # Count other objects
        other_objects = self.primary_objects.get('objects', [])
        if other_objects:
            return sum(obj.get('count', 1) for obj in other_objects)
        return self.objects_count or 0
    
    @property
    def behavior(self) -> str:
        """Get behavior for backward compatibility"""
        animals = self.primary_objects.get('animals', [])
        if animals and len(animals) > 0:
            return animals[0].get('behavior', '')
        return ''
    
    @property
    def description(self) -> str:
        """Get description for backward compatibility"""
        return self.scene_summary


@dataclass
class AnalysisOptions:
    """Options for AI analysis"""
    min_confidence: float = 0.3
    sensitivity: str = 'medium'  # low, medium, high
    extract_gps: bool = True
    frame_interval: float = 2.0  # seconds between frames for video
    detect_all_objects: bool = True  # Universal detection mode
    include_text: bool = True  # OCR for text in images
    detailed_analysis: bool = True  # More detailed descriptions
    analysis_mode: str = 'general'  # 'general', 'survey', 'cctv', 'environmental'
    enable_anomaly_detection: bool = False
    prefer_speed: bool = False
    prefer_detail: bool = False


class AIService:
    """AI service for universal object detection using Google Gemini"""
    
    def __init__(self, api_key: str = None, model: str = None):
        from google import genai
        from google.genai import types
        
        self.api_key = api_key or os.getenv('GEMINI_API_KEY')
        self.model_name = model or os.getenv('GEMINI_MODEL', 'gemini-1.5-flash')
        
        self.client = genai.Client(api_key=self.api_key)
        self.types = types
        
        # Enhanced detection schema for UNIVERSAL object detection
        self.detection_schema = {
            "type": "object",
            "properties": {
                "scene_summary": {
                    "type": "string",
                    "description": "Comprehensive summary of EVERYTHING visible in the image - all objects, scene type, context, and key observations"
                },
                "primary_objects": {
                    "type": "object",
                    "properties": {
                        "animals": {
                            "type": "array",
                            "description": "ALL animals detected - wildlife, pets, birds, insects, marine life, etc.",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "species": {"type": "string", "description": "Specific species or type (e.g., 'African Elephant', 'Monarch Butterfly', 'Golden Retriever')"},
                                    "count": {"type": "integer"},
                                    "behavior": {"type": "string", "description": "What the animal is doing"},
                                    "age_group": {"type": "string", "enum": ["juvenile", "adult", "unknown"]},
                                    "health_status": {"type": "string", "description": "Visible health indicators"}
                                }
                            }
                        },
                        "trees": {
                            "type": "object",
                            "properties": {
                                "total_count": {"type": "integer"},
                                "types": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "tree_type": {"type": "string", "description": "e.g., mangrove, palm, oak, pine, eucalyptus"},
                                            "count": {"type": "integer"},
                                            "health": {"type": "string", "enum": ["healthy", "stressed", "dying", "dead"]}
                                        }
                                    }
                                },
                                "density": {"type": "string", "enum": ["sparse", "moderate", "dense"]}
                            }
                        },
                        "plants": {
                            "type": "array",
                            "description": "Non-tree vegetation - shrubs, flowers, grass, crops, etc.",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "type": {"type": "string"},
                                    "species": {"type": "string"},
                                    "coverage_area": {"type": "string"},
                                    "health": {"type": "string"}
                                }
                            }
                        },
                        "objects": {
                            "type": "array",
                            "description": "ALL other objects - vehicles, buildings, equipment, furniture, products, etc.",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "name": {"type": "string", "description": "Object name/type"},
                                    "category": {"type": "string", "description": "Category: vehicle, building, equipment, furniture, electronics, clothing, food, sports, tools, etc."},
                                    "count": {"type": "integer"},
                                    "color": {"type": "string"},
                                    "condition": {"type": "string"},
                                    "brand": {"type": "string", "description": "Brand/make if identifiable"},
                                    "details": {"type": "string", "description": "Additional details"}
                                }
                            }
                        },
                        "people": {
                            "type": "array",
                            "description": "People detected in the image",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "count": {"type": "integer"},
                                    "activity": {"type": "string"},
                                    "attire": {"type": "string"},
                                    "age_group": {"type": "string"}
                                }
                            }
                        },
                        "text_detected": {
                            "type": "array",
                            "description": "Any text/signs/labels visible in the image",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "text": {"type": "string"},
                                    "type": {"type": "string", "description": "sign, label, logo, handwritten, printed, etc."},
                                    "language": {"type": "string"}
                                }
                            }
                        }
                    }
                },
                "environment": {
                    "type": "object",
                    "properties": {
                        "scene_type": {
                            "type": "string",
                            "description": "Type of scene: indoor, outdoor, aerial, underwater, urban, rural, forest, beach, etc."
                        },
                        "location_type": {
                            "type": "string",
                            "description": "Specific location type: office, home, street, park, store, restaurant, etc."
                        },
                        "water_bodies": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "type": {"type": "string", "description": "river, lake, ocean, pond, wetland, stream, pool, fountain"},
                                    "size": {"type": "string", "enum": ["small", "medium", "large"]},
                                    "condition": {"type": "string", "description": "Water quality/condition assessment"},
                                    "clarity": {"type": "string", "enum": ["clear", "turbid", "polluted", "unknown"]},
                                    "estimated_area": {"type": "number", "description": "Estimated area in square meters if determinable"}
                                }
                            }
                        },
                        "terrain_type": {"type": "string", "description": "Primary terrain classification"},
                        "terrain_condition": {"type": "string", "description": "Soil/ground condition (dry, wet, eroded, paved, etc.)"},
                        "vegetation_coverage": {"type": "string", "description": "Overall vegetation coverage percentage or description"},
                        "vegetation_health": {"type": "string", "enum": ["healthy", "stressed", "declining", "dead", "unknown", "n/a"]},
                        "weather_visible": {"type": "string", "description": "Visible weather conditions"},
                        "lighting": {
                            "type": "string",
                            "description": "Lighting conditions: daylight, sunset, night, artificial, mixed, etc."
                        },
                        "time_of_day": {
                            "type": "string",
                            "enum": ["morning", "afternoon", "evening", "night", "unknown"]
                        },
                        "season_indicators": {"type": "string", "description": "Seasonal indicators visible"},
                        "human_impact": {
                            "type": "object",
                            "properties": {
                                "presence": {"type": "boolean", "description": "Whether human activity is visible"},
                                "types": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "description": "Types of human impact (buildings, roads, agriculture, pollution, etc.)"
                                },
                                "severity": {"type": "string", "enum": ["none", "low", "moderate", "high"]}
                            }
                        },
                        "ecosystem_health": {
                            "type": "object",
                            "properties": {
                                "overall_score": {"type": "number", "description": "Ecosystem health score 0-100 (null if not applicable)"},
                                "threats": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "description": "Identified threats or concerns"
                                },
                                "positive_indicators": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "description": "Positive ecosystem indicators"
                                }
                            }
                        }
                    }
                },
                "notable_features": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of all notable features, landmarks, unique elements, or interesting observations"
                },
                "ecological_assessment": {
                    "type": "string",
                    "description": "Brief ecological/environmental assessment if applicable, or general scene quality assessment"
                },
                "detected_categories": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of all detected object categories (e.g., 'wildlife', 'vehicles', 'buildings', 'people', 'vegetation')"
                },
                "objects_count": {
                    "type": "integer",
                    "description": "Total count of all distinct objects detected"
                },
                "confidence": {
                    "type": "number",
                    "description": "Overall confidence score (0-1)"
                },
                "bounding_boxes": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "ymin": {"type": "number"},
                            "xmin": {"type": "number"},
                            "ymax": {"type": "number"},
                            "xmax": {"type": "number"},
                            "label": {"type": "string"},
                            "confidence": {"type": "number"},
                            "category": {"type": "string", "description": "animal, tree, plant, vehicle, building, person, object, water, text, other"}
                        },
                        "required": ["ymin", "xmin", "ymax", "xmax", "label", "confidence"]
                    }
                }
            },
            "required": ["scene_summary", "primary_objects", "environment", "confidence", "bounding_boxes", "detected_categories", "objects_count"]
        }
    
    def analyze_image(
        self, 
        image_data: bytes, 
        options: AnalysisOptions = None
    ) -> DetectionResult:
        """
        Analyze a single image for UNIVERSAL object detection.
        Detects ANY type of object, animal, plant, vehicle, building, person, text, etc.
        
        Args:
            image_data: Raw image bytes
            options: Analysis options
        
        Returns:
            DetectionResult with comprehensive detection results
        """
        options = options or AnalysisOptions()
        
        # Build prompt based on options
        prompt = self._build_universal_prompt(options)
        
        try:
            # Detect MIME type
            mime_type = "image/jpeg"
            if image_data[:4] == b'\x89PNG':
                mime_type = "image/png"
            elif image_data[:4] == b'RIFF' and image_data[8:12] == b'WEBP':
                mime_type = "image/webp"
            
            # Call Gemini API - simplified without complex schema
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=[
                    prompt,
                    self.types.Part.from_bytes(
                        data=image_data,
                        mime_type=mime_type
                    )
                ],
                config=self.types.GenerateContentConfig(
                    response_mime_type="application/json"
                )
            )
            
            # Parse response - handle potential formatting issues
            response_text = response.text.strip()
            # Remove markdown code blocks if present
            if response_text.startswith('```json'):
                response_text = response_text[7:]
            if response_text.startswith('```'):
                response_text = response_text[3:]
            if response_text.endswith('```'):
                response_text = response_text[:-3]
            response_text = response_text.strip()
            
            # Try to fix common JSON issues
            try:
                result_json = json.loads(response_text)
            except json.JSONDecodeError:
                # Try to extract valid JSON from the response
                import re
                json_match = re.search(r'\{[\s\S]*\}', response_text)
                if json_match:
                    result_json = json.loads(json_match.group())
                else:
                    # Return a minimal valid result
                    result_json = {
                        'scene_summary': response_text[:500] if response_text else 'Analysis completed',
                        'primary_objects': {},
                        'environment': {},
                        'notable_features': [],
                        'ecological_assessment': '',
                        'confidence': 0.5,
                        'bounding_boxes': [],
                        'detected_categories': [],
                        'objects_count': 0
                    }
            
            # Filter bounding boxes by confidence
            filtered_boxes = [
                box for box in result_json.get('bounding_boxes', [])
                if box.get('confidence', 0) >= options.min_confidence
            ]
            
            return DetectionResult(
                scene_summary=result_json.get('scene_summary', ''),
                primary_objects=result_json.get('primary_objects', {}),
                environment=result_json.get('environment', {}),
                notable_features=result_json.get('notable_features', []),
                ecological_assessment=result_json.get('ecological_assessment', ''),
                confidence=result_json.get('confidence', 0),
                bounding_boxes=filtered_boxes,
                detected_categories=result_json.get('detected_categories', []),
                objects_count=result_json.get('objects_count', 0),
                analysis_metadata={
                    'model': self.model_name,
                    'sensitivity': options.sensitivity,
                    'detect_all_objects': options.detect_all_objects
                },
                timestamp=datetime.utcnow()
            )
            
        except Exception as e:
            raise Exception(f"AI analysis error: {e}")
    
    def analyze_video(
        self, 
        video_data: bytes, 
        options: AnalysisOptions = None
    ) -> List[DetectionResult]:
        """
        Analyze a video for object detection.
        
        Args:
            video_data: Raw video bytes
            options: Analysis options
        
        Returns:
            List of DetectionResults, one per analyzed frame
        """
        options = options or AnalysisOptions()
        
        # Extract frames from video
        frames = self.extract_frames(video_data, options.frame_interval)
        
        results = []
        for frame_number, (frame_data, timestamp) in enumerate(frames):
            try:
                result = self.analyze_image(frame_data, options)
                result.frame_number = frame_number
                result.timestamp = timestamp
                
                # Include frames with any detections
                if result.objects_count > 0 or result.count > 0:
                    results.append(result)
                    
            except Exception as e:
                # Log error but continue processing
                print(f"Error analyzing frame {frame_number}: {e}")
                continue
        
        return results
    
    def extract_frames(
        self, 
        video_data: bytes, 
        interval_seconds: float = 2.0
    ) -> List[Tuple[bytes, datetime]]:
        """
        Extract frames from video at specified intervals.
        
        Args:
            video_data: Raw video bytes
            interval_seconds: Time between frames
        
        Returns:
            List of (frame_bytes, timestamp) tuples
        """
        frames = []
        
        # Write video to temp file for OpenCV
        with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as tmp:
            tmp.write(video_data)
            tmp_path = tmp.name
        
        try:
            cap = cv2.VideoCapture(tmp_path)
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            frame_interval = int(fps * interval_seconds)
            frame_count = 0
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                if frame_count % frame_interval == 0:
                    # Convert frame to JPEG bytes
                    _, buffer = cv2.imencode('.jpg', frame)
                    frame_bytes = buffer.tobytes()
                    
                    # Calculate timestamp
                    timestamp = datetime.utcnow()
                    
                    frames.append((frame_bytes, timestamp))
                
                frame_count += 1
            
            cap.release()
            
        finally:
            # Clean up temp file
            os.unlink(tmp_path)
        
        return frames
    
    def extract_gps_from_image(self, image_data: bytes) -> Optional[Dict]:
        """
        Extract GPS coordinates from image EXIF data.
        
        Args:
            image_data: Raw image bytes
        
        Returns:
            Dict with lat, lng, altitude or None if not available
        """
        try:
            from PIL.ExifTags import TAGS, GPSTAGS
            
            image = Image.open(io.BytesIO(image_data))
            exif = image._getexif()
            
            if not exif:
                return None
            
            gps_info = {}
            for tag_id, value in exif.items():
                tag = TAGS.get(tag_id, tag_id)
                if tag == 'GPSInfo':
                    for gps_tag_id, gps_value in value.items():
                        gps_tag = GPSTAGS.get(gps_tag_id, gps_tag_id)
                        gps_info[gps_tag] = gps_value
            
            if not gps_info:
                return None
            
            # Parse GPS coordinates
            lat = self._parse_gps_coordinate(
                gps_info.get('GPSLatitude'),
                gps_info.get('GPSLatitudeRef', 'N')
            )
            lng = self._parse_gps_coordinate(
                gps_info.get('GPSLongitude'),
                gps_info.get('GPSLongitudeRef', 'E')
            )
            
            if lat is None or lng is None:
                return None
            
            result = {'latitude': lat, 'longitude': lng}
            
            # Add altitude if available
            if 'GPSAltitude' in gps_info:
                alt = float(gps_info['GPSAltitude'])
                if gps_info.get('GPSAltitudeRef', 0) == 1:
                    alt = -alt
                result['altitude'] = alt
            
            return result
            
        except Exception:
            return None
    
    def create_thumbnail(
        self, 
        image_data: bytes, 
        max_size: Tuple[int, int] = (300, 300)
    ) -> bytes:
        """
        Create a thumbnail from image data.
        
        Args:
            image_data: Raw image bytes
            max_size: Maximum dimensions (width, height)
        
        Returns:
            Thumbnail image bytes (JPEG)
        """
        image = Image.open(io.BytesIO(image_data))
        image.thumbnail(max_size, Image.Resampling.LANCZOS)
        
        # Convert to RGB if necessary (handles RGBA, etc.)
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        buffer = io.BytesIO()
        image.save(buffer, format='JPEG', quality=85)
        return buffer.getvalue()
    
    def _build_universal_prompt(self, options: AnalysisOptions) -> str:
        """Build comprehensive prompt for universal object detection"""
        
        base_prompt = """You are an advanced AI vision system capable of detecting and analyzing ANYTHING in an image.

## YOUR TASK: COMPREHENSIVE IMAGE ANALYSIS

Analyze this image thoroughly and detect ALL visible elements:

### 1. OBJECT DETECTION (Detect EVERYTHING)
- **Animals**: Wildlife, pets, birds, fish, insects, marine life - identify species when possible
- **Plants & Vegetation**: Trees (type & count), flowers, crops, grass, shrubs
- **People**: Count, activities, clothing, age groups
- **Vehicles**: Cars, trucks, bikes, planes, boats, drones - include make/model if visible
- **Buildings & Structures**: Houses, offices, bridges, landmarks, monuments
- **Equipment & Tools**: Machinery, electronics, furniture, appliances
- **Products & Objects**: Food, clothing, sports equipment, art, toys
- **Text & Signs**: Read ALL visible text, signs, logos, labels, license plates

### 2. ENVIRONMENT ANALYSIS
- **Scene Type**: Indoor/outdoor, urban/rural, aerial/ground level
- **Location Type**: Specific environment (office, park, street, beach, forest, etc.)
- **Weather & Lighting**: Time of day, weather conditions, lighting quality
- **Terrain & Ground**: Surface type, condition, materials
- **Water Features**: Any water bodies, condition, type
- **Air Quality**: Visible indicators (smoke, haze, etc.)

### 3. COMPREHENSIVE ASSESSMENT
- **Scene Summary**: What is happening in this image? What's the main subject?
- **Notable Features**: Unique, interesting, or important elements
- **Quality Assessment**: Image quality, visibility, any issues
- **Context Clues**: What can you infer about the location, time, purpose?

### 4. BOUNDING BOXES
For EACH significant object detected:
- Provide normalized coordinates (0-1 range): xmin, ymin, xmax, ymax
- Include descriptive label and confidence score
- Categorize: animal, tree, plant, vehicle, building, person, object, water, text, other

### IMPORTANT GUIDELINES:
1. Be THOROUGH - detect and describe EVERYTHING visible
2. Be SPECIFIC - use precise names, species, brands, types when identifiable
3. Be ACCURATE - only report what you can see, indicate uncertainty when appropriate
4. Count ACCURATELY - provide exact counts or estimates with ranges
5. For text/OCR - read ALL visible text, even partial
6. Include CONTEXT - what's the story this image tells?"""

        sensitivity_modifiers = {
            'low': """

**Analysis Mode: CONSERVATIVE**
- Only report clearly visible, high-confidence findings
- Focus on major, obvious elements
- Minimum confidence threshold: 0.7
- Prioritize accuracy over completeness""",
            
            'medium': """

**Analysis Mode: BALANCED**
- Report all reasonably visible features
- Include moderately confident observations
- Minimum confidence threshold: 0.5
- Balance between accuracy and completeness""",
            
            'high': """

**Analysis Mode: COMPREHENSIVE**
- Report ALL potential features, even subtle ones
- Include low-confidence observations with appropriate scores
- Minimum confidence threshold: 0.3
- Maximize detection - better to include uncertain findings
- Look for hidden or partially visible objects
- Detect fine details and small objects"""
        }
        
        prompt = base_prompt + sensitivity_modifiers.get(options.sensitivity, sensitivity_modifiers['medium'])
        
        if options.include_text:
            prompt += """

**TEXT DETECTION ENABLED**
- Use OCR to read ALL visible text
- Include signs, labels, logos, license plates, handwritten notes
- Report text in original language and provide translation if not English"""
        
        if options.detailed_analysis:
            prompt += """

**DETAILED ANALYSIS MODE**
- Provide rich descriptions for each detected element
- Include relationships between objects
- Describe spatial arrangement and composition
- Note colors, textures, patterns, and materials"""
        
        prompt += """

Return your analysis as structured JSON following the exact schema provided. Be as comprehensive and accurate as possible."""
        
        return prompt
    
    @staticmethod
    def _parse_gps_coordinate(coord, ref) -> Optional[float]:
        """Parse GPS coordinate from EXIF format"""
        if coord is None:
            return None
        
        try:
            degrees = float(coord[0])
            minutes = float(coord[1])
            seconds = float(coord[2])
            
            decimal = degrees + (minutes / 60.0) + (seconds / 3600.0)
            
            if ref in ['S', 'W']:
                decimal = -decimal
            
            return decimal
        except (TypeError, IndexError, ValueError):
            return None
