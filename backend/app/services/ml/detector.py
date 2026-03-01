"""
Object Detector - YOLO-based universal object detection with enhanced scene analysis

Improved v5.0:
- Upgraded default model to yolo11l for higher accuracy
- Adaptive image resolution (640/1280) based on input size
- Multi-scale Test-Time Augmentation (TTA) for high sensitivity
- FP16 half-precision inference for GPU acceleration
- Smart post-processing: min box size filter, duplicate merge
- Second-pass detection at lower confidence when few objects found
- Configurable confidence thresholds by use case
- Sensitivity modes (low, medium, high)
- Support for custom trained models
"""
import io
from typing import Dict, List, Optional, Any, Tuple
from enum import Enum

from app.observability.logging import get_logger

logger = get_logger(__name__)

try:
    import numpy as np
    from PIL import Image
    _IMAGING_AVAILABLE = True
except ImportError:
    _IMAGING_AVAILABLE = False

# Minimum bounding box area (fraction of image) to filter noise
MIN_BOX_AREA_FRACTION = 0.0005  # 0.05% of image = ~200px at 640x640
# IoU threshold for merging duplicate detections of same class
DUPLICATE_IOU_THRESHOLD = 0.6


class DetectionSensitivity(Enum):
    """Detection sensitivity modes"""
    LOW = "low"           # High precision, fewer false positives
    MEDIUM = "medium"     # Balanced (recommended)
    HIGH = "high"         # High recall, may have more false positives


# Confidence thresholds by sensitivity and use case
CONFIDENCE_THRESHOLDS = {
    'general': {
        DetectionSensitivity.LOW: 0.50,
        DetectionSensitivity.MEDIUM: 0.35,
        DetectionSensitivity.HIGH: 0.20,
    },
    'wildlife': {
        DetectionSensitivity.LOW: 0.50,
        DetectionSensitivity.MEDIUM: 0.35,
        DetectionSensitivity.HIGH: 0.20,
    },
    'security': {
        DetectionSensitivity.LOW: 0.60,
        DetectionSensitivity.MEDIUM: 0.40,
        DetectionSensitivity.HIGH: 0.25,
    },
    'cctv': {
        DetectionSensitivity.LOW: 0.55,
        DetectionSensitivity.MEDIUM: 0.40,
        DetectionSensitivity.HIGH: 0.25,
    },
    'retail': {
        DetectionSensitivity.LOW: 0.50,
        DetectionSensitivity.MEDIUM: 0.35,
        DetectionSensitivity.HIGH: 0.25,
    },
    'survey': {
        DetectionSensitivity.LOW: 0.45,
        DetectionSensitivity.MEDIUM: 0.30,
        DetectionSensitivity.HIGH: 0.18,
    },
}


def get_confidence_threshold(
    use_case: str = 'general',
    sensitivity: str = 'medium'
) -> float:
    """
    Get the recommended confidence threshold.
    
    Args:
        use_case: Use case (general, wildlife, security, cctv, retail, survey)
        sensitivity: Sensitivity level (low, medium, high)
    
    Returns:
        Confidence threshold (0-1)
    """
    try:
        sens = DetectionSensitivity(sensitivity.lower())
    except ValueError:
        sens = DetectionSensitivity.MEDIUM
    
    thresholds = CONFIDENCE_THRESHOLDS.get(use_case.lower(), CONFIDENCE_THRESHOLDS['general'])
    return thresholds.get(sens, 0.35)


# COCO class names (80 classes used by YOLO)
COCO_CLASSES = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck',
    'boat', 'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench',
    'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra',
    'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
    'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove',
    'skateboard', 'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup',
    'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange',
    'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
    'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
    'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
    'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier',
    'toothbrush'
]

# Category mapping for detected objects
CATEGORY_MAP = {
    'person': 'person',
    'bicycle': 'vehicle', 'car': 'vehicle', 'motorcycle': 'vehicle', 'airplane': 'vehicle',
    'bus': 'vehicle', 'train': 'vehicle', 'truck': 'vehicle', 'boat': 'vehicle',
    'bird': 'bird', 'cat': 'animal', 'dog': 'animal', 'horse': 'animal',
    'sheep': 'animal', 'cow': 'animal', 'elephant': 'animal', 'bear': 'animal',
    'zebra': 'animal', 'giraffe': 'animal',
    'potted plant': 'plant',
    'traffic light': 'infrastructure', 'fire hydrant': 'infrastructure',
    'stop sign': 'infrastructure', 'parking meter': 'infrastructure', 'bench': 'object',
    'backpack': 'object', 'umbrella': 'object', 'handbag': 'object', 'tie': 'object',
    'suitcase': 'object', 'frisbee': 'object', 'skis': 'object', 'snowboard': 'object',
    'sports ball': 'object', 'kite': 'object', 'baseball bat': 'object',
    'baseball glove': 'object', 'skateboard': 'object', 'surfboard': 'object',
    'tennis racket': 'object', 'bottle': 'object', 'wine glass': 'object',
    'cup': 'object', 'fork': 'object', 'knife': 'object', 'spoon': 'object',
    'bowl': 'object', 'banana': 'food', 'apple': 'food', 'sandwich': 'food',
    'orange': 'food', 'broccoli': 'food', 'carrot': 'food', 'hot dog': 'food',
    'pizza': 'food', 'donut': 'food', 'cake': 'food', 'chair': 'furniture',
    'couch': 'furniture', 'bed': 'furniture', 'dining table': 'furniture',
    'toilet': 'furniture', 'tv': 'electronics', 'laptop': 'electronics',
    'mouse': 'electronics', 'remote': 'electronics', 'keyboard': 'electronics',
    'cell phone': 'electronics', 'microwave': 'appliance', 'oven': 'appliance',
    'toaster': 'appliance', 'sink': 'appliance', 'refrigerator': 'appliance',
    'book': 'object', 'clock': 'object', 'vase': 'object', 'scissors': 'object',
    'teddy bear': 'object', 'hair drier': 'object', 'toothbrush': 'object'
}

# Human-friendly display names and proper plurals for COCO classes
# Maps COCO label -> (singular display name, plural display name)
FRIENDLY_NAMES = {
    # People
    'person': ('person', 'people'),
    # Animals - use proper animal names
    'bird': ('bird', 'birds'),
    'cat': ('cat', 'cats'),
    'dog': ('dog', 'dogs'),
    'horse': ('horse', 'horses'),
    'sheep': ('sheep', 'sheep'),
    'cow': ('cow', 'cows'),
    'elephant': ('elephant', 'elephants'),
    'bear': ('bear', 'bears'),
    'zebra': ('zebra', 'zebras'),
    'giraffe': ('giraffe', 'giraffes'),
    # Vehicles
    'bicycle': ('bicycle', 'bicycles'),
    'car': ('car', 'cars'),
    'motorcycle': ('motorcycle', 'motorcycles'),
    'airplane': ('airplane', 'airplanes'),
    'bus': ('bus', 'buses'),
    'train': ('train', 'trains'),
    'truck': ('truck', 'trucks'),
    'boat': ('boat', 'boats'),
    # Plants
    'potted plant': ('plant', 'plants'),
    # Infrastructure
    'traffic light': ('traffic light', 'traffic lights'),
    'fire hydrant': ('fire hydrant', 'fire hydrants'),
    'stop sign': ('stop sign', 'stop signs'),
    'parking meter': ('parking meter', 'parking meters'),
    'bench': ('bench', 'benches'),
}


def get_friendly_name(coco_label: str, count: int = 1) -> str:
    """
    Get human-friendly display name for a COCO label.
    
    Args:
        coco_label: Raw COCO class label
        count: Number of objects (determines singular/plural)
    
    Returns:
        Human-friendly name (e.g., 'people', 'elephants', 'cars')
    """
    if coco_label in FRIENDLY_NAMES:
        singular, plural = FRIENDLY_NAMES[coco_label]
        return plural if count != 1 else singular
    # Fallback: title case with simple 's' plural
    name = coco_label.replace('_', ' ').title()
    return f"{name}s" if count != 1 else name


class ObjectDetector:
    """
    Universal object detector using YOLO11 with enhanced scene analysis.
    
    v5.0 accuracy improvements:
    - Default model upgraded from yolo11m to yolo11l (better accuracy)
    - Adaptive input resolution: 1280px for large images, 640px for small
    - Multi-scale TTA (test-time augmentation) for high-sensitivity mode
    - FP16 half-precision for faster GPU inference
    - Post-processing: duplicate merge, noise filter, second-pass detection
    """
    
    def __init__(
        self, 
        model_manager=None, 
        model_name: str = None,
        custom_model_path: str = None
    ):
        """
        Initialize object detector.
        
        Args:
            model_manager: ModelManager instance
            model_name: Specific model to use (yolo11n, yolo11s, yolo11m, yolo11l, yolo11x)
            custom_model_path: Path to a custom trained model (.pt file)
        """
        if model_manager is None:
            from app.services.ml.model_manager import ModelManager
            model_manager = ModelManager()
        self.model_manager = model_manager
        # Upgraded default: yolo11l for better accuracy (was yolo11m)
        self.model_name = model_name or 'yolo11l'
        self.custom_model_path = custom_model_path
        self._model = None
        self._scene_analyzer = None
        self._custom_classes = None  # Custom class names for trained model
    
    @property
    def scene_analyzer(self):
        """Lazy load scene analyzer"""
        if self._scene_analyzer is None:
            from app.services.ml.scene_analyzer import SceneAnalyzer
            self._scene_analyzer = SceneAnalyzer()
        return self._scene_analyzer
    
    def _ensure_model(self):
        """Lazy load model"""
        if self._model is None:
            if self.custom_model_path:
                # Load custom trained model
                try:
                    from ultralytics import YOLO
                    self._model = YOLO(self.custom_model_path)
                    # Get custom class names
                    if hasattr(self._model, 'names'):
                        self._custom_classes = self._model.names
                    logger.info("custom_model_loaded", path=self.custom_model_path)
                except Exception as e:
                    logger.warning("custom_model_load_failed", error=str(e), path=self.custom_model_path)
                    self._model = self.model_manager.get_model(self.model_name)
            else:
                self._model = self.model_manager.get_model(self.model_name)
    
    def set_custom_model(self, model_path: str, class_names: List[str] = None):
        """
        Switch to a custom trained model.
        
        Args:
            model_path: Path to custom model weights
            class_names: Optional list of class names for the model
        """
        self.custom_model_path = model_path
        self._model = None  # Reset to reload
        if class_names:
            self._custom_classes = {i: name for i, name in enumerate(class_names)}
        self._ensure_model()
    
    def detect(
        self,
        image_data: bytes,
        min_confidence: float = None,
        sensitivity: str = 'medium',
        use_case: str = 'general',
        classes: Optional[List[int]] = None,
        include_scene_analysis: bool = True,
        iou_threshold: float = 0.45
    ) -> Dict:
        """
        Detect objects in an image with enhanced scene analysis.
        
        v5.0 accuracy improvements:
        - Adaptive image resolution based on input size
        - Multi-scale TTA for high-sensitivity mode
        - FP16 half-precision on GPU
        - Second-pass at lower confidence when few objects found
        - Post-processing: duplicate merge + noise filter
        
        Args:
            image_data: Raw image bytes
            min_confidence: Minimum confidence threshold (overrides sensitivity)
            sensitivity: Detection sensitivity (low, medium, high)
            use_case: Use case for threshold selection (general, wildlife, security, etc.)
            classes: Optional list of class indices to detect
            include_scene_analysis: Whether to include scene analysis
            iou_threshold: IoU threshold for NMS (Non-Maximum Suppression)
        
        Returns:
            Detection results dictionary with bounding boxes and classifications
        """
        if not _IMAGING_AVAILABLE:
            raise ImportError("Required imaging libraries not available")
        
        self._ensure_model()
        
        # Determine confidence threshold
        if min_confidence is None:
            min_confidence = get_confidence_threshold(use_case, sensitivity)
        
        # Convert bytes to PIL Image
        image = Image.open(io.BytesIO(image_data))
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Analyze scene characteristics
        scene_analysis = {}
        if include_scene_analysis:
            try:
                scene_analysis = self.scene_analyzer.analyze_for_dict(image_data)
            except Exception as e:
                logger.warning("scene_analysis_failed", error=str(e))
                scene_analysis = {'scene_type': 'unknown'}
        
        # Adaptive image resolution based on input size
        imgsz = self._get_adaptive_resolution(image.size)
        
        # Check if GPU available for FP16
        use_half = self._should_use_half()
        
        # Enable TTA (test-time augmentation) for high sensitivity
        use_augment = (sensitivity == 'high')
        
        # Run YOLO inference with optimized settings
        results = self._model(
            image,
            conf=min_confidence,
            iou=iou_threshold,
            classes=classes,
            verbose=False,
            imgsz=imgsz,
            max_det=500,           # Increased max detections
            agnostic_nms=False,
            half=use_half,         # FP16 on GPU
            augment=use_augment,   # Multi-scale TTA
        )
        
        # Process results with post-processing
        detection_result = self._process_results(results, image.size, scene_analysis)
        
        # Second-pass: if very few objects found and not in low-sensitivity mode,
        # re-run at lower confidence to catch missed detections
        if (detection_result['objects_count'] < 2 
            and sensitivity != 'low'
            and min_confidence > 0.15):
            second_pass_conf = max(min_confidence * 0.5, 0.10)
            try:
                results2 = self._model(
                    image,
                    conf=second_pass_conf,
                    iou=iou_threshold,
                    classes=classes,
                    verbose=False,
                    imgsz=imgsz,
                    max_det=500,
                    agnostic_nms=False,
                    half=use_half,
                )
                second_result = self._process_results(results2, image.size, scene_analysis)
                
                # Only use second pass if it found significantly more
                if second_result['objects_count'] > detection_result['objects_count'] + 1:
                    logger.info(
                        "second_pass_improved_detection",
                        first_count=detection_result['objects_count'],
                        second_count=second_result['objects_count'],
                        second_conf=second_pass_conf,
                    )
                    detection_result = second_result
            except Exception as e:
                logger.debug("second_pass_failed", error=str(e))
        
        # Enhance with scene analysis if no YOLO detections
        if detection_result['objects_count'] == 0 and scene_analysis:
            detection_result = self._enhance_with_scene_analysis(detection_result, scene_analysis)
        
        return detection_result
    
    def _get_adaptive_resolution(self, image_size: Tuple[int, int]) -> int:
        """
        Choose optimal inference resolution based on input image size.
        Larger input = larger inference size = better small-object detection.
        
        Args:
            image_size: (width, height) of the input image
        
        Returns:
            Inference resolution (one of 320, 640, 1280)
        """
        width, height = image_size
        max_dim = max(width, height)
        
        if max_dim >= 2000:
            return 1280  # High-res input: use 1280 for small object detection
        elif max_dim >= 800:
            return 640   # Standard resolution
        else:
            return 320   # Small input: no need for large inference
    
    def _should_use_half(self) -> bool:
        """Check if FP16 half-precision is available (GPU only)"""
        try:
            import torch
            if torch.cuda.is_available():
                return True
            # Apple MPS doesn't reliably support half precision for all ops
            return False
        except ImportError:
            return False
    
    def _process_results(self, results, image_size: tuple, scene_analysis: Dict = None) -> Dict:
        """Process YOLO results into our format with human-friendly names and post-processing"""
        width, height = image_size
        scene_analysis = scene_analysis or {}
        
        raw_boxes = []
        
        # Extract all raw detections first
        for result in results:
            boxes = result.boxes
            for i, box in enumerate(boxes):
                xyxy = box.xyxyn[0].cpu().numpy()
                xmin, ymin, xmax, ymax = float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])
                cls_id = int(box.cls[0])
                confidence = float(box.conf[0])
                label = COCO_CLASSES[cls_id] if cls_id < len(COCO_CLASSES) else f'class_{cls_id}'
                category = CATEGORY_MAP.get(label, 'other')
                
                raw_boxes.append({
                    'xmin': xmin, 'ymin': ymin, 'xmax': xmax, 'ymax': ymax,
                    'label': label, 'confidence': confidence, 'category': category, 'cls_id': cls_id
                })
        
        # Post-processing: filter tiny noise boxes
        raw_boxes = self._filter_noise_boxes(raw_boxes)
        
        # Post-processing: merge duplicate overlapping detections of same class
        raw_boxes = self._merge_duplicate_boxes(raw_boxes)
        
        # Now categorize the cleaned detections
        bounding_boxes = []
        animals = []
        birds = []
        objects = []
        people = []
        vehicles = []
        plants = []
        object_counts = {}
        categories_detected = set()
        
        for det in raw_boxes:
            label = det['label']
            confidence = det['confidence']
            category = det['category']
            display_label = get_friendly_name(label, 1)
            
            categories_detected.add(category)
            object_counts[label] = object_counts.get(label, 0) + 1
            
            bounding_boxes.append({
                'xmin': det['xmin'], 'ymin': det['ymin'],
                'xmax': det['xmax'], 'ymax': det['ymax'],
                'label': display_label, 'confidence': confidence, 'category': category
            })
            
            # Categorize detections with clear, specific names
            if category == 'bird':
                birds.append({
                    'species': label.title(), 'count': 1,
                    'behavior': 'observed in scene', 'confidence': confidence
                })
            elif category == 'animal':
                animals.append({
                    'species': label.title(), 'count': 1,
                    'behavior': 'observed in scene', 'confidence': confidence
                })
            elif category == 'person':
                people.append({
                    'count': 1, 'activity': 'present in scene', 'confidence': confidence
                })
            elif category == 'vehicle':
                vehicles.append({
                    'name': label.title(), 'category': 'vehicle',
                    'count': 1, 'confidence': confidence
                })
            elif category == 'plant':
                plants.append({
                    'type': label, 'count': 1, 'confidence': confidence
                })
            else:
                objects.append({
                    'name': label.title(), 'category': category,
                    'count': 1, 'confidence': confidence
                })
        
        # Consolidate
        consolidated_animals = self._consolidate_detections(animals, 'species')
        consolidated_birds = self._consolidate_detections(birds, 'species')
        consolidated_people = self._consolidate_people(people)
        consolidated_vehicles = self._consolidate_detections(vehicles, 'name')
        consolidated_objects = self._consolidate_detections(objects, 'name')
        
        tree_count = object_counts.get('potted plant', 0)
        
        # Generate scene summary with natural language
        scene_summary = self._generate_scene_summary(object_counts, categories_detected, scene_analysis)
        
        # Build primary_objects with clear naming
        primary_objects = {
            'animals': consolidated_animals,
            'birds': consolidated_birds,
            'trees': {
                'total_count': tree_count,
                'types': [{'tree_type': 'tree', 'count': tree_count}] if tree_count > 0 else [],
                'density': 'sparse' if tree_count < 3 else 'moderate' if tree_count < 10 else 'dense'
            },
            'plants': plants,
            'objects': consolidated_objects,
            'people': consolidated_people,
            'vehicles': consolidated_vehicles
        }
        
        # Environment info
        scene_type = scene_analysis.get('scene_type', 'unknown')
        colors = scene_analysis.get('colors', {})
        
        environment = {
            'scene_type': scene_type,
            'detected_objects': list(object_counts.keys()),
            'object_counts': object_counts,
            'has_vegetation': colors.get('has_green', False) or colors.get('vegetation_percent', 0) > 15,
            'has_water': colors.get('water_likely', False) or colors.get('sky_percent', 0) > 20,
            'is_urban': scene_type in ['urban', 'urban_waterfront', 'mixed_landscape'],
            'is_natural': scene_type in ['forest', 'vegetation', 'coastal', 'waterfront_nature']
        }
        
        avg_confidence = sum(box['confidence'] for box in bounding_boxes) / len(bounding_boxes) if bounding_boxes else 0.5
        eco_assessment = self._generate_ecological_assessment(scene_type, colors, object_counts)
        
        # Build detected_objects from object_counts for the new format
        # (needed by the orchestrator merge and frontend)
        detected_objects = {}
        high_confidence_counts = {}
        for label, count in object_counts.items():
            category = CATEGORY_MAP.get(label, 'other')
            avg_conf = 0.0
            label_boxes = [b for b in bounding_boxes if (b.get('label') or '').lower() == get_friendly_name(label, 1).lower()]
            if label_boxes:
                avg_conf = sum(b.get('confidence', 0) for b in label_boxes) / len(label_boxes)
            friendly = get_friendly_name(label, count)

            if category in ('animal', 'bird'):
                bucket = 'animals' if category == 'animal' else 'birds'
                if bucket not in detected_objects:
                    detected_objects[bucket] = {'count': 0, 'confidence': avg_conf, 'types': []}
                detected_objects[bucket]['count'] += count
                detected_objects[bucket]['types'].append(label)
                detected_objects[bucket]['confidence'] = max(detected_objects[bucket]['confidence'], avg_conf)
            elif category == 'person':
                detected_objects['people'] = {'count': count, 'confidence': avg_conf, 'types': []}
            elif category == 'vehicle':
                if 'vehicles' not in detected_objects:
                    detected_objects['vehicles'] = {'count': 0, 'confidence': avg_conf, 'types': []}
                detected_objects['vehicles']['count'] += count
                detected_objects['vehicles']['types'].append(label)
                detected_objects['vehicles']['confidence'] = max(detected_objects['vehicles']['confidence'], avg_conf)
            else:
                detected_objects[label] = {'count': count, 'confidence': avg_conf, 'types': [friendly]}

            high_confidence_counts[friendly] = count

        return {
            'scene_summary': scene_summary,
            'primary_objects': primary_objects,
            'environment': environment,
            'notable_features': list(set(box['label'] for box in bounding_boxes)) if bounding_boxes else scene_analysis.get('notable_features', []),
            'ecological_assessment': eco_assessment,
            'confidence': avg_confidence,
            'bounding_boxes': bounding_boxes,
            'detected_categories': list(categories_detected),
            'objects_count': len(bounding_boxes),
            'scene_analysis': scene_analysis,
            'detected_objects': detected_objects,
            'high_confidence_counts': high_confidence_counts,
        }
    
    def _enhance_with_scene_analysis(self, result: Dict, scene_analysis: Dict) -> Dict:
        """Enhance detection result when no YOLO objects found, using clear natural names"""
        scene_type = scene_analysis.get('scene_type', 'unknown')
        colors = scene_analysis.get('colors', {})
        
        # Use clear, natural descriptions instead of technical terms
        scene_features = []
        if colors.get('white_percent', 0) > 25:
            scene_features.append('snow or ice-covered ground')
        if colors.get('has_green') or colors.get('vegetation_percent', 0) > 15:
            veg = colors.get('vegetation_percent', 0)
            if veg > 40:
                scene_features.append('dense forest or trees')
            elif veg > 20:
                scene_features.append('trees and green vegetation')
            else:
                scene_features.append('some green vegetation')
        if colors.get('yellow_percent', 0) > 20 and colors.get('vegetation_percent', 0) < 10:
            scene_features.append('sand or desert terrain')
        if colors.get('water_likely'):
            scene_features.append('water (river, lake, or sea)')
        elif colors.get('sky_percent', 0) > 30:
            scene_features.append('open sky')
        if colors.get('is_urban_gray') or scene_type in ['urban', 'urban_waterfront']:
            scene_features.append('buildings and roads')
        if colors.get('brown_percent', 0) > 20 and colors.get('vegetation_percent', 0) > 10:
            scene_features.append('farmland or agricultural fields')
        
        # Map scene types to natural descriptions
        scene_descriptions = {
            'urban': 'an urban area with buildings and roads',
            'urban_waterfront': 'a city waterfront area near water',
            'village': 'a village with rural houses and natural surroundings',
            'industrial': 'an industrial area with factories or warehouses',
            'stadium': 'a sports stadium or playing field',
            'forest': 'a forest with dense trees',
            'vegetation': 'a green area with trees and plants',
            'mountain': 'a mountainous landscape with hills and peaks',
            'desert': 'a desert or arid landscape with sand',
            'snow': 'a snowy landscape covered in snow',
            'agricultural': 'agricultural farmland with crop fields',
            'water': 'an area with a river, lake, or sea',
            'coastal': 'a coastal area near the sea',
            'waterfront_nature': 'a natural area near water',
            'mixed_landscape': 'a mixed landscape',
            'aerial_view': 'an aerial view from above',
            'outdoor_scene': 'an outdoor scene',
            'indoor': 'an indoor environment',
        }
        scene_desc = scene_descriptions.get(scene_type, scene_type.replace('_', ' '))
        
        if scene_features:
            result['scene_summary'] = f"This appears to be {scene_desc}. Visible features include: {', '.join(scene_features)}."
        else:
            result['scene_summary'] = f"This appears to be {scene_desc}."
        
        result['notable_features'] = scene_analysis.get('notable_features', ['outdoor scene'])
        result['confidence'] = 0.6 if scene_features else 0.3
        result['environment']['scene_type'] = scene_type
        
        return result
    
    def _generate_scene_summary(
        self, object_counts: Dict, categories: set, scene_analysis: Dict
    ) -> str:
        """Generate natural language scene summary with clear, human-friendly names"""
        parts = []
        scene_type = scene_analysis.get('scene_type', 'unknown')
        
        scene_context = {
            'urban': 'An urban area with buildings, roads, and infrastructure',
            'urban_waterfront': 'A city waterfront area near water',
            'village': 'A village or rural settlement with houses',
            'industrial': 'An industrial area with factories or warehouses',
            'stadium': 'A sports stadium or playing field area',
            'forest': 'A forest area with dense trees and vegetation',
            'vegetation': 'A green area with trees, plants, and vegetation',
            'mountain': 'A mountainous landscape with hills and peaks',
            'desert': 'A desert or arid landscape with sand and rocks',
            'snow': 'A snowy landscape covered in snow and ice',
            'agricultural': 'Agricultural farmland with crop fields',
            'water': 'A scene with a river, lake, or sea',
            'coastal': 'A coastal area near the sea or ocean',
            'waterfront_nature': 'A natural area along a river, lake, or sea',
            'mixed_landscape': 'A mixed landscape with urban and natural elements',
            'aerial_view': 'An aerial view captured from above',
            'outdoor_scene': 'An outdoor scene',
            'indoor': 'An indoor environment',
        }.get(scene_type, 'A scene')
        
        if object_counts:
            # People - always say "people" (not "person(s)")
            person_count = object_counts.get('person', 0)
            if person_count > 0:
                parts.append(f"{person_count} {'person' if person_count == 1 else 'people'}")
            
            # Animals and birds - use their specific names
            for label, count in object_counts.items():
                if label == 'person':
                    continue
                category = CATEGORY_MAP.get(label)
                if category in ['animal', 'bird']:
                    friendly = get_friendly_name(label, count)
                    parts.append(f"{count} {friendly}")
            
            # Vehicles - use specific type names
            for label, count in object_counts.items():
                category = CATEGORY_MAP.get(label)
                if category == 'vehicle':
                    friendly = get_friendly_name(label, count)
                    parts.append(f"{count} {friendly}")
            
            # Plants/trees
            plant_count = object_counts.get('potted plant', 0)
            if plant_count > 0:
                parts.append(f"{plant_count} {'plant' if plant_count == 1 else 'plants'}")
        
        if parts:
            return f"{scene_context}. Detected: {', '.join(parts[:8])}."
        else:
            return f"{scene_context}."
    
    def _generate_ecological_assessment(
        self, scene_type: str, colors: Dict, object_counts: Dict
    ) -> str:
        """Generate ecological assessment with clear natural names"""
        assessments = []
        
        veg_percent = colors.get('vegetation_percent', 0)
        if veg_percent > 30:
            assessments.append(f"Dense tree and vegetation coverage ({veg_percent:.0f}%)")
        elif veg_percent > 15:
            assessments.append(f"Moderate tree and vegetation coverage ({veg_percent:.0f}%)")
        
        if colors.get('water_likely'):
            assessments.append("Water body visible (river, lake, or sea)")
        
        if scene_type in ['urban', 'urban_waterfront', 'mixed_landscape']:
            assessments.append("Urban environment with buildings and roads")
        
        # List animals by their specific names
        animal_names = []
        bird_names = []
        for label, count in object_counts.items():
            cat = CATEGORY_MAP.get(label)
            if cat == 'animal':
                friendly = get_friendly_name(label, count)
                animal_names.append(f"{count} {friendly}")
            elif cat == 'bird':
                friendly = get_friendly_name(label, count)
                bird_names.append(f"{count} {friendly}")
        
        if animal_names:
            assessments.append(f"Animals detected: {', '.join(animal_names)}")
        if bird_names:
            assessments.append(f"Birds detected: {', '.join(bird_names)}")
        
        # People
        person_count = object_counts.get('person', 0)
        if person_count > 0:
            assessments.append(f"{person_count} {'person' if person_count == 1 else 'people'} present")
        
        return ". ".join(assessments) if assessments else "ML analysis complete."
    
    @staticmethod
    def _box_area(box: Dict) -> float:
        """Calculate normalized area of a bounding box"""
        return (box['xmax'] - box['xmin']) * (box['ymax'] - box['ymin'])
    
    @staticmethod
    def _box_iou(box1: Dict, box2: Dict) -> float:
        """Calculate Intersection over Union between two boxes"""
        x1 = max(box1['xmin'], box2['xmin'])
        y1 = max(box1['ymin'], box2['ymin'])
        x2 = min(box1['xmax'], box2['xmax'])
        y2 = min(box1['ymax'], box2['ymax'])
        
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1['xmax'] - box1['xmin']) * (box1['ymax'] - box1['ymin'])
        area2 = (box2['xmax'] - box2['xmin']) * (box2['ymax'] - box2['ymin'])
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0
    
    def _filter_noise_boxes(self, boxes: List[Dict]) -> List[Dict]:
        """Remove tiny bounding boxes that are likely detection noise"""
        filtered = []
        for box in boxes:
            area = self._box_area(box)
            if area >= MIN_BOX_AREA_FRACTION:
                filtered.append(box)
            else:
                logger.debug("noise_box_filtered", label=box['label'], area=area)
        return filtered
    
    # Categories that represent the same physical object family.
    # YOLO often misclassifies between these for wild animals (e.g. lion -> cat + dog).
    _ANIMAL_CLS_IDS = frozenset({
        COCO_CLASSES.index(c) for c in ['bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
                                         'elephant', 'bear', 'zebra', 'giraffe']
        if c in COCO_CLASSES
    })

    def _merge_duplicate_boxes(self, boxes: List[Dict]) -> List[Dict]:
        """
        Merge overlapping bounding boxes.
        
        Two merge modes:
        1. Same-class: suppress lower-confidence duplicate when IoU > threshold
        2. Cross-class animal/bird: when two different COCO animal classes overlap
           heavily (IoU > 0.4), they are likely the same real animal mis-classified
           into two COCO classes (e.g. lion -> "cat" + "dog"). Keep the higher-conf box.
        """
        if len(boxes) <= 1:
            return boxes
        
        # Sort by confidence (highest first)
        sorted_boxes = sorted(boxes, key=lambda b: b['confidence'], reverse=True)
        keep = []
        suppressed = set()
        
        for i, box in enumerate(sorted_boxes):
            if i in suppressed:
                continue
            keep.append(box)
            
            for j in range(i + 1, len(sorted_boxes)):
                if j in suppressed:
                    continue
                other = sorted_boxes[j]

                iou = self._box_iou(box, other)

                # Same-class duplicate
                if box['cls_id'] == other['cls_id']:
                    if iou > DUPLICATE_IOU_THRESHOLD:
                        suppressed.add(j)
                # Cross-class: both are animals/birds and overlap significantly
                elif (box['cls_id'] in self._ANIMAL_CLS_IDS
                      and other['cls_id'] in self._ANIMAL_CLS_IDS
                      and iou > 0.4):
                    suppressed.add(j)
                    logger.debug(
                        "cross_class_animal_suppressed",
                        kept=box['label'], kept_conf=box['confidence'],
                        removed=other['label'], removed_conf=other['confidence'],
                        iou=round(iou, 3),
                    )
        
        if len(suppressed) > 0:
            logger.debug(f"duplicates_merged: removed={len(suppressed)}, kept={len(keep)}")
        
        return keep
    
    def _consolidate_detections(self, detections: List[Dict], key: str) -> List[Dict]:
        """Consolidate detections by key field"""
        consolidated = {}
        for det in detections:
            name = det.get(key, 'unknown')
            if name in consolidated:
                consolidated[name]['count'] += det.get('count', 1)
            else:
                consolidated[name] = det.copy()
        return list(consolidated.values())
    
    def _consolidate_people(self, people: List[Dict]) -> List[Dict]:
        """Consolidate people detections with natural language"""
        if not people:
            return []
        total_count = sum(p.get('count', 1) for p in people)
        avg_confidence = sum(p.get('confidence', 0) for p in people) / len(people)
        activity = f"{total_count} {'person' if total_count == 1 else 'people'} visible in the scene"
        return [{'count': total_count, 'activity': activity, 'confidence': avg_confidence}]
