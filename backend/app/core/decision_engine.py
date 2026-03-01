"""
Decision Engine v4 - Intelligently selects the best analysis method based on image characteristics

Analyzes image properties to determine whether to use:
- ML only (fast, free, good for clear COCO objects like people, animals, vehicles)
- LLM only (detailed descriptions, good for landscapes, landmarks, text, complex scenes)
- Hybrid (combines ML detection with LLM descriptions for comprehensive analysis)

v4 improvements:
- Expanded scene types: snow, desert, village, stadium, landmark, agricultural
- Richer image analysis: white/yellow color detection, warm tones, brightness extremes
- Cost-aware routing: ML is free (local), LLM costs API credits
- Scene-type-aware confidence: uses quick ML + color analysis together
- Structured logging throughout
"""
import io
from enum import Enum
from dataclasses import dataclass, field
from typing import Optional, Tuple, Dict

try:
    import numpy as np
    from PIL import Image
    import cv2
    _IMAGING_AVAILABLE = True
except ImportError:
    _IMAGING_AVAILABLE = False

from app.core.exceptions import DecisionEngineError, ImageProcessingError
from app.observability.logging import get_logger

logger = get_logger(__name__)


class AnalysisMethod(Enum):
    """Available analysis methods"""
    ML_ONLY = "ml"
    LLM_ONLY = "llm"
    HYBRID = "hybrid"


class SceneType(Enum):
    """Detected scene types - comprehensive for all environments"""
    # Natural scenes
    NATURE = "nature"
    WILDLIFE = "wildlife"
    FOREST = "forest"
    COASTAL = "coastal"
    AGRICULTURAL = "agricultural"
    MOUNTAIN = "mountain"
    WATER_BODY = "water_body"
    SNOW = "snow"
    DESERT = "desert"
    
    # Built environment
    URBAN = "urban"
    SUBURBAN = "suburban"
    VILLAGE = "village"
    INDUSTRIAL = "industrial"
    INFRASTRUCTURE = "infrastructure"
    RELIGIOUS = "religious"
    STADIUM = "stadium"
    LANDMARK = "landmark"
    
    # Special scenes
    INDOOR = "indoor"
    AERIAL = "aerial"
    UNDERWATER = "underwater"
    
    # Specialized analysis modes
    SURVEY = "survey"
    CCTV = "cctv"
    DOCUMENT = "document"
    
    # Default
    GENERAL = "general"
    UNKNOWN = "unknown"


@dataclass
class ImageAnalysisInfo:
    """Information about image characteristics for decision making"""
    size: int  # File size in bytes
    width: int
    height: int
    complexity: float  # 0-1 score based on edge density
    color_variance: float  # Color diversity score
    edge_density: float  # Edge density for complexity
    brightness: float  # Average brightness 0-255
    contrast: float  # Contrast level
    scene_type: SceneType
    estimated_objects: int  # Preliminary object count from ML
    is_grayscale: bool
    has_text_indicators: bool  # High contrast regions that might be text
    # New v4 fields from expanded scene analysis
    white_percent: float = 0.0       # Snow/ice detection
    yellow_percent: float = 0.0      # Sand/desert detection
    green_percent: float = 0.0       # Vegetation percentage
    blue_percent: float = 0.0        # Water/sky percentage
    brown_percent: float = 0.0       # Earth/soil percentage
    is_very_bright: bool = False     # Snow or overexposed
    is_very_dark: bool = False       # Night scene
    has_warm_tones: bool = False     # Sunset/desert/arid
    ml_detected_categories: list = field(default_factory=list)  # What ML found


class DecisionEngine:
    """
    Intelligent decision engine that analyzes image characteristics
    to select the optimal analysis method.
    
    v4 Strategy:
    - Uses quick YOLO scan + color/texture analysis together
    - Routes based on what ML CAN detect (COCO: people, animals, vehicles)
      vs what only LLM CAN detect (trees, buildings, landscapes, landmarks)
    - Prefers Hybrid for best quality when both ML and LLM add value
    - Falls back to LLM-only for scenes outside COCO's vocabulary
    - Uses ML-only for simple scenes to save LLM costs
    """
    
    # Thresholds for decision making
    SMALL_IMAGE_SIZE = 500_000  # 500KB
    LOW_COMPLEXITY_THRESHOLD = 0.3
    HIGH_COMPLEXITY_THRESHOLD = 0.7
    MANY_OBJECTS_THRESHOLD = 10
    
    def __init__(self):
        if not _IMAGING_AVAILABLE:
            raise DecisionEngineError(
                "Required imaging libraries not available",
                {"required": ["numpy", "PIL", "cv2"]}
            )
        self._quick_detector = None
    
    @property
    def quick_detector(self):
        """Lazy load a quick ML detector for preliminary object counting"""
        if self._quick_detector is None:
            try:
                from app.services.ml.detector import ObjectDetector
                self._quick_detector = ObjectDetector(model_name='yolo11n')  # Fastest model
            except Exception:
                self._quick_detector = None
        return self._quick_detector
    
    def analyze_image_characteristics(self, image_data: bytes) -> ImageAnalysisInfo:
        """
        Analyze image to extract characteristics for decision making.
        Now includes expanded color analysis for snow, desert, vegetation, water detection.
        """
        try:
            image = Image.open(io.BytesIO(image_data))
            width, height = image.size
            
            if image.mode != 'RGB':
                image = image.convert('RGB')
            img_array = np.array(image)
            
            # Core metrics
            complexity, edge_density = self._calculate_complexity(img_array)
            color_variance = self._calculate_color_variance(img_array)
            brightness, contrast = self._calculate_brightness_contrast(img_array)
            is_grayscale = self._check_grayscale(img_array)
            has_text = self._detect_text_indicators(img_array)
            
            # Expanded color analysis for scene classification
            color_info = self._analyze_color_distribution(img_array)
            
            # Quick ML scan for object detection
            estimated_objects, ml_categories = self._quick_object_scan(image_data)
            
            # Infer scene type using ALL signals together
            scene_type = self._infer_scene_type(
                img_array, color_variance, edge_density, color_info, brightness
            )
            
            return ImageAnalysisInfo(
                size=len(image_data),
                width=width,
                height=height,
                complexity=complexity,
                color_variance=color_variance,
                edge_density=edge_density,
                brightness=brightness,
                contrast=contrast,
                scene_type=scene_type,
                estimated_objects=estimated_objects,
                is_grayscale=is_grayscale,
                has_text_indicators=has_text,
                white_percent=color_info.get('white_percent', 0),
                yellow_percent=color_info.get('yellow_percent', 0),
                green_percent=color_info.get('green_percent', 0),
                blue_percent=color_info.get('blue_percent', 0),
                brown_percent=color_info.get('brown_percent', 0),
                is_very_bright=brightness > 200,
                is_very_dark=brightness < 50,
                has_warm_tones=color_info.get('has_warm_tones', False),
                ml_detected_categories=ml_categories,
            )
            
        except Exception as e:
            raise ImageProcessingError(f"Failed to analyze image: {str(e)}")
    
    def decide_analysis_method(
        self, 
        image_info: ImageAnalysisInfo,
        prefer_speed: bool = False,
        prefer_detail: bool = False,
        analysis_mode: str = 'general'
    ) -> AnalysisMethod:
        """
        Decide the best analysis method based on image characteristics.
        
        Cost-aware strategy:
        - ML is free (local inference), LLM costs money per API call
        - Use ML when it can handle the scene (clear COCO objects)
        - Use Hybrid for best quality (ML precision + LLM understanding)
        - Use LLM-only when ML genuinely can't help
        
        v4: Scene-type-aware routing for snow, desert, village, stadium, etc.
        """
        # Override preferences
        if prefer_speed:
            return AnalysisMethod.ML_ONLY
        if prefer_detail:
            return AnalysisMethod.LLM_ONLY
        
        # --- Mode-specific logic ---
        
        if analysis_mode == 'survey':
            # Survey: LLM for infrastructure analysis, anomaly detection
            return AnalysisMethod.LLM_ONLY
        
        if analysis_mode == 'cctv':
            # CCTV: Always Hybrid - ML for fast person/vehicle boxes + LLM for context
            return AnalysisMethod.HYBRID
        
        if analysis_mode == 'environmental':
            # Environmental: Hybrid when ML finds animals/people, else LLM for ecology
            if image_info.estimated_objects > 0:
                return AnalysisMethod.HYBRID
            return AnalysisMethod.LLM_ONLY
        
        # --- General mode: Smart scene-aware routing ---
        
        # 1. Documents/text -> LLM for OCR
        if image_info.has_text_indicators or image_info.scene_type == SceneType.DOCUMENT:
            return AnalysisMethod.LLM_ONLY
        
        # 2. ML found objects -> ML adds value, decide ML-only vs Hybrid
        if image_info.estimated_objects > 0:
            return self._decide_with_ml_objects(image_info)
        
        # 3. ML found NOTHING -> Route based on scene type
        return self._decide_without_ml_objects(image_info)
    
    def _decide_with_ml_objects(self, image_info: ImageAnalysisInfo) -> AnalysisMethod:
        """
        Decide method when ML quick scan DID find COCO objects.
        ML adds value here - question is whether LLM also adds value.
        """
        obj_count = image_info.estimated_objects
        scene = image_info.scene_type
        ml_cats = image_info.ml_detected_categories or []

        # CRITICAL: When ML detects animals or birds, always use Hybrid so LLM can
        # correct COCO's generic labels (cat, dog, cow) to specific species (e.g. lion).
        if 'animal' in ml_cats or 'bird' in ml_cats:
            return AnalysisMethod.HYBRID

        # Many objects (5+): Hybrid gives best results - ML boxes + LLM context
        if obj_count >= self.MANY_OBJECTS_THRESHOLD:
            return AnalysisMethod.HYBRID

        # Scenes where LLM adds significant value on top of ML detections
        hybrid_scenes = [
            SceneType.WILDLIFE,      # ML detects animals, LLM identifies species
            SceneType.COASTAL,       # ML detects boats/people, LLM describes coastline
            SceneType.AGRICULTURAL,  # ML detects vehicles/animals, LLM identifies crops
            SceneType.SNOW,          # ML detects people/vehicles, LLM describes snow landscape
            SceneType.DESERT,        # ML detects animals/vehicles, LLM describes terrain
            SceneType.MOUNTAIN,      # ML detects people, LLM describes peaks/terrain
            SceneType.VILLAGE,       # ML detects people/animals/vehicles, LLM describes village
            SceneType.STADIUM,       # ML detects people, LLM describes the venue
            SceneType.AERIAL,        # ML detects vehicles, LLM describes the whole scene
            SceneType.UNDERWATER,    # ML might find fish, LLM describes marine scene
            SceneType.FOREST,        # ML detects animals, LLM describes tree types
            SceneType.NATURE,        # ML detects animals/birds, LLM describes ecosystem
            SceneType.URBAN,         # ML detects cars/people, LLM describes buildings
            SceneType.SUBURBAN,      # ML detects cars/people, LLM describes neighborhood
            SceneType.INDUSTRIAL,    # ML detects trucks, LLM describes factory types
        ]
        if scene in hybrid_scenes:
            return AnalysisMethod.HYBRID
        
        # Medium+ complexity with some ML objects -> Hybrid
        if image_info.complexity > self.LOW_COMPLEXITY_THRESHOLD:
            return AnalysisMethod.HYBRID
        
        # Simple scene with clear ML objects (no animals/birds), low complexity -> ML-only
        if (image_info.complexity < self.LOW_COMPLEXITY_THRESHOLD and obj_count <= 5):
            return AnalysisMethod.ML_ONLY
        
        # Default when ML found objects: Hybrid for best quality
        return AnalysisMethod.HYBRID
    
    def _decide_without_ml_objects(self, image_info: ImageAnalysisInfo) -> AnalysisMethod:
        """
        Decide method when ML quick scan found NOTHING.
        LLM is essential here for understanding the scene.
        """
        scene = image_info.scene_type
        
        # Scenes that are entirely outside COCO vocabulary -> LLM-only
        # (no point running full ML if quick scan already found nothing)
        llm_only_scenes = [
            SceneType.FOREST,          # Trees, vegetation - not in COCO
            SceneType.MOUNTAIN,        # Mountains, peaks - not in COCO
            SceneType.SNOW,            # Snow landscapes - not in COCO
            SceneType.DESERT,          # Sand, dunes - not in COCO
            SceneType.COASTAL,         # Coastline, beach - not in COCO
            SceneType.WATER_BODY,      # Rivers, lakes - not in COCO
            SceneType.AGRICULTURAL,    # Crop fields - not in COCO
            SceneType.NATURE,          # Natural landscapes
            SceneType.RELIGIOUS,       # Temples, churches - not reliably in COCO
            SceneType.LANDMARK,        # Famous places - needs LLM identification
            SceneType.INFRASTRUCTURE,  # Roads, bridges - not in COCO
            SceneType.SURVEY,          # Power lines, damage assessment
            SceneType.INDOOR,          # Indoor spaces beyond COCO furniture
        ]
        if scene in llm_only_scenes:
            return AnalysisMethod.LLM_ONLY
        
        # Urban/suburban without ML objects -> LLM for buildings and landmarks
        if scene in [SceneType.URBAN, SceneType.SUBURBAN, SceneType.VILLAGE]:
            return AnalysisMethod.LLM_ONLY
        
        # Industrial without ML objects -> LLM for factory identification
        if scene == SceneType.INDUSTRIAL:
            return AnalysisMethod.LLM_ONLY
        
        # Stadium without ML objects -> LLM
        if scene == SceneType.STADIUM:
            return AnalysisMethod.LLM_ONLY
        
        # Aerial/underwater -> Hybrid (the full ML model might find things nano missed)
        if scene in [SceneType.AERIAL, SceneType.UNDERWATER]:
            return AnalysisMethod.HYBRID
        
        # Wildlife scene with no ML detections -> Hybrid 
        # (full ML model with TTA and lower confidence might still find animals)
        if scene == SceneType.WILDLIFE:
            return AnalysisMethod.HYBRID
        
        # Low contrast or grayscale -> LLM handles better
        if image_info.is_grayscale or image_info.contrast < 30:
            return AnalysisMethod.LLM_ONLY
        
        # Night scene -> LLM
        if image_info.is_very_dark:
            return AnalysisMethod.LLM_ONLY
        
        # Complex scene with nothing detected -> LLM
        if image_info.complexity > self.HIGH_COMPLEXITY_THRESHOLD:
            return AnalysisMethod.LLM_ONLY
        
        # Default: Hybrid - let the full ML model (yolo11l) try with TTA + second pass,
        # combined with LLM for comprehensive understanding
        return AnalysisMethod.HYBRID
    
    def decide(
        self, 
        image_data: bytes,
        prefer_speed: bool = False,
        prefer_detail: bool = False,
        analysis_mode: str = 'general'
    ) -> Tuple[AnalysisMethod, ImageAnalysisInfo]:
        """
        Full decision pipeline: analyze image and decide method.
        """
        image_info = self.analyze_image_characteristics(image_data)
        method = self.decide_analysis_method(
            image_info, prefer_speed, prefer_detail, analysis_mode
        )
        
        logger.info(
            "decision_engine_result - method=%s, scene_type=%s, estimated_objects=%d, complexity=%.3f, brightness=%.1f, green_pct=%.1f, blue_pct=%.1f, white_pct=%.1f, yellow_pct=%.1f, analysis_mode=%s",
            method.value,
            image_info.scene_type.value,
            image_info.estimated_objects,
            round(image_info.complexity, 3),
            round(image_info.brightness, 1),
            round(image_info.green_percent, 1),
            round(image_info.blue_percent, 1),
            round(image_info.white_percent, 1),
            round(image_info.yellow_percent, 1),
            analysis_mode,
        )
        
        return method, image_info
    
    # ========================================================================
    # Image Analysis Helpers
    # ========================================================================
    
    def _calculate_complexity(self, img_array: np.ndarray) -> Tuple[float, float]:
        """Calculate image complexity using edge detection"""
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / edges.size
        complexity = min(edge_density * 10, 1.0)
        return complexity, edge_density
    
    def _calculate_color_variance(self, img_array: np.ndarray) -> float:
        """Calculate color variance/diversity"""
        r_var = np.var(img_array[:, :, 0])
        g_var = np.var(img_array[:, :, 1])
        b_var = np.var(img_array[:, :, 2])
        avg_variance = (r_var + g_var + b_var) / 3
        return min(avg_variance / 10000, 1.0)
    
    def _calculate_brightness_contrast(self, img_array: np.ndarray) -> Tuple[float, float]:
        """Calculate average brightness and contrast"""
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        return float(np.mean(gray)), float(np.std(gray))
    
    def _check_grayscale(self, img_array: np.ndarray) -> bool:
        """Check if image is effectively grayscale"""
        r, g, b = img_array[:, :, 0], img_array[:, :, 1], img_array[:, :, 2]
        rg_diff = np.mean(np.abs(r.astype(float) - g.astype(float)))
        rb_diff = np.mean(np.abs(r.astype(float) - b.astype(float)))
        return rg_diff < 5 and rb_diff < 5
    
    def _detect_text_indicators(self, img_array: np.ndarray) -> bool:
        """Detect if image likely contains text (high contrast edges)"""
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        thresh = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY, 11, 2
        )
        high_contrast_ratio = np.sum(thresh == 255) / thresh.size
        return 0.1 < high_contrast_ratio < 0.4
    
    def _analyze_color_distribution(self, img_array: np.ndarray) -> Dict[str, float]:
        """
        Expanded color analysis for comprehensive scene classification.
        Detects: green (vegetation), blue (water/sky), white (snow), 
        yellow (sand/desert), brown (earth), warm tones.
        """
        try:
            hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
            h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
            total_pixels = h.size
            
            # Color masks
            green_mask = (h >= 35) & (h <= 85) & (s > 30)
            blue_mask = (h >= 90) & (h <= 130) & (s > 30)
            white_mask = (s < 25) & (v > 200)
            yellow_mask = (h >= 20) & (h <= 45) & (s > 40) & (v > 100)
            brown_mask = (h >= 10) & (h <= 30) & (s > 30) & (s < 180) & (v > 40) & (v < 180)
            
            r, g, b = img_array[:, :, 0].mean(), img_array[:, :, 1].mean(), img_array[:, :, 2].mean()
            
            return {
                'green_percent': float(np.sum(green_mask) / total_pixels * 100),
                'blue_percent': float(np.sum(blue_mask) / total_pixels * 100),
                'white_percent': float(np.sum(white_mask) / total_pixels * 100),
                'yellow_percent': float(np.sum(yellow_mask) / total_pixels * 100),
                'brown_percent': float(np.sum(brown_mask) / total_pixels * 100),
                'has_warm_tones': bool(r > 150 and g > 100 and b < 120),
            }
        except Exception:
            return {
                'green_percent': 0, 'blue_percent': 0, 'white_percent': 0,
                'yellow_percent': 0, 'brown_percent': 0, 'has_warm_tones': False,
            }
    
    def _infer_scene_type(
        self, 
        img_array: np.ndarray, 
        color_variance: float,
        edge_density: float,
        color_info: Dict[str, float],
        brightness: float
    ) -> SceneType:
        """
        Infer scene type from color, texture, and structure analysis.
        
        v4: Now detects snow, desert, mountain, village, agricultural, stadium,
        in addition to all existing types.
        """
        hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
        
        h_hist = cv2.calcHist([hsv], [0], None, [180], [0, 180])
        s_hist = cv2.calcHist([hsv], [1], None, [256], [0, 256])
        v_hist = cv2.calcHist([hsv], [2], None, [256], [0, 256])
        
        h_hist = h_hist.flatten() / h_hist.sum()
        s_hist = s_hist.flatten() / s_hist.sum()
        v_hist = v_hist.flatten() / v_hist.sum()
        
        green_range = h_hist[35:85].sum()
        blue_range = h_hist[90:130].sum()
        yellow_brown_range = h_hist[15:35].sum()
        cyan_range = h_hist[80:100].sum()
        
        low_saturation = s_hist[:50].sum()
        avg_saturation = np.mean(hsv[:, :, 1])
        avg_value = np.mean(hsv[:, :, 2])
        value_variance = np.var(hsv[:, :, 2])
        has_high_value_variance = value_variance > 2000
        
        dark_pixels = v_hist[:80].sum()
        bright_pixels = v_hist[180:].sum()
        has_contrast_regions = dark_pixels > 0.2 and bright_pixels > 0.1
        
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        edges_h = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        edges_v = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        h_edge_sum = np.sum(np.abs(edges_h))
        v_edge_sum = np.sum(np.abs(edges_v))
        edge_ratio = h_edge_sum / (v_edge_sum + 1e-6)
        has_strong_lines = edge_ratio > 2.0 or edge_ratio < 0.5
        
        white_pct = color_info.get('white_percent', 0)
        yellow_pct = color_info.get('yellow_percent', 0)
        green_pct = color_info.get('green_percent', 0)
        brown_pct = color_info.get('brown_percent', 0)
        
        # === Decision rules (ordered by specificity) ===
        
        # 1. SNOW: Very bright, high white, low saturation
        if white_pct > 35 and brightness > 180:
            return SceneType.SNOW
        if white_pct > 25 and low_saturation > 0.5 and green_pct < 10:
            return SceneType.SNOW
        
        # 2. DESERT: Warm/yellow tones, low vegetation, low water
        if yellow_pct > 25 and green_pct < 10 and blue_range < 0.15:
            return SceneType.DESERT
        if brown_pct > 30 and color_info.get('has_warm_tones') and green_pct < 8:
            return SceneType.DESERT
        
        # 3. COASTAL: Blue water + sandy/green tones
        if blue_range > 0.2 and cyan_range > 0.1 and edge_density < 0.06:
            if yellow_brown_range > 0.1:
                return SceneType.COASTAL
            return SceneType.WATER_BODY
        
        # 4. AGRICULTURAL: Green + brown (earth), regular patterns
        if green_pct > 15 and brown_pct > 15 and edge_density > 0.02 and edge_density < 0.08:
            return SceneType.AGRICULTURAL
        
        # 5. FOREST: Dense green, moderate edges
        if green_range > 0.35 and avg_saturation > 80:
            if edge_density < 0.04:
                return SceneType.FOREST
            return SceneType.NATURE
        
        # 6. MOUNTAIN: Blue sky + gray rock + low vegetation
        if blue_range > 0.25 and low_saturation > 0.3 and green_pct < 15:
            if edge_density < 0.06:
                return SceneType.MOUNTAIN
        
        # 7. INDUSTRIAL: High edge density, gray, low vegetation
        if edge_density > 0.10 and color_variance < 0.3 and green_pct < 10:
            return SceneType.INDUSTRIAL
        
        # 8. INFRASTRUCTURE/SURVEY: Strong linear patterns
        if has_strong_lines and edge_density > 0.04:
            if low_saturation > 0.4:
                return SceneType.INFRASTRUCTURE
            return SceneType.SURVEY
        
        # 9. AERIAL: High blue (sky), very low edge density
        if blue_range > 0.4 and edge_density < 0.03:
            return SceneType.AERIAL
        
        # 10. URBAN: High edge density with structured patterns
        if edge_density > 0.06:
            if low_saturation > 0.5:
                return SceneType.URBAN
            if has_high_value_variance:
                return SceneType.URBAN
            # Moderate structure with earth tones + some green = VILLAGE
            if brown_pct > 15 and green_pct > 10 and not low_saturation > 0.5:
                return SceneType.VILLAGE
            return SceneType.SUBURBAN
        
        # 11. URBAN at night
        if has_high_value_variance and has_contrast_regions:
            return SceneType.URBAN
        
        # 12. VILLAGE: Moderate structures, earth tones, vegetation present
        if edge_density > 0.03 and brown_pct > 15 and green_pct > 10:
            return SceneType.VILLAGE
        
        # 13. INDOOR: Low saturation, no sky/vegetation
        if low_saturation > 0.6 and edge_density < 0.04 and not has_high_value_variance:
            return SceneType.INDOOR
        
        # 14. UNDERWATER: Very high blue, very low edges
        if blue_range > 0.5 and edge_density < 0.02:
            return SceneType.UNDERWATER
        
        # 15. WATER BODY: High blue with some structure
        if blue_range > 0.3 and edge_density < 0.05:
            return SceneType.WATER_BODY
        
        # 16. NATURE: Moderate green
        if green_range > 0.2 and avg_saturation > 60:
            return SceneType.NATURE
        
        # 17. Night scene
        if brightness < 50:
            if edge_density > 0.03:
                return SceneType.URBAN
            return SceneType.GENERAL
        
        return SceneType.GENERAL
    
    def _quick_object_scan(self, image_data: bytes) -> Tuple[int, list]:
        """
        Quick object count + category list using fast YOLO nano model.
        Returns (object_count, list_of_detected_categories).
        """
        if self.quick_detector is None:
            return 0, []
        
        try:
            result = self.quick_detector.detect(
                image_data, min_confidence=0.3, include_scene_analysis=False
            )
            count = result.get('objects_count', 0)
            categories = result.get('detected_categories', [])
            return count, categories
        except Exception:
            return 0, []
    
    # Keep backward compatibility
    def _quick_object_count(self, image_data: bytes) -> int:
        """Quick object count using fast ML model (backward compatible)"""
        count, _ = self._quick_object_scan(image_data)
        return count
