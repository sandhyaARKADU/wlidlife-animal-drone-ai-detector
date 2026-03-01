"""
Analysis Orchestrator - Unified analysis pipeline (Enhanced v3)

Coordinates between the Decision Engine, ML services, and LLM services
to provide comprehensive analysis with intelligent fallback.

v3 Improvements:
- Multi-provider LLM fallback (Gemini -> OpenAI -> Anthropic)
- Structured logging replacing print statements
- Redis-based response caching for repeated images
"""
import os
import uuid
import hashlib
from datetime import datetime
from typing import Optional, Dict, Any, List
from dataclasses import dataclass

from app.core.decision_engine import DecisionEngine, AnalysisMethod, ImageAnalysisInfo
from app.core.exceptions import AnalysisError, ServiceUnavailableError
from app.observability.logging import get_logger

logger = get_logger(__name__)


@dataclass
class AnalysisOptions:
    """Options for analysis"""
    min_confidence: float = 0.15  # Lower default for better detection
    sensitivity: str = 'high'  # Default to high for comprehensive detection
    extract_gps: bool = True
    detect_all_objects: bool = True
    include_text: bool = True
    detailed_analysis: bool = True
    prefer_speed: bool = False
    prefer_detail: bool = False
    analysis_mode: str = 'general'  # 'general', 'survey', 'cctv', 'environmental'
    enable_anomaly_detection: bool = False


@dataclass
class AnalysisResult:
    """Unified analysis result with comprehensive object detection"""
    id: str
    # New generalized fields
    scene_overview: str  # Comprehensive scene overview
    time_of_day: str  # dawn, morning, midday, afternoon, golden_hour, evening, dusk, night
    lighting_conditions: str  # Lighting analysis
    scene_explanation: str  # Detailed scene explanation paragraph
    detected_objects: Dict  # New structure with counts and confidence per category
    anomalies_detected: list  # Detected anomalies for survey/CCTV
    
    # Existing fields for compatibility
    scene_brief: str
    scene_classification: str
    scene_summary: str
    high_confidence_counts: Dict
    primary_objects: Dict
    environment: Dict
    notable_features: list
    ecological_assessment: str
    confidence: float
    bounding_boxes: list
    detected_categories: list
    objects_count: int
    analysis_method: AnalysisMethod
    image_info: Optional[ImageAnalysisInfo]
    analysis_metadata: Dict
    timestamp: datetime
    
    # Legacy compatibility properties
    @property
    def species(self) -> str:
        """Get primary species for backward compatibility"""
        # First try primary_objects.animals (already corrected by merge)
        animals = self.primary_objects.get('animals', [])
        if animals and len(animals) > 0:
            result = animals[0].get('species', 'Various')
        # Fallback: check detected_objects.animals.types for species name
        elif self.detected_objects:
            animal_info = self.detected_objects.get('animals', {})
            if isinstance(animal_info, dict) and animal_info.get('types'):
                result = animal_info['types'][0].title()
            elif isinstance(animal_info, dict) and animal_info.get('count', 0) > 0:
                result = 'Animal'
            # Check birds
            elif self.detected_objects.get('birds', {}).get('types'):
                result = self.detected_objects['birds']['types'][0].title()
            elif self.primary_objects.get('trees', {}).get('total_count', 0) > 0:
                tree_types = self.primary_objects.get('trees', {}).get('types', [])
                result = tree_types[0].get('tree_type', 'Trees') if tree_types else 'Trees'
            else:
                other_objects = self.primary_objects.get('objects', [])
                result = other_objects[0].get('name', 'Objects') if other_objects else 'None'
        elif self.primary_objects.get('trees', {}).get('total_count', 0) > 0:
            tree_types = self.primary_objects.get('trees', {}).get('types', [])
            result = tree_types[0].get('tree_type', 'Trees') if tree_types else 'Trees'
        else:
            other_objects = self.primary_objects.get('objects', [])
            result = other_objects[0].get('name', 'Objects') if other_objects else 'None'
        
        return result[:100] if len(result) > 100 else result
    
    @property
    def count(self) -> int:
        """Get primary object count for backward compatibility"""
        # Try detected_objects first (new format)
        if self.detected_objects:
            total = sum(
                obj.get('count', 0) for obj in self.detected_objects.values()
                if isinstance(obj, dict)
            )
            if total > 0:
                return total
        
        # Try high confidence counts
        if self.high_confidence_counts:
            total = sum(v for v in self.high_confidence_counts.values() if isinstance(v, int))
            if total > 0:
                return total
        
        animals = self.primary_objects.get('animals', [])
        if animals:
            return sum(a.get('count', 0) for a in animals)
        trees = self.primary_objects.get('trees', {})
        if trees.get('total_count', 0) > 0:
            return trees.get('total_count', 0)
        return self.objects_count or 0
    
    @property
    def behavior(self) -> str:
        """Get behavior for backward compatibility"""
        animals = self.primary_objects.get('animals', [])
        return animals[0].get('behavior', '') if animals else ''
    
    @property
    def description(self) -> str:
        """Get description for backward compatibility"""
        return self.scene_explanation or self.scene_summary
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for API response"""
        return {
            'id': self.id,
            # New generalized fields
            'scene_overview': self.scene_overview,
            'time_of_day': self.time_of_day,
            'lighting_conditions': self.lighting_conditions,
            'scene_explanation': self.scene_explanation,
            'detected_objects': self.detected_objects,
            'anomalies_detected': self.anomalies_detected,
            # Existing fields
            'scene_brief': self.scene_brief,
            'scene_classification': self.scene_classification,
            'scene_summary': self.scene_summary,
            'high_confidence_counts': self.high_confidence_counts,
            'primary_objects': self.primary_objects,
            'environment': self.environment,
            'notable_features': self.notable_features,
            'ecological_assessment': self.ecological_assessment,
            'confidence': self.confidence,
            'bounding_boxes': self.bounding_boxes,
            'detected_categories': self.detected_categories,
            'objects_count': self.objects_count,
            'analysis_method': self.analysis_method.value,
            'image_complexity': self.image_info.complexity if self.image_info else None,
            'scene_type': self.image_info.scene_type.value if self.image_info else None,
            'analysis_metadata': self.analysis_metadata,
            'timestamp': self.timestamp.isoformat() if self.timestamp else None,
            # Legacy fields
            'species': self.species,
            'count': self.count,
            'behavior': self.behavior,
            'description': self.description,
        }


class AnalysisOrchestrator:
    """
    Orchestrates the analysis pipeline by coordinating between
    the Decision Engine, ML services, and LLM services.
    
    Key improvements in v3:
    - Multi-provider LLM with automatic fallback (Gemini -> OpenAI -> Anthropic)
    - Better hybrid logic that uses LLM when ML finds nothing
    - Smart fallback between services
    - Enhanced object counting from LLM
    - Redis response caching for cost savings
    """
    
    def __init__(self):
        self._decision_engine = None
        self._ml_service = None
        self._llm_service = None
        self._multi_provider_llm = None
        self._cache = None
    
    @property
    def decision_engine(self) -> DecisionEngine:
        """Lazy load decision engine"""
        if self._decision_engine is None:
            self._decision_engine = DecisionEngine()
        return self._decision_engine
    
    @property
    def ml_service(self):
        """Lazy load ML service"""
        if self._ml_service is None:
            from app.services.ml.detector import ObjectDetector
            self._ml_service = ObjectDetector(model_name='yolo11l')
        return self._ml_service
    
    @property
    def llm_service(self):
        """Lazy load primary LLM service (GeminiVisionService for rich prompts)"""
        if self._llm_service is None:
            try:
                from app.services.llm.gemini_service import GeminiVisionService
                self._llm_service = GeminiVisionService()
            except Exception as e:
                logger.warning("gemini_service_init_failed", error=str(e))
                self._llm_service = None
        return self._llm_service
    
    @property
    def multi_provider_llm(self):
        """Lazy load multi-provider LLM for fallback support"""
        if self._multi_provider_llm is None:
            try:
                from app.services.llm.multi_provider import get_multi_provider_llm
                self._multi_provider_llm = get_multi_provider_llm()
            except Exception as e:
                logger.warning("multi_provider_llm_init_failed", error=str(e))
                self._multi_provider_llm = None
        return self._multi_provider_llm
    
    @property
    def cache(self):
        """Lazy load Redis cache for response caching"""
        if self._cache is None:
            try:
                from app.core.response_cache import AnalysisCache
                self._cache = AnalysisCache()
            except Exception as e:
                logger.debug("response_cache_not_available", error=str(e))
                self._cache = None
        return self._cache
    
    def analyze(
        self, 
        image_data: bytes, 
        options: AnalysisOptions = None
    ) -> AnalysisResult:
        """
        Analyze an image using the optimal analysis method.
        
        The method is automatically selected based on image characteristics
        unless overridden by options.
        
        Args:
            image_data: Raw image bytes
            options: Analysis options
            
        Returns:
            AnalysisResult with comprehensive detection results
        """
        options = options or AnalysisOptions()
        
        # Step 0: Check cache for identical image + options
        cache_key = self._compute_cache_key(image_data, options)
        if self.cache:
            cached = self.cache.get(cache_key)
            if cached:
                logger.info("analysis_cache_hit", cache_key=cache_key[:16])
                return cached
        
        # Configurable override: FORCE_LLM_ONLY=true bypasses decision engine
        # and routes all analysis through LLM for maximum accuracy.
        # Set in .env to toggle without code changes.
        force_llm = os.getenv('FORCE_LLM_ONLY', 'false').lower() in ('true', '1', 'yes')
        
        if force_llm:
            method = AnalysisMethod.LLM_ONLY
            image_info = None
            logger.info("analysis_force_llm_only", reason="FORCE_LLM_ONLY env var")
        else:
            # Step 1: Decision engine analyzes image and decides method
            method, image_info = self.decision_engine.decide(
                image_data,
                prefer_speed=options.prefer_speed,
                prefer_detail=options.prefer_detail,
                analysis_mode=options.analysis_mode
            )
            
            logger.info(
                "analysis_method_decided - method=%s, scene_type=%s, complexity=%.3f, estimated_objects=%d, analysis_mode=%s",
                method.value,
                image_info.scene_type.value if image_info else 'unknown',
                round(image_info.complexity, 3) if image_info else 0,
                image_info.estimated_objects if image_info else 0,
                options.analysis_mode,
            )
        
        # Step 2: Execute analysis based on decided method
        if method == AnalysisMethod.ML_ONLY:
            result = self._analyze_ml_with_fallback(image_data, options)
        elif method == AnalysisMethod.LLM_ONLY:
            result = self._analyze_llm(image_data, options)
        else:  # HYBRID
            result = self._analyze_hybrid(image_data, options)
        
        # Attach metadata
        result.analysis_method = method
        result.image_info = image_info
        if image_info:
            result.analysis_metadata['decision_factors'] = {
                'image_size': image_info.size,
                'complexity': image_info.complexity,
                'scene_type': image_info.scene_type.value,
                'estimated_objects': image_info.estimated_objects,
                'analysis_mode': options.analysis_mode,
            }
        else:
            result.analysis_metadata['decision_factors'] = {
                'analysis_mode': options.analysis_mode,
                'force_llm_only': True,
            }
        
        # Step 3: Cache result
        if self.cache:
            self.cache.set(cache_key, result)
        
        return result
    
    def _compute_cache_key(self, image_data: bytes, options: AnalysisOptions) -> str:
        """Compute a cache key from image content hash + analysis options"""
        content_hash = hashlib.sha256(image_data).hexdigest()
        options_hash = hashlib.md5(
            f"{options.analysis_mode}:{options.sensitivity}:{options.min_confidence}"
            f":{options.enable_anomaly_detection}:{options.prefer_speed}:{options.prefer_detail}".encode()
        ).hexdigest()[:12]
        return f"analysis:{content_hash[:24]}:{options_hash}"
    
    def analyze_with_method(
        self,
        image_data: bytes,
        method: AnalysisMethod,
        options: AnalysisOptions = None
    ) -> AnalysisResult:
        """
        Analyze using a specific method (bypass decision engine).
        
        Useful for testing or when the caller knows the best method.
        """
        options = options or AnalysisOptions()
        
        if method == AnalysisMethod.ML_ONLY:
            result = self._analyze_ml_with_fallback(image_data, options)
        elif method == AnalysisMethod.LLM_ONLY:
            result = self._analyze_llm(image_data, options)
        else:
            result = self._analyze_hybrid(image_data, options)
        
        result.analysis_method = method
        return result
    
    def _analyze_ml_with_fallback(self, image_data: bytes, options: AnalysisOptions) -> AnalysisResult:
        """Perform ML analysis with LLM fallback if no objects found"""
        try:
            ml_result = self.ml_service.detect(
                image_data,
                min_confidence=options.min_confidence
            )
            
            # If ML found nothing, try LLM
            if ml_result.get('objects_count', 0) == 0:
                try:
                    return self._analyze_llm(image_data, options)
                except Exception:
                    pass  # Fall through to ML result
            
            return self._build_result_from_ml(ml_result)
            
        except Exception as e:
            # Fallback to LLM
            try:
                return self._analyze_llm(image_data, options)
            except Exception:
                raise AnalysisError(f"Both ML and LLM analysis failed: {str(e)}")
    
    def _analyze_ml(self, image_data: bytes, options: AnalysisOptions) -> AnalysisResult:
        """Perform ML-only analysis"""
        try:
            ml_result = self.ml_service.detect(
                image_data,
                min_confidence=options.min_confidence
            )
            return self._build_result_from_ml(ml_result)
        except Exception as e:
            raise AnalysisError(f"ML analysis failed: {str(e)}")
    
    def _build_result_from_ml(self, ml_result: Dict) -> AnalysisResult:
        """Build AnalysisResult from ML detection results with natural names"""
        # Generate scene brief using the natural scene_summary from detector
        scene_brief = ml_result.get('scene_brief', '')
        if not scene_brief:
            # Use the detector's natural language summary if available
            scene_brief = ml_result.get('scene_summary', '')
        if not scene_brief:
            objects_count = ml_result.get('objects_count', 0)
            categories = ml_result.get('detected_categories', [])
            if objects_count > 0:
                # Build a natural description from what was found
                parts = []
                primary = ml_result.get('primary_objects', {})
                people_list = primary.get('people', [])
                if people_list:
                    count = people_list[0].get('count', 0)
                    parts.append(f"{count} {'person' if count == 1 else 'people'}")
                for animal in primary.get('animals', []):
                    parts.append(f"{animal.get('count', 1)} {animal.get('species', 'animal').lower()}")
                for bird in primary.get('birds', []):
                    parts.append(f"{bird.get('count', 1)} {bird.get('species', 'bird').lower()}")
                for vehicle in primary.get('vehicles', []):
                    parts.append(f"{vehicle.get('count', 1)} {vehicle.get('name', 'vehicle').lower()}")
                if parts:
                    scene_brief = f"Detected {', '.join(parts)}."
                else:
                    scene_brief = f"Detected {objects_count} objects."
            else:
                scene_brief = ml_result.get('scene_summary', 'Scene analyzed.')
        
        # Build detected_objects from ML results for new format
        detected_objects = ml_result.get('detected_objects', {})
        if not detected_objects:
            # Convert from high_confidence_counts if available
            high_conf = ml_result.get('high_confidence_counts', {})
            for key, count in high_conf.items():
                if isinstance(count, int) and count > 0:
                    detected_objects[key] = {'count': count, 'confidence': 0.9, 'types': []}
        
        return AnalysisResult(
            id=str(uuid.uuid4()),
            # New generalized fields
            scene_overview=ml_result.get('scene_overview', scene_brief),
            time_of_day=ml_result.get('time_of_day', 'unknown'),
            lighting_conditions=ml_result.get('lighting_conditions', 'unknown'),
            scene_explanation=ml_result.get('scene_explanation', ml_result.get('scene_summary', '')),
            detected_objects=detected_objects,
            anomalies_detected=ml_result.get('anomalies_detected', []),
            # Existing fields
            scene_brief=scene_brief,
            scene_classification=ml_result.get('scene_classification', 'mixed_other'),
            scene_summary=ml_result.get('scene_summary', ''),
            high_confidence_counts=ml_result.get('high_confidence_counts', {}),
            primary_objects=ml_result.get('primary_objects', {}),
            environment=ml_result.get('environment', {}),
            notable_features=ml_result.get('notable_features', []),
            ecological_assessment=ml_result.get('ecological_assessment', ''),
            confidence=ml_result.get('confidence', 0.0),
            bounding_boxes=ml_result.get('bounding_boxes', []),
            detected_categories=ml_result.get('detected_categories', []),
            objects_count=ml_result.get('objects_count', 0),
            analysis_method=AnalysisMethod.ML_ONLY,
            image_info=None,
            analysis_metadata={'model': 'yolo11l', 'mode': 'ml'},
            timestamp=datetime.utcnow()
        )
    
    def _analyze_llm(self, image_data: bytes, options: AnalysisOptions) -> AnalysisResult:
        """
        Perform LLM-only analysis with multi-provider fallback.
        
        Strategy:
        1. Try GeminiVisionService first (rich, mode-specific prompts)
        2. If Gemini fails, fall back to MultiProviderLLMService (OpenAI/Anthropic)
        """
        llm_result = None
        provider_used = "gemini"
        
        # Try primary LLM service (GeminiVisionService with rich prompts)
        if self.llm_service is not None:
            try:
                llm_result = self.llm_service.analyze(
                    image_data,
                    min_confidence=options.min_confidence,
                    sensitivity=options.sensitivity,
                    include_text=options.include_text,
                    detailed=options.detailed_analysis,
                    analysis_mode=options.analysis_mode,
                    enable_anomaly_detection=options.enable_anomaly_detection
                )
                logger.info("llm_analysis_success", provider="gemini")
            except Exception as e:
                logger.warning(f"gemini_primary_failed: {str(e)}")
                llm_result = None
        
        # Fallback to multi-provider LLM if primary failed
        if llm_result is None and self.multi_provider_llm is not None:
            logger.info("llm_fallback_to_multi_provider")
            try:
                fallback_result = self.multi_provider_llm.analyze_image_with_detection_prompt(
                    image_data,
                    sensitivity=options.sensitivity,
                    include_text=options.include_text,
                    detailed=options.detailed_analysis
                )
                if fallback_result.get("success"):
                    llm_result = fallback_result
                    provider_used = fallback_result.get("provider", "fallback")
                    logger.info("llm_fallback_success", provider=provider_used)
                else:
                    raise AnalysisError(f"Multi-provider LLM failed: {fallback_result.get('error')}")
            except AnalysisError:
                raise
            except Exception as e:
                raise AnalysisError(f"All LLM providers failed: {str(e)}")
        
        if llm_result is None:
            raise AnalysisError("No LLM service available. Check API key configuration.")
        
        try:
            
            # Normalize and calculate objects count from detected_objects
            detected_objects = self._normalize_detected_objects(
                llm_result.get('detected_objects', {})
            )
            total_from_detected = sum(
                obj.get('count', 0) for obj in detected_objects.values()
                if isinstance(obj, dict)
            )
            
            # Also check high confidence counts for backward compatibility
            high_conf_counts = llm_result.get('high_confidence_counts', {})
            total_objects = sum(
                v for v in high_conf_counts.values() 
                if isinstance(v, (int, float))
            )
            
            # If no counts, try bounding boxes
            if total_from_detected == 0 and total_objects == 0:
                total_objects = len(llm_result.get('bounding_boxes', []))
            
            # Ensure we have a proper objects_count
            objects_count = max(
                llm_result.get('objects_count', 0),
                total_from_detected,
                total_objects,
                len(llm_result.get('bounding_boxes', []))
            )
            
            return AnalysisResult(
                id=str(uuid.uuid4()),
                # New generalized fields
                scene_overview=llm_result.get('scene_overview', llm_result.get('scene_brief', '')),
                time_of_day=llm_result.get('time_of_day', 'unknown'),
                lighting_conditions=llm_result.get('lighting_conditions', 'unknown'),
                scene_explanation=llm_result.get('scene_explanation', llm_result.get('scene_summary', '')),
                detected_objects=detected_objects,
                anomalies_detected=llm_result.get('anomalies_detected', []),
                # Existing fields
                scene_brief=llm_result.get('scene_brief', llm_result.get('scene_overview', '')),
                scene_classification=llm_result.get('scene_classification', 'mixed_other'),
                scene_summary=llm_result.get('scene_summary', llm_result.get('scene_explanation', '')),
                high_confidence_counts=high_conf_counts,
                primary_objects=llm_result.get('primary_objects', {}),
                environment=llm_result.get('environment', {}),
                notable_features=llm_result.get('notable_features', []),
                ecological_assessment=llm_result.get('ecological_assessment', ''),
                confidence=llm_result.get('confidence', 0.0),
                bounding_boxes=llm_result.get('bounding_boxes', []),
                detected_categories=llm_result.get('detected_categories', []),
                objects_count=objects_count,
                analysis_method=AnalysisMethod.LLM_ONLY,
                image_info=None,
                analysis_metadata={
                    'model': provider_used, 
                    'mode': 'llm',
                    'analysis_mode': options.analysis_mode,
                    'anomaly_detection_enabled': options.enable_anomaly_detection,
                    'provider': provider_used,
                },
                timestamp=datetime.utcnow()
            )
        except AnalysisError:
            raise
        except Exception as e:
            raise AnalysisError(f"LLM analysis failed: {str(e)}")
    
    def _analyze_hybrid(self, image_data: bytes, options: AnalysisOptions) -> AnalysisResult:
        """
        Perform hybrid ML+LLM analysis.
        
        Strategy:
        1. Run both ML and LLM in parallel conceptually
        2. If ML finds objects, use ML boxes + LLM descriptions
        3. If ML finds nothing, use LLM completely (it understands scenes better)
        """
        try:
            # Run ML detection first
            ml_result = self.ml_service.detect(
                image_data,
                min_confidence=options.min_confidence
            )
            ml_found_objects = ml_result.get('objects_count', 0) > 0
            
            # Run LLM for detailed analysis with analysis mode and anomaly detection
            llm_result = self.llm_service.analyze(
                image_data,
                min_confidence=options.min_confidence,
                sensitivity=options.sensitivity,
                include_text=options.include_text,
                detailed=options.detailed_analysis,
                analysis_mode=options.analysis_mode,
                enable_anomaly_detection=options.enable_anomaly_detection
            )
            
            # Decide which source to prioritize based on results
            if ml_found_objects:
                # ML found objects - use ML boxes with LLM descriptions
                return self._merge_ml_llm_results(ml_result, llm_result, ml_primary=True, options=options)
            else:
                # ML found nothing - use LLM as primary (it can detect buildings, etc.)
                return self._merge_ml_llm_results(ml_result, llm_result, ml_primary=False, options=options)
            
        except Exception as e:
            # Fallback: try each individually
            try:
                return self._analyze_llm(image_data, options)
            except Exception:
                try:
                    return self._analyze_ml(image_data, options)
                except Exception:
                    raise AnalysisError(f"Hybrid analysis failed: {str(e)}")
    
    def _merge_ml_llm_results(
        self, 
        ml_result: Dict, 
        llm_result: Dict, 
        ml_primary: bool = True,
        options: AnalysisOptions = None
    ) -> AnalysisResult:
        """
        Merge ML and LLM results intelligently.
        
        Args:
            ml_result: ML detection results
            llm_result: LLM analysis results  
            ml_primary: If True, use ML bounding boxes. If False, use LLM as primary.
            options: Analysis options for metadata
        """
        options = options or AnalysisOptions()
        
        # Use LLM's rich descriptions always
        scene_brief = llm_result.get('scene_brief', '')
        scene_summary = llm_result.get('scene_summary', ml_result.get('scene_summary', ''))
        scene_classification = llm_result.get('scene_classification', 'mixed_other')
        
        # New generalized fields from LLM
        scene_overview = llm_result.get('scene_overview', scene_brief)
        time_of_day = llm_result.get('time_of_day', 'unknown')
        lighting_conditions = llm_result.get('lighting_conditions', 'unknown')
        scene_explanation = llm_result.get('scene_explanation', scene_summary)
        anomalies_detected = llm_result.get('anomalies_detected', [])
        
        # Normalize detected_objects: LLM sometimes returns arrays instead of objects
        ml_detected = self._normalize_detected_objects(ml_result.get('detected_objects', {}))
        llm_detected = self._normalize_detected_objects(llm_result.get('detected_objects', {}))
        
        # Merge detected_objects: prefer LLM (better species ID, more categories)
        # For animals and birds, ALWAYS prefer LLM count because ML often double-counts
        # (e.g. 1 lion → "cat" + "dog" = count 2, but LLM correctly says 1)
        merged_detected_objects = {**ml_detected}
        for key, value in llm_detected.items():
            if not value or (isinstance(value, dict) and value.get('count', 0) <= 0):
                continue  # Skip empty entries
            if key in merged_detected_objects:
                ml_val = merged_detected_objects[key]
                ml_count = ml_val.get('count', 0) if isinstance(ml_val, dict) else 0
                llm_count = value.get('count', 0) if isinstance(value, dict) else 0
                # For animals/birds: ALWAYS prefer LLM (better species + count accuracy)
                if key in ('animals', 'birds'):
                    merged_detected_objects[key] = value
                else:
                    # For other categories: prefer LLM when it has equal or more detections
                    merged_detected_objects[key] = value if llm_count >= ml_count else ml_val
            else:
                merged_detected_objects[key] = value
        
        # Remove empty entries from detected_objects
        merged_detected_objects = {
            k: v for k, v in merged_detected_objects.items()
            if v and isinstance(v, dict) and v.get('count', 0) > 0
        }

        # Correct detected_objects types using LLM species info
        # (ML detected_objects has COCO types like "cow" that should be replaced)
        llm_animal_types = None
        llm_bird_types = None
        if llm_detected:
            a_info = llm_detected.get('animals', {})
            if isinstance(a_info, dict) and a_info.get('types'):
                llm_animal_types = a_info['types']
            b_info = llm_detected.get('birds', {})
            if isinstance(b_info, dict) and b_info.get('types'):
                llm_bird_types = b_info['types']
        # Fallback: check LLM primary_objects for species names
        llm_po = llm_result.get('primary_objects', {})
        if not llm_animal_types:
            llm_animals_po = llm_po.get('animals', [])
            if llm_animals_po and isinstance(llm_animals_po, list):
                names = [a.get('species', '') for a in llm_animals_po if isinstance(a, dict) and a.get('species')]
                if names:
                    llm_animal_types = names
        if not llm_bird_types:
            llm_birds_po = llm_po.get('birds', [])
            if llm_birds_po and isinstance(llm_birds_po, list):
                names = [b.get('species', '') for b in llm_birds_po if isinstance(b, dict) and b.get('species')]
                if names:
                    llm_bird_types = names
        # Apply corrections to detected_objects animals/birds types
        if llm_animal_types and 'animals' in merged_detected_objects:
            merged_detected_objects['animals']['types'] = llm_animal_types
        if llm_bird_types and 'birds' in merged_detected_objects:
            merged_detected_objects['birds']['types'] = llm_bird_types
        
        # High confidence counts - prefer LLM (more comprehensive)
        llm_counts = llm_result.get('high_confidence_counts', {})
        ml_counts = ml_result.get('high_confidence_counts', {})
        merged_counts = {**ml_counts, **llm_counts}  # LLM overwrites ML
        
        # Calculate total objects from detected_objects
        total_from_detected = sum(
            obj.get('count', 0) for obj in merged_detected_objects.values()
            if isinstance(obj, dict)
        )
        
        # Calculate total objects from counts
        total_from_counts = sum(
            v for v in merged_counts.values() 
            if isinstance(v, (int, float))
        )
        
        # Bounding boxes: ML if available and ML is primary, else LLM
        if ml_primary and ml_result.get('bounding_boxes'):
            bounding_boxes = list(ml_result.get('bounding_boxes', []))
        else:
            bounding_boxes = list(llm_result.get('bounding_boxes', []))
        
        # FIX: Correct ML bounding box labels using LLM's species identification
        # Example: ML says "cow" but LLM correctly says "rhino" with higher confidence
        bounding_boxes = self._correct_bbox_labels_from_llm(
            bounding_boxes, ml_detected, llm_detected,
            llm_primary_objects=llm_result.get('primary_objects', {})
        )

        # After label correction, de-duplicate overlapping boxes that now share the same label
        # (e.g. two boxes both relabeled to "lion" that overlap heavily)
        bounding_boxes = self._deduplicate_corrected_boxes(bounding_boxes)

        # Objects count: prefer LLM count for accuracy, fall back to bboxes / detected totals
        llm_objects_count = llm_result.get('objects_count', 0)
        objects_count = max(
            llm_objects_count,
            len(bounding_boxes),
            total_from_detected,
        )
        if objects_count == 0:
            objects_count = max(ml_result.get('objects_count', 0), 0)
        
        # Merge primary_objects, using detected_objects to fix species names
        merged_objects = self._merge_objects(
            ml_result.get('primary_objects', {}),
            llm_result.get('primary_objects', {}),
            llm_detected  # Pass LLM detected_objects for species correction
        )
        
        # Categories: combine both
        categories = list(set(
            ml_result.get('detected_categories', []) + 
            llm_result.get('detected_categories', [])
        ))
        
        # Confidence: weighted average favoring LLM for scene understanding
        ml_conf = ml_result.get('confidence', 0)
        llm_conf = llm_result.get('confidence', 0)
        if ml_primary:
            confidence = (ml_conf * 0.6 + llm_conf * 0.4) if ml_conf > 0 else llm_conf
        else:
            confidence = (llm_conf * 0.7 + ml_conf * 0.3) if llm_conf > 0 else ml_conf
        
        return AnalysisResult(
            id=str(uuid.uuid4()),
            # New generalized fields
            scene_overview=scene_overview,
            time_of_day=time_of_day,
            lighting_conditions=lighting_conditions,
            scene_explanation=scene_explanation,
            detected_objects=merged_detected_objects,
            anomalies_detected=anomalies_detected,
            # Existing fields
            scene_brief=scene_brief,
            scene_classification=scene_classification,
            scene_summary=scene_summary,
            high_confidence_counts=merged_counts,
            primary_objects=merged_objects,
            environment=llm_result.get('environment', ml_result.get('environment', {})),
            notable_features=llm_result.get('notable_features', []),
            ecological_assessment=llm_result.get('ecological_assessment', ''),
            confidence=confidence,
            bounding_boxes=bounding_boxes,
            detected_categories=categories,
            objects_count=objects_count,
            analysis_method=AnalysisMethod.HYBRID,
            image_info=None,
            analysis_metadata={
                'mode': 'hybrid',
                'ml_model': 'yolo11l',
                'llm_model': 'gemini-1.5-flash',
                'ml_confidence': ml_conf,
                'llm_confidence': llm_conf,
                'ml_objects_found': ml_result.get('objects_count', 0),
                'llm_objects_found': llm_result.get('objects_count', 0),
                'primary_source': 'ml' if ml_primary else 'llm',
                'analysis_mode': options.analysis_mode,
                'anomaly_detection_enabled': options.enable_anomaly_detection
            },
            timestamp=datetime.utcnow()
        )
    
    def _merge_objects(
        self, ml_objects: Dict, llm_objects: Dict, llm_detected: Dict = None
    ) -> Dict:
        """
        Merge ML and LLM detected objects, preferring LLM for richness.
        
        KEY FIX: When LLM's detected_objects has better species identification
        (e.g., "deer" vs ML's "sheep"), use LLM's identification in primary_objects.
        """
        merged = {}
        llm_detected = llm_detected or {}
        
        # Animals: prefer LLM (better species identification)
        ml_animals = ml_objects.get('animals', [])
        llm_animals = llm_objects.get('animals', [])
        
        if llm_animals:
            merged['animals'] = llm_animals
        elif ml_animals:
            # ML has animals but LLM primary_objects doesn't - check detected_objects
            # for correct species names from LLM
            llm_animal_info = llm_detected.get('animals', {})
            if isinstance(llm_animal_info, dict) and llm_animal_info.get('types'):
                # LLM identified species in detected_objects - use those names
                species_names = llm_animal_info.get('types', [])
                corrected_animals = []
                for i, animal in enumerate(ml_animals):
                    corrected = dict(animal)
                    if species_names:
                        # Use LLM's species name instead of ML's COCO label
                        corrected['species'] = species_names[min(i, len(species_names) - 1)].title()
                    corrected_animals.append(corrected)
                merged['animals'] = corrected_animals
                logger.info(
                    "species_corrected_from_llm",
                    ml_species=[a.get('species') for a in ml_animals],
                    llm_species=[a.get('species') for a in corrected_animals],
                )
            else:
                merged['animals'] = ml_animals
        else:
            # Neither has animals in primary_objects - build from detected_objects
            llm_animal_info = llm_detected.get('animals', {})
            if isinstance(llm_animal_info, dict) and llm_animal_info.get('count', 0) > 0:
                species_names = llm_animal_info.get('types', ['animal'])
                merged['animals'] = [{
                    'species': name.title(),
                    'count': llm_animal_info.get('count', 1),
                    'behavior': 'observed in scene',
                    'confidence': llm_animal_info.get('confidence', 0.8),
                } for name in species_names]
            else:
                merged['animals'] = []
        
        # Birds: build from detected_objects if not in primary_objects
        llm_birds = llm_objects.get('birds', [])
        ml_birds = ml_objects.get('birds', [])
        if llm_birds:
            merged['birds'] = llm_birds
        elif ml_birds:
            merged['birds'] = ml_birds
        else:
            llm_bird_info = llm_detected.get('birds', {})
            if isinstance(llm_bird_info, dict) and llm_bird_info.get('count', 0) > 0:
                species_names = llm_bird_info.get('types', ['bird'])
                merged['birds'] = [{
                    'species': name.title(),
                    'count': llm_bird_info.get('count', 1),
                    'behavior': 'observed in scene',
                    'confidence': llm_bird_info.get('confidence', 0.8),
                } for name in species_names]
            else:
                merged['birds'] = []
        
        # Trees: prefer LLM (can identify tree types), also check detected_objects
        ml_trees = ml_objects.get('trees', {})
        llm_trees = llm_objects.get('trees', {})
        llm_tree_info = llm_detected.get('trees', {})
        tree_count = max(
            ml_trees.get('total_count', 0),
            llm_trees.get('total_count', 0),
            llm_tree_info.get('count', 0) if isinstance(llm_tree_info, dict) else 0,
        )
        tree_types = llm_trees.get('types', ml_trees.get('types', []))
        if not tree_types and isinstance(llm_tree_info, dict) and llm_tree_info.get('types'):
            tree_types = [{'tree_type': t, 'count': tree_count} for t in llm_tree_info['types']]
        merged['trees'] = {
            'total_count': tree_count,
            'types': tree_types,
            'density': llm_trees.get('density', ml_trees.get('density', 'unknown'))
        }
        
        # Other objects: prefer LLM (more categories)
        merged['objects'] = llm_objects.get('objects', ml_objects.get('objects', []))
        merged['people'] = llm_objects.get('people', ml_objects.get('people', []))
        merged['plants'] = llm_objects.get('plants', ml_objects.get('plants', []))
        merged['text_detected'] = llm_objects.get('text_detected', [])
        
        # Buildings (LLM can detect, ML cannot)
        merged['buildings'] = llm_objects.get('buildings', [])
        merged['vehicles'] = llm_objects.get('vehicles', ml_objects.get('vehicles', []))
        
        # Infrastructure (new category for survey mode)
        merged['infrastructure'] = llm_objects.get('infrastructure', ml_objects.get('infrastructure', []))
        
        return merged
    
    @staticmethod
    def _normalize_detected_objects(detected: Dict) -> Dict:
        """
        Normalize detected_objects: LLM sometimes returns arrays instead of 
        the expected {count, confidence, types} objects. Also filters empties.
        
        Converts: [{"count":1,"confidence":0.95,"types":["deer"]}] 
        To:       {"count":1,"confidence":0.95,"types":["deer"]}
        """
        if not detected or not isinstance(detected, dict):
            return {}
        
        normalized = {}
        for key, value in detected.items():
            if isinstance(value, list):
                if len(value) == 0:
                    continue  # Skip empty arrays
                # Array of detection objects - merge into single object
                if isinstance(value[0], dict):
                    total_count = sum(v.get('count', 0) for v in value if isinstance(v, dict))
                    max_confidence = max(
                        (v.get('confidence', 0) for v in value if isinstance(v, dict)),
                        default=0
                    )
                    all_types = []
                    for v in value:
                        if isinstance(v, dict):
                            all_types.extend(v.get('types', []))
                    if total_count > 0:
                        normalized[key] = {
                            'count': total_count,
                            'confidence': max_confidence,
                            'types': all_types if all_types else [],
                        }
                # Array might be a flat list of strings (shouldn't happen but handle it)
                elif isinstance(value[0], str):
                    normalized[key] = {
                        'count': len(value),
                        'confidence': 0.5,
                        'types': value,
                    }
            elif isinstance(value, dict):
                if value.get('count', 0) > 0:
                    normalized[key] = value
            # Skip non-dict, non-list values
        
        return normalized
    
    @staticmethod
    def _deduplicate_corrected_boxes(bounding_boxes: list, iou_threshold: float = 0.4) -> list:
        """
        After label correction, multiple boxes that pointed at the same object
        may now share the same label (e.g. two boxes both relabeled "lion").
        Remove overlapping boxes with the same label, keeping highest confidence.
        """
        if len(bounding_boxes) <= 1:
            return bounding_boxes

        sorted_boxes = sorted(bounding_boxes, key=lambda b: b.get('confidence', 0), reverse=True)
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
                # Same label after correction and overlapping -> duplicate
                if (box.get('label', '').lower() == other.get('label', '').lower()):
                    iou = AnalysisOrchestrator._calc_iou(box, other)
                    if iou > iou_threshold:
                        suppressed.add(j)

        if suppressed:
            logger.debug(f"post_correction_dedup: removed={len(suppressed)}, kept={len(keep)}")
        return keep

    @staticmethod
    def _calc_iou(box1: dict, box2: dict) -> float:
        """Calculate IoU between two bounding boxes (xmin/ymin/xmax/ymax)."""
        x1 = max(box1.get('xmin', 0), box2.get('xmin', 0))
        y1 = max(box1.get('ymin', 0), box2.get('ymin', 0))
        x2 = min(box1.get('xmax', 0), box2.get('xmax', 0))
        y2 = min(box1.get('ymax', 0), box2.get('ymax', 0))
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = max(0, box1.get('xmax', 0) - box1.get('xmin', 0)) * max(0, box1.get('ymax', 0) - box1.get('ymin', 0))
        area2 = max(0, box2.get('xmax', 0) - box2.get('xmin', 0)) * max(0, box2.get('ymax', 0) - box2.get('ymin', 0))
        union = area1 + area2 - intersection
        return intersection / union if union > 0 else 0.0

    # COCO animal/bird class names - used to treat a box as animal when correcting from LLM
    _COCO_ANIMAL_LABELS = frozenset({
        'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra',
        'giraffe', 'bird'
    })

    @staticmethod
    def _correct_bbox_labels_from_llm(
        bounding_boxes: list,
        ml_detected: Dict,
        llm_detected: Dict,
        llm_primary_objects: Dict = None
    ) -> list:
        """
        Correct ML bounding box labels using LLM's species identification.

        Example: ML labels rhinos as "cow", "horse" (COCO classes); LLM
        correctly identifies "rhinoceros". This fixes all animal bbox labels.

        Sources checked (in priority order):
        1. llm_detected (detected_objects) -> animals.types / birds.types
        2. llm_primary_objects -> animals[].species / birds[].species
        """
        if not bounding_boxes:
            return bounding_boxes

        llm_primary_objects = llm_primary_objects or {}

        # Build species map from detected_objects first, then primary_objects as fallback
        llm_species_map: Dict[str, list] = {}
        for category, po_key in [('animals', 'animals'), ('birds', 'birds')]:
            # Source 1: detected_objects.animals.types
            if llm_detected:
                llm_info = llm_detected.get(category, {})
                if isinstance(llm_info, dict) and llm_info.get('types'):
                    llm_species_map[category] = [t for t in llm_info['types'] if t]
            # Source 2 (fallback): primary_objects.animals[].species
            if category not in llm_species_map or not llm_species_map[category]:
                po_list = llm_primary_objects.get(po_key, [])
                if po_list and isinstance(po_list, list):
                    species_names = [
                        a.get('species', '') for a in po_list
                        if isinstance(a, dict) and a.get('species')
                    ]
                    if species_names:
                        llm_species_map[category] = species_names

        if not llm_species_map:
            return bounding_boxes

        logger.info(
            "bbox_label_correction",
            llm_species_map={k: v for k, v in llm_species_map.items()},
            original_labels=[b.get('label') for b in bounding_boxes],
        )

        corrected = []
        for box in bounding_boxes:
            box = dict(box)
            cat = box.get('category', '')
            label = (box.get('label') or '').lower().strip()

            is_animal = cat == 'animal' or (label in AnalysisOrchestrator._COCO_ANIMAL_LABELS and label != 'bird')
            is_bird = cat == 'bird' or label == 'bird'

            if is_animal and llm_species_map.get('animals'):
                box['label'] = llm_species_map['animals'][0].lower()
            elif is_bird and llm_species_map.get('birds'):
                box['label'] = llm_species_map['birds'][0].lower()

            corrected.append(box)

        return corrected


# Singleton orchestrator instance
_orchestrator: Optional[AnalysisOrchestrator] = None


def get_orchestrator() -> AnalysisOrchestrator:
    """Get the singleton orchestrator instance"""
    global _orchestrator
    if _orchestrator is None:
        _orchestrator = AnalysisOrchestrator()
    return _orchestrator
