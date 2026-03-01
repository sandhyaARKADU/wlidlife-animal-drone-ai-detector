"""
Environment Comparison Service
Universal service for comparing two images to detect changes in environment

Uses AnalysisOrchestrator for fallback (yolo11l + multi-provider LLM + caching).
Direct Gemini comparison uses expanded prompt with naming rules and detected_objects.
"""
import json
import re
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum

from app.observability.logging import get_logger

logger = get_logger(__name__)


class ChangeType(str, Enum):
    """Types of changes that can be detected"""
    ADDED = "added"
    REMOVED = "removed"
    MODIFIED = "modified"
    UNCHANGED = "unchanged"


class ChangeSeverity(str, Enum):
    """Severity of detected changes"""
    MINOR = "minor"
    MODERATE = "moderate"
    MAJOR = "major"
    CRITICAL = "critical"


@dataclass
class ChangeItem:
    """Represents a single change between two images"""
    type: ChangeType
    category: str
    description: str
    before_value: Optional[Any] = None
    after_value: Optional[Any] = None
    severity: ChangeSeverity = ChangeSeverity.MODERATE
    confidence: float = 0.0
    location: Optional[Dict] = None


@dataclass
class ComparisonImageAnalysis:
    """
    Analysis result for one image in a comparison.
    Duck-type compatible with DetectionResult for persistence (species, count, behavior, description, etc.).
    Includes enriched fields: detected_objects, scene_overview, scene_classification, time_of_day.
    """
    scene_summary: str
    primary_objects: Dict
    environment: Dict
    notable_features: List[str]
    ecological_assessment: str
    confidence: float
    bounding_boxes: List[Dict]
    timestamp: datetime
    detected_categories: Optional[List[str]] = None
    objects_count: Optional[int] = None
    analysis_metadata: Optional[Dict] = None
    frame_number: Optional[int] = None
    # Enriched fields for comparison/display
    detected_objects: Optional[Dict] = None
    scene_overview: Optional[str] = None
    scene_classification: Optional[str] = None
    time_of_day: Optional[str] = None

    @property
    def species(self) -> str:
        """Get primary species for backward compatibility (persistence)"""
        animals = self.primary_objects.get('animals', [])
        if animals and len(animals) > 0:
            first = animals[0]
            result = first.get('species', 'Various') if isinstance(first, dict) else str(first)
        elif self.primary_objects.get('trees', {}).get('total_count', 0) > 0:
            tree_types = self.primary_objects.get('trees', {}).get('types', [])
            if tree_types:
                first = tree_types[0]
                result = first.get('tree_type', 'Trees') if isinstance(first, dict) else str(first)
            else:
                result = 'Trees'
        else:
            other_objects = self.primary_objects.get('objects', [])
            if other_objects:
                first = other_objects[0]
                result = first.get('name', 'Objects') if isinstance(first, dict) else str(first)
            else:
                result = 'None'
        return result[:100] if len(result) > 100 else result

    @property
    def count(self) -> int:
        """Get primary object count for backward compatibility"""
        animals = self.primary_objects.get('animals', [])
        if animals and len(animals) > 0:
            first = animals[0]
            return first.get('count', 0) if isinstance(first, dict) else 1
        trees = self.primary_objects.get('trees', {})
        if isinstance(trees, dict) and trees.get('total_count', 0) > 0:
            return trees.get('total_count', 0)
        other_objects = self.primary_objects.get('objects', [])
        if other_objects:
            return sum(obj.get('count', 1) if isinstance(obj, dict) else 1 for obj in other_objects)
        return self.objects_count or 0

    @property
    def behavior(self) -> str:
        """Get behavior for backward compatibility"""
        animals = self.primary_objects.get('animals', [])
        if animals and len(animals) > 0:
            first = animals[0]
            return first.get('behavior', '') if isinstance(first, dict) else ''
        return ''

    @property
    def description(self) -> str:
        """Get description for backward compatibility"""
        return self.scene_overview or self.scene_summary


@dataclass
class ComparisonResult:
    """Result of comparing two environment analyses"""
    image1_analysis: ComparisonImageAnalysis
    image2_analysis: ComparisonImageAnalysis
    changes: List[ChangeItem] = field(default_factory=list)
    summary: str = ""
    overall_change_score: float = 0.0
    change_categories: Dict[str, int] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.utcnow)

    def _image_to_dict(self, analysis: ComparisonImageAnalysis) -> dict:
        """Serialize one image analysis to dict for API response"""
        d = {
            "scene_summary": analysis.scene_summary,
            "primary_objects": analysis.primary_objects,
            "environment": analysis.environment,
            "confidence": analysis.confidence,
            "timestamp": analysis.timestamp.isoformat() if analysis.timestamp else None,
        }
        if analysis.detected_objects is not None:
            d["detected_objects"] = analysis.detected_objects
        if analysis.scene_overview is not None:
            d["scene_overview"] = analysis.scene_overview
        if analysis.scene_classification is not None:
            d["scene_classification"] = analysis.scene_classification
        if analysis.time_of_day is not None:
            d["time_of_day"] = analysis.time_of_day
        return d

    def to_dict(self) -> dict:
        """Convert to dictionary for API response"""
        return {
            "image1": self._image_to_dict(self.image1_analysis),
            "image2": self._image_to_dict(self.image2_analysis),
            "changes": [
                {
                    "type": change.type.value,
                    "category": change.category,
                    "description": change.description,
                    "before_value": change.before_value,
                    "after_value": change.after_value,
                    "severity": change.severity.value,
                    "confidence": change.confidence,
                    "location": change.location,
                }
                for change in self.changes
            ],
            "summary": self.summary,
            "overall_change_score": self.overall_change_score,
            "change_categories": self.change_categories,
            "timestamp": self.timestamp.isoformat(),
        }


def _get_orchestrator():
    """Lazy import to avoid circular dependencies."""
    from app.core.analysis_orchestrator import get_orchestrator
    return get_orchestrator()


def _analysis_result_to_comparison_image(r) -> ComparisonImageAnalysis:
    """Convert AnalysisResult from orchestrator to ComparisonImageAnalysis."""
    from app.core.analysis_orchestrator import AnalysisResult
    return ComparisonImageAnalysis(
        scene_summary=r.scene_summary,
        primary_objects=r.primary_objects,
        environment=r.environment or {},
        notable_features=getattr(r, 'notable_features', []) or [],
        ecological_assessment=getattr(r, 'ecological_assessment', '') or '',
        confidence=r.confidence,
        bounding_boxes=getattr(r, 'bounding_boxes', []) or [],
        timestamp=r.timestamp or datetime.utcnow(),
        detected_categories=getattr(r, 'detected_categories', None),
        objects_count=getattr(r, 'objects_count', None),
        analysis_metadata=getattr(r, 'analysis_metadata', None),
        detected_objects=getattr(r, 'detected_objects', None),
        scene_overview=getattr(r, 'scene_overview', None),
        scene_classification=getattr(r, 'scene_classification', None),
        time_of_day=getattr(r, 'time_of_day', None),
    )


class EnvironmentComparisonService:
    """Service for comparing environment analyses between two images"""

    def __init__(self):
        self._init_gemini()

    def _init_gemini(self):
        """Initialize Gemini client for direct comparison"""
        import os
        from google import genai
        from google.genai import types

        self.api_key = os.getenv('GEMINI_API_KEY')
        self.model_name = os.getenv('GEMINI_MODEL', 'gemini-2.0-flash')
        self.client = genai.Client(api_key=self.api_key)
        self.types = types

    def compare_images(
        self,
        image1_data: bytes,
        image2_data: bytes,
        label1: str = "Before",
        label2: str = "After",
        options: Optional[Any] = None
    ) -> ComparisonResult:
        """
        Compare two images and detect changes using AI.
        Tries direct Gemini comparison first; on failure uses AnalysisOrchestrator (yolo11l + multi-provider LLM + cache).
        """
        try:
            comparison_result = self._direct_ai_comparison(
                image1_data, image2_data, label1, label2
            )
            return comparison_result
        except Exception as e:
            logger.warning(f"direct_comparison_failed_fallback_orchestrator: {str(e)}")
            orchestrator = _get_orchestrator()
            from app.core.analysis_orchestrator import AnalysisOptions
            opts = options or AnalysisOptions()
            analysis1 = orchestrator.analyze(image1_data, opts)
            analysis2 = orchestrator.analyze(image2_data, opts)
            return self._compare_analyses(
                _analysis_result_to_comparison_image(analysis1),
                _analysis_result_to_comparison_image(analysis2),
                label1,
                label2
            )

    def _detect_mime_type(self, image_data: bytes) -> str:
        """Detect image MIME type from magic bytes"""
        if image_data[:4] == b'\x89PNG':
            return "image/png"
        elif image_data[:2] == b'\xff\xd8':
            return "image/jpeg"
        elif image_data[:4] == b'RIFF' and image_data[8:12] == b'WEBP':
            return "image/webp"
        return "image/jpeg"

    def _direct_ai_comparison(
        self,
        image1_data: bytes,
        image2_data: bytes,
        label1: str,
        label2: str
    ) -> ComparisonResult:
        """Use AI to directly compare two images with expanded prompt and detected_objects."""
        prompt = self._build_comparison_prompt(label1, label2)

        mime1 = self._detect_mime_type(image1_data)
        mime2 = self._detect_mime_type(image2_data)

        response = self.client.models.generate_content(
            model=self.model_name,
            contents=[
                prompt,
                self.types.Part.from_bytes(data=image1_data, mime_type=mime1),
                self.types.Part.from_bytes(data=image2_data, mime_type=mime2)
            ],
            config=self.types.GenerateContentConfig(
                response_mime_type="application/json"
            )
        )

        response_text = response.text.strip()
        if response_text.startswith('```json'):
            response_text = response_text[7:]
        if response_text.startswith('```'):
            response_text = response_text[3:]
        if response_text.endswith('```'):
            response_text = response_text[:-3]
        response_text = response_text.strip()

        try:
            result = json.loads(response_text)
        except json.JSONDecodeError:
            json_match = re.search(r'\{[\s\S]*\}', response_text)
            if json_match:
                result = json.loads(json_match.group())
            else:
                raise Exception("Failed to parse comparison result")

        changes = []
        for change_data in result.get('changes', []):
            change_type = ChangeType.MODIFIED
            if change_data.get('type') == 'added':
                change_type = ChangeType.ADDED
            elif change_data.get('type') == 'removed':
                change_type = ChangeType.REMOVED

            severity = ChangeSeverity.MODERATE
            sev_str = change_data.get('severity', 'moderate').lower()
            if sev_str == 'minor':
                severity = ChangeSeverity.MINOR
            elif sev_str == 'major':
                severity = ChangeSeverity.MAJOR
            elif sev_str == 'critical':
                severity = ChangeSeverity.CRITICAL

            changes.append(ChangeItem(
                type=change_type,
                category=change_data.get('category', 'other'),
                description=change_data.get('description', ''),
                before_value=change_data.get('before_value'),
                after_value=change_data.get('after_value'),
                severity=severity,
                confidence=change_data.get('confidence', 0.8)
            ))

        image1_data_parsed = result.get('image1', {})
        image2_data_parsed = result.get('image2', {})

        analysis1 = self._parse_image_analysis_from_direct(image1_data_parsed, 'image1')
        analysis2 = self._parse_image_analysis_from_direct(image2_data_parsed, 'image2')

        change_categories = {}
        for change in changes:
            change_categories[change.category] = change_categories.get(change.category, 0) + 1

        return ComparisonResult(
            image1_analysis=analysis1,
            image2_analysis=analysis2,
            changes=changes,
            summary=result.get('summary', ''),
            overall_change_score=float(result.get('overall_change_score', 0.0)),
            change_categories=change_categories,
            timestamp=datetime.utcnow()
        )

    def _build_comparison_prompt(self, label1: str, label2: str) -> str:
        """Build comparison prompt with naming rules and expanded change categories."""
        return f"""You are an expert image analyst. Compare these two images and identify ALL differences.

IMAGE 1 ({label1}): The first image
IMAGE 2 ({label2}): The second image

CRITICAL NAMING RULES (use exactly these terms in your output):
- People: say "people" (e.g., "3 people") not "person(s)"
- Animals: use specific species names (e.g., deer, elephant, lion, sheep, dog)
- Birds: use specific names (e.g., eagle, crow, sparrow, seagull)
- Trees/vegetation: use types (e.g., oak, palm, pine, mangrove, grass, crops)
- Water: ocean, river, lake, pond, stream, beach, coastline, wetland
- Places: forest, desert, snow, farmland, city, village, stadium, factory, road, building
- Buildings: building, house, factory, stadium, bridge, etc.

Analyze BOTH images carefully. Look for changes in:
1. People (count, location, activity)
2. Animals and birds (species, counts)
3. Trees and vegetation (type, density, color)
4. Water (presence, type, extent)
5. Snow/ice (presence, extent)
6. Desert/arid (terrain, vegetation)
7. Buildings and infrastructure (roads, bridges, structures)
8. Agriculture (crops, farmland)
9. Environment (terrain, weather, season, time of day)
10. Objects, vehicles, lighting, atmosphere

For EACH image you MUST provide:
- scene_summary: Brief description of the scene
- scene_overview: One paragraph overview
- scene_classification: One or two words (e.g., forest, urban, coastal)
- time_of_day: dawn, morning, midday, afternoon, golden_hour, evening, dusk, or night
- detected_objects: Object with keys for each category present. Each value is {{ "count": number, "confidence": 0.0-1.0, "types": ["specific", "names"] }}. Use keys like: people, animals, birds, trees, water_bodies, buildings, vehicles, roads, vegetation, snow_areas, deserts, agriculture_fields, etc. Use the SAME naming as in the rules above.
- primary_objects: For compatibility use animals (list of {{species, count}}), trees ({{total_count, types}}), objects (list) as needed.

Return valid JSON only, with this structure:
{{
    "image1": {{
        "scene_summary": "string",
        "scene_overview": "string",
        "scene_classification": "string",
        "time_of_day": "string",
        "detected_objects": {{ "people": {{"count": 0, "confidence": 0.9, "types": []}}, "animals": {{}}, ... }},
        "primary_objects": {{ "animals": [], "trees": {{}}, "objects": [] }}
    }},
    "image2": {{ ... same structure ... }},
    "are_images_different": true/false,
    "overall_change_score": 0.0 to 1.0 (1.0 = completely different),
    "changes": [
        {{
            "type": "added|removed|modified",
            "category": "people|animals|birds|vegetation|water|snow|desert|buildings|roads|infrastructure|vehicles|agriculture|environment|lighting|other",
            "description": "Clear description of the change",
            "before_value": "What was in image 1",
            "after_value": "What is in image 2",
            "severity": "minor|moderate|major|critical",
            "confidence": 0.0 to 1.0
        }}
    ],
    "summary": "Overall summary of the differences"
}}

Be thorough. If the images show different animals, locations, or scenes, that is a MAJOR or CRITICAL change.
If the images appear to be completely different scenes, the change score should be close to 1.0."""

    def _parse_image_analysis_from_direct(self, data: dict, source: str) -> ComparisonImageAnalysis:
        """Build ComparisonImageAnalysis from direct AI comparison JSON."""
        if not data:
            data = {}
        primary = data.get('primary_objects', {})
        if not primary or not isinstance(primary, dict):
            primary = {'animals': [], 'trees': {}, 'objects': []}
        env = data.get('environment', {})
        if not isinstance(env, dict):
            env = {}
        return ComparisonImageAnalysis(
            scene_summary=data.get('scene_summary', ''),
            primary_objects=primary,
            environment=env,
            notable_features=data.get('notable_features', []),
            ecological_assessment=data.get('ecological_assessment', ''),
            confidence=float(data.get('confidence', 0.8)),
            bounding_boxes=data.get('bounding_boxes', []),
            timestamp=datetime.utcnow(),
            detected_categories=data.get('detected_categories'),
            objects_count=data.get('objects_count'),
            analysis_metadata={'source': 'comparison', 'image': source},
            detected_objects=data.get('detected_objects'),
            scene_overview=data.get('scene_overview'),
            scene_classification=data.get('scene_classification'),
            time_of_day=data.get('time_of_day'),
        )

    def compare_analyses(
        self,
        analysis1: ComparisonImageAnalysis,
        analysis2: ComparisonImageAnalysis,
        label1: str = "Before",
        label2: str = "After"
    ) -> ComparisonResult:
        """Compare two already-analyzed images."""
        return self._compare_analyses(analysis1, analysis2, label1, label2)

    def _compare_analyses(
        self,
        analysis1: ComparisonImageAnalysis,
        analysis2: ComparisonImageAnalysis,
        label1: str,
        label2: str
    ) -> ComparisonResult:
        """Internal method to compare two analyses."""
        changes: List[ChangeItem] = []

        changes.extend(self._compare_primary_objects(
            analysis1.primary_objects,
            analysis2.primary_objects
        ))
        changes.extend(self._compare_environment(
            analysis1.environment,
            analysis2.environment
        ))
        changes.extend(self._compare_features(
            analysis1.notable_features,
            analysis2.notable_features
        ))

        change_score = self._calculate_change_score(changes)
        summary = self._generate_summary(changes, change_score, label1, label2)

        change_categories = {}
        for change in changes:
            change_categories[change.category] = change_categories.get(change.category, 0) + 1

        return ComparisonResult(
            image1_analysis=analysis1,
            image2_analysis=analysis2,
            changes=changes,
            summary=summary,
            overall_change_score=change_score,
            change_categories=change_categories,
            timestamp=datetime.utcnow()
        )

    def _compare_primary_objects(
        self,
        objects1: Dict,
        objects2: Dict
    ) -> List[ChangeItem]:
        """Compare primary objects between two analyses."""
        changes: List[ChangeItem] = []

        animals1 = objects1.get('animals', [])
        animals2 = objects2.get('animals', [])
        species1 = {a.get('species', ''): a.get('count', 0) for a in animals1}
        species2 = {a.get('species', ''): a.get('count', 0) for a in animals2}
        all_species = set(species1.keys()) | set(species2.keys())

        for species in all_species:
            count1 = species1.get(species, 0)
            count2 = species2.get(species, 0)
            if count1 != count2:
                change_type = ChangeType.ADDED if count2 > count1 else ChangeType.REMOVED
                diff = abs(count2 - count1)
                severity = ChangeSeverity.MINOR
                if diff > 10:
                    severity = ChangeSeverity.CRITICAL
                elif diff > 5:
                    severity = ChangeSeverity.MAJOR
                elif diff > 2:
                    severity = ChangeSeverity.MODERATE
                changes.append(ChangeItem(
                    type=change_type,
                    category="wildlife",
                    description=f"{species} count changed from {count1} to {count2} ({'+' if count2 > count1 else '-'}{diff})",
                    before_value=count1,
                    after_value=count2,
                    severity=severity,
                    confidence=0.8
                ))

        trees1 = objects1.get('trees', {})
        trees2 = objects2.get('trees', {})
        count1 = trees1.get('total_count', 0)
        count2 = trees2.get('total_count', 0)
        if count1 != count2:
            diff = abs(count2 - count1)
            percent_change = (diff / count1 * 100) if count1 > 0 else 100
            severity = ChangeSeverity.MINOR
            if percent_change > 50:
                severity = ChangeSeverity.CRITICAL
            elif percent_change > 25:
                severity = ChangeSeverity.MAJOR
            elif percent_change > 10:
                severity = ChangeSeverity.MODERATE
            changes.append(ChangeItem(
                type=ChangeType.MODIFIED,
                category="vegetation",
                description=f"Tree count changed from {count1} to {count2} ({percent_change:.1f}% change)",
                before_value=count1,
                after_value=count2,
                severity=severity,
                confidence=0.85
            ))

        density1 = trees1.get('density', '')
        density2 = trees2.get('density', '')
        if density1 != density2:
            changes.append(ChangeItem(
                type=ChangeType.MODIFIED,
                category="vegetation",
                description=f"Vegetation density changed from {density1} to {density2}",
                before_value=density1,
                after_value=density2,
                severity=ChangeSeverity.MODERATE,
                confidence=0.75
            ))
        return changes

    def _compare_environment(
        self,
        env1: Dict,
        env2: Dict
    ) -> List[ChangeItem]:
        """Compare environment features between two analyses."""
        changes: List[ChangeItem] = []

        water1 = env1.get('water_bodies', [])
        water2 = env2.get('water_bodies', [])
        if len(water1) != len(water2):
            changes.append(ChangeItem(
                type=ChangeType.MODIFIED,
                category="water",
                description=f"Number of water bodies changed from {len(water1)} to {len(water2)}",
                before_value=len(water1),
                after_value=len(water2),
                severity=ChangeSeverity.MODERATE,
                confidence=0.7
            ))

        terrain1 = env1.get('terrain_type', '')
        terrain2 = env2.get('terrain_type', '')
        if terrain1 != terrain2 and terrain1 and terrain2:
            changes.append(ChangeItem(
                type=ChangeType.MODIFIED,
                category="terrain",
                description=f"Terrain type changed from {terrain1} to {terrain2}",
                before_value=terrain1,
                after_value=terrain2,
                severity=ChangeSeverity.MAJOR,
                confidence=0.8
            ))

        coverage1 = env1.get('vegetation_coverage', '')
        coverage2 = env2.get('vegetation_coverage', '')
        if coverage1 != coverage2 and coverage1 and coverage2:
            changes.append(ChangeItem(
                type=ChangeType.MODIFIED,
                category="vegetation",
                description=f"Vegetation coverage changed from {coverage1} to {coverage2}",
                before_value=coverage1,
                after_value=coverage2,
                severity=ChangeSeverity.MODERATE,
                confidence=0.75
            ))
        return changes

    def _compare_features(
        self,
        features1: List[str],
        features2: List[str]
    ) -> List[ChangeItem]:
        """Compare notable features between two analyses."""
        changes: List[ChangeItem] = []
        features1_set = set(features1 or [])
        features2_set = set(features2 or [])

        for feature in features2_set - features1_set:
            changes.append(ChangeItem(
                type=ChangeType.ADDED,
                category="infrastructure",
                description=f"New feature detected: {feature}",
                after_value=feature,
                severity=ChangeSeverity.MODERATE,
                confidence=0.7
            ))
        for feature in features1_set - features2_set:
            changes.append(ChangeItem(
                type=ChangeType.REMOVED,
                category="infrastructure",
                description=f"Feature no longer visible: {feature}",
                before_value=feature,
                severity=ChangeSeverity.MODERATE,
                confidence=0.7
            ))
        return changes

    def _calculate_change_score(self, changes: List[ChangeItem]) -> float:
        """Calculate overall change score (0-1)."""
        if not changes:
            return 0.0
        severity_weights = {
            ChangeSeverity.MINOR: 0.1,
            ChangeSeverity.MODERATE: 0.3,
            ChangeSeverity.MAJOR: 0.6,
            ChangeSeverity.CRITICAL: 1.0,
        }
        total_weight = sum(severity_weights.get(change.severity, 0.3) for change in changes)
        max_possible = len(changes) * 1.0
        return min(total_weight / max_possible if max_possible > 0 else 0, 1.0)

    def _generate_summary(
        self,
        changes: List[ChangeItem],
        change_score: float,
        label1: str,
        label2: str
    ) -> str:
        """Generate human-readable summary of changes."""
        if not changes:
            return f"No significant changes detected between {label1} and {label2} images."

        total_changes = len(changes)
        critical = sum(1 for c in changes if c.severity == ChangeSeverity.CRITICAL)
        major = sum(1 for c in changes if c.severity == ChangeSeverity.MAJOR)
        summary_parts = [
            f"Comparison between {label1} and {label2} images detected {total_changes} change(s)."
        ]
        if critical > 0:
            summary_parts.append(f"{critical} critical change(s) detected.")
        if major > 0:
            summary_parts.append(f"{major} major change(s) detected.")
        categories = {}
        for change in changes:
            categories[change.category] = categories.get(change.category, 0) + 1
        if categories:
            category_list = ", ".join(f"{count} {cat}" for cat, count in categories.items())
            summary_parts.append(f"Changes by category: {category_list}.")
        if change_score > 0.7:
            summary_parts.append("Significant environmental changes detected.")
        elif change_score > 0.4:
            summary_parts.append("Moderate environmental changes detected.")
        else:
            summary_parts.append("Minor environmental changes detected.")
        return " ".join(summary_parts)
