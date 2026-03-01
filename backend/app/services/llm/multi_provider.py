"""
Multi-Provider LLM Service
Unified interface for multiple LLM providers with automatic fallback
"""
import os
import json
import time
import base64
from typing import Dict, List, Optional, Any
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum

from config import settings
from app.observability.logging import get_logger

logger = get_logger(__name__)


class LLMProvider(str, Enum):
    """Available LLM providers"""
    GEMINI = "gemini"
    OPENAI = "openai"
    ANTHROPIC = "anthropic"


@dataclass
class LLMResponse:
    """Standardized LLM response"""
    success: bool
    provider: str
    content: Dict[str, Any]
    raw_response: Optional[str] = None
    error: Optional[str] = None
    latency_ms: float = 0
    tokens_used: int = 0


class BaseLLMProvider(ABC):
    """Base class for LLM providers"""
    
    @property
    @abstractmethod
    def name(self) -> str:
        pass
    
    @property
    @abstractmethod
    def is_configured(self) -> bool:
        pass
    
    @abstractmethod
    def analyze_image(
        self,
        image_data: bytes,
        prompt: str,
        schema: Optional[Dict] = None
    ) -> LLMResponse:
        pass


class GeminiProvider(BaseLLMProvider):
    """Google Gemini provider"""
    
    def __init__(self):
        self.api_key = settings.GEMINI_API_KEY
        self.model_name = settings.GEMINI_MODEL
        self._client = None
    
    @property
    def name(self) -> str:
        return "gemini"
    
    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)
    
    def _get_client(self):
        if self._client is None:
            from google import genai
            self._client = genai.Client(api_key=self.api_key)
        return self._client
    
    def analyze_image(
        self,
        image_data: bytes,
        prompt: str,
        schema: Optional[Dict] = None
    ) -> LLMResponse:
        if not self.is_configured:
            return LLMResponse(
                success=False,
                provider=self.name,
                content={},
                error="Gemini API key not configured"
            )
        
        start_time = time.time()
        
        try:
            from google import genai
            from google.genai import types
            
            client = self._get_client()
            
            config = {}
            if schema:
                config = types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=schema
                )
            
            response = client.models.generate_content(
                model=self.model_name,
                contents=[
                    prompt,
                    types.Part.from_bytes(data=image_data, mime_type="image/jpeg")
                ],
                config=config if config else None
            )
            
            latency = (time.time() - start_time) * 1000
            
            # Parse response
            try:
                content = json.loads(response.text) if schema else {"text": response.text}
            except json.JSONDecodeError:
                content = {"text": response.text}
            
            return LLMResponse(
                success=True,
                provider=self.name,
                content=content,
                raw_response=response.text,
                latency_ms=latency
            )
            
        except Exception as e:
            return LLMResponse(
                success=False,
                provider=self.name,
                content={},
                error=str(e),
                latency_ms=(time.time() - start_time) * 1000
            )


class OpenAIProvider(BaseLLMProvider):
    """OpenAI GPT-4 Vision provider"""
    
    def __init__(self):
        self.api_key = os.getenv("OPENAI_API_KEY", "")
        self.model_name = os.getenv("OPENAI_MODEL", "gpt-4o")
        self._client = None
    
    @property
    def name(self) -> str:
        return "openai"
    
    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)
    
    def _get_client(self):
        if self._client is None:
            try:
                from openai import OpenAI
                self._client = OpenAI(api_key=self.api_key)
            except ImportError:
                raise ImportError("openai package not installed")
        return self._client
    
    def analyze_image(
        self,
        image_data: bytes,
        prompt: str,
        schema: Optional[Dict] = None
    ) -> LLMResponse:
        if not self.is_configured:
            return LLMResponse(
                success=False,
                provider=self.name,
                content={},
                error="OpenAI API key not configured"
            )
        
        start_time = time.time()
        
        try:
            client = self._get_client()
            
            # Encode image as base64
            image_b64 = base64.b64encode(image_data).decode('utf-8')
            
            # Build messages
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{image_b64}",
                                "detail": "high"
                            }
                        }
                    ]
                }
            ]
            
            # Add JSON format instruction if schema provided
            response_format = None
            if schema:
                messages[0]["content"][0]["text"] += "\n\nRespond with valid JSON only."
                response_format = {"type": "json_object"}
            
            response = client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                max_tokens=4096,
                response_format=response_format
            )
            
            latency = (time.time() - start_time) * 1000
            raw_content = response.choices[0].message.content
            
            # Parse response
            try:
                content = json.loads(raw_content) if schema else {"text": raw_content}
            except json.JSONDecodeError:
                content = {"text": raw_content}
            
            tokens = response.usage.total_tokens if response.usage else 0
            
            return LLMResponse(
                success=True,
                provider=self.name,
                content=content,
                raw_response=raw_content,
                latency_ms=latency,
                tokens_used=tokens
            )
            
        except ImportError as e:
            return LLMResponse(
                success=False,
                provider=self.name,
                content={},
                error=f"OpenAI package not installed: {e}"
            )
        except Exception as e:
            return LLMResponse(
                success=False,
                provider=self.name,
                content={},
                error=str(e),
                latency_ms=(time.time() - start_time) * 1000
            )


class AnthropicProvider(BaseLLMProvider):
    """Anthropic Claude Vision provider"""
    
    def __init__(self):
        self.api_key = os.getenv("ANTHROPIC_API_KEY", "")
        self.model_name = os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022")
        self._client = None
    
    @property
    def name(self) -> str:
        return "anthropic"
    
    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)
    
    def _get_client(self):
        if self._client is None:
            try:
                import anthropic
                self._client = anthropic.Anthropic(api_key=self.api_key)
            except ImportError:
                raise ImportError("anthropic package not installed")
        return self._client
    
    def analyze_image(
        self,
        image_data: bytes,
        prompt: str,
        schema: Optional[Dict] = None
    ) -> LLMResponse:
        if not self.is_configured:
            return LLMResponse(
                success=False,
                provider=self.name,
                content={},
                error="Anthropic API key not configured"
            )
        
        start_time = time.time()
        
        try:
            client = self._get_client()
            
            # Encode image as base64
            image_b64 = base64.b64encode(image_data).decode('utf-8')
            
            # Determine media type
            media_type = "image/jpeg"
            if image_data[:8] == b'\x89PNG\r\n\x1a\n':
                media_type = "image/png"
            elif image_data[:4] == b'GIF8':
                media_type = "image/gif"
            elif image_data[:4] == b'RIFF':
                media_type = "image/webp"
            
            # Add JSON instruction if schema
            full_prompt = prompt
            if schema:
                full_prompt += "\n\nRespond with valid JSON only matching this structure."
            
            response = client.messages.create(
                model=self.model_name,
                max_tokens=4096,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": media_type,
                                    "data": image_b64,
                                },
                            },
                            {
                                "type": "text",
                                "text": full_prompt
                            }
                        ],
                    }
                ],
            )
            
            latency = (time.time() - start_time) * 1000
            raw_content = response.content[0].text
            
            # Parse response
            try:
                content = json.loads(raw_content) if schema else {"text": raw_content}
            except json.JSONDecodeError:
                content = {"text": raw_content}
            
            tokens = response.usage.input_tokens + response.usage.output_tokens if response.usage else 0
            
            return LLMResponse(
                success=True,
                provider=self.name,
                content=content,
                raw_response=raw_content,
                latency_ms=latency,
                tokens_used=tokens
            )
            
        except ImportError as e:
            return LLMResponse(
                success=False,
                provider=self.name,
                content={},
                error=f"Anthropic package not installed: {e}"
            )
        except Exception as e:
            return LLMResponse(
                success=False,
                provider=self.name,
                content={},
                error=str(e),
                latency_ms=(time.time() - start_time) * 1000
            )


class MultiProviderLLMService:
    """
    Unified LLM service with multiple provider support and automatic fallback.
    
    Usage:
        service = MultiProviderLLMService()
        result = service.analyze_image(image_data, prompt)
    """
    
    def __init__(
        self,
        primary_provider: str = "gemini",
        fallback_providers: Optional[List[str]] = None,
        enable_fallback: bool = True
    ):
        """
        Initialize multi-provider service.
        
        Args:
            primary_provider: Primary LLM provider to use
            fallback_providers: List of fallback providers in order of preference
            enable_fallback: Whether to automatically fallback on errors
        """
        self.enable_fallback = enable_fallback
        
        # Initialize providers
        self.providers: Dict[str, BaseLLMProvider] = {
            "gemini": GeminiProvider(),
            "openai": OpenAIProvider(),
            "anthropic": AnthropicProvider(),
        }
        
        # Set provider order
        self.primary = primary_provider
        self.fallback_order = fallback_providers or ["openai", "anthropic", "gemini"]
        
        # Remove primary from fallback order
        self.fallback_order = [p for p in self.fallback_order if p != self.primary]
    
    def get_configured_providers(self) -> List[str]:
        """Get list of configured providers"""
        return [name for name, provider in self.providers.items() if provider.is_configured]
    
    def analyze_image(
        self,
        image_data: bytes,
        prompt: str,
        schema: Optional[Dict] = None,
        preferred_provider: Optional[str] = None
    ) -> LLMResponse:
        """
        Analyze an image with automatic fallback.
        
        Args:
            image_data: Raw image bytes
            prompt: Analysis prompt
            schema: Optional JSON schema for structured output
            preferred_provider: Override default provider for this request
        
        Returns:
            LLMResponse with analysis results
        """
        # Build provider order
        provider_order = []
        
        if preferred_provider and preferred_provider in self.providers:
            provider_order.append(preferred_provider)
        
        provider_order.append(self.primary)
        provider_order.extend(self.fallback_order)
        
        # Remove duplicates while preserving order
        seen = set()
        provider_order = [p for p in provider_order if not (p in seen or seen.add(p))]
        
        # Try each provider
        last_error = None
        
        for provider_name in provider_order:
            provider = self.providers.get(provider_name)
            
            if not provider or not provider.is_configured:
                continue
            
            result = provider.analyze_image(image_data, prompt, schema)
            
            if result.success:
                return result
            
            last_error = result.error
            
            if not self.enable_fallback:
                break
            
            logger.warning(f"llm_provider_failed: provider={provider_name}, error={result.error}")
        
        # All providers failed
        return LLMResponse(
            success=False,
            provider="none",
            content={},
            error=f"All LLM providers failed. Last error: {last_error}"
        )
    
    def analyze_image_with_detection_prompt(
        self,
        image_data: bytes,
        sensitivity: str = "medium",
        include_text: bool = True,
        detailed: bool = True
    ) -> Dict[str, Any]:
        """
        Analyze image using standard detection prompt.
        
        This is a convenience method that uses a pre-built prompt for object detection.
        """
        prompt = self._build_detection_prompt(sensitivity, include_text, detailed)
        schema = self._get_detection_schema()
        
        result = self.analyze_image(image_data, prompt, schema)
        
        if result.success:
            return {
                "success": True,
                "provider": result.provider,
                "latency_ms": result.latency_ms,
                **result.content
            }
        else:
            return {
                "success": False,
                "provider": result.provider,
                "error": result.error,
                "scene_brief": "Analysis failed",
                "bounding_boxes": [],
                "primary_objects": {},
                "environment": {}
            }
    
    def _build_detection_prompt(
        self,
        sensitivity: str,
        include_text: bool,
        detailed: bool
    ) -> str:
        """Build a comprehensive detection prompt with clear naming instructions"""
        confidence_thresholds = {
            'low': 'Be conservative - only report objects you are highly confident about.',
            'medium': 'Report objects with reasonable confidence.',
            'high': 'Report all objects you can detect, even with lower confidence.'
        }
        
        base_prompt = f"""Analyze this image comprehensively. {confidence_thresholds.get(sensitivity, '')}

CRITICAL NAMING RULES - use specific, natural names for everything:
- People: always say "people" (plural) or "person" (singular), describe their activity
- Animals: always identify by specific species name (elephants, deer, tigers, dogs, cats, horses, etc.)
- Birds: always identify by species (eagles, parrots, pigeons, crows, flamingos, herons, etc.)
- Trees: specify type (palm trees, pine trees, oak trees, mangrove trees, etc.)
- Water: identify as river, lake, sea, ocean, pond, stream, waterfall, canal, etc.
- Buildings: identify as houses, apartments, factories, temples, churches, stadiums, hospitals, etc.
- Roads: identify as highway, road, street, path, bridge, intersection, etc.
- Landscape: identify as forest, desert, snow, mountains, beach, coastline, grassland, etc.

Detect and identify ALL objects in the image including:
- Animals (by specific species name, count, behavior)
- Birds (by specific species name, count, behavior)
- Trees and Plants (by specific type name, approximate count)
- People (count, activities - always call them "people")
- Vehicles (by specific type: cars, trucks, buses, motorcycles, boats, etc.)
- Buildings and Structures (by specific type: houses, temples, factories, stadiums, etc.)
- Water features (river, lake, sea, ocean, pond, waterfall, etc.)
- Natural landscape (forest, desert, snow, mountains, beach, coastline, etc.)
- Infrastructure (roads, bridges, power lines, railway tracks, etc.)

For each detected object, provide:
1. A specific descriptive label (e.g., "elephant" not "large animal", "palm tree" not "vegetation")
2. Your confidence level (0.0-1.0)
3. Approximate bounding box coordinates (normalized 0-1)
4. Category (animal, bird, plant, person, vehicle, building, water, landscape, infrastructure, object, text)
"""

        if include_text:
            base_prompt += "\nAlso detect any text, signs, or labels visible in the image."

        if detailed:
            base_prompt += """

Provide a detailed analysis including:
- Scene classification and description using natural, specific names
- Environmental conditions (weather, lighting, time of day)
- Ecological assessment if applicable (name specific species and vegetation types)
- Notable or unusual features
"""

        return base_prompt
    
    def _get_detection_schema(self) -> Dict:
        """Get JSON schema for detection response"""
        return {
            "type": "object",
            "properties": {
                "scene_brief": {"type": "string"},
                "scene_classification": {"type": "string"},
                "scene_summary": {"type": "string"},
                "high_confidence_counts": {
                    "type": "object",
                    "additionalProperties": {"type": "integer"}
                },
                "primary_objects": {
                    "type": "object",
                    "properties": {
                        "animals": {"type": "array"},
                        "trees": {"type": "object"},
                        "people": {"type": "array"},
                        "vehicles": {"type": "array"},
                        "buildings": {"type": "array"},
                        "objects": {"type": "array"}
                    }
                },
                "environment": {
                    "type": "object",
                    "properties": {
                        "scene_type": {"type": "string"},
                        "terrain_type": {"type": "string"},
                        "weather_conditions": {"type": "string"},
                        "time_of_day": {"type": "string"}
                    }
                },
                "notable_features": {"type": "array", "items": {"type": "string"}},
                "ecological_assessment": {"type": "string"},
                "confidence": {"type": "number"},
                "bounding_boxes": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "label": {"type": "string"},
                            "confidence": {"type": "number"},
                            "xmin": {"type": "number"},
                            "ymin": {"type": "number"},
                            "xmax": {"type": "number"},
                            "ymax": {"type": "number"},
                            "category": {"type": "string"}
                        }
                    }
                }
            }
        }


# Singleton instance
_multi_provider_service: Optional[MultiProviderLLMService] = None


def get_multi_provider_llm() -> MultiProviderLLMService:
    """Get singleton MultiProviderLLMService instance"""
    global _multi_provider_service
    if _multi_provider_service is None:
        _multi_provider_service = MultiProviderLLMService()
    return _multi_provider_service
