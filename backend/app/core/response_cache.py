"""
Response Cache - Redis-based caching for analysis results.

Caches analysis results by image content hash + options to avoid
re-analyzing identical images. Saves LLM API costs significantly.

Usage:
    cache = AnalysisCache()
    
    # Check cache
    result = cache.get(cache_key)
    if result:
        return result  # Cache hit - no LLM API call needed
    
    # Perform analysis...
    result = orchestrator.analyze(image_data, options)
    
    # Store in cache
    cache.set(cache_key, result)
"""
import json
from typing import Optional
from datetime import datetime

from app.observability.logging import get_logger

logger = get_logger(__name__)

# Default TTL: 1 hour (in seconds)
DEFAULT_CACHE_TTL = 3600


class AnalysisCache:
    """
    Redis-backed cache for analysis results.
    
    Falls back gracefully if Redis is not available - the application
    works without caching, just without the cost/latency savings.
    """
    
    def __init__(self, ttl: int = DEFAULT_CACHE_TTL):
        """
        Initialize cache.
        
        Args:
            ttl: Time-to-live for cache entries in seconds (default: 1 hour)
        """
        self.ttl = ttl
        self._redis = None
        self._available = None
    
    @property
    def redis(self):
        """Lazy-load Redis connection"""
        if self._redis is None:
            try:
                import redis
                from config import settings
                self._redis = redis.from_url(
                    settings.REDIS_URL,
                    decode_responses=True,
                    socket_connect_timeout=2,
                    socket_timeout=2,
                )
                # Test connection
                self._redis.ping()
                self._available = True
                logger.info("analysis_cache_connected - ttl=%s", self.ttl)
            except Exception as e:
                logger.debug("analysis_cache_not_available - error=%s", str(e))
                self._available = False
                self._redis = None
        return self._redis
    
    @property
    def is_available(self) -> bool:
        """Check if cache is available"""
        if self._available is None:
            _ = self.redis  # Trigger connection attempt
        return self._available or False
    
    def get(self, cache_key: str) -> Optional[dict]:
        """
        Get cached analysis result.
        
        Args:
            cache_key: Cache key (content hash + options hash)
            
        Returns:
            Cached AnalysisResult as dict, or None if not found
        """
        if not self.is_available:
            return None
        
        try:
            data = self.redis.get(cache_key)
            if data:
                result_dict = json.loads(data)
                # Reconstruct AnalysisResult from cached dict
                from app.core.analysis_orchestrator import AnalysisResult
                from app.core.decision_engine import AnalysisMethod
                
                result = AnalysisResult(
                    id=result_dict['id'],
                    scene_overview=result_dict.get('scene_overview', ''),
                    time_of_day=result_dict.get('time_of_day', 'unknown'),
                    lighting_conditions=result_dict.get('lighting_conditions', 'unknown'),
                    scene_explanation=result_dict.get('scene_explanation', ''),
                    detected_objects=result_dict.get('detected_objects', {}),
                    anomalies_detected=result_dict.get('anomalies_detected', []),
                    scene_brief=result_dict.get('scene_brief', ''),
                    scene_classification=result_dict.get('scene_classification', ''),
                    scene_summary=result_dict.get('scene_summary', ''),
                    high_confidence_counts=result_dict.get('high_confidence_counts', {}),
                    primary_objects=result_dict.get('primary_objects', {}),
                    environment=result_dict.get('environment', {}),
                    notable_features=result_dict.get('notable_features', []),
                    ecological_assessment=result_dict.get('ecological_assessment', ''),
                    confidence=result_dict.get('confidence', 0.0),
                    bounding_boxes=result_dict.get('bounding_boxes', []),
                    detected_categories=result_dict.get('detected_categories', []),
                    objects_count=result_dict.get('objects_count', 0),
                    analysis_method=AnalysisMethod(result_dict.get('analysis_method', 'llm')),
                    image_info=None,
                    analysis_metadata={
                        **result_dict.get('analysis_metadata', {}),
                        'cached': True,
                    },
                    timestamp=datetime.fromisoformat(result_dict['timestamp']) if result_dict.get('timestamp') else datetime.utcnow(),
                )
                return result
        except Exception as e:
            logger.debug("cache_get_error - key=%s, error=%s", cache_key[:20], str(e))
        
        return None
    
    def set(self, cache_key: str, result) -> bool:
        """
        Cache an analysis result.
        
        Args:
            cache_key: Cache key
            result: AnalysisResult object
            
        Returns:
            True if cached successfully
        """
        if not self.is_available:
            return False
        
        try:
            result_dict = result.to_dict()
            data = json.dumps(result_dict, default=str)
            self.redis.setex(cache_key, self.ttl, data)
            logger.debug("cache_set - key=%s", cache_key[:20])
            return True
        except Exception as e:
            logger.debug("cache_set_error - key=%s, error=%s", cache_key[:20], str(e))
            return False
    
    def invalidate(self, cache_key: str) -> bool:
        """Remove a specific cache entry"""
        if not self.is_available:
            return False
        try:
            return bool(self.redis.delete(cache_key))
        except Exception:
            return False
    
    def clear_all(self) -> int:
        """Clear all analysis cache entries. Returns count of deleted keys."""
        if not self.is_available:
            return 0
        try:
            keys = self.redis.keys("analysis:*")
            if keys:
                return self.redis.delete(*keys)
            return 0
        except Exception:
            return 0
    
    def stats(self) -> dict:
        """Get cache statistics"""
        if not self.is_available:
            return {"available": False}
        try:
            keys = self.redis.keys("analysis:*")
            info = self.redis.info("memory")
            return {
                "available": True,
                "cached_entries": len(keys),
                "ttl_seconds": self.ttl,
                "memory_used_bytes": info.get("used_memory", 0),
            }
        except Exception:
            return {"available": True, "error": "stats_unavailable"}
