"""
Model Manager - Handles loading and managing ML models
Supports YOLO11 and other ML models
"""
import os
from typing import Dict, Optional, Any
from pathlib import Path

from app.observability.logging import get_logger

logger = get_logger(__name__)


class ModelManager:
    """Manages ML model loading and caching"""
    
    _instance: Optional['ModelManager'] = None
    
    def __new__(cls, *args, **kwargs):
        """Singleton pattern for model manager"""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self, models_dir: str = None):
        """
        Initialize model manager.
        
        Args:
            models_dir: Directory containing model files
        """
        if self._initialized:
            return
            
        self.models_dir = models_dir or os.path.join(
            os.path.dirname(__file__), 
            '..', '..', '..', 'ml_models'
        )
        self.models_dir = os.path.abspath(self.models_dir)
        
        # Ensure models directory exists
        os.makedirs(self.models_dir, exist_ok=True)
        
        # Model cache
        self._models: Dict[str, Any] = {}
        
        # Available models configuration
        self.available_models = {
            'yolo11n': {
                'name': 'YOLO11 Nano',
                'file': 'yolo11n.pt',
                'type': 'detection',
                'description': 'Fastest YOLO11 model, good for real-time',
                'classes': 80,
                'speed': 'fast',
                'accuracy': 'low'
            },
            'yolo11s': {
                'name': 'YOLO11 Small',
                'file': 'yolo11s.pt',
                'type': 'detection',
                'description': 'Balanced speed and accuracy',
                'classes': 80,
                'speed': 'fast',
                'accuracy': 'medium'
            },
            'yolo11m': {
                'name': 'YOLO11 Medium',
                'file': 'yolo11m.pt',
                'type': 'detection',
                'description': 'Good accuracy for most use cases',
                'classes': 80,
                'speed': 'medium',
                'accuracy': 'high'
            },
            'yolo11l': {
                'name': 'YOLO11 Large',
                'file': 'yolo11l.pt',
                'type': 'detection',
                'description': 'High accuracy model',
                'classes': 80,
                'speed': 'slow',
                'accuracy': 'very_high'
            },
            'yolo11x': {
                'name': 'YOLO11 Extra Large',
                'file': 'yolo11x.pt',
                'type': 'detection',
                'description': 'Highest accuracy, slower',
                'classes': 80,
                'speed': 'very_slow',
                'accuracy': 'highest'
            },
        }
        
        # Default model - use large for best accuracy (upgraded from medium)
        self.default_model = 'yolo11l'
        self._initialized = True
    
    def get_model(self, model_name: str = None) -> Any:
        """
        Get a loaded model, loading if necessary.
        
        Args:
            model_name: Name of model to load
        
        Returns:
            Loaded model instance
        """
        model_name = model_name or self.default_model
        
        if model_name in self._models:
            return self._models[model_name]
        
        model = self._load_model(model_name)
        self._models[model_name] = model
        return model
    
    def _load_model(self, model_name: str) -> Any:
        """
        Load a model from disk or download if not present.
        
        Args:
            model_name: Name of model to load
        
        Returns:
            Loaded model instance
        """
        try:
            from ultralytics import YOLO
        except ImportError:
            raise ImportError("ultralytics not installed. Run: pip install ultralytics")
        
        if model_name not in self.available_models:
            raise ValueError(f"Unknown model: {model_name}. Available: {list(self.available_models.keys())}")
        
        model_config = self.available_models[model_name]
        model_path = os.path.join(self.models_dir, model_config['file'])
        
        # If model file doesn't exist, YOLO will download it
        if not os.path.exists(model_path):
            logger.info("model_downloading - model=%s, file=%s", model_name, model_config['file'])
            # Use just the model name - ultralytics will handle download
            model = YOLO(model_config['file'])
        else:
            model = YOLO(model_path)
        
        logger.info("model_loaded - model=%s, path=%s", model_config['name'], model_path)
        return model
    
    def get_models_info(self) -> Dict:
        """Get information about available models"""
        loaded = list(self._models.keys())
        return {
            'available_models': self.available_models,
            'loaded_models': loaded,
            'default_model': self.default_model,
            'models_directory': self.models_dir
        }
    
    def get_model_for_speed(self, prefer_speed: bool = False) -> str:
        """
        Get best model name based on speed preference.
        
        Args:
            prefer_speed: If True, return fastest model
            
        Returns:
            Model name
        """
        if prefer_speed:
            return 'yolo11n'
        return self.default_model
    
    def unload_model(self, model_name: str) -> bool:
        """
        Unload a model from memory.
        
        Args:
            model_name: Name of model to unload
        
        Returns:
            True if model was unloaded
        """
        if model_name in self._models:
            del self._models[model_name]
            return True
        return False
    
    def unload_all(self):
        """Unload all models from memory"""
        self._models.clear()


# Singleton instance getter
def get_model_manager() -> ModelManager:
    """Get the singleton ModelManager instance"""
    return ModelManager()
