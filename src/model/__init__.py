"""
Модуль для работы с моделями машинного обучения.
"""

from .model_trainer import ModelTrainer
from .model_predictor import SalaryPredictor
from .model_registry import ModelRegistry, get_model_registry

__all__ = [
    'ModelTrainer',
    'SalaryPredictor', 
    'ModelRegistry',
    'get_model_registry'
]