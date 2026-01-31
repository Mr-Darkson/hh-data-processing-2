"""
Класс для загрузки модели и выполнения предсказаний.
"""

import numpy as np
from typing import Union, List, Dict
import warnings
import joblib
from pathlib import Path

from .model_registry import get_model_registry

warnings.filterwarnings('ignore')


class SalaryPredictor:
    """Класс для предсказания зарплат с использованием обученной модели."""
    
    def __init__(self, model_name: str = "salary_predictor", version: str = "latest"):
        """
        Инициализация предсказателя.
        
        Args:
            model_name: Имя модели для загрузки
            version: Версия модели или 'latest'
        """
        self.model_name = model_name
        self.version = version
        self.registry = get_model_registry()
        self.model = None
        self.feature_scaler = None
        self.target_scaler = None
        self.metadata = None
        
        self._load_model()
    
    def _load_model(self):
        """Загружает модель и связанные артефакты."""
        try:
            model_data = self.registry.load_model(self.model_name, self.version)
            
            self.model = model_data['model']
            self.feature_scaler = model_data['feature_scaler']
            self.target_scaler = model_data['target_scaler']
            self.metadata = model_data['metadata']
            
            print(f"✅ Модель загружена: {self.model_name} версия {self.metadata['version']}")
            
        except Exception as e:
            raise RuntimeError(f"Не удалось загрузить модель: {e}")
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Выполняет предсказание зарплат.
        
        Args:
            X: Массив признаков формы (n_samples, n_features)
            
        Returns:
            Массив предсказанных зарплат в рублях
        """
        if self.model is None:
            raise ValueError("Модель не загружена")
        
        if self.metadata is None:
            raise ValueError("Метаданные модели не загружены")
        
        # Проверяем размерность
        if len(X.shape) != 2:
            raise ValueError(f"Ожидается 2D массив, получен {len(X.shape)}D")
        
        # Проверяем количество признаков
        expected_features = self.metadata['n_features']
        if X.shape[1] != expected_features:
            raise ValueError(
                f"Ожидается {expected_features} признаков, получено {X.shape[1]}. "
                f"Возможно, данные были обработаны другой версией пайплайна."
            )
        
        # Масштабируем признаки
        if self.feature_scaler is not None:
            X_scaled = self.feature_scaler.transform(X)
        else:
            X_scaled = X
        
        # Выполняем предсказание
        predictions_scaled = self.model.predict(X_scaled)
        
        # Преобразуем обратно из масштабированного вида
        if self.target_scaler is not None:
            predictions = self.target_scaler.inverse_transform(
                predictions_scaled.reshape(-1, 1)
            ).flatten()
        else:
            predictions = predictions_scaled
        
        # Убеждаемся, что все значения положительные
        predictions = np.maximum(predictions, 0)
        
        return predictions
    
    def predict_batch(self, file_path: str) -> np.ndarray:
        """
        Загружает данные из файла и выполняет предсказание.
        
        Args:
            file_path: Путь к файлу .npy
            
        Returns:
            Массив предсказаний
        """
        X = np.load(file_path)
        return self.predict(X)
    
    def get_model_info(self) -> Dict:
        """
        Возвращает информацию о загруженной модели.
        
        Returns:
            Словарь с метаданными модели
        """
        if self.metadata is None:
            raise ValueError("Метаданные модели не загружены")
        return self.metadata
    
    def get_metrics(self) -> Dict:
        """
        Возвращает метрики модели.
        
        Returns:
            Словарь с метриками
        """
        if self.metadata is None:
            raise ValueError("Метаданные модели не загружены")
        return self.metadata.get('metrics', {})