"""
Класс для обучения регрессионной модели.
"""

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge, Lasso
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from typing import Dict, Any, Tuple, List
import warnings
warnings.filterwarnings('ignore')

from .model_registry import get_model_registry


class ModelTrainer:
    """Класс для обучения и оценки регрессионных моделей."""
    
    def __init__(self, logger=None, config: Dict[str, Any] = None):
        """
        Инициализация тренера моделей.
        
        Args:
            logger: Логгер для записи событий
            config: Конфигурация обучения
        """
        self.logger = logger
        self.config = config or {}
        self.registry = get_model_registry()
        
    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        test_size: float = 0.2,
        model_name: str = "salary_predictor"
    ) -> Dict[str, Any]:
        """
        Обучает модель на предоставленных данных.
        
        Args:
            X: Признаки
            y: Целевая переменная (зарплата)
            test_size: Доля тестовой выборки
            model_name: Имя модели
            
        Returns:
            Словарь с информацией о модели
        """
        if self.logger:
            self.logger.info("Начало обучения модели")
            self.logger.info(f"Размер данных: X={X.shape}, y={y.shape}")
        
        # Используем test_size из конфига или из аргументов
        test_size = self.config.get('model', {}).get('test_size', test_size)
        random_state = self.config.get('model', {}).get('random_state', 42)
        
        # Удаляем строки с NaN в целевой переменной
        valid_mask = ~np.isnan(y)
        X_clean = X[valid_mask]
        y_clean = y[valid_mask]
        
        if self.logger:
            removed = len(X) - len(X_clean)
            self.logger.info(f"Удалено строк с NaN: {removed}")
            self.logger.info(f"После очистки: X={X_clean.shape}, y={y_clean.shape}")
        
        # Разделяем данные
        X_train, X_test, y_train, y_test = train_test_split(
            X_clean, y_clean, test_size=test_size, random_state=random_state
        )
        
        if self.logger:
            self.logger.info(f"Разделение данных: train={X_train.shape}, test={X_test.shape}")
        
        # Масштабируем признаки (из конфига)
        scaling_config = self.config.get('scaling', {})
        feature_scaling = scaling_config.get('features', 'robust')
        
        if feature_scaling == 'robust':
            feature_scaler = RobustScaler()
        elif feature_scaling == 'standard':
            feature_scaler = StandardScaler()
        else:
            feature_scaler = None
        
        if feature_scaler is not None:
            X_train_scaled = feature_scaler.fit_transform(X_train)
            X_test_scaled = feature_scaler.transform(X_test)
        else:
            X_train_scaled = X_train
            X_test_scaled = X_test
            feature_scaler = None  # Для сохранения None в реестре
        
        # Масштабируем целевую переменную (из конфига)
        target_scaling = scaling_config.get('target', 'standard')
        
        if target_scaling == 'standard':
            target_scaler = StandardScaler()
        elif target_scaling == 'robust':
            target_scaler = RobustScaler()
        else:
            target_scaler = None
        
        if target_scaler is not None:
            y_train_scaled = target_scaler.fit_transform(y_train.reshape(-1, 1)).flatten()
        else:
            y_train_scaled = y_train
            target_scaler = None  # Для сохранения None в реестре
        
        # Получаем список моделей для обучения из конфига
        models_to_try = self.config.get('training', {}).get('models_to_try', ['random_forest'])
        
        if self.logger:
            self.logger.info(f"Будут обучены модели: {models_to_try}")
        
        # Обучаем и оцениваем модели
        best_model = None
        best_metrics = None
        best_model_name = None
        
        for model_type in models_to_try:
            if self.logger:
                self.logger.info(f"Обучение модели: {model_type}")
            
            try:
                model = self._create_model(model_type)
                if model is None:
                    continue
                
                # Обучаем модель
                if target_scaler is not None:
                    model.fit(X_train_scaled, y_train_scaled)
                else:
                    model.fit(X_train_scaled, y_train)
                
                # Оцениваем модель
                metrics = self._evaluate_model(
                    model, 
                    X_train_scaled, X_test_scaled,
                    y_train, y_test,
                    target_scaler
                )
                
                # Проверяем, лучшая ли это модель
                if best_model is None or metrics['test_r2'] > best_metrics['test_r2']:
                    best_model = model
                    best_metrics = metrics
                    best_model_name = model_type
                    
                if self.logger:
                    self.logger.info(f"  {model_type}: R²={metrics['test_r2']:.3f}, MAE={metrics['test_mae']:,.0f}")
                    
            except Exception as e:
                if self.logger:
                    self.logger.warning(f"Ошибка при обучении {model_type}: {e}")
        
        if best_model is None:
            raise RuntimeError("Не удалось обучить ни одну модель")
        
        if self.logger:
            self.logger.info(f"Лучшая модель: {best_model_name} с R²={best_metrics['test_r2']:.3f}")
            self.logger.info(f"Метрики модели:")
            self.logger.info(f"  R² на тесте: {best_metrics['test_r2']:.3f}")
            self.logger.info(f"  MAE на тесте: {best_metrics['test_mae']:,.0f} руб.")
            self.logger.info(f"  MAPE: {best_metrics['test_mape']:.1f}%")
        
        # Регистрируем модель в реестре
        version = self.registry.register_model(
            model=best_model,
            feature_scaler=feature_scaler,
            target_scaler=target_scaler,
            model_name=model_name,
            metrics=best_metrics,
            input_shape=X_clean.shape,
            model_type=type(best_model).__name__
        )
        
        # Возвращаем информацию о модели
        model_info = {
            'model_name': model_name,
            'version': version,
            'metrics': best_metrics,
            'input_shape': X_clean.shape,
            'best_model_type': best_model_name
        }
        
        if self.logger:
            self.logger.info(f"Модель зарегистрирована: {model_name} версия {version}")
        
        return model_info
    
    def _create_model(self, model_type: str):
        """Создает модель на основе типа и конфигурации."""
        config = self.config.get(model_type, {})
        
        if model_type == 'random_forest':
            return RandomForestRegressor(
                n_estimators=config.get('n_estimators', 100),
                max_depth=config.get('max_depth', 20),
                min_samples_split=config.get('min_samples_split', 10),
                min_samples_leaf=config.get('min_samples_leaf', 5),
                random_state=config.get('random_state', 42),
                n_jobs=config.get('n_jobs', -1)
            )
        
        elif model_type == 'gradient_boosting':
            return GradientBoostingRegressor(
                n_estimators=config.get('n_estimators', 100),
                learning_rate=config.get('learning_rate', 0.1),
                max_depth=config.get('max_depth', 5),
                random_state=config.get('random_state', 42)
            )
        
        elif model_type == 'ridge':
            return Ridge(
                alpha=config.get('alpha', 1.0),
                random_state=config.get('random_state', 42)
            )
        
        elif model_type == 'lasso':
            return Lasso(
                alpha=config.get('alpha', 0.1),
                max_iter=config.get('max_iter', 5000),
                random_state=config.get('random_state', 42)
            )
        
        return None
    
    def _evaluate_model(self, model, X_train_scaled, X_test_scaled, y_train, y_test, target_scaler):
        """Оценивает метрики модели."""
        # Предсказания на обучающей выборке
        if target_scaler is not None:
            y_train_pred_scaled = model.predict(X_train_scaled)
            y_train_pred = target_scaler.inverse_transform(
                y_train_pred_scaled.reshape(-1, 1)
            ).flatten()
        else:
            y_train_pred = model.predict(X_train_scaled)
        
        # Предсказания на тестовой выборке
        if target_scaler is not None:
            y_test_pred_scaled = model.predict(X_test_scaled)
            y_test_pred = target_scaler.inverse_transform(
                y_test_pred_scaled.reshape(-1, 1)
            ).flatten()
        else:
            y_test_pred = model.predict(X_test_scaled)
        
        # Вычисляем метрики
        metrics = {
            'train_mae': float(mean_absolute_error(y_train, y_train_pred)),
            'train_rmse': float(np.sqrt(mean_squared_error(y_train, y_train_pred))),
            'train_r2': float(r2_score(y_train, y_train_pred)),
            
            'test_mae': float(mean_absolute_error(y_test, y_test_pred)),
            'test_rmse': float(np.sqrt(mean_squared_error(y_test, y_test_pred))),
            'test_r2': float(r2_score(y_test, y_test_pred)),
        }
        
        # Вычисляем MAPE (избегаем деления на 0)
        with np.errstate(divide='ignore', invalid='ignore'):
            mape = np.mean(np.abs((y_test - y_test_pred) / np.where(y_test != 0, y_test, 1))) * 100
        metrics['test_mape'] = float(mape)
        
        return metrics