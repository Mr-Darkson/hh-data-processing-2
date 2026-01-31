"""
Реестр моделей для управления версиями и загрузкой обученных моделей.
"""

import joblib
import yaml
from pathlib import Path
from typing import Dict, List, Optional, Any
import os
from datetime import datetime


class ModelRegistry:
    """
    Реестр для управления версиями моделей.
    """
    
    def __init__(self, resources_dir: str = "resources"):
        """
        Инициализация реестра.
        
        Args:
            resources_dir: Путь к директории с ресурсами
        """
        self.resources_dir = Path(resources_dir)
        self.models_dir = self.resources_dir / "models"
        self.scalers_dir = self.resources_dir / "scalers"
        self.metadata_dir = self.resources_dir / "metadata"
        
        # Создаем директории при необходимости
        for directory in [self.models_dir, self.scalers_dir, self.metadata_dir]:
            directory.mkdir(parents=True, exist_ok=True)
    
    def register_model(
        self,
        model,
        feature_scaler,
        target_scaler,
        model_name: str,
        metrics: Dict[str, Any],
        input_shape: tuple,
        model_type: str = None
    ) -> str:
        """
        Регистрирует новую модель в реестре.
        
        Args:
            model: Обученная модель
            feature_scaler: Скейлер для признаков
            target_scaler: Скейлер для целевой переменной
            model_name: Имя модели
            metrics: Метрики модели
            input_shape: Форма входных данных
            model_type: Тип модели
            
        Returns:
            Версия зарегистрированной модели
        """
        # Генерируем версию
        version = self._generate_version(model_name)
        
        # Сохраняем модель
        model_path = self.models_dir / f"{model_name}_{version}.joblib"
        joblib.dump(model, model_path)
        
        # Сохраняем скейлеры
        feature_scaler_path = self.scalers_dir / f"feature_scaler_{version}.joblib"
        joblib.dump(feature_scaler, feature_scaler_path)
        
        target_scaler_path = self.scalers_dir / f"target_scaler_{version}.joblib"
        joblib.dump(target_scaler, target_scaler_path)
        
        # Создаем метаданные
        metadata = {
            'model_name': model_name,
            'version': version,
            'created_at': datetime.now().isoformat(),
            'input_shape': list(input_shape),  # Преобразуем tuple в list для YAML
            'n_features': input_shape[1] if len(input_shape) > 1 else input_shape[0],
            'model_type': model_type or type(model).__name__,
            'metrics': metrics,
            'paths': {
                'model': str(model_path),
                'feature_scaler': str(feature_scaler_path),
                'target_scaler': str(target_scaler_path)
            }
        }
        
        # Сохраняем метаданные
        metadata_path = self.metadata_dir / f"model_info_{version}.yaml"
        with open(metadata_path, 'w', encoding='utf-8') as f:
            yaml.dump(metadata, f, default_flow_style=False, allow_unicode=True)
        
        # Обновляем ссылку на последнюю версию
        self._update_latest_link(model_name, version)
        
        # Обновляем индекс моделей
        self._update_model_index(model_name, version, metadata)
        
        return version
    
    def load_model(self, model_name: str, version: str = "latest") -> Dict[str, Any]:
        """
        Загружает модель по имени и версии.
        
        Args:
            model_name: Имя модели
            version: Версия модели или 'latest'
            
        Returns:
            Словарь с моделью и артефактами
        """
        if version == "latest":
            version = self._get_latest_version(model_name)
        
        # Загружаем метаданные
        metadata_path = self.metadata_dir / f"model_info_{version}.yaml"
        if not metadata_path.exists():
            raise FileNotFoundError(f"Метаданные для модели {model_name} версии {version} не найдены")
        
        with open(metadata_path, 'r', encoding='utf-8') as f:
            metadata = yaml.safe_load(f)
        
        # Загружаем модель
        model_path = Path(metadata['paths']['model'])
        if not model_path.exists():
            raise FileNotFoundError(f"Модель не найдена: {model_path}")
        
        model = joblib.load(model_path)
        
        # Загружаем скейлеры
        feature_scaler_path = Path(metadata['paths']['feature_scaler'])
        target_scaler_path = Path(metadata['paths']['target_scaler'])
        
        feature_scaler = joblib.load(feature_scaler_path) if feature_scaler_path.exists() else None
        target_scaler = joblib.load(target_scaler_path) if target_scaler_path.exists() else None
        
        return {
            'model': model,
            'feature_scaler': feature_scaler,
            'target_scaler': target_scaler,
            'metadata': metadata
        }
    
    def list_models(self) -> List[Dict[str, Any]]:
        """
        Возвращает список всех зарегистрированных моделей.
        
        Returns:
            Список метаданных моделей
        """
        models = []
        
        # Загружаем индекс
        index_path = self.metadata_dir / "model_index.yaml"
        if index_path.exists():
            with open(index_path, 'r', encoding='utf-8') as f:
                index = yaml.safe_load(f) or {}
            
            for model_name, versions in index.items():
                for version_info in versions.values():
                    models.append(version_info)
        
        # Сортируем по дате создания (новые сначала)
        return sorted(models, key=lambda x: x['created_at'], reverse=True)
    
    def get_model_info(self, model_name: str, version: str = "latest") -> Optional[Dict[str, Any]]:
        """
        Возвращает информацию о модели.
        
        Args:
            model_name: Имя модели
            version: Версия модели
            
        Returns:
            Метаданные модели или None
        """
        if version == "latest":
            try:
                version = self._get_latest_version(model_name)
            except ValueError:
                return None
        
        metadata_path = self.metadata_dir / f"model_info_{version}.yaml"
        if not metadata_path.exists():
            return None
        
        with open(metadata_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    
    def delete_model(self, model_name: str, version: str) -> bool:
        """
        Удаляет модель из реестра.
        
        Args:
            model_name: Имя модели
            version: Версия модели
            
        Returns:
            True если удаление успешно
        """
        try:
            # Получаем информацию о модели
            model_info = self.get_model_info(model_name, version)
            if not model_info:
                return False
            
            # Удаляем файлы
            paths_to_delete = [
                Path(model_info['paths']['model']),
                Path(model_info['paths']['feature_scaler']),
                Path(model_info['paths']['target_scaler']),
                self.metadata_dir / f"model_info_{version}.yaml"
            ]
            
            for path in paths_to_delete:
                if path.exists():
                    path.unlink()
            
            # Обновляем индекс
            self._remove_from_index(model_name, version)
            
            # Если удалена последняя версия, обновляем ссылку
            try:
                if version == self._get_latest_version(model_name):
                    self._update_latest_link_after_deletion(model_name)
            except ValueError:
                # Если не осталось версий, удаляем симлинк
                latest_path = self.models_dir / f"{model_name}_latest.joblib"
                if latest_path.exists():
                    latest_path.unlink()
            
            return True
            
        except Exception as e:
            print(f"Ошибка при удалении модели: {e}")
            return False
    
    def _generate_version(self, model_name: str) -> str:
        """
        Генерирует уникальную версию для модели.
        
        Returns:
            Строка версии
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        version = f"v1_{timestamp}"
        
        # Проверяем уникальность
        counter = 1
        while (self.metadata_dir / f"model_info_{version}.yaml").exists():
            version = f"v1_{timestamp}_{counter}"
            counter += 1
        
        return version
    
    def _update_latest_link(self, model_name: str, version: str):
        """
        Обновляет ссылку на последнюю версию модели.
        """
        latest_path = self.models_dir / f"{model_name}_latest.joblib"
        
        # Удаляем старый симлинк если существует
        if latest_path.exists():
            latest_path.unlink()
        
        # Создаем новый симлинк или копируем файл (для Windows)
        model_path = self.models_dir / f"{model_name}_{version}.joblib"
        
        try:
            # Пробуем создать симлинк (работает на Unix и Windows с правами администратора)
            latest_path.symlink_to(model_path.name)
        except (OSError, NotImplementedError):
            # Для Windows без прав администратора копируем файл
            import shutil
            shutil.copy2(model_path, latest_path)
    
    def _update_model_index(self, model_name: str, version: str, metadata: Dict[str, Any]):
        """
        Обновляет индекс моделей.
        """
        index_path = self.metadata_dir / "model_index.yaml"
        
        if index_path.exists():
            with open(index_path, 'r', encoding='utf-8') as f:
                index = yaml.safe_load(f) or {}
        else:
            index = {}
        
        if model_name not in index:
            index[model_name] = {}
        
        index[model_name][version] = {
            'version': version,
            'created_at': metadata['created_at'],
            'model_type': metadata['model_type'],
            'metrics': metadata['metrics'],
            'n_features': metadata['n_features']
        }
        
        with open(index_path, 'w', encoding='utf-8') as f:
            yaml.dump(index, f, default_flow_style=False, allow_unicode=True)
    
    def _remove_from_index(self, model_name: str, version: str):
        """
        Удаляет модель из индекса.
        """
        index_path = self.metadata_dir / "model_index.yaml"
        
        if not index_path.exists():
            return
        
        with open(index_path, 'r', encoding='utf-8') as f:
            index = yaml.safe_load(f) or {}
        
        if model_name in index and version in index[model_name]:
            del index[model_name][version]
            
            # Если у модели не осталось версий, удаляем запись
            if not index[model_name]:
                del index[model_name]
        
        with open(index_path, 'w', encoding='utf-8') as f:
            yaml.dump(index, f, default_flow_style=False, allow_unicode=True)
    
    def _get_latest_version(self, model_name: str) -> str:
        """
        Возвращает последнюю версию модели.
        """
        index_path = self.metadata_dir / "model_index.yaml"
        
        if not index_path.exists():
            raise ValueError(f"Модель {model_name} не найдена в реестре")
        
        with open(index_path, 'r', encoding='utf-8') as f:
            index = yaml.safe_load(f) or {}
        
        if model_name not in index or not index[model_name]:
            raise ValueError(f"Модель {model_name} не найдена в реестре")
        
        # Возвращаем самую новую версию (по timestamp в имени)
        versions = list(index[model_name].keys())
        
        # Извлекаем timestamp из версии: v1_YYYYMMDD_HHMMSS или v1_YYYYMMDD_HHMMSS_N
        def extract_timestamp(version_str):
            parts = version_str.split('_')
            if len(parts) >= 3:
                date_part = parts[1]  # YYYYMMDD
                time_part = parts[2]  # HHMMSS или HHMMSS_N
                return date_part + time_part.split('_')[0]  # YYYYMMDDHHMMSS
            return version_str
        
        # Сортируем по timestamp (новые версии имеют больший timestamp)
        versions_sorted = sorted(versions, key=extract_timestamp, reverse=True)
        return versions_sorted[0]
    
    def _update_latest_link_after_deletion(self, model_name: str):
        """
        Обновляет ссылку на последнюю версию после удаления.
        """
        try:
            latest_version = self._get_latest_version(model_name)
            self._update_latest_link(model_name, latest_version)
        except ValueError:
            # Если не осталось версий, удаляем симлинк
            latest_path = self.models_dir / f"{model_name}_latest.joblib"
            if latest_path.exists():
                latest_path.unlink()


# Синглтон для глобального доступа
_model_registry = None

def get_model_registry(resources_dir: str = "resources") -> ModelRegistry:
    """
    Возвращает глобальный экземпляр реестра моделей.
    
    Args:
        resources_dir: Путь к директории с ресурсами
        
    Returns:
        Экземпляр ModelRegistry
    """
    global _model_registry
    if _model_registry is None:
        _model_registry = ModelRegistry(resources_dir)
    return _model_registry