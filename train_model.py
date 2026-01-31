#!/usr/bin/env python3
"""
ОБУЧЕНИЕ МОДЕЛИ ДЛЯ ВТОРОЙ ЛАБЫ
"""

import argparse
import numpy as np
from pathlib import Path
import sys
import yaml

sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.model import ModelTrainer
from src.utils.logger import setup_logger


def load_config():
    """Загружает конфигурацию из файла."""
    config_path = Path(__file__).parent / "config.yaml"
    if config_path.exists():
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    return {}


def main():
    parser = argparse.ArgumentParser(
        description="Обучение регрессионной модели для предсказания зарплат"
    )
    parser.add_argument(
        "--x-data",
        type=str,
        required=True,
        help="Путь к файлу с признаками (X_data.npy)"
    )
    parser.add_argument(
        "--y-data", 
        type=str,
        required=True,
        help="Путь к файлу с целевыми значениями (y_data.npy)"
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="salary_predictor",
        help="Имя модели (по умолчанию: salary_predictor)"
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Доля тестовой выборки (по умолчанию: 0.2)"
    )
    
    args = parser.parse_args()
    
    # Настройка логирования
    logger = setup_logger()
    
    try:
        print("🔍 Загрузка конфигурации...")
        config = load_config()
        
        print("📊 Загрузка данных...")
        X = np.load(args.x_data)
        y = np.load(args.y_data)
        print(f"✅ Данные загружены. X: {X.shape}, y: {y.shape}")
        
        # Создаем тренер
        trainer = ModelTrainer(logger=logger, config=config)
        
        # Обучаем модель
        print("🤖 Обучение модели...")
        model_info = trainer.train(
            X=X,
            y=y,
            test_size=args.test_size,
            model_name=args.model_name
        )
        
        # Выводим результаты
        print("\n" + "✅" * 30)
        print("✅ МОДЕЛЬ УСПЕШНО ОБУЧЕНА!")
        print("✅" * 30)
        
        print(f"\n📊 Результаты обучения:")
        print(f"   Модель: {model_info['model_name']}")
        print(f"   Версия: {model_info['version']}")
        print(f"   Признаков: {model_info['input_shape'][1]}")
        print(f"   Образцов: {model_info['input_shape'][0]}")
        
        metrics = model_info['metrics']
        print(f"\n📈 Метрики качества:")
        print(f"   R² на тесте: {metrics['test_r2']:.3f}")
        print(f"   MAE на тесте: {metrics['test_mae']:,.0f} руб.")
        print(f"   RMSE на тесте: {metrics['test_rmse']:,.0f} руб.")
        print(f"   MAPE: {metrics['test_mape']:.1f}%")
        
        print(f"\n💾 Модель сохранена в: resources/models/")
        print(f"   Имя файла: {model_info['model_name']}_{model_info['version']}.joblib")
        
        # Сохраняем информацию о модели
        info_path = Path("model_training_info.txt")
        with open(info_path, 'w', encoding='utf-8') as f:
            f.write(f"Модель: {model_info['model_name']}\n")
            f.write(f"Версия: {model_info['version']}\n")
            f.write(f"Дата обучения: {model_info['version'].split('_')[-1]}\n")
            f.write(f"Количество признаков: {model_info['input_shape'][1]}\n")
            f.write(f"Количество образцов: {model_info['input_shape'][0]}\n")
            f.write(f"\nМетрики:\n")
            for key, value in metrics.items():
                f.write(f"  {key}: {value}\n")
        
        print(f"\n📝 Информация о обучении сохранена в: {info_path}")
        
    except Exception as e:
        print(f"\n❌ Ошибка: {e}")
        logger.error(f"Ошибка при обучении модели: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()