#!/usr/bin/env python3
"""
ИНТЕРФЕЙС ДЛЯ ВТОРОЙ ЛАБЫ
Использование: python app.py путь/к/x_data.npy
"""

import argparse
import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.model import SalaryPredictor


def main():
    parser = argparse.ArgumentParser(
        description="Предсказание зарплат на основе обученной модели"
    )
    parser.add_argument(
        "x_data_path",
        type=str,
        help="Путь к файлу X_data.npy с признаками"
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="salary_predictor",
        help="Имя модели (по умолчанию: salary_predictor)"
    )
    parser.add_argument(
        "--model-version",
        type=str,
        default="latest",
        help="Версия модели или 'latest' (по умолчанию: latest)"
    )
    
    args = parser.parse_args()
    
    # Проверяем файл
    if not Path(args.x_data_path).exists():
        print(f"❌ Ошибка: файл '{args.x_data_path}' не найден!")
        sys.exit(1)
    
    try:
        print(f"🔍 Загрузка данных из: {args.x_data_path}")
        
        # Загружаем данные
        X = np.load(args.x_data_path)
        print(f"✅ Загружено {len(X)} образцов с {X.shape[1]} признаками")
        
        # Создаем предсказатель
        print(f"🤖 Загрузка модели: {args.model_name} версия {args.model_version}")
        predictor = SalaryPredictor(
            model_name=args.model_name,
            version=args.model_version
        )
        
        # Делаем предсказания
        print("🎯 Выполнение предсказаний...")
        predictions = predictor.predict(X)
        
        # Выводим результаты
        print("\n" + "=" * 60)
        print("📊 ПРЕДСКАЗАННЫЕ ЗАРПЛАТЫ (в рублях):")
        print("=" * 60)
        
        for i, pred in enumerate(predictions[:20], 1):
            print(f"{i:4d}. {pred:,.0f} руб.")
        
        if len(predictions) > 20:
            print(f"\n... и еще {len(predictions) - 20} предсказаний")
        
        # Сохраняем в файл
        output_path = Path(args.x_data_path).parent / "predictions.csv"
        np.savetxt(output_path, predictions, delimiter=",", fmt="%.0f")
        
        # Статистика
        print(f"\n📈 Статистика предсказаний:")
        print(f"   Средняя зарплата: {predictions.mean():,.0f} руб.")
        print(f"   Медианная зарплата: {np.median(predictions):,.0f} руб.")
        print(f"   Минимальная: {predictions.min():,.0f} руб.")
        print(f"   Максимальная: {predictions.max():,.0f} руб.")
        print(f"   Стандартное отклонение: {predictions.std():,.0f} руб.")
        
        print(f"\n💾 Все предсказания сохранены в: {output_path}")
        
        # Информация о модели
        model_info = predictor.get_model_info()
        print(f"\n🤖 Использованная модель:")
        print(f"   Имя: {model_info['model_name']}")
        print(f"   Версия: {model_info['version']}")
        print(f"   Дата создания: {model_info['created_at'][:10]}")
        print(f"   Метрики R² на тесте: {predictor.get_metrics().get('test_r2', 'N/A'):.3f}")
        
    except Exception as e:
        print(f"\n❌ Ошибка: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()