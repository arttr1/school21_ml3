# Оценка качества моделей

Проект посвящён изучению методов валидации моделей машинного обучения, оптимизации гиперпараметров и отбора признаков.

## Датасет

[Two Sigma Connect: Rental Listing Inquiries](https://www.kaggle.com/competitions/two-sigma-connect-rental-listing-inquiries/data)

## Задания

### 1. Ответы на вопросы
- Что такое leave-one-out? Ограничения и преимущества.
- Как работают Grid Search, Randomized Grid Search и Bayesian optimization?
- Классификация методов отбора признаков. Как работают Pearson и Chi2. Как работает Lasso. Permutation importance. SHAP.

### 2. Предобработка данных
- Загрузить данные (train.json, test.json)
- Создать признаки: 'Elevator', 'HardwoodFloors', 'CatsAllowed', 'DogsAllowed', 'Doorman', 'Dishwasher', 'NoFee', 'LaundryinBuilding', 'FitnessCenter', 'Pre-War', 'LaundryinUnit', 'RoofDeck', 'OutdoorSpace', 'DiningRoom', 'HighSpeedInternet', 'Balcony', 'SwimmingPool', 'LaundryInBuilding', 'NewConstruction', 'Terrace'

### 3. Реализация методов разбиения
- Случайное разбиение на 2 части (train/test) с параметром test_size
- Случайное разбиение на 3 части (train/validation/test) с параметрами validation_size и test_size
- Разбиение по дате на 2 части с параметром date_split
- Разбиение по дате на 3 части с параметрами validation_date и test_date
- Сделать разбиение детерминированным (random_state)

### 4. Реализация кросс-валидации
- K-Fold (параметр k)
- Group K-Fold (параметры k и group_field)
- Stratified K-Fold (параметры k и stratify_field)
- Time Series Split (параметры k и date_field)

### 5. Сравнение кросс-валидации
- Применить все реализованные методы к датасету
- Применить соответствующие методы из sklearn
- Сравнить распределения признаков между кастомной реализацией и sklearn
- Сравнить все схемы валидации, выбрать лучшую

### 6. Отбор признаков
- Lasso с нормализованными признаками, разбиение 60/20/20
- Отбор по весам модели, сравнение качества на top-10 признаках
- Отбор по nan-отношению и корреляции, сравнение качества
- Permutation importance, сравнение качества
- SHAP, сравнение качества
- Сравнение методов по скорости, метрикам и стабильности

### 7. Оптимизация гиперпараметров
- Grid Search и Random Search для alpha и l1_ratio (ElasticNet)
- Найти лучшую комбинацию параметров
- Обучить модель с лучшими параметрами
- Optuna для ElasticNet с cross-validation
- Сравнить подходы

---

## Что было реализовано

### ml3_lib.py
- `clear_features()` — извлечение признаков из колонки features
- `train_test_val_split()` — случайное разбиение на train/validation/test
- `data_train_test_split()` — разбиение по дате на train/validation/test
- `KFold` — K-Fold кросс-валидация
- `StratifiedKFold` — стратифицированная K-Fold
- `GroupKFold` — Group K-Fold для группировки по полю
- `TimeSeriesSplit` — разбиение для временных рядов
- `compare_splits()` — сравнение индексов разбиений с sklearn
- `evaluate_model()` — оценка модели (MAE, RMSE, R2)
- `manual_grid_search()` — Grid Search для ElasticNet
- `manual_random_search()` — Random Search для ElasticNet

### ml3.ipynb
- Загрузка и предобработка данных
- Создание бинарных признаков из колонки features
- Фильтрация выбросов по цене и количеству комнат
- Сравнение реализованных методов кросс-валидации с sklearn
- Визуализация распределений признаков на разных фолдах
- Отбор признаков методами: веса Lasso, корреляция, permutation importance, SHAP
- Сравнение качества моделей с разными наборами признаков
- Grid Search, Random Search и Optuna для оптимизации ElasticNet
