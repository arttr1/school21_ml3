import pandas as pd
import numpy as np
from sklearn.linear_model import ElasticNet
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from collections import Counter
from typing import Tuple, Iterable, List, Union, Any
import re 

def clear_features(df_iterator: Iterable[pd.DataFrame]) -> List:
    """
    function for extract features names from column of DataFrame
    """
    all_features = []

    for _, row in df_iterator:
        features_str = str(row["features"])
        features_str = re.sub(r"[\[\]\'\"\s]", "", features_str)

        features = [f.strip() for f in features_str.split(",") if f.strip()]
        all_features.extend(features)
    return all_features

def train_test_val_split(
    X: pd.DataFrame,
    y: pd.DataFrame | pd.Series,
    test_size: float = 0.2,
    val_size = None,
    random_state = None,
) -> Tuple:
    """
    Randomly split data into 3 parts with parameters validation_size and test_size.
    Returns train, validation and test samples.

    if val_size == None works same as train_test_split from sklearn
    """

    if val_size is None: val_size = 0.0  


    if not (0 <= test_size < 1):
        raise ValueError("test_size must be between 0 and 1")

    if not (0 <= val_size < 1):
        raise ValueError("val_size must be between 0 and 1")

    if not (0 <= test_size + val_size < 1):
        raise ValueError(
            "test_size + val_size must be less than 1"
        )


    if random_state is not None:
        np.random.seed(random_state)
    # X = np.asarray(X)
    # y = np.asarray(y).ravel()
    n = len(X)
    indices = np.arange(n)
    np.random.shuffle(indices)

    test_n = int(n * test_size)
    val_n = int(n * val_size)

    test_indices = indices[:test_n]
    val_indices = indices[test_n : test_n + val_n + 1]
    train_indices = indices[test_n + val_n + 1:]

    def _index(obj, idx):
        if hasattr(obj, "iloc"):
            return obj.iloc[idx]
        return obj[idx]

    X_train = _index(X, train_indices)
    X_val = _index(X, val_indices)
    X_test = _index(X, test_indices)

    y_train = _index(y, train_indices)
    y_val = _index(y, val_indices)
    y_test = _index(y, test_indices)

    if not val_size: 
        return X_train, X_test, y_train, y_test 
    return X_train, X_val, X_test, y_train, y_val, y_test


def data_train_test_split(
    X: pd.DataFrame,
    y: pd.Series | pd.DataFrame,
    test_size: float = 0.2,
    val_size: float = None,
    date_col: str = None,
) -> Tuple[pd.DataFrame]:
    """
    splits data into train/val/test sets

    if val_size == None returns two datasets
    """
    
    if val_size is None: val_size = 0.0  


    if not (0 <= test_size < 1):
        raise ValueError("test_size must be between 0 and 1")

    if not (0 <= val_size < 1):
        raise ValueError("val_size must be between 0 and 1")

    if not (0 <= test_size + val_size < 1):
        raise ValueError(
            "test_size + val_size must be less than 1"
        )
    
    if date_col is not None:
        X_sorted = X.sort_values(by=date_col)
        y_sorted = y.loc[X_sorted.index]
    else:
        X_sorted = X.sort_index()
        y_sorted = y.loc[X_sorted.index]

    n = len(X_sorted)

    test_n = int(n * test_size)
    val_n = int(n * val_size)

    train_end = n - test_n - val_n
    val_end = n - test_n


    X_train = X_sorted.iloc[:train_end].copy()
    X_val = X_sorted.iloc[train_end:val_end].copy()
    X_test = X_sorted.iloc[val_end:].copy()

    y_train = y_sorted.iloc[:train_end].copy()
    y_val = y_sorted.iloc[train_end:val_end].copy()
    y_test = y_sorted.iloc[val_end:].copy()


    if val_size == 0:
        return X_train, X_test, y_train, y_test

    return X_train, X_val, X_test, y_train, y_val, y_test


class KFold():
    def __init__(self, n_splits: int = 5, shuffle: bool = False, random_state: int = None):
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state

        if self.random_state is not None:
            np.random.seed(self.random_state)

    def split(self, X: pd.DataFrame): #:Iterable[np.ndarray, np.ndarray]:
        n_samples = len(X)

        if self.n_splits >= n_samples:
            raise ValueError("n_splits must be less than n_samples")

        indices = np.arange(n_samples)

        if self.shuffle:
            np.random.shuffle(indices)

        fold_base = n_samples // self.n_splits
        extra = n_samples % self.n_splits

        start = 0

        for i in range(self.n_splits):
            test_mask = np.zeros(n_samples, dtype=bool)
            fold_size = fold_base + 1 if i < extra else fold_base
            stop = start + fold_size
            test_mask[start:stop] = True
            start = stop
            yield indices[~test_mask], indices[test_mask]

class StratifiedKFold():
    def __init__(self, n_splits: int = 5, shuffle: bool = False, random_state: int = None):
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state

        if self.random_state is not None:
            np.random.seed(self.random_state)
    
    def split(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.DataFrame | pd.Series | np.ndarray
    ):
        n_samples = len(X)

        if self.n_splits >= n_samples:
            raise ValueError("n_splits must be less than n_samples")

        y = np.asarray(y).ravel()
        classes, y_indices = np.unique(y, return_inverse=True)
        
        folds = [[] for _ in range(self.n_splits)]

        for i in range(len(classes)):
            # Получаем индексы конкретного класса
            cls_idx = np.where(y_indices == i)[0]
            
            if self.shuffle:
                np.random.shuffle(cls_idx)
            
            # Разделяем индексы класса на n_splits блоков (chunks)
            # Это поведение гораздо ближе к sklearn, чем round-robin распределение
            chunks = np.array_split(cls_idx, self.n_splits)
            
            for fold_idx in range(self.n_splits):
                folds[fold_idx].extend(chunks[fold_idx])

        # Конвертируем списки в numpy массивы
        folds = [np.array(fold) for fold in folds]

        for i in range(self.n_splits):
            test_idx = folds[i]
            # Объединяем все фолды, кроме текущего (i), для train
            train_idx = np.concatenate([folds[j] for j in range(self.n_splits) if j != i])

            yield train_idx, test_idx

# class StratifiedKFold():
#     """
#     my StratifiedKFold class
#     """
#     def __init__(self, n_splits: int = 5, shuffle: bool = False, random_state: int = None):
#         self.n_splits = n_splits
#         self.shuffle = shuffle
#         self.random_state = random_state

#         if self.random_state is not None:
#             np.random.seed(self.random_state)
    
#     def split(
#     self,
#     X: pd.DataFrame | np.ndarray,
#     y: pd.DataFrame | pd.Series | np.ndarray
# ):
#         n_samples = len(X)

#         if self.n_splits >= n_samples:
#             raise ValueError("n_splits must be less than n_samples")

#         y = np.asarray(y).ravel()

#         classes, y_indices = np.unique(y, return_inverse=True)
#         n_classes = len(classes)

#         class_indices = [np.where(y_indices == i)[0] for i in range(n_classes)]

#         if self.shuffle:
#             for idx in class_indices:
#                 np.random.shuffle(idx)

#         folds = [[] for _ in range(self.n_splits)]

#         for cls_idx in class_indices:
#             for i, sample_idx in enumerate(cls_idx):
#                 folds[i % self.n_splits].append(sample_idx)

#         folds = [np.array(fold) for fold in folds]

#         for i in range(self.n_splits):
#             test_idx = folds[i]
#             train_idx = np.concatenate([folds[j] for j in range(self.n_splits) if j != i])

#             yield train_idx, test_idx

class GroupKFold():
    def __init__(self, n_splits: int = 5):
        self.n_splits = n_splits

    def split(
        self,
        X: pd.DataFrame,
        y=None,
        groups: pd.DataFrame | np.ndarray = None
    ) -> Iterable[Tuple[np.ndarray, np.ndarray]]:

        if groups is None:
            raise ValueError("The 'groups' parameter should not be None")

        n_samples = len(X)
        indices = np.arange(n_samples)
        groups = np.asarray(groups).ravel()

        # Получаем уникальные группы и их размер (количество элементов)
        unique_groups, group_counts = np.unique(groups, return_counts=True)
        n_groups = len(unique_groups)

        if self.n_splits > n_groups:
            raise ValueError("n_splits cannot be greater than number of groups")

        # Сортируем группы по убыванию их размера, как это делает sklearn
        group_order = np.argsort(group_counts)[::-1]
        sorted_groups = unique_groups[group_order]
        sorted_counts = group_counts[group_order]

        # "Жадно" распределяем группы по фолдам, чтобы уравновесить их размеры
        fold_sizes = np.zeros(self.n_splits, dtype=int)
        groups_per_fold = [[] for _ in range(self.n_splits)]

        for group, count in zip(sorted_groups, sorted_counts):
            # Находим фолд с наименьшим текущим количеством элементов
            min_fold_idx = np.argmin(fold_sizes)
            groups_per_fold[min_fold_idx].append(group)
            fold_sizes[min_fold_idx] += count

        # Формируем train и test индексы
        for i in range(self.n_splits):
            test_groups = groups_per_fold[i]
            test_mask = np.isin(groups, test_groups)

            test_indices = indices[test_mask]
            train_indices = indices[~test_mask]

            yield train_indices, test_indices

# class GroupKFold():
    # def __init__(self, n_splits: int = 5):
    #     self.n_splits = n_splits

    # def split(
    #     self,
    #     X: pd.DataFrame,
    #     y=None,
    #     groups: pd.DataFrame | np.ndarray = None
    # ) -> Iterable[Tuple[np.ndarray, np.ndarray]]:

    #     if groups is None:
    #         raise ValueError("The 'groups' parameter should not be None")

    #     n_samples = len(X)
    #     indices = np.arange(n_samples)

    #     groups = np.asarray(groups).ravel()

    #     unique_groups = np.unique(groups)
    #     n_groups = len(unique_groups)

    #     if self.n_splits > n_groups:
    #         raise ValueError("n_splits cannot be greater than number of groups")

    #     fold_base = n_groups // self.n_splits
    #     extra = n_groups % self.n_splits

    #     start = 0
    #     group_folds = []

    #     for i in range(self.n_splits):
    #         fold_size = fold_base + 1 if i < extra else fold_base
    #         stop = start + fold_size
    #         group_folds.append(unique_groups[start:stop])
    #         start = stop

    #     for i in range(self.n_splits):
    #         test_groups = group_folds[i]

    #         test_mask = np.isin(groups, test_groups)

    #         test_indices = indices[test_mask]
    #         train_indices = indices[~test_mask]

    #         yield train_indices, test_indices

class TimeSeriesSplit():
    def __init__(self, n_splits: int = 5, date_field: str = None):
        self.n_splits = n_splits
        self.date_field = date_field

    def split(self, X: pd.DataFrame) -> Iterable[Tuple[np.ndarray, np.ndarray]]:

        if self.date_field is None:
            raise ValueError("date_field must be provided")

        X_sorted = X.sort_values(by=self.date_field)
        indices = X_sorted.index.to_numpy()

        n_samples = len(indices)

        if self.n_splits >= n_samples:
            raise ValueError("n_splits must be less than n_samples")

        test_size = n_samples // (self.n_splits + 1)

        for i in range(self.n_splits):
            train_end = test_size * (i + 1)
            test_start = train_end
            test_end = test_start + test_size

            train_indices = indices[:train_end]
            test_indices = indices[test_start:test_end]

            yield train_indices, test_indices


def compare_splits(custom_splits, sk_splits, name):
    print(f"\nСравнение индексов: {name}")
    for i, ((c_train, c_test), (s_train, s_test)) in enumerate(
        zip(custom_splits, sk_splits)
    ):
        c_train_set, s_train_set = set(c_train), set(s_train)
        c_test_set, s_test_set = set(c_test), set(s_test)

        train_match = c_train_set == s_train_set
        test_match = c_test_set == s_test_set

        if train_match and test_match:
            print(f"  Фолд {i}: Индексы совпадают 100%")
        else:
            train_intersect = len(c_train_set & s_train_set) / len(
                c_train_set | s_train_set
            )
            test_intersect = len(c_test_set & s_test_set) / len(
                c_test_set | s_test_set
            )
            print(
                f"  Фолд {i}: Train: {train_intersect:.2%}, Test: {test_intersect:.2%}"
            )

def evaluate_model(
    model: Any, 
    X_tr: pd.DataFrame | np.ndarray, 
    y_tr: pd.Series | np.ndarray, 
    X_v: pd.DataFrame | np.ndarray, 
    y_v: pd.Series | np.ndarray, 
    X_te: pd.DataFrame | np.ndarray, 
    y_te: pd.Series | np.ndarray, 
    model_name: str
) -> pd.DataFrame:
    
    metrics = {}
    for name, X_curr, y_curr in [('train', X_tr, y_tr), ('valid', X_v, y_v), ('test', X_te, y_te)]:
        preds = model.predict(X_curr)
        metrics[name] = {
            'MAE': mean_absolute_error(y_curr, preds),
            'RMSE': np.sqrt(mean_squared_error(y_curr, preds)),
            'R2': r2_score(y_curr, preds)
        }
    
    df_metrics = pd.DataFrame(metrics).T
    return df_metrics

def manual_grid_search(X_train, y_train, X_val, y_val, alphas, l1_ratios):
    """Реализация Grid Search для ElasticNet"""
    best_score = -np.inf
    best_params = {}
    
    for alpha in alphas:
        for l1_ratio in l1_ratios:
            model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, random_state=42)
            model.fit(X_train, y_train)
            val_preds = model.predict(X_val)
            score = r2_score(y_val, val_preds)
            
            if score > best_score:
                best_score = score
                best_params = {'alpha': alpha, 'l1_ratio': l1_ratio}
                
    return best_params, best_score

def manual_random_search(X_train, y_train, X_val, y_val, n_iter, alpha_range, l1_range):
    """Реализация Random Search для ElasticNet"""
    best_score = -np.inf
    best_params = {}
    
    for _ in range(n_iter):
        # Случайный выбор параметров из диапазона
        alpha = np.random.uniform(alpha_range[0], alpha_range[1])
        l1_ratio = np.random.uniform(l1_range[0], l1_range[1])
        
        model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, random_state=42)
        model.fit(X_train, y_train)
        val_preds = model.predict(X_val)
        score = r2_score(y_val, val_preds)
        
        if score > best_score:
            best_score = score
            best_params = {'alpha': alpha, 'l1_ratio': l1_ratio}
            
    return best_params, best_score