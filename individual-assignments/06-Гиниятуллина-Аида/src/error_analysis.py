"""Инструменты для анализа ошибочно классифицированных объектов.

Модуль не обучает модели: он берёт уже обученные классификаторы и помогает
разобраться, *почему* конкретные объекты классифицированы неверно.

Основные группы функций:

* базовые метрики и матрица ошибок (реализованы вручную, чтобы проверить
  себя по scikit-learn);
* уверенность модели в ответе и отступ между классами;
* пересечение множеств ошибок нескольких моделей;
* ближайшие соседи объекта в обучающей выборке (проверка на шум разметки);
* вклад признаков для линейной модели (для изображений — карта пикселей);
* окклюзия (зануление блоков изображения) — модель-независимый способ
  увидеть, какие участки объекта поддерживают неверный ответ.

Все функции работают с NumPy-массивами и не требуют pandas.
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Базовые метрики
# ---------------------------------------------------------------------------

def accuracy(y_true, y_pred) -> float:
    """Доля верных ответов."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true и y_pred должны иметь одинаковую форму")
    if y_true.size == 0:
        raise ValueError("Пустые массивы меток")
    return float(np.mean(y_true == y_pred))


def confusion_matrix(y_true, y_pred, labels=None) -> tuple[np.ndarray, np.ndarray]:
    """Матрица ошибок: строки — истинные классы, столбцы — предсказанные.

    Возвращает ``(матрица, метки)``. Порядок меток — как в ``labels``,
    иначе — отсортированные уникальные значения из ``y_true`` и ``y_pred``.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true и y_pred должны иметь одинаковую форму")

    if labels is None:
        labels = np.unique(np.concatenate([y_true, y_pred]))
    else:
        labels = np.asarray(labels)
    n = len(labels)
    index = {label: i for i, label in enumerate(labels)}

    matrix = np.zeros((n, n), dtype=int)
    for true_label, pred_label in zip(y_true, y_pred):
        matrix[index[true_label], index[pred_label]] += 1
    return matrix, labels


def misclassified_mask(y_pred, y_true) -> np.ndarray:
    """Булев массив: True там, где модель ошиблась."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true и y_pred должны иметь одинаковую форму")
    return y_true != y_pred


# ---------------------------------------------------------------------------
# Уверенность модели
# ---------------------------------------------------------------------------

def predicted_confidence(proba, y_pred) -> np.ndarray:
    """Вероятность, которую модель приписала своему ответу."""
    proba = np.asarray(proba)
    y_pred = np.asarray(y_pred)
    if proba.ndim != 2:
        raise ValueError("proba должна быть матрицей (объекты × классы)")
    if len(y_pred) != proba.shape[0]:
        raise ValueError("Число объектов не совпадает")
    return proba[np.arange(len(y_pred)), y_pred]


def true_class_probability(proba, y_true, classes) -> np.ndarray:
    """Вероятность истинного класса (нужны метки классов модели)."""
    proba = np.asarray(proba)
    classes = np.asarray(classes)
    y_true = np.asarray(y_true)
    positions = np.searchsorted(classes, y_true)
    if not np.all(classes[positions] == y_true):
        raise ValueError("Не все истинные метки присутствуют в classes")
    return proba[np.arange(len(y_true)), positions]


def prediction_margin(proba) -> np.ndarray:
    """Отступ: вероятность лучшего класса минус вероятность второго.

    Большой отступ — модель уверенно отделяет выбранный класс от ближайшего
    конкурента; маленький — ответ держится «на грани».
    """
    proba = np.asarray(proba)
    if proba.ndim != 2 or proba.shape[1] < 2:
        raise ValueError("Нужна матрица вероятностей минимум с двумя классами")
    ordered = np.sort(proba, axis=1)
    return ordered[:, -1] - ordered[:, -2]


def confidence_summary(model_names, predictions, probas, y_true,
                       confident_level: float = 0.9) -> list[dict]:
    """Сводка по уверенности верных и ошибочных ответов для набора моделей.

    ``predictions`` — матрица (объекты × модели), ``probas`` — список
    матриц вероятностей той же длины, что ``model_names``.
    """
    y_true = np.asarray(y_true)
    predictions = np.asarray(predictions)
    if predictions.ndim != 2:
        raise ValueError("predictions должна быть матрицей (объекты × модели)")
    if len(model_names) != predictions.shape[1]:
        raise ValueError("Число имён моделей не совпадает с числом столбцов")
    if len(probas) != len(model_names):
        raise ValueError("Нужно по одной матрице вероятностей на модель")

    rows = []
    for j, name in enumerate(model_names):
        pred = predictions[:, j]
        conf = predicted_confidence(probas[j], pred)
        wrong = pred != y_true
        rows.append({
            "model": name,
            "accuracy": float(np.mean(~wrong)),
            "n_errors": int(wrong.sum()),
            "median_confidence_correct": float(np.median(conf[~wrong])) if (~wrong).any() else float("nan"),
            "median_confidence_error": float(np.median(conf[wrong])) if wrong.any() else float("nan"),
            "share_confident_errors": float(np.mean(conf[wrong] >= confident_level)) if wrong.any() else float("nan"),
            "confident_level": confident_level,
        })
    return rows


# ---------------------------------------------------------------------------
# Пересечение ошибок нескольких моделей
# ---------------------------------------------------------------------------

def error_overlap(error_flags) -> dict:
    """Сравнить множества ошибок нескольких моделей.

    ``error_flags`` — булева матрица (объекты × модели). Возвращает словарь:

    * ``counts_by_number_of_models`` — сколько объектов ошибочны ровно у k
      моделей (индекс k, длина m + 1);
    * ``pairwise`` — сколько общих ошибок у каждой пары моделей;
    * ``jaccard`` — индекс Жаккара для каждой пары;
    * ``n_models`` и ``n_errors`` — размеры.
    """
    flags = np.asarray(error_flags, dtype=bool)
    if flags.ndim != 2:
        raise ValueError("error_flags должна быть матрицей (объекты × модели)")

    n_objects, n_models = flags.shape
    per_object = flags.sum(axis=1)
    counts = np.bincount(per_object, minlength=n_models + 1)

    pairwise = np.zeros((n_models, n_models), dtype=int)
    jaccard = np.zeros((n_models, n_models), dtype=float)
    for i in range(n_models):
        for j in range(n_models):
            both = int(np.sum(flags[:, i] & flags[:, j]))
            union = int(np.sum(flags[:, i] | flags[:, j]))
            pairwise[i, j] = both
            jaccard[i, j] = both / union if union else 0.0

    return {
        "counts_by_number_of_models": counts,
        "pairwise": pairwise,
        "jaccard": jaccard,
        "n_objects": n_objects,
        "n_models": n_models,
        "n_errors": flags.sum(axis=0).astype(int),
    }


# ---------------------------------------------------------------------------
# Ближайшие соседи
# ---------------------------------------------------------------------------

def nearest_neighbors(X_train, X_query, k: int = 5):
    """k ближайших соседей по евклидову расстоянию.

    Возвращает ``(distances, indices)`` — массивы формы
    ``(n_query, k)``, соседи упорядочены по возрастанию расстояния.
    """
    X_train = np.asarray(X_train, dtype=float)
    X_query = np.atleast_2d(np.asarray(X_query, dtype=float))
    if X_train.ndim != 2 or X_query.ndim != 2:
        raise ValueError("Матрицы должны быть двумерными")
    if X_train.shape[1] != X_query.shape[1]:
        raise ValueError("Число признаков не совпадает")
    if not 1 <= k <= len(X_train):
        raise ValueError("k должно быть от 1 до размера обучающей выборки")

    # ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a·b; так не нужно хранить
    # трёхмерный массив разностей.
    train_sq = np.sum(X_train ** 2, axis=1)[None, :]
    query_sq = np.sum(X_query ** 2, axis=1)[:, None]
    distances_sq = query_sq + train_sq - 2.0 * X_query @ X_train.T
    distances_sq = np.maximum(distances_sq, 0.0)

    order = np.argsort(distances_sq, axis=1)[:, :k]
    distances = np.sqrt(np.take_along_axis(distances_sq, order, axis=1))
    return distances, order


def majority_label(labels) -> tuple[object, int]:
    """Самый частый класс среди соседей и число его голосов."""
    labels = list(labels)
    if not labels:
        raise ValueError("Пустой список меток")
    counts: dict[object, int] = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    winner = max(counts, key=lambda label: (counts[label], -labels.index(label)))
    return winner, counts[winner]


# ---------------------------------------------------------------------------
# Вклад признаков и окклюзия
# ---------------------------------------------------------------------------

def _class_coefficients(model, class_label) -> tuple[np.ndarray, float]:
    """Весовая строка и смещение класса для линейной модели."""
    classes = np.asarray(model.classes_)
    positions = np.flatnonzero(classes == class_label)
    if len(positions) != 1:
        raise ValueError(f"Класс {class_label!r} не найден в модели")
    position = int(positions[0])

    coef = np.asarray(model.coef_)
    intercept = np.asarray(model.intercept_)
    if coef.shape[0] == 1:
        # Бинарная модель: P(1) = sigmoid(w·x + b), поэтому logit класса 1
        # равен w·x + b, а logit класса 0 принимается равным нулю.
        if position == 1:
            w = coef[0]
            b = float(intercept[0])
        else:
            w = np.zeros_like(coef[0])
            b = 0.0
    else:
        w = coef[position]
        b = float(intercept[position])
    return w, b


def linear_bias_difference(model, true_label, pred_label) -> float:
    """Разность свободных членов ``b_pred - b_true`` для двух классов."""
    _, b_true = _class_coefficients(model, true_label)
    _, b_pred = _class_coefficients(model, pred_label)
    return b_pred - b_true


def linear_contributions(model, x, true_label, pred_label, shape=None):
    """Вклад признаков в предпочтение неверного класса.

    Разность логитов раскладывается как

        f_pred(x) - f_true(x) = Σ_j (w_pred,j - w_true,j) · x_j
                                + (b_pred - b_true).

    Функция возвращает только сумму по признакам; свободный член возвращает
    :func:`linear_bias_difference`. Вместе они дают точную разность логитов.
    Положительное значение признака поддерживает ошибочный ответ,
    отрицательное — истинный.

    Для многоклассовой ``LogisticRegression`` логиты определены с точностью
    до общей константы, но их разность для двух классов корректна. Если
    ``shape`` задан (например, ``(8, 8)``), результат возвращается в этой
    форме.
    """
    x = np.asarray(x, dtype=float).ravel()
    w_true, _ = _class_coefficients(model, true_label)
    w_pred, _ = _class_coefficients(model, pred_label)
    contribution = (w_pred - w_true) * x
    if shape is not None:
        if np.prod(shape) != contribution.size:
            raise ValueError("shape не согласован с числом признаков")
        return contribution.reshape(shape)
    return contribution


def occlusion_map(model, x, target_class, image_shape, block: int = 2):
    """Карта окклюзии: насколько падает вероятность класса при занулении блока.

    Изображение разбивается на квадратные блоки ``block × block``; каждый блок
    по очереди заменяется нулями, после чего считается вероятность
    ``target_class``. Возвращается карта формы ``image_shape``: в каждом
    пикселе записано изменение вероятности ``P(до) - P(после)``. Большие
    положительные значения означают, что участок важен для выбранного класса.
    """
    x = np.asarray(x, dtype=float).ravel()
    height, width = image_shape
    if height * width != x.size:
        raise ValueError("image_shape не согласован с числом признаков")
    if height % block or width % block:
        raise ValueError("Размеры изображения должны делиться на размер блока")

    base = float(model.predict_proba(x.reshape(1, -1))[0, target_class])
    grid = np.zeros((height, width), dtype=float)

    for row in range(0, height, block):
        for col in range(0, width, block):
            occluded = x.reshape(height, width).copy()
            occluded[row:row + block, col:col + block] = 0.0
            proba = float(model.predict_proba(occluded.ravel().reshape(1, -1))[0, target_class])
            grid[row:row + block, col:col + block] = base - proba
    return grid


def top_features(contributions, feature_names, k: int = 5, absolute: bool = True):
    """k признаков с наибольшим вкладом (по модулю или по значению).

    Возвращает список пар ``(имя, вклад)``, упорядоченный по убыванию
    выбранного критерия.
    """
    contributions = np.asarray(contributions, dtype=float).ravel()
    if len(contributions) != len(feature_names):
        raise ValueError("Число имён не совпадает с числом признаков")
    order = np.argsort(np.abs(contributions) if absolute else contributions)[::-1][:k]
    return [(str(feature_names[i]), float(contributions[i])) for i in order]


# ---------------------------------------------------------------------------
# Вспомогательное
# ---------------------------------------------------------------------------

def predictions_and_probas(models: dict, X):
    """Предсказания и вероятности для словаря ``{имя: модель}``."""
    names = list(models)
    predictions = np.column_stack([models[name].predict(X) for name in names])
    probas = [models[name].predict_proba(X) for name in names]
    return names, predictions, probas


def markdown_table(headers, rows) -> str:
    """Markdown-таблица из списка заголовков и строк (для вывода в ноутбуке)."""
    header = "| " + " | ".join(str(h) for h in headers) + " |"
    separator = "|" + "|".join(["---"] * len(headers)) + "|"
    body = ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join([header, separator, *body])