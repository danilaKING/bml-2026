"""Precision, recall и выбор порога на NumPy.

Положительный класс — метка 1. Прогноз положительный, если score >= t.
"""
import numpy as np


def _as_binary(y, name):
    y = np.asarray(y)
    if y.ndim != 1 or y.size == 0:
        raise ValueError(f"{name} должен быть непустым одномерным массивом")
    if not np.isin(y, [0, 1]).all():
        raise ValueError(f"{name} должен содержать только метки 0 и 1")
    return y.astype(int)


def confusion_counts(y_true, y_pred):
    """TP, FP, FN, TN для бинарных меток."""
    y_true = _as_binary(y_true, "y_true")
    y_pred = _as_binary(y_pred, "y_pred")
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true и y_pred должны иметь одинаковую длину")
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    return tp, fp, fn, tn


def _ratio(numerator, denominator):
    if denominator == 0:
        return np.nan
    return numerator / denominator


def precision_recall_f1(y_true, y_pred):
    """Precision, recall и F1 положительного класса.

    Если положительных прогнозов нет, precision не определён (NaN).
    Если положительных объектов нет, recall не определён (NaN).
    F1 определён, только когда определены оба.
    """
    tp, fp, fn, _tn = confusion_counts(y_true, y_pred)
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    if np.isnan(precision) or np.isnan(recall) or (precision + recall) == 0:
        f1 = np.nan
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return precision, recall, f1


def pr_curve(y_true, scores):
    """Кривая precision-recall при снижении порога.

    Возвращает пороги от большего score к меньшему и метрики правила
    ``score >= threshold``. Точки с одинаковым score сливаются: иначе
    порядок внутри ничьей зависел бы от сортировки, а не от порога.
    Первая точка — порог выше всех score, положительных прогнозов нет.
    """
    y_true = _as_binary(y_true, "y_true")
    scores = np.asarray(scores, dtype=float)
    if scores.shape != y_true.shape:
        raise ValueError("scores и y_true должны иметь одинаковую длину")
    if not np.isfinite(scores).all():
        raise ValueError("scores должны быть конечными")

    order = np.argsort(-scores, kind="mergesort")
    y_sorted = y_true[order]
    s_sorted = scores[order]
    tp_cum = np.cumsum(y_sorted == 1)
    fp_cum = np.cumsum(y_sorted == 0)
    distinct = np.r_[np.flatnonzero(np.diff(s_sorted)), y_sorted.size - 1]
    tp = tp_cum[distinct].astype(float)
    fp = fp_cum[distinct].astype(float)
    thresholds = s_sorted[distinct]
    positives = float(np.sum(y_true == 1))

    precision = tp / (tp + fp)
    recall = tp / positives if positives else np.full(tp.shape, np.nan)
    empty = np.array([np.inf])
    thresholds = np.r_[empty, thresholds]
    precision = np.r_[np.nan, precision]
    recall = np.r_[0.0 if positives else np.nan, recall]
    tp = np.r_[0.0, tp]
    fp = np.r_[0.0, fp]
    return thresholds, precision, recall, tp, fp


def f1_from_pr(precision, recall):
    f1 = np.full(precision.shape, np.nan, dtype=float)
    ok = np.isfinite(precision) & np.isfinite(recall) & ((precision + recall) > 0)
    f1[ok] = 2 * precision[ok] * recall[ok] / (precision[ok] + recall[ok])
    return f1


def average_precision(y_true, scores):
    """Неинтерполированная площадь под precision-recall: sum P_k * ΔR_k."""
    _thresholds, precision, recall, _tp, _fp = pr_curve(y_true, scores)
    precision = precision.copy()
    # Площадь считается только по достижимым прогнозам. Пустой прогноз
    # даёт recall = 0 и в сумму не входит.
    precision[0] = 0.0
    return float(np.sum(np.diff(recall) * precision[1:]))


def predict_at(scores, threshold):
    return (np.asarray(scores) >= threshold).astype(int)


def best_f1_threshold(y_true, scores):
    """Порог с наибольшим F1. При равенстве берётся более высокий порог."""
    thresholds, precision, recall, tp, fp = pr_curve(y_true, scores)
    f1 = f1_from_pr(precision, recall)
    if not np.isfinite(f1).any():
        raise ValueError("F1 не определён ни в одной точке")
    # thresholds идут от большего к меньшему, argmax возвращает первый максимум.
    idx = int(np.nanargmax(f1))
    return _point(idx, thresholds, precision, recall, f1, tp, fp, y_true)


def threshold_with_constraint(y_true, scores, kind, minimum):
    """Лучшая точка кривой при ограничении.

    kind='min_precision': максимальный recall среди precision >= minimum.
    kind='min_recall': максимальная precision среди recall >= minimum.
    При нескольких точках сохраняется более высокий порог.
    """
    if kind not in ("min_precision", "min_recall"):
        raise ValueError("kind должен быть min_precision или min_recall")
    thresholds, precision, recall, tp, fp = pr_curve(y_true, scores)
    f1 = f1_from_pr(precision, recall)
    if kind == "min_precision":
        mask = np.isfinite(precision) & (precision >= minimum)
        objective = recall
    else:
        mask = np.isfinite(recall) & (recall >= minimum)
        objective = precision
    if not mask.any():
        return None
    objective = np.where(mask, objective, -np.inf)
    idx = int(np.argmax(objective))
    return _point(idx, thresholds, precision, recall, f1, tp, fp, y_true)


def minimum_cost_threshold(y_true, scores, cost_fp, cost_fn):
    """Порог с минимальной ценой FP и FN. При равенстве — более высокий порог."""
    if cost_fp < 0 or cost_fn < 0:
        raise ValueError("цены ошибок должны быть неотрицательными")
    thresholds, precision, recall, tp, fp = pr_curve(y_true, scores)
    positives = float(np.sum(_as_binary(y_true, "y_true") == 1))
    fn = positives - tp
    cost = cost_fp * fp + cost_fn * fn
    idx = int(np.argmin(cost))
    f1 = f1_from_pr(precision, recall)
    point = _point(idx, thresholds, precision, recall, f1, tp, fp, y_true)
    point["cost"] = float(cost[idx])
    point["fn"] = int(fn[idx])
    return point


def _point(idx, thresholds, precision, recall, f1, tp, fp, y_true):
    positives = int(np.sum(np.asarray(y_true) == 1))
    threshold = thresholds[idx]
    return {
        "threshold": float(threshold),
        "precision": float(precision[idx]) if np.isfinite(precision[idx]) else None,
        "recall": float(recall[idx]),
        "f1": float(f1[idx]) if np.isfinite(f1[idx]) else None,
        "tp": int(tp[idx]),
        "fp": int(fp[idx]),
        "fn": int(positives - tp[idx]),
    }


def precision_from_rates(tpr, fpr, prevalence):
    """Precision при фиксированных TPR, FPR и доле положительного класса.

    precision = TPR·π / (TPR·π + FPR·(1−π)).
    """
    if not 0 <= prevalence <= 1:
        raise ValueError("prevalence должна быть от 0 до 1")
    numerator = tpr * prevalence
    denominator = numerator + fpr * (1 - prevalence)
    return _ratio(numerator, denominator)
