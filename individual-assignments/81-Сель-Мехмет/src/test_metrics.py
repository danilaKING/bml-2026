"""Сверка precision/recall с sklearn и проверки монотонности."""
import numpy as np
from sklearn.metrics import average_precision_score, precision_score, recall_score

from metrics import (
    average_precision,
    confusion_counts,
    f1_from_pr,
    pr_curve,
    precision_from_rates,
    precision_recall_f1,
    predict_at,
)


def check_close(name, got, expected, atol=1e-12):
    if not np.isclose(got, expected, atol=atol, equal_nan=True):
        raise AssertionError(f"{name}: {got} != {expected}")


def test_manual_nonmonotone_precision():
    # Порог снижается, recall не падает, precision не монотонна: 1, 1/2, 1/3, 1/2, 3/5.
    y_true = np.array([1, 0, 0, 1, 1])
    scores = np.array([0.90, 0.80, 0.70, 0.55, 0.40])
    expected = [
        (0.90, 1.0, 1 / 3),
        (0.80, 0.5, 1 / 3),
        (0.70, 1 / 3, 1 / 3),
        (0.55, 0.5, 2 / 3),
        (0.40, 0.6, 1.0),
    ]
    for threshold, precision, recall in expected:
        got_p, got_r, _f1 = precision_recall_f1(y_true, predict_at(scores, threshold))
        check_close("precision", got_p, precision)
        check_close("recall", got_r, recall)
    _t, precision, recall, _tp, _fp = pr_curve(y_true, scores)
    assert np.all(np.diff(recall) >= -1e-15)
    assert np.any(np.diff(precision[1:]) < 0) and np.any(np.diff(precision[1:]) > 0)


def test_matches_sklearn():
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, size=500)
    scores = rng.normal(size=500)
    for threshold in (0.0, -0.5, 0.7, 2.0):
        pred = predict_at(scores, threshold)
        got_p, got_r, got_f1 = precision_recall_f1(y_true, pred)
        exp_p = precision_score(y_true, pred, zero_division=np.nan)
        exp_r = recall_score(y_true, pred, zero_division=np.nan)
        if np.isnan(exp_p) or np.isnan(exp_r) or exp_p + exp_r == 0:
            exp_f1 = np.nan
        else:
            exp_f1 = 2 * exp_p * exp_r / (exp_p + exp_r)
        check_close("precision", got_p, exp_p)
        check_close("recall", got_r, exp_r)
        check_close("f1", got_f1, exp_f1)
        tp, fp, fn, tn = confusion_counts(y_true, pred)
        assert tp + fp + fn + tn == y_true.size
    check_close(
        "average precision",
        average_precision(y_true, scores),
        average_precision_score(y_true, scores),
        atol=1e-12,
    )


def test_recall_never_increases_with_threshold():
    rng = np.random.default_rng(1)
    y_true = rng.integers(0, 2, size=300)
    scores = rng.normal(size=300)
    _t, _p, recall, _tp, _fp = pr_curve(y_true, scores)
    assert np.all(np.diff(recall) >= -1e-12)


def test_prevalence_identity():
    got = precision_from_rates(tpr=0.8, fpr=0.05, prevalence=0.01)
    expected = (0.8 * 0.01) / (0.8 * 0.01 + 0.05 * 0.99)
    check_close("precision identity", got, expected)


def test_f1_helper():
    f1 = f1_from_pr(np.array([np.nan, 1.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    assert np.isnan(f1[0]) and f1[1] == 1 and np.isnan(f1[2])


def main():
    test_manual_nonmonotone_precision()
    test_matches_sklearn()
    test_recall_never_increases_with_threshold()
    test_prevalence_identity()
    test_f1_helper()
    print("tests passed: 5")


if __name__ == "__main__":
    main()
