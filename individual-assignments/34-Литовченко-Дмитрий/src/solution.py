from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

THRESHOLD = 0.9


def build_models(seed: int, n_estimators: int) -> dict[str, object]:
    return {
        "LogReg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "RandomForest": RandomForestClassifier(n_estimators=n_estimators, random_state=seed, n_jobs=-1),
        "GaussianNB": GaussianNB(),
        "kNN (k=5)": KNeighborsClassifier(n_neighbors=5),
    }


def confidence_and_correct(model: object, x: np.ndarray, y: np.ndarray, folds: StratifiedKFold):
    proba = cross_val_predict(model, x, y, cv=folds, method="predict_proba")
    confidence = proba.max(axis=1)
    correct = proba.argmax(axis=1) == y
    return confidence, correct


def bootstrap_ci(values: np.ndarray, statistic, n_boot: int, rng: np.random.Generator):
    n = len(values)
    stats = [statistic(rng.integers(0, n, n)) for _ in range(n_boot)]
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def summarize(name: str, confidence: np.ndarray, correct: np.ndarray, n_boot: int, seed: int) -> dict:
    wrong = ~correct
    rng = np.random.default_rng(seed)

    def gap(idx: np.ndarray) -> float:
        c, ok = confidence[idx], correct[idx]
        if ok.all() or not ok.any():
            return float("nan")
        return c[ok].mean() - c[~ok].mean()

    def auroc(idx: np.ndarray) -> float:
        c, ok = confidence[idx], correct[idx]
        if ok.all() or not ok.any():
            return float("nan")
        return roc_auc_score(ok, c)

    all_idx = np.arange(len(confidence))
    gap_lo, gap_hi = bootstrap_ci(all_idx, gap, n_boot, rng)
    auc_lo, auc_hi = bootstrap_ci(all_idx, auroc, n_boot, rng)
    confident = confidence >= THRESHOLD
    return {
        "model": name,
        "n_objects": len(correct),
        "n_errors": int(wrong.sum()),
        "accuracy": float(correct.mean()),
        "mean_conf_correct": float(confidence[correct].mean()),
        "mean_conf_wrong": float(confidence[wrong].mean()),
        "conf_gap": float(gap(all_idx)),
        "conf_gap_ci_low": gap_lo,
        "conf_gap_ci_high": gap_hi,
        "auroc_error_detection": float(auroc(all_idx)),
        "auroc_ci_low": auc_lo,
        "auroc_ci_high": auc_hi,
        "errors_with_high_conf": int((wrong & confident).sum()),
        "share_errors_high_conf": float((wrong & confident).sum() / wrong.sum()),
        "share_high_conf": float(confident.mean()),
        "accuracy_when_high_conf": float(correct[confident].mean()),
    }


def risk_coverage(confidence: np.ndarray, correct: np.ndarray):
    order = np.argsort(-confidence, kind="stable")
    hits = np.cumsum(correct[order])
    coverage = np.arange(1, len(order) + 1) / len(order)
    return coverage, hits / np.arange(1, len(order) + 1)


def save_csv(rows: list[dict], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_plot(results: dict[str, tuple[np.ndarray, np.ndarray]], path: Path) -> None:
    names = list(results)
    bins = np.linspace(0, 1, 21)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), constrained_layout=True)
    for axis, name in zip(axes.ravel(), names):
        confidence, correct = results[name]
        axis.hist(confidence[correct], bins=bins, weights=np.full(correct.sum(), 1 / correct.sum()),
                  alpha=0.65, color="#2364aa", label=f"верные (n={correct.sum()})")
        wrong = ~correct
        axis.hist(confidence[wrong], bins=bins, weights=np.full(wrong.sum(), 1 / wrong.sum()),
                  alpha=0.65, color="#d1495b", label=f"ошибки (n={wrong.sum()})")
        axis.axvline(THRESHOLD, linestyle="--", linewidth=1, color="gray")
        axis.set_title(name)
        axis.set_xlabel("уверенность = max predict_proba")
        axis.set_ylabel("доля внутри группы")
        axis.grid(alpha=0.25)
        axis.legend(loc="upper center")
    fig.savefig(path.with_name("confidence_hist.png"), dpi=160)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(6.5, 4.5), constrained_layout=True)
    for name in names:
        coverage, accuracy = risk_coverage(*results[name])
        axis.plot(coverage, accuracy, label=name)
    axis.set_xlabel("охват (доля объектов, на которые модель отвечает)")
    axis.set_ylabel("accuracy среди принятых ответов")
    axis.set_title("Отказ от наименее уверенных ответов")
    axis.set_xlim(0, 1)
    axis.grid(alpha=0.25)
    axis.legend(loc="lower left")
    fig.savefig(path.with_name("risk_coverage.png"), dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-estimators", type=int, default=200, help="число деревьев (по умолчанию: 200)")
    parser.add_argument("--folds", type=int, default=5, help="число фолдов CV (по умолчанию: 5)")
    parser.add_argument("--bootstrap", type=int, default=1000, help="число бутстреп-выборок (по умолчанию: 1000)")
    parser.add_argument("--seed", type=int, default=42, help="random_state (по умолчанию: 42)")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    args = parser.parse_args()
    if args.n_estimators < 2 or args.folds < 2 or args.bootstrap < 1:
        parser.error("--n-estimators и --folds должны быть не меньше 2, --bootstrap не меньше 1")

    data = load_digits()
    x, y = data.data, data.target
    folds = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)

    results, rows = {}, []
    for name, model in build_models(args.seed, args.n_estimators).items():
        confidence, correct = confidence_and_correct(model, x, y, folds)
        results[name] = (confidence, correct)
        rows.append(summarize(name, confidence, correct, args.bootstrap, args.seed))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_csv(rows, args.output_dir / "confidence_results.csv")
    save_plot(results, args.output_dir / "confidence_hist.png")

    print(f"Данные: sklearn digits, {len(x)} объектов, {x.shape[1]} признаков, {len(np.unique(y))} классов")
    print(f"Прогнозы вне обучения: {args.folds}-fold CV по всем объектам; порог высокой уверенности {THRESHOLD}")
    print("\nМодель         acc     ошибок  conf(верные)  conf(ошибки)  разрыв [95% ДИ]          AUROC [95% ДИ]")
    for r in rows:
        print(
            f"{r['model']:<13}  {r['accuracy']:.4f}  {r['n_errors']:>6}  "
            f"{r['mean_conf_correct']:>12.3f}  {r['mean_conf_wrong']:>12.3f}  "
            f"{r['conf_gap']:.3f} [{r['conf_gap_ci_low']:.3f}; {r['conf_gap_ci_high']:.3f}]  "
            f"{r['auroc_error_detection']:.3f} [{r['auroc_ci_low']:.3f}; {r['auroc_ci_high']:.3f}]"
        )
    print(f"\nОшибки с уверенностью >= {THRESHOLD}:")
    for r in rows:
        print(
            f"{r['model']:<13}  {r['errors_with_high_conf']:>3} из {r['n_errors']:<3} "
            f"({r['share_errors_high_conf']:.1%}); accuracy при уверенности >= {THRESHOLD}: "
            f"{r['accuracy_when_high_conf']:.4f} (охват {r['share_high_conf']:.1%})"
        )
    print(f"Результаты: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
