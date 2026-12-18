import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split


results = Path(__file__).resolve().parents[1] / 'results'
results.mkdir(exist_ok=True)

digits = load_digits()
X = digits.data / 16.0
y = digits.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
values = [0.01, 0.1, 1, 10, 100]
means = []
stds = []

for c in values:
    model = LogisticRegression(C=c, max_iter=2000)
    scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy')
    means.append(float(scores.mean()))
    stds.append(float(scores.std()))
    print(f'C = {c:g}: accuracy на CV {scores.mean():.4f}, std {scores.std():.4f}')

best_c = values[int(np.argmax(means))]
model = LogisticRegression(C=best_c, max_iter=2000)
model.fit(X_train, y_train)
pred = model.predict(X_test)
probabilities = model.predict_proba(X_test)

baseline = DummyClassifier(strategy='most_frequent')
baseline.fit(X_train, y_train)
baseline_accuracy = accuracy_score(y_test, baseline.predict(X_test))
train_accuracy = model.score(X_train, y_train)
test_accuracy = accuracy_score(y_test, pred)
report = classification_report(y_test, pred, output_dict=True, zero_division=0)
cm = confusion_matrix(y_test, pred, labels=model.classes_)
wrong = np.flatnonzero(pred != y_test)

print(f'\nРазмер выборок: {len(X_train)} и {len(X_test)}')
print(f'Выбранное C: {best_c:g}')
print(f'Базовый классификатор: {baseline_accuracy:.4f}')
print(f'Accuracy на обучении: {train_accuracy:.4f}')
print(f'Accuracy на тесте: {test_accuracy:.4f}')
print(f'Ошибок: {len(wrong)} из {len(y_test)}')
print(classification_report(y_test, pred, digits=4, zero_division=0))

fig, ax = plt.subplots(figsize=(7, 4))
ax.errorbar(values, means, yerr=stds, marker='o', capsize=4)
ax.set_xscale('log')
ax.set_xlabel('C')
ax.set_ylabel('Средняя accuracy')
ax.set_title('Подбор регуляризации по 5 блокам')
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(results / 'regularization.png', dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 6))
ConfusionMatrixDisplay(cm, display_labels=model.classes_).plot(
    ax=ax, cmap='Blues', colorbar=False
)
ax.set_xlabel('Предсказанная цифра')
ax.set_ylabel('Истинная цифра')
ax.set_title('Матрица ошибок на тестовой выборке')
fig.tight_layout()
fig.savefig(results / 'confusion_matrix.png', dpi=150)
plt.close(fig)

if len(wrong):
    order = wrong[np.argsort(-probabilities[wrong, pred[wrong]], kind='stable')]
    shown = order[:12]
    rows = (len(shown) + 3) // 4
    fig, axes = plt.subplots(rows, 4, figsize=(9, 2.4 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis('off')
    for ax, i in zip(axes.flat, shown):
        ax.imshow(X_test[i].reshape(8, 8), cmap='gray_r', vmin=0, vmax=1)
        ax.set_title(f'Ответ: {y_test[i]}, модель: {pred[i]}\nP = {probabilities[i, pred[i]]:.2f}', fontsize=10)
    fig.suptitle('Ошибки с наибольшей уверенностью модели')
    fig.tight_layout()
    fig.savefig(results / 'errors.png', dpi=150)
    plt.close(fig)

fig, axes = plt.subplots(2, 5, figsize=(10, 4.5))
limit = np.abs(model.coef_).max()
for ax, digit, weights in zip(axes.flat, model.classes_, model.coef_):
    image = ax.imshow(weights.reshape(8, 8), cmap='RdBu_r', vmin=-limit, vmax=limit)
    ax.set_title(str(digit))
    ax.axis('off')
fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.8, label='Вес признака')
fig.suptitle('Веса линейного классификатора')
fig.savefig(results / 'weights.png', dpi=150, bbox_inches='tight')
plt.close(fig)

scores = X_test[0] @ model.coef_.T + model.intercept_
assert np.allclose(scores, model.decision_function(X_test[:1])[0])
assert model.classes_[np.argmax(scores)] == pred[0]

metrics = {
    'train_size': len(X_train),
    'test_size': len(X_test),
    'best_C': best_c,
    'cv': [{'C': c, 'mean': m, 'std': s} for c, m, s in zip(values, means, stds)],
    'baseline_accuracy': float(baseline_accuracy),
    'train_accuracy': float(train_accuracy),
    'test_accuracy': float(test_accuracy),
    'error_count': len(wrong),
    'classification_report': report,
    'confusion_matrix': cm.tolist(),
    'example': {
        'true': int(y_test[0]),
        'predicted': int(pred[0]),
        'scores': scores.tolist(),
        'probabilities': probabilities[0].tolist()
    }
}
(results / 'metrics.json').write_text(
    json.dumps(metrics, ensure_ascii=False, indent=2) + '\n', encoding='utf-8'
)
