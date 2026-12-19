"""Новые способы доставки: воспроизводимый эксперимент с OneHotEncoder."""
# %% Подготовка
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

# Скрипт и ноутбук сохраняют результаты в одну папку при любом пути запуска скрипта.
here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
out = (here.parent if here.name == "src" else here) / "results"
out.mkdir(exist_ok=True)
colors = ["#126D69", "#D15B30", "#36567D"]
plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "font.family": "DejaVu Sans"})


def save_plot(fig, name):
    fig.tight_layout()
    fig.savefig(out / name, dpi=170, bbox_inches="tight")
    if "get_ipython" in globals():
        from IPython.display import display, Image
        display(Image(filename=str(out / name), width=780))
    plt.close(fig)


def write_csv(name, rows):
    with (out / name).open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# %% Малый пример
small = [["Курьер"]] * 4 + [["Самовывоз"]] * 3 + [["Почта"]]
probe = [["Курьер"], ["Почта"], ["Постамат"]]


def encoder(mode, threshold=None, drop=None):
    return OneHotEncoder(handle_unknown=mode, min_frequency=threshold,
                         drop=drop, sparse_output=False, dtype=int)


try:
    encoder("error").fit(small).transform(probe)
except ValueError as exc:
    assert "Постамат" in str(exc)
    print("Ожидаемая ошибка:", exc)
else:
    raise AssertionError("Не обнаружено новое значение")

for mode, threshold in [("ignore", None), ("infrequent_if_exist", 2),
                        ("infrequent_if_exist", 1)]:
    enc = encoder(mode, threshold).fit(small)
    bits = enc.transform(probe)
    print(mode, threshold, enc.get_feature_names_out(["Способ"]).tolist())
    for item, vector, back in zip(probe, bits, enc.inverse_transform(bits)):
        print(item[0], vector.tolist(), back[0])
    assert bits[-1].tolist() == ([0, 0, 1] if threshold == 2 else [0, 0, 0])

import warnings
with warnings.catch_warnings(record=True) as messages:
    warnings.simplefilter("always")
    dropped = encoder("ignore", drop="first").fit(small).transform(probe)
assert np.array_equal(dropped[0], dropped[-1])
print("drop=first: курьер и постамат", dropped[[0, -1]].tolist())


# %% Выборки
names = ["Курьер", "Самовывоз", "Пункт выдачи", "Почта", "Терминал",
         "Постамат", "Экспресс"]
base = np.array([5, 2, 10, 22, 18, 19, 4])
train_counts = [3600, 2400, 1800, 120, 80, 0, 0]
test_counts = [720, 480, 360, 24, 16, 300, 100]


def orders(counts, seed):
    """Фиксируем состав выборки, случайно задаём расстояние, выходной и шум."""
    rng = np.random.default_rng(seed)
    ids = rng.permutation(np.repeat(np.arange(len(names)), counts))
    km = rng.uniform(1, 50, size=len(ids))
    weekend = rng.binomial(1, 2 / 7, size=len(ids))
    noise = rng.normal(0, 1.2, size=len(ids))
    hours = np.maximum(0.5, base[ids] + 0.18 * km + 2 * weekend + noise)
    X = np.empty((len(ids), 3), dtype=object)
    X[:, 0], X[:, 1], X[:, 2] = np.array(names)[ids], km, weekend
    return X, hours


X_train, y_train = orders(train_counts, 42)
X_test, y_test = orders(test_counts, 43)
new = ~np.isin(X_test[:, 0], X_train[:, 0])
assert len(X_train) == 8000 and len(X_test) == 2000 and new.sum() == 400
print("Обучение, тест, новые:", len(X_train), len(X_test), new.sum())
for name, tr, te in zip(names, train_counts, test_counts):
    print(name, tr, te)

fig, ax = plt.subplots(figsize=(8, 3.6))
idx = np.arange(len(names))
for shift, counts, label, color in zip([-.18, .18], [train_counts, test_counts],
                                       ["Обучение", "Тест"], colors):
    ax.barh(idx + shift, np.array(counts) * 100 / sum(counts), .34,
            color=color, label=label)
ax.set_yticks(idx, names)
ax.invert_yaxis()
ax.set_xlabel("Доля заказов в выборке, %")
ax.legend(frameon=False)
save_plot(fig, "01_data.png")


# %% Обучение и измерение ошибок
groups = {"Все": np.ones(len(new), dtype=bool), "Знакомые": ~new, "Новые": new,
          "Постамат": X_test[:, 0] == "Постамат", "Экспресс": X_test[:, 0] == "Экспресс",
          "Редкие": np.isin(X_test[:, 0], ["Почта", "Терминал"])}
scores, forecasts = [], {}
strategies = {"ignore": ("ignore", None), "group": ("infrequent_if_exist", 150)}


def evaluate(label, prediction):
    assert np.isfinite(prediction).all()
    forecasts[label] = prediction
    for part, mask in groups.items():
        actual, pred = y_test[mask], prediction[mask]
        scores.append(dict(model=label, subset=part, n=int(mask.sum()),
                           MAE=mean_absolute_error(actual, pred),
                           RMSE=root_mean_squared_error(actual, pred)))


def pipeline(kind, mode, threshold):
    # Столбец 0 категориальный. Расстояние и выходной передаются без изменений.
    prep = ColumnTransformer([("delivery", encoder(mode, threshold), [0])],
                             remainder="passthrough")
    if kind == "Ridge":
        reg = Ridge(alpha=1.0)
    else:
        reg = RandomForestRegressor(n_estimators=100, min_samples_leaf=5,
                                    random_state=42, n_jobs=1)
    return make_pipeline(prep, reg)


dummy = DummyRegressor(strategy="median").fit(X_train, y_train)
evaluate("Median", dummy.predict(X_test))
for kind in ["Ridge", "Forest"]:
    for strategy, args in strategies.items():
        model = pipeline(kind, *args).fit(X_train, y_train)
        trained = model[0].named_transformers_["delivery"]
        assert set(trained.categories_[0]) == set(names[:5])
        width = model[0].transform(X_test).shape[1]
        assert width == (7 if strategy == "ignore" else 6)
        print(kind, strategy, trained.get_feature_names_out().tolist())
        evaluate(kind + " / " + strategy, model.predict(X_test))

write_csv("metrics.csv", scores)
for row in scores:
    print("{model:16} {subset:10} n={n:4} MAE={MAE:.3f} RMSE={RMSE:.3f}".format(**row))


# %% Сравнение моделей
def mae(label, subset):
    return next(r["MAE"] for r in scores if r["model"] == label and r["subset"] == subset)


labels = list(forecasts)
fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)
for ax, part in zip(axes, ["Знакомые", "Новые"]):
    values = [mae(label, part) for label in labels]
    bars = ax.barh(labels, values, color=[colors[2]] + colors[:2] * 2)
    ax.bar_label(bars, fmt="%.2f", padding=4)
    ax.set_title(part + " способы")
    ax.set_xlabel("MAE, ч")
    ax.set_xlim(0, max(r["MAE"] for r in scores if r["subset"] in ("Новые", "Знакомые")) * 1.23)
axes[0].invert_yaxis()
save_plot(fig, "02_models.png")


# %% Два вида новых заказов
parts = ["Постамат", "Экспресс"]
fig, ax = plt.subplots(figsize=(8, 3.5))
for j, part in enumerate(parts):
    values = [mae(label, part) for label in labels[1:]]
    bars = ax.bar(np.arange(4) + (j - .5) * .36, values, .36,
                  label=part, color=colors[j])
    ax.bar_label(bars, fmt="%.2f", padding=2)
ax.set_xticks(np.arange(4), labels[1:])
ax.set_ylabel("MAE, ч")
ax.set_ylim(0, ax.get_ylim()[1] * 1.26)
ax.legend(frameon=False, ncol=2, loc="upper center")
save_plot(fig, "03_categories.png")


# %% Чувствительность к составу заказов
# Фиксируем ошибки по способам и меняем только их доли среди новых заказов.
mix = []
fig, ax = plt.subplots(figsize=(8, 3.6))
for j, label in enumerate(labels[1:]):
    shares = np.linspace(0, 1, 101)
    errors = shares * mae(label, "Постамат") + (1 - shares) * mae(label, "Экспресс")
    assert np.isclose(errors[75], mae(label, "Новые"))
    mix.extend(dict(model=label, locker_share=float(p), MAE=float(e))
               for p, e in zip(shares, errors))
    ax.plot(shares * 100, errors, color=colors[j % 2],
            ls="-" if j < 2 else "--", lw=2, label=label)
ax.axvline(75, color="#758293", lw=1, ls=":")
ax.set(xlabel="Доля постаматов среди новых заказов, %", ylabel="MAE, ч", xlim=(0, 100))
ax.legend(frameon=False, ncol=2, fontsize=9, loc="upper center",
          bbox_to_anchor=(.5, 1.29))
write_csv("mix.csv", mix)
save_plot(fig, "04_mix.png")
print("Все проверки пройдены.")

