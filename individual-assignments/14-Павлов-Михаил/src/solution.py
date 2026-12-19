"""
Индивидуальное задание №14 — Павлов Михаил (5030102/30202)
Тема: Интерпретация коэффициента R² и графика остатков

Скрипт демонстрирует:
  1) R² и скорректированный R² на наборе diabetes;
  2) диагностику модели по графику остатков;
  3) нелинейность (кривизна остатков);
  4) гетероскедастичность («воронка»);
  5) влияние выбросов;
  6) отрицательный R² на тестовой выборке;
  7) эффект шумовых признаков на R² и adjusted R².
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

from sklearn.datasets import load_diabetes
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

RANDOM_STATE = 42
rng = np.random.default_rng(RANDOM_STATE)

plt.rcParams.update({
    "figure.dpi": 110,
    "font.size": 9.5,
    "axes.grid": True,
    "grid.color": "#e1e0d9",
    "grid.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# --- Вспомогательные функции -------------------------------------------------

def r2_manual(y_true, y_pred):
    """R² по формуле 1 - SSE/SST (для проверки r2_score)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    if ss_tot == 0:
        return np.nan
    return 1.0 - ss_res / ss_tot


def adjusted_r2(r2, n, p):
    """Скорректированный R². p — число признаков (без свободного члена)."""
    return 1.0 - (1.0 - r2) * (n - 1) / (n - p - 1)


def regression_metrics(y_true, y_pred, p):
    r2 = r2_score(y_true, y_pred)
    return {
        "R2": r2,
        "R2_manual": r2_manual(y_true, y_pred),
        "Adj_R2": adjusted_r2(r2, len(y_true), p),
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
    }


def print_metrics(name, m):
    print(
        f"{name:28s} "
        f"R²={m['R2']:.3f}  "
        f"adj R²={m['Adj_R2']:.3f}  "
        f"MAE={m['MAE']:.2f}  "
        f"RMSE={m['RMSE']:.2f}"
    )


def residual_plot(ax, y_true, y_pred, title):
    residuals = np.asarray(y_true) - np.asarray(y_pred)
    ax.scatter(y_pred, residuals, s=18, alpha=0.75, color="#2a78d6")
    ax.axhline(0, color="#e34948", linewidth=1.2)
    ax.set_xlabel("Предсказание")
    ax.set_ylabel("Остаток")
    ax.set_title(title)
    return residuals


# --- 1. Линейная регрессия на diabetes: R² и остатки ------------------------

print("\n=== 1. Линейная регрессия на diabetes ===")

X, y = load_diabetes(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=RANDOM_STATE
)

lin = LinearRegression().fit(X_train, y_train)
pred_train = lin.predict(X_train)
pred_test = lin.predict(X_test)

p = X_train.shape[1]
m_train = regression_metrics(y_train, pred_train, p)
m_test = regression_metrics(y_test, pred_test, p)

print(f"n_train={len(y_train)}, n_test={len(y_test)}, p={p}")
print_metrics("LinearRegression train", m_train)
print_metrics("LinearRegression test", m_test)
assert np.isclose(m_train["R2"], m_train["R2_manual"], atol=1e-10)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
res_train = residual_plot(axes[0], y_train, pred_train, "Остатки: train")
res_test = residual_plot(axes[1], y_test, pred_test, "Остатки: test")
fig.suptitle("График остатков: предсказание — остаток")
plt.tight_layout()
plt.savefig("fig1_residuals_diabetes.png", bbox_inches="tight")
plt.show()

print(f"Среднее остатков train: {res_train.mean():.3f}")
print(f"Среднее остатков test:  {res_test.mean():.3f}")
print(f"Std остатков test:      {res_test.std():.3f}")

# Гистограмма и Q-Q plot остатков теста
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].hist(res_test, bins=25, color="#2a78d6", alpha=0.85)
axes[0].axvline(0, color="#e34948", linewidth=1.2)
axes[0].set_title("Гистограмма остатков: test")
axes[0].set_xlabel("Остаток")
axes[0].set_ylabel("Частота")

stats.probplot(res_test, dist="norm", plot=axes[1])
axes[1].set_title("Q-Q plot остатков: test")
plt.tight_layout()
plt.savefig("fig2_residual_distribution.png", bbox_inches="tight")
plt.show()


# --- 2. Нелинейность: высокий R², но остатки с кривизной --------------------

print("\n=== 2. Нелинейная зависимость ===")

x = rng.uniform(-3, 3, 300)
y_nonlin = 1.5 * x + 0.8 * x ** 2 + rng.normal(0, 0.8, 300)
X_nonlin = x.reshape(-1, 1)

X_tr, X_te, y_tr, y_te = train_test_split(
    X_nonlin, y_nonlin, test_size=0.25, random_state=RANDOM_STATE
)

lin_nonlin = LinearRegression().fit(X_tr, y_tr)
poly2 = make_pipeline(
    PolynomialFeatures(degree=2, include_bias=False),
    LinearRegression(),
).fit(X_tr, y_tr)

pred_lin = lin_nonlin.predict(X_te)
pred_poly = poly2.predict(X_te)

print_metrics("Линейная модель", regression_metrics(y_te, pred_lin, p=1))
print_metrics("Полином degree=2", regression_metrics(y_te, pred_poly, p=2))

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
residual_plot(axes[0], y_te, pred_lin, "Линейная модель: остатки")
residual_plot(axes[1], y_te, pred_poly, "Полином degree=2: остатки")
fig.suptitle("Нелинейная зависимость: диагностика по остаткам")
plt.tight_layout()
plt.savefig("fig3_nonlinearity.png", bbox_inches="tight")
plt.show()


# --- 3. Гетероскедастичность: «воронка» --------------------------------------

print("\n=== 3. Гетероскедастичность ===")

x_het = rng.uniform(0, 10, 300)
noise_het = rng.normal(0, 0.2 + 0.6 * x_het)
y_het = 2.0 * x_het + noise_het
X_het = x_het.reshape(-1, 1)

X_tr, X_te, y_tr, y_te = train_test_split(
    X_het, y_het, test_size=0.25, random_state=RANDOM_STATE
)

lin_het = LinearRegression().fit(X_tr, y_tr)
pred_het = lin_het.predict(X_te)
res_het = y_te - pred_het

print_metrics("Гетероскедастичность", regression_metrics(y_te, pred_het, p=1))
corr_abs = np.corrcoef(np.abs(res_het), pred_het)[0, 1]
print(f"Корреляция |остаток| и предсказания: {corr_abs:.3f}  (>0 → гетероскедастичность)")

fig, ax = plt.subplots(figsize=(6.5, 4))
residual_plot(ax, y_te, pred_het, "Гетероскедастичность: остатки")
plt.tight_layout()
plt.savefig("fig4_heteroscedasticity.png", bbox_inches="tight")
plt.show()


# --- 4. Влияние выброса ------------------------------------------------------

print("\n=== 4. Выбросы ===")

x_out = rng.normal(0, 1, 120)
y_out = 2.0 * x_out + rng.normal(0, 0.7, 120)
x_out[-1] = 0.0
y_out[-1] = 25.0
X_out = x_out.reshape(-1, 1)

model_all = LinearRegression().fit(X_out, y_out)
pred_all = model_all.predict(X_out)
res_all = y_out - pred_all

model_clean = LinearRegression().fit(X_out[:-1], y_out[:-1])
pred_clean = model_clean.predict(X_out[:-1])

print_metrics("С выбросом", regression_metrics(y_out, pred_all, p=1))
print_metrics("Без выброса", regression_metrics(y_out[:-1], pred_clean, p=1))

fig, ax = plt.subplots(figsize=(6.5, 4))
residual_plot(ax, y_out, pred_all, "Остатки модели с выбросом")
ax.scatter(pred_all[-1], res_all[-1], color="#e34948", s=70, label="выброс")
ax.legend()
plt.tight_layout()
plt.savefig("fig5_outlier.png", bbox_inches="tight")
plt.show()


# --- 5. Отрицательный R² на тестовой выборке --------------------------------

print("\n=== 5. Отрицательный R² на тесте ===")

X_shift = np.arange(40, dtype=float).reshape(-1, 1)
y_shift = 2.0 * X_shift.ravel() + 1.0

X_tr = X_shift[:30]
X_te = X_shift[30:]
y_tr = y_shift[:30]
y_te = y_shift[30:] + 100.0  # сдвиг тестовой выборки

dummy = DummyRegressor(strategy="mean").fit(X_tr, y_tr)
pred_dummy = dummy.predict(X_te)

r2_dummy = r2_score(y_te, pred_dummy)
print(f"R² DummyRegressor на сдвинутом тесте: {r2_dummy:.3f}")
print("Отрицательный R² → модель хуже прогноза средним.")


# --- 6. Шумовые признаки: R² vs adjusted R² ----------------------------------

print("\n=== 6. Шумовые признаки и adjusted R² ===")

X, y = load_diabetes(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=RANDOM_STATE
)

lin_base = LinearRegression().fit(X_train, y_train)
m_tr_base = regression_metrics(y_train, lin_base.predict(X_train), p=X_train.shape[1])
m_te_base = regression_metrics(y_test, lin_base.predict(X_test), p=X_train.shape[1])

noise_rng = np.random.default_rng(1)
X_train_noisy = np.hstack([X_train, noise_rng.normal(size=(X_train.shape[0], 20))])
X_test_noisy = np.hstack([X_test, noise_rng.normal(size=(X_test.shape[0], 20))])

lin_noisy = LinearRegression().fit(X_train_noisy, y_train)
m_tr_noisy = regression_metrics(y_train, lin_noisy.predict(X_train_noisy), p=X_train_noisy.shape[1])
m_te_noisy = regression_metrics(y_test, lin_noisy.predict(X_test_noisy), p=X_train_noisy.shape[1])

print_metrics("Базовая train", m_tr_base)
print_metrics("Базовая test", m_te_base)
print_metrics("С шумом train", m_tr_noisy)
print_metrics("С шумом test", m_te_noisy)

print("\nГотово. Графики сохранены в PNG-файлы в текущем каталоге.")