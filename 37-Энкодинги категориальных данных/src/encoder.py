

import sys

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder



def create_one_hot_encoder(drop_first: bool = False) -> OneHotEncoder:

    drop_param = "first" if drop_first else None
    try:
        return OneHotEncoder(
            sparse_output=False,
            handle_unknown="ignore",
            drop=drop_param,
        )
    except TypeError:
        return OneHotEncoder(
            sparse=False,
            handle_unknown="ignore",
            drop=drop_param,
        )


def generate_apartment_dataset(n_samples: int = 500, seed: int = 42) -> pd.DataFrame:

    rng = np.random.default_rng(seed)

    districts = rng.choice(
        ["Центр", "Спальный", "Пригород"],
        size=n_samples,
        p=[0.25, 0.50, 0.25],
    )
    repairs = rng.choice(
        ["Без ремонта", "Косметический", "Евроремонт"],
        size=n_samples,
        p=[0.20, 0.50, 0.30],
    )
    areas = rng.integers(25, 95, size=n_samples)

    # Базовая формула стоимости (тыс. руб./мес.) + случайный рыночный шум
    district_bonus = np.select(
        [districts == "Центр", districts == "Спальный", districts == "Пригород"],
        [30.0, 10.0, 0.0],
    )
    repair_bonus = np.select(
        [repairs == "Евроремонт", repairs == "Косметический", repairs == "Без ремонта"],
        [20.0, 10.0, 0.0],
    )
    noise = rng.normal(loc=0.0, scale=3.5, size=n_samples)

    prices = np.round(10.0 + district_bonus + repair_bonus + 0.5 * areas + noise, 1)

    return pd.DataFrame({
        "Район": districts,
        "Ремонт": repairs,
        "Площадь_м2": areas,
        "Цена_тыс_руб": prices,
    })


def main() -> None:

    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 120)


    df = generate_apartment_dataset(n_samples=500, seed=42)

    print("=" * 75)
    print(f"1. Данные")
    print("=" * 75)
    print(df.head(5))
    print()


    X = df[["Район", "Ремонт", "Площадь_м2"]]
    y = df["Цена_тыс_руб"]


    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"Размер обучающей выборки (train): {len(X_train)} строк")
    print(f"Размер тестовой выборки  (test):  {len(X_test)} строк\n")



    # 1. Ordinal Encoding для порядкового признака «Ремонт»

    repair_order = [["Без ремонта", "Косметический", "Евроремонт"]]
    ordinal_encoder = OrdinalEncoder(categories=repair_order)

    repair_encoded = ordinal_encoder.fit_transform(X_train[["Ремонт"]])
    df_ordinal_demo = pd.DataFrame({
        "Ремонт (исходный)": X_train["Ремонт"],
        "Ремонт (код)": repair_encoded.ravel().astype(int),
    })

    print("=" * 75)
    print("2. ORDINAL ENCODING «Ремонт»:")
    print("=" * 75)
    print(df_ordinal_demo.head(4))
    print()

    # 2. One-Hot Encoding для номинального признака «Район»
    onehot_encoder = create_one_hot_encoder(drop_first=False)
    district_encoded = onehot_encoder.fit_transform(X_train[["Район"]])
    district_cols = onehot_encoder.get_feature_names_out(["Район"])

    df_onehot_demo = pd.concat(
        [
            X_train[["Район"]].reset_index(drop=True),
            pd.DataFrame(district_encoded.astype(int), columns=district_cols),
        ],
        axis=1,
    )

    print("=" * 75)
    print("3. ONE-HOT ENCODING «Район»:")
    print("=" * 75)
    print(df_onehot_demo.head(4))
    print()


    # 3. Объединение в единый пайплайн и обучение модели

    preprocessor = ColumnTransformer(
        transformers=[
            ("district_ohe", create_one_hot_encoder(drop_first=False), ["Район"]),
            ("repair_ord", OrdinalEncoder(categories=repair_order), ["Ремонт"]),
            ("numeric", "passthrough", ["Площадь_м2"]),
        ]
    )

    model_pipeline = Pipeline(steps=[
        ("encoding", preprocessor),
        ("regressor", LinearRegression()),
    ])

    model_pipeline.fit(X_train, y_train)


    feature_names = model_pipeline.named_steps["encoding"].get_feature_names_out()
    X_transformed = model_pipeline.named_steps["encoding"].transform(X_train)
    df_matrix = pd.DataFrame(X_transformed, columns=feature_names)

    print("=" * 75)
    print("4. Итоговая матрица признаков:")
    print("=" * 75)
    print(df_matrix.head(4))
    print()


    y_pred_test = model_pipeline.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred_test)
    r2 = r2_score(y_test, y_pred_test)

    print("=" * 75)
    print("4.Оценка качества модели на тестовой:")
    print("=" * 75)
    print(f"Средняя абсолютная ошибка (MAE): {mae:.2f} тыс. руб.")
    print(f"Коэффициент детерминации (R^2):  {r2:.4f}")
    print()


    X_new = pd.DataFrame({
        "Район": ["Центр", "Спальный", "Новый ЖК"],
        "Ремонт": ["Евроремонт", "Без ремонта", "Косметический"],
        "Площадь_м2": [45, 55, 50],
    })

    try:

        predictions = model_pipeline.predict(X_new)
    except Exception as exc:
        print(f"Ошибка при прогнозировании: {exc}")
        sys.exit(1)

    result_df = X_new.copy()
    result_df["Прогноз_цены_тыс_руб"] = np.round(predictions, 1)

    print("=" * 75)
    print("5. Прогноз модели")
    print("=" * 75)
    print(result_df)



if __name__ == "__main__":
    main()