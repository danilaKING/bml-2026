# Влияние коэффициента alpha в Ridge-регрессии

## Описание работы

Цель работы — экспериментально исследовать влияние параметра регуляризации `alpha` на качество Ridge-регрессии, величину её коэффициентов и способность модели обобщать данные.

В качестве данных используется встроенный набор **Diabetes** из `scikit-learn`: 442 наблюдения, 10 числовых признаков и количественная целевая переменная. Датасет загружается непосредственно из библиотеки, отдельные файлы с данными не нужны.

## Структура проекта

```text
NN-Фамилия-Имя/
├── README.md
├── requirements.txt
└── src/
    └── solution.ipynb
```

## Что исследуется

1. Сравнение обычной линейной регрессии и Ridge.
2. Изменение MSE и R² на обучающей и тестовой выборках при разных `alpha`.
3. Изменение коэффициентов модели и их общей нормы.
4. Подбор значения `alpha` с помощью 5-fold кросс-валидации.
5. Сравнение итоговых метрик и визуализация предсказаний.

Признаки стандартизируются внутри `Pipeline` перед обучением Ridge. Это необходимо, чтобы регуляризационный штраф не зависел от произвольных масштабов признаков. Для всех значений `alpha` используется одинаковое разбиение train/test.

## Запуск

Требуется Python 3.9 или новее.

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Linux/macOS:

```bash
source .venv/bin/activate
```

Установка библиотек:

```bash
pip install -r requirements.txt
```

Запуск Jupyter:

```bash
jupyter notebook
```

После открытия `src/solution.ipynb` выполнить все ячейки сверху вниз (`Kernel` → `Restart & Run All`).

## Результаты

Все таблицы и графики строятся автоматически при выполнении ноутбука. В работе будут получены:

- графики MSE и R² на train/test в зависимости от `alpha`;
- график траекторий коэффициентов Ridge;
- график нормы вектора коэффициентов;
- значение `alpha`, выбранное кросс-валидацией;
- сравнение линейной регрессии и Ridge по метрикам;
- график фактических и предсказанных значений.

## Используемые материалы

- [scikit-learn: Ridge](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html)
- [scikit-learn: Diabetes dataset](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset)
- [scikit-learn: GridSearchCV](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html)
