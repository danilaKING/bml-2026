# Удаление признаков с нулевой дисперсией с помощью VarianceThreshold

## Тема задания
Удаление признаков с нулевой дисперсией с помощью `VarianceThreshold`.

## Описание решения
В работе рассматривается метод `VarianceThreshold` из библиотеки `scikit-learn`, который удаляет признаки, имеющие дисперсию ниже заданного порога. В ноутбуке вычисляются дисперсии признаков, демонстрируется обнаружение и удаление константного столбца, а затем проверяется результат фильтрации.

## Используемые данные
Используется датасет Breast Cancer Wisconsin, доступный в `scikit-learn`. Для демонстрации метода в таблицу добавляется искусственный константный признак `constant_feature`.

## Результаты
Константный признак обнаружен и удалён с помощью `VarianceThreshold(threshold=0.0)`. Количество признаков уменьшается на один, остальные столбцы сохраняются.

## Запуск
Установить зависимости:

```bash
pip install -r requirements.txt
```

Открыть `src/solution.ipynb` в Jupyter Notebook, JupyterLab или Google Colab и выполнить ячейки последовательно.

## Структура проекта

```text
├── README.md
├── requirements.txt
└── src/
    └── solution.ipynb
```

## Источники
- [Документация scikit-learn: VarianceThreshold](https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.VarianceThreshold.html)
- [Документация scikit-learn: Feature selection](https://scikit-learn.org/stable/modules/feature_selection.html)
