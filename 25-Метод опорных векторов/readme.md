# Метод опорных векторов (SVM)

Курс «Основы машинного обучения». Команда 25.

**Выполнил:** Гордеев Роман.

## Содержание

- [Метод опорных векторов.pdf](<Метод опорных векторов.pdf>) — презентация: математическая постановка SVM, hard и soft margin, двойственная задача, пошаговый численный пример, ядра, подбор гиперпараметров и сравнение алгоритмов.
- [`src/linear_svm.py`](src/linear_svm.py) — численный пример для шести объектов (слайды 10–15).
- [`src/moons_svm.py`](src/moons_svm.py) — нелинейный SVM, подбор C и gamma, сравнение моделей на make_moons (слайды 21–22, 25).
- [`src/breast_cancer_svm.py`](src/breast_cancer_svm.py) — классификация Breast Cancer Wisconsin (слайд 23).
- [`src/plot_svm.py`](src/plot_svm.py) — построение разделяющих границ и иллюстрация влияния C и gamma (слайды 16, 19–20).
- [`src/requirements.txt`](src/requirements.txt) — зависимости Python.

## Запуск

Из каталога команды:

```bash
python -m pip install -r src/requirements.txt
python src/linear_svm.py
python src/moons_svm.py
python src/breast_cancer_svm.py
python src/plot_svm.py
```

Датасеты доступны в scikit-learn; скачивать внешние данные не требуется. Графики сохраняются в локальный каталог `figures/`.

## Результаты

- Линейный пример: w = (1, 0), b = −2, опорные векторы (1, 1) и (3, 1), ширина зазора 2.
- make_moons: C = 1, gamma = 1, F1 на CV ≈ 0,946, Accuracy = 0,940, F1 = 0,941 на тесте.
- Breast Cancer Wisconsin: C = 10, gamma = 0,01, Accuracy ≈ 0,979, F1 ≈ 0,971 на тесте.

Код восстановлен по презентации; для экспериментов, параметры которых не полностью указаны на слайдах, выбраны настройки, воспроизводящие приведённые численные результаты. Графики являются воспроизведением иллюстраций, а не оригинальными файлами построения. Эксперимент Breast Cancer носит учебный характер.

## Литература

- [Cortes C., Vapnik V. Support-vector networks (1995)](https://doi.org/10.1007/BF00994018)
- [Scikit-learn: Support Vector Machines](https://scikit-learn.org/stable/modules/svm.html)
- [Scikit-learn: RBF SVM parameters](https://scikit-learn.org/stable/auto_examples/svm/plot_rbf_parameters.html)
