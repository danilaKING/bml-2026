"""Классификация Breast Cancer Wisconsin, слайд 23."""
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix


def main():
    X, y = load_breast_cancer(return_X_y=True)
    y = 1 - y  # 1 — злокачественная опухоль, 0 — доброкачественная
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.25,
                                        stratify=y, random_state=42)
    pipe = make_pipeline(StandardScaler(), SVC(kernel='rbf'))
    # Сетка восстановлена по результатам презентации.
    params = {'svc__C': [.1, 1, 10, 100], 'svc__gamma': [.001, .01, .1, 1]}
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    search = GridSearchCV(pipe, params, cv=cv, scoring='f1').fit(Xtr, ytr)
    pred = search.predict(Xte)
    print('Train/test:', len(Xtr), len(Xte))
    print('Лучшие параметры:', search.best_params_)
    print(f'Accuracy: {accuracy_score(yte, pred):.6f}')
    print(f'F1: {f1_score(yte, pred):.6f}')
    print('Матрица ошибок (строки — истинные классы, столбцы — прогноз):')
    print(confusion_matrix(yte, pred, labels=[0, 1]))


if __name__ == '__main__':
    main()
