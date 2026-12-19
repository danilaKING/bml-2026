"""Нелинейная классификация и сравнение моделей, слайды 21–22, 25."""
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score


def split_data():
    X, y = make_moons(n_samples=400, noise=.23, random_state=42)
    return train_test_split(X, y, test_size=.25, stratify=y, random_state=42)


def fit_rbf(Xtr, ytr):
    pipe = make_pipeline(StandardScaler(), SVC(kernel='rbf'))
    params = {'svc__C': [.1, 1, 10, 100], 'svc__gamma': [.1, 1, 10]}
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    return GridSearchCV(pipe, params, cv=cv, scoring='f1').fit(Xtr, ytr)


def main():
    Xtr, Xte, ytr, yte = split_data()
    search = fit_rbf(Xtr, ytr)
    print('Лучшие параметры:', search.best_params_)
    print(f'F1 CV: {search.best_score_:.6f}')
    models = {
        'SVM linear': make_pipeline(StandardScaler(), SVC(kernel='linear', C=1)),
        'SVM RBF': search.best_estimator_,
        'Logistic regression': make_pipeline(StandardScaler(), LogisticRegression()),
        'kNN': make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        'Decision tree': DecisionTreeClassifier(max_depth=4, random_state=42),
    }
    print(f'{"Model":24s} {"Accuracy":>8s} {"F1":>8s}')
    for name, model in models.items():
        if name != 'SVM RBF':
            model.fit(Xtr, ytr)
        pred = model.predict(Xte)
        print(f'{name:24s} {accuracy_score(yte, pred):8.3f} {f1_score(yte, pred):8.3f}')


if __name__ == '__main__':
    main()
