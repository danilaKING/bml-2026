"""Численный пример, слайды 10–15."""
import numpy as np
from sklearn.svm import SVC


def main():
    X = np.array([[0, 0], [0, 2], [1, 1], [3, 1], [4, 0], [4, 2]])
    y = np.array([-1, -1, -1, 1, 1, 1])
    model = SVC(kernel='linear', C=100).fit(X, y)
    print('w:', model.coef_)
    print('b:', model.intercept_)
    print('Опорные векторы:', model.support_vectors_)
    print('alpha * y:', model.dual_coef_)
    print('Прогноз:', model.predict([[2.5, 1.5], [1.5, .5]]))
    print('Отступы:', y * model.decision_function(X))
    print('Ширина зазора:', 2 / np.linalg.norm(model.coef_))


if __name__ == '__main__':
    main()
