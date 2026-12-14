"""Один шаг GCN для цепочки A–B–C (слайды 10–13)."""
import numpy as np


def graph_convolution(adjacency, features, weights, verbose=False):
    with_loops = adjacency + np.eye(len(adjacency))
    degrees = with_loops.sum(axis=1)
    inv_sqrt = np.diag(degrees ** -0.5)
    normalized = inv_sqrt @ with_loops @ inv_sqrt
    if verbose:
        print("Смежность с петлями:\n", with_loops)
        print("Степени:", degrees)
        print("Нормализованная матрица:\n", normalized)
    return normalized @ features @ weights


def main():
    np.set_printoptions(precision=6, suppress=True)
    adjacency = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]])
    features = np.array([[1.], [0.], [1.]])
    weights = np.array([[1.]])
    output = graph_convolution(adjacency, features, weights, verbose=True)
    np.testing.assert_allclose(output.ravel(), [0.5, 2 / np.sqrt(6), 0.5])
    print("Результат для A, B и C:", output.ravel())

    order = [1, 2, 0]
    reordered = graph_convolution(adjacency[np.ix_(order, order)], features[order], weights)
    np.testing.assert_allclose(reordered, output[order])
    print("После перенумерации B, C, A:", reordered.ravel())


if __name__ == "__main__":
    main()
