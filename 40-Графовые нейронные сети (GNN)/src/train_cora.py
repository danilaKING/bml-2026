"""Двухслойная GCN и MLP на одном разбиении Cora. Запуск на CPU."""
import argparse

import numpy as np
from scipy import sparse
from scipy.special import log_softmax

from cora import load_cora, normalize_adjacency, split_nodes


def training_gradients(inputs, train_graph, targets, weights, decay):
    """inputs = S @ X, train_graph содержит строки S для обучающих узлов."""
    w1, w2 = weights
    hidden = np.maximum(inputs @ w1, 0)
    context = train_graph @ hidden
    log_probs = log_softmax(context @ w2, axis=1)
    delta = np.exp(log_probs)
    delta[np.arange(len(targets)), targets] -= 1
    delta /= len(targets)
    grad_hidden = (train_graph.T @ (delta @ w2.T)) * (hidden > 0)
    return inputs.T @ grad_hidden + decay * w1, context.T @ delta + decay * w2


def fit(features, graph, labels, train, validation, seed):
    rng = np.random.default_rng(seed)
    sizes = [features.shape[1], 16, int(labels[train].max()) + 1]
    weights = [rng.normal(0, np.sqrt(2 / (a + b)), size=(a, b))
               for a, b in zip(sizes, sizes[1:])]
    first = [np.zeros_like(w) for w in weights]
    second = [np.zeros_like(w) for w in weights]
    inputs = (graph @ features).tocsr()
    train_graph, val_graph = graph[train], graph[validation]
    best_loss = np.inf
    best_epoch = 0
    best_weights = [w.copy() for w in weights]
    for epoch in range(1, 201):
        gradients = training_gradients(inputs, train_graph, labels[train], weights, decay=0.0005)
        for i, grad in enumerate(gradients):
            # Adam с поправкой на нулевые начальные моменты.
            first[i] = 0.9 * first[i] + 0.1 * grad
            second[i] = 0.999 * second[i] + 0.001 * grad ** 2
            mean = first[i] / (1 - 0.9 ** epoch)
            variance = second[i] / (1 - 0.999 ** epoch)
            weights[i] -= 0.01 * mean / (np.sqrt(variance) + 1e-8)
        hidden = np.maximum(inputs @ weights[0], 0)
        val_probs = log_softmax((val_graph @ hidden) @ weights[1], axis=1)
        val_loss = -val_probs[np.arange(len(validation)), labels[validation]].mean()
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_weights = [w.copy() for w in weights]
        if epoch - best_epoch >= 20:
            break

    w1, w2 = best_weights
    scores = (graph @ np.maximum(inputs @ w1, 0)) @ w2
    return scores.argmax(axis=1), best_epoch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42, help="Сид разбиения и начальных весов")
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed должен быть неотрицательным")
    x, y, names, adjacency = load_cora()
    train, val, test = split_nodes(y, np.random.default_rng(args.seed))
    print(f"Cora: {len(y)} статей, {adjacency.nnz // 2} связей, {len(names)} тем, "
          f"{x.shape[1]} признака. Seed: {args.seed}.")
    print(f"Обучение: {len(train)}, валидация: {len(val)}, тест: {len(test)}.")
    print("Модель   Лучшая эпоха   Точность (валидация)   Точность (тест)")
    identity = sparse.eye(len(y), format="csr")
    for model, graph in [("MLP", identity), ("GCN", normalize_adjacency(adjacency))]:
        predicted, epoch = fit(x, graph, y, train, val, args.seed)
        val_accuracy = np.mean(predicted[val] == y[val])
        test_accuracy = np.mean(predicted[test] == y[test])
        print(f"{model:<8} {epoch:>12} {val_accuracy:>21.2%} {test_accuracy:>17.2%}")


if __name__ == "__main__":
    main()
