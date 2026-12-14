"""Признаки публикаций, граф цитирования и стратифицированное разбиение."""
import gzip
from pathlib import Path

import numpy as np
from scipy import sparse


DATA = Path(__file__).resolve().parent / "data"


def load_cora():
    identifiers, classes, rows = [], [], []
    with gzip.open(DATA / "cora.content.gz", "rt", encoding="ascii") as source:
        for record in source:
            identifier, rest = record.rstrip().split("\t", 1)
            vector, label = rest.rsplit("\t", 1)
            identifiers.append(identifier)
            classes.append(label)
            rows.append(np.fromstring(vector, sep="\t", dtype=np.uint8))

    features = sparse.csr_matrix(np.stack(rows), dtype=np.float64)
    lengths = np.asarray(features.sum(axis=1)).ravel()
    features = sparse.diags(1 / np.maximum(lengths, 1)) @ features
    names, labels = np.unique(classes, return_inverse=True)
    index = {identifier: i for i, identifier in enumerate(identifiers)}
    with gzip.open(DATA / "cora.cites.gz", "rt", encoding="ascii") as source:
        edges = [(index[a], index[b]) for a, b in (line.split() for line in source)]
    src, dst = np.array(edges).T
    adjacency = sparse.csr_matrix((np.ones(len(src)), (src, dst)), shape=(len(labels), len(labels)))
    adjacency = adjacency.maximum(adjacency.T)
    adjacency.setdiag(0)
    adjacency.eliminate_zeros()
    adjacency.data.fill(1)
    return features, labels, names, adjacency


def normalize_adjacency(adjacency):
    with_loops = adjacency + sparse.eye(adjacency.shape[0], format="csr")
    degrees = np.asarray(with_loops.sum(axis=1)).ravel()
    scaling = sparse.diags(degrees ** -0.5)
    return (scaling @ with_loops @ scaling).tocsr()


def split_nodes(labels, rng):
    train, validation, test = [], [], []
    for label in np.unique(labels):
        indices = rng.permutation(np.flatnonzero(labels == label))
        train.extend(indices[:20])
        validation.extend(indices[20:50])
        test.extend(indices[50:])
    return np.array(train), np.array(validation), np.array(test)
