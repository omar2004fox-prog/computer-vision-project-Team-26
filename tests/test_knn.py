"""Tests for the from-scratch nearest-neighbour code. scikit-learn is used ONLY here, as a reference."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import f1_score, accuracy_score
from knn import (Standardiser, distances, neighbours, vote, KNN, one_nn,
                 accuracy, macro_f1, confusion_matrix)

rng = np.random.default_rng(0)
X = rng.normal(size=(300, 20)).astype(np.float32)
y = rng.integers(0, 5, 300)
Q = rng.normal(size=(80, 20)).astype(np.float32)


def test_distances_match_brute_force():
    D = distances(Q[:5], X[:7], "euclidean")
    ref = np.array([[np.linalg.norm(q - x) for x in X[:7]] for q in Q[:5]])
    assert np.allclose(D, ref, atol=1e-4)
    C = distances(Q[:5], X[:7], "cosine")
    ref = np.array([[1 - q @ x / np.linalg.norm(q) / np.linalg.norm(x) for x in X[:7]] for q in Q[:5]])
    assert np.allclose(C, ref, atol=1e-5)


def test_1nn_matches_sklearn():
    ref = KNeighborsClassifier(1, algorithm="brute").fit(X, y).predict(Q)
    assert (one_nn(X, y, Q) == ref).all()


def test_knn_matches_sklearn_when_no_tie():
    for metric in ("euclidean", "cosine"):
        k = 5
        ours = KNN(k, metric).fit(X, y).predict(Q)
        ref = KNeighborsClassifier(k, metric=metric, algorithm="brute").fit(X, y).predict(Q)
        nb = y[neighbours(Q, X, k, metric)]
        counts = np.array([np.bincount(r, minlength=5) for r in nb])
        no_tie = (counts == counts.max(1, keepdims=True)).sum(1) == 1
        assert (ours[no_tie] == ref[no_tie]).all()


def test_tie_broken_by_nearest_neighbour():
    nb_labels = np.array([[3, 1, 1, 3, 2]])          # classes 1 and 3 both have 2 votes
    assert vote(nb_labels, 5, 4)[0] == 3             # nearest neighbour is class 3
    assert vote(np.array([[2, 1, 1]]), 3, 4)[0] == 1  # clear majority wins


def test_standardiser_uses_train_statistics_only():
    s = Standardiser().fit(X)
    Z = s.transform(X)
    assert np.allclose(Z.mean(0), 0, atol=1e-5) and np.allclose(Z.std(0), 1, atol=1e-4)
    Xc = X.copy(); Xc[:, 0] = 7.0                     # constant column must not crash
    assert np.isfinite(Standardiser().fit(Xc).transform(Xc)).all()


def test_metrics_match_sklearn():
    p = rng.integers(0, 5, 300)
    assert np.isclose(accuracy(y, p), accuracy_score(y, p))
    assert np.isclose(macro_f1(y, p, 5), f1_score(y, p, average="macro"))
    assert confusion_matrix(y, p, 5).sum() == 300
