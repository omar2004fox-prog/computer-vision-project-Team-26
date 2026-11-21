"""
Step 4 - Nearest-neighbour classifiers from scratch (NumPy only, no scikit-learn neighbours).

  Standardiser : z-score every feature with TRAIN mean and std (fit on TRAIN only!)
  distances    : vectorised Euclidean and cosine distance between all queries and all TRAIN rows
  neighbours   : indices of the k nearest TRAIN images, sorted nearest first
  vote         : K-NN majority vote; ties broken by the nearest neighbour
  1-NN         : K = 1, Euclidean
"""
import numpy as np


class Standardiser:
    def fit(self, X):
        self.mean_ = X.mean(axis=0)
        sd = X.std(axis=0)
        sd[sd < 1e-12] = 1.0                  # constant features: avoid division by zero
        self.std_ = sd
        return self

    def transform(self, X):
        return ((X - self.mean_) / self.std_).astype(np.float32)


def distances(Q, X, metric="euclidean"):
    """All distances between query rows Q (m x d) and TRAIN rows X (n x d) -> (m x n).
    Euclidean uses ||q - x||^2 = ||q||^2 + ||x||^2 - 2 q.x  (one matrix product, no pair loop).
    Cosine distance = 1 - cos(angle between q and x): ignores vector length, only direction."""
    if metric == "euclidean":
        d2 = (Q ** 2).sum(1)[:, None] + (X ** 2).sum(1)[None, :] - 2.0 * (Q @ X.T)
        return np.sqrt(np.maximum(d2, 0.0))   # tiny negatives from rounding -> 0
    if metric == "cosine":
        Qn = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-12)
        Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
        return 1.0 - Qn @ Xn.T
    raise ValueError(metric)


def neighbours(Q, X, k, metric="euclidean", batch=512):
    """Indices of the k nearest TRAIN rows for every query, nearest first.
    Queries are processed in batches (a loop over query chunks, never over pairs)."""
    out = np.empty((len(Q), k), dtype=np.int64)
    for s in range(0, len(Q), batch):
        D = distances(Q[s:s + batch], X, metric)
        part = np.argpartition(D, kth=min(k, D.shape[1] - 1), axis=1)[:, :k]   # k smallest, unordered
        order = np.take_along_axis(D, part, axis=1).argsort(axis=1, kind="stable")
        out[s:s + batch] = np.take_along_axis(part, order, axis=1)
    return out


def vote(nb_labels, k, n_classes):
    """Majority vote over the first k neighbours (uniform weights).
    Tie: among the tied classes, pick the class of the NEAREST neighbour."""
    nb = nb_labels[:, :k]
    rows = np.arange(len(nb))[:, None]
    counts = np.zeros((len(nb), n_classes), dtype=np.int64)
    np.add.at(counts, (np.broadcast_to(rows, nb.shape), nb), 1)
    tied = counts == counts.max(axis=1, keepdims=True)          # classes with the top count
    first = np.argmax(tied[rows, nb], axis=1)                   # nearest neighbour in a tied class
    return nb[np.arange(len(nb)), first]


class KNN:
    def __init__(self, k=1, metric="euclidean"):
        self.k, self.metric = k, metric

    def fit(self, X, y):
        self.X_, self.y_ = X, np.asarray(y)
        self.n_classes_ = int(self.y_.max()) + 1
        return self

    def predict(self, Q):
        nb = self.y_[neighbours(Q, self.X_, self.k, self.metric)]
        return vote(nb, self.k, self.n_classes_)


def one_nn(X_train, y_train, X_query):
    return KNN(1, "euclidean").fit(X_train, y_train).predict(X_query)


# ---------------------------------------------------------------- metrics
def confusion_matrix(y_true, y_pred, n_classes):
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm                                   # rows = true class, columns = predicted


def accuracy(y_true, y_pred):
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def macro_f1(y_true, y_pred, n_classes):
    """F1 per class, then the plain average: every breed counts equally."""
    cm = confusion_matrix(y_true, y_pred, n_classes)
    tp = np.diag(cm).astype(float)
    prec = np.divide(tp, cm.sum(0), out=np.zeros_like(tp), where=cm.sum(0) > 0)
    rec = np.divide(tp, cm.sum(1), out=np.zeros_like(tp), where=cm.sum(1) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
    return float(f1.mean())
