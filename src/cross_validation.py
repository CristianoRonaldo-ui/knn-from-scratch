"""K-fold cross-validation for choosing the best k in k-NN."""

from knn import KNNClassifier
from metrics import accuracy


def k_fold_indices(
    n_samples: int, n_folds: int = 5
) -> list[tuple[list[int], list[int]]]:
    """Split indices 0..n_samples-1 into n_folds (train, validation) pairs.

    Each sample appears in exactly one validation fold.
    """
    if n_folds < 2:
        raise ValueError("n_folds must be at least 2.")
    if n_folds > n_samples:
        raise ValueError("n_folds cannot be larger than the number of samples.")

    folds = []
    for i in range(n_folds):
        start = i * n_samples // n_folds
        end = (i + 1) * n_samples // n_folds

        val_indices = list(range(start, end))
        train_indices = list(range(0, start)) + list(range(end, n_samples))

        folds.append((train_indices, val_indices))

    return folds


def cross_validate(
    features: list[list[float]],
    labels: list[str],
    k: int,
    n_folds: int = 5,
) -> float:
    """Return the mean validation accuracy of k-NN across n_folds folds."""
    if len(features) != len(labels):
        raise ValueError("Features and labels must have the same length.")

    scores = []
    for train_indices, val_indices in k_fold_indices(len(features), n_folds):
        X_train = [features[i] for i in train_indices]
        y_train = [labels[i] for i in train_indices]
        X_val = [features[i] for i in val_indices]
        y_val = [labels[i] for i in val_indices]

        model = KNNClassifier(k=k)
        model.fit(X_train, y_train)
        predictions = model.predict(X_val)

        scores.append(accuracy(y_val, predictions))

    return sum(scores) / len(scores)


def find_best_k(
    features: list[list[float]],
    labels: list[str],
    candidate_ks: list[int],
    n_folds: int = 5,
) -> tuple[int, dict[int, float]]:
    """Try each candidate k with cross-validation and return (best_k, scores).

    On a tie, the larger k wins because it gives a smoother, less noisy model.
    """
    if not candidate_ks:
        raise ValueError("candidate_ks must not be empty.")

    scores = {}
    best_k = candidate_ks[0]
    best_score = -1.0

    for k in sorted(candidate_ks):
        score = cross_validate(features, labels, k, n_folds)
        scores[k] = score
        if score >= best_score:
            best_k = k
            best_score = score

    return best_k, scores
