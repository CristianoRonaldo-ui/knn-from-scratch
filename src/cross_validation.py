"""K-fold cross-validation for choosing the best k in k-NN."""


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
