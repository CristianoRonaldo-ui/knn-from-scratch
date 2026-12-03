"""Tests for cross_validation.py."""

import pytest

from cross_validation import cross_validate, find_best_k, k_fold_indices


def test_k_fold_indices_creates_n_folds():
    folds = k_fold_indices(10, 5)
    assert len(folds) == 5


def test_k_fold_every_sample_validated_exactly_once():
    folds = k_fold_indices(10, 3)
    all_val = []
    for _, val_indices in folds:
        all_val.extend(val_indices)
    assert sorted(all_val) == list(range(10))


def test_k_fold_train_and_val_do_not_overlap():
    for train_indices, val_indices in k_fold_indices(10, 3):
        assert set(train_indices).isdisjoint(val_indices)
        assert len(train_indices) + len(val_indices) == 10


def test_k_fold_invalid_n_folds_raises():
    with pytest.raises(ValueError):
        k_fold_indices(10, 1)
    with pytest.raises(ValueError):
        k_fold_indices(3, 5)


# Two well-separated clusters, labels interleaved so every fold sees both.
X_TOY = [[0.0], [100.0], [1.0], [101.0], [2.0], [102.0], [3.0], [103.0], [4.0], [104.0]]
Y_TOY = ["A", "B", "A", "B", "A", "B", "A", "B", "A", "B"]


def test_cross_validate_perfect_on_separated_clusters():
    assert cross_validate(X_TOY, Y_TOY, k=1, n_folds=5) == 1.0


def test_cross_validate_length_mismatch_raises():
    with pytest.raises(ValueError):
        cross_validate(X_TOY, Y_TOY[:-1], k=1)


def test_find_best_k_tie_picks_larger_k():
    best_k, scores = find_best_k(X_TOY, Y_TOY, [1, 3], n_folds=5)
    assert scores == {1: 1.0, 3: 1.0}
    assert best_k == 3


def test_find_best_k_prefers_small_k_for_rare_class():
    # Only 2 "B" points: with k=7 the many "A" neighbors outvote them.
    X = [[0.0], [100.0], [1.0], [101.0], [2.0], [3.0], [4.0], [5.0], [6.0], [7.0]]
    y = ["A", "B", "A", "B", "A", "A", "A", "A", "A", "A"]
    best_k, scores = find_best_k(X, y, [1, 7], n_folds=5)
    assert scores[1] > scores[7]
    assert best_k == 1


def test_find_best_k_empty_candidates_raises():
    with pytest.raises(ValueError):
        find_best_k(X_TOY, Y_TOY, [])
