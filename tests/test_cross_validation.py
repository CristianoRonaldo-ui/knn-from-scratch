"""Tests for cross_validation.py."""

import pytest

from cross_validation import k_fold_indices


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
