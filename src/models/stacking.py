"""Custom TimeSeries-aware stacking regressor.

Lives in its own module so pickled stacked models reference a stable import
path -- both the training script and the inference pipeline can unpickle them.

Sklearn's built-in StackingRegressor calls cross_val_predict internally, which
requires the CV splitter to produce a complete partition of the data.
TimeSeriesSplit deliberately does not (the earliest rows never appear in any
validation fold) and so raises "cross_val_predict only works for partitions".

This class manually loops the folds, builds OOF meta-features for rows that
appeared in at least one validation fold, fits the meta-learner on those, then
refits each base learner on the full training set.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import clone


class TimeSeriesStackingRegressor:
    def __init__(self, estimators, final_estimator, cv):
        self.estimators = estimators
        self.final_estimator = final_estimator
        self.cv = cv

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        oof = np.full((len(X), len(self.estimators)), np.nan)
        for tr, va in self.cv.split(X):
            for j, (_, est) in enumerate(self.estimators):
                fold_est = clone(est).fit(X[tr], y[tr])
                oof[va, j] = fold_est.predict(X[va])
        seen = ~np.isnan(oof).any(axis=1)
        if seen.sum() < 5:
            raise RuntimeError(f"too few OOF rows: {int(seen.sum())}")
        self.final_estimator_ = clone(self.final_estimator).fit(oof[seen], y[seen])
        self.fitted_base_ = [(n, clone(e).fit(X, y)) for n, e in self.estimators]
        return self

    def predict(self, X):
        base = np.column_stack([e.predict(X) for _, e in self.fitted_base_])
        return self.final_estimator_.predict(base)
