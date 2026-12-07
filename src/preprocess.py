"""Cleaning of protein intensities, written so it can be fitted on training people only."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class ProteinCleaner(TransformerMixin, BaseEstimator):
    """Filter -> log2 -> median-centre each person -> impute low values.

    Everything learned from several people is learned in fit():
      - which proteins to keep (at most `max_missing` missing)
      - the reference proteins for centring (always detected, so a person with many
        missing scarce proteins does not get a falsely high median)
      - the low value used to fill each protein's gaps (`impute_quantile` of that protein)
    """

    def __init__(self, max_missing=0.30, impute_quantile=0.01, impute=True):
        self.max_missing = max_missing
        self.impute_quantile = impute_quantile
        self.impute = impute

    def fit(self, X: pd.DataFrame, y=None):
        missing = X.isna().mean()
        self.kept_ = X.columns[missing <= self.max_missing]
        self.reference_ = X.columns[missing == 0]
        if len(self.reference_) == 0:
            raise ValueError("No always-detected proteins to use as a reference")
        logged = np.log2(X)
        self.reference_level_ = logged[self.reference_].median(axis=1).median()
        self.fill_ = self._centre(logged).quantile(self.impute_quantile)
        return self

    def _centre(self, logged: pd.DataFrame) -> pd.DataFrame:
        shift = logged[self.reference_].median(axis=1) - self.reference_level_
        return logged[self.kept_].sub(shift, axis=0)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self)
        clean = self._centre(np.log2(X))
        return clean.fillna(self.fill_) if self.impute else clean

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self)
        return self.kept_.to_numpy()
