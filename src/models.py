"""Classifiers and feature selection shared by the naive and rigorous pipelines."""

from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.config import SEED

N_PROTEINS = 20  # fixed in advance, never tuned


def logistic():
    return LogisticRegression(max_iter=5000)


def xgboost():
    return XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.1, subsample=0.8,
                         colsample_bytree=0.8, n_jobs=1, random_state=SEED)


MODELS = {"Logistic regression": logistic, "XGBoost": xgboost}


def top_proteins(k: int = N_PROTEINS):
    """Keep the k proteins with the strongest group difference (two-group F = t squared)."""
    return SelectKBest(f_classif, k=k)


def selecting(model):
    """Scale and select proteins inside the pipeline, so both are re-fitted on each fold."""
    return make_pipeline(StandardScaler(), top_proteins(), model)


def lasso(C: float = 0.1):
    return LogisticRegression(l1_ratio=1, solver="liblinear", C=C, max_iter=5000,
                              random_state=SEED)


LASSO_GRID = {"lasso__C": [0.02, 0.03, 0.05, 0.08, 0.12, 0.2, 0.3, 0.5, 1.0]}
XGB_GRID = {"xgb__max_depth": [2, 3], "xgb__n_estimators": [100, 300]}


def xgboost_tunable():
    return XGBClassifier(learning_rate=0.05, subsample=0.8, colsample_bytree=0.3, n_jobs=4,
                         random_state=SEED)
