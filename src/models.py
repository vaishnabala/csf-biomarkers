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
