from __future__ import annotations
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, recall_score, precision_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from .features import BINARY, CATEGORICAL, FEATURES, NUMERIC, TARGET


def build_pipeline() -> Pipeline:
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUMERIC),
        ("bin", SimpleImputer(strategy="most_frequent"), BINARY),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([("pre", pre), ("clf", GradientBoostingClassifier(random_state=42))])


def train(df: pd.DataFrame, path: str | None = None) -> dict:
    X_tr, X_te, y_tr, y_te = train_test_split(
        df[FEATURES], df[TARGET], test_size=0.2, stratify=df[TARGET], random_state=42)
    model = build_pipeline().fit(X_tr, y_tr)
    proba = model.predict_proba(X_te)[:, 1]
    pred = (proba >= 0.5).astype(int)
    metrics = {
        "n_train": len(X_tr), "n_test": len(X_te), "positive_rate": round(float(df[TARGET].mean()), 4),
        "roc_auc": round(float(roc_auc_score(y_te, proba)), 3),
        "recall_at_0.5": round(float(recall_score(y_te, pred, zero_division=0)), 3),
        "precision_at_0.5": round(float(precision_score(y_te, pred, zero_division=0)), 3),
    }
    if path:
        joblib.dump(model, path)
    return metrics


def load(path: str):
    return joblib.load(path)
