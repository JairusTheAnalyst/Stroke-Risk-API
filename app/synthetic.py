"""Synthetic data generator. The risk relationships are ASSUMED for demonstration; they are not real epidemiology."""
import numpy as np
import pandas as pd


def make_synthetic(n: int = 4000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 90, n)
    df = pd.DataFrame({
        "age": age,
        "avg_systolic_bp": rng.normal(105 + 0.4 * age, 14, n).round(0),
        "avg_diastolic_bp": rng.normal(70 + 0.15 * age, 9, n).round(0),
        "bmi": rng.normal(25, 4.5, n).round(1),
        "current_smoker": rng.binomial(1, 0.1, n),
        "alcohol_current": rng.binomial(1, 0.25, n),
        "hist_hypertension": rng.binomial(1, np.clip(0.03 + age / 250, 0, 1)),
        "hist_diabetes": rng.binomial(1, np.clip(0.01 + age / 600, 0, 1)),
        "sex": rng.choice(["Men", "Women"], n),
    })
    logit = (-6.2 + 0.045 * df.age + 0.012 * (df.avg_systolic_bp - 120)
             + 0.6 * df.current_smoker + 0.7 * df.hist_hypertension + 0.5 * df.hist_diabetes)
    df["stroke"] = rng.binomial(1, 1 / (1 + np.exp(-logit)))
    return df
