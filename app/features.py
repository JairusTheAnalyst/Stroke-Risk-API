"""Feature schema shared by training and the API (mirrors the engineered STEPS-style features)."""
NUMERIC = ["age", "avg_systolic_bp", "avg_diastolic_bp", "bmi"]
BINARY = ["current_smoker", "alcohol_current", "hist_hypertension", "hist_diabetes"]
CATEGORICAL = ["sex"]  # "Men" / "Women"
FEATURES = NUMERIC + BINARY + CATEGORICAL
TARGET = "stroke"
