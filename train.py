"""Train on synthetic data (default) or your own CSV with the columns in app/features.py.
Usage: python train.py [--csv your_data.csv] [--out model.joblib]"""
import argparse
import json
import pandas as pd
from app.model import train
from app.synthetic import make_synthetic

p = argparse.ArgumentParser()
p.add_argument("--csv")
p.add_argument("--out", default="model.joblib")
a = p.parse_args()
df = pd.read_csv(a.csv) if a.csv else make_synthetic()
print("data:", a.csv or "SYNTHETIC")
print(json.dumps(train(df, a.out), indent=2))
