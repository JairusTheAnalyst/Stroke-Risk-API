# Model card: Stroke-Risk-API

**Status:** demonstration only. Not a medical device and not for clinical or screening use.

## Intended use
Show how a tabular risk model can be trained, validated and served as an API with input checks.

## Data
- By default the model is trained on **synthetic data** (`app/synthetic.py`). The risk relationships in that generator are assumptions written for the demo. They are not real epidemiology, so the model has learned nothing about real stroke risk.
- To use real survey data (for example Kenya STEPS 2015, which is not included here and must be obtained under its own terms), pass a CSV with the columns in `app/features.py` to `python train.py --csv your_file.csv`.

## Model
Scikit-learn pipeline: median imputation and scaling for numeric features, most-frequent imputation for binary features, one-hot encoding for sex, then a gradient boosting classifier. Seed 42, stratified 80/20 split.

## Metrics (synthetic data, one run)
ROC-AUC 0.734; recall 0.049 and precision 0.5 at a 0.5 threshold on 800 test rows (about 5% positive). These describe the synthetic generator, not real patients. The low recall at 0.5 shows why a threshold must be chosen deliberately for a rare outcome.

## Limitations
- Cross-sectional, self-reported outcomes in real survey data mean any model would show association, not future risk.
- No calibration, fairness or subgroup analysis is included.
- Inputs are limited to nine features.
