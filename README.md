# Stroke-Risk-API

A FastAPI service that serves a stroke-risk model, with validated inputs, a training script, tests and a model card.

> Built with AI assistance (Claude). Author: Jairus Otana Mulongo. **Demonstration only, not for clinical use.** By default the model is trained on synthetic data, so its outputs mean nothing about real people. See [MODEL_CARD.md](MODEL_CARD.md).

## Run

```bash
pip install -r requirements.txt
python train.py                 # trains on synthetic data and writes model.joblib
uvicorn app.main:app --reload
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{
  "age": 70, "avg_systolic_bp": 160, "avg_diastolic_bp": 95, "bmi": 27,
  "current_smoker": 1, "alcohol_current": 0, "hist_hypertension": 1,
  "hist_diabetes": 1, "sex": "Men"}'
pytest
```

To train on your own data, use `python train.py --csv your_file.csv` with the columns listed in `app/features.py`.

## What is in the repo

- `app/features.py`: shared feature schema.
- `app/model.py`: preprocessing and gradient boosting pipeline, training and evaluation.
- `app/main.py`: `/predict` and `/health` endpoints, with range checks (for example age 18 to 110).
- `app/synthetic.py`: synthetic data generator for demos and tests.
- `tests/`: checks for valid output, validation errors, risk ordering and training metrics.

Related work: [Stroke-Prediction-Ensemble](https://github.com/JairusTheAnalyst/Stroke-Prediction-Ensemble), the thesis notebook on Kenya STEPS 2015.
