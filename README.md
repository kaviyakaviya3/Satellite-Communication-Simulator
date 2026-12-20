# AI-Based Satellite Communication Link Quality Prediction & Adaptive Modulation Simulator
**All data is SIMULATED. No real satellite, hardware or live data is used or controlled.**

## Abstract / Objective
Flask web app that simulates a satellite-to-ground link, computes BER for BPSK/QPSK/16-QAM/64-QAM over AWGN, predicts link quality (Excellent/Good/Moderate/Poor) with a scikit-learn model trained on synthetic data, and recommends a modulation with a BPSK fallback.

## Architecture
`simulation/modulation.py` (constellations, theoretical + Monte Carlo BER, adaptive engine) -> `services/link_service.py` (validation, orchestration, SQLite saving) -> `app.py` (routes) -> Jinja/Bootstrap/Chart.js templates. `ml/model.py` generates data, trains and loads the model. `services/reports.py` makes PDF/CSV. `database/db.py` holds the SQLite schema (users, simulations, prediction_results, modulation_results, alerts).

## Communication theory and assumptions
- Gray-coded square constellations with unit average symbol energy; AWGN; uncoded; ideal coherent detection.
- SNR input is Es/N0 (dB); Eb/N0 = Es/N0 / k. BPSK/QPSK: Pb = Q(sqrt(2 Eb/N0)). M-QAM: Pb ~ (4/k)(1-1/sqrt(M)) Q(sqrt(3k/(M-1) Eb/N0)) (nearest-neighbour approximation).
- Effective SNR = SNR - fading (dB) - weather attenuation (dB). Data rate = k * B / (1 + 0.25 roll-off).
- Monte Carlo BER (seeded, 20,000 symbols) is shown beside theory; at very low BER it is too noisy to be meaningful.
- Recommendation: highest-order scheme whose required SNR for the target BER (default 1e-3, env `TARGET_BER`) plus margin (default 1 dB) fits; otherwise BPSK.

## ML methodology
Synthetic dataset (6,000 rows, seed 42, `sample_data/synthetic_dataset.csv`). Labels come from thresholds on effective SNR plus Gaussian jitter, so the model learns this synthetic rule only. Stratified 80/20 split; scaler inside the pipeline (fit on train only); RandomForest vs LogisticRegression chosen by 5-fold CV on the training set; metrics (accuracy, precision, recall, F1, confusion matrix) for both in `models/metrics.json`. Model saved with Joblib. **Accuracy on synthetic data does not establish real-world satellite performance.**

## Run locally (Windows / VS Code)
```
python -m venv venv && venv\Scripts\activate
pip install -r requirements.txt
python -m ml.model        # optional: retrain
python app.py             # http://127.0.0.1:5000
python -m pytest -v
```
## Deploy
`gunicorn wsgi:app` (Procfile included). Set `SECRET_KEY` (and optionally `DATABASE`) as environment variables on Render/Railway/Heroku. SQLite on ephemeral disks resets; use a persistent volume.

## Testing
See `docs/test_results.txt` (actual pytest output).

## Limitations
Uncoded AWGN only; no Doppler, orbit geometry or link-budget derivation of SNR; synthetic labels; no screenshots included.
