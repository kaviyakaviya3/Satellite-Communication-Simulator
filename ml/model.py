import os, json
import numpy as np, pandas as pd, joblib
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
FEATURES = ["snr_db", "noise_dbm", "fading_db", "bandwidth_mhz", "tx_power_w", "distance_km", "weather_db"]
CLASSES = ["Excellent", "Good", "Moderate", "Poor"]

def label_from_margin(eff):
    return np.where(eff >= 20, "Excellent", np.where(eff >= 13, "Good", np.where(eff >= 7, "Moderate", "Poor")))

def generate_dataset(n=6000, seed=42):
    """SIMULATED data. Label = thresholds on effective SNR (snr - fading - weather) plus Gaussian jitter,
    so the model learns this synthetic rule; it says nothing about real satellite links."""
    r = np.random.default_rng(seed)
    df = pd.DataFrame(dict(snr_db=r.uniform(-5, 35, n), noise_dbm=r.uniform(-120, -80, n), fading_db=r.uniform(0, 15, n),
        bandwidth_mhz=r.uniform(1, 100, n), tx_power_w=r.uniform(1, 200, n), distance_km=r.uniform(500, 36000, n),
        weather_db=r.uniform(0, 12, n)))
    eff = df.snr_db - df.fading_db - df.weather_db + r.normal(0, 1.5, n)
    df["quality"] = label_from_margin(eff); return df

def train(model_path, data_csv=None, seed=42):
    df = generate_dataset(seed=seed)
    if data_csv: df.to_csv(data_csv, index=False)
    Xtr, Xte, ytr, yte = train_test_split(df[FEATURES], df.quality, test_size=0.2, random_state=seed, stratify=df.quality)
    cands = {"RandomForest": make_pipeline(StandardScaler(), RandomForestClassifier(150, random_state=seed)),
             "LogisticRegression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))}
    cv = {n: float(cross_val_score(m, Xtr, ytr, cv=5, scoring="f1_macro").mean()) for n, m in cands.items()}
    best = max(cv, key=cv.get); res = {"cv_f1_macro_train_only": cv, "selected": best, "test": {}}
    for n, m in cands.items():
        m.fit(Xtr, ytr); p = m.predict(Xte)
        pr, rc, f1, _ = precision_recall_fscore_support(yte, p, average="macro", zero_division=0)
        res["test"][n] = dict(accuracy=accuracy_score(yte, p), precision=pr, recall=rc, f1=f1,
                              confusion_matrix=confusion_matrix(yte, p, labels=CLASSES).tolist())
    res["labels"] = CLASSES
    res["note"] = "Synthetic data only; accuracy does not establish real-world satellite performance."
    joblib.dump(cands[best], model_path)
    json.dump(res, open(os.path.join(os.path.dirname(model_path), "metrics.json"), "w"), indent=2)
    return res

_cache = {}
def predict(model_path, feats):
    if model_path not in _cache:
        if not os.path.exists(model_path): train(model_path)
        _cache[model_path] = joblib.load(model_path)
    m = _cache[model_path]; X = pd.DataFrame([[feats[f] for f in FEATURES]], columns=FEATURES)
    pr = m.predict_proba(X)[0]; i = int(np.argmax(pr))
    return str(m.classes_[i]), float(pr[i])
if __name__ == "__main__":
    import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from config import Config
    print(json.dumps(train(Config.MODEL_PATH, "sample_data/synthetic_dataset.csv"), indent=1))
