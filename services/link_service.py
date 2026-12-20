import numpy as np
from simulation.modulation import recommend, monte_carlo_ber, data_rate_mbps, MODS
from ml.model import predict, FEATURES
class ValidationError(ValueError): pass
RANGES = {"snr_db": (-10, 50, "dB"), "tx_power_w": (0.1, 1000, "W"), "noise_dbm": (-130, -60, "dBm"),
          "freq_ghz": (1, 40, "GHz"), "bandwidth_mhz": (0.1, 500, "MHz"), "fading_db": (0, 30, "dB"),
          "distance_km": (200, 40000, "km"), "weather_db": (0, 30, "dB")}
DEFAULTS = dict(snr_db=18, tx_power_w=50, noise_dbm=-100, freq_ghz=12, bandwidth_mhz=36, fading_db=3, distance_km=35786, weather_db=2)

def validate(raw):
    out = {}
    for k, (lo, hi, u) in RANGES.items():
        try: v = float(raw.get(k))
        except (TypeError, ValueError): raise ValidationError(f"{k} must be a number ({u}).")
        if not np.isfinite(v) or not lo <= v <= hi: raise ValidationError(f"{k} must be between {lo} and {hi} {u}.")
        out[k] = v
    return out

def random_params(seed=None):
    r = np.random.default_rng(seed)
    return {k: round(float(r.uniform(*(lo, hi))), 2) for k, (lo, hi) in dict(snr_db=(5, 30), tx_power_w=(10, 200),
        noise_dbm=(-115, -85), freq_ghz=(4, 30), bandwidth_mhz=(5, 100), fading_db=(0, 10), distance_km=(500, 36000), weather_db=(0, 8)).items()}

def run_simulation(raw, model_path, target_ber=1e-3, margin_db=1.0, seed=42):
    p = validate(raw)
    eff = p["snr_db"] - p["fading_db"] - p["weather_db"]  # assumption: fading & rain fade subtract from SNR
    quality, conf = predict(model_path, p)
    rec, reason, fallback, table = recommend(eff, target_ber, margin_db)
    for t in table:
        t["data_rate_mbps"] = data_rate_mbps(t["modulation"], p["bandwidth_mhz"])
        t["mc_ber"] = monte_carlo_ber(t["modulation"], eff, 20000, seed)[0]
    return dict(params=p, effective_snr_db=eff, quality=quality, confidence=conf, recommended=rec,
                reason=reason, fallback=fallback, table=table, simulated=True)

def save(db, user_id, res):
    p = res["params"]
    cur = db.execute("INSERT INTO simulations(user_id,snr_db,tx_power_w,noise_dbm,freq_ghz,bandwidth_mhz,fading_db,distance_km,weather_db,effective_snr_db) VALUES(?,?,?,?,?,?,?,?,?,?)",
        (user_id, p["snr_db"], p["tx_power_w"], p["noise_dbm"], p["freq_ghz"], p["bandwidth_mhz"], p["fading_db"], p["distance_km"], p["weather_db"], res["effective_snr_db"]))
    sid = cur.lastrowid
    db.execute("INSERT INTO prediction_results(simulation_id,quality,confidence) VALUES(?,?,?)", (sid, res["quality"], res["confidence"]))
    for t in res["table"]:
        db.execute("INSERT INTO modulation_results(simulation_id,modulation,ber,spectral_efficiency,data_rate_mbps,required_snr_db,recommended) VALUES(?,?,?,?,?,?,?)",
            (sid, t["modulation"], t["ber"], t["spectral_efficiency"], t["data_rate_mbps"], t["required_snr_db"], int(t["modulation"] == res["recommended"])))
    if res["quality"] == "Poor":
        db.execute("INSERT INTO alerts(user_id,simulation_id,message) VALUES(?,?,?)", (user_id, sid, f"Poor simulated link quality (effective SNR {res['effective_snr_db']:.1f} dB). Fallback: {res['recommended']}."))
    db.commit(); return sid
