import os, sqlite3
SCHEMA = """
CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT UNIQUE NOT NULL,
  email TEXT UNIQUE NOT NULL, password_hash TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS simulations(id INTEGER PRIMARY KEY AUTOINCREMENT,
  user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE, created_at TEXT DEFAULT CURRENT_TIMESTAMP,
  snr_db REAL, tx_power_w REAL, noise_dbm REAL, freq_ghz REAL, bandwidth_mhz REAL, fading_db REAL,
  distance_km REAL, weather_db REAL, effective_snr_db REAL, simulated INTEGER DEFAULT 1);
CREATE TABLE IF NOT EXISTS prediction_results(id INTEGER PRIMARY KEY AUTOINCREMENT,
  simulation_id INTEGER NOT NULL REFERENCES simulations(id) ON DELETE CASCADE, quality TEXT, confidence REAL,
  created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS modulation_results(id INTEGER PRIMARY KEY AUTOINCREMENT,
  simulation_id INTEGER NOT NULL REFERENCES simulations(id) ON DELETE CASCADE, modulation TEXT, ber REAL,
  spectral_efficiency REAL, data_rate_mbps REAL, required_snr_db REAL, recommended INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS alerts(id INTEGER PRIMARY KEY AUTOINCREMENT,
  user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  simulation_id INTEGER REFERENCES simulations(id) ON DELETE CASCADE, message TEXT,
  created_at TEXT DEFAULT CURRENT_TIMESTAMP);
"""
def connect(path):
    c = sqlite3.connect(path); c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys=ON"); return c
def init_db(path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    c = connect(path); c.executescript(SCHEMA); c.commit(); c.close()
