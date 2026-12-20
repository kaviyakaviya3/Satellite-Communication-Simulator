import os, secrets
BASE = os.path.dirname(os.path.abspath(__file__))
class Config:
    # Set SECRET_KEY in the environment for production; a random key is used otherwise (sessions reset on restart).
    SECRET_KEY = os.environ.get("SECRET_KEY") or secrets.token_hex(32)
    DATABASE = os.environ.get("DATABASE", os.path.join(BASE, "database", "simulator.db"))
    MODEL_PATH = os.path.join(BASE, "models", "link_quality.joblib")
    TARGET_BER = float(os.environ.get("TARGET_BER", "1e-3"))
    MARGIN_DB = float(os.environ.get("MARGIN_DB", "1.0"))
