import pytest, numpy as np, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app import create_app
from simulation.modulation import theoretical_ber, monte_carlo_ber, recommend, constellation, MODS, required_esn0_db
from services import link_service as ls
from config import Config

@pytest.fixture
def client(tmp_path):
    app = create_app({"DATABASE": str(tmp_path / "t.db"), "TESTING": True, "SECRET_KEY": "x"})
    return app.test_client()
def auth(c):
    c.post("/register", data=dict(username="alice", email="a@b.co", password="password1"))
    return c.post("/login", data=dict(username="alice", password="password1"), follow_redirects=True)
OK = {k: str(v) for k, v in ls.DEFAULTS.items()}

def test_register_login_logout(client):
    assert b"Dashboard" in auth(client).data
    assert client.get("/logout", follow_redirects=True).status_code == 200
    assert client.get("/dashboard").status_code == 302
def test_register_validation(client):
    r = client.post("/register", data=dict(username="a", email="bad", password="x"))
    assert b"Username" in r.data
def test_bad_login(client):
    assert b"Invalid credentials" in client.post("/login", data=dict(username="no", password="no")).data
def test_password_hashed(client):
    auth(client)
    import sqlite3; c = sqlite3.connect(client.application.config["DATABASE"])
    assert c.execute("SELECT password_hash FROM users").fetchone()[0] != "password1"
def test_bpsk_known_value():
    assert theoretical_ber("BPSK", 9.6) == pytest.approx(1e-5, rel=0.2)  # Eb/N0 9.6 dB -> ~1e-5
def test_ber_ordering():
    b = [float(theoretical_ber(m, 15)) for m in MODS]; assert b == sorted(b)
def test_monte_carlo_matches_theory():
    for m, s in [("BPSK", 4), ("QPSK", 7), ("16-QAM", 12), ("64-QAM", 18)]:
        mc = monte_carlo_ber(m, s, 100000)[0]; th = float(theoretical_ber(m, s)); assert mc == pytest.approx(th, rel=0.2)
def test_constellation_unit_energy():
    for m in MODS: p = constellation(m); assert np.mean(abs(p) ** 2) == pytest.approx(1) and len(p) == 2 ** MODS[m]
def test_recommend_high_and_fallback():
    assert recommend(35)[0] == "64-QAM"
    m, _, fb, _ = recommend(-5); assert m == "BPSK" and fb
    assert required_esn0_db("QPSK", 1e-3) > required_esn0_db("BPSK", 1e-3) - 0.1
def test_validation_errors():
    with pytest.raises(ls.ValidationError): ls.validate({**OK, "snr_db": "abc"})
    with pytest.raises(ls.ValidationError): ls.validate({**OK, "bandwidth_mhz": "-5"})
def test_ml_prediction():
    assert ls.run_simulation(OK, Config.MODEL_PATH)["quality"] in ("Excellent", "Good", "Moderate", "Poor")
    assert ls.run_simulation({**OK, "snr_db": "0", "fading_db": "10"}, Config.MODEL_PATH)["quality"] == "Poor"
def test_simulate_route_and_db(client):
    auth(client); r = client.post("/simulate", data=OK); assert b"Recommended" in r.data
    assert b"1" in client.get("/history").data
    assert client.get("/history/1").status_code == 200
def test_invalid_simulation_rejected(client):
    auth(client); assert b"must be between" in client.post("/simulate", data={**OK, "snr_db": "999"}).data
def test_poor_creates_alert(client):
    auth(client); client.post("/simulate", data={**OK, "snr_db": "0", "fading_db": "10"}); assert b"Poor" in client.get("/dashboard").data
def test_history_filter_and_delete(client):
    auth(client); client.post("/simulate", data=OK)
    assert b"<td>1</td>" not in client.get("/history?quality=Nonexistent").data
    client.post("/history/1/delete"); assert client.get("/history/1").status_code == 404
def test_reports(client):
    auth(client); client.post("/simulate", data=OK)
    assert client.get("/report/1.pdf").data.startswith(b"%PDF")
    csv = client.get("/export.csv").data.decode(); assert "effective_snr_db" in csv and "recommended_modulation" in csv
def test_user_isolation(client):
    auth(client); client.post("/simulate", data=OK); client.get("/logout")
    client.post("/register", data=dict(username="bob", email="b@b.co", password="password1")); client.post("/login", data=dict(username="bob", password="password1"))
    assert client.get("/history/1").status_code == 404
