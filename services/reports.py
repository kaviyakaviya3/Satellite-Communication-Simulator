import io
import pandas as pd
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
def history_csv(rows):
    return pd.DataFrame([dict(r) for r in rows]).to_csv(index=False)
def pdf_report(sim, pred, mods):
    buf = io.BytesIO(); c = canvas.Canvas(buf, pagesize=A4); y = 800
    def line(t, f="Helvetica", s=10):
        nonlocal y; c.setFont(f, s); c.drawString(50, y, t); y -= 16
    line("Satellite Link Simulation Report (SIMULATED DATA)", "Helvetica-Bold", 15); y -= 6
    line(f"Simulation #{sim['id']}  |  {sim['created_at']} UTC")
    for k, u in [("snr_db", "dB"), ("tx_power_w", "W"), ("noise_dbm", "dBm"), ("freq_ghz", "GHz"), ("bandwidth_mhz", "MHz"),
                 ("fading_db", "dB"), ("distance_km", "km"), ("weather_db", "dB"), ("effective_snr_db", "dB")]:
        line(f"{k}: {sim[k]:.2f} {u}")
    line(f"Predicted quality: {pred['quality']} (confidence {pred['confidence']:.2f})", "Helvetica-Bold"); y -= 6
    line("Modulation  | Req. SNR dB | BER | Mbps | Recommended", "Helvetica-Bold")
    for m in mods:
        line(f"{m['modulation']:8s} | {m['required_snr_db']:.1f} | {m['ber']:.2e} | {m['data_rate_mbps']:.1f} | {'YES' if m['recommended'] else ''}")
    y -= 10; line("Disclaimer: software simulation (AWGN, uncoded). Not a real satellite link or hardware control.", "Helvetica-Oblique", 8)
    c.save(); return buf.getvalue()
