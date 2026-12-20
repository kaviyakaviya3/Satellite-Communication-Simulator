"""Gray-coded BPSK/QPSK/16-QAM/64-QAM over AWGN. SNR here is Es/N0 (dB) with symbol rate = B/(1+rolloff),
unit average symbol energy, no coding. Eb/N0 = Es/N0 / k (k = bits per symbol)."""
import numpy as np
from scipy.special import erfc
MODS = {"BPSK": 1, "QPSK": 2, "16-QAM": 4, "64-QAM": 6}
ROLLOFF = 0.25

def qfunc(x): return 0.5 * erfc(np.asarray(x, float) / np.sqrt(2))

def theoretical_ber(mod, esn0_db):
    k = MODS[mod]; ebn0 = 10 ** (np.asarray(esn0_db, float) / 10) / k
    if k <= 2: return qfunc(np.sqrt(2 * ebn0))
    M = 2 ** k  # Gray-coded square M-QAM, nearest-neighbour approximation
    return (4 / k) * (1 - 1 / np.sqrt(M)) * qfunc(np.sqrt(3 * k / (M - 1) * ebn0))

def spectral_efficiency(mod): return MODS[mod] / (1 + ROLLOFF)  # bit/s/Hz
def data_rate_mbps(mod, bw_mhz): return spectral_efficiency(mod) * bw_mhz

def constellation(mod):
    """Array indexed by symbol value (bit pattern); unit average energy; Gray mapping per axis."""
    k = MODS[mod]
    if k == 1: return np.array([-1 + 0j, 1 + 0j])
    m = k // 2; L = 2 ** m; lev = np.zeros(L)
    for pos in range(L): lev[pos ^ (pos >> 1)] = 2 * pos - (L - 1)
    pts = np.array([lev[v >> m] + 1j * lev[v & (L - 1)] for v in range(2 ** k)])
    return pts / np.sqrt(np.mean(np.abs(pts) ** 2))

def monte_carlo_ber(mod, esn0_db, n_sym=20000, seed=42):
    rng = np.random.default_rng(seed); k = MODS[mod]; pts = constellation(mod)
    sym = rng.integers(0, 2 ** k, n_sym); esn0 = 10 ** (esn0_db / 10)
    s = np.sqrt(1 / (2 * esn0))
    rx = pts[sym] + s * (rng.standard_normal(n_sym) + 1j * rng.standard_normal(n_sym))
    det = np.argmin(np.abs(rx[:, None] - pts[None, :]), axis=1)
    diff = sym ^ det; errs = sum(int(np.sum((diff >> j) & 1)) for j in range(k))
    return errs / (n_sym * k), rx

def required_esn0_db(mod, target_ber):
    lo, hi = -10.0, 60.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if theoretical_ber(mod, mid) > target_ber: lo = mid
        else: hi = mid
    return hi

def recommend(eff_snr_db, target_ber=1e-3, margin_db=1.0):
    table = []
    for mod, k in MODS.items():
        req = float(required_esn0_db(mod, target_ber))
        table.append(dict(modulation=mod, bits_per_symbol=k, required_snr_db=req,
                          ber=float(theoretical_ber(mod, eff_snr_db)), spectral_efficiency=spectral_efficiency(mod),
                          feasible=bool(eff_snr_db - margin_db >= req)))
    ok = [t for t in table if t["feasible"]]
    if ok:
        best = max(ok, key=lambda t: t["bits_per_symbol"]); fallback = False
        reason = (f"{best['modulation']} is the highest-order scheme whose required SNR "
                  f"({best['required_snr_db']:.1f} dB for BER<={target_ber:g}) plus {margin_db:g} dB margin fits the effective SNR of {eff_snr_db:.1f} dB.")
    else:
        best = table[0]; fallback = True
        reason = f"No scheme meets BER<={target_ber:g} with margin at {eff_snr_db:.1f} dB; safe fallback to BPSK."
    return best["modulation"], reason, fallback, table
