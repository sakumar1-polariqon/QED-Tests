"""
Far-field filter for the Black device array (standard part of every Black-device analysis from Nov 10, 2026).

Calibration (black_antenna_calibration_<date>.json, from antenna_calib.py) showed that any modulator produces one
shared pattern across the four pickups — a change in the device's total emission (far field / common regime), not
near-field coupling to the pulsed chip. This module removes that shared component from every measurement so what
remains is the local (near-field) part per pickup, and returns the far-field amplitude itself as the event signal.

    ff = FarField()                               # loads the newest black_antenna_calibration_*.json next to this file
    amp, resid = ff.split(resp_vec, window)       # resp_vec: 4-pickup response (V) in window 'during'|'f0_100'|'f100_300'
    clean = ff.filter_samples(samples, pre_mean)  # per-sample: subtract the far-field projection from a (n,4) array
    score = ff.event_score(resp12)                # whitened matched-filter score on the 12-dim pattern (event detector)

Definitions
    g_w      calibration pattern (4-vector) for window w, unit vector ĝ_w = g_w/|g_w|
    a_w      far-field amplitude  = r_w · ĝ_w            (how much of the global pattern this shot carries)
    n_w      near-field residual  = r_w − a_w ĝ_w        (what is left per pickup after the shared part is removed)
    whitened variants divide each pickup by its null sd before projecting (so the quieter pickup ch3 is not
    swamped by the noisy ch1).
"""
import glob
import json
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WINDOWS = ("during", "f0_100", "f100_300")


class FarField:
    def __init__(self, path=None):
        if path is None:
            cands = sorted(glob.glob(os.path.join(HERE, "black_antenna_calibration_*.json")))
            if not cands:
                raise FileNotFoundError("no black_antenna_calibration_*.json next to farfield.py — run antenna_calib.py first")
            path = cands[-1]
        self.path = path
        c = json.load(open(path))
        self.cal = c
        gp = c["global_pattern"]
        names = gp["dims"]
        self.g12 = np.array(gp["any_modulator_mV"]) / 1000.0          # 12-dim, V
        self.sd12 = np.array(gp["null_sd_mV"]) / 1000.0
        self.w12 = np.array(gp["event_filter_weights"])
        self.null_mean12 = np.array(gp["null_mean_V"])
        self.gw = {}
        for w in WINDOWS:
            idx = [i for i, n in enumerate(names) if n.startswith(("dur" if w == "during" else w) + "_")]
            self.gw[w] = {"g": self.g12[idx], "sd": self.sd12[idx]}
        self.session = c.get("session")

    # ---- per-window response vectors --------------------------------------------------------
    def split(self, r, window="during", whiten=True):
        """r: 4-pickup response (V). Returns (far-field amplitude in V-equivalent along ĝ, near-field residual 4-vector)."""
        g = self.gw[window]["g"]; sd = self.gw[window]["sd"]
        r = np.asarray(r, float)
        if whiten:
            gw = g / sd; rw = r / sd
            u = gw / (np.linalg.norm(gw) or 1e-12)
            a = float(rw @ u)
            resid = (rw - a * u) * sd            # back to volts per pickup
            amp = a * np.linalg.norm(g) / np.linalg.norm(gw)  # scale to the un-whitened pattern length
            return amp, resid
        u = g / (np.linalg.norm(g) or 1e-12)
        a = float(r @ u)
        return a, r - a * u

    # ---- per-sample streaming filter ---------------------------------------------------------
    def filter_samples(self, samples, pre_mean, window="during"):
        """samples: (n,4) array of pickup readings (V); pre_mean: (4,) pre-window mean.
        Returns (clean (n,4) with the far-field projection removed, far-field amplitude per sample (n,))."""
        X = np.asarray(samples, float) - np.asarray(pre_mean, float)
        g = self.gw[window]["g"]; sd = self.gw[window]["sd"]
        gw = g / sd; u = gw / (np.linalg.norm(gw) or 1e-12)
        A = (X / sd) @ u
        clean = (X / sd - np.outer(A, u)) * sd + pre_mean
        return clean, A * np.linalg.norm(g) / np.linalg.norm(gw)

    # ---- event detector on the 12-dim pattern -----------------------------------------------
    def event_score(self, r12):
        """r12: 12-dim response (during, f0_100, f100_300 × ch0..3, V, pre-subtracted). Whitened matched-filter score;
        0 ≈ WAIT, ≈ |g|²/σ² for a calibration-sized event."""
        return float((np.asarray(r12, float) - self.null_mean12) @ self.w12)

    def own_pickup_residual(self, r, chip, window="during"):
        """near-field candidate for a given chip: the residual on that chip's own pickup after far-field removal."""
        _, resid = self.split(r, window)
        return float(resid[chip])

    def describe(self):
        return (f"far-field calibration {self.session}: pattern |g| during {np.linalg.norm(self.gw['during']['g'])*1000:.0f} mV, "
                f"f0_100 {np.linalg.norm(self.gw['f0_100']['g'])*1000:.0f} mV, f100_300 {np.linalg.norm(self.gw['f100_300']['g'])*1000:.0f} mV; "
                f"null sd per pickup (during) {np.round(self.gw['during']['sd']*1000).astype(int).tolist()} mV")
