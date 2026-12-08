"""
QED-C executor v2 for the PolariQon Black device — applies the FR-1/Black characterisation findings:

  * system check first (runner), baseline before any pulse (12 firmware-timed PRE reads per shot)
  * every pulse is firmware-timed and SAMPLED THROUGH (PRE 4 / DURING / READ 16): edge-locked record of all edges
  * charge-compensated level readout: level = mean(final window) - mean(shot pre window); the pre level is logged
    as the charge state of the shot; edge response per pulse = mean(0-300 ms after edge) - mean(its 4 PRE reads)
  * radiation-frame statistic alongside: envelope ratio = sd(final window) / sd(pre window)
  * decision rule per chip comes from the in-session calibration (null vs X-recipe), not a placeholder
  * every real shot has a sham twin (identical program and sampling with WAIT in place of every line) in random
    order; QED-C receives the real counts, the sham counts are saved beside them
  * rotation by pulse count: H/sx/x/cx are pulse-count recipes; circuits are transpiled at optimisation level 3 so
    H.H cancels instead of being compiled to X; any rz that survives is logged as a dropped frame rotation
  * v3 (Nov 11, 2026) filter stack, as in black_full_test.py: firmware SYNC whole-period averaging of the ~2.4 kHz
    chip-side oscillation; oscillation frequency/amplitude on all four pickups captured before and after every shot
    (df, ar per chip); in-session far-field pattern (whitened PC1 of the calibration X responses) removed from the
    4-pickup level (ffres); stored-charge regression on the pre-window deviation, slopes from the calibration WAIT
    trials (cc); the per-chip rule chooses among all of these by |d'|
"""
import csv
import json
import random
import statistics as st
import time
from pathlib import Path

from . import black_compiler
from .black_capture import capture

DEVICE = None
CFG = None
SESSION_DIR = None
SHOTS_OVERRIDE = None
CALIB = None          # dict from black_calib (per-chip decision rule)
SIM = None            # Simulator in dry-run
RNG = random.Random(7)

_circuit_counter = 0
EDGE_WINDOW_MS = (0.0, 300.0)
FF_SESSION = None     # {"g": [4] whitened unit pattern, "sd": [4] null sd V} from the calibration block (in-session far field)
CHARGE = None         # {"gm": [4], "b": [4], "a0": [4]} stored-charge regression from the calibration WAIT trials
SPECTRUM_MS = 150
V_PER_COUNT = 3.1 / 4095

# ---- v4 (Nov 12, 2026): GCAP phase capture of every pulse (firmware BK-1 r11) + FFT of every capture ----
from . import gcap as G
import math
GCAP_ON = False       # set by the runner after a successful GCAP probe (or in dry run)
GCAP_CFG = {"pre_ms": 80, "post_ms": 150, "phase_deg": -1}
LINES = dict(G.NOM)   # session chip-line frequencies (Hz), keyed by chip 1..4; tracked from every capture
PHASE_REF, PP_REF, BEAT_REF = {}, {}, {}   # per chip index: circular mean (rad) of the X recipe's own-line phase sum / per-pulse / 4-3 beat
CONTEXT = {"tag": "", "shot": -1, "kind": ""}
GCAP_FAIL = {"n": 0}
CAP_FIELDS = None


def _write_capture_rows(rows):
    global CAP_FIELDS
    if not rows or SESSION_DIR is None: return
    f = SESSION_DIR / "captures.csv"; new = not f.exists()
    if CAP_FIELDS is None: CAP_FIELDS = list(rows[0].keys())
    with f.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CAP_FIELDS, extrasaction="ignore")
        if new: w.writeheader()
        for r in rows: w.writerow(r)


def gcap_pulse(ln, us, sham, partner, meta=None):
    """one pulse as a GCAP capture on the pulsed chip's own pickup (+ partner pickup); WAIT in place of the line for the sham.
    Returns (analysis, spectra) or (None, None) if the capture failed (the pulse is then issued the v3 way by the caller)."""
    c = line_chip(ln); chA = c if c is not None else 0; chB = partner if partner is not None and partner != chA else (chA ^ 1)
    # fixed capture order (lower pickup first) for every capture of a pair: the ESP32 ADC reads the second channel of a frame
    # ~1.6x larger on its own line than the first (Nov 12 run), so X, WAIT, real and sham must all use the same order
    chA, chB = min(chA, chB), max(chA, chB)
    line = "WAIT" if sham else ln
    try:
        if DEVICE.dry_run:
            cap = G.synth_capture(line, us, chA, chB, GCAP_CFG["pre_ms"], GCAP_CFG["post_ms"], LINES)
        else:
            cap = G.gcap(DEVICE, line, us, 20000, 1, chA, chB, GCAP_CFG.get("phase_deg", -1), pre_ms=GCAP_CFG["pre_ms"], post_ms=GCAP_CFG["post_ms"])
        res = G.analyse_capture(cap, LINES); spec = G.spectra(cap)
    except Exception as e:
        GCAP_FAIL["n"] += 1
        if GCAP_FAIL["n"] <= 5: DEVICE.log(f"    GCAP failed ({e}); this pulse falls back to the sampled PULSE")
        return None, None
    if res is None: return None, None
    for ch, r in res["ch"].items():      # rolling line tracking (own line of each captured pickup)
        own = r["own"]
        if abs(r["f_pre"] - LINES[own]) < 3: LINES[own] = 0.8 * LINES[own] + 0.2 * r["f_pre"]
    _write_capture_rows(G.capture_row(cap, res, context=CONTEXT["tag"], shot=CONTEXT["shot"], kind=CONTEXT["kind"], line=ln, driven=int(not sham),
                                      us=us, t_wall=time.strftime("%H:%M:%S"), first_ch=chA, second_ch=chB, **(meta or {})))
    return res, spec


def spectrum(ch, ms=None):
    """raw single-channel capture via firmware SPECTRUM; returns (fs, counts array) or (None, []) if unsupported/dry-run."""
    import re as _re
    if DEVICE is None or DEVICE.dry_run:
        return None, []
    ser = DEVICE.ser; ser.reset_input_buffer(); ser.write(f"SPECTRUM {ch} {ms or SPECTRUM_MS}\n".encode())
    fs = None; vals = []; t0 = time.time()
    while time.time() - t0 < 8:
        ln = ser.readline().decode(errors="ignore").strip()
        if not ln: continue
        if ln.startswith("S "): fs = float(ln.split()[1]); continue
        if ln.startswith("OK") or ln.startswith("ERR") or ln.startswith("Invalid"): break
        if fs is not None and _re.fullmatch(r"[\d ]+", ln): vals += [int(v) for v in ln.split()]
    return fs, vals


def f0_amp(fs, x):
    """oscillation fundamental (Hz, FFT peak 1.2-4 kHz with parabolic interpolation) and band rms amplitude (mV)."""
    try:
        import numpy as np
    except Exception:
        return float("nan"), float("nan")
    if fs is None or len(x) < 200: return float("nan"), float("nan")
    d = np.asarray(x, float); d = d - d.mean(); n = 1 << int(np.ceil(np.log2(len(d) * 4)))
    X = np.abs(np.fft.rfft(d * np.hanning(len(d)), n)); f = np.fft.rfftfreq(n, 1 / fs); m = (f >= 1200) & (f <= 4000)
    k = int(np.argmax(np.where(m, X, 0)))
    if 0 < k < len(X) - 1:
        y0, y1, y2 = np.log(X[k-1] + 1e-9), np.log(X[k] + 1e-9), np.log(X[k+1] + 1e-9); den = y0 - 2*y1 + y2; k = k + (0.5*(y0-y2)/den if den else 0)
    return float(k * fs / n), float(d.std() * V_PER_COUNT * 1000)


def four_spectra(n_chips=4):
    out = [f0_amp(*spectrum(c)) for c in range(n_chips)]
    return [o[0] for o in out], [o[1] for o in out]


class Result:
    def __init__(self, counts, exec_time):
        self.counts, self.exec_time = counts, exec_time

    def get_counts(self, qc=None):
        return self.counts


def _cap(cmd, dur_s, lines, us, pre, nread, during):
    if DEVICE.dry_run:
        return SIM.run(lines, us, pre, nread, during, espavg=CFG["adc"].get("espavg", 4))
    return capture(DEVICE, cmd, dur_s, extra_lines=pre + nread)


def pulse_cmd(line, us, pre, nread, during=True):
    # firmware parses PRE first and truncates the command there, so READ must come BEFORE PRE
    return f"{line} PULSE {us} READ {max(1, nread)} PRE {pre}" + (" DURING" if during else "")


def _band_power(v, dt, lo, hi):
    """Power in [lo, hi] Hz of a sample list (mean removed), per-sample normalised; plain DFT, no numpy needed."""
    import math
    n = len(v)
    if n < 8:
        return 0.0
    m = sum(v) / n
    x = [a - m for a in v]
    pw = 0.0
    for k in range(1, n // 2 + 1):
        f = k / (n * dt)
        if lo <= f <= hi:
            re = sum(x[i] * math.cos(2 * math.pi * k * i / n) for i in range(n))
            im = sum(x[i] * math.sin(2 * math.pi * k * i / n) for i in range(n))
            pw += (re * re + im * im)
    return pw / (n * n)


def antenna_features(pre, final, dt=0.026, n_chips=4):
    """Radiation/antenna-model statistics per chip, comparing the final window with the shot's own pre window.
    The four pickups are treated as an antenna array reading the device's emission; a gate changes the emission's
    intensity, spectrum and angle. Per chip:
      levelcm  : level shift after removing the per-sample common mode (mean of the four pickups)
      envcm    : envelope ratio sd(final)/sd(pre) on the common-mode-removed signal
      share    : change in this pickup's share of the array's total envelope power (angle-like: which direction
                 the emission moved toward); share = sd_c^2 / sum_c sd_c^2
      bandlo   : ratio of 1-5 Hz band power, final/pre          (slow envelope / charge motion band)
      bandhi   : ratio of 5-15 Hz band power, final/pre         (upper band at the ~38 Hz sample rate)
    """
    import statistics as st
    def cm_removed(samples):
        out = []
        for s in samples:
            m = sum(s[2]) / n_chips
            out.append([x - m for x in s[2]])
        return out
    pre_cm, fin_cm = cm_removed(pre), cm_removed(final)
    sd = lambda v: st.pstdev(v) if len(v) > 1 else 0.0
    pre_sd = [sd([r[c] for r in pre_cm]) for c in range(n_chips)]
    fin_sd = [sd([r[c] for r in fin_cm]) for c in range(n_chips)]
    pre_raw_sd = [sd([s[2][c] for s in pre]) for c in range(n_chips)]
    fin_raw_sd = [sd([s[2][c] for s in final]) for c in range(n_chips)]
    tot_pre = sum(x * x for x in pre_raw_sd) or 1e-12
    tot_fin = sum(x * x for x in fin_raw_sd) or 1e-12
    out = {}
    for c in range(n_chips):
        pv = [s[2][c] for s in pre]; fv = [s[2][c] for s in final]
        plo, flo = _band_power(pv, dt, 1, 5), _band_power(fv, dt, 1, 5)
        phi, fhi = _band_power(pv, dt, 5, 15), _band_power(fv, dt, 5, 15)
        out[c] = {
            "levelcm": (st.mean([r[c] for r in fin_cm]) if fin_cm else float("nan")) - (st.mean([r[c] for r in pre_cm]) if pre_cm else float("nan")),
            "envcm": (fin_sd[c] / pre_sd[c]) if pre_sd[c] else float("nan"),
            "share": fin_raw_sd[c] ** 2 / tot_fin - pre_raw_sd[c] ** 2 / tot_pre,
            "bandlo": (flo / plo) if plo else float("nan"),
            "bandhi": (fhi / phi) if phi else float("nan"),
        }
    return out


STATS = ("level", "env", "edgesum", "levelcm", "envcm", "share", "bandlo", "bandhi", "ff_amp", "nf_own", "nf_level", "ffres", "cc", "df", "ar",
         "phproj", "phsin", "phpp", "dfsum", "arprod", "edgemean", "dcjsum", "bproj", "ccar", "dccc")
AUX = None   # set by calibration: {"ccar": {c: slope}, "dccc": {c: [slope, offset]}, "gm": [pre-level grand means]}


def aux_stats(f, c):
    """ccar = cc minus its WAIT-fitted dependence on the oscillation amplitude ratio; dccc = dcjsum minus its WAIT-fitted
    dependence on the shot's pre level (stored charge). nan until calibration has fitted them."""
    nan = float("nan")
    if AUX is None:
        f["ccar"] = nan; f["dccc"] = nan; return f
    k = AUX["ccar"].get(c, AUX["ccar"].get(str(c), 0.0)); sl, off = AUX["dccc"].get(c, AUX["dccc"].get(str(c), [0.0, 0.0]))
    f["ccar"] = f["cc"] - k * (f["ar"] - 1) if f.get("cc") == f.get("cc") and f.get("ar") == f.get("ar") else nan
    d = f.get("dcjsum", nan)
    f["dccc"] = d - (off + sl * (f["pre_mean"] - AUX["gm"][c])) if d == d else nan
    return f
GSTATS = ("phproj", "phsin", "phpp", "dfsum", "arprod", "edgemean", "dcjsum", "bproj", "ph_sum", "ph_pp", "b43_sum", "n_cap")


def gcap_stats(caps, c):
    """phase-domain statistics of chip index c from the GCAP analyses that captured its own pickup (channel c):
    ph_sum  = wrapped sum of the own-line phase jumps (rad); phproj/phsin = cos/sin of ph_sum minus the calibration X reference
    ph_pp   = circular mean per-pulse jump (rad);  phpp = cos(ph_pp - per-pulse reference)
    dfsum   = sum of own-line frequency changes (Hz);  arprod = product of own-line amplitude ratios
    edgemean = mean level 0-50 ms after each pulse minus the pre window (mV);  dcjsum = sum of fitted DC jumps (mV)
    b43_sum = wrapped sum of the 4-3 beat phase jumps on this pickup; bproj = cos(b43_sum - reference)"""
    nan = float("nan")
    rs = [g["ch"][c] for g in caps if c in g["ch"]]
    if not rs:
        return {k: nan for k in GSTATS} | {"n_cap": 0}
    d = [r["lines"][c + 1]["dphi"] for r in rs]; b = [r["beat43"]["dphi"] for r in rs]
    ph_sum = float(G.wrap(sum(d))); ph_pp = float(math.atan2(sum(math.sin(x) for x in d), sum(math.cos(x) for x in d))); b43 = float(G.wrap(sum(b)))
    ar = 1.0
    for r in rs: ar *= r["lines"][c + 1]["ar"]
    return {"ph_sum": ph_sum, "ph_pp": ph_pp, "b43_sum": b43, "n_cap": len(rs),
            "phproj": math.cos(ph_sum - PHASE_REF.get(c, 0.0)), "phsin": math.sin(ph_sum - PHASE_REF.get(c, 0.0)),
            "phpp": math.cos(ph_pp - PP_REF.get(c, 0.0)), "bproj": math.cos(b43 - BEAT_REF.get(c, 0.0)),
            "dfsum": float(sum(r["lines"][c + 1]["df"] for r in rs)), "arprod": float(ar),
            "edgemean": float(st.mean(r["edge_0_50ms"] for r in rs)), "dcjsum": float(sum(r["dc_post"] - r["dc_pre"] for r in rs))}


def reproject(f, c):
    """recompute the reference-dependent statistics after PHASE_REF / PP_REF / BEAT_REF are set."""
    for dd in (f, f.get("gcap_all") or {}):
        if dd.get("ph_sum") == dd.get("ph_sum") and dd.get("ph_sum") is not None:
            dd["phproj"] = math.cos(dd["ph_sum"] - PHASE_REF.get(c, 0.0)); dd["phsin"] = math.sin(dd["ph_sum"] - PHASE_REF.get(c, 0.0))
            dd["phpp"] = math.cos(dd["ph_pp"] - PP_REF.get(c, 0.0)); dd["bproj"] = math.cos(dd["b43_sum"] - BEAT_REF.get(c, 0.0))


def shot_spectrum(rec, n_ch=4):
    """mean amplitude spectrum per pickup and window (pre/during/post) over this shot's captures; nan where a pickup was not captured."""
    import numpy as np
    out = np.full((n_ch, 3, G.NFFT // 2 + 1), np.nan, np.float32); acc = {}
    for d in rec.get("spec") or []:
        for c, sp in d.items(): acc.setdefault(c, []).append(sp)
    for c, L in acc.items(): out[c] = np.nanmean(np.array(L), 0)
    return out

try:
    from .farfield import FarField
    FF = FarField()
except Exception as _e:   # no calibration table yet
    FF = None
    print(f"[black_executor2] far-field filter not loaded: {_e}")


def chip_stats(samples, c):
    v = [s[2][c] for s in samples]
    if len(v) < 2:
        return (v[0] if v else float("nan")), 0.0
    return st.mean(v), st.pstdev(v)


def run_program(ops, sham, log, tm):
    """Execute one shot (real or sham). Returns dict with pre, pulses, final samples."""
    pre_n, edge_pre, edge_post, final_n = tm["pre_reads"], tm["edge_pre_reads"], tm["edge_post_reads"], tm["final_reads"]
    rec = {"sham": sham, "pre": None, "pulses": [], "final": None}
    rec["f_before"], rec["a_before"] = four_spectra()
    rec["pre"] = _cap(pulse_cmd("WAIT", 1000, pre_n, 1), 0.001, [], 1000, pre_n, 1, False)
    t_prog0 = time.time(); t_last = None; rec["spec"] = []
    for i, op in enumerate(ops):
        if op["op"] == "wait":
            if DEVICE.dry_run: continue
            if GCAP_ON and t_last is not None:   # edge-to-edge spacing = max(gap, capture + analysis time)
                time.sleep(max(0.0, op["s"] - (time.time() - t_last)))
            else:
                time.sleep(op["s"])
            continue
        if op["op"] != "pulse":
            continue
        us = int(round(op["ms"] * 1000))
        lines = op["lines"]
        chips = [line_chip(l) for l in lines]
        for j, ln in enumerate(lines):
            last = (j == len(lines) - 1)
            line = "WAIT" if sham else ln
            t_edge = time.time() - t_prog0
            if GCAP_ON:
                partner = next((x for x in chips if x is not None and x != chips[j]), None)
                meta = {"op_idx": i, "gate": op["gate"], "pos_in_op": j, "partner_line": next((l for l in lines if l != ln), ""),
                        "pulse_no": len(rec["pulses"])}
                t_last = time.time(); g, spec = gcap_pulse(ln, us, sham, partner, meta)
                if g is not None:
                    rec["pulses"].append({"idx": i, "line": ln, "driven": not sham, "us": us, "gate": op["gate"], "qubits": op["qubits"],
                                          "t_s": round(t_edge, 3), "samples": [], "g": g})
                    if spec is not None: rec["spec"].append({c: spec[k] for k, c in enumerate(g["ch"])})   # same order as the capture channels
                    if DEVICE.dry_run and SIM is not None:   # keep the level simulator's charge model in step
                        SIM.run([ln] if not sham else [], us, 0, 1, False, espavg=CFG["adc"].get("espavg", 4))
                    continue
            nread = edge_post if last else 2
            s = _cap(pulse_cmd(line, us, edge_pre, nread, True), us / 1e6, [ln] if not sham else [], us, edge_pre, nread, True)
            rec["pulses"].append({"idx": i, "line": ln, "driven": not sham, "us": us, "gate": op["gate"], "qubits": op["qubits"],
                                  "t_s": round(t_edge, 3), "samples": s})
        if not GCAP_ON:   # v3 pacing to the configured gap after the pulse's own sampling
            gap = tm["inter_pulse_gap_s"] - (edge_pre + edge_post) * tm["sample_s"]
            if gap > 0 and not DEVICE.dry_run:
                time.sleep(gap)
    rec["final"] = _cap(pulse_cmd("WAIT", 1000, 0, final_n, False), 0.001, [], 1000, 0, final_n, False)
    rec["f_after"], rec["a_after"] = four_spectra()
    return rec


def session_filters(lvl_vec, pre_vec):
    """in-session far-field removal + stored-charge regression on a 4-pickup level vector (V).
    Returns (ff_amp_session, ffres[4], cc[4]); nan where the session parameters are not set yet."""
    n = len(lvl_vec); nan = float("nan")
    if FF_SESSION is None:
        return nan, [nan] * n, [nan] * n
    sd = FF_SESSION["sd"]; g = FF_SESSION["g"]
    z = [lvl_vec[j] / sd[j] for j in range(n)]; a = sum(z[j] * g[j] for j in range(n))
    res = [(z[j] - a * g[j]) * sd[j] for j in range(n)]
    if CHARGE is None:
        return a, res, [nan] * n
    cc = [res[j] - (CHARGE["a0"][j] + CHARGE["b"][j] * (pre_vec[j] - CHARGE["gm"][j])) for j in range(n)]
    return a, res, cc


def line_chip(line):
    for pfx in ("GATE", "LASER", "IR"):
        if line.startswith(pfx) and line[len(pfx):].isdigit():
            return int(line[len(pfx):]) - 1
    return None


def shot_features(rec, n_chips=4):
    """Per-chip: pre level/sd (charge state), final level/sd, level shift, envelope ratio, per-pulse edge
    responses, and edgesum = sum of the responses at the edges of this chip's own lines (sham: same edges, WAIT)."""
    pre = rec["pre"]
    last_post = [s for s in (rec["pulses"][-1]["samples"] if rec["pulses"] else []) if s[0] == "post"]
    final = last_post + rec["final"]
    feats = {}
    ant = antenna_features(pre, final, dt=(CFG or {}).get("timing", {}).get("sample_s", 0.026), n_chips=n_chips)
    lvl_all = [chip_stats(final, j)[0] - chip_stats(pre, j)[0] for j in range(n_chips)]
    pre_all = [chip_stats(pre, j)[0] for j in range(n_chips)]
    ffs_amp, ffres_all, cc_all = session_filters(lvl_all, pre_all)
    fb, fa = rec.get("f_before") or [float("nan")] * n_chips, rec.get("f_after") or [float("nan")] * n_chips
    ab, aa = rec.get("a_before") or [float("nan")] * n_chips, rec.get("a_after") or [float("nan")] * n_chips
    for c in range(n_chips):
        pm, ps = chip_stats(pre, c)
        fm, fs = chip_stats(final, c)
        edges = []
        for p in rec["pulses"]:
            pp = [s for s in p["samples"] if s[0] == "pre"]
            po = [s for s in p["samples"] if s[0] == "post" and EDGE_WINDOW_MS[0] <= (s[1] or 0) <= EDGE_WINDOW_MS[1]]
            if pp and po:
                edges.append({"line": p["line"], "driven": p["driven"], "resp": chip_stats(po, c)[0] - chip_stats(pp, c)[0]})
        caps_all = [p["g"] for p in rec["pulses"] if p.get("g")]
        caps_own = [p["g"] for p in rec["pulses"] if p.get("g") and line_chip(p["line"]) == c]
        for p in rec["pulses"]:
            if p.get("g") and c in p["g"]["ch"]:
                edges.append({"line": p["line"], "driven": p["driven"], "resp": p["g"]["ch"][c]["edge_0_50ms"] / 1000.0})
        gst = gcap_stats(caps_own, c); gall = gcap_stats(caps_all, c)
        own = [e["resp"] for e in edges if line_chip(e["line"]) == c]
        # far-field filter (standard since Nov 10, 2026): split the 4-pickup level response into the shared far-field
        # amplitude and the near-field residual on this chip's own pickup
        if FF is not None:
            lvl_vec = [chip_stats(final, j)[0] - chip_stats(pre, j)[0] for j in range(n_chips)]
            ff_amp, nf = FF.split(lvl_vec, "during")
            ff_extra = {"ff_amp": ff_amp, "nf_own": float(nf[c]), "nf_level": float(nf[c])}
        else:
            ff_extra = {"ff_amp": float("nan"), "nf_own": float("nan"), "nf_level": float("nan")}
        feats[c] = {"pre_mean": pm, "pre_sd": ps, "final_mean": fm, "final_sd": fs, **ff_extra,
                    "ffres": float(ffres_all[c]), "cc": float(cc_all[c]), "ff_session_amp": float(ffs_amp),
                    "df": float(fa[c] - fb[c]) if fa[c] == fa[c] and fb[c] == fb[c] else float("nan"),
                    "ar": float(aa[c] / ab[c]) if (aa[c] == aa[c] and ab[c] and ab[c] == ab[c]) else float("nan"),
                    "f0_before": float(fb[c]), "amp_before_mV": float(ab[c]),
                    "level": fm - pm, "env": (fs / ps) if ps else float("nan"),
                    "edgesum": sum(own) if own else 0.0, "n_own_edges": len(own), "edges": edges, **ant[c], **gst, "gcap_all": gall}
        aux_stats(feats[c], c)
    return feats


def decide_bits(feats, n_clbits, measures):
    bits = ["0"] * n_clbits
    detail = {}
    for m in measures:
        q = str(m["qubit"])
        c = CFG["qubits"][q]["channel"]
        rule = (CALIB or {}).get("rules", {}).get(str(c))
        f = feats[c]
        if rule:
            x = f[rule["stat"]]
            hit = (x >= rule["threshold"]) if rule["sign"] > 0 else (x <= rule["threshold"])
        else:  # fallback: config threshold on level, either direction
            x = f["level"]; hit = abs(x) >= CFG["qubits"][q]["threshold"]
        bits[n_clbits - 1 - m["clbit"]] = "1" if hit else "0"
        detail[q] = {"channel": c, "stat": rule["stat"] if rule else "level|abs", "value": x, "bit": int(hit),
                     "pre_level": f["pre_mean"], "level": f["level"], "env": f["env"]}
    return "".join(bits), detail


def run(qc, backend_name, backend, shots=100, **kwargs):
    global _circuit_counter
    if DEVICE is None or not DEVICE.syscheck_report or not DEVICE.syscheck_report.get("passed"):
        raise RuntimeError("system check has not passed; refusing to pulse the device")
    _circuit_counter += 1
    cid = f"c{_circuit_counter:03d}_{qc.name}".replace(" ", "_")
    cdir = SESSION_DIR / "circuits" / cid
    cdir.mkdir(parents=True, exist_ok=True)
    tm = CFG["timing"]

    from qiskit import transpile, qasm2
    from qiskit.transpiler.passes import RemoveBarriers
    # barriers in the QED-C circuits block H.H cancellation; remove them before optimisation
    qc_nb = RemoveBarriers()(qc)
    tqc = transpile(qc_nb, basis_gates=["rz", "sx", "x", "cx", "id"], optimization_level=3, seed_transpiler=0)
    prog = black_compiler.compile_circuit(tqc, CFG)
    dropped_rz = [u for u in prog["unmapped"] if u["gate"] == "rz"]
    for nm, c in (("circuit_original.qasm", qc), ("circuit_black_native.qasm", tqc)):
        try:
            (cdir / nm).write_text(qasm2.dumps(c))
        except Exception as e:
            (cdir / nm).write_text(f"// {e}\n")
    ops = prog["ops"]
    n_pulses = prog["n_pulses"]
    try:   # ideal distribution of the original circuit (statevector), for the real/sham comparison in the report
        from qiskit.quantum_info import Statevector
        qc_i = qc.remove_final_measurements(inplace=False)
        probs = Statevector(qc_i).probabilities_dict()
        # keep only measured clbits: map by measure ops (qubit -> clbit)
        meas = [(ins.qubits[0], ins.clbits[0]) for ins in qc.data if ins.operation.name == "measure"]
        qidx = {q: i for i, q in enumerate(qc.qubits)}; cidx = {c: i for i, c in enumerate(qc.clbits)}
        ideal = {}
        for bstr, pr in probs.items():
            key = ["0"] * (qc.num_clbits or qc.num_qubits)
            for q, c in meas:
                key[len(key) - 1 - cidx[c]] = bstr[len(bstr) - 1 - qidx[q]]
            k = "".join(key); ideal[k] = ideal.get(k, 0.0) + pr
        ideal = {k: round(v, 4) for k, v in ideal.items() if v > 1e-6}
    except Exception as e:
        ideal = {"error": str(e)}
    (cdir / "program.json").write_text(json.dumps({"ops": ops, "n_pulses": n_pulses, "gate_counts": prog["gate_counts"],
                                                   "dropped_rz_frame_rotations": len(dropped_rz), "unmapped": prog["unmapped"],
                                                   "transpiled_depth": tqc.depth()}, indent=1))

    n_shots = min(shots, SHOTS_OVERRIDE) if SHOTS_OVERRIDE else shots
    measures = [o for o in ops if o["op"] == "measure"] or [{"op": "measure", "qubit": i, "clbit": i} for i in range(qc.num_qubits)]
    n_cl = qc.num_clbits or qc.num_qubits
    counts, sham_counts = {}, {}
    records = []
    t_start = time.time()
    DEVICE.log(f"  {cid}: {qc.num_qubits} qubits, {n_pulses} pulses/shot, {len(dropped_rz)} rz frame rotations dropped, "
               f"{n_shots} real + {n_shots} sham shots")
    spec_real, spec_sham = [], []
    for s in range(n_shots):
        order = ["real", "sham"] if RNG.random() < 0.5 else ["sham", "real"]
        for kind in order:
            time.sleep(tm["reset_wait_s"] if not DEVICE.dry_run else 0)
            CONTEXT.update(tag=cid, shot=s, kind=kind)
            rec = run_program(ops, sham=(kind == "sham"), log=DEVICE.log, tm=tm)
            if GCAP_ON: (spec_real if kind == "real" else spec_sham).append(shot_spectrum(rec))
            feats = shot_features(rec)
            bits, detail = decide_bits(feats, n_cl, measures)
            (counts if kind == "real" else sham_counts)[bits] = (counts if kind == "real" else sham_counts).get(bits, 0) + 1
            records.append({"shot": s, "kind": kind, "bits": bits, "readout": detail,
                            "features": {c: {k: (float(v) if hasattr(v, "item") else v) for k, v in f.items() if k != "edges"} for c, f in feats.items()},
                            "lines_Hz": {k: round(v, 3) for k, v in LINES.items()},
                            "edges": {c: f["edges"] for c, f in feats.items()},
                            "t_wall": time.strftime("%H:%M:%S")})
            # raw samples to CSV (append)
            with (cdir / "raw_samples.csv").open("a", newline="") as fh:
                w = csv.writer(fh)
                if fh.tell() == 0:
                    w.writerow(["shot", "kind", "pulse_idx", "line", "driven", "tag", "t_ms", "ch0", "ch1", "ch2", "ch3"])
                for smp in rec["pre"]:
                    w.writerow([s, kind, -1, "", 0, smp[0], smp[1], *smp[2]])
                for pi, p in enumerate(rec["pulses"]):
                    for smp in p["samples"]:
                        w.writerow([s, kind, pi, p["line"], int(p["driven"]), smp[0], smp[1], *smp[2]])
                for smp in rec["final"]:
                    w.writerow([s, kind, 999, "", 0, "final", smp[1], *smp[2]])
            DEVICE.log(f"    shot {s + 1}/{n_shots} {kind}: bits {bits}  " +
                       " ".join(f"q{q}:{d['stat']}={d['value']:+.4f}" for q, d in detail.items()) +
                       ("  phase " + " ".join(f"ch{c}:{math.degrees(f['ph_sum']):+.0f}°/{f['n_cap']}" for c, f in feats.items() if f.get("n_cap")) if GCAP_ON else ""))
    exec_time = time.time() - t_start
    (cdir / "shots.json").write_text(json.dumps(records, indent=1))
    phase_summary, fft_summary = {}, {}
    if GCAP_ON:
        import numpy as np
        R, S = np.array(spec_real), np.array(spec_sham)
        np.savez_compressed(cdir / "spectra.npz", real=R, sham=S, freqs=G.FREQS, windows=np.array(["pre", "during", "post"]))
        for c in range(4):
            a = [r["features"][c]["ph_sum"] for r in records if r["kind"] == "real"]; b = [r["features"][c]["ph_sum"] for r in records if r["kind"] == "sham"]
            a = [x for x in a if x == x]; b = [x for x in b if x == x]
            if len(a) >= 3 and len(b) >= 3:
                ma, Ra, na = G.circ(a); mb, Rb, nb = G.circ(b); dd, pp = G.circ_test(a, b, 2000)
                phase_summary[c] = {"real_mean_deg": math.degrees(ma), "real_R": Ra, "sham_mean_deg": math.degrees(mb), "sham_R": Rb, "n": [na, nb], "diff_deg": dd, "p": pp,
                                    "dfsum_dprime": G.dp([r["features"][c]["dfsum"] for r in records if r["kind"] == "real"], [r["features"][c]["dfsum"] for r in records if r["kind"] == "sham"]),
                                    "edgemean_dprime": G.dp([r["features"][c]["edgemean"] for r in records if r["kind"] == "real"], [r["features"][c]["edgemean"] for r in records if r["kind"] == "sham"])}
            for w, wn in enumerate(("pre", "during", "post")):
                if len(R) and len(S):
                    z, pk, thr = G.fft_z(R[:, c, w, :], S[:, c, w, :])
                    if z is not None: fft_summary[f"ch{c}_{wn}"] = {"threshold": thr, "n_bins_over": int((np.abs(z) > thr).sum()), "n_bins_over_4p2": int((np.abs(z) > 4.2).sum()), "max_abs_z": float(np.abs(z).max()), "peaks": pk[:8]}
    (cdir / "counts.json").write_text(json.dumps({"circuit": cid, "num_qubits": qc.num_qubits, "shots": n_shots,
        "counts_real": counts, "counts_sham": sham_counts, "ideal": ideal, "exec_time_s": exec_time, "n_pulses_per_shot": n_pulses,
        "dropped_rz_frame_rotations": len(dropped_rz), "unmapped_gates": [u for u in prog["unmapped"] if u["gate"] != "rz"],
        "phase_real_vs_sham": phase_summary, "fft_real_vs_sham": fft_summary}, indent=1))
    idx = SESSION_DIR / "circuit_index.csv"
    new = not idx.exists()
    with idx.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["circuit", "num_qubits", "shots", "n_pulses_per_shot", "dropped_rz", "exec_time_s", "ideal", "counts_real", "counts_sham"])
        w.writerow([cid, qc.num_qubits, n_shots, n_pulses, len(dropped_rz), round(exec_time, 1), json.dumps(ideal), json.dumps(counts), json.dumps(sham_counts)])
    return Result(counts, exec_time)
