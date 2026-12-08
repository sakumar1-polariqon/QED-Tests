"""
GCAP capture analysis for the Black device (firmware BK-1 r11) — shared by gate_phase_test.py and the QED-C executor.
A capture spans a gate: pre window, the pulse(s), post window. Each window is least-squares fitted with DC + every chip line,
their 2nd/3rd harmonics (aliased at the frame rate), the six inter-chip beats, 2×(f4−f3) and mains 60/120/180 Hz. The own chip's
frequency is searched (coarse 0.25 Hz, then fine 0.02 Hz). Phase jump of a line = phase just after the last pulse − phase predicted
by free running from just before the first pulse. spectra(): Hann FFT of pre / during / post windows.
"""
import base64, math, re, time
import numpy as np
V = 3.1 / 4095 * 1000
NOM = {1: 2376.0, 2: 2361.0, 3: 2399.0, 4: 2462.0}
OWN = {3: 4, 2: 3, 1: 2, 0: 1}
PER_US = 125; PRE_MS = 100; POST_MS = 200; SETTLE_MS = 3


def gcap(dev, line, w, gap, k, chA, chB, ph, timeout=20, pre_ms=None, post_ms=None):
    pre_ms = pre_ms or PRE_MS; post_ms = post_ms or POST_MS
    cmd = f"GCAP {line} {w} {gap} {k} {chA} {chB} {pre_ms} {post_ms} {PER_US} {ph}"
    dev.ser.reset_input_buffer(); dev.ser.write((cmd + "\n").encode()); hdr = None; chunks = []; t0 = time.time()
    while time.time() - t0 < timeout:
        ln = dev.ser.readline().decode(errors="ignore").strip()
        if not ln: continue
        if ln.startswith("ERR") or ln.startswith("Invalid"): raise RuntimeError(f"firmware: {ln} (is BK-1 r11 flashed?)")
        if ln.startswith("C "): hdr = [int(v) for v in ln.split()[1:]]; continue
        if ln.startswith("OK GCAP"): break
        if hdr is not None and re.fullmatch(r"[A-Za-z0-9+/]+", ln): chunks.append(ln)
    if hdr is None: raise RuntimeError(f"no GCAP header for '{cmd}'")
    nf, nch, cA, cB, per, dt, locked, osc, ne = hdr[:9]; edges = hdr[9:9 + ne]
    raw = base64.b64decode("".join(chunks)); b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.uint32)
    w24 = (b[:, 0] << 16) | (b[:, 1] << 8) | b[:, 2]; vals = np.empty(2 * len(w24), dtype=np.float64); vals[0::2] = w24 >> 12; vals[1::2] = w24 & 0xFFF
    vals = vals[:nf * nch].reshape(nf, nch) * V
    return {"x": vals, "nch": nch, "chA": cA, "chB": cB, "dt_frame": dt / max(1, nf - 1) / 1e6, "locked": locked, "osc_us": osc, "edges": edges, "nf": nf, "pre_ms": pre_ms, "post_ms": post_ms}


def alias(f, fs):
    f = f % fs; return min(f, fs - f)


def design(t, freqs):
    cols = [np.ones_like(t)]
    for f in freqs: cols += [np.cos(2 * np.pi * f * t), np.sin(2 * np.pi * f * t)]
    return np.array(cols).T


def line_set(fl, fs):
    """chip lines (exact), aliases of their 2nd/3rd harmonics, and the six beats + 2×(f4−f3)."""
    out = [fl[1], fl[2], fl[3], fl[4]]
    for k in (1, 2, 3, 4):
        for h in (2, 3): out.append(alias(h * fl[k], fs))
    b = [abs(fl[i] - fl[j]) for i, j in ((4, 3), (3, 1), (3, 2), (4, 1), (4, 2), (1, 2))]; out += b + [2 * b[0]] + [60.0, 120.0, 180.0]
    keep = []
    for f in out:
        if 3 < f < fs / 2 - 5 and all(abs(f - g) > 2.0 for g in keep): keep.append(f)
    return keep


def fit_window(t, x, fl, fs, own, search=3.0, step=0.02):
    """LS fit of DC + all lines; the own chip's frequency is searched (coarse 0.25 Hz over ±search, then 0.02 Hz around the best)."""
    def solve(f0):
        f2 = dict(fl); f2[own] = f0; fr = line_set(f2, fs); M = design(t, fr)
        c, res, *_ = np.linalg.lstsq(M, x, rcond=None); r = float(res[0]) if len(res) else float(((M @ c - x) ** 2).sum()); return r, f0, fr, c
    if search:
        coarse = [solve(f0) for f0 in np.arange(fl[own] - search, fl[own] + search + 1e-9, 0.25)]; b0 = min(coarse, key=lambda z: z[0])[1]
        best = min((solve(f0) for f0 in np.arange(b0 - 0.3, b0 + 0.3 + 1e-9, step)), key=lambda z: z[0])
    else: best = solve(fl[own])
    r, f0, fr, c = best; out = {"dc": float(c[0]), "f_own": float(f0), "lines": {}}
    f2 = dict(fl); f2[own] = f0
    for chip in (1, 2, 3, 4):
        f = f2[chip]; j = int(np.argmin([abs(f - g) for g in fr])); a, b_ = c[1 + 2 * j], c[2 + 2 * j]
        out["lines"][chip] = {"f": float(f), "amp": float(np.hypot(a, b_)), "phi0": float(math.atan2(-b_, a))}   # x ≈ A cos(2πft + phi0)
    bt = abs(f2[4] - f2[3]); j = int(np.argmin([abs(bt - g) for g in fr])); a, b_ = c[1 + 2 * j], c[2 + 2 * j]
    out["beat43"] = {"f": float(bt), "amp": float(np.hypot(a, b_)), "phi0": float(math.atan2(-b_, a))}
    return out


def wrap(a): return (a + np.pi) % (2 * np.pi) - np.pi


NFFT = 4096


def spectra(cap):
    """Hann-window amplitude spectra (mV) of pre / during / post windows for each captured pickup; shape (nch, 3, NFFT/2+1)."""
    x = cap["x"]; dt = cap["dt_frame"]; e = cap["edges"]; nf = cap["nf"]
    if len(e) < 2: return None
    e0, eL = e[0], e[-1]; wins = [(max(0, e0 - int(cap.get("pre_ms", PRE_MS) / 1000 / dt)), e0), (e0 + 1, eL + 1), (eL + int(SETTLE_MS / 1000 / dt) + 1, nf)]
    out = np.zeros((cap["nch"], 3, NFFT // 2 + 1), np.float32)
    for j in range(cap["nch"]):
        for k, (a, b) in enumerate(wins):
            seg = x[a:b, j]
            if len(seg) < 16: out[j, k] = np.nan; continue
            seg = seg - seg.mean(); w = np.hanning(len(seg)); out[j, k] = np.abs(np.fft.rfft(seg * w, NFFT)) * 2 / w.sum()
    return out


def analyse_capture(cap, fl):
    """per channel: pre/post fits; phase jump of every chip line and of the 4-3 beat; df; amplitude ratio; DC; edge transient."""
    x = cap["x"]; dt = cap["dt_frame"]; fs = 1 / dt; nf = cap["nf"]; e = cap["edges"]
    if len(e) < 2: return None
    e0, eL = e[0], e[-1]; t = np.arange(nf) * dt
    pre = slice(max(0, e0 - int(cap.get("pre_ms", PRE_MS) / 1000 / dt)), e0); post = slice(eL + int(SETTLE_MS / 1000 / dt) + 1, nf)
    pe, ps = t[e0], t[eL + int(SETTLE_MS / 1000 / dt) + 1]
    res = {"locked": cap["locked"], "osc_us": cap["osc_us"], "width_ms": (e[1] - e[0]) * dt * 1000, "span_ms": (eL - e0) * dt * 1000, "ch": {}}
    for j, ch in enumerate([cap["chA"], cap["chB"]][:cap["nch"]]):
        own = OWN[ch]; xx = x[:, j]
        A_ = fit_window(t[pre], xx[pre], fl, fs, own); B_ = fit_window(t[post], xx[post], fl, fs, own)
        r = {"own": own, "dc_pre": A_["dc"], "dc_post": B_["dc"], "f_pre": A_["f_own"], "f_post": B_["f_own"], "lines": {}}
        for chip in (1, 2, 3, 4):
            la, lb = A_["lines"][chip], B_["lines"][chip]; fbar = 0.5 * (la["f"] + lb["f"])
            th_pre = la["phi0"] + 2 * np.pi * la["f"] * pe; th_post = lb["phi0"] + 2 * np.pi * lb["f"] * ps
            r["lines"][chip] = {"dphi": float(wrap(th_post - th_pre - 2 * np.pi * fbar * (ps - pe))), "df": lb["f"] - la["f"], "amp_pre": la["amp"], "amp_post": lb["amp"], "ph_edge": float(wrap(th_pre)),
                                "ar": lb["amp"] / la["amp"] if la["amp"] > 0 else float("nan")}
        ba, bb = A_["beat43"], B_["beat43"]; fb = 0.5 * (ba["f"] + bb["f"])
        r["beat43"] = {"dphi": float(wrap(bb["phi0"] + 2 * np.pi * bb["f"] * ps - ba["phi0"] - 2 * np.pi * ba["f"] * pe - 2 * np.pi * fb * (ps - pe))), "amp_pre": ba["amp"], "amp_post": bb["amp"],
                       "ar": bb["amp"] / ba["amp"] if ba["amp"] > 0 else float("nan")}
        on = np.zeros(nf, bool)
        for i in range(0, len(e) - 1, 2): on[e[i] + 1:e[i + 1] + 1] = True
        r["edge_during"] = float(xx[on].mean() - xx[pre].mean()) if on.any() else float("nan")
        n50 = int(0.05 / dt); r["edge_0_50ms"] = float(xx[eL + 1:eL + 1 + n50].mean() - xx[pre].mean())
        res["ch"][ch] = r
    return res


def circ(v):
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    if not len(v): return float("nan"), float("nan"), 0
    z = np.exp(1j * v).mean(); return float(np.angle(z)), float(abs(z)), len(v)


def circ_test(a, b, n_perm=4000, rng=None):
    rng = rng or np.random.default_rng(0)
    """permutation test on |mean e^{i a} − mean e^{i b}|; returns (difference of circular means in deg, p)."""
    a, b = np.asarray(a, float), np.asarray(b, float); a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) < 3 or len(b) < 3: return float("nan"), float("nan")
    obs = abs(np.exp(1j * a).mean() - np.exp(1j * b).mean()); pool = np.concatenate([a, b]); c = 0
    for _ in range(n_perm):
        rng.shuffle(pool); c += abs(np.exp(1j * pool[:len(a)]).mean() - np.exp(1j * pool[len(a):]).mean()) >= obs
    return float(np.degrees(wrap(circ(a)[0] - circ(b)[0]))), (c + 1) / (n_perm + 1)


def dp(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    return float((a.mean() - b.mean()) / (np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2) or 1e-12)) if len(a) > 1 and len(b) > 1 else float("nan")


def coupling_matrix(dev, fl, ms=200):
    """4×4 amplitude (mV) of each chip line on each pickup from SPECTRUM captures; also returns each chip's own-pickup line
    frequency, chosen by pick_lines (searched around NOM, kept distinct so one chip cannot lock onto a neighbour's line)."""
    M = np.zeros((4, 4)); spec = {}
    for ch in range(4):
        dev.ser.reset_input_buffer(); dev.ser.write(f"SPECTRUM {ch} {ms}\n".encode()); fsx = None; vals = []; t0 = time.time()
        while time.time() - t0 < 8:
            ln = dev.ser.readline().decode(errors="ignore").strip()
            if not ln: continue
            if ln.startswith("S "): fsx = float(ln.split()[1]); continue
            if ln.startswith("OK") or ln.startswith("ERR"): break
            if fsx and re.fullmatch(r"[\d ]+", ln): vals += [int(q) for q in ln.split()]
        if fsx and len(vals) > 500:
            d = np.array(vals, float) * V; d -= d.mean(); w = np.hanning(len(d)); spec[ch] = (np.fft.rfftfreq(1 << 17, 1 / fsx), np.abs(np.fft.rfft(d * w, 1 << 17)) * 2 / w.sum())
    fown = pick_lines(spec, log=lambda m: None)
    for ch, (f, S) in spec.items():
        for chip in (1, 2, 3, 4):
            m = np.abs(f - fown[chip]) < 1.5; M[ch, chip - 1] = S[m].max() if m.any() else 0.0
    return M, {c: fown[c] for c in fown if (c - 1) in spec}


def session_lines(dev, log=print, ms=300, win=18.0, min_sep=4.0):
    """each chip's ~2.4 kHz line from a SPECTRUM capture of its OWN pickup (chip k on ch k-1), searched ±win Hz around NOM,
    strongest chip first; a later chip is not allowed within min_sep Hz of a line already taken (its search excludes that band).
    Falls back to NOM for a chip whose capture fails."""
    spec = {}
    for ch in range(4):
        try:
            dev.ser.reset_input_buffer(); dev.ser.write(f"SPECTRUM {ch} {ms}\n".encode()); fsx = None; vals = []; t0 = time.time()
            while time.time() - t0 < 8:
                ln = dev.ser.readline().decode(errors="ignore").strip()
                if not ln: continue
                if ln.startswith("S "): fsx = float(ln.split()[1]); continue
                if ln.startswith("OK") or ln.startswith("ERR"): break
                if fsx and re.fullmatch(r"[\d ]+", ln): vals += [int(q) for q in ln.split()]
            if fsx and len(vals) > 500:
                dd = np.array(vals, float) * V; dd -= dd.mean(); w = np.hanning(len(dd))
                spec[ch] = (np.fft.rfftfreq(1 << 17, 1 / fsx), np.abs(np.fft.rfft(dd * w, 1 << 17)) * 2 / w.sum())
        except Exception as e:
            log(f"SPECTRUM ch{ch} failed: {e}")
    return pick_lines(spec, log, win, min_sep)


def pick_lines(spec, log=print, win=18.0, min_sep=4.0):
    """spec: {pickup: (freqs, amplitude)}; returns {chip: Hz} with distinct lines (strongest own line chosen first)."""
    cand = {}
    for chip in (1, 2, 3, 4):
        ch = chip - 1
        if ch in spec:
            f, S = spec[ch]; m = (f > NOM[chip] - win) & (f < NOM[chip] + win); i = np.where(m)[0][np.argmax(S[m])]; cand[chip] = (S[i], f, S)
    fl = dict(NOM); taken = []
    for chip in sorted(cand, key=lambda c: -cand[c][0]):
        _, f, S = cand[chip]; m = (f > NOM[chip] - win) & (f < NOM[chip] + win)
        for t in taken: m &= np.abs(f - t) >= min_sep
        if m.any():
            i = np.where(m)[0][np.argmax(S[m])]; fl[chip] = float(f[i]); taken.append(fl[chip])
    log("session chip lines (own pickups, Hz): " + ", ".join(f"chip{c} {fl[c]:.1f}" for c in sorted(fl)))
    return fl


# ---------------------------------------------------------------- dry-run synthetic capture (pipeline check only)
_SYN = {"rng": np.random.default_rng(5), "phase": {1: 0.0, 2: 0.6, 3: 1.7, 4: 2.9}, "t": 0.0}
SYN_JUMP_DEG = 30.0     # planted phase jump of a chip's own line per GATE pulse on that chip (dry run only)
SYN_AMP_POST = 1.25     # planted amplitude step of the driven chip's line after its pulse (dry run only; checks the FFT path)


def synth_capture(line, w, chA, chB, pre_ms=None, post_ms=None, fl=None):
    """Synthetic GCAP for --dry-run: four chip lines on every pickup (own 300 mV, others 60 mV) + 15 mV noise; a GATEk pulse
    advances chip k's phase by SYN_JUMP_DEG and scales its line by SYN_AMP_POST after the pulse. Shapes and header fields match gcap()."""
    pre_ms = pre_ms or PRE_MS; post_ms = post_ms or POST_MS; fl = fl or NOM; rng = _SYN["rng"]
    dt = PER_US / 1e6; n_pre = int(pre_ms / 1000 / dt); n_w = max(1, int(w / 1e6 / dt)); nf = n_pre + n_w + int(post_ms / 1000 / dt)
    chans = [chA] + ([chB] if chB is not None and chB >= 0 else []); t = _SYN["t"] + np.arange(nf) * dt; e0, e1 = n_pre, n_pre + n_w
    driven = [int(l[4:]) for l in line.split("+") if l.startswith("GATE") and l[4:].isdigit()]
    x = np.zeros((nf, len(chans)))
    for chip in (1, 2, 3, 4):
        ph = np.full(nf, _SYN["phase"][chip])
        if chip in driven: ph[e1 + 1:] += math.radians(SYN_JUMP_DEG); _SYN["phase"][chip] += math.radians(SYN_JUMP_DEG)
        amp = np.ones(nf)
        if chip in driven: amp[e1 + 1:] = SYN_AMP_POST
        for j, ch in enumerate(chans):
            x[:, j] += (300.0 if OWN[ch] == chip else 60.0) * amp * np.cos(2 * np.pi * fl[chip] * t + ph)
    x += 1500.0 + rng.normal(0, 15.0, x.shape); _SYN["t"] = float(t[-1] + 0.7)
    return {"x": x, "nch": len(chans), "chA": chA, "chB": chB if len(chans) > 1 else -1, "dt_frame": dt, "locked": 0, "osc_us": 0, "edges": [e0, e1],
            "nf": nf, "pre_ms": pre_ms, "post_ms": post_ms}


def capture_row(cap, res, **ctx):
    """flat per-channel rows of analyse_capture() output, for captures.csv (manual analysis)."""
    rows = []
    if res is None: return rows
    for ch, r in res["ch"].items():
        row = dict(ctx); row.update({"channel": ch, "own_chip": r["own"], "locked": res["locked"], "width_ms": round(res["width_ms"], 3), "span_ms": round(res["span_ms"], 3),
                                     "dc_pre_mV": round(r["dc_pre"], 3), "dc_post_mV": round(r["dc_post"], 3), "f_pre_Hz": round(r["f_pre"], 3), "f_post_Hz": round(r["f_post"], 3),
                                     "edge_during_mV": round(r["edge_during"], 3), "edge_0_50ms_mV": round(r["edge_0_50ms"], 3),
                                     "beat43_dphi_deg": round(math.degrees(r["beat43"]["dphi"]), 2), "beat43_ar": round(r["beat43"]["ar"], 4)})
        for chip in (1, 2, 3, 4):
            L = r["lines"][chip]
            row.update({f"chip{chip}_dphi_deg": round(math.degrees(L["dphi"]), 2), f"chip{chip}_df_Hz": round(L["df"], 3),
                        f"chip{chip}_amp_pre_mV": round(L["amp_pre"], 2), f"chip{chip}_ar": round(L["ar"], 4)})
        rows.append(row)
    return rows


FS_FRAME = 1e6 / PER_US
FREQS = np.fft.rfftfreq(NFFT, 1 / FS_FRAME)


def fft_z(A, B, thr=4.2, fmin=5.0, n_perm=300, seed=0):
    """per-bin Welch t of mean log-amplitude, arm A vs arm B (rows = trials/shots; rows with nan dropped).
    With few trials t has heavy tails, so the reporting threshold is family-wise: the 95th percentile of max |t| over all bins when the
    A/B labels are permuted (n_perm), and never below thr. Returns (t, peaks, threshold); peaks = runs of adjacent bins over the
    threshold merged to one entry (f_Hz at max |t|, t, amplitude ratio A/B, n_bins), sorted by |t|."""
    A = np.asarray(A, float); B = np.asarray(B, float)
    if A.ndim != 2 or B.ndim != 2: return None, [], float("nan")
    A = A[~np.isnan(A).any(1)]; B = B[~np.isnan(B).any(1)]
    if len(A) < 2 or len(B) < 2: return None, [], float("nan")
    keep = FREQS >= fmin; la, lb = np.log(A + 1e-3), np.log(B + 1e-3)

    def tstat(x, y):
        return (x.mean(0) - y.mean(0)) / np.sqrt(x.var(0, ddof=1) / len(x) + y.var(0, ddof=1) / len(y) + 1e-12)
    z = tstat(la, lb); z[~keep] = 0
    pool = np.vstack([la, lb]); rng = np.random.default_rng(seed); mx = []
    for _ in range(n_perm):
        idx = rng.permutation(len(pool)); t = tstat(pool[idx[:len(la)]], pool[idx[len(la):]]); mx.append(np.abs(t[keep]).max())
    thr_fw = max(thr, float(np.percentile(mx, 95)))
    hit = np.abs(z) > thr_fw; peaks = []; i = 0
    while i < len(z):
        if hit[i]:
            j = i
            while j + 1 < len(z) and hit[j + 1]: j += 1
            k = i + int(np.argmax(np.abs(z[i:j + 1])))
            peaks.append((float(FREQS[k]), float(z[k]), float(np.exp(la[:, k].mean() - lb[:, k].mean())), j - i + 1)); i = j + 1
        else: i += 1
    peaks.sort(key=lambda p: -abs(p[1]))
    return z, peaks, thr_fw
