r"""
Gate phase test on the Black device (firmware BK-1 r11, GCAP command) — ~35 min at n = 12.

Goal: find a gate-controlled quantity that can be used as a gate: a reproducible change in a chip's oscillation that we can
set (pulse count / width / firing point in the cycle / laser / gate+laser), that adds up, and that reverses (X·X = I).
Everything observed so far is measured again in the same trials, nothing dropped:
  phase jump of every chip line (new) · frequency shift (df) · amplitude ratio (ar; the k = 4 hump) · line-removed DC level ·
  chip-3/4 beat amplitude and phase · edge transient (level during the pulse and 0–50 ms after) · SYNC level before/after
  with far-field and stored-charge filters (the earlier level statistics) · laser first-pulse sign change · second-train
  return (X·X, SX·SX) · cross-chip dependence (GATE3 with chip 4 prepared vs not, and the reverse).

Filters (all applied): SYNC whole-period averaging of the ~2.4 kHz oscillation (level reads); capture fit with every chip line,
their harmonics (aliased), the six beats and mains 60/120/180 Hz removed before DC is taken; far-field (antenna) pattern from
this run's holds and stored-charge regression on the SYNC level; stored-charge regression on the capture DC; common-mode
removal and oscillation-amplitude regression on the SYNC level; chip frequencies tracked trial by trial (rolling median);
4×4 coupling matrix of the array measured at the start and the end; power state logged.
FFT: Hann-window spectra of every capture (pre / during the pulses / post, both pickups, 0–4 kHz at 1.95 Hz bins); per arm the
mean log-power spectrum is compared bin by bin with the timing-matched WAIT and every bin beyond the multiple-comparison
threshold is listed — so a line a gate creates, removes or moves is found even if it is not in the model.

Per trial: 10 SYNC baseline reads → [optional preparation train + 0.8 s] → GCAP (ch3 + ch2 captured together at 8 kS/s
from 100 ms before the first pulse to 200 ms after the last) → 20 SYNC reads. Baseline always precedes any pulse.

    python gate_phase_test.py --power battery  # n = 12 per arm, ~40 min
    python gate_phase_test.py --n 20           # ~55 min
    python gate_phase_test.py --quick          # n = 6, ~18 min
    python gate_phase_test.py --selftest       # no hardware: checks the phase estimator on synthetic captures
    python gate_phase_test.py --analyze <folder>
Output ..\qedc_black\<stamp>_gatephase\ : trials.json, captures.npz, spectra.npz, REPORT_<stamp>.md, gate_candidates.json, fig_*.png
"""
import argparse, json, sys, time, random, warnings, base64, math, re
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); warnings.filterwarnings("ignore")
from black_qedc import gcap as G_
from black_qedc.gcap import (V, NOM, OWN, PER_US, PRE_MS, POST_MS, SETTLE_MS, NFFT, gcap, alias, design, line_set, fit_window, wrap, spectra,
                              analyse_capture, circ, circ_test, dp, coupling_matrix)

# ---------------------------------------------------------------- arms
# each arm: dict(name, chA, chB, steps) ; step = ("prep", line, k) | ("gcap", line, width_us, gap_us, k, phase_deg) | ("sleep", s)
# capture order: every arm is compared only with a null that uses the same (chA, chB) order — the ESP32 ADC reads the second
# channel of a frame 1.4-1.7x larger on its own line (Nov 12), so mixed orders would fake a gate effect
def A(name, steps, chA=3, chB=2, match=None, group=""):
    return {"name": name, "chA": chA, "chB": chB, "steps": steps, "match": match, "group": group}
G = lambda line, w, gap, k, ph=-1: ("gcap", line, w, gap, k, ph)
ARMS = [
    # nulls with matched timing (single chip block, ch3 own / ch2 neighbour)
    A("W k1", [G("WAIT", 20000, 20000, 1)], group="null"), A("W k2", [G("WAIT", 20000, 20000, 2)], group="null"),
    A("W k4", [G("WAIT", 20000, 20000, 4)], group="null"), A("W k8", [G("WAIT", 20000, 20000, 8)], group="null"),
    A("W k1 ph0", [G("WAIT", 20000, 20000, 1, 0)], group="null"),
    # pulse count (X = 4 assigned; k = 2 level dip; k >= 8 frequency pull; amplitude hump at 4)
    A("G4 k1", [G("GATE4", 20000, 20000, 1)], match="W k1", group="count"), A("G4 k2", [G("GATE4", 20000, 20000, 2)], match="W k2", group="count"),
    A("G4 k4", [G("GATE4", 20000, 20000, 4)], match="W k4", group="count"), A("G4 k8", [G("GATE4", 20000, 20000, 8)], match="W k8", group="count"),
    # pulse width (adjustment)
    A("G4 w0.25ms", [G("GATE4", 250, 0, 1)], match="W k1", group="width"), A("G4 w2ms", [G("GATE4", 2000, 0, 1)], match="W k1", group="width"),
    A("G4 w5ms", [G("GATE4", 5000, 0, 1)], match="W k1", group="width"),
    # firing point in the oscillation cycle (adjustment)
    A("G4 ph0", [G("GATE4", 20000, 20000, 1, 0)], match="W k1 ph0", group="phase"), A("G4 ph90", [G("GATE4", 20000, 20000, 1, 90)], match="W k1 ph0", group="phase"),
    A("G4 ph180", [G("GATE4", 20000, 20000, 1, 180)], match="W k1 ph0", group="phase"), A("G4 ph270", [G("GATE4", 20000, 20000, 1, 270)], match="W k1 ph0", group="phase"),
    # laser and gate+laser (adjustment; laser first-pulse sign change)
    A("L4 k1", [G("LASER4", 20000, 20000, 1)], match="W k1", group="laser"), A("L4 k4", [G("LASER4", 20000, 20000, 4)], match="W k4", group="laser"),
    A("G4+L4 k1", [G("GATE4+LASER4", 20000, 20000, 1)], match="W k1", group="laser"),
    # composition (second train returns?)
    A("WW", [G("WAIT", 20000, 20000, 4), ("sleep", 0.6), G("WAIT", 20000, 20000, 4)], group="null"),
    A("X.X", [G("GATE4", 20000, 20000, 4), ("sleep", 0.6), G("GATE4", 20000, 20000, 4)], match="WW", group="composition"),
    A("SX.SX", [G("GATE4", 20000, 20000, 2), ("sleep", 0.6), G("GATE4", 20000, 20000, 2)], match="WW", group="composition"),
    # two-chip: capture chip 3 own (ch2) + chip 4 (ch3)
    A("Wc k4", [G("WAIT", 20000, 20000, 4)], chA=2, chB=3, group="null"),
    A("G3 k4", [G("GATE3", 20000, 20000, 4)], chA=2, chB=3, match="Wc k4", group="two-chip"),
    A("G3 k4 | chip4 prepared", [("prep", "GATE4", 4), ("sleep", 0.8), G("GATE3", 20000, 20000, 4)], chA=2, chB=3, match="Wc k4", group="two-chip"),
    A("G4 k4 | chip3 prepared", [("prep", "GATE3", 4), ("sleep", 0.8), G("GATE4", 20000, 20000, 4)], match="W k4", group="two-chip"),
]


# ---------------------------------------------------------------- firmware I/O
# ---------------------------------------------------------------- estimator
# ---------------------------------------------------------------- statistics
# ---------------------------------------------------------------- analysis + report
def analyse(sdir, session, T, sysc, n, holds, coup=None, power="unspecified"):
    L = []; A_ = L.append; out = {"session": session}
    byarm = {}
    for t in T: byarm.setdefault(t["arm"], []).append(t)
    arms = [a for a in ARMS if a["name"] in byarm]
    # session line frequencies from WAIT pre windows
    A_(f"# Gate phase test — {session}"); A_("")
    A_("## Headline — run executed as designed")
    A_(f"System check {sysc.get('timestamp')}: {len(sysc.get('steps', []))} steps passed before any trial. {len(T)} trials, {len(arms)} arms, {n} per arm, all arms interleaved at random; "
       f"{len(holds)} calibration holds first. Every trial: 10 SYNC baseline reads before any pulse → [preparation train + 0.8 s where named] → GCAP capture of ch3 and ch2 together at "
       f"{1e6 / PER_US:.0f} frames/s from {PRE_MS} ms before the first pulse to {POST_MS} ms after the last → 20 SYNC reads. Phase-locked arms: "
       f"{sum(1 for t in T if t.get('cap0', {}).get('locked'))} of {sum(1 for t in T if 'ph' in t['arm'])} locked to a spike.")
    A_(f"Power: {power}. Chip lines tracked trial by trial (first → last used, Hz): " + ", ".join(f"chip {c}: {T[0].get('lines_used0', {}).get(str(c), float('nan')):.1f} → {T[-1].get('lines_used0', {}).get(str(c), float('nan')):.1f}" for c in (1, 2, 3, 4)) + ".")
    if coup:
        for tag in ("start", "end"):
            if tag in coup: A_(f"Coupling matrix at {tag} (rows pickup ch0..ch3; columns chip 1..4 line, mV): " + " | ".join(" ".join(f"{q:.0f}" for q in r) for r in coup[tag]))
        if "start" in coup and "end" in coup:
            d_ = np.array(coup["end"]) - np.array(coup["start"]); A_(f"Change start → end (mV): " + " | ".join(" ".join(f"{q:+.0f}" for q in r) for r in d_))
    A_(""); A_("Statistics. Phase jump Δφ of a chip line = its phase just after the last pulse minus the phase predicted by free running from just before the first pulse "
              "(both windows fitted with all chip lines, their harmonics and beats). For each arm Δφ is compared with the WAIT arm of identical timing: circular mean "
              "difference and permutation p. R = consistency of Δφ within the arm (1 = identical every trial, ~0.3 = random at this n). Linear statistics use d' vs the matched WAIT.")
    A_("")
    # ---- level filters from holds (far field) and WAIT (charge)
    if holds:
        Wh = np.array([h["raw"] for h in holds if h["arm"] == "WAIT"]); Mh = np.array([h["raw"] for h in holds if h["arm"] != "WAIT"])
        sd = Wh.std(0) + 1e-6; Z = Mh / sd; Z = Z - Z.mean(0); u, s, vt = np.linalg.svd(Z, full_matrices=False); g = vt[0]
        if (g * (Mh.mean(0) / sd)).sum() < 0: g = -g
        for t in T:
            z = np.array(t["sync"]) / sd; a = float(z @ g); t["ffres"] = ((z - a * g) * sd).tolist()
        Wt = [t for t in T if t["arm"].startswith("W")]; gm = np.mean([t["pre_mean"] for t in T], 0); b = np.zeros(4); a0 = np.zeros(4)
        for c in range(4):
            xq = np.array([t["pre_mean"][c] - gm[c] for t in Wt]); yq = np.array([t["ffres"][c] for t in Wt])
            if len(xq) > 2 and xq.std() > 0: b[c], a0[c] = np.polyfit(xq, yq, 1)
        for t in T: t["cc"] = (np.array(t["ffres"]) - (a0 + b * (np.array(t["pre_mean"]) - gm))).tolist()
        for t in T: t["levelcm"] = (np.array(t["sync"]) - np.mean(t["sync"])).tolist()
        # oscillation-amplitude regression on cc (own pickup of each block), slope from WAIT
        for chq in (2, 3):
            xs, ys = [], []
            for t in Wt:
                try: xs.append(t["cap0"]["ch"][str(chq)]["lines"][str(OWN[chq])]["ar"]); ys.append(t["cc"][chq])
                except Exception: pass
            sl, ic = (np.polyfit(xs, ys, 1) if len(xs) > 3 and np.std(xs) > 0 else (0.0, 0.0))
            for t in T:
                try: arv = t["cap0"]["ch"][str(chq)]["lines"][str(OWN[chq])]["ar"]; t.setdefault("ccar", [float("nan")] * 4); t["ccar"][chq] = t["cc"][chq] - (ic + sl * arv)
                except Exception: pass
        # stored-charge regression on the capture DC (line-removed), slope from WAIT
        for chq in (2, 3):
            xs, ys = [], []
            for t in Wt:
                try: r_ = t["cap0"]["ch"][str(chq)]; xs.append(t["pre_mean"][chq] - gm[chq]); ys.append(r_["dc_post"] - r_["dc_pre"])
                except Exception: pass
            sl, ic = (np.polyfit(xs, ys, 1) if len(xs) > 3 and np.std(xs) > 0 else (0.0, 0.0))
            for t in T:
                try: r_ = t["cap0"]["ch"][str(chq)]; t.setdefault("dccc", [float("nan")] * 4); t["dccc"][chq] = (r_["dc_post"] - r_["dc_pre"]) - (ic + sl * (t["pre_mean"][chq] - gm[chq]))
                except Exception: pass
        A_(f"Level filters (as in all runs since 11-11): far-field pattern g = {np.round(g, 2).tolist()}, charge slopes b = {np.round(b, 2).tolist()}."); A_("")
    def v(t, path, cap="cap0"):
        c = t.get(cap)
        if c is None: return float("nan")
        try:
            o = c
            for p in path: o = o[p]
            return float(o)
        except Exception: return float("nan")
    # ---- main table
    A_("## Every arm vs its timing-matched WAIT — own chip on its own pickup (chip 4 on ch3; chip 3 on ch2 in the two-chip block)")
    A_("| arm | n | Δφ own (deg) mean / R | vs WAIT: Δ deg, p | Δφ other chip (deg) / p | Δφ beat 4–3 (deg) / p | df own Hz (d') | amp ratio own (d') | DC post−pre mV (d') | edge during mV (d') | 0–50 ms mV (d') | SYNC cc mV (d') | DC charge-regressed mV (d') | SYNC levelcm mV (d') | SYNC ccar mV (d') |")
    A_("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    summary = {}
    for arm in arms:
        Ta = byarm[arm["name"]]; chA = arm["chA"]; own = OWN[chA]; other = 3 if own == 4 else 4
        Wn = byarm.get(arm["match"]) if arm["match"] else None
        ph = [v(t, ("ch", str(chA), "lines", str(own), "dphi")) for t in Ta]; mu, R, nn = circ(ph)
        row = {"n": nn, "dphi_mean": float(np.degrees(mu)), "R": R}
        cells = [arm["name"], str(nn), f"{np.degrees(mu):+.0f} / {R:.2f}"]
        if Wn:
            pw = [v(t, ("ch", str(chA), "lines", str(own), "dphi")) for t in Wn]; dd, p = circ_test(ph, pw); row.update(dphi_vs_wait=dd, p=p); cells.append(f"{dd:+.0f}, p={p:.3f}")
            po = [v(t, ("ch", str(chA), "lines", str(other), "dphi")) for t in Ta]; pwo = [v(t, ("ch", str(chA), "lines", str(other), "dphi")) for t in Wn]; d2, p2 = circ_test(po, pwo)
            cells.append(f"{np.degrees(circ(po)[0]):+.0f} / {p2:.3f}"); row.update(dphi_other_vs_wait=d2, p_other=p2)
            pb = [v(t, ("ch", str(chA), "beat43", "dphi")) for t in Ta]; pwb = [v(t, ("ch", str(chA), "beat43", "dphi")) for t in Wn]; d3, p3 = circ_test(pb, pwb)
            cells.append(f"{np.degrees(circ(pb)[0]):+.0f} / {p3:.3f}"); row.update(dphi_beat_vs_wait=d3, p_beat=p3)
            for key, path, scale in (("df", ("ch", str(chA), "lines", str(own), "df"), 1), ("ar", ("ch", str(chA), "lines", str(own), "ar"), 1),
                                     ("dc", None, 1), ("edge", ("ch", str(chA), "edge_during"), 1), ("e50", ("ch", str(chA), "edge_0_50ms"), 1)):
                if key == "dc": a_ = [v(t, ("ch", str(chA), "dc_post")) - v(t, ("ch", str(chA), "dc_pre")) for t in Ta]; w_ = [v(t, ("ch", str(chA), "dc_post")) - v(t, ("ch", str(chA), "dc_pre")) for t in Wn]
                else: a_ = [v(t, path) for t in Ta]; w_ = [v(t, path) for t in Wn]
                d_ = dp(a_, w_); row[key] = (float(np.nanmean(a_)), d_); cells.append(f"{np.nanmean(a_):+.3f} ({d_:+.2f})" if key in ("df", "ar") else f"{np.nanmean(a_):+.1f} ({d_:+.2f})")
            if "cc" in Ta[0]:
                a_ = [t["cc"][chA] * 1000 for t in Ta]; w_ = [t["cc"][chA] * 1000 for t in Wn]; d_ = dp(a_, w_); row["cc"] = (float(np.mean(a_)), d_); cells.append(f"{np.mean(a_):+.1f} ({d_:+.2f})")
                for key, sc in (("dccc", 1), ("levelcm", 1000), ("ccar", 1000)):
                    a_ = [t.get(key, [float("nan")] * 4)[chA] * sc for t in Ta]; w_ = [t.get(key, [float("nan")] * 4)[chA] * sc for t in Wn]; d_ = dp(a_, w_); row[key] = (float(np.nanmean(a_)), d_); cells.append(f"{np.nanmean(a_):+.1f} ({d_:+.2f})")
            else: cells += ["–"] * 4
        else:
            cells += ["(null)"] + ["–"] * 11
        summary[arm["name"]] = row; A_("| " + " | ".join(cells) + " |")
    A_(""); out["arms"] = summary
    # ---- patterns and gate candidates
    A_("## Patterns")
    def ph_of(name, chip=4, ch=3):
        return [v(t, ("ch", str(ch), "lines", str(chip), "dphi")) for t in byarm.get(name, [])]
    # pulse-count law: Δφ(k) = kθ
    ks = [(1, "G4 k1", "W k1"), (2, "G4 k2", "W k2"), (4, "G4 k4", "W k4"), (8, "G4 k8", "W k8")]
    th_grid = np.radians(np.arange(-180, 180.5, 0.5)); best = (-1, 0)
    pts = []
    for k, a, w in ks:
        if a in byarm and w in byarm:
            muw = circ(ph_of(w))[0]
            for p_ in ph_of(a):
                if p_ == p_: pts.append((k, wrap(p_ - muw)))
    if pts:
        kk = np.array([p[0] for p in pts]); yy = np.array([p[1] for p in pts])
        sc = [np.mean(np.cos(yy - kk * th)) for th in th_grid]; i = int(np.argmax(sc)); theta = th_grid[i]; coh = sc[i]
        # permutation null for the coherence of the best θ
        rng = np.random.default_rng(1); null = []
        for _ in range(300):
            yp = rng.permutation(yy); null.append(max(np.mean(np.cos(yp - kk * th)) for th in th_grid[::4]))
        p_th = (np.sum(np.array(null) >= coh) + 1) / 301
        A_(f"- **Phase per pulse (GATE4, 20 ms):** best θ = {np.degrees(theta):+.1f}° per pulse, coherence {coh:.2f} (permutation p = {p_th:.3f}). "
           + (f"Pulses for π: {abs(180 / np.degrees(theta)):.1f}; for π/2: {abs(90 / np.degrees(theta)):.1f}." if abs(theta) > 1e-3 else ""))
        out["theta_per_pulse_deg"] = float(np.degrees(theta)); out["theta_coherence"] = float(coh); out["theta_p"] = float(p_th)
    # width
    wl = [(0.25, "G4 w0.25ms"), (2, "G4 w2ms"), (5, "G4 w5ms"), (20, "G4 k1")]
    muw = circ(ph_of("W k1"))[0] if "W k1" in byarm else 0
    A_("- **Phase vs pulse width (k = 1):** " + ", ".join(f"{w} ms → {np.degrees(wrap(circ(ph_of(a))[0] - muw)):+.0f}° (R {circ(ph_of(a))[1]:.2f})" for w, a in wl if a in byarm))
    # firing phase (phase response curve)
    if "W k1 ph0" in byarm:
        m0 = circ(ph_of("W k1 ph0"))[0]
        A_("- **Phase response vs firing point in the cycle (k = 1, 20 ms):** " + ", ".join(f"{p}° → {np.degrees(wrap(circ(ph_of(f'G4 ph{p}'))[0] - m0)):+.0f}° (R {circ(ph_of(f'G4 ph{p}'))[1]:.2f}, p {summary.get(f'G4 ph{p}', {}).get('p', float('nan')):.3f})" for p in (0, 90, 180, 270) if f"G4 ph{p}" in byarm))
    # laser
    A_("- **Laser:** " + ", ".join(f"{a}: Δφ {summary.get(a, {}).get('dphi_vs_wait', float('nan')):+.0f}° (p {summary.get(a, {}).get('p', float('nan')):.3f}), DC d' {summary.get(a, {}).get('dc', (0, float('nan')))[1]:+.2f}, cc d' {summary.get(a, {}).get('cc', (0, float('nan')))[1]:+.2f}" for a in ("L4 k1", "L4 k4", "G4+L4 k1") if a in summary))
    # composition: sum of the two jumps in X.X / SX.SX vs WW, and vs 2× single
    for a in ("X.X", "SX.SX"):
        if a in byarm and "WW" in byarm:
            s_a = [wrap(v(t, ("ch", "3", "lines", "4", "dphi"), "cap0") + v(t, ("ch", "3", "lines", "4", "dphi"), "cap1")) for t in byarm[a]]
            s_w = [wrap(v(t, ("ch", "3", "lines", "4", "dphi"), "cap0") + v(t, ("ch", "3", "lines", "4", "dphi"), "cap1")) for t in byarm["WW"]]
            d_, p_ = circ_test(s_a, s_w); single = "G4 k4" if a == "X.X" else "G4 k2"
            one = summary.get(single, {}).get("dphi_vs_wait", float("nan"))
            A_(f"- **Composition {a}:** total Δφ (first + second train) vs WW: {d_:+.0f}° (p {p_:.3f}); one train alone ({single}) gave {one:+.0f}°, so additivity predicts {wrap(np.radians(2 * one)) * 180 / np.pi:+.0f}°; "
               f"X·X = I predicts 0° only if one train is ±180°.")
            out[f"composition_{a}"] = {"total_vs_ww_deg": d_, "p": p_, "single_deg": one}
    # two-chip
    for a, b_, lab in (("G3 k4 | chip4 prepared", "G3 k4", "GATE3 with chip 4 prepared vs not"),):
        if a in byarm and b_ in byarm:
            for chip, ch in ((4, 3), (3, 2)):
                d_, p_ = circ_test([v(t, ("ch", str(ch), "lines", str(chip), "dphi")) for t in byarm[a]], [v(t, ("ch", str(ch), "lines", str(chip), "dphi")) for t in byarm[b_]])
                A_(f"- **Two-chip, {lab}:** chip {chip} phase jump differs by {d_:+.0f}° (p {p_:.3f})"); out[f"twochip_chip{chip}"] = {"deg": d_, "p": p_}
            rel_a = [wrap(v(t, ("ch", "3", "lines", "4", "dphi")) - v(t, ("ch", "2", "lines", "3", "dphi"))) for t in byarm[a]]
            rel_b = [wrap(v(t, ("ch", "3", "lines", "4", "dphi")) - v(t, ("ch", "2", "lines", "3", "dphi"))) for t in byarm[b_]]
            d_, p_ = circ_test(rel_a, rel_b); A_(f"- **Two-chip relative phase (chip 4 − chip 3) jump, prepared vs not:** {d_:+.0f}° (p {p_:.3f})"); out["twochip_relative"] = {"deg": d_, "p": p_}
    A_("")
    # ---- FFT: arm vs matched WAIT, bin by bin
    try:
        SP = dict(np.load(sdir / "spectra.npz"))
    except Exception: SP = {}
    if SP:
        fbin = np.fft.rfftfreq(NFFT, PER_US / 1e6); use = (fbin > 5) & (fbin < 3900); nb = int(use.sum())
        A_(f"## FFT — every bin of every arm vs its matched WAIT (log amplitude; windows pre / during / post; {nb} bins 5–3900 Hz)")
        A_("Welch t per bin; each comparison's threshold is family-wise (95th percentile of the largest |t| over all bins under 300 label shuffles, never below 4.2), "
           "because with ~12 trials per arm t has heavy tails and a fixed 4.2 passes chance bins. Bins over 4.2 are counted too, for manual follow-up.")
        A_("| arm | pickup | window | threshold | bins over threshold | bins over 4.2 | max |t| | peaks over threshold (Hz, t, ratio) |"); A_("|---|---|---|---|---|---|---|---|")
        spec_out = {}
        def arm_specs(name):
            ks = [f"t{t['i']}_c0" for t in T if t["arm"] == name and f"t{t['i']}_c0" in SP]
            return np.array([SP[k] for k in ks]) if ks else None
        for arm in arms:
            if not arm["match"]: continue
            Sa = arm_specs(arm["name"]); Sw = arm_specs(arm["match"])
            if Sa is None or Sw is None or len(Sa) < 3 or len(Sw) < 3: continue
            for j, chn in enumerate([arm["chA"], arm["chB"]]):
                for k, wn in enumerate(("pre", "during", "post")):
                    z, pk, thr = G_.fft_z(Sa[:, j, k, :], Sw[:, j, k, :])
                    if z is None: continue
                    n42 = int((np.abs(z[use]) > 4.2).sum())
                    spec_out[f"{arm['name']}|ch{chn}|{wn}"] = {"threshold": thr, "peaks": pk[:8], "n_over_4p2": n42}
                    A_(f"| {arm['name']} | ch{chn} | {wn} | {thr:.1f} | {len(pk)} | {n42} | {np.abs(z).max():.1f} | " + ("; ".join(f"{f_:.0f} Hz t={zz:+.1f} ×{r_:.2f}" for f_, zz, r_, _ in pk[:5]) or "none") + " |")
        A_(""); A_("The pre window is a control (no pulse yet) — hits there indicate drift or chance, not a gate effect. "
                   "A gate that creates, removes or moves a line shows as hits in the during/post windows at that line's frequency.")
        out["fft_hits"] = spec_out
        try: fft_figure(sdir, SP, T, arms, fbin)
        except Exception as e: print("fft figure skipped:", e)
        A_("")
    # ---- gate candidate table
    A_("## Gate candidates (read this table)")
    A_("| candidate | recipe | evidence | status |"); A_("|---|---|---|---|")
    cand = []
    def st(p, R=None):
        if p != p: return "not measured"
        if p < 0.01 and (R is None or R >= 0.6): return "usable"
        if p < 0.05: return "candidate — repeat"
        return "not resolved"
    for a in [x["name"] for x in arms if x["match"]]:
        s_ = summary.get(a, {}); p = s_.get("p", float("nan"))
        rec = next(x for x in arms if x["name"] == a)["steps"]
        cand.append({"arm": a, "dphi_deg": s_.get("dphi_vs_wait"), "R": s_.get("R"), "p": p, "status": st(p, s_.get("R"))})
        A_(f"| {a} | {[x for x in rec if x[0] != 'sleep']} | Δφ {s_.get('dphi_vs_wait', float('nan')):+.0f}° vs WAIT, R {s_.get('R', float('nan')):.2f}, p {p:.3f}; df d' {s_.get('df', (0, float('nan')))[1]:+.2f}; ar d' {s_.get('ar', (0, float('nan')))[1]:+.2f}; DC d' {s_.get('dc', (0, float('nan')))[1]:+.2f} | {st(p, s_.get('R'))} |")
    A_(""); A_("Status: usable = phase jump differs from WAIT at p < 0.01 with within-arm consistency R ≥ 0.6 (a gate you can set); candidate = p < 0.05, repeat at larger n; not resolved = no phase change separable from WAIT at this n. "
               "With 22 comparisons, about one p < 0.05 is expected by chance; a usable gate should also fit the pulse-count law above.")
    out["candidates"] = cand
    A_(""); A_("## Two readings"); A_("Conventional frame (used for every number above): a reproducible phase jump is phase resetting of a classical relaxation oscillator by the pulse — a controllable classical rotation of that oscillator. "
               "Device frame: the chip's state rotates under the gate, read as the phase of its self-discharge. A usable row works as a settable, additive operation in either reading; whether it is a qubit rotation is the next test (superposition-sensitive readout).")
    (sdir / f"REPORT_{session}.md").write_text("\n".join(L), encoding="utf-8"); (sdir / "gate_candidates.json").write_text(json.dumps(out, indent=1, default=float)); print("\n".join(L))
    try: figures(sdir, byarm, v)
    except Exception as e: print("figures skipped:", e)


def fft_figure(sdir, SP, T, arms, fbin):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    sel = [a for a in arms if a["match"] and a["name"] in ("G4 k1", "G4 k4", "G4 k8", "L4 k1", "G4+L4 k1", "G3 k4", "X.X", "G4 ph90")]
    fig, axs = plt.subplots(len(sel), 2, figsize=(12, 1.9 * len(sel) + 1), squeeze=False)
    def S(name): ks = [f"t{t['i']}_c0" for t in T if t["arm"] == name and f"t{t['i']}_c0" in SP]; return np.array([SP[k] for k in ks]) if ks else None
    for r, arm in enumerate(sel):
        Sa, Sw = S(arm["name"]), S(arm["match"])
        if Sa is None or Sw is None: continue
        for j in range(2):
            ax = axs[r, j]
            for k, col in ((0, "#9aa5b1"), (1, "#eb6834"), (2, "#2a78d6")):
                dd = 20 * np.log10(np.nanmean(Sa[:, j, k, :], 0) + 1e-3) - 20 * np.log10(np.nanmean(Sw[:, j, k, :], 0) + 1e-3)
                ax.plot(fbin, dd, color=col, lw=0.6, label=("pre", "during", "post")[k])
            ax.set_xlim(0, 3000); ax.set_ylim(-12, 12); ax.axhline(0, color="#52514e", lw=0.5); ax.set_title(f"{arm['name']} − {arm['match']}  ch{[arm['chA'], arm['chB']][j]}", fontsize=8); ax.tick_params(labelsize=7)
            if r == 0 and j == 0: ax.legend(fontsize=7, frameon=False, ncol=3)
    axs[-1, 0].set_xlabel("Hz"); axs[-1, 1].set_xlabel("Hz"); fig.suptitle("Mean spectrum of each arm minus its matched WAIT (dB); grey = before the pulse (control)", fontsize=10)
    fig.tight_layout(); fig.savefig(sdir / "fig_fft_arm_minus_wait.png", dpi=140); plt.close(fig)


def figures(sdir, byarm, v):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    names = [a["name"] for a in ARMS if a["name"] in byarm]
    fig = plt.figure(figsize=(14, 9)); cols = 7; rows = (len(names) + cols - 1) // cols
    for i, nme in enumerate(names):
        ax = fig.add_subplot(rows, cols, i + 1, projection="polar"); arm = next(a for a in ARMS if a["name"] == nme); ch = arm["chA"]; own = OWN[ch]
        ph = np.array([v(t, ("ch", str(ch), "lines", str(own), "dphi")) for t in byarm[nme]]); ph = ph[~np.isnan(ph)]
        ax.scatter(ph, np.ones_like(ph), s=12, color="#2a78d6" if not nme.startswith("W") else "#52514e"); z = np.exp(1j * ph).mean() if len(ph) else 0
        ax.plot([0, np.angle(z)], [0, abs(z)], color="#c0392b", lw=2); ax.set_ylim(0, 1.1); ax.set_yticks([]); ax.set_title(nme, fontsize=8); ax.tick_params(labelsize=6)
    fig.suptitle("Phase jump of the own chip line per trial (dots) and the arm's mean vector (red; length = R)", fontsize=10); fig.tight_layout(); fig.savefig(sdir / "fig_phase_arms.png", dpi=150); plt.close(fig)


# ---------------------------------------------------------------- self-test (no hardware)
def synth_capture(rng, jump_deg, k, chA=3, chB=2, w=20000, gap=20000):
    fs = 1e6 / PER_US; dt = 1 / fs; pre = int(PRE_MS / 1000 * fs); train = int((k * w + (k - 1) * gap) / 1e6 * fs); post = int((POST_MS + 5) / 1000 * fs); nf = pre + train + post
    t = np.arange(nf) * dt; e = [pre]; tt = pre
    for i in range(k):
        tt2 = tt + int(w / 1e6 * fs); e += [tt2] if i == 0 else [tt, tt2]; tt = tt2 + int(gap / 1e6 * fs)
    e = sorted(set(e)); e = e[:2 * k] if len(e) >= 2 * k else e
    if len(e) % 2: e = e[:-1]
    fl = {c: NOM[c] + rng.normal(0, 1) for c in NOM}; amps = {3: {4: 300, 3: 210, 1: 60, 2: 60}, 2: {3: 400, 4: 80, 1: 300, 2: 200}}
    X = np.zeros((nf, 2))
    for j, ch in enumerate((chA, chB)):
        sig = np.full(nf, 2500.0)
        for chip, A0 in amps[ch].items():
            ph0 = rng.uniform(0, 2 * np.pi); ph = 2 * np.pi * fl[chip] * t + ph0
            if chip == 4: ph = ph + np.radians(jump_deg) * (t >= t[e[-1]])
            sig += A0 * np.cos(ph) + 0.4 * A0 * np.cos(2 * ph + 1.0)
        sig += 150 * np.cos(2 * np.pi * (fl[4] - fl[3]) * t + rng.uniform(0, 6.28)) + rng.normal(0, 60, nf)
        X[:, j] = np.clip(sig, 0, 3100)
    return {"x": X, "nch": 2, "chA": chA, "chB": chB, "dt_frame": dt, "locked": 0, "osc_us": 406, "edges": e, "nf": nf}


def selftest():
    rng = np.random.default_rng(3); print("self-test: synthetic captures (4 chip lines + 2nd harmonics + 64 Hz beat + noise, rail clipping), true phase jump on chip 4")
    for jump, k in ((0, 1), (45, 1), (90, 4), (180, 4), (-120, 8)):
        est = []
        for _ in range(8):
            cap = synth_capture(rng, jump, k); r = analyse_capture(cap, NOM); est.append(r["ch"][3]["lines"][4]["dphi"])
        mu, R, n = circ(est); print(f"  true {jump:+4d}° k={k}: estimated {np.degrees(mu):+6.1f}°  R {R:.2f}  (per-trial sd ≈ {np.degrees(np.sqrt(-2 * np.log(max(R, 1e-9)))):.1f}°)")


# ---------------------------------------------------------------- run
def main():
    p = argparse.ArgumentParser(); p.add_argument("--n", type=int, default=12); p.add_argument("--quick", action="store_true"); p.add_argument("--selftest", action="store_true")
    p.add_argument("--power", default="unspecified", help="battery | mains (logged)"); p.add_argument("--rest", type=float, default=1.0); p.add_argument("--sync", type=int, default=24); p.add_argument("--analyze"); p.add_argument("--port"); p.add_argument("--no-laser-confirm", action="store_true")
    p.add_argument("--arms", help="comma-separated arm names or groups (null,count,width,phase,laser,composition,two-chip); matched WAIT arms are added automatically")
    p.add_argument("--holds", type=int, default=3, help="calibration holds per line (0 = skip)")
    p.add_argument("--config", default=str(HERE / "black_qedc" / "black_config.json")); p.add_argument("--out", default=str(HERE.parent / "qedc_black"))
    a = p.parse_args()
    if a.selftest: selftest(); return 0
    global ARMS
    if a.arms:
        sel = {x.strip() for x in a.arms.split(",") if x.strip()}
        keep = [x for x in ARMS if x["name"] in sel or x["group"] in sel]
        need = {x["match"] for x in keep if x["match"]}
        ARMS = [x for x in ARMS if x in keep or x["name"] in need]
        print("arms: " + ", ".join(x["name"] for x in ARMS))
    if a.quick: a.n = 6
    if a.analyze:
        sdir = Path(a.analyze); d = json.loads((sdir / "trials.json").read_text()); analyse(sdir, sdir.name + "_reanalysis", d["trials"], d.get("syscheck", {}), d.get("n", 0), d.get("holds", []), d.get("coupling"), d.get("power", "unspecified")); return 0
    from black_qedc import black_driver
    from black_qedc.black_capture import capture
    cfg = json.loads(Path(a.config).read_text())
    if a.port: cfg["serial"]["port"] = a.port
    if a.no_laser_confirm: cfg["syscheck"]["require_laser_flash_confirm"] = False
    session = time.strftime("%Y%m%d_%H%M%S") + "_gatephase"; sdir = Path(a.out) / session; sdir.mkdir(parents=True)
    logf = (sdir / "run.log").open("a", encoding="utf-8")
    def log(m):
        line = f"{time.strftime('%H:%M:%S')} {m}"; print(line); logf.write(line + "\n"); logf.flush()
    dev = black_driver.BlackDevice(a.config, log_fn=log); dev.cfg = cfg; dev.connect()
    try: dev.syscheck()
    finally: (sdir / "syscheck.json").write_text(json.dumps(dev.syscheck_report, indent=1))
    if not dev.syscheck_report.get("passed"): return 2
    rep = dev._send(f"SYNC ON {a.sync}"); log("readout: " + " ".join(x for x in rep if "SYNC" in x)); dev._send("ESPAVG 256")
    # firmware check
    try: gcap(dev, "WAIT", 20000, 0, 1, 3, 2, -1)
    except Exception as e: log(f"GCAP not available: {e}"); dev.close(); return 3
    log("GCAP ok (BK-1 r11)")
    # session line frequencies: each chip's line on its OWN pickup (SPECTRUM), lines kept distinct (Nov 12 fix: searching
    # ch3/ch2 only let chip 2 lock onto chip 1's line, 15 Hz away)
    fl = G_.session_lines(dev, log)
    log(f"session chip lines (Hz): {fl}; power: {a.power}")
    def coupling(tag):
        M = np.zeros((4, 4))
        for ch in range(4):
            dev.ser.reset_input_buffer(); dev.ser.write(f"SPECTRUM {ch} 200\n".encode()); fsx = None; vals = []; t0 = time.time()
            while time.time() - t0 < 8:
                ln = dev.ser.readline().decode(errors="ignore").strip()
                if not ln: continue
                if ln.startswith("S "): fsx = float(ln.split()[1]); continue
                if ln.startswith("OK") or ln.startswith("ERR"): break
                if fsx and re.fullmatch(r"[\d ]+", ln): vals += [int(q) for q in ln.split()]
            if fsx and len(vals) > 500:
                d = np.array(vals, float) * V; d -= d.mean(); w = np.hanning(len(d)); S = np.abs(np.fft.rfft(d * w, 1 << 17)) * 2 / w.sum(); f = np.fft.rfftfreq(1 << 17, 1 / fsx)
                for chip in (1, 2, 3, 4):
                    m = (f > fl[chip] - 4) & (f < fl[chip] + 4); M[ch, chip - 1] = S[m].max()
        log(f"coupling matrix {tag} (rows ch0..ch3, cols chip1..chip4, mV): " + " | ".join(" ".join(f"{q:.0f}" for q in r) for r in M)); return M.tolist()
    coup = {"start": coupling("start")}
    holds = []; rng = random.Random(int(time.time()))
    hplan = [arm for arm in ["WAIT", "GATE1", "GATE2", "GATE3", "GATE4", "LASER1", "LASER2", "LASER3", "LASER4"] for _ in range(a.holds)]; rng.shuffle(hplan)
    log(f"calibration holds: {len(hplan)}")
    for arm in hplan:
        time.sleep(a.rest); s = capture(dev, f"{arm} PULSE 100000 READ 20 PRE 10 DURING", 0.1, extra_lines=60)
        pre = np.array([v for tg, t, v in s if tg == "pre"]); dur = np.array([v for tg, t, v in s if tg == "dur"])
        if len(pre) > 1 and len(dur) > 0: holds.append({"arm": arm, "raw": (dur.mean(0) - pre.mean(0)).tolist()})
    plan = [arm["name"] for arm in ARMS for _ in range(a.n)]; rng.shuffle(plan); T = []; caps = {}; specs = {}; track = {c: [fl[c]] for c in NOM}
    log(f"plan: {len(plan)} trials over {len(ARMS)} arms")
    try:
        for i, nm in enumerate(plan):
            arm = next(x for x in ARMS if x["name"] == nm); time.sleep(a.rest)
            s = capture(dev, "WAIT PULSE 1000 READ 1 PRE 10", 0.1, extra_lines=30); pre = np.array([v for tg, t, v in s if tg == "pre"])
            rec = {"arm": nm, "i": i}; ci = 0
            for stp in arm["steps"]:
                if stp[0] == "sleep": time.sleep(stp[1])
                elif stp[0] == "prep": capture(dev, f"{stp[1]} PULSES 20000 20000 {stp[2]} READ 1", 0.2, extra_lines=10)
                else:
                    _, line, w, gap, k, ph = stp; cap = gcap(dev, line, w, gap, k, arm["chA"], arm["chB"], ph)
                    caps[f"t{i}_c{ci}"] = cap["x"].astype(np.float32); sp_ = spectra(cap)
                    if sp_ is not None: specs[f"t{i}_c{ci}"] = sp_
                    rec[f"lines_used{ci}"] = dict(fl); rec[f"cap{ci}"] = analyse_capture(cap, fl)
                    # rolling chip-frequency tracking: each chip's frequency from its own pickup's post window
                    try:
                        for chn, rr in rec[f"cap{ci}"]["ch"].items():
                            chq = rr["own"]
                            if abs(rr["f_post"] - fl[chq]) < 3: track[chq].append(rr["f_post"]); track[chq] = track[chq][-15:]; fl[chq] = float(np.median(track[chq]))
                    except Exception: pass
                    rec[f"cap{ci}_meta"] = {k_: cap[k_] for k_ in ("nch", "chA", "chB", "dt_frame", "locked", "osc_us", "edges", "nf")}; ci += 1
            s2 = capture(dev, "WAIT PULSE 1000 READ 20", 0.1, extra_lines=40); post = np.array([v for tg, t, v in s2 if tg in ("post", "T+") or tg is not None])
            post = np.array([v for tg, t, v in s2 if tg == "post"]) if any(tg == "post" for tg, t, v in s2) else post
            rec["pre_mean"] = pre.mean(0).tolist() if len(pre) else [float("nan")] * 4; rec["sync"] = (post.mean(0) - pre.mean(0)).tolist() if len(pre) and len(post) else [float("nan")] * 4
            T.append(rec)
            c0 = rec.get("cap0")
            if c0: ch = str(arm["chA"]); own = str(OWN[arm["chA"]]); l = c0["ch"][int(ch)]["lines"][int(own)] if int(ch) in c0["ch"] else c0["ch"][ch]["lines"][own]
            log(f"  {i+1}/{len(plan)} {nm:24s} Δφ own {np.degrees(l['dphi']):+6.1f}° df {l['df']:+.2f} Hz ar {l['ar']:.3f}" + (f" locked {c0['locked']}" if 'ph' in nm else "") if c0 else f"  {i+1}/{len(plan)} {nm}")
    finally:
        try: coup["end"] = coupling("end")
        except Exception as e: log(f"end coupling matrix failed: {e}")
        dev.close()
        np.savez_compressed(sdir / "spectra.npz", **specs)
        (sdir / "trials.json").write_text(json.dumps({"trials": T, "holds": holds, "syscheck": dev.syscheck_report, "n": a.n, "lines": fl, "coupling": coup, "power": a.power}, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
        np.savez_compressed(sdir / "captures.npz", **caps)
    analyse(sdir, session, json.loads((sdir / "trials.json").read_text())["trials"], dev.syscheck_report, a.n, holds, coup, a.power); log(f"done; report {sdir / ('REPORT_' + session + '.md')}")


if __name__ == "__main__":
    sys.exit(main())
