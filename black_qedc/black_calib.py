"""
In-session calibration for the Black device QED-C run (daily_calibration pattern, Black form).

Arms, interleaved and shuffled, n trials each, same timing as the benchmark shots:
    WAIT          null: identical sampling, no line driven
    X(chip k)     the X recipe from the gate map (default 4 x GATE{k} 20 ms, 20 ms gaps) as one firmware PULSES train
    (optional) E1 discharge: one X(chip 1) then a READ stream for e1_seconds -> half-decay -> reset wait

Per chip and per statistic (level shift, envelope ratio) the null and X(chip) distributions give
    d' = (mean_X - mean_null) / sqrt((sd_X^2 + sd_null^2) / 2)
The statistic with the larger |d'| becomes that chip's decision rule: threshold at the midpoint, sign from the
direction of the X response. d' and the cross-talk matrix (every chip's response to every X recipe) are saved
and reported; a chip with |d'| < 1 is flagged as "readout not separating at this n" and still run.
"""
import json
import math
import numpy as np
import random
import statistics as st
import time

from .black_capture import capture
from . import black_executor2 as ex


def _train_cmd(line, ms, k, pre, nread):
    us = int(ms * 1000)
    return f"{line} PULSES {us} {us} {k} READ {nread} PRE {pre} DURING"


def _cap_train(dev, sim, line, ms, k, pre, nread, cfg):
    if dev.dry_run:
        # simulate as k consecutive edges on the chip
        out = []
        for i in range(k):
            out += sim.run([line] if line != "WAIT" else [], int(ms * 1000), pre if i == 0 else 0, nread if i == k - 1 else 1, True,
                           espavg=cfg["adc"].get("espavg", 4))
        return out
    return capture(dev, _train_cmd(line, ms, k, pre, nread), 2 * k * ms / 1000, extra_lines=pre + nread + 20)


def dprime(a, b):
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    sa, sb = st.pstdev(a), st.pstdev(b)
    den = math.sqrt((sa * sa + sb * sb) / 2) or 1e-12
    return (st.mean(a) - st.mean(b)) / den


def run_calibration(dev, cfg, sim, log, n=8, e1=False, rng=None):
    rng = rng or random.Random(11)
    tm = cfg["timing"]
    chips = [int(k) for k in cfg["qubits"] if not k.startswith("_")]
    xr = cfg["calibration"]["x_recipe"]            # {"line": "GATE{q}", "ms": 20, "count": 4}
    # GCAP mode: two null arms so every pickup has its own WAIT captures (WAIT_A captures ch0+ch1, WAIT_B ch2+ch3); level stats use both
    nulls = ["WAIT_A", "WAIT_B"] if ex.GCAP_ON else ["WAIT"]
    arms = nulls + [f"X{c}" for c in chips]
    plan = [a for a in arms for _ in range(n)]
    rng.shuffle(plan)
    log(f"CALIBRATION: {len(plan)} trials ({n} per arm: {', '.join(arms)}), reset {tm['reset_wait_s']} s")
    trials = []; specs = []
    gap = tm["inter_pulse_gap_s"]
    for i, arm in enumerate(plan):
        time.sleep(tm["reset_wait_s"] if not dev.dry_run else 0)
        chip = {"WAIT": 0, "WAIT_A": 0, "WAIT_B": 2}.get(arm, None)
        chip = int(arm[1:]) if chip is None else chip
        ex.CONTEXT.update(tag="calibration", shot=i, kind=arm)
        line = xr["line"].replace("{q}", str(chip + 1))
        ops = []
        for _ in range(xr["count"]):      # same per-pulse sampled path as the benchmark shots
            ops.append({"op": "pulse", "lines": [line], "ms": xr["ms"], "gate": "calibX", "qubits": [chip]})
            ops.append({"op": "wait", "s": gap})
        rec = ex.run_program(ops, sham=arm.startswith("WAIT"), log=log, tm=tm)
        f = ex.shot_features(rec)
        if ex.GCAP_ON: specs.append(ex.shot_spectrum(rec))
        if ex.GCAP_ON and i == 0:
            n_cap = sum(1 for p in rec["pulses"] if p.get("g"))
            log(f"  first trial: {n_cap} of {len(rec['pulses'])} pulses phase-captured (GCAP), pre={len(rec['pre'])} final={len(rec['final'])} reads")
            if n_cap == 0:
                raise RuntimeError("GCAP returned no capture — check that BK-1 r11 is flashed, or run with --no-gcap")
        elif i == 0:
            n_pre = len(rec["pre"]); n_post = len([x for x in rec["pulses"][0]["samples"] if x[0] == "post"]) if rec["pulses"] else 0
            n_fin = len(rec["final"])
            log(f"  first trial sample counts: pre={n_pre} post-per-pulse={n_post} final={n_fin}")
            if n_pre < 2 or n_post < 2 or n_fin < 2:
                raise RuntimeError("sampled pulse returned too few samples — check firmware PRE/READ parsing (READ must precede PRE) and the READ reply format")
        if arm.startswith("WAIT"):   # null edgesum / phase statistics on every chip = the same number of WAIT edges on that chip's own pickup
            for c in range(4):
                f[c]["edgesum"] = sum(e["resp"] for e in f[c]["edges"])
                for k, v in (f[c].get("gcap_all") or {}).items(): f[c][k] = v
        trials.append({"arm": arm, "features": {c: {k: (float(v) if isinstance(v, (int, float)) or hasattr(v, "item") else v) for k, v in ff.items() if k != "edges"} for c, ff in f.items()}})
        log(f"  calib {i + 1}/{len(plan)} {arm:6s} " + " ".join(f"ch{c}:lvl={f[c]['level'] * 1000:+.0f}mV df={f[c]['df']:+.2f}Hz ar={f[c]['ar']:.3f}" for c in range(4))
            + ("  phase " + " ".join(f"ch{c}:{math.degrees(f[c]['ph_sum']):+.0f}°" for c in range(4) if f[c].get("n_cap")) if ex.GCAP_ON else ""))

    # ---- in-session filter stack (Nov 11, 2026): far-field pattern from the X responses, charge regression from WAIT ----
    import numpy as np
    n_ch = 4
    null = [t for t in trials if t["arm"].startswith("WAIT")]
    phase_rows, fft_rows = [], []
    if ex.GCAP_ON:
        # phase references from the X recipe (circular means), then re-project every trial; phase tables; FFT X vs WAIT per bin
        G = ex.G
        for c in chips:
            xs = [t["features"][c] for t in trials if t["arm"] == f"X{c}"]
            for key, ref in (("ph_sum", ex.PHASE_REF), ("ph_pp", ex.PP_REF), ("b43_sum", ex.BEAT_REF)):
                v = [x[key] for x in xs if x.get(key) == x.get(key) and x.get(key) is not None]
                if v: ref[c] = G.circ(v)[0]
        for t in trials:
            for c in range(4): ex.reproject(t["features"][c], c)
        # leave-one-out references for the X trials themselves, so their projections are not scored against a mean that includes them
        for c in chips:
            xs = [t for t in trials if t["arm"] == f"X{c}"]
            for t in xs:
                f = t["features"][c]; rest = [u["features"][c] for u in xs if u is not t]
                for key, out, fn in (("ph_sum", ("phproj", "phsin"), None), ("ph_pp", ("phpp",), None), ("b43_sum", ("bproj",), None)):
                    v = [u[key] for u in rest if u.get(key) == u.get(key) and u.get(key) is not None]
                    if not v or f.get(key) != f.get(key) or f.get(key) is None: continue
                    r = G.circ(v)[0]; f[out[0]] = math.cos(f[key] - r)
                    if len(out) > 1: f[out[1]] = math.sin(f[key] - r)
        for c in chips:
            for tgt, label, use_all in ((c, f"X{c} -> chip {c + 1} own line (own pickup ch{c})", False), (c ^ 1, f"X{c} -> chip {(c ^ 1) + 1} own line (neighbour pickup ch{c ^ 1})", True)):
                xs = [t["features"][tgt]["gcap_all"] if use_all else t["features"][tgt] for t in trials if t["arm"] == f"X{c}"]
                ns = [t["features"][tgt] for t in null]
                row = {"arm": f"X{c}", "target_chip": tgt, "label": label}
                for key in ("ph_sum", "ph_pp", "b43_sum"):
                    a = [x[key] for x in xs if x.get(key) == x.get(key) and x.get(key) is not None]; b = [x[key] for x in ns if x.get(key) == x.get(key) and x.get(key) is not None]
                    ma, Ra, na = G.circ(a); mb, Rb, nb = G.circ(b); dd, pp = G.circ_test(a, b, 4000)
                    row[key] = {"x_mean_deg": math.degrees(ma) if na else float("nan"), "x_R": Ra, "n_x": na, "null_mean_deg": math.degrees(mb) if nb else float("nan"),
                                "null_R": Rb, "n_null": nb, "diff_deg": dd, "p": pp, "x_values_deg": [round(math.degrees(v), 1) for v in a], "null_values_deg": [round(math.degrees(v), 1) for v in b]}
                for key in ("dfsum", "arprod", "edgemean", "dcjsum"):
                    a = [x[key] for x in xs]; b = [x[key] for x in ns]
                    row[key + "_dprime"] = G.dp(a, b)
                phase_rows.append(row)
                log(f"  phase {label}: X {row['ph_sum']['x_mean_deg']:+.1f}° R={row['ph_sum']['x_R']:.2f} (n={row['ph_sum']['n_x']}) vs WAIT {row['ph_sum']['null_mean_deg']:+.1f}° R={row['ph_sum']['null_R']:.2f} "
                    f"(n={row['ph_sum']['n_null']}), p={row['ph_sum']['p']:.4f}; d' df {row['dfsum_dprime']:+.2f} ar {row['arprod_dprime']:+.2f} edge {row['edgemean_dprime']:+.2f} dc {row['dcjsum_dprime']:+.2f}")
        SP = np.array(specs); arms_a = np.array([t["arm"] for t in trials]); isnull = np.array([a.startswith("WAIT") for a in arms_a])
        np.savez_compressed(ex.SESSION_DIR / "calibration_spectra.npz", spectra=SP, arms=arms_a, freqs=G.FREQS, windows=np.array(["pre", "during", "post"]))
        for c in chips:
            for ch in (c, c ^ 1):
                for w, wn in enumerate(("pre", "during", "post")):
                    z, pk, thr = G.fft_z(SP[arms_a == f"X{c}", ch, w, :], SP[isnull, ch, w, :])
                    if z is None: continue
                    fft_rows.append({"arm": f"X{c}", "channel": ch, "window": wn, "threshold": thr, "n_bins_over": int((np.abs(z) > thr).sum()), "n_bins_over_4p2": int((np.abs(z) > 4.2).sum()), "max_abs_z": float(np.abs(z).max()), "peaks": pk[:10]})
                    if wn != "pre" and pk: log(f"  FFT X{c} vs WAIT ch{ch} {wn}: {len(pk)} peak(s) |t|>{thr:.1f} (family-wise 5%), top " + ", ".join(f"{f:.0f} Hz t={zz:+.1f} x{r:.2f}" for f, zz, r, _ in pk[:4]))
    Wl = np.array([[t["features"][c]["level"] for c in range(n_ch)] for t in null])
    Ml = np.array([[t["features"][c]["level"] for c in range(n_ch)] for t in trials if not t["arm"].startswith("WAIT")])
    sd = Wl.std(0) + 1e-6
    Z = Ml / sd; Z = Z - Z.mean(0); u_, s_, vt = np.linalg.svd(Z, full_matrices=False); g = vt[0]
    if (g * (Ml.mean(0) / sd)).sum() < 0: g = -g
    explained = float(s_[0] ** 2 / (s_ ** 2).sum())
    ex.FF_SESSION = {"g": g.tolist(), "sd": sd.tolist()}
    # far-field residual on every trial, then charge regression (WAIT only) on the residual vs pre deviation
    for t in trials:
        lv = [t["features"][c]["level"] for c in range(n_ch)]; pv = [t["features"][c]["pre_mean"] for c in range(n_ch)]
        a, res, _ = ex.session_filters(lv, pv)
        for c in range(n_ch): t["features"][c]["ffres"] = float(res[c]); t["features"][c]["ff_session_amp"] = float(a)
    gm = np.mean([[t["features"][c]["pre_mean"] for c in range(n_ch)] for t in trials], 0); b = np.zeros(n_ch); a0 = np.zeros(n_ch)
    for c in range(n_ch):
        x = np.array([t["features"][c]["pre_mean"] - gm[c] for t in null]); y = np.array([t["features"][c]["ffres"] for t in null])
        if len(x) > 2 and x.std() > 0: b[c], a0[c] = np.polyfit(x, y, 1)
    ex.CHARGE = {"gm": gm.tolist(), "b": b.tolist(), "a0": a0.tolist()}
    for t in trials:
        for c in range(n_ch):
            t["features"][c]["cc"] = float(t["features"][c]["ffres"] - (a0[c] + b[c] * (t["features"][c]["pre_mean"] - gm[c])))
    # ccar: charge-corrected level with the oscillation-amplitude change regressed out (fit on WAIT)
    # dccc: GCAP DC jump sum with the stored-charge (pre level) dependence regressed out (fit on WAIT)
    aux = {"ccar": {}, "dccc": {}}
    for c in range(n_ch):
        x = np.array([t["features"][c]["ar"] - 1 for t in null]); y = np.array([t["features"][c]["cc"] for t in null]); ok = np.isfinite(x) & np.isfinite(y)
        aux["ccar"][c] = float(np.polyfit(x[ok], y[ok], 1)[0]) if ok.sum() > 2 and x[ok].std() > 0 else 0.0
        x = np.array([t["features"][c]["pre_mean"] - gm[c] for t in null]); y = np.array([t["features"][c].get("dcjsum", float("nan")) for t in null]); ok = np.isfinite(x) & np.isfinite(y)
        aux["dccc"][c] = [float(v) for v in np.polyfit(x[ok], y[ok], 1)] if ok.sum() > 2 and x[ok].std() > 0 else [0.0, float(np.nanmean(y)) if ok.any() else 0.0]
    ex.AUX = {"ccar": aux["ccar"], "dccc": aux["dccc"], "gm": gm.tolist()}
    for t in trials:
        for c in range(n_ch): ex.aux_stats(t["features"][c], c)
    log(f"  amplitude regression (ccar) slopes V per unit ar: " + " ".join(f"{aux['ccar'][c]:+.3f}" for c in range(n_ch))
        + " | DC-jump charge regression (dccc) slope, offset mV: " + " ".join(f"{aux['dccc'][c][0]:+.0f},{aux['dccc'][c][1]:+.0f}" for c in range(n_ch)))
    log(f"  in-session far-field pattern g = {np.round(g, 2).tolist()} (explains {explained:.0%}); null sd {np.round(sd * 1000).astype(int).tolist()} mV; charge slopes b = {np.round(b, 2).tolist()}")
    log("  WAIT scatter per chip, mV: raw " + " ".join(f"{Wl[:, c].std() * 1000:.1f}" for c in range(n_ch))
        + " | ff-removed " + " ".join(f"{np.std([t['features'][c]['ffres'] for t in null]) * 1000:.1f}" for c in range(n_ch))
        + " | +charge " + " ".join(f"{np.std([t['features'][c]['cc'] for t in null]) * 1000:.1f}" for c in range(n_ch)))

    # rules
    rules, table = {}, []
    for c in chips:
        xs = [t for t in trials if t["arm"] == f"X{c}"]
        best = None
        for stat in ex.STATS:
            a = [t["features"][c][stat] for t in xs if t["features"][c][stat] == t["features"][c][stat]]
            b = [t["features"][c][stat] for t in null if t["features"][c][stat] == t["features"][c][stat]]
            d = dprime(a, b)
            if d != d or len(a) < 3 or len(b) < 3:
                continue
            row = {"chip": c, "stat": stat, "null_mean": float(st.mean(b)), "null_sd": float(st.pstdev(b)), "x_mean": float(st.mean(a)), "x_sd": float(st.pstdev(a)),
                   "dprime": float(d), "n": len(a)}
            table.append(row)
            if best is None or abs(d) > abs(best["dprime"]):
                best = row
        if best is None:   # fewer than 3 usable trials per arm for every statistic (e.g. --calib_n 2): no rule, bit reads 0
            log(f"  chip {c}: no rule (need >= 3 trials per arm)"); continue
        thr = (best["x_mean"] + best["null_mean"]) / 2
        rules[str(c)] = {"stat": best["stat"], "threshold": float(thr), "sign": 1 if best["dprime"] >= 0 else -1,
                         "dprime": float(best["dprime"]), "separating": bool(abs(best["dprime"]) >= 1.0)}
    # cross-talk: level response of every chip to every X arm (mean - null mean)
    xtalk = {}
    for c in chips:
        xs = [t for t in trials if t["arm"] == f"X{c}"]
        xtalk[f"X{c}"] = {str(cc): st.mean(t["features"][cc]["level"] for t in xs) - st.mean(t["features"][cc]["level"] for t in null)
                          for cc in range(4)}
    calib = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "n_per_arm": n, "x_recipe": xr, "rules": rules, "table": table,
             "crosstalk_level_V": xtalk, "trials": trials,
             "farfield_session": {"g": g.tolist(), "null_sd_V": sd.tolist(), "explained": explained},
             "charge_regression": ex.CHARGE, "aux_regressions": ex.AUX,
             "gcap": bool(ex.GCAP_ON), "phase_ref_deg": {str(c): math.degrees(v) for c, v in ex.PHASE_REF.items()},
             "pp_ref_deg": {str(c): math.degrees(v) for c, v in ex.PP_REF.items()}, "beat_ref_deg": {str(c): math.degrees(v) for c, v in ex.BEAT_REF.items()},
             "phase_table": phase_rows, "fft_table": fft_rows, "lines_Hz": {str(k): v for k, v in ex.LINES.items()},
             "wait_scatter_mV": {"raw": (Wl.std(0) * 1000).tolist(), "ffres": [float(np.std([t["features"][c]["ffres"] for t in null]) * 1000) for c in range(n_ch)],
                                 "cc": [float(np.std([t["features"][c]["cc"] for t in null]) * 1000) for c in range(n_ch)]}}
    for c in chips:
        r = rules[str(c)]
        log(f"  rule chip{c}: {r['stat']} {'>=' if r['sign'] > 0 else '<='} {r['threshold']:+.4f}  d'={r['dprime']:+.2f}"
            + ("" if r["separating"] else "  (not separating at this n)"))
    return calib


def run_e1(dev, cfg, sim, log, seconds=60):
    """Discharge after one X(chip 1): READ stream, fit half-decay of the ch0 level back to the pre level."""
    tm = cfg["timing"]
    xr = cfg["calibration"]["x_recipe"]
    pre = ex._cap(ex.pulse_cmd("WAIT", 1000, tm["pre_reads"], 1), 0.001, [], 1000, tm["pre_reads"], 1, False)
    line = xr["line"].replace("{q}", "1")
    _cap_train(dev, sim, line, xr["ms"], xr["count"], 2, 4, cfg)
    t0 = time.time(); stream = []
    while time.time() - t0 < (seconds if not dev.dry_run else 2):
        v = dev.read_adc() if not dev.dry_run else sim._sample()
        stream.append((time.time() - t0, v))
        if dev.dry_run: sim._relax(0.03)
    p0 = st.mean(s[2][0] for s in pre)
    dev0 = [(t, v[0] - p0) for t, v in stream]
    a0 = st.mean(d for t, d in dev0[:5]) if dev0 else 0.0
    half = None
    for t, d in dev0:
        if a0 and abs(d) <= abs(a0) / 2:
            half = t; break
    reset = max(5.0, min(60.0, 3 * half)) if half else tm["reset_wait_s"]
    log(f"E1: initial deviation {a0 * 1000:+.1f} mV, half-decay {half if half else 'not reached'} s -> reset wait {reset:.1f} s")
    return {"initial_mV": a0 * 1000, "half_decay_s": half, "reset_wait_s": reset, "stream": dev0}
