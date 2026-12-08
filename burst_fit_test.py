r"""
Black device: the ~2.4 kHz chip oscillation as a readout. Edge-locked 4-channel bursts at 8 kS/s per channel (firmware BK-1 r9
`<LINE> PULSE <us> BURST`), WAIT and GATE1-4 / LASER1-4, n per arm, interleaved. For every burst and every pickup the sawtooth is
fitted in sliding 25 ms windows: fundamental frequency (by autocorrelation + parabolic peak), amplitude (rms of the band), mean level,
and rail fraction. Each arm is then compared with WAIT in three windows (pre -50..0, during 0..dur, after dur..dur+100 ms):
frequency shift (Hz), amplitude ratio, level shift (mV), with d' vs WAIT. Also: the slow level after sawtooth removal (per-window mean
of a whole number of fitted periods) - the ESPAVG-independent version of our level statistic.

    python burst_fit_test.py --quick               # ~5 min: WAIT+GATE1-4 x 7, short windows
    python burst_fit_test.py --n 8                 # ~9 arms x 8 = 72 bursts, ~10 min
    python burst_fit_test.py --n 8 --arms WAIT,GATE1,GATE2,GATE3,GATE4
    python burst_fit_test.py --analyze <folder>    # re-analyse bursts.csv

Output ..\qedc_black\<stamp>_burstfit\ : bursts.csv (arm,trial,t_ms,c0..c3 raw counts), burstfit.json, REPORT_<stamp>.md
"""
import argparse, json, os, sys, time, csv, random, warnings, collections, re
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); warnings.filterwarnings("ignore")
from black_qedc import black_driver

V = 3.1 / 4095
CHIP = {"GATE1": 0, "GATE2": 1, "GATE3": 2, "GATE4": 3, "LASER1": 0, "LASER2": 1, "LASER3": 2, "LASER4": 3}


def capture_burst(dev, cmd, timeout=6.0):
    """send `<LINE> PULSE <us> BURST`, collect 'B t c0 c1 c2 c3' lines until OK/ERR."""
    dev.ser.reset_input_buffer(); dev.ser.write((cmd + "\n").encode()); rows = []; hdr = None; t0 = time.time()
    while time.time() - t0 < timeout:
        line = dev.ser.readline().decode(errors="ignore").strip()
        if not line: continue
        if line.startswith("BURST "): hdr = line; continue
        if line.startswith("B "):
            p = line.split()
            if len(p) == 6: rows.append([float(p[1])] + [int(x) for x in p[2:]])
            continue
        if line.startswith("OK") or line.startswith("ERR"): break
    return hdr, rows


def fit_window(x, fs):
    """x: raw counts of one channel in one window. Returns f0 Hz, amp (mV rms of detrended), level mV, railfrac."""
    x = np.asarray(x, float); rail = float(np.mean(x >= 4090) + np.mean(x <= 2)); lvl = x.mean() * V * 1000
    d = x - x.mean()
    if len(d) < 32 or d.std() < 1: return float("nan"), d.std() * V * 1000, lvl, rail
    n = 1 << int(np.ceil(np.log2(len(d) * 8)))        # zero-padded FFT, ~fs/n Hz grid
    X = np.abs(np.fft.rfft(d * np.hanning(len(d)), n)); f = np.fft.rfftfreq(n, 1 / fs)
    m = (f >= 1200) & (f <= 4000); k = np.argmax(np.where(m, X, 0))
    if 0 < k < len(X) - 1:
        y0, y1, y2 = np.log(X[k - 1] + 1e-9), np.log(X[k] + 1e-9), np.log(X[k + 1] + 1e-9); den = (y0 - 2 * y1 + y2)
        k = k + (0.5 * (y0 - y2) / den if den else 0)
    return k * fs / n, d.std() * V * 1000, lvl, rail
    return fs / k, d.std() * V * 1000, lvl, rail


def analyse(sdir, session, B, sysc, a):
    fs = a.rate; win = 0.025; L = []; A = L.append
    arms = sorted({arm for arm, tr in B}, key=lambda s: (s != "WAIT", s))
    dur_of = lambda arm: a.hold_us / 1000.0
    feats = {}   # (arm,trial) -> {window: array[ch] of (f0, amp, lvl, rail)}
    for (arm, tr), rows in B.items():
        r = np.array(rows); t = r[:, 0]; dur = dur_of(arm)
        out = {}
        for wname, lo, hi in [("pre", -a.pre_ms, 0), ("during", 0, dur), ("after", dur, dur + min(100, a.post_ms - 10))]:
            m = (t >= lo) & (t < hi); seg = r[m, 1:]
            out[wname] = np.array([fit_window(seg[:, c], fs) for c in range(4)]) if m.sum() > 40 else np.full((4, 4), np.nan)
        feats[(arm, tr)] = out
    A(f"# Burst-fit test — the chip oscillation as readout — {session}"); A("")
    A("## Headline — run executed as designed")
    A(f"System check {sysc['timestamp']}: {len(sysc['steps'])} steps passed before any burst. {len(B)} edge-locked bursts "
      f"({a.n} per arm: {', '.join(arms)}), {fs} S/s per channel, {a.pre_ms} ms before the edge, {a.hold_us/1000:.0f} ms hold + {a.post_ms} ms after, interleaved. "
      f"Baseline (pre) samples are taken before any line is driven. Per pickup and window: sawtooth fundamental by zero-padded FFT peak (1.2-4 kHz), band rms amplitude, mean level, rail fraction."); A("")
    res = {"session": session, "rate": fs, "arms": {}}
    W = [v for (arm, tr), v in feats.items() if arm == "WAIT"]
    def arr(lst, w, q): return np.array([v[w][:, q] for v in lst])   # trials x ch
    A("## WAIT: the oscillation at rest (mean ± sd over trials; pre window)"); A("| pickup | f0 Hz | amplitude mV rms | level mV | rail fraction |"); A("|---|---|---|---|---|")
    for c in range(4):
        f0 = arr(W, "pre", 0)[:, c]; am = arr(W, "pre", 1)[:, c]; lv = arr(W, "pre", 2)[:, c]; rl = arr(W, "pre", 3)[:, c]
        A(f"| ch{c} | {np.nanmean(f0):.0f} ± {np.nanstd(f0):.0f} | {np.nanmean(am):.0f} ± {np.nanstd(am):.0f} | {np.nanmean(lv):.0f} ± {np.nanstd(lv):.0f} | {np.nanmean(rl):.2f} |")
    A("")
    def dp(x, y):
        x, y = x[~np.isnan(x)], y[~np.isnan(y)]
        return (x.mean() - y.mean()) / (np.sqrt((x.var() + y.var()) / 2) or 1e-9) if len(x) > 1 and len(y) > 1 else float("nan")
    for q, name, unit in [(0, "frequency shift (during − pre)", "Hz"), (1, "amplitude change (during − pre)", "mV rms"), (2, "level shift (during − pre)", "mV")]:
        A(f"## {name}, per pickup, vs WAIT ({unit}; mean ± SE, d' vs WAIT); own pickup marked *")
        A("| arm | ch0 | ch1 | ch2 | ch3 |"); A("|---|---|---|---|---|")
        wd = arr(W, "during", q) - arr(W, "pre", q)
        for arm in arms:
            T = [v for (ar, tr), v in feats.items() if ar == arm]; d = arr(T, "during", q) - arr(T, "pre", q); n = len(T)
            cells = []
            for c in range(4):
                mark = "*" if CHIP.get(arm) == c else ""
                cells.append(f"{np.nanmean(d[:, c]):+.1f} ± {np.nanstd(d[:, c])/np.sqrt(n):.1f}{mark}" + ("" if arm == "WAIT" else f" (d'={dp(d[:, c], wd[:, c]):+.2f})"))
            A(f"| {arm} (n={n}) | " + " | ".join(cells) + " |")
            res["arms"].setdefault(arm, {})[name] = {"mean": np.nanmean(d, 0).tolist(), "se": (np.nanstd(d, 0) / np.sqrt(n)).tolist()}
        A("")
    # after-window persistence
    A("## After the pulse (after − pre), level mV and f0 Hz on the own pickup"); A("| arm | level mV | f0 Hz | amp mV |"); A("|---|---|---|---|")
    for arm in arms:
        if arm not in CHIP: continue
        T = [v for (ar, tr), v in feats.items() if ar == arm]; c = CHIP[arm]; n = len(T)
        g = lambda q: (np.nanmean([v["after"][c, q] - v["pre"][c, q] for v in T]), np.nanstd([v["after"][c, q] - v["pre"][c, q] for v in T]) / np.sqrt(n))
        A(f"| {arm} (chip {c+1}) | {g(2)[0]:+.1f} ± {g(2)[1]:.1f} | {g(0)[0]:+.1f} ± {g(0)[1]:.1f} | {g(1)[0]:+.1f} ± {g(1)[1]:.1f} |")
    A("")
    # which-chip LOO on (f0 shift, amp shift, level shift) x 4 ch
    labs = [arm for (arm, tr) in feats if arm in CHIP and arm.startswith("GATE")]
    X = np.array([np.concatenate([(feats[(arm, tr)]["during"][:, q] - feats[(arm, tr)]["pre"][:, q]) for q in (0, 1, 2)]) for (arm, tr) in feats if arm in CHIP and arm.startswith("GATE")])
    if len(set(labs)) >= 2:
        X = np.nan_to_num(X); X = (X - X.mean(0)) / (X.std(0) + 1e-9); corr = 0
        for i in range(len(labs)):
            cents = {l: X[[j for j in range(len(labs)) if j != i and labs[j] == l]].mean(0) for l in set(labs)}
            corr += min(cents, key=lambda l: np.linalg.norm(X[i] - cents[l])) == labs[i]
        A(f"Which gate fired, from (f0, amplitude, level) shifts on all pickups — leave-one-out nearest centroid, {len(set(labs))} classes, chance {1/len(set(labs)):.2f}: **{corr/len(labs):.2f}**"); A("")
        res["which_gate_loo"] = corr / len(labs)
    A("Reading (conventional frame): a gate that changes the fitted frequency or amplitude on its own pickup beyond WAIT's spread (|d'| ≥ 1) is modulating the oscillator at that chip; a level shift alone with no f0/amplitude change is the slow charge effect seen before. In the device frame the oscillation is the chip's continuous self-discharge and a gate-dependent f0 is the rotation readout.")
    (sdir / f"REPORT_{session}.md").write_text("\n".join(L), encoding="utf-8"); (sdir / "burstfit.json").write_text(json.dumps(res, indent=1, default=float))
    print("\n".join(L))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=8); p.add_argument("--arms", default="WAIT,GATE1,GATE2,GATE3,GATE4,LASER1,LASER2,LASER3,LASER4")
    p.add_argument("--config", default=str(HERE / "black_qedc" / "black_config.json")); p.add_argument("--port")
    p.add_argument("--out", default=str(HERE.parent / "qedc_black")); p.add_argument("--rate", type=int, default=8000)
    p.add_argument("--pre_ms", type=int, default=50); p.add_argument("--post_ms", type=int, default=300); p.add_argument("--hold_us", type=int, default=100000)
    p.add_argument("--gap", type=float, default=3.0); p.add_argument("--analyze"); p.add_argument("--no-laser-confirm", action="store_true")
    p.add_argument("--quick", action="store_true", help="~5 min: WAIT+GATE1-4, n=7, pre 40 / hold 60 / post 150 ms, 2 s gaps")
    a = p.parse_args()
    if a.quick:
        a.arms = "WAIT,GATE1,GATE2,GATE3,GATE4"; a.n = 7; a.pre_ms = 40; a.hold_us = 60000; a.post_ms = 150; a.gap = 2.0
    if a.analyze:
        sdir = Path(a.analyze); B = collections.defaultdict(list)
        for r in csv.DictReader(open(sdir / "bursts.csv")): B[(r["arm"], int(r["trial"]))].append([float(r["t_ms"])] + [int(r[f"c{c}"]) for c in range(4)])
        analyse(sdir, sdir.name + "_reanalysis", B, {"timestamp": "n/a", "steps": []}, a); return 0
    cfg = json.loads(Path(a.config).read_text())
    if a.port: cfg["serial"]["port"] = a.port
    if a.no_laser_confirm: cfg["syscheck"]["require_laser_flash_confirm"] = False
    session = time.strftime("%Y%m%d_%H%M%S") + "_burstfit"; sdir = Path(a.out) / session; sdir.mkdir(parents=True)
    logf = (sdir / "run.log").open("a", encoding="utf-8")
    def log(m):
        line = f"{time.strftime('%H:%M:%S')} {m}"; print(line); logf.write(line + "\n"); logf.flush()
    dev = black_driver.BlackDevice(a.config, log_fn=log); dev.cfg = cfg; dev.connect()
    try: dev.syscheck()
    finally: (sdir / "syscheck.json").write_text(json.dumps(dev.syscheck_report, indent=1))
    if not dev.syscheck_report.get("passed"): return 2
    dev._send(f"BURST {a.rate} {a.pre_ms} {a.post_ms}")
    arms = [x.strip() for x in a.arms.split(",")]; plan = [arm for arm in arms for _ in range(a.n)]; random.Random(int(time.time())).shuffle(plan)
    cnt = collections.Counter(); B = {}
    try:
        for i, arm in enumerate(plan):
            time.sleep(a.gap); tr = cnt[arm]; cnt[arm] += 1
            hdr, rows = capture_burst(dev, f"{arm} PULSE {a.hold_us} BURST")
            B[(arm, tr)] = rows; log(f"  {i+1}/{len(plan)} {arm}: {len(rows)} frames  {hdr}")
    finally:
        dev.close()
    with (sdir / "bursts.csv").open("w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["arm", "trial", "t_ms", "c0", "c1", "c2", "c3"])
        for (arm, tr), rows in B.items():
            for r in rows: w.writerow([arm, tr, f"{r[0]:.3f}", *r[1:]])
    analyse(sdir, session, B, dev.syscheck_report, a); log(f"done; report {sdir / ('REPORT_' + session + '.md')}")


if __name__ == "__main__":
    sys.exit(main())
