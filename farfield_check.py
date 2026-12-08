r"""
Quick far-field filter check on the Black device (~4 min): WAIT and GATE1-4 as 300 ms holds, n per arm, interleaved.
For every pulse the far-field component (shared array pattern from the calibration table) is removed, and the report
shows raw vs filtered: far-field amplitude per arm, residual on each pickup, null sd before/after, the pulsed chip's own
pickup vs the others, and whether the residuals identify which chip fired (leave-one-out).

    python farfield_check.py --dry-run
    python farfield_check.py --n 6                # 30 pulses, ~4 min
    python farfield_check.py --n 6 --arms WAIT,GATE1,GATE2,GATE3,GATE4,LASER1,LASER2

Output ..\qedc_black\<stamp>_ffcheck\ : raw_samples.csv, farfield_check.json, REPORT_<stamp>.md
Also usable offline on any sampled-pulse raw_samples.csv:  python farfield_check.py --analyze <folder>
"""
import argparse, json, os, sys, time, csv, random, warnings, collections
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); warnings.filterwarnings("ignore")
from black_qedc import black_driver
from black_qedc.black_capture import capture, Simulator
from black_qedc.farfield import FarField

CHIP = {"GATE1": 0, "GATE2": 1, "GATE3": 2, "GATE4": 3, "LASER1": 0, "LASER2": 1, "LASER3": 2, "LASER4": 3}


def feats(samples):
    pre = np.array([v for tg, t, v in samples if tg == "pre"]); dur = np.array([v for tg, t, v in samples if tg == "dur"])
    post = [(t, v) for tg, t, v in samples if tg == "post"]; pm = pre.mean(0)
    win = lambda lo, hi: np.array([v for t, v in post if t is not None and lo <= t < hi]).mean(0) - pm
    return {"pre_mean": pm, "during": dur.mean(0) - pm, "f0_100": win(0, 100), "f100_300": win(100, 300)}


def analyse(sdir, session, rows, ff, sysc, a):
    tr = collections.defaultdict(list)
    for r in rows: tr[(r[0], r[1])].append((r[2], r[3], r[4:8]))
    F = {k: feats(v) for k, v in tr.items()}
    arms = sorted({k[1] for k in F}, key=lambda s: (s != "WAIT", s))
    out = {"session": session, "calibration": ff.path, "arms": {}}
    L = []; A = L.append
    A(f"# Far-field filter check — {session}"); A("")
    A("## Headline — run executed as designed")
    A(f"System check {sysc['timestamp']}: all {len(sysc['steps'])} steps passed before any trial. {len(F)} firmware-timed 300 ms hold pulses "
      f"({a.n} per arm: {', '.join(arms)}), interleaved; each sampled through (PRE/DURING/READ). Far-field component removed per pulse using {Path(ff.path).name}."); A("")
    A("## Per arm: far-field amplitude (event signal) and near-field residual per pickup, window = during hold, mV ± SE")
    A("| arm | far-field amplitude | residual ch0 | residual ch1 | residual ch2 | residual ch3 | raw ch0 | raw ch1 | raw ch2 | raw ch3 |"); A("|---|---|---|---|---|---|---|---|---|---|")
    stats = {}
    for arm in arms:
        ks = [k for k in F if k[1] == arm]
        amps = []; res = []; raw = []
        for k in ks:
            amp, r = ff.split(F[k]["during"], "during"); amps.append(amp); res.append(r); raw.append(F[k]["during"])
        amps = np.array(amps); res = np.array(res); raw = np.array(raw); n = len(ks)
        stats[arm] = {"n": n, "amp": amps, "res": res, "raw": raw}
        f = lambda v: f"{v.mean()*1000:+.0f} ± {v.std()*1000/np.sqrt(n):.0f}"
        A(f"| {arm} (n={n}) | {f(amps)} | " + " | ".join(f(res[:, j]) for j in range(4)) + " | " + " | ".join(f(raw[:, j]) for j in range(4)) + " |")
        out["arms"][arm] = {"n": n, "ff_amp_mV": float(amps.mean() * 1000), "ff_amp_se": float(amps.std() * 1000 / np.sqrt(n)),
                            "resid_mV": (res.mean(0) * 1000).tolist(), "raw_mV": (raw.mean(0) * 1000).tolist()}
    A("")
    if "WAIT" in stats:
        w = stats["WAIT"]
        A("## Null (WAIT) scatter per pickup, mV: raw vs after far-field removal"); A("| | ch0 | ch1 | ch2 | ch3 | far-field amp |"); A("|---|---|---|---|---|---|")
        A("| raw sd | " + " | ".join(f"{x*1000:.0f}" for x in w["raw"].std(0)) + " | – |")
        A("| residual sd | " + " | ".join(f"{x*1000:.0f}" for x in w["res"].std(0)) + f" | {w['amp'].std()*1000:.0f} |"); A("")
        mods = [arm for arm in arms if arm != "WAIT"]
        allamp = np.concatenate([stats[m]["amp"] for m in mods]) if mods else np.array([])
        if len(allamp):
            d = (allamp.mean() - w["amp"].mean()) / np.sqrt((allamp.var() + w["amp"].var()) / 2)
            A(f"Event detection on far-field amplitude: modulators {allamp.mean()*1000:+.0f} ± {allamp.std()*1000/np.sqrt(len(allamp)):.0f} mV vs WAIT {w['amp'].mean()*1000:+.0f} ± {w['amp'].std()*1000/np.sqrt(len(w['amp'])):.0f} mV, d' = {d:.2f}"); A("")
            out["event_dprime"] = float(d)
    # own-pickup vs others on residual
    A("## Near-field test: residual on the pulsed chip's own pickup vs the other three (mV ± SE); and which-chip identification from residuals")
    A("| arm | own pickup residual | mean of others | own/others | own pickup raw | others raw |"); A("|---|---|---|---|---|---|")
    for arm in arms:
        if arm not in CHIP: continue
        c = CHIP[arm]; s = stats[arm]; n = s["n"]
        own = s["res"][:, c]; oth = np.delete(s["res"], c, axis=1).mean(1); rown = s["raw"][:, c]; roth = np.delete(s["raw"], c, axis=1).mean(1)
        A(f"| {arm} (chip {c+1}) | {own.mean()*1000:+.0f} ± {own.std()*1000/np.sqrt(n):.0f} | {oth.mean()*1000:+.0f} ± {oth.std()*1000/np.sqrt(n):.0f} | {abs(own.mean())/(abs(oth.mean()) or 1e-9):.2f} | {rown.mean()*1000:+.0f} | {roth.mean()*1000:+.0f} |")
    # LOO which-chip on residuals vs raw
    labs = [k[1] for k in F if k[1] in CHIP]; Xr = np.array([ff.split(F[k]["during"], "during")[1] for k in F if k[1] in CHIP]); Xw = np.array([F[k]["during"] for k in F if k[1] in CHIP])
    def loo(X):
        if len(set(labs)) < 2: return float("nan")
        corr = 0
        for i in range(len(labs)):
            cents = {l: np.mean([X[j] for j in range(len(labs)) if j != i and labs[j] == l], 0) for l in set(labs)}
            corr += (min(cents, key=lambda l: np.linalg.norm(X[i] - cents[l])) == labs[i])
        return corr / len(labs)
    A(""); A(f"Which chip fired (leave-one-out nearest centroid, {len(set(labs))} classes, chance {1/max(1,len(set(labs))):.2f}): raw {loo(Xw):.2f}, after far-field removal {loo(Xr):.2f}")
    out["which_chip_loo"] = {"raw": loo(Xw), "filtered": loo(Xr)}
    A(""); A("Reading: if the own-pickup residual stands out (own/others ≫ 1) and the which-chip accuracy rises after filtering, a near-field per-chip signal is present under the far field; if residuals are ~0 everywhere and accuracy stays at chance, the array sees only the shared emission.")
    (sdir / f"REPORT_{session}.md").write_text("\n".join(L), encoding="utf-8")
    (sdir / "farfield_check.json").write_text(json.dumps(out, indent=1))
    print("\n".join(L))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=6); p.add_argument("--arms", default="WAIT,GATE1,GATE2,GATE3,GATE4")
    p.add_argument("--config", default=str(HERE / "black_qedc" / "black_config.json")); p.add_argument("--port")
    p.add_argument("--out", default=str(HERE.parent / "qedc_black")); p.add_argument("--espavg", type=int, default=256)
    p.add_argument("--hold_us", type=int, default=300000); p.add_argument("--gap", type=float, default=3.0)
    p.add_argument("--analyze", help="existing folder with raw_samples.csv (trial,kind,arm,tag,t_ms,ch0..3)")
    p.add_argument("--dry-run", action="store_true"); p.add_argument("--no-laser-confirm", action="store_true")
    a = p.parse_args()
    ff = FarField(); print(ff.describe())
    if a.analyze:
        sdir = Path(a.analyze); rows = []
        for r in csv.DictReader(open(sdir / "raw_samples.csv")):
            if r.get("kind", "hold") != "hold": continue
            rows.append([int(r["trial"]), r["arm"], r["tag"], float(r["t_ms"]) if r["t_ms"] not in ("", "None") else None, *[float(r[f"ch{c}"]) for c in range(4)]])
        analyse(sdir, sdir.name + "_reanalysis", rows, ff, {"timestamp": "n/a", "steps": []}, a); return 0
    cfg = json.loads(Path(a.config).read_text())
    if a.port: cfg["serial"]["port"] = a.port
    if a.no_laser_confirm: cfg["syscheck"]["require_laser_flash_confirm"] = False
    session = time.strftime("%Y%m%d_%H%M%S") + "_ffcheck" + ("_dryrun" if a.dry_run else "")
    sdir = Path(a.out) / session; sdir.mkdir(parents=True)
    logf = (sdir / "run.log").open("a", encoding="utf-8")
    def log(m):
        line = f"{time.strftime('%H:%M:%S')} {m}"; print(line); logf.write(line + "\n"); logf.flush()
    log(f"session {session}; {ff.describe()}")
    dev = black_driver.BlackDevice(a.config, log_fn=log, dry_run=a.dry_run); dev.cfg = cfg; dev.connect()
    try: dev.syscheck()
    finally: (sdir / "syscheck.json").write_text(json.dumps(dev.syscheck_report, indent=1))
    if not dev.syscheck_report.get("passed"): return 2
    if not a.dry_run: dev._send(f"ESPAVG {a.espavg}")
    arms = [x.strip() for x in a.arms.split(",")]
    plan = [arm for arm in arms for _ in range(a.n)]; random.Random(int(time.time())).shuffle(plan)
    l2c = {f"GATE{k+1}": k for k in range(4)}; l2c.update({f"LASER{k+1}": k for k in range(4)})
    sim = Simulator(l2c, noise=0.03, kick=0.04, tau=0.4) if a.dry_run else None
    rows = []
    try:
        for i, arm in enumerate(plan):
            time.sleep(a.gap if not a.dry_run else 0)
            cmd = f"{arm} PULSE {a.hold_us} READ 30 PRE 12 DURING"
            s = sim.run([] if arm == "WAIT" else [arm], a.hold_us, 12, 30, True, espavg=a.espavg) if a.dry_run else capture(dev, cmd, a.hold_us / 1e6, extra_lines=60)
            for tag, t, v in s: rows.append([i, arm, tag, t, *v])
            log(f"  {i+1}/{len(plan)} {arm}: {len(s)} samples")
    finally:
        dev.close()
    with (sdir / "raw_samples.csv").open("w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["trial", "kind", "arm", "tag", "t_ms", "ch0", "ch1", "ch2", "ch3"]); w.writerows([[r[0], "hold", r[1], r[2], r[3], *r[4:]] for r in rows])
    analyse(sdir, session, rows, ff, dev.syscheck_report, a)
    log(f"done; report {sdir / ('REPORT_' + session + '.md')}")


if __name__ == "__main__":
    sys.exit(main())
