r"""
Antenna calibration for the Black device: what does each ESP32 ADC pickup receive from each emitter (chip gate / laser),
near field vs far field, and with what orientation (sign) and time course.

The device is the emitter; the four pickups (GPIO35/34/39/36 under chips 1..4) are the receiving array.
Modulators: GATE1-4, LASER1-4, pairs (GATES = GATE1+GATE2), ALLGATES, ALLLASERS, and WAIT (null). Each arm is a
firmware-timed pulse sampled through (PRE / DURING / READ); arms are interleaved and shuffled; n trials per arm.
Two pulse widths (20 ms "edge" and 300 ms "hold") so rising-edge, during-hold and falling-edge responses separate.

Outputs (session folder ..\qedc_black\<stamp>_antenna\):
  raw_samples.csv              every firmware sample (arm, trial, tag, t_ms, ch0..ch3)
  coupling_matrix.csv          response of each pickup to each modulator: during-pulse, post 0-100 ms, post 100-300 ms,
                               late 300-600 ms (mV, mean +- SE), minus the WAIT null
  REPORT_<stamp>.md            headline, system check, coupling matrices, near/far-field fit per emitter (response vs
                               chip-pickup distance, exponent n in R ~ d^-n), common-mode share, sign pattern per emitter,
                               rising vs falling edge, gate vs laser, which-line classification from the array pattern
                               (leave-one-out LDA, confusion matrix), condition number of the coupling matrix

    python antenna_calib.py --dry-run
    python antenna_calib.py --n 8                 # ~12 min: 14 arms x 8 trials, 3 s gap
    python antenna_calib.py --n 12 --espavg 16    # ~18 min

Geometry (edit black_qedc\black_geometry.json if different): chips at the corners of a 12 x 6 cm rectangle,
chip 1 (0,0) chip 2 (12,0) chip 3 (12,6) chip 4 (0,6) cm; each pickup 1 cm below its own chip.
"""
import argparse, json, os, random, sys, time, csv, math, warnings
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")
from black_qedc import black_driver
from black_qedc.black_capture import capture, Simulator

DEFAULT_GEOM = {"chips_cm": {"1": [0, 0], "2": [12, 0], "3": [12, 6], "4": [0, 6]}, "pickup_offset_cm": 1.0,
                "_comment": "chip positions (cm) and vertical offset of each pickup below its chip; distance from emitter k to pickup j = sqrt(|xy_k-xy_j|^2 + offset^2)"}
ARMS_EDGE = ["WAIT", "GATE1", "GATE2", "GATE3", "GATE4", "LASER1", "LASER2", "LASER3", "LASER4", "GATES", "ALLGATES", "ALLLASERS"]
ARMS_HOLD = ["WAIT", "GATE1", "GATE2", "GATE3", "GATE4", "LASER1", "LASER2"]
EMITTER_CHIP = {"GATE1": 1, "GATE2": 2, "GATE3": 3, "GATE4": 4, "LASER1": 1, "LASER2": 2, "LASER3": 3, "LASER4": 4}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=8); p.add_argument("--config", default=str(HERE / "black_qedc" / "black_config.json"))
    p.add_argument("--geometry", default=str(HERE / "black_qedc" / "black_geometry.json"))
    p.add_argument("--port"); p.add_argument("--out", default=str(HERE.parent / "qedc_black"))
    p.add_argument("--espavg", type=int, default=256); p.add_argument("--gap", type=float, default=3.0)
    p.add_argument("--pre", type=int, default=12); p.add_argument("--post", type=int, default=30)
    p.add_argument("--edge_us", type=int, default=20000); p.add_argument("--hold_us", type=int, default=300000)
    p.add_argument("--dry-run", action="store_true"); p.add_argument("--no-laser-confirm", action="store_true")
    a = p.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    if a.port: cfg["serial"]["port"] = a.port
    if a.no_laser_confirm: cfg["syscheck"]["require_laser_flash_confirm"] = False
    geom = json.loads(Path(a.geometry).read_text()) if Path(a.geometry).exists() else DEFAULT_GEOM
    if not Path(a.geometry).exists(): Path(a.geometry).write_text(json.dumps(DEFAULT_GEOM, indent=1))
    session = time.strftime("%Y%m%d_%H%M%S") + "_antenna" + ("_dryrun" if a.dry_run else "")
    sdir = Path(a.out) / session; sdir.mkdir(parents=True)
    logf = (sdir / "run.log").open("a", encoding="utf-8")
    def log(m):
        line = f"{time.strftime('%H:%M:%S')} {m}"; print(line); logf.write(line + "\n"); logf.flush()
    log(f"session {session} -> {sdir}; n={a.n}; ESPAVG {a.espavg}; edge {a.edge_us/1000:.0f} ms, hold {a.hold_us/1000:.0f} ms")
    dev = black_driver.BlackDevice(a.config, log_fn=log, dry_run=a.dry_run); dev.cfg = cfg; dev.connect()
    try: dev.syscheck()
    finally: (sdir / "syscheck.json").write_text(json.dumps(dev.syscheck_report, indent=1))
    if not dev.syscheck_report.get("passed"): return 2
    if not a.dry_run: dev._send(f"ESPAVG {a.espavg}")
    l2c = {f"GATE{k+1}": k for k in range(4)}; l2c.update({f"LASER{k+1}": k for k in range(4)})
    sim = Simulator(l2c, noise=0.02, kick=0.05, tau=0.4) if a.dry_run else None
    dt = 0.012 + 0.0035 * a.espavg   # approx read spacing
    plan = [("edge", arm) for arm in ARMS_EDGE for _ in range(a.n)] + [("hold", arm) for arm in ARMS_HOLD for _ in range(a.n)]
    rng = random.Random(int(time.time())); rng.shuffle(plan)
    log(f"{len(plan)} trials, est {len(plan) * (a.gap + (a.pre + a.post) * dt + 0.3) / 60:.0f} min")
    rows = []; t0 = time.time()
    try:
        for i, (kind, arm) in enumerate(plan):
            time.sleep(a.gap if not a.dry_run else 0)
            us = a.edge_us if kind == "edge" else a.hold_us
            cmd = f"{arm} PULSE {us} READ {a.post} PRE {a.pre} DURING"
            if a.dry_run:
                lines = {"GATES": ["GATE1", "GATE2"], "ALLGATES": [f"GATE{k}" for k in range(1, 5)], "ALLLASERS": [f"LASER{k}" for k in range(1, 5)], "WAIT": []}.get(arm, [arm])
                s = sim.run(lines, us, a.pre, a.post, True, espavg=a.espavg)
            else:
                s = capture(dev, cmd, us / 1e6, extra_lines=a.pre + a.post + int(us / 1e6 / dt) + 5)
            for tag, t, v in s: rows.append([i, kind, arm, tag, t, *v])
            if i % 10 == 0 or i == len(plan) - 1:
                el = time.time() - t0; log(f"  {i+1}/{len(plan)} {kind} {arm}: {len(s)} samples; elapsed {el/60:.1f} min")
    finally:
        dev.close()
    with (sdir / "raw_samples.csv").open("w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["trial", "kind", "arm", "tag", "t_ms", "ch0", "ch1", "ch2", "ch3"]); w.writerows(rows)
    analyse(sdir, session, rows, geom, dev.syscheck_report, a, dt)
    log(f"done; report {sdir / ('REPORT_' + session + '.md')}")


# ------------------------------------------------------------------ analysis
def analyse(sdir, session, rows, geom, sysc, a, dt):
    import collections
    trials = collections.defaultdict(list)
    for r in rows: trials[(r[0], r[1], r[2])].append(r[3:])
    def feats(samples):
        pre = np.array([s[2:] for s in samples if s[0] == "pre"]); dur = np.array([s[2:] for s in samples if s[0] == "dur"])
        post = [(s[1], s[2:]) for s in samples if s[0] == "post"]
        pm = pre.mean(0) if len(pre) else np.full(4, np.nan)
        win = lambda lo, hi: (np.array([v for t, v in post if t is not None and lo <= t < hi]).mean(0) - pm) if any(t is not None and lo <= t < hi for t, v in post) else np.full(4, np.nan)
        return {"during": (dur.mean(0) - pm) if len(dur) else np.full(4, np.nan), "p0_100": win(0, 100), "p100_300": win(100, 300), "p300_600": win(300, 600),
                "pre_sd": pre.std(0) if len(pre) > 1 else np.full(4, np.nan)}
    F = {k: feats(v) for k, v in trials.items()}
    WINS = ["during", "p0_100", "p100_300", "p300_600"]
    arms = {"edge": ARMS_EDGE, "hold": ARMS_HOLD}
    M = {}   # (kind, win) -> dict arm -> (mean4, se4) minus WAIT mean
    for kind in arms:
        for w in WINS:
            null = np.array([F[k][w] for k in F if k[1] == kind and k[2] == "WAIT"])
            nm = np.nanmean(null, 0)
            for arm in arms[kind]:
                X = np.array([F[k][w] for k in F if k[1] == kind and k[2] == arm])
                M[(kind, w, arm)] = (np.nanmean(X, 0) - nm, np.nanstd(X, 0) / max(1, np.sqrt(len(X))), len(X))
    # distances
    ch = geom["chips_cm"]; off = geom["pickup_offset_cm"]
    def dist(emitter_chip, pickup):  # pickup j (0..3) is under chip j+1
        x1, y1 = ch[str(emitter_chip)]; x2, y2 = ch[str(pickup + 1)]
        return math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2 + off ** 2)
    L = []; A = L.append
    A(f"# Black device antenna calibration — {session}"); A("")
    A("## Headline — run executed as designed")
    A(f"System check {sysc['timestamp']}: all {len(sysc['steps'])} steps passed before any trial. {len(trials)} firmware-timed, sampled-through pulses "
      f"({a.n} per arm; edge {a.edge_us//1000} ms arms: {', '.join(ARMS_EDGE)}; hold {a.hold_us//1000} ms arms: {', '.join(ARMS_HOLD)}), interleaved and shuffled, "
      f"ESPAVG {a.espavg} (~{dt*1000:.0f} ms per read), {a.pre} PRE / DURING / {a.post} READ per pulse, {a.gap} s gap. All samples in raw_samples.csv."); A("")
    A("## Coupling matrices (mV, mean ± SE over trials, WAIT null subtracted). Rows = modulator, columns = pickup ch0..ch3 (under chips 1..4)")
    csvrows = [["kind", "window", "arm", "n", "ch0", "se0", "ch1", "se1", "ch2", "se2", "ch3", "se3"]]
    for kind in arms:
        for w in WINS:
            A(f"### {kind} pulse ({(a.edge_us if kind=='edge' else a.hold_us)//1000} ms) — window {w}")
            A("| modulator | ch0 | ch1 | ch2 | ch3 |"); A("|---|---|---|---|---|")
            for arm in arms[kind]:
                m, se, n = M[(kind, w, arm)]
                A(f"| {arm} (n={n}) | " + " | ".join(f"{m[j]*1000:+.1f} ± {se[j]*1000:.1f}" for j in range(4)) + " |")
                csvrows.append([kind, w, arm, n] + [f"{x*1000:.2f}" for pair in zip(m, se) for x in pair])
            A("")
    with (sdir / "coupling_matrix.csv").open("w", newline="") as fh: csv.writer(fh).writerows(csvrows)
    # null scatter
    A("## Null scatter (WAIT trials): sd of each window statistic per pickup, mV — the floor every entry above is measured against")
    A("| kind | window | ch0 | ch1 | ch2 | ch3 |"); A("|---|---|---|---|---|---|")
    for kind in arms:
        for w in WINS:
            null = np.array([F[k][w] for k in F if k[1] == kind and k[2] == "WAIT"])
            A(f"| {kind} | {w} | " + " | ".join(f"{x*1000:.0f}" for x in np.nanstd(null, 0)) + " |")
    A("")
    # near vs far field: for each single emitter, |response| vs distance, fit exponent
    A("## Near field vs far field — |response| of each pickup vs its distance from the emitter (edge pulses, window p0_100; hold pulses, window during)")
    A("Fit |R| = A·d^(−n): n ≈ 3 is a near-field (quasi-static, capacitive/inductive) fall-off, n ≈ 1 far-field, n ≈ 0 a shared/global field or common-mode pickup. With only 4 distances per emitter the exponent is indicative.")
    A("| emitter | kind/window | d (cm) → R (mV) for ch0..ch3 | fitted n | own-pickup / mean of others | common-mode share |"); A("|---|---|---|---|---|---|")
    for emitter, chip in EMITTER_CHIP.items():
        for kind, w in (("edge", "p0_100"), ("hold", "during")):
            if (kind, w, emitter) not in M: continue
            m, se, n = M[(kind, w, emitter)]
            ds = np.array([dist(chip, j) for j in range(4)]); R = np.abs(m) * 1000
            ok = R > 1e-6
            try:
                slope = np.polyfit(np.log(ds[ok]), np.log(R[ok] + 1e-9), 1)[0]; nexp = -slope
            except Exception:
                nexp = float("nan")
            own = R[chip - 1]; others = np.mean([R[j] for j in range(4) if j != chip - 1]) or 1e-9
            cm = abs(m.mean()) / (np.abs(m).mean() or 1e-9)
            A(f"| {emitter} | {kind}/{w} | " + ", ".join(f"{d:.1f}→{r:+.1f}" for d, r in zip(ds, m * 1000)) + f" | {nexp:+.2f} | {own/others:.2f} | {cm:.2f} |")
    A("")
    # sign/orientation pattern
    A("## Orientation (sign pattern) per emitter — sign of the mean response at each pickup, edge p0_100 (upper) and hold during (lower); '·' where |mean| < 1 SE")
    A("| emitter | ch0 | ch1 | ch2 | ch3 |"); A("|---|---|---|---|---|")
    for emitter in EMITTER_CHIP:
        cells = []
        for kind, w in (("edge", "p0_100"), ("hold", "during")):
            if (kind, w, emitter) in M:
                m, se, n = M[(kind, w, emitter)]
                cells.append(["+" if m[j] > se[j] else ("−" if m[j] < -se[j] else "·") for j in range(4)])
        if cells: A(f"| {emitter} | " + " | ".join("/".join(c[j] for c in cells) for j in range(4)) + " |")
    A("")
    # rising vs falling edge (hold pulses): during (after rising edge) vs p0_100 (after falling edge)
    A("## Rising vs falling edge (hold pulses): response during the hold (after the rising edge) vs 0–100 ms after the falling edge, mV")
    A("| emitter | ch0 rise / fall | ch1 | ch2 | ch3 |"); A("|---|---|---|---|---|")
    for arm in ARMS_HOLD[1:]:
        r, _, _ = M[("hold", "during", arm)]; f, _, _ = M[("hold", "p0_100", arm)]
        A(f"| {arm} | " + " | ".join(f"{r[j]*1000:+.1f} / {f[j]*1000:+.1f}" for j in range(4)) + " |")
    A("")
    # additivity: GATES vs GATE1+GATE2; ALLGATES vs sum
    A("## Additivity (edge p0_100): pair/group response vs sum of singles, mV")
    g1, g2 = M[("edge", "p0_100", "GATE1")][0], M[("edge", "p0_100", "GATE2")][0]; gs = M[("edge", "p0_100", "GATES")][0]
    allg = M[("edge", "p0_100", "ALLGATES")][0]; sumg = sum(M[("edge", "p0_100", f"GATE{k}")][0] for k in range(1, 5))
    alll = M[("edge", "p0_100", "ALLLASERS")][0]; suml = sum(M[("edge", "p0_100", f"LASER{k}")][0] for k in range(1, 5))
    A("| | ch0 | ch1 | ch2 | ch3 |"); A("|---|---|---|---|---|")
    for name, v in (("GATES measured", gs), ("GATE1+GATE2 sum", g1 + g2), ("ALLGATES measured", allg), ("sum of 4 gates", sumg), ("ALLLASERS measured", alll), ("sum of 4 lasers", suml)):
        A(f"| {name} | " + " | ".join(f"{x*1000:+.1f}" for x in v) + " |")
    A("")
    # which-line classification from the array pattern (edge, p0_100 + during), LOO nearest-centroid / LDA
    A("## Can the array tell which line fired? Leave-one-out nearest-centroid on the 8-dim pattern (during + p0_100 on 4 pickups), edge pulses, single emitters + WAIT")
    labels = ["WAIT"] + list(EMITTER_CHIP)
    data = [(k[2], np.concatenate([F[k]["during"], F[k]["p0_100"]])) for k in F if k[1] == "edge" and k[2] in labels]
    data = [(l, v) for l, v in data if not np.any(np.isnan(v))]
    conf = collections.Counter(); correct = 0
    for i, (l, v) in enumerate(data):
        cents = {}
        for lab in labels:
            vs = [vv for j, (ll, vv) in enumerate(data) if j != i and ll == lab]
            if vs: cents[lab] = np.mean(vs, 0)
        pred = min(cents, key=lambda lab: np.linalg.norm(v - cents[lab]))
        conf[(l, pred)] += 1; correct += (pred == l)
    A(f"Accuracy {correct}/{len(data)} = {correct/max(1,len(data)):.2f} (chance 1/{len(labels)} = {1/len(labels):.2f}). Gate-vs-laser-vs-WAIT (3 classes): " +
      f"{sum(c for (l,p),c in conf.items() if (l[:4]==p[:4]))}/{len(data)}")
    A("| true \\ predicted | " + " | ".join(labels) + " |"); A("|" + "---|" * (len(labels) + 1))
    for l in labels: A(f"| {l} | " + " | ".join(str(conf[(l, p)]) for p in labels) + " |")
    A("")
    # coupling matrix conditioning (single emitters -> pickups), edge p0_100
    G = np.array([M[("edge", "p0_100", f"GATE{k}")][0] for k in range(1, 5)]) * 1000  # rows emitter, cols pickup
    Lz = np.array([M[("edge", "p0_100", f"LASER{k}")][0] for k in range(1, 5)]) * 1000
    for name, K in (("gates", G), ("lasers", Lz)):
        s = np.linalg.svd(K, compute_uv=False)
        A(f"Coupling matrix ({name} → pickups, edge p0_100): singular values {np.round(s,1)} mV, condition number {s[0]/(s[-1] or 1e-9):.1f}. "
          f"A condition number ≲ 5 means the four emitters can be separated by inverting the matrix; ≫ 10 means the array sees them as nearly the same pattern.")
    A("")
    A("## Side by side")
    A("| item | conventional expectation | obtained |"); A("|---|---|---|")
    A("| coupling | each qubit read by its own detector; off-diagonal ≈ 0 | see coupling matrices and own/others ratio above |")
    A("| field | n/a | near-field exponent n per emitter and common-mode share above |")
    A("| orientation | n/a | sign pattern per emitter above |")
    A(""); A("_The conventional column is the writer's frame; the right column states what was obtained._")
    (sdir / f"REPORT_{session}.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
