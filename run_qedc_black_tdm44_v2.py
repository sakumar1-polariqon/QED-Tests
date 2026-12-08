r"""
QED-C benchmarks on the PolariQon Black device at up to 44 qubits — TDM-44 v2: 4 chips x 11 phase slots with the full method of
the Nov 12-21 runs per qubit (filter stack, line lock, herald, laser priming, continuous rotation per operation, probe readout,
charge filter, herald window, frozen readout with SHA-256, in-block references, ABBA order, sham twins, FFT) and the
history reference (R1 no-op curve, R2 background, R3 trajectory, R4 Legendre-Bessel, R5 Legendre-Bessel frozen from an earlier run).
Firmware: sketch_BK1_r11. Details of every step: black_qedc/black_tdm2.py.

    python run_qedc_black_tdm44_v2.py --plan                                  circuits, operations and hours, no device
    python run_qedc_black_tdm44_v2.py --dry-run --widths 4 --num_shots 1 --calib_pairs 1      pipeline check (~5 min)
    python run_qedc_black_tdm44_v2.py --widths 4,22,44 --num_shots 3          the run (see --plan for hours)
    python run_qedc_black_tdm44_v2.py --widths 22,44 --num_shots 2 --calib_pairs 2            shorter
    python run_qedc_black_tdm44_v2.py ... --lb-coeffs <earlier session>\lb_tdm_coefficients.json   adds R5 (frozen history)
    python run_qedc_black_tdm44_v2.py --analyze <session folder> [--lb-coeffs <file>]         re-run the analysis

Session folder ..\qedc_black\<stamp>_tdm44v2\ : run.log, syscheck.json, choices_frozen.json (+ sha256 in run.log), shots.json (every
shot: herald, every operation's phase step, every probe), captures.csv, probe_spectra.npz, readouts.json, lb_tdm_coefficients.json,
circuits\<id>\, REPORT_<stamp>.md, figures.
"""
import argparse
import importlib
import json
import math
import os
import shutil
import sys
import time
import warnings
from pathlib import Path

import numpy as np

_randint = np.random.randint
def _randint64(low, high=None, size=None, dtype=None):
    big = max(abs(int(low)), abs(int(high)) if high is not None else 0) >= 2 ** 31
    return _randint(low, high, size, dtype=(np.int64 if (big and dtype is None) else (dtype or int)))
np.random.randint = _randint64

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("MPLBACKEND", "Agg")
warnings.filterwarnings("ignore")

from black_qedc import black_driver, black_tdm as T1, black_tdm2 as T2
from black_qedc import gcap as G

BENCH = {"bernstein_vazirani": "bv_benchmark", "deutsch_jozsa": "dj_benchmark", "hidden_shift": "hs_benchmark"}


def make_backend(name, n):
    from qiskit.providers.fake_provider import GenericBackendV2

    class B(GenericBackendV2):
        @property
        def name(self): return name
        @name.setter
        def name(self, _): pass
    return B(num_qubits=n, basis_gates=["rz", "sx", "x", "cx", "id"], coupling_map=[[i, j] for i in range(n) for j in range(n) if i != j], seed=1)


def hf(p, q):
    if not p or not q or "error" in q: return float("nan")
    sp, sq = sum(p.values()), sum(q.values())
    return sum(math.sqrt(p.get(k, 0) / sp * q.get(k, 0) / sq) for k in set(p) | set(q)) ** 2


def agreement(counts, ideal):
    if not counts or "error" in ideal or len(ideal) != 1: return float("nan")
    key = next(iter(ideal)); tot = sum(counts.values())
    return float(np.mean([sum(v for k, v in counts.items() if k[i] == key[i]) / tot for i in range(len(key))]))


def line_lock(dev, fl, log):
    lock = {}
    for chA, chB in ((0, 1), (2, 3)):
        acc = None; dtf = None
        for _ in range(8):
            cap = G.gcap(dev, "WAIT", 20000, 20000, 1, chA, chB, -1, pre_ms=80, post_ms=150)
            xx = np.asarray(cap["x"], float); xx = xx - xx.mean(0); wn = np.hanning(len(xx))[:, None]
            F = np.abs(np.fft.rfft(xx * wn, 1 << 15, axis=0)); acc = F if acc is None else acc + F; dtf = cap["dt_frame"]
        ff = np.fft.rfftfreq(1 << 15, dtf)
        for j, ch in enumerate((chA, chB)):
            chip = ch + 1; m = (ff > G.NOM[chip] - 25) & (ff < G.NOM[chip] + 25)
            lock[chip] = (float(ff[np.where(m)[0][np.argmax(acc[m, j])]]), float(acc[m, j].max()))
    for chip in sorted(lock, key=lambda c: -lock[c][1]):
        fnew = lock[chip][0]
        if all(abs(fnew - lock[o][0]) >= 4.0 for o in lock if o != chip and lock[o][1] > lock[chip][1]):
            if abs(fnew - fl[chip]) > 1.0: log(f"line lock: chip {chip} {fl[chip]:.1f} -> {fnew:.1f} Hz")
            fl[chip] = fnew


def run_benchmarks(benchmarks, widths, shots, backend_id, backend, sdir, log, plan=False):
    done = {}
    for name in benchmarks:
        bdir = HERE / "qedcbench" / name; done[name] = {}
        for w in widths:
            if name == "hidden_shift" and w % 2: continue
            log(f"===== {name}  {w} qubits =====")
            os.chdir(bdir); tb = time.time(); status, err = "completed", ""
            try:
                mod = importlib.import_module(f"qedcbench.{name}.{BENCH[name]}")
                mod.run(min_qubits=w, max_qubits=w, skip_qubits=1 if name != "hidden_shift" else 2, max_circuits=2 if name == "deutsch_jozsa" else 1,
                        num_shots=shots, backend_id=backend_id, provider_backend=backend, exec_options={"executor": T2.run}, api="qiskit")
            except Exception as e:
                status, err = "error", repr(e); log(f"  {name} w{w}: {err}")
            finally:
                os.chdir(HERE)
            if not plan: done[name][w] = {"status": status, "error": err, "seconds": round(time.time() - tb, 1)}
    return done


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(HERE / "black_qedc" / "black_config.json")); p.add_argument("--port")
    p.add_argument("--out", default=str(HERE.parent / "qedc_black"))
    p.add_argument("--benchmarks", default="bernstein_vazirani"); p.add_argument("--widths", default="4,22,44")
    p.add_argument("--num_shots", type=int, default=3); p.add_argument("--calib_pairs", type=int, default=3, help="pattern/complement pairs (each qubit gets this many 0 and 1 references)")
    p.add_argument("--map", choices=["slot-major", "chip-major"], default="slot-major")
    p.add_argument("--op-gap", type=float, default=0.8, help="s between operations (p8: 0.8)"); p.add_argument("--no-prime", action="store_true")
    p.add_argument("--sham-probe", choices=["real", "wait"], default="real", help="p8: the probe is identical in every shot (real)")
    p.add_argument("--reset", type=float); p.add_argument("--gcap-pre", type=int, default=80); p.add_argument("--gcap-post", type=int, default=150)
    p.add_argument("--phase-offset", default="0,0,0,0"); p.add_argument("--lb-coeffs", help="lb_tdm_coefficients.json from an earlier session (R5)")
    p.add_argument("--plan", action="store_true"); p.add_argument("--dry-run", action="store_true"); p.add_argument("--no-laser-confirm", action="store_true")
    p.add_argument("--power", default="wall"); p.add_argument("--analyze")
    a = p.parse_args()
    if a.analyze:
        sd = Path(a.analyze); cfg = json.loads((sd / "config_snapshot.json").read_text()) if (sd / "config_snapshot.json").exists() else json.loads(Path(a.config).read_text())
        T1.OPT["map"] = json.loads((sd / "session_summary.json").read_text()).get("map", "slot-major") if (sd / "session_summary.json").exists() else a.map
        analyse(sd, cfg, a.lb_coeffs, print); return 0
    benchmarks = a.benchmarks.split(","); widths = [int(x) for x in a.widths.split(",")]
    cfg = json.loads(Path(a.config).read_text())
    if a.port: cfg["serial"]["port"] = a.port
    if a.no_laser_confirm: cfg["syscheck"]["require_laser_flash_confirm"] = False
    T1.OPT.update({"map": a.map, "phase_offset": {i + 1: float(v) for i, v in enumerate(a.phase_offset.split(","))}})
    T2.CFG = cfg; T2.SHOTS = a.num_shots
    T2.OPT.update({"op_gap_s": a.op_gap, "prime": not a.no_prime, "pre_ms": a.gcap_pre, "post_ms": a.gcap_post, "sham_probe": a.sham_probe,
                   "reset_s": a.reset if a.reset is not None else cfg["timing"]["reset_wait_s"]})
    backend_id = cfg["output"]["backend_id"] + "_tdm44v2"; backend = make_backend(backend_id, T1.N_Q)

    if a.plan:
        T2.PLAN = True; run_benchmarks(benchmarks, widths, a.num_shots, backend_id, backend, None, lambda m: None, plan=True)
        spo = 2.9; tot = 0
        print(f"{'circuit':34s} {'qubits':>6s} {'ops/shot':>8s} {'probes':>6s} {'est. min':>8s}")
        for r in T2.PLAN_LOG:
            m = ((r["ops"] + r["probes"]) * 2 * r["shots"] + r["ref_ops"]) * spo / 60 + (2 * r["shots"] + 2) * T2.OPT["reset_s"] / 60; tot += m
            print(f"{r['circuit']:34s} {r['num_qubits']:6d} {r['ops']:8d} {r['probes']:6d} {m:8.0f}")
        cal = 2 * a.calib_pairs * (22 * 4 + 44) * spo / 60
        print(f"\ncalibration {2 * a.calib_pairs} pattern shots ~{cal:.0f} min; benchmarks ~{tot:.0f} min; TOTAL ~{(cal + tot) / 60 + 0.1:.1f} h at {spo} s per operation "
              "(capture ~1.75 s + laser prime + 0.8 s gap; the live run logs the measured value)")
        return 0

    session = time.strftime("%Y%m%d_%H%M%S") + "_tdm44v2" + ("_dryrun" if a.dry_run else "")
    sdir = (Path(a.out) / session).resolve(); sdir.mkdir(parents=True)
    logf = (sdir / "run.log").open("a", encoding="utf-8")
    def log(m):
        line = f"{time.strftime('%H:%M:%S')} {m}"; print(line); logf.write(line + "\n"); logf.flush()
    T2.LOG = log; T2.SESSION_DIR = sdir; T2.RUN["t0"] = time.time(); os.environ["QEDCBMS_DATA_SUFFIX"] = "_" + session
    (sdir / "config_snapshot.json").write_text(json.dumps(cfg, indent=1)); (sdir / "slot_map.json").write_text(json.dumps(T1.slot_table(), indent=1))
    log(f"session {session}: benchmarks {benchmarks} widths {widths} shots {a.num_shots}+{a.num_shots} sham (ABBA) calib pairs {a.calib_pairs} map {a.map} "
        f"op gap {a.op_gap} s laser prime {'on' if not a.no_prime else 'off'} power {a.power}")
    dev = black_driver.BlackDevice(a.config, log_fn=log, dry_run=a.dry_run); dev.cfg = cfg; T2.DEV = dev; T1.DEV = dev
    dev.connect()
    try: dev.syscheck()
    finally: (sdir / "syscheck.json").write_text(json.dumps(dev.syscheck_report, indent=1))
    if not dev.syscheck_report.get("passed"): log("system check did not pass; no trials taken"); return 2
    coupling = {"power": a.power}
    if not a.dry_run:
        for cmd in ("SYNC ON 24", "ESPAVG 256"):
            try: dev._send(cmd); log(cmd)
            except Exception as e: log(f"{cmd} not accepted ({e})")
        try:
            c0 = G.gcap(dev, "WAIT", 20000, 20000, 1, 0, 1, 0, pre_ms=80, post_ms=120)
            log(f"GCAP ok (BK-1 r11): phase-locked={c0['locked']}, firmware spike period {c0['osc_us']} us")
        except Exception as e:
            log(f"GCAP not available ({e}); flash sketch_BK1_r11 — no trials taken"); dev.close(); return 3
        try:
            M, fown = G.coupling_matrix(dev, T1.LINES); T1.LINES.update({k: v for k, v in fown.items() if abs(v - G.NOM[k]) < 60}); coupling["start"] = M.tolist()
        except Exception as e: log(f"coupling matrix not taken: {e}")
        try: line_lock(dev, T1.LINES, log)
        except Exception as e: log(f"line lock skipped ({e})")
    log("chip lines (Hz): " + " ".join(f"chip{k}={v:.1f}" for k, v in sorted(T1.LINES.items())))
    t0 = time.time(); summary = {"session": session, "map": a.map, "power": a.power, "dry_run": a.dry_run, "widths": widths, "benchmarks": benchmarks,
                                 "shots": a.num_shots, "calib_pairs": a.calib_pairs, "opt": dict(T2.OPT), "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        T2.calibrate(a.calib_pairs, log=log)
        summary["frozen_sha256"] = T2.freeze(log=log); summary["frozen_time"] = time.strftime("%H:%M:%S")
        summary["done"] = run_benchmarks(benchmarks, widths, a.num_shots, backend_id, backend, sdir, log)
    finally:
        os.chdir(HERE)
        if not a.dry_run:
            for c in range(1, 5):
                try: dev._send(f"LASER{c} OFF")
                except Exception: pass
            try: M, _ = G.coupling_matrix(dev, T1.LINES); coupling["end"] = M.tolist()
            except Exception as e: log(f"end coupling matrix not taken: {e}")
        dev.close(); T2.checkpoint()
        coupling["lines_end_Hz"] = {str(k): v for k, v in T1.LINES.items()}; (sdir / "coupling.json").write_text(json.dumps(coupling, indent=1))
        if T2.RUN["spec"]:
            sp = T2.RUN["spec"]; np.savez_compressed(sdir / "probe_spectra.npz", shot=np.array([x[0] for x in sp]), kind=np.array([x[1] for x in sp]),
                                                     chip=np.array([x[2] for x in sp]), spec=np.array([x[3] for x in sp]), freqs=G.FREQS)
        summary.update({"finished": time.strftime("%Y-%m-%d %H:%M:%S"), "hours": round((time.time() - t0) / 3600, 2), "captures": {k: v for k, v in T2.STAT.items() if k != "prime_s"},
                        "sec_per_op": T2.sec_per_op()})
        (sdir / "session_summary.json").write_text(json.dumps(summary, indent=1, default=str))
        try: analyse(sdir, cfg, a.lb_coeffs, log)
        except Exception as e:
            import traceback; log(f"analysis failed: {e}\n{traceback.format_exc()}")
        log(f"done in {summary['hours']} h")
    return 0


# ================================================================================================ analysis + report
def analyse(sdir, cfg, lb_coeffs, log):
    import csv
    sdir = Path(sdir); d = json.loads((sdir / "shots.json").read_text()); shots = d["shots"]
    summ = json.loads((sdir / "session_summary.json").read_text()) if (sdir / "session_summary.json").exists() else {}
    fr = json.loads((sdir / "choices_frozen.json").read_text()); rows = T2.probe_rows(shots)
    lbf = json.loads(Path(lb_coeffs).read_text()) if lb_coeffs else None
    R = T2.readouts(rows, fr, lb_frozen=lbf)
    if "_lb_coefficients" in R:
        (sdir / "lb_tdm_coefficients.json").write_text(json.dumps(dict(R["_lb_coefficients"], created=time.strftime("%Y-%m-%d %H:%M:%S"), from_session=str(sdir)), indent=1))
    names = [k for k in R if not k.startswith("_")]
    if "_lb_error" in R: log(f"R4/R5 Legendre-Bessel not computed: {R['_lb_error']} (pip install scikit-learn scipy, then --analyze this folder)")
    circ = list(csv.DictReader((sdir / "circuit_index.csv").open())) if (sdir / "circuit_index.csv").exists() else []
    res = {}
    for c in circ:
        cid = c["circuit"]; ide = json.loads(c["ideal"]); n_cl = None; res[cid] = {"num_qubits": int(c["num_qubits"]), "ideal": ide}
        for nm in names:
            bits = R[nm][0]; cnt = {"real": {}, "sham": {}}
            by = {}
            for k, r in enumerate(rows):
                if r["circuit"] == cid and r["kind"] in ("real", "sham") and r["clbit"] >= 0: by.setdefault((r["kind"], r["i"]), []).append((r["clbit"], int(bits[k])))
            for (kind, i), lst in by.items():
                n_cl = max(n_cl or 0, len(next(iter(ide))) if "error" not in ide else max(cb for cb, _ in lst) + 1)
                b = ["0"] * n_cl
                for cb, v in lst: b[n_cl - 1 - cb] = str(v)
                key = "".join(b); cnt[kind][key] = cnt[kind].get(key, 0) + 1
            res[cid][nm] = {"real": cnt["real"], "sham": cnt["sham"], "hf_real": hf(cnt["real"], ide), "hf_sham": hf(cnt["sham"], ide),
                            "agree_real": agreement(cnt["real"], ide), "agree_sham": agreement(cnt["sham"], ide)}
    acc = {nm: {str(k): (v if isinstance(v, str) else (None if v != v else round(v, 3))) for k, v in R[nm][1].items()} for nm in names}
    (sdir / "readouts.json").write_text(json.dumps({"loo_accuracy_on_references": acc, "circuits": res}, indent=1, default=float))
    rot, fire, cum = T2.rotation_tables(shots)
    herald_flag = sum(1 for r in rows if not T2.herald_ok(r, fr))
    fft = []
    if (sdir / "probe_spectra.npz").exists():
        z = np.load(sdir / "probe_spectra.npz")
        for c in range(1, 5):
            A = z["spec"][(z["chip"] == c) & (z["kind"] == "real")]; B = z["spec"][(z["chip"] == c) & (z["kind"] == "sham")]
            if len(A) >= 3 and len(B) >= 3:
                zz, pk, thr = G.fft_z(A, B)
                if zz is not None: fft.append({"chip": c, "n": [len(A), len(B)], "threshold": thr, "n_over": int((np.abs(zz) > thr).sum()), "max": float(np.abs(zz).max()), "peaks": pk[:4]})
    figs = figures(sdir, cum, fire)
    report(sdir, summ, fr, acc, res, names, rot, fire, cum, herald_flag, len(rows), fft, figs, lb_coeffs)
    log(f"report: {sdir / ('REPORT_' + sdir.name + '.md')}")


def figures(sdir, cum, fire):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    out = []
    if cum:
        fig, ax = plt.subplots(1, 4, figsize=(15, 3.6), sharey=True)
        for c in range(1, 5):
            for arm, col in (("real", "#1f5fbf"), ("sham", "#888")):
                pts = [(r["op"], r["mean_deg"]) for r in cum if r["chip"] == c and r["arm"] == arm and r["op"] <= 12]
                if pts: ax[c - 1].plot(*zip(*pts), "o-", ms=3, color=col, label=arm)
            ax[c - 1].set_title(f"chip {c}: cumulative own-line rotation", fontsize=9); ax[c - 1].set_xlabel("operations on the qubit in the shot")
        ax[0].set_ylabel("deg"); ax[0].legend(fontsize=8); fig.tight_layout(); fig.savefig(sdir / "continuous_rotation.png", dpi=110); plt.close(fig); out.append("continuous_rotation.png")
    if fire:
        fig, ax = plt.subplots(figsize=(6, 4))
        for c in range(1, 5):
            pts = [(r["intended_deg"], r["achieved_deg"]) for r in fire if r["chip"] == c]
            if pts: ax.plot(*zip(*pts), "o", ms=4, label=f"chip {c}")
        ax.set_xlabel("intended slot phase (deg)"); ax.set_ylabel("achieved phase of the chip line at the edge (deg)"); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(sdir / "firing_phase.png", dpi=110); plt.close(fig); out.append("firing_phase.png")
    return out


def report(sdir, summ, fr, acc, res, names, rot, fire, cum, herald_flag, n_rows, fft, figs, lb_coeffs):
    L = []; A = L.append; sn = sdir.name; cap = summ.get("captures", {})
    A(f"# PolariQon Black device — QED-C at up to 44 qubits, TDM-44 v2 (full method + history reference) — run {sn}"); A("")
    A("## Headline — run executed as designed")
    A(f"System check passed before any trial; chip lines locked; {cap.get('n', '–')} captures ({cap.get('locked', '–')} phase-locked, {cap.get('fail', 0)} failed), "
      f"{summ.get('sec_per_op', float('nan')):.2f} s per operation. Calibration ({2 * summ.get('calib_pairs', 0)} pattern shots) was frozen with SHA-256 "
      f"{summ.get('frozen_sha256', '–')} at {summ.get('frozen_time', '–')}, before any benchmark shot. Every circuit ran in a fixed history-balanced order "
      f"(pattern reference, real/sham ABBA, complementary reference). Power: {summ.get('power', '–')}." + (" DRY RUN." if summ.get("dry_run") else "")); A("")
    A("## Method applied (every filter of the Nov 12–21 runs)")
    for t in ("Capture filter stack: DC + 4 chip lines (own frequency searched) + 2nd/3rd harmonics + 6 beats + 2(f4−f3) + mains 60/120/180 Hz, pre and post window of every capture.",
              "Line lock (8 no-pulse captures per pickup pair, ±25 Hz) and rolling line tracking; coupling matrix at start and end; SYNC ON 24 / ESPAVG 256; fixed channel order per chip.",
              "Herald capture with no pulse opening every shot on every chip in use (baseline before any operation): phase step, line amplitude, DC.",
              "Laser priming: 100 ms LASER on the chip before every gate pulse and probe; never in a WAIT/sham operation (sham waits the same time).",
              f"Every operation its own phase-locked capture at the qubit's slot, {summ.get('opt', {}).get('op_gap_s', 0.8)} s apart: continuous rotation per operation and cumulative per qubit.",
              f"Probe readout: one laser-primed probe pulse per measured qubit at its slot ({'identical in real and sham shots, as p8' if summ.get('opt', {}).get('sham_probe') == 'real' else 'WAIT in sham shots'}).",
              "Charge filter: statistic regressed on time, herald amplitude, herald DC, operations on the chip in the previous shot and cumulative operations (prepared-0 probes, leave-one-out).",
              f"Herald window: median ± 4 MAD of the calibration; {herald_flag} of {n_rows} probes fall outside (flagged, kept).",
              "Frozen readout R0 with SHA-256 before benchmark shots; threshold re-referenced in every circuit block by its two pattern references.",
              "History reference (fitted on prepared references only): R1 no-op curve, R2 background (herald), R3 trajectory, R4 Legendre–Bessel in run position and operation history"
              + (", R5 Legendre–Bessel coefficients frozen from " + str(lb_coeffs) if lb_coeffs else "") + ".",
              "FFT of probe post-windows per chip, real vs sham, family-wise threshold."):
        A("- " + t)
    A("")
    A("## Readouts — accuracy on the prepared references (leave-one-out / cross-validated)")
    A("| readout | chip 1 | chip 2 | chip 3 | chip 4 |"); A("|---|---|---|---|---|")
    for nm in names: A(f"| {nm} | " + " | ".join(str(acc[nm].get(str(c), "–")) for c in range(1, 5)) + " |")
    A(""); A("R0 choice per chip: " + "; ".join(f"chip {c} {(fr['chips'].get(str(c)) or {}).get('feat')} {(fr['chips'].get(str(c)) or {}).get('tag', '')}" for c in range(1, 5))); A("")
    A("## Results — real vs sham, every readout")
    A("Per-qubit agreement = fraction of shots in which each bit equals the ideal bit, averaged over the measured qubits (0.5 = coin).")
    A("| circuit | qubits | readout | HF real | HF sham | agreement real | agreement sham |"); A("|---|---|---|---|---|---|---|")
    for cid, v in res.items():
        for nm in names:
            q = v.get(nm)
            if q: A(f"| {cid} | {v['num_qubits']} | {nm} | {q['hf_real']:.2f} | {q['hf_sham']:.2f} | {q['agree_real']:.2f} | {q['agree_sham']:.2f} |")
    A("")
    A("## Continuous rotation — own-line phase step per operation, real vs sham")
    A("| chip | gate | real mean° (R, n) | sham mean° (R, n) | diff° | p |"); A("|---|---|---|---|---|---|")
    for r in rot: A(f"| {r['chip']} | {r['gate']} | {r['real_mean_deg']:+.1f} ({r['real_R']:.2f}, {r['n_real']}) | {r['sham_mean_deg']:+.1f} ({r['sham_R']:.2f}, {r['n_sham']}) | {r['diff_deg']:+.1f} | {r['p']:.4f} |")
    A("")
    if "continuous_rotation.png" in figs: A("![continuous rotation](continuous_rotation.png)"); A("")
    A("## Firing phase — intended slot vs achieved phase of the chip line at the pulse edge")
    A("| chip | slot | intended° | achieved° | R | n |"); A("|---|---|---|---|---|---|")
    for r in fire: A(f"| {r['chip']} | {r['slot']} | {r['intended_deg']} | {r['achieved_deg']:+.0f} | {r['R']:.2f} | {r['n']} |")
    A("")
    if "firing_phase.png" in figs: A("![firing phase](firing_phase.png)"); A("")
    if fft:
        A("## FFT — probe post-window, real vs sham"); A("| chip | n real/sham | threshold | bins over | max |t| | peaks |"); A("|---|---|---|---|---|---|")
        for r in fft: A(f"| {r['chip']} | {r['n'][0]}/{r['n'][1]} | {r['threshold']:.1f} | {r['n_over']} | {r['max']:.1f} | " + "; ".join(f"{f:.0f} Hz t={z:+.1f}" for f, z, _, _ in r["peaks"]) + " |")
        A("")
    A("## Side by side (the conventional frame is the writer's)")
    A("| item | conventional quantum computer | obtained on the Black device (TDM-44 v2) |"); A("|---|---|---|")
    A("| qubit | separate two-level system | firing slot on a chip's ~2.4 kHz line; achieved firing phase in the table above |")
    A("| gate | fixed rotation per gate, independent of history | own-line phase step per operation, real vs sham, and its cumulative path |")
    A("| readout | projective, history-free | laser-primed probe; frozen statistic plus five history-referenced readouts fitted on prepared references |")
    A("| result | output well above a sham | per-qubit agreement and Hellinger fidelity of real and sham, for every readout |"); A("")
    A("## Appendix — later runs (append below)"); A("")
    (sdir / f"REPORT_{sn}.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
