r"""
QED-C application-oriented benchmarks on the PolariQon Black device — v2 protocol.

What v2 applies (from the FR-1 / Black characterisation campaign, Oct 12 – Nov 10 2026):
  system check first; baseline before any pulse; every pulse firmware-timed and sampled through (PRE/DURING/READ);
  charge-compensated level readout with the pre level logged as charge state; envelope (radiation) statistic alongside;
  in-session calibration (null vs X recipe per chip) sets each chip's decision rule and reports d' and cross-talk;
  a sham twin (WAIT in place of every line) for every real shot, in random order; rotation by pulse count with H.H
  cancelled at compile time; optional E1 discharge measurement to set the reset wait from the device's own half-decay.

    python run_qedc_black_v2.py --dry-run                              # pipeline check, no hardware (~3 min)
    python run_qedc_black_v2.py --profile quick                        # BV, DJ, HS at 2-3 qubits, 6+6 shots   (~35 min)
    python run_qedc_black_v2.py --profile standard                     # 7 programs, 2-3 qubits, 8+8 shots, calib 12 (~2.5 h)
    python run_qedc_black_v2.py --profile long                         # 7 programs, 2-3 qubits, 10+10 shots, calib 16 (~3.5 h)
    python run_qedc_black_v2.py --profile full --e1                    # 7 programs, 2-4 qubits, 10+10 shots, E1 (~4.5 h)
    python run_qedc_black_v2.py --profile quick --port COM4 --calib_n 10
    python run_qedc_black_v2.py --profile quick --power battery        # v4: every pulse phase-captured (GCAP, BK-1 r11) + FFT
    python run_qedc_black_v2.py --profile quick --no-gcap              # v3 behaviour (sampled PULSE), for firmware without GCAP

v4 (Nov 12, 2026): every pulse of every shot (real, sham, calibration) is a GCAP capture at 8 kS/s of the pulsed chip's own pickup and
its partner/neighbour pickup across the pulse (pre 80 ms / pulse / post 150 ms). Each capture is fitted with DC + all four chip lines,
harmonics, beats and mains; per chip the shot gets the own-line phase jump (sum, per-pulse), 4-3 beat phase jump, frequency change,
amplitude ratio, 0-50 ms edge level and DC jump, plus pre/during/post amplitude spectra. Calibration fits the phase references (X recipe
circular means, leave-one-out for the X trials), the phase/FFT tables (X vs WAIT, permutation p, per-bin z) and adds the phase-domain
statistics to the rule selection. Every capture is a row in captures.csv; spectra in calibration_spectra.npz and circuits/<id>/spectra.npz.

Session folder ..\qedc_black\<stamp>_v2\ : syscheck.json, calibration.json, e1.json, config_snapshot.json, run.log,
circuits\<id>\ (program, qasm, raw_samples.csv with every firmware sample, shots.json, counts.json), circuit_index.csv,
benchmarks\<name>\ (QED-C metrics JSON + plots), REPORT_<stamp>.md
"""
import argparse
import importlib
import json
import os
import random
import shutil
import statistics as st
import sys
import time
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("MPLBACKEND", "Agg")
warnings.filterwarnings("ignore", message=".*non-interactive.*cannot be shown.*")

from black_qedc import black_driver, black_executor2 as ex, black_calib
from black_qedc.black_capture import Simulator

BENCH = {"deutsch_jozsa": "dj_benchmark", "bernstein_vazirani": "bv_benchmark", "hidden_shift": "hs_benchmark",
         "quantum_fourier_transform": "qft_benchmark", "grovers": "grovers_benchmark",
         "phase_estimation": "pe_benchmark", "amplitude_estimation": "ae_benchmark"}
PROFILES = {
    "quick":    {"benchmarks": ["bernstein_vazirani", "deutsch_jozsa", "hidden_shift"], "min_q": 2, "max_q": 3, "max_circuits": 1, "shots": 6, "calib_n": 6},
    "standard": {"benchmarks": list(BENCH), "min_q": 2, "max_q": 3, "max_circuits": 1, "shots": 8, "calib_n": 12},
    "long":     {"benchmarks": list(BENCH), "min_q": 2, "max_q": 3, "max_circuits": 1, "shots": 10, "calib_n": 16},
    "full":     {"benchmarks": list(BENCH), "min_q": 2, "max_q": 4, "max_circuits": 2, "shots": 10, "calib_n": 10},
}


def make_backend(name, n_qubits):
    from qiskit.providers.fake_provider import GenericBackendV2
    cmap = [[i, j] for i in range(n_qubits) for j in range(n_qubits) if i != j]

    class B(GenericBackendV2):
        @property
        def name(self): return name
        @name.setter
        def name(self, _): pass
    return B(num_qubits=n_qubits, basis_gates=["rz", "sx", "x", "cx", "id"], coupling_map=cmap, seed=1)


def hellinger(p, q):
    keys = set(p) | set(q)
    sp, sq = sum(p.values()) or 1, sum(q.values()) or 1
    return sum((((p.get(k, 0) / sp) ** 0.5 - (q.get(k, 0) / sq) ** 0.5) ** 2) for k in keys) ** 0.5 / 2 ** 0.5


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--profile", choices=PROFILES, default="quick")
    p.add_argument("--config", default=str(HERE / "black_qedc" / "black_config.json"))
    p.add_argument("--port"); p.add_argument("--out", default=str(HERE.parent / "qedc_black"))
    p.add_argument("--benchmarks"); p.add_argument("--min_qubits", type=int); p.add_argument("--max_qubits", type=int)
    p.add_argument("--max_circuits", type=int); p.add_argument("--num_shots", type=int); p.add_argument("--calib_n", type=int)
    p.add_argument("--reset", type=float, help="reset wait s (overrides config and E1)")
    p.add_argument("--e1", action="store_true", help="measure discharge half-decay first and set the reset wait from it")
    p.add_argument("--dry-run", action="store_true"); p.add_argument("--no-laser-confirm", action="store_true")
    p.add_argument("--power", default="unspecified", help="battery | wall (logged in the report)")
    p.add_argument("--no-gcap", action="store_true", help="v3 sampled PULSE instead of GCAP phase capture")
    p.add_argument("--gcap-pre", type=int, default=80); p.add_argument("--gcap-post", type=int, default=150)
    p.add_argument("--phase-deg", type=int, default=-1, help="fire each pulse at this phase of the own-chip oscillation (-1 = unlocked)")
    a = p.parse_args()
    pr = PROFILES[a.profile]
    benchmarks = (a.benchmarks.split(",") if a.benchmarks else pr["benchmarks"])
    min_q, max_q = a.min_qubits or pr["min_q"], a.max_qubits or pr["max_q"]
    max_c, shots, calib_n = a.max_circuits or pr["max_circuits"], a.num_shots or pr["shots"], a.calib_n or pr["calib_n"]

    cfg = json.loads(Path(a.config).read_text())
    if a.port: cfg["serial"]["port"] = a.port
    if a.no_laser_confirm: cfg["syscheck"]["require_laser_flash_confirm"] = False
    if a.reset: cfg["timing"]["reset_wait_s"] = a.reset
    session = time.strftime("%Y%m%d_%H%M%S") + ("_v4" if not a.no_gcap else "_v2") + ("_dryrun" if a.dry_run else "")
    sdir = (Path(a.out) / session).resolve()
    (sdir / "benchmarks").mkdir(parents=True)
    logf = (sdir / "run.log").open("a", encoding="utf-8")

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line); logf.write(line + "\n"); logf.flush()

    log(f"session {session} -> {sdir}  profile={a.profile} benchmarks={benchmarks} q={min_q}-{max_q} circuits={max_c} shots={shots}+{shots} sham calib_n={calib_n} power={a.power}")

    # ---- device, system check first ----
    dev = black_driver.BlackDevice(a.config, log_fn=log, dry_run=a.dry_run); dev.cfg = cfg
    dev.connect()
    try:
        dev.syscheck()
    finally:
        (sdir / "syscheck.json").write_text(json.dumps(dev.syscheck_report, indent=1))
    if not dev.syscheck_report.get("passed"):
        log("system check did not pass; no trials taken"); return 2
    if not a.dry_run and "espavg" in cfg["adc"]:
        dev._send(f"ESPAVG {cfg['adc']['espavg']}"); log(f"ESPAVG {cfg['adc']['espavg']}")
    if not a.dry_run:   # r10 synchronous whole-period readout of the ~2.4 kHz chip-side oscillation (ignored by older firmware)
        try:
            rep = dev._send(f"SYNC ON {cfg['adc'].get('sync_periods', 24)}"); log("readout: " + (" ".join(x for x in rep if "SYNC" in x) or str(rep)))
        except Exception as e:
            log(f"SYNC not supported by this firmware ({e}); plain ESPAVG averaging in use")

    # ---- v4: GCAP probe, session chip lines and 4x4 coupling matrix (start) ----
    from black_qedc import gcap as G
    ex.GCAP_CFG = {"pre_ms": a.gcap_pre, "post_ms": a.gcap_post, "phase_deg": a.phase_deg}; cfg["_gcap_pre"], cfg["_gcap_post"] = a.gcap_pre, a.gcap_post
    coupling = {"power": a.power}
    if not a.no_gcap:
        if a.dry_run:
            ex.GCAP_ON = True; log("GCAP: dry run — synthetic captures (planted +30° phase jump and ×1.25 line amplitude after each GATE pulse on the pulsed chip)")
        else:
            try:
                M, fown = G.coupling_matrix(dev, ex.LINES); ex.LINES.update({k: v for k, v in fown.items() if abs(v - G.NOM[k]) < 60})
                coupling["start"] = {"matrix_mV": M.tolist(), "own_line_Hz": fown, "t": time.strftime("%H:%M:%S")}
                log("chip lines (Hz): " + " ".join(f"chip{k}={v:.1f}" for k, v in sorted(ex.LINES.items())) + "; coupling matrix mV (rows ch0..3, cols chip1..4): "
                    + " | ".join(" ".join(f"{x:.0f}" for x in row) for row in M))
            except Exception as e:
                log(f"coupling matrix not taken: {e}")
            try:
                cap = G.gcap(dev, "WAIT", 20000, 20000, 1, 0, 1, -1, pre_ms=a.gcap_pre, post_ms=a.gcap_post)
                ex.GCAP_ON = True; log(f"GCAP ok (BK-1 r11): {cap['nf']} frames x {cap['nch']} ch, frame {cap['dt_frame'] * 1e6:.1f} us — every pulse will be phase-captured")
            except Exception as e:
                log(f"GCAP not available ({e}); continuing with v3 sampled pulses (flash sketch_BK1_r11 for the phase/FFT readout)")
    else:
        log("GCAP disabled by --no-gcap; v3 sampled pulses")

    lines_to_chip = {f"GATE{k + 1}": k for k in range(4)}; lines_to_chip.update({f"LASER{k + 1}": k for k in range(4)})
    sim = Simulator(lines_to_chip) if a.dry_run else None
    ex.DEVICE, ex.CFG, ex.SESSION_DIR, ex.SHOTS_OVERRIDE, ex.SIM = dev, cfg, sdir, shots, sim

    # ---- E1 discharge (optional) ----
    if a.e1 and not a.reset:
        e1 = black_calib.run_e1(dev, cfg, sim, log, seconds=cfg["calibration"].get("e1_seconds", 60))
        cfg["timing"]["reset_wait_s"] = e1["reset_wait_s"]
        (sdir / "e1.json").write_text(json.dumps({k: v for k, v in e1.items() if k != "stream"} | {"stream": e1["stream"][:2000]}, indent=1))

    # ---- calibration ----
    calib = black_calib.run_calibration(dev, cfg, sim, log, n=calib_n)
    (sdir / "calibration.json").write_text(json.dumps(calib, indent=1))
    ex.CALIB = calib
    (sdir / "config_snapshot.json").write_text(json.dumps(cfg, indent=1))

    # ---- benchmarks ----
    backend_id = cfg["output"]["backend_id"]
    os.environ["QEDCBMS_DATA_SUFFIX"] = "_" + session
    backend = make_backend(backend_id, 4)
    summary = {"session": session, "profile": a.profile, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "dry_run": a.dry_run,
               "args": {"benchmarks": benchmarks, "min_q": min_q, "max_q": max_q, "max_circuits": max_c, "shots": shots, "calib_n": calib_n},
               "benchmarks": {}}
    t0 = time.time()
    try:
        for name in benchmarks:
            bdir = HERE / "qedcbench" / name
            log(f"===== {name} ====="); os.chdir(bdir); tb = time.time(); status, err = "completed", ""
            n_before = len(list((sdir / "circuits").glob("c*"))) if (sdir / "circuits").exists() else 0
            try:
                mod = importlib.import_module(f"qedcbench.{name}.{BENCH[name]}")
                mod.run(min_qubits=min_q, max_qubits=max_q, skip_qubits=1, max_circuits=max_c, num_shots=shots,
                        backend_id=backend_id, provider_backend=backend, exec_options={"executor": ex.run}, api="qiskit")
            except Exception as e:
                status, err = "error", repr(e); log(f"  {name}: {err}")
            out = sdir / "benchmarks" / name; out.mkdir(parents=True, exist_ok=True)
            img = bdir / "__images" / f"{backend_id}_{session}"
            if img.exists(): shutil.copytree(img, out / "plots", dirs_exist_ok=True)
            data = bdir / "__data" / f"DATA-{backend_id}_{session}.json"
            if data.exists(): shutil.copy(data, out / data.name)
            cids = sorted(p.name for p in (sdir / "circuits").glob("c*"))[n_before:] if (sdir / "circuits").exists() else []
            summary["benchmarks"][name] = {"status": status, "error": err, "seconds": round(time.time() - tb, 1), "circuits": cids,
                                           "plots": sorted(p.name for p in (out / "plots").glob("*.jpg")) if (out / "plots").exists() else [],
                                           "metrics_file": data.name if data.exists() else None}
    finally:
        os.chdir(HERE)
        if ex.GCAP_ON and not a.dry_run:
            try:
                M, fown = G.coupling_matrix(dev, ex.LINES); coupling["end"] = {"matrix_mV": M.tolist(), "own_line_Hz": fown, "t": time.strftime("%H:%M:%S")}
                log("coupling matrix at end, mV: " + " | ".join(" ".join(f"{x:.0f}" for x in row) for row in M))
            except Exception as e:
                log(f"end coupling matrix not taken: {e}")
        coupling["lines_end_Hz"] = dict(ex.LINES); coupling["gcap"] = bool(ex.GCAP_ON); coupling["gcap_failures"] = ex.GCAP_FAIL["n"]
        (sdir / "coupling.json").write_text(json.dumps(coupling, indent=1))
        dev.close()
        summary["finished"] = time.strftime("%Y-%m-%d %H:%M:%S"); summary["total_seconds"] = round(time.time() - t0, 1)
        (sdir / "session_summary.json").write_text(json.dumps(summary, indent=1))
        summary["power"] = a.power; summary["gcap"] = bool(ex.GCAP_ON)
        try:
            figs = make_figures(sdir, calib)
        except Exception as e:
            figs = []; log(f"figures not made: {e}")
        from black_qedc import black_knowledge as BK
        try:
            BK.record_session(sdir, session, calib, summary, coupling)
        except Exception as e:
            log(f"history not recorded: {e}")
        write_report(sdir, session, cfg, dev.syscheck_report, calib, summary, coupling, figs)
        try:
            log(f"workbook: {BK.export_xlsx(sdir, session, calib)}")
        except Exception as e:
            log(f"workbook not written: {e}")
        log(f"done in {summary['total_seconds']} s; report: {sdir / ('REPORT_' + session + '.md')}")
    return 0


def make_figures(sdir, calib):
    """fft_calibration.png: mean amplitude spectrum per chip's own pickup, X vs WAIT, during and post windows, |z| > 4.2 bins marked;
    phase_calibration.png: own-line phase-sum per trial, X vs WAIT, per chip (and the neighbour line)."""
    import numpy as np, matplotlib
    matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from black_qedc import gcap as G
    out = []
    f = sdir / "calibration_spectra.npz"
    if f.exists():
        d = np.load(f); SP, arms = d["spectra"], d["arms"]; fr = d["freqs"]; isnull = np.array([a.startswith("WAIT") for a in arms])
        fig, ax = plt.subplots(4, 2, figsize=(13, 12), sharex=True)
        for c in range(4):
            for w, wn in ((1, "during"), (2, "post")):
                A = SP[arms == f"X{c}", c, w, :]; B = SP[isnull, c, w, :]; B = B[~np.isnan(B).any(1)]
                if not len(A) or not len(B): continue
                axx = ax[c, w - 1]; axx.semilogy(fr, np.nanmean(B, 0), color="#7a7a7a", lw=0.8, label="WAIT (null)"); axx.semilogy(fr, np.nanmean(A, 0), color="#1f5fbf", lw=0.8, label=f"X{c} (GATE{c + 1})")
                z, pk, thr = G.fft_z(A, B)
                for fp, zz, r, _ in pk[:12]: axx.axvline(fp, color="#c0392b" if zz > 0 else "#e08e0b", lw=0.6, alpha=0.7)
                axx.set_title(f"chip {c + 1} own pickup ch{c} — {wn} window — {len(pk)} bin group(s) over family-wise |t|>{thr:.1f}", fontsize=9); axx.set_ylabel("mV")
                if c == 0 and w == 1: axx.legend(fontsize=8)
        for axx in ax[-1]: axx.set_xlabel("Hz (8 kS/s frame rate)")
        fig.tight_layout(); fig.savefig(sdir / "fft_calibration.png", dpi=110); plt.close(fig); out.append("fft_calibration.png")
    rows = calib.get("phase_table") or []
    if rows:
        fig, ax = plt.subplots(1, len(rows), figsize=(2.1 * len(rows), 4), sharey=True); ax = np.atleast_1d(ax)
        for k, r in enumerate(rows):
            x = r["ph_sum"]["x_values_deg"]; n = r["ph_sum"]["null_values_deg"]
            ax[k].scatter(np.full(len(n), 0) + np.random.default_rng(k).uniform(-0.15, 0.15, len(n)), n, s=12, color="#7a7a7a")
            ax[k].scatter(np.full(len(x), 1) + np.random.default_rng(k + 9).uniform(-0.15, 0.15, len(x)), x, s=12, color="#1f5fbf")
            ax[k].set_xticks([0, 1]); ax[k].set_xticklabels(["WAIT", r["arm"]]); ax[k].set_ylim(-180, 180)
            ax[k].set_title(f"{r['arm']}→chip{r['target_chip'] + 1}\np={r['ph_sum']['p']:.3f}", fontsize=8)
        ax[0].set_ylabel("own-line phase jump, summed over the recipe's pulses (deg)")
        fig.tight_layout(); fig.savefig(sdir / "phase_calibration.png", dpi=110); plt.close(fig); out.append("phase_calibration.png")
    return out


def write_report(sdir, session, cfg, syscheck, calib, summary, coupling=None, figs=()):
    tm = cfg["timing"]; L = []
    A = L.append
    A(f"# PolariQon Black device — QED-C Application-Oriented Benchmark Run {session} (protocol v2 + Nov-11 filter stack" + (" + v4 GCAP phase/FFT readout)" if summary.get("gcap") else ")")); A("")
    ok = [b for b, v in summary["benchmarks"].items() if v["status"] == "completed"]
    A("## Headline — run executed as designed")
    A(f"System check at {syscheck['timestamp']}: all {len(syscheck['steps'])} steps passed before any trial. "
      f"Calibration block: {calib['n_per_arm']} trials per arm ({'two WAIT null arms covering ch0+ch1 and ch2+ch3' if summary.get('gcap') else 'WAIT null'} and X recipe on each chip), interleaved and shuffled, set each chip's decision rule. "
      f"Every shot took {tm['pre_reads']} firmware-timed pre reads before any pulse; "
      + ("every pulse was a firmware-timed GCAP capture at 8 kS/s across the pulse; " if summary.get("gcap") else
         f"every pulse was firmware-timed and sampled through ({tm['edge_pre_reads']} PRE / DURING / {tm['edge_post_reads']} READ); ")
      + "every real shot had a sham twin with WAIT in place of every line, in random order. "
      + f"{len(ok)} of {len(summary['benchmarks'])} programs completed ({', '.join(ok) or 'none'}); all firmware samples, per-shot features, real and sham counts, "
      f"and QED-C's metrics and plots are saved in the session folder. "
      + (f"Every pulse (real, sham and calibration) was phase-captured with GCAP and Fourier-analysed; {(coupling or {}).get('gcap_failures', 0)} capture(s) fell back to the sampled pulse. " if summary.get("gcap") else "GCAP phase capture was not in use (v3 sampled pulses). ")
      + f"Power: {summary.get('power', 'unspecified')}."); A("")
    A("## Procedure")
    A(f"- Device: Black (ESP32 native GPIO, 4 chips, four pickups wired directly to ESP32 ADC1 GPIO35/34/39/36 in true volts, firmware sketch_BK1_r11 (GCAP) / r10 with SYNC whole-period averaging of the ~2.4 kHz chip-side oscillation, ESPAVG {cfg['adc'].get('espavg')} fallback), port {cfg['serial']['port']}" + (" — DRY RUN" if summary["dry_run"] else ""))
    A(f"- Profile {summary['profile']}: {', '.join(summary['args']['benchmarks'])}; {summary['args']['min_q']}–{summary['args']['max_q']} qubits, {summary['args']['max_circuits']} circuit(s) per width, {summary['args']['shots']} real + {summary['args']['shots']} sham shots per circuit")
    if summary.get("gcap"):
        A(f"- Shot: reset {tm['reset_wait_s']} s → oscillation capture on four pickups → {tm['pre_reads']} SYNC pre reads → pulses (each a GCAP capture; edge-to-edge spacing max({tm['inter_pulse_gap_s']} s, capture + analysis)) → {tm['final_reads']} SYNC final reads → oscillation capture")
    else:
        A(f"- Shot: reset {tm['reset_wait_s']} s → {tm['pre_reads']} pre reads → pulses (each: {tm['edge_pre_reads']} PRE, DURING, {tm['edge_post_reads']} READ; {tm['inter_pulse_gap_s']} s pacing) → {tm['final_reads']} final reads")
    A(f"- Compilation: transpile to {{rz, sx, x, cx}} at optimisation level 3 (H·H cancels); recipes x = {cfg['gate_map']['single']['x']}, sx = {cfg['gate_map']['single']['sx']}, cx = {cfg['gate_map']['two_qubit']['cx']}; rz surviving transpilation is dropped and counted as a frame rotation")
    A("- Readout per chip: level = mean(final window) − mean(shot pre window) [pre level logged as charge state]; env = sd(final)/sd(pre); edgesum = sum of this chip's own edge responses (0–300 ms after each of its edges minus the 4 PRE reads); antenna statistics levelcm, envcm, share, bandlo, bandhi; ff_amp / nf_level from the stored Nov-10 antenna table; and the Nov-11 filter stack: ffres = level with this session's far-field pattern removed, cc = ffres with the stored-charge regression removed, df = oscillation frequency after − before the shot on this chip's pickup (Hz), ar = oscillation amplitude ratio after/before. Decision statistic, threshold and sign per chip from the calibration block (largest |d'| over all fifteen)")
    fs_ = calib.get("farfield_session"); ch_ = calib.get("charge_regression"); ws_ = calib.get("wait_scatter_mV")
    if fs_:
        A(f"- Filter stack fitted in-session: far-field pattern g = {[round(x, 2) for x in fs_['g']]} (explains {fs_['explained']:.0%} of the X-response variance), null sd {[round(x * 1000) for x in fs_['null_sd_V']]} mV; charge slopes b = {[round(x, 2) for x in ch_['b']]}; WAIT scatter per chip (mV) raw {[round(x, 1) for x in ws_['raw']]} → far-field removed {[round(x, 1) for x in ws_['ffres']]} → + charge {[round(x, 1) for x in ws_['cc']]}")
    if summary.get("gcap"):
        A(f"- v4 phase readout: every pulse is a GCAP capture (8 kS/s, pre {cfg.get('_gcap_pre', 80)} ms / pulse / post {cfg.get('_gcap_post', 150)} ms) of the pulsed chip's own pickup and its partner (two-qubit op) or neighbour pickup; each capture window fitted with DC + all chip lines, harmonics, beats and mains (own frequency searched 0.25 Hz then 0.02 Hz); "
          "phase jump = phase after the pulse − phase predicted by free running from before it. Per chip and shot: phproj/phsin = cos/sin(own-line phase sum − X reference), phpp = cos(per-pulse mean − per-pulse reference), bproj (4-3 beat), dfsum, arprod, edgemean (0–50 ms, mV), dcjsum (mV). "
          "References are the calibration X circular means (leave-one-out for the X trials themselves). Every capture is a row in captures.csv; spectra in calibration_spectra.npz and circuits/<id>/spectra.npz")
        if calib.get("lines_Hz"): A("- Session chip lines after calibration (Hz): " + ", ".join(f"chip{k} {v:.1f}" for k, v in sorted(calib["lines_Hz"].items())))
    A("")
    if coupling and (coupling.get("start") or coupling.get("end")):
        A("## Coupling matrix (amplitude of each chip line on each pickup, mV) — start and end")
        A("| pickup | " + " | ".join(f"chip{k} start / end" for k in range(1, 5)) + " |"); A("|---|---|---|---|---|")
        for r in range(4):
            cs = []
            for k in range(4):
                a_ = coupling.get("start", {}).get("matrix_mV"); b_ = coupling.get("end", {}).get("matrix_mV")
                cs.append(f"{a_[r][k]:.0f}" if a_ else "–"); cs[-1] += " / " + (f"{b_[r][k]:.0f}" if b_ else "–")
            A(f"| ch{r} | " + " | ".join(cs) + " |")
        A("")
    A("## System check"); A("| step | result | detail |"); A("|---|---|---|")
    for s in syscheck["steps"]: A(f"| {s['step']} | {'PASS' if s['ok'] else 'FAIL'} | {str(s['detail'])[:160]} |")
    A("")
    A("## Calibration — decision rules"); A("| chip | statistic | null mean ± sd | X mean ± sd | d' | rule | separating |"); A("|---|---|---|---|---|---|---|")
    for row in calib["table"]:
        r = calib["rules"][str(row["chip"])]; used = r["stat"] == row["stat"]
        A(f"| {row['chip']} | {row['stat']}{' (used)' if used else ''} | {row['null_mean']:+.4f} ± {row['null_sd']:.4f} | {row['x_mean']:+.4f} ± {row['x_sd']:.4f} | {row['dprime']:+.2f} | "
          + (f"{row['stat']} {'≥' if r['sign'] > 0 else '≤'} {r['threshold']:+.4f}" if used else "") + f" | {'yes' if (used and r['separating']) else ('no' if used else '')} |")
    A(""); A("Cross-talk (level response of each chip to each X recipe, V, minus null):"); A("| X on | ch0 | ch1 | ch2 | ch3 |"); A("|---|---|---|---|---|")
    for k, v in calib["crosstalk_level_V"].items(): A(f"| {k} | " + " | ".join(f"{v[str(c)]:+.4f}" for c in range(4)) + " |")
    A("")
    if calib.get("phase_table"):
        A("## Phase readout — calibration X recipe vs WAIT (GCAP)")
        A("Own-line phase jump summed over the recipe's pulses; circular mean, resultant length R (1 = every trial the same phase, ~0 = random), permutation p on the difference of mean resultant vectors. d' for frequency change, amplitude ratio, edge level and DC jump. All values per trial are in calibration.json → phase_table.")
        A("| arm → line | X mean° (R, n) | WAIT mean° (R, n) | diff° | p | per-pulse X mean° (R) | 4-3 beat diff° (p) | d' df | d' ar | d' edge | d' dc |"); A("|---|---|---|---|---|---|---|---|---|---|---|")
        for r in calib["phase_table"]:
            P, Q, B = r["ph_sum"], r["ph_pp"], r["b43_sum"]
            A(f"| {r['label']} | {P['x_mean_deg']:+.1f} ({P['x_R']:.2f}, {P['n_x']}) | {P['null_mean_deg']:+.1f} ({P['null_R']:.2f}, {P['n_null']}) | {P['diff_deg']:+.1f} | {P['p']:.4f} | "
              f"{Q['x_mean_deg']:+.1f} ({Q['x_R']:.2f}) | {B['diff_deg']:+.1f} ({B['p']:.3f}) | {r['dfsum_dprime']:+.2f} | {r['arprod_dprime']:+.2f} | {r['edgemean_dprime']:+.2f} | {r['dcjsum_dprime']:+.2f} |")
        A("")
        if "phase_calibration.png" in figs: A("![phase per trial](phase_calibration.png)"); A("")
    if calib.get("fft_table"):
        A("## FFT — calibration X recipe vs WAIT, per bin (GCAP captures, 8 kS/s, 4096-point Hann, 1.95 Hz bins)")
        A("t = Welch t of mean log amplitude per bin. With a handful of trials t has heavy tails, so each comparison's threshold is family-wise: the 95th percentile of the largest |t| over all 2049 bins when the X/WAIT labels are shuffled (300 shuffles), never below 4.2. Bins over it are listed (adjacent bins merged; ratio = X/WAIT amplitude); the count over a plain 4.2 is given too, for manual follow-up of weaker features.")
        A("| arm | pickup | window | threshold | bins over threshold | bins over 4.2 | max |t| | peaks over threshold (Hz, t, ratio) |"); A("|---|---|---|---|---|---|---|---|")
        for r in calib["fft_table"]:
            A(f"| {r['arm']} | ch{r['channel']} | {r['window']} | {r['threshold']:.1f} | {r['n_bins_over']} | {r['n_bins_over_4p2']} | {r['max_abs_z']:.1f} | " + ("; ".join(f"{f:.0f} Hz t={z:+.1f} ×{q:.2f}" for f, z, q, _ in r["peaks"][:5]) or "none") + " |")
        A("")
        if "fft_calibration.png" in figs: A("![FFT X vs WAIT](fft_calibration.png)"); A("")
    A("## Results by benchmark — real vs sham")
    idx = sdir / "circuit_index.csv"
    rows = []
    if idx.exists():
        import csv
        rows = list(csv.DictReader(idx.open()))
    for name, v in summary["benchmarks"].items():
        A(f"### {name} — {v['status']} ({v['seconds']} s)")
        if v["error"]: A(f"- error: `{v['error']}`")
        if v["metrics_file"]:
            try:
                d = json.loads((sdir / "benchmarks" / name / v["metrics_file"]).read_text()); gm = list(d.values())[0]["group_metrics"]
                A("| qubits | QED-C avg fidelity (normalized) | QED-C Hellinger fidelity | transpiled depth | 2-qubit gates |"); A("|---|---|---|---|---|")
                for i, g in enumerate(gm.get("groups", [])):
                    pk = lambda key: (gm.get(key, [""] * 99)[i] if i < len(gm.get(key, [])) else "")
                    A(f"| {g} | {pk('avg_fidelities')} | {pk('avg_hf_fidelities')} | {pk('avg_tr_depths')} | {pk('avg_tr_n2qs')} |")
            except Exception as e:
                A(f"- metrics parse: {e}")
        A(""); A("| circuit | qubits | pulses/shot | ideal | real counts | sham counts | HF(real,ideal) | HF(sham,ideal) | HD(real,sham) |"); A("|---|---|---|---|---|---|---|---|---|")
        for r in rows:
            cid = r["circuit"]
            if cid in (summary["benchmarks"][name].get("circuits") or [cid]):
                cr, cs, ci = json.loads(r["counts_real"]), json.loads(r["counts_sham"]), json.loads(r["ideal"])
                hf = lambda a, b: (1 - hellinger(a, b) ** 2) if "error" not in b else float("nan")
                A(f"| {cid} | {r['num_qubits']} | {r['n_pulses_per_shot']} | {ci} | {cr} | {cs} | {hf(cr, ci):.2f} | {hf(cs, ci):.2f} | {hellinger(cr, cs):.2f} |")
        for r in rows:
            cid = r["circuit"]
            if cid not in (summary["benchmarks"][name].get("circuits") or []): continue
            try: cj = json.loads((sdir / "circuits" / cid / "counts.json").read_text())
            except Exception: continue
            ps, fs_ = cj.get("phase_real_vs_sham") or {}, cj.get("fft_real_vs_sham") or {}
            if ps:
                A(f"Phase, {cid} — own-line phase sum per shot, real vs sham:"); A("| chip | real mean° (R) | sham mean° (R) | n real/sham | diff° | p | d' dfsum | d' edge |"); A("|---|---|---|---|---|---|---|---|")
                for c, q in sorted(ps.items()):
                    A(f"| {int(c) + 1} | {q['real_mean_deg']:+.1f} ({q['real_R']:.2f}) | {q['sham_mean_deg']:+.1f} ({q['sham_R']:.2f}) | {q['n'][0]}/{q['n'][1]} | {q['diff_deg']:+.1f} | {q['p']:.4f} | {q['dfsum_dprime']:+.2f} | {q['edgemean_dprime']:+.2f} |")
            if fs_:
                A(f"FFT, {cid} — real vs sham per bin (family-wise threshold as in the calibration FFT section):"); A("| pickup/window | threshold | bins over | bins over 4.2 | max |t| | peaks over threshold |"); A("|---|---|---|---|---|---|")
                for k, q in fs_.items():
                    A(f"| {k} | {q['threshold']:.1f} | {q['n_bins_over']} | {q['n_bins_over_4p2']} | {q['max_abs_z']:.1f} | " + ("; ".join(f"{f:.0f} Hz t={z:+.1f} ×{rr:.2f}" for f, z, rr, _ in q["peaks"][:4]) or "none") + " |")
            A("")
        for png in v["plots"]: A(f"![{png}](benchmarks/{name}/plots/{png})")
        A("")
    from black_qedc import black_knowledge as BK
    for fn in (lambda: BK.realsham_section(sdir), lambda: BK.history_section(sdir, include_dry="dryrun" in session)):
        try:
            for line in fn(): A(line)
        except Exception as e:
            A(f"(section not built: {e})"); A("")
    # edge fingerprints across the session
    A("## Edge-locked fingerprints (all driven pulses in the session; mean response 0–300 ms after the edge minus its 4 PRE reads, mV ± SE, n)")
    fp = {}
    for cdir in (sdir / "circuits").glob("c*"):
        try:
            for rec in json.loads((cdir / "shots.json").read_text()):
                for c, edges in rec["edges"].items():
                    for e in edges:
                        key = (e["line"] if e["driven"] else "WAIT(sham)")
                        fp.setdefault(key, {}).setdefault(int(c), []).append(e["resp"] * 1000)
        except Exception:
            pass
    A("| pulse line | ch0 | ch1 | ch2 | ch3 |"); A("|---|---|---|---|---|")
    for key in sorted(fp):
        cells = []
        for c in range(4):
            v = fp[key].get(c, [])
            cells.append(f"{st.mean(v):+.2f} ± {st.pstdev(v) / max(1, len(v)) ** 0.5:.2f} (n={len(v)})" if v else "")
        A(f"| {key} | " + " | ".join(cells) + " |")
    A("")
    A("## Side by side: conventional QED-C reading vs what was obtained"); A("| item | conventional framework | obtained on the Black device |"); A("|---|---|---|")
    A("| qubit | isolated two-level system, projective Z readout | one chip per qubit; the four pickups are an antenna array reading the device's emission; Z is the chip's calibrated statistic (level, envelope, common-mode-removed level/envelope, power share, band ratio) of the final window against the shot's own pre window |")
    A("| gate action | unitary rotation of an isolated qubit | a change in the emission read by the array — intensity (level/env), spectrum (band ratios), direction (share) — on the pulsed chip's pickup and, by cross-talk, the others |")
    A("| gates | calibrated unitaries | pulse-count recipes on the chip's GATE line; cx = both chips' gates back to back; H·H cancelled at compile time; surviving rz dropped (counted) |")
    A("| shot | independent μs repetition | reset + oscillation capture on four pickups + pre + sampled program + final + oscillation capture, with a sham twin of identical timing |")
    A("| readout noise | shot noise of a projective measurement | the ~2.4 kHz chip-side oscillation (one frequency per chip, present only with device power) dominates every pickup; its cycle-to-cycle variation sets the level floor after whole-period averaging; its frequency is stable to 10⁻⁴ and is read as a statistic in its own right (df) |")
    A("| fidelity | Hellinger fidelity vs ideal, as a device score | HF(real, ideal) is QED-C's number; HF(sham, ideal) is what the identical sampling gives with no line driven, and HD(real, sham) is the distance between the two — together they say how much of the real result the pulses, rather than the pickups, produced |")
    A("| phase | the qubit's state is a point on the Bloch sphere; a gate rotates it by a fixed angle | each chip's ~2.4 kHz line has a phase; a pulse's effect is read as the jump of that phase (own line, neighbour line, 4-3 beat) against free running, with the WAIT sham as the null; a fixed, repeatable jump per pulse (R near 1, p small) would be a rotation-like reading |")
    A("| spectrum | not part of the framework | pre / during / post amplitude spectra of every capture; per-bin z of X vs WAIT and real vs sham shows any line, harmonic, beat or new component the pulses change |")
    A(""); A("_The left column is the framework's (and the writer's) frame; the right column states what was obtained. The reader draws the comparison._"); A("")
    for line in BK.knowledge_section(): A(line)
    A("## Appendix — later runs (append below)"); A("")
    (sdir / f"REPORT_{session}.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
