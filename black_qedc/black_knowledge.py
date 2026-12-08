"""Black device — accumulated knowledge, session history, cross-session report sections and Excel export.

Everything learned on the Black device (Nov 4-12, 2026) is kept here in code form so every run uses it and reports
against it:
  KNOWN               device facts the runner relies on (wiring, firmware, oscillator lines, ADC behaviour, policies)
  PRIOR_RESULTS       results of earlier sessions, quoted in every report so a new run is read against them
  record_session()    appends this session's key numbers to ..\\qedc_black\\black_history.json (the device's memory)
  history_section()   markdown table of all recorded sessions (lines, coupling diagonal, rules, phase, real vs sham)
  realsham_section()  combined real-vs-sham test across circuits (Fisher, one-sided) + per-chip edge response by
                      partner line, gate and position in the program (from captures.csv)
  export_xlsx()       one workbook per session with every table, for manual analysis
The full narrative record is BLACK_DEVICE_KNOWLEDGE.md in the repo root.
"""
import csv
import json
import math
import statistics as st
import time
from pathlib import Path

KNOWN = {
    "device": "Black device: ESP32 native GPIO, 4 chips (~15x15 mm) at the corners of a ~12 x 6 cm rectangle; GATE1-4 on GPIO 17/19/26/32, "
              "LASER1-4 on 4/5/14/25, IR1-4 on 16/18/27/33; pickups ch0..ch3 = GPIO35/34/39/36, capacitively coupled, wired directly to "
              "ESP32 ADC1 (no op-amp in any path); chip k's own pickup is ch(k-1)",
    "firmware": "sketch_BK1_r11 (GCAP per-pulse 8 kS/s capture) on top of r10 (SYNC whole-period averaging, true burst timestamps) and r9 "
                "(no driver/adc.h — it boot-loops the core 3.x ADC driver). ESPAVG max 256",
    "oscillators": "each chip has its own ~2.4 kHz relaxation line, present only with device power: chip1 ~2366-2377, chip2 ~2351-2361, "
                   "chip3 ~2386-2400, chip4 ~2453-2463 Hz (order f2 < f1 < f3 < f4); within-run drift 1-2 Hz, day-scale common shift 10-14 Hz",
    "coupling": "every pickup hears all four chips (4x4 coupling matrix); diagonal stable, off-diagonal terms can move 2-4x within an hour "
                "(chip 1's most, Nov 12) and changed after a power cycle (Nov 10)",
    "beats": "beat lines fi-fj (f4-f3 ~63-67 Hz strongest, 200-390 mV on ch2/ch3) and intermodulation; the beats, not white noise, set the "
             "level-read floor (10 ms window keeps 73-185 mV; whole beat periods are best)",
    "adc_order": "ESP32 ADC: in a two-channel GCAP frame the second-read channel shows its own chip line 1.4-1.7x larger than when read "
                 "first (ch0 513 vs 312 mV, ch1 469 vs 289, ch3 274 vs 192; Nov 12). Capture order is fixed (lower pickup first) in every arm",
    "charge": "the chip stores charge; sham arms read stored charge — the charge regression (slope vs pre-window deviation, fitted on WAIT) "
              "is applied; device responsiveness falls during the day (charge accumulation)",
    "power": "runs on battery (wall power couples 60 Hz via the USB ground); --power is logged in every report",
    "policy": "system check before any trial; baseline (pre reads) before any pulse; sham twin per shot in random order; ways not verdicts; "
              "conventional vs device reading side by side; after-effects not required (read at/during the gate)",
}

PRIOR_RESULTS = [
    ("2026-11-10 19:38", "noise", "~2.4 kHz line on every pickup traced to the powered chip side (power-off test)"),
    ("2026-11-10 20:20", "ladder GATE3", "k=8: chip-3 line -0.4 Hz, amplitude x0.993 (d' -1.5); ch2 level sign flip k=1 vs k>=2 (n=6)"),
    ("2026-11-11 11:38", "full run r10", "level floor 1.6 mV after the filter stack; no own-chip gate effect on level, frequency or amplitude"),
    ("2026-11-11 16:57", "gate determination", "weak patterns A-F; C and D vanish under charge regression; F survives all filters but not across runs"),
    ("2026-11-12 13:51", "QED-C v4 (GCAP)", "real vs sham 12/12 vs 6/12 (p 0.007; BV chip1 edge level, HS chip2 DC jump); HS chip1 edge sign "
                                             "flipped vs BV; GATE4 x4 -> chip4 phase -60 deg (-14/pulse) p 0.04; BV chip3 real vs sham phase "
                                             "40 deg p 0.012; chips 1-3 own-line rotation < ~10 deg per 4 pulses; ADC capture-order effect found"),
    ("2026-11-12 19:56", "gate phase GATE4 count (battery, n=12/arm, order fixed)", "single 20 ms pulse -10 deg vs WAIT (p 0.11; QED-C gave -14/pulse); "
                                             "k=2 +1, k=4 -8 deg (not separable) — the QED-C -60 deg for 4 separate pulses did not reappear as a 4-pulse train; k=8 train "
                                             "+41 deg p 0.001 with chip-4 frequency +0.23 Hz (d' +1.4) = phase advance by frequency pull (k=8 pull also seen on chip 3, Nov 10); "
                                             "FFT: no bin over the family-wise threshold in during/post; own-line amplitude ratio 0.96-1.01 with matched capture order "
                                             "(QED-C x0.6-0.7 was the ADC order effect)"),
    ('2026-11-13 15:43', 'QED-C v4 repeat (battery, 12+12 shots, calib 10/arm, all fixes)', "run complete; rules weaker (d' 0.65-1.06); Nov-12 real/sham separation not repeated (BV 4/12 v 6/12, HS chip2 8/12 v 8/12; HS chip1 7/12 v 2/12 p 0.045); X-vs-WAIT phase none (GATE4 -5 deg p 0.59, per pulse -0.3); circuit FFT real vs sham: no bin over threshold; chip-1 edge by partner keeps Nov-12 signs (with GATE3 -14.5 mV, with GATE2 +7.5 mV, not significant); run 15:43-17:36 (later in the day than Nov 12 13:51)")
]


def _nan(x):
    return x is None or (isinstance(x, float) and x != x)


def fisher_one_sided(a, n1, b, n2):
    """P(real hits >= a) under no difference, given a of n1 real and b of n2 sham hits (hypergeometric upper tail)."""
    K, N = a + b, n1 + n2
    tot = math.comb(N, n1)
    return sum(math.comb(K, k) * math.comb(N - K, n1 - k) for k in range(a, min(K, n1) + 1)) / tot


def _circuits(sdir):
    out = []
    for cdir in sorted((Path(sdir) / "circuits").glob("c*")):
        try:
            out.append((cdir.name, json.loads((cdir / "shots.json").read_text()), json.loads((cdir / "program.json").read_text())))
        except Exception:
            pass
    return out


def realsham_rows(sdir):
    """per circuit and measured qubit with pulses: real and sham hits (bit 1 = the calibrated rule says 'driven')."""
    rows = []
    for cid, shots, prog in _circuits(sdir):
        pulsed = {q for o in prog["ops"] if o["op"] == "pulse" for q in o["qubits"]}
        qs = sorted({q for r in shots for q in r["readout"]}, key=int)
        for q in qs:
            if int(q) not in pulsed: continue
            R = [r for r in shots if r["kind"] == "real"]; S = [r for r in shots if r["kind"] == "sham"]
            hr = sum(1 for r in R if r["readout"][q]["bit"] == 1); hs = sum(1 for r in S if r["readout"][q]["bit"] == 1)
            stat = R[0]["readout"][q]["stat"] if R else ""
            vr = [r["readout"][q]["value"] for r in R]; vs = [r["readout"][q]["value"] for r in S]
            rows.append({"circuit": cid, "qubit": int(q), "stat": stat, "real_hits": hr, "n_real": len(R), "sham_hits": hs, "n_sham": len(S),
                         "real_mean": st.mean(vr) if vr else float("nan"), "real_sd": st.pstdev(vr) if len(vr) > 1 else float("nan"),
                         "sham_mean": st.mean(vs) if vs else float("nan"), "sham_sd": st.pstdev(vs) if len(vs) > 1 else float("nan")})
    return rows


def realsham_section(sdir):
    A = []
    rows = realsham_rows(sdir)
    if not rows: return A
    A.append("## Real vs sham across circuits (combined)")
    A.append("For every measured qubit whose chip was pulsed: shots the calibrated rule called 'driven' (bit 1), real vs sham. "
             "'more real' = real hits > sham hits; 'fewer real' = the opposite direction (the statistic separated real from sham with the other sign). "
             "Fisher one-sided p for each row and for all rows of each direction pooled.")
    A.append("| circuit | qubit (chip) | statistic | real driven | sham driven | real mean ± sd | sham mean ± sd | direction | p |")
    A.append("|---|---|---|---|---|---|---|---|---|")
    pool = {"more real": [0, 0, 0, 0], "fewer real": [0, 0, 0, 0]}
    for r in rows:
        d = "more real" if r["real_hits"] > r["sham_hits"] else ("fewer real" if r["real_hits"] < r["sham_hits"] else "equal")
        if d == "more real":
            p = fisher_one_sided(r["real_hits"], r["n_real"], r["sham_hits"], r["n_sham"]); P = pool[d]
            P[0] += r["real_hits"]; P[1] += r["n_real"]; P[2] += r["sham_hits"]; P[3] += r["n_sham"]
        elif d == "fewer real":
            p = fisher_one_sided(r["n_real"] - r["real_hits"], r["n_real"], r["n_sham"] - r["sham_hits"], r["n_sham"]); P = pool[d]
            P[0] += r["n_real"] - r["real_hits"]; P[1] += r["n_real"]; P[2] += r["n_sham"] - r["sham_hits"]; P[3] += r["n_sham"]
        else:
            p = 1.0
        A.append(f"| {r['circuit']} | q{r['qubit']} (chip {r['qubit'] + 1}) | {r['stat']} | {r['real_hits']}/{r['n_real']} | {r['sham_hits']}/{r['n_sham']} | "
                 f"{r['real_mean']:+.2f} ± {r['real_sd']:.2f} | {r['sham_mean']:+.2f} ± {r['sham_sd']:.2f} | {d} | {p:.3f} |")
    for d, P in pool.items():
        if P[1]:
            A.append(f"- Pooled '{d}': {P[0]}/{P[1]} real vs {P[2]}/{P[3]} sham on the {'driven' if d == 'more real' else 'undriven'} side, "
                     f"Fisher one-sided p = {fisher_one_sided(P[0], P[1], P[2], P[3]):.4f}")
    A.append("")
    # edge response by partner line / gate / position — the chip-1 sign-flip question
    f = Path(sdir) / "captures.csv"
    if f.exists():
        R = [r for r in csv.DictReader(f.open()) if r.get("context", "") not in ("calibration", "") and r.get("kind") in ("real", "sham")]
        if R and "partner_line" in R[0]:
            A.append("## Edge response by pulse context (own pickup, 0–50 ms after each pulse minus pre window, mV)")
            A.append("Grouped by the pulsed line, the gate it belongs to, the line paired with it in a two-qubit op, and its position in the op. "
                     "Real and sham (WAIT, identical timing) side by side; this is where a gate-sequence-dependent sign shows up.")
            A.append("| line | gate | partner | position | real mean ± se (n) | sham mean ± se (n) | real − sham |"); A.append("|---|---|---|---|---|---|---|")
            g = {}
            for r in R:
                if str(int(r["line"][-1]) - 1) != r["channel"]: continue
                key = (r["line"], r.get("gate", ""), r.get("partner_line", "") or "—", r.get("pos_in_op", ""))
                g.setdefault(key, {"real": [], "sham": []})[r["kind"]].append(float(r["edge_0_50ms_mV"]))
            for k in sorted(g):
                a, b = g[k]["real"], g[k]["sham"]
                ms = lambda v: (f"{st.mean(v):+.1f} ± {st.pstdev(v) / max(1, len(v)) ** 0.5:.1f} ({len(v)})" if v else "")
                diff = f"{st.mean(a) - st.mean(b):+.1f}" if a and b else ""
                A.append(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {ms(a)} | {ms(b)} | {diff} |")
            A.append("")
    return A


def _hist_path(sdir):
    return Path(sdir).parent / "black_history.json"


def record_session(sdir, session, calib, summary, coupling):
    """append this session's key numbers to the device history (one entry per session; re-recording replaces)."""
    p = _hist_path(sdir)
    try:
        H = json.loads(p.read_text()) if p.exists() else []
    except Exception:
        H = []
    e = {"session": session, "recorded": time.strftime("%Y-%m-%d %H:%M:%S"), "power": summary.get("power"), "gcap": summary.get("gcap"),
         "dry_run": "dryrun" in session,
         "lines_start_Hz": (coupling or {}).get("start", {}).get("own_line_Hz"), "lines_end_Hz": (coupling or {}).get("lines_end_Hz"),
         "coupling_start_mV": (coupling or {}).get("start", {}).get("matrix_mV"), "coupling_end_mV": (coupling or {}).get("end", {}).get("matrix_mV"),
         "rules": {k: {"stat": v.get("stat"), "dprime": v.get("dprime"), "separating": v.get("separating")} for k, v in (calib.get("rules") or {}).items()},
         "phase": [{"arm": r["arm"], "target_chip": r["target_chip"], "diff_deg": r["ph_sum"]["diff_deg"], "p": r["ph_sum"]["p"],
                    "x_pp_deg": r["ph_pp"]["x_mean_deg"]} for r in (calib.get("phase_table") or [])],
         "fft_over": {f"{r['arm']}_ch{r['channel']}_{r['window']}": r["n_bins_over"] for r in (calib.get("fft_table") or [])},
         "realsham": realsham_rows(sdir),
         "benchmarks": {k: v.get("status") for k, v in (summary.get("benchmarks") or {}).items()}}
    H = [h for h in H if h.get("session") != session] + [e]
    p.write_text(json.dumps(H, indent=1, default=float))
    return H


def history_section(sdir, include_dry=False):
    p = _hist_path(sdir)
    if not p.exists(): return []
    H = [h for h in json.loads(p.read_text()) if include_dry or not h.get("dry_run")]
    if not H: return []
    A = ["## Device history (all recorded sessions — black_history.json)"]
    A.append("| session | power | chip lines start (Hz) | coupling diagonal start→end (mV) | rule per chip (d') | own-line phase X−WAIT per chip (p) | real vs sham driven |")
    A.append("|---|---|---|---|---|---|---|")
    for h in H:
        ln = h.get("lines_start_Hz") or {}
        lines = " / ".join(f"{float(ln[k]):.1f}" for k in sorted(ln, key=int)) if ln else "–"
        cs, ce = h.get("coupling_start_mV"), h.get("coupling_end_mV")
        diag = " / ".join(f"{cs[i][i]:.0f}→{ce[i][i]:.0f}" if cs and ce else (f"{cs[i][i]:.0f}" if cs else "–") for i in range(4))
        rules = "; ".join(f"{int(k) + 1}:{v['stat']}({(v['dprime'] or 0):+.1f})" for k, v in sorted((h.get("rules") or {}).items(), key=lambda x: int(x[0])))
        ph = "; ".join(f"{int(r['arm'][1]) + 1}:{r['diff_deg']:+.0f}°({r['p']:.2f})" for r in h.get("phase", []) if int(r["arm"][1]) == r["target_chip"])
        rs = "; ".join(f"{r['circuit'][:8]} q{r['qubit']} {r['real_hits']}/{r['n_real']} v {r['sham_hits']}/{r['n_sham']}" for r in h.get("realsham", []))
        A.append(f"| {h['session']} | {h.get('power')} | {lines} | {diag} | {rules} | {ph or '–'} | {rs or '–'} |")
    A.append("")
    return A


def knowledge_section():
    A = ["## What is already known about this device (carried in black_knowledge.py)"]
    for k, v in KNOWN.items(): A.append(f"- **{k}**: {v}")
    A.append("")
    A.append("Earlier results this run is read against:"); A.append("| when | run | result |"); A.append("|---|---|---|")
    for w, r, t in PRIOR_RESULTS: A.append(f"| {w} | {r} | {t} |")
    A.append("")
    return A


def export_xlsx(sdir, session, calib):
    """Session workbook for manual analysis: Captures, Shots, Calibration trials, Phase, FFT, Real vs sham, Coupling, History."""
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill
    sdir = Path(sdir); wb = Workbook(); first = True
    hdr_font, hdr_fill = Font(name="Arial", bold=True), PatternFill("solid", fgColor="E8EEF7")

    def sheet(name, header, rows, note=None):
        nonlocal first
        ws = wb.active if first else wb.create_sheet(); first = False; ws.title = name[:31]; r0 = 1
        if note: ws.cell(1, 1, note).font = Font(name="Arial", italic=True); r0 = 2
        for j, h in enumerate(header, 1):
            c = ws.cell(r0, j, h); c.font = hdr_font; c.fill = hdr_fill
        for i, row in enumerate(rows, r0 + 1):
            for j, v in enumerate(row, 1):
                if isinstance(v, float) and v != v: v = None
                ws.cell(i, j, v).font = Font(name="Arial")
        ws.freeze_panes = ws.cell(r0 + 1, 1)
        for j in range(1, len(header) + 1): ws.column_dimensions[ws.cell(r0, j).column_letter].width = max(10, min(28, len(str(header[j - 1])) + 2))

    def num(v):
        try: return float(v)
        except Exception: return v
    f = sdir / "captures.csv"
    if f.exists():
        R = list(csv.reader(f.open())); sheet("Captures", R[0], [[num(x) for x in r] for r in R[1:]], "one row per pulse capture and pickup (GCAP); degrees, Hz, mV")
    keys = ["level", "env", "edgesum", "levelcm", "ffres", "cc", "df", "ar", "ph_sum", "ph_pp", "phproj", "phsin", "phpp", "b43_sum", "bproj",
            "dfsum", "arprod", "edgemean", "dcjsum", "n_cap"]
    rows = []
    for cid, shots, _ in _circuits(sdir):
        for r in shots:
            for c, fe in r["features"].items():
                rd = r["readout"].get(c, {})
                rows.append([cid, r["shot"], r["kind"], r["bits"], int(c), rd.get("stat"), rd.get("value"), rd.get("bit")] +
                            [(math.degrees(fe[k]) if k in ("ph_sum", "ph_pp", "b43_sum") and not _nan(fe.get(k)) else fe.get(k)) for k in keys])
    sheet("Shots", ["circuit", "shot", "kind", "bits", "chip index", "rule stat", "rule value", "bit"] + keys, rows, "per shot and chip; ph_sum/ph_pp/b43_sum in degrees")
    trows = []
    for i, t in enumerate(calib.get("trials") or []):
        for c, fe in t["features"].items():
            trows.append([i, t["arm"], int(c)] + [(math.degrees(fe[k]) if k in ("ph_sum", "ph_pp", "b43_sum") and not _nan(fe.get(k)) else fe.get(k)) for k in keys])
    sheet("Calibration trials", ["trial", "arm", "chip index"] + keys, trows)
    prow = []
    for r in calib.get("phase_table") or []:
        for k in ("ph_sum", "ph_pp", "b43_sum"):
            P = r[k]; prow.append([r["label"], k, P["x_mean_deg"], P["x_R"], P["n_x"], P["null_mean_deg"], P["null_R"], P["n_null"], P["diff_deg"], P["p"],
                                   ", ".join(map(str, P["x_values_deg"])), ", ".join(map(str, P["null_values_deg"]))])
    sheet("Phase", ["arm → line", "quantity", "X mean deg", "X R", "n X", "WAIT mean deg", "WAIT R", "n WAIT", "diff deg", "p", "X values", "WAIT values"], prow)
    frow = [[r["arm"], r["channel"], r["window"], r.get("threshold"), r["n_bins_over"], r.get("n_bins_over_4p2"), r["max_abs_z"],
             "; ".join(f"{a:.0f} Hz t={b:+.1f} x{c:.2f}" for a, b, c, _ in r["peaks"])] for r in calib.get("fft_table") or []]
    sheet("FFT calibration", ["arm", "pickup", "window", "threshold |t|", "bins over", "bins over 4.2", "max |t|", "peaks"], frow)
    rs = realsham_rows(sdir)
    sheet("Real vs sham", ["circuit", "qubit", "statistic", "real driven", "n real", "sham driven", "n sham", "real mean", "real sd", "sham mean", "sham sd", "Fisher p (more real)"],
          [[r["circuit"], r["qubit"], r["stat"], r["real_hits"], r["n_real"], r["sham_hits"], r["n_sham"], r["real_mean"], r["real_sd"], r["sham_mean"], r["sham_sd"],
            fisher_one_sided(r["real_hits"], r["n_real"], r["sham_hits"], r["n_sham"])] for r in rs])
    cp = sdir / "coupling.json"
    if cp.exists():
        C = json.loads(cp.read_text()); crow = []
        for tag in ("start", "end"):
            M = C.get(tag, {}).get("matrix_mV")
            if M:
                for i in range(4): crow.append([tag, C[tag].get("t"), f"ch{i}"] + [M[i][j] for j in range(4)])
        sheet("Coupling", ["when", "time", "pickup", "chip 1 mV", "chip 2 mV", "chip 3 mV", "chip 4 mV"], crow)
    hp = _hist_path(sdir)
    if hp.exists():
        H = json.loads(hp.read_text())
        sheet("History", ["session", "power", "lines start", "rules", "phase (own)", "real vs sham"],
              [[h["session"], h.get("power"), json.dumps(h.get("lines_start_Hz")), json.dumps(h.get("rules")),
                json.dumps([p for p in h.get("phase", []) if int(p["arm"][1]) == p["target_chip"]]), json.dumps(h.get("realsham"), default=float)] for h in H])
    out = sdir / f"PolariQon_Black_{session}_tables.xlsx"; wb.save(out)
    return out
