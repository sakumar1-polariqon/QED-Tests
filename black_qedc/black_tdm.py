"""
TDM-44 for the PolariQon Black device: 4 chips x 11 phase slots = 44 logical qubits (firmware BK-1 r11, GCAP).

Slot definition (no new firmware needed)
  Each chip has its own ~2.4 kHz line. r11's GCAP can fire the first pulse of a capture at a chosen phase of the line seen on
  capture channel A (it waits for the next oscillation spike on chA, then phase/360 of the period measured in the pre window).
  Slot s of chip c = firing phase  offset_c + s * 360/11  (0, 33, 65, 98, 131, 164, 196, 229, 262, 295, 327 deg).
  Channel A of every capture on chip c is chip c's own pickup (ch c-1), so the phase reference is always that chip's line.

Qubit map (--map)
  slot-major (default): q -> chip q%4 + 1, slot q//4   (q0..q3 = chips 1-4 at slot 0, as in the 4-qubit runner)
  chip-major          : q -> chip q//11 + 1, slot q%11 (q0..q10 all on chip 1)

Gates (recipes from black_config.json gate_map, pulse counts unchanged)
  x = 4 x 20 ms GATE pulses, sx = 2, rx by count_per_pi; rz/z/s/t frame rotations (dropped, counted).
  A k-pulse gate is ONE GCAP capture with k pulses whose start-to-start spacing is a whole number of line periods
  (>= pulse_spacing_ms), so every pulse of the gate starts at the qubit's slot phase.
  cx = the 'together' recipe: control pulse, target pulse, control pulse, target pulse (each a capture at its own slot).
  measure = one readout capture on the qubit's chip at its slot with no line driven (WAIT, 1 ms).

Readout per qubit (c, s)
  From the captures of that qubit only (its gate captures and its readout capture): ph = wrapped sum of chip c's own-line phase
  jumps, dfsum (Hz), logar (sum of log amplitude ratios), edgemean (mV, 0-50 ms after the last pulse), dcsum (mV).
  phdir = cos(ph - theta_s), theta_s = direction of (mean X - mean WAIT) on the unit circle at that slot (calibration).
  Per chip the calibration picks the statistic with the largest pooled |d'| over its 11 slots; threshold per slot = midpoint
  of the slot's X and WAIT means; sign from the pooled d'.

Sham twin of every shot: identical captures, identical phase-locked timing, WAIT in place of every line.
"""
import csv
import json
import math
import random
import time

import numpy as np

from . import gcap as G

N_CHIPS, N_SLOTS = 4, 11
N_Q = N_CHIPS * N_SLOTS
NAN = float("nan")

DEV = None
CFG = None
SESSION_DIR = None
SHOTS = None
PLAN = False          # --plan: compile and count captures only, no device
LOG = print
LINES = dict(G.NOM)
OPT = {"map": "slot-major", "pre_ms": 80, "post_ms": 120, "pulse_spacing_ms": 40, "read_us": 1000, "between_s": 0.0,
       "phase_offset": {1: 0, 2: 0, 3: 0, 4: 0}, "reset_s": 8.0}
CALIB = None          # {"rules": {q: {...}}, "chip": {...}, "trials": [...]}
STAT = {"n": 0, "t": 0.0, "fail": 0, "locked": 0}
CONTEXT = {"tag": "", "shot": -1, "kind": ""}
PLAN_LOG = []
_CAP_FIELDS = None
_counter = 0
RNG = random.Random(11)
CANDIDATES = ("phdir", "dfsum", "logar", "edgemean", "dcsum")


# ------------------------------------------------------------------ map
def q_to_cs(q):
    if OPT["map"] == "chip-major":
        return q // N_SLOTS + 1, q % N_SLOTS
    return q % N_CHIPS + 1, q // N_CHIPS


def cs_to_q(c, s):
    if OPT["map"] == "chip-major":
        return (c - 1) * N_SLOTS + s
    return s * N_CHIPS + (c - 1)


def slot_phase(c, s):
    return int(round(OPT["phase_offset"].get(c, 0) + s * 360.0 / N_SLOTS)) % 360


def slot_table():
    return [{"q": q, "chip": q_to_cs(q)[0], "slot": q_to_cs(q)[1], "phase_deg": slot_phase(*q_to_cs(q))} for q in range(N_Q)]


# ------------------------------------------------------------------ one capture
def _rows(rows):
    global _CAP_FIELDS
    if not rows or SESSION_DIR is None: return
    f = SESSION_DIR / "captures.csv"; new = not f.exists()
    if _CAP_FIELDS is None: _CAP_FIELDS = list(rows[0].keys())
    with f.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=_CAP_FIELDS, extrasaction="ignore")
        if new: w.writeheader()
        for r in rows: w.writerow(r)


def capture(line, chip, slot, k=1, w_us=20000, role="gate", q=None, gate=""):
    """one phase-locked GCAP capture on chip's own pickup (chA) + partner pickup (chB). Returns chip's own-line result or None."""
    k = int(max(1, min(16, k))); w_us = int(w_us)
    if k > 1:
        P = 1e6 / LINES[chip]; spacing = math.ceil(max(OPT["pulse_spacing_ms"] * 1000, w_us + 1000) / P) * P; gap = int(round(spacing - w_us))
    else:
        gap = 20000
    chA = chip - 1; chB = chA ^ 1; ph = slot_phase(chip, slot); t0 = time.time()
    try:
        if DEV.dry_run:
            cap = G.synth_capture(line, w_us * k + gap * (k - 1), chA, chB, OPT["pre_ms"], OPT["post_ms"], LINES)
        else:
            cap = G.gcap(DEV, line, w_us, gap, k, chA, chB, ph, pre_ms=OPT["pre_ms"], post_ms=OPT["post_ms"])
        res = G.analyse_capture(cap, LINES)
    except Exception as e:
        STAT["fail"] += 1
        if STAT["fail"] <= 5: LOG(f"    GCAP failed ({e}); this capture is recorded as missing")
        return None
    if res is None or chA not in res["ch"]:
        STAT["fail"] += 1; return None
    r = res["ch"][chA]; L = r["lines"][chip]
    if abs(r["f_pre"] - LINES[chip]) < 3: LINES[chip] = 0.8 * LINES[chip] + 0.2 * r["f_pre"]
    STAT["n"] += 1; STAT["t"] += time.time() - t0; STAT["locked"] += int(bool(res["locked"]))
    _rows(G.capture_row(cap, res, context=CONTEXT["tag"], shot=CONTEXT["shot"], kind=CONTEXT["kind"], role=role, q=q, chip=chip, slot=slot,
                        phase_deg=ph, line=line, driven=int(line != "WAIT"), k=k, w_us=w_us, gap_us=gap, gate=gate, t_wall=time.strftime("%H:%M:%S")))
    return {"dphi": float(L["dphi"]), "df": float(L["df"]), "ar": float(L["ar"]), "edge": float(r["edge_0_50ms"]),
            "dc": float(r["dc_post"] - r["dc_pre"]), "locked": int(bool(res["locked"])), "osc_us": res.get("osc_us")}


def sec_per_capture(default=2.3):
    return STAT["t"] / STAT["n"] if STAT["n"] >= 10 else default


# ------------------------------------------------------------------ statistics
def qstats(caps):
    caps = [c for c in caps if c]
    if not caps:
        return {"ph": NAN, "dfsum": NAN, "logar": NAN, "edgemean": NAN, "dcsum": NAN, "n": 0}
    ph = float(G.wrap(sum(c["dphi"] for c in caps)))
    la = [math.log(c["ar"]) for c in caps if c["ar"] == c["ar"] and c["ar"] > 0]
    return {"ph": ph, "dfsum": float(sum(c["df"] for c in caps)), "logar": float(sum(la)) if la else NAN,
            "edgemean": float(np.mean([c["edge"] for c in caps])), "dcsum": float(sum(c["dc"] for c in caps)), "n": len(caps)}


def stat_value(st, name, theta=0.0):
    if name == "phdir":
        return math.cos(st["ph"] - theta) if st["ph"] == st["ph"] else NAN
    return st.get(name, NAN)


def decide(q, caps):
    st = qstats(caps); rule = (CALIB or {}).get("rules", {}).get(str(q))
    if not rule:
        x = stat_value(st, "phdir", 0.0); return int(x == x and x < math.cos(math.radians(15))), x, st, "phdir(no calib)"
    x = stat_value(st, rule["stat"], rule.get("theta", 0.0))
    if x != x: return 0, x, st, rule["stat"]
    return int(x >= rule["thr"] if rule["sign"] > 0 else x <= rule["thr"]), x, st, rule["stat"]


# ------------------------------------------------------------------ compiler
def compile_tdm(tqc, cfg):
    gm = cfg["gate_map"]; ops, unmapped, counts = [], [], {}
    if tqc.num_qubits > N_Q: raise ValueError(f"circuit uses {tqc.num_qubits} qubits; TDM-44 maps {N_Q}")
    qidx = {q: i for i, q in enumerate(tqc.qubits)}; cidx = {c: i for i, c in enumerate(tqc.clbits)}
    for inst in tqc.data:
        name = inst.operation.name.lower(); qs = [qidx[x] for x in inst.qubits]; counts[name] = counts.get(name, 0) + 1
        if name == "barrier": continue
        if name == "measure":
            ops.append({"op": "read", "q": qs[0], "clbit": cidx[inst.clbits[0]]}); continue
        table = gm["single"] if len(qs) == 1 else gm.get("two_qubit", {})
        if name not in table:
            unmapped.append({"gate": name, "qubits": qs}); continue
        theta = float(inst.operation.params[0]) if inst.operation.params else None
        for spec in table[name]:
            if spec.get("virtual_z"):
                unmapped.append({"gate": "rz", "qubits": qs}); continue
            if "count_per_pi" in spec and theta is not None:
                k = max(1, int(round(abs(theta) / math.pi * spec["count_per_pi"])))
            else:
                k = int(spec.get("count", 1))
            if "together" in spec:
                for _ in range(k):
                    for p in spec["together"]:
                        qq = qs[1] if "{q1}" in p["pulse"] else qs[0]; c, s = q_to_cs(qq)
                        line = p["pulse"].replace("{q0}", str(c)).replace("{q1}", str(c))
                        ops.append({"op": "cap", "line": line, "chip": c, "slot": s, "k": 1, "w_us": int(p["ms"] * 1000), "q": qq, "gate": name})
            else:
                c, s = q_to_cs(qs[0]); line = spec["pulse"].replace("{q}", str(c))
                while k > 0:
                    kk = min(16, k); k -= kk
                    ops.append({"op": "cap", "line": line, "chip": c, "slot": s, "k": kk, "w_us": int(spec["ms"] * 1000), "q": qs[0], "gate": name})
    return {"ops": ops, "unmapped": unmapped, "gate_counts": counts,
            "n_caps": sum(1 for o in ops if o["op"] in ("cap", "read")), "n_pulses": sum(o["k"] for o in ops if o["op"] == "cap")}


def run_program(ops, sham):
    per_q = {}
    for i, op in enumerate(ops):
        if op["op"] == "cap":
            r = capture("WAIT" if sham else op["line"], op["chip"], op["slot"], op["k"], op["w_us"], role="gate", q=op["q"], gate=op["gate"])
            if OPT["between_s"] and not DEV.dry_run: time.sleep(OPT["between_s"])
        elif op["op"] == "read":
            c, s = q_to_cs(op["q"]); r = capture("WAIT", c, s, 1, OPT["read_us"], role="read", q=op["q"], gate="measure")
        else:
            continue
        per_q.setdefault(op["q"], []).append(r)
    return per_q


# ------------------------------------------------------------------ calibration (44 slots, X vs WAIT)
def calibrate(n, rest_s=1.0, log=print):
    xr = CFG["calibration"]["x_recipe"]; trials = [(q, arm) for q in range(N_Q) for arm in ("X", "WAIT") for _ in range(n)]
    RNG.shuffle(trials); recs = []; t0 = time.time()
    log(f"calibration: {len(trials)} trials (44 slots x X/WAIT x {n}), each = {xr['count']}-pulse capture at the slot + readout capture; shuffled")
    for i, (q, arm) in enumerate(trials):
        c, s = q_to_cs(q); CONTEXT.update(tag="calibration", shot=i, kind=arm)
        g = capture(xr["line"].replace("{q}", str(c)) if arm == "X" else "WAIT", c, s, xr["count"], xr["ms"] * 1000, role="cal", q=q, gate=arm)
        rd = capture("WAIT", c, s, 1, OPT["read_us"], role="read", q=q, gate="measure")
        recs.append({"q": q, "chip": c, "slot": s, "arm": arm, "st": qstats([g, rd])})
        if rest_s and not DEV.dry_run: time.sleep(rest_s)
        if (i + 1) % 44 == 0 or i + 1 == len(trials):
            el = time.time() - t0; log(f"  calibration {i + 1}/{len(trials)}  elapsed {el / 60:.1f} min, ~{el / (i + 1) * (len(trials) - i - 1) / 60:.0f} min left; "
                                        f"{STAT['locked']}/{STAT['n']} captures phase-locked")
    return fit_rules(recs)


def _slot_theta(xs, ws):
    zx = np.exp(1j * np.asarray(xs)).mean() if len(xs) else 0; zw = np.exp(1j * np.asarray(ws)).mean() if len(ws) else 0
    d = zx - zw; return float(np.angle(d)) if abs(d) > 1e-9 else 0.0


def fit_rules(recs):
    rules, chip_tab, slot_tab = {}, {}, []
    by = {}
    for r in recs:
        if r["st"]["n"] == 0: continue
        by.setdefault((r["chip"], r["slot"], r["arm"]), []).append(r["st"])
    theta = {}
    for c in range(1, N_CHIPS + 1):
        for s in range(N_SLOTS):
            xs = [t["ph"] for t in by.get((c, s, "X"), []) if t["ph"] == t["ph"]]; ws = [t["ph"] for t in by.get((c, s, "WAIT"), []) if t["ph"] == t["ph"]]
            theta[(c, s)] = _slot_theta(xs, ws)
    for c in range(1, N_CHIPS + 1):
        best = None; table = {}
        for name in CANDIDATES:
            diffs, vars_ = [], []
            for s in range(N_SLOTS):
                xv = [stat_value(t, name, theta[(c, s)]) for t in by.get((c, s, "X"), [])]; wv = [stat_value(t, name, theta[(c, s)]) for t in by.get((c, s, "WAIT"), [])]
                xv = [v for v in xv if v == v]; wv = [v for v in wv if v == v]
                if len(xv) >= 2 and len(wv) >= 2:
                    diffs.append(np.mean(xv) - np.mean(wv)); vars_.append((np.var(xv, ddof=1) + np.var(wv, ddof=1)) / 2)
            if not diffs: continue
            d = float(np.mean(diffs) / (math.sqrt(np.mean(vars_)) or 1e-12)); table[name] = {"dprime": d, "n_slots": len(diffs)}
            if best is None or abs(d) > abs(best[1]): best = (name, d)
        chip_tab[c] = {"stats": table, "chosen": best[0] if best else None, "dprime": best[1] if best else NAN}
        for s in range(N_SLOTS):
            q = cs_to_q(c, s)
            if best is None: continue
            name, d = best; sign = 1 if d >= 0 else -1
            xv = [v for v in (stat_value(t, name, theta[(c, s)]) for t in by.get((c, s, "X"), [])) if v == v]
            wv = [v for v in (stat_value(t, name, theta[(c, s)]) for t in by.get((c, s, "WAIT"), [])) if v == v]
            if not xv or not wv: continue
            thr = float((np.mean(xv) + np.mean(wv)) / 2)
            hit = lambda v: (v >= thr) if sign > 0 else (v <= thr)
            acc = (sum(hit(v) for v in xv) + sum(not hit(v) for v in wv)) / (len(xv) + len(wv))
            dps = float((np.mean(xv) - np.mean(wv)) / (math.sqrt((np.var(xv, ddof=1) + np.var(wv, ddof=1)) / 2) or 1e-12)) if len(xv) > 1 and len(wv) > 1 else NAN
            xph = [t["ph"] for t in by.get((c, s, "X"), []) if t["ph"] == t["ph"]]; wph = [t["ph"] for t in by.get((c, s, "WAIT"), []) if t["ph"] == t["ph"]]
            mx, Rx, _ = G.circ(xph); mw, Rw, _ = G.circ(wph); dd, pp = G.circ_test(xph, wph, 1000)
            rules[str(q)] = {"stat": name, "theta": theta[(c, s)], "thr": thr, "sign": sign}
            slot_tab.append({"q": q, "chip": c, "slot": s, "phase_deg": slot_phase(c, s), "stat": name, "x_mean": float(np.mean(xv)), "wait_mean": float(np.mean(wv)),
                             "dprime_slot": dps, "acc_in_sample": acc, "n_x": len(xv), "n_wait": len(wv),
                             "x_ph_mean_deg": math.degrees(mx) if mx == mx else NAN, "x_R": Rx, "wait_ph_mean_deg": math.degrees(mw) if mw == mw else NAN, "wait_R": Rw,
                             "ph_diff_deg": dd, "ph_p": pp})
    return {"rules": rules, "chip": {str(k): v for k, v in chip_tab.items()}, "slots": slot_tab,
            "trials": [{"q": r["q"], "arm": r["arm"], **r["st"]} for r in recs]}


# ------------------------------------------------------------------ slot independence
def slot_independence(reps=1, full=False, log=print):
    """X (calibration recipe) at one slot, then a readout capture at every target slot (same chip: 11x11; full: all 44), shuffled.
    Target statistic = the qubit's own captures, exactly as in a circuit (source slot: X capture + readout; others: readout only).
    P1[src][tgt] = fraction of trials the target read 1. Diagonal = out-of-sample hit rate; off-diagonal = what an idle
    qubit reads while another slot is driven."""
    xr = CFG["calibration"]["x_recipe"]; hits = np.zeros((N_Q, N_Q)); tot = np.zeros((N_Q, N_Q)); vals = {}
    srcs = [q for q in range(N_Q) for _ in range(reps)]; RNG.shuffle(srcs); t0 = time.time()
    log(f"slot independence: {len(srcs)} source trials, {'44' if full else '11'} readouts each")
    for i, q in enumerate(srcs):
        c, s = q_to_cs(q); CONTEXT.update(tag="slot_independence", shot=i, kind=f"X q{q}")
        g = capture(xr["line"].replace("{q}", str(c)), c, s, xr["count"], xr["ms"] * 1000, role="xt_src", q=q, gate="X")
        tg = list(range(N_Q)) if full else [cs_to_q(c, t) for t in range(N_SLOTS)]; RNG.shuffle(tg)
        for t in tg:
            ct, st_ = q_to_cs(t); rd = capture("WAIT", ct, st_, 1, OPT["read_us"], role="xt_read", q=t, gate="measure")
            b, x, _, _ = decide(t, ([g] if t == q else []) + [rd])
            hits[q, t] += b; tot[q, t] += 1; vals.setdefault(f"{q}->{t}", []).append(x)
        if (i + 1) % 11 == 0 or i + 1 == len(srcs):
            el = time.time() - t0; log(f"  slot independence {i + 1}/{len(srcs)}  ~{el / (i + 1) * (len(srcs) - i - 1) / 60:.0f} min left")
    with np.errstate(invalid="ignore"):
        P = np.where(tot > 0, hits / np.maximum(tot, 1), np.nan)
    return {"P1": P.tolist(), "n": tot.tolist(), "full": full, "reps": reps, "values": vals}


# ------------------------------------------------------------------ QED-C executor
class Result:
    def __init__(self, counts, t): self._c = counts; self.exec_time = t
    def get_counts(self, qc=None): return self._c


def ideal_dist(qc):
    qc_i = qc.remove_final_measurements(inplace=False)
    try:
        from qiskit.quantum_info import StabilizerState
        probs = StabilizerState(qc_i).probabilities_dict()
    except Exception:
        if qc.num_qubits > 20: return {"error": "non-Clifford circuit above 20 qubits; ideal not computed"}
        from qiskit.quantum_info import Statevector
        probs = Statevector(qc_i).probabilities_dict()
    meas = [(ins.qubits[0], ins.clbits[0]) for ins in qc.data if ins.operation.name == "measure"]
    qidx = {q: i for i, q in enumerate(qc.qubits)}; cidx = {c: i for i, c in enumerate(qc.clbits)}; n = qc.num_clbits or qc.num_qubits; out = {}
    for b, p in probs.items():
        key = ["0"] * n
        for q, c in meas: key[n - 1 - cidx[c]] = b[len(b) - 1 - qidx[q]]
        k = "".join(key); out[k] = out.get(k, 0.0) + p
    return {k: round(v, 4) for k, v in out.items() if v > 1e-6}


def run(qc, backend_name=None, backend=None, shots=100, **kw):
    global _counter
    from qiskit import transpile, qasm2
    from qiskit.transpiler.passes import RemoveBarriers
    _counter += 1; cid = f"c{_counter:03d}_{qc.name}".replace(" ", "_")
    tqc = transpile(RemoveBarriers()(qc), basis_gates=["rz", "sx", "x", "cx", "id"], optimization_level=3, seed_transpiler=0)
    prog = compile_tdm(tqc, CFG); ops = prog["ops"]; n_cl = qc.num_clbits or qc.num_qubits
    reads = [o for o in ops if o["op"] == "read"]
    if not reads:
        ops = ops + [{"op": "read", "q": i, "clbit": i} for i in range(qc.num_qubits)]; reads = ops[-qc.num_qubits:]
    n_caps = sum(1 for o in ops if o["op"] in ("cap", "read")); n_shots = min(shots, SHOTS) if SHOTS else shots
    ideal = ideal_dist(qc)
    if PLAN:
        PLAN_LOG.append({"circuit": cid, "num_qubits": qc.num_qubits, "caps_per_shot": n_caps, "pulses_per_shot": prog["n_pulses"], "shots": n_shots})
        key = max(ideal, key=ideal.get) if "error" not in ideal else "0" * n_cl
        return Result({key: n_shots}, 0.0)
    if DEV is None or not DEV.syscheck_report or not DEV.syscheck_report.get("passed"):
        raise RuntimeError("system check has not passed; refusing to pulse the device")
    cdir = SESSION_DIR / "circuits" / cid; cdir.mkdir(parents=True, exist_ok=True)
    for nm, c in (("circuit_original.qasm", qc), ("circuit_black_native.qasm", tqc)):
        try: (cdir / nm).write_text(qasm2.dumps(c))
        except Exception as e: (cdir / nm).write_text(f"// {e}\n")
    (cdir / "program.json").write_text(json.dumps({"slot_map": OPT["map"], "ops": ops, "n_caps_per_shot": n_caps, "n_pulses": prog["n_pulses"],
                                                   "gate_counts": prog["gate_counts"], "dropped_rz": sum(1 for u in prog["unmapped"] if u["gate"] == "rz"),
                                                   "unmapped": [u for u in prog["unmapped"] if u["gate"] != "rz"], "transpiled_depth": tqc.depth()}, indent=1))
    eta = n_caps * 2 * n_shots * sec_per_capture() + 2 * n_shots * (0 if DEV.dry_run else OPT["reset_s"])
    LOG(f"  {cid}: {qc.num_qubits} qubits, {prog['n_pulses']} pulses in {n_caps} captures per shot (incl. {len(reads)} readouts), "
        f"{n_shots} real + {n_shots} sham shots, ~{eta / 60:.0f} min at {sec_per_capture():.1f} s/capture")
    counts, sham_counts, records = {}, {}, []; t0 = time.time()
    for s in range(n_shots):
        for kind in (["real", "sham"] if RNG.random() < 0.5 else ["sham", "real"]):
            if not DEV.dry_run: time.sleep(OPT["reset_s"])
            CONTEXT.update(tag=cid, shot=s, kind=kind); ts = time.time()
            per_q = run_program(ops, sham=(kind == "sham"))
            bits = ["0"] * n_cl; det = {}
            for o in reads:
                b, x, st, nm = decide(o["q"], per_q.get(o["q"], []))
                bits[n_cl - 1 - o["clbit"]] = str(b); c_, s_ = q_to_cs(o["q"])
                det[o["q"]] = {"chip": c_, "slot": s_, "stat": nm, "value": x, "bit": b, "ph_deg": math.degrees(st["ph"]) if st["ph"] == st["ph"] else None, "n_caps": st["n"]}
            key = "".join(bits); D = counts if kind == "real" else sham_counts; D[key] = D.get(key, 0) + 1
            records.append({"shot": s, "kind": kind, "bits": key, "readout": det, "seconds": round(time.time() - ts, 1), "t_wall": time.strftime("%H:%M:%S"),
                            "lines_Hz": {k: round(v, 3) for k, v in LINES.items()}})
            LOG(f"    shot {s + 1}/{n_shots} {kind}: {key}  ({time.time() - ts:.0f} s)")
    et = time.time() - t0
    (cdir / "shots.json").write_text(json.dumps(records, indent=1))
    (cdir / "counts.json").write_text(json.dumps({"circuit": cid, "num_qubits": qc.num_qubits, "shots": n_shots, "counts_real": counts, "counts_sham": sham_counts,
                                                  "ideal": ideal, "exec_time_s": et, "caps_per_shot": n_caps, "pulses_per_shot": prog["n_pulses"]}, indent=1))
    idx = SESSION_DIR / "circuit_index.csv"; new = not idx.exists()
    with idx.open("a", newline="") as f:
        w = csv.writer(f)
        if new: w.writerow(["circuit", "num_qubits", "shots", "caps_per_shot", "pulses_per_shot", "exec_time_s", "ideal", "counts_real", "counts_sham"])
        w.writerow([cid, qc.num_qubits, n_shots, n_caps, prog["n_pulses"], round(et, 1), json.dumps(ideal), json.dumps(counts), json.dumps(sham_counts)])
    return Result(counts, et)
