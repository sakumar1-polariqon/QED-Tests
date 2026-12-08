"""
TDM-44 v2 for the PolariQon Black device — 4 chips x 11 phase slots, with the full Nov 12-21 method (p8 / p15) per qubit:

  capture filter stack (black_qedc/gcap.py): DC + 4 chip lines (own frequency searched) + 2nd/3rd harmonics + 6 beats + 2(f4-f3)
      + mains 60/120/180 Hz, fitted in the pre and post window of every capture; line lock at the start; rolling line tracking;
      fixed capture-channel order per chip; SYNC whole-period averaging / ESPAVG 256 on the firmware side
  herald capture (no pulse) opening every shot on every chip in use = baseline before any operation; its phase step, line
      amplitude and DC are recorded (background rotation, herald window, charge covariates)
  laser priming: 100 ms LASER on the same chip just before every gate pulse and every probe (never in a WAIT / sham operation)
  every operation is its own phase-locked capture at the qubit's slot, 0.8 s apart -> CONTINUOUS ROTATION per operation
      (own-line phase step of every pulse, cumulative per qubit within the shot, real vs sham)
  probe readout: measurement = one laser-primed probe pulse at the qubit's slot, identical in every shot (as p8)
  charge filter: probe statistic regressed on (time, herald amplitude, herald DC, operations on the chip in the previous shot,
      cumulative operations on the chip), coefficients from prepared-0 probes, leave-one-out
  herald window: shots whose herald amplitude / DC fall outside median +/- 4 MAD of the calibration are flagged
  frozen readout (R0): statistic per chip chosen by leave-one-out accuracy on the calibration, written with its SHA-256 BEFORE
      any benchmark shot; threshold re-referenced inside every circuit block by that block's prepared references
  fixed history-balanced order (ABBA): refP, real, sham, sham, real, real, sham, ..., refQ (P and Q = complementary patterns)
  HISTORY REFERENCE (after the run, from the prepared references only, never from the benchmark shots):
      R1 no-op curve    probe phase minus the time-local prepared-0 curve of that chip
      R2 background     probe phase minus the time-local herald phase step of that chip (sham shots included)
      R3 trajectory     0-path and 1-path of the chip over the shot sequence from the references; nearer path
      R4 Legendre-Bessel  f = sum a_l P_l(x_n) + sum b_m J_m(kappa h_n) x (cos v, sin v, 1); x_n = position in the run,
                        h_n = operations in all earlier shots; logistic fit on the references, cross-validated
      R5 LB-frozen      R4 coefficients loaded from an earlier session (--lb-coeffs), applied unchanged
  FFT per chip: probe post-window spectra, real vs sham, per-bin Welch t with a family-wise threshold
"""
import csv
import hashlib
import json
import math
import time

import numpy as np

from . import gcap as G
from . import black_tdm as T1

N_CHIPS, N_SLOTS, N_Q = T1.N_CHIPS, T1.N_SLOTS, T1.N_Q
NAN = float("nan")
FEATS = ["dphi", "df", "ar", "edge50", "edge_during", "dc"]
PRIME_US = 100000

DEV = None; CFG = None; SESSION_DIR = None; SHOTS = None; PLAN = False; LOG = print
OPT = {"op_gap_s": 0.8, "prime": True, "pre_ms": 80, "post_ms": 150, "reset_s": 8.0, "sham_probe": "real"}
STAT = {"n": 0, "t": 0.0, "fail": 0, "locked": 0, "prime_s": [0.3]}
RUN = {"shots": [], "t0": time.time(), "prev": {c: 0 for c in range(1, 5)}, "cum": {c: 0 for c in range(1, 5)}, "h": 0, "spec": []}
FROZEN = None
PLAN_LOG = []
_counter = 0
_CAP_FIELDS = None


# ------------------------------------------------------------------------------------------------ device primitives
def _rows(rows):
    global _CAP_FIELDS
    if not rows or SESSION_DIR is None: return
    f = SESSION_DIR / "captures.csv"; new = not f.exists()
    if _CAP_FIELDS is None: _CAP_FIELDS = list(rows[0].keys())
    with f.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=_CAP_FIELDS, extrasaction="ignore")
        if new: w.writeheader()
        for r in rows: w.writerow(r)


def prime(chip, real):
    """100 ms laser on the chip just before its pulse; in a sham, the same time passes with no laser."""
    if not OPT["prime"] or DEV.dry_run: return
    if real:
        from .black_capture import capture
        t = time.time()
        try: capture(DEV, f"LASER{chip} PULSES {PRIME_US} 20000 1 READ 1", 0.2, extra_lines=10)
        except Exception as e: LOG(f"    laser prime chip {chip} failed: {e}")
        STAT["prime_s"].append(time.time() - t)
    else:
        time.sleep(float(np.median(STAT["prime_s"][-20:])))


def cap(line, chip, slot, ctx, w_us=20000, locked=True):
    """one capture on chip's own pickup (chA) + partner; returns per-channel features {chip: {...}} or None."""
    chA = chip - 1; chB = chA ^ 1; ph = T1.slot_phase(chip, slot) if locked else -1; t0 = time.time(); c = None
    for attempt in (0, 1):                                      # capture retry on a failed / short capture (p12)
        try:
            c = (G.synth_capture(line, w_us, chA, chB, OPT["pre_ms"], OPT["post_ms"], T1.LINES) if DEV.dry_run else
                 G.gcap(DEV, line, w_us, 20000, 1, chA, chB, ph, pre_ms=OPT["pre_ms"], post_ms=OPT["post_ms"]))
            res = G.analyse_capture(c, T1.LINES)
            if res is not None: break
        except Exception as e:
            res = None
            if attempt:
                STAT["fail"] += 1
                if STAT["fail"] <= 5: LOG(f"    capture failed twice ({e})")
    if res is None: return None, None
    out = {}
    for ch, r in res["ch"].items():
        own = r["own"]; L = r["lines"][own]
        if abs(r["f_pre"] - T1.LINES[own]) < 3: T1.LINES[own] = 0.8 * T1.LINES[own] + 0.2 * r["f_pre"]
        out[own] = {"dphi": float(L["dphi"]), "df": float(L["df"]), "ar": float(L["ar"]), "edge50": float(r["edge_0_50ms"]),
                    "edge_during": float(r["edge_during"]), "dc": float(r["dc_post"] - r["dc_pre"]), "amp_pre": float(L["amp_pre"]),
                    "dc_pre": float(r["dc_pre"]), "f_pre": float(r["f_pre"]), "ph_edge": float(L.get("ph_edge", NAN))}
    STAT["n"] += 1; STAT["t"] += time.time() - t0; STAT["locked"] += int(bool(res["locked"]))
    _rows(G.capture_row(c, res, slot=slot, phase_deg=ph, line=line, t_wall=time.strftime("%H:%M:%S"), **ctx))
    spec = None
    try:
        sp = G.spectra(c); spec = sp[0, 2].astype(np.float32) if sp is not None else None      # own pickup, post window
    except Exception: pass
    return out, spec


def sec_per_op(default=2.9):
    if STAT["n"] < 10: return default
    return STAT["t"] / STAT["n"] + (float(np.median(STAT["prime_s"])) if OPT["prime"] else 0) + OPT["op_gap_s"]


# ------------------------------------------------------------------------------------------------ compiler (one op per pulse)
def compile_ops(tqc, cfg):
    gm = cfg["gate_map"]; ops, probes, dropped = [], [], 0
    qidx = {q: i for i, q in enumerate(tqc.qubits)}; cidx = {c: i for i, c in enumerate(tqc.clbits)}
    for inst in tqc.data:
        nm = inst.operation.name.lower(); qs = [qidx[x] for x in inst.qubits]
        if nm == "barrier": continue
        if nm == "measure": probes.append({"q": qs[0], "clbit": cidx[inst.clbits[0]]}); continue
        tab = gm["single"] if len(qs) == 1 else gm.get("two_qubit", {})
        if nm not in tab: dropped += 1; continue
        th = float(inst.operation.params[0]) if inst.operation.params else None
        for sp in tab[nm]:
            if sp.get("virtual_z"): dropped += 1; continue
            k = max(1, int(round(abs(th) / math.pi * sp["count_per_pi"]))) if ("count_per_pi" in sp and th is not None) else int(sp.get("count", 1))
            if "together" in sp:
                for _ in range(k):
                    for p in sp["together"]:
                        q = qs[1] if "{q1}" in p["pulse"] else qs[0]; ops.append({"q": q, "gate": nm + ("_t" if q == qs[-1] and len(qs) > 1 and "{q1}" in p["pulse"] else "_c")})
            else:
                ops += [{"q": qs[0], "gate": nm}] * k
    return ops, probes, dropped


def X_ops(qs): return [{"q": q, "gate": "x"} for q in qs for _ in range(4)]


# ------------------------------------------------------------------------------------------------ one shot
def run_shot(kind, ops, probes, real, circuit="", label=None, prep=None):
    """kind: cal | ref | real | sham. ops: [{"q","gate"}]; probes: [{"q","clbit"}]. Appends a record to RUN['shots']."""
    i = len(RUN["shots"]); chips = sorted({T1.q_to_cs(o["q"])[0] for o in ops} | {T1.q_to_cs(p["q"])[0] for p in probes})
    if not DEV.dry_run: time.sleep(OPT["reset_s"])
    s = {"i": i, "kind": kind, "circuit": circuit, "real": real, "t_min": (time.time() - RUN["t0"]) / 60, "h": RUN["h"],
         "prev_ops": dict(RUN["prev"]), "cum_ops": dict(RUN["cum"]), "prep": prep or {}, "herald": {}, "ops": [], "probes": {}}
    for pair in ((1, 2), (3, 4)):                                               # herald: baseline before any operation
        if any(c in chips for c in pair):
            f, _ = cap("WAIT", pair[0], 0, {"shot": i, "kind": kind, "role": "herald", "q": -1, "gate": "herald", "chip": pair[0]})
            for c in pair:
                if f and c in f: s["herald"][c] = {k: f[c][k] for k in ("dphi", "amp_pre", "dc_pre", "f_pre")}
    this = {c: 0 for c in range(1, 5)}; cum_q = {}
    for j, o in enumerate(ops):
        c, sl = T1.q_to_cs(o["q"]); prime(c, real)
        f, _ = cap(f"GATE{c}" if real else "WAIT", c, sl, {"shot": i, "kind": kind, "role": "op", "q": o["q"], "gate": o["gate"], "chip": c})
        if f and c in f:
            cum_q[o["q"]] = cum_q.get(o["q"], 0.0) + f[c]["dphi"]
            s["ops"].append({"q": o["q"], "gate": o["gate"], "dphi": f[c]["dphi"], "df": f[c]["df"], "ph_edge": f[c]["ph_edge"], "cum": float(G.wrap(cum_q[o["q"]]))})
        if real: this[c] += 1
        if not DEV.dry_run: time.sleep(OPT["op_gap_s"])
    for p in probes:                                                            # measurement: identical laser-primed probe
        c, sl = T1.q_to_cs(p["q"]); pr = real or OPT["sham_probe"] == "real"; prime(c, pr)
        if DEV.dry_run: G.SYN_JUMP_DEG = 70.0 if ((prep or {}).get(p["q"]) == 1 or (real and sum(o["q"] == p["q"] for o in ops) % 8 == 4)) else 30.0   # pipeline check only
        f, sp = cap(f"GATE{c}" if pr else "WAIT", c, sl, {"shot": i, "kind": kind, "role": "probe", "q": p["q"], "gate": "probe", "chip": c})
        if f and c in f:
            s["probes"][p["q"]] = dict(f[c], clbit=p.get("clbit", -1), label=(prep or {}).get(p["q"]))
            if sp is not None: RUN["spec"].append((i, kind, c, sp))
        this[c] += 1
        if not DEV.dry_run: time.sleep(OPT["op_gap_s"])
    G.SYN_JUMP_DEG = 30.0
    for c in RUN["prev"]: RUN["prev"][c] = this[c]; RUN["cum"][c] += this[c]
    RUN["h"] += len(ops) + len(probes)
    RUN["shots"].append(s)
    if SESSION_DIR is not None and (i + 1) % 5 == 0: checkpoint()
    return s


def checkpoint():
    (SESSION_DIR / "shots.json").write_text(json.dumps({"shots": RUN["shots"], "opt": OPT}, default=float))


# ------------------------------------------------------------------------------------------------ calibration + freeze
def patterns(n_pairs, qs, seed=3):
    rng = np.random.default_rng(seed); out = []
    for k in range(n_pairs):
        p = np.zeros(len(qs), int); p[rng.permutation(len(qs))[:len(qs) // 2]] = 1
        P = {q: int(b) for q, b in zip(qs, p)}; Q = {q: 1 - b for q, b in P.items()}
        out += [P, Q] if k % 2 == 0 else [Q, P]                                   # ABBA
    return out


def calibrate(n_pairs, log=print):
    qs = list(range(N_Q)); pats = patterns(n_pairs, qs); t0 = time.time()
    log(f"calibration: {len(pats)} prepared-pattern shots (pattern / complement, ABBA), each prepares X on half of the 44 qubits and probes all 44")
    for k, P in enumerate(pats):
        run_shot("cal", X_ops([q for q in qs if P[q]]), [{"q": q} for q in qs], True, circuit="calibration", label=None, prep=P)
        el = time.time() - t0; log(f"  calibration shot {k + 1}/{len(pats)}  {el / 60:.1f} min, ~{el / (k + 1) * (len(pats) - k - 1) / 60:.0f} min left; "
                                   f"{STAT['locked']}/{STAT['n']} phase-locked, {sec_per_op():.2f} s per operation")


def probe_rows(shots=None):
    """flat table of every probe with its history and covariates."""
    shots = shots if shots is not None else RUN["shots"]; rows = []; N = len(shots); hmax = max([s["h"] for s in shots] + [1])
    for s in shots:
        for q, p in s["probes"].items():
            q = int(q); c, sl = T1.q_to_cs(q); h = s["herald"].get(c) or s["herald"].get(str(c)) or {}
            lab = p.get("label")
            rows.append({"i": s["i"], "kind": s["kind"], "circuit": s["circuit"], "q": q, "chip": c, "slot": sl, "clbit": p.get("clbit", -1), "label": lab,
                         "t": s["t_min"], "x": 2 * s["i"] / max(N - 1, 1) - 1, "hr": s["h"] / hmax,
                         "prev": (s["prev_ops"].get(c, s["prev_ops"].get(str(c), 0))), "cum": (s["cum_ops"].get(c, s["cum_ops"].get(str(c), 0))),
                         "h_dphi": h.get("dphi", NAN), "h_amp": h.get("amp_pre", NAN), "h_dc": h.get("dc_pre", NAN),
                         **{k: p.get(k, NAN) for k in FEATS + ["ph_edge"]}})
    return rows


def _deg(x): return (x + 180.0) % 360.0 - 180.0


def slot_offsets(rows, key="dphi"):
    """circular mean of the label-0 phase at every (chip, slot); chip mean where a slot has none."""
    off = {}
    for c in range(1, 5):
        allc = [r[key] for r in rows if r["chip"] == c and r["label"] == 0 and r[key] == r[key]]
        cm = math.degrees(np.angle(np.exp(1j * np.array(allc)).mean())) if allc else 0.0
        for s in range(N_SLOTS):
            v = [r[key] for r in rows if r["chip"] == c and r["slot"] == s and r["label"] == 0 and r[key] == r[key]]
            off[(c, s)] = math.degrees(np.angle(np.exp(1j * np.array(v)).mean())) if v else cm
    return off


def raw_value(r, f, off):
    v = r.get(f, NAN)
    if f == "dphi" and v == v: v = _deg(math.degrees(v) - off[(r["chip"], r["slot"])])
    return v


def covars(r): return [r["t"], r["h_amp"], r["h_dc"], r["prev"], r["cum"]]


def fit_freeze(rows):
    """R0: per chip, feature x {raw, charge-filtered} by leave-one-out accuracy on the calibration probes (slot-centred)."""
    off = slot_offsets(rows); fr = {"offsets": {f"{c}-{s}": v for (c, s), v in off.items()}, "chips": {}}
    for c in range(1, 5):
        cal = [r for r in rows if r["chip"] == c and r["label"] is not None]
        if len(cal) < 8: fr["chips"][str(c)] = {"feat": None}; continue
        y = np.array([r["label"] for r in cal]); X_ = np.array([covars(r) for r in cal], float); okX = np.isfinite(X_).all(1); null = (y == 0) & okX
        mu = X_[null].mean(0) if null.sum() > 2 else np.zeros(5); sd = X_[null].std(0) if null.sum() > 2 else np.ones(5); sd[sd == 0] = 1
        A = np.c_[np.ones(len(X_)), (X_ - mu) / sd]; best = None
        for f in FEATS:
            v = np.array([raw_value(r, f, off) for r in cal], float)
            # slot centring for every feature: subtract the slot's prepared-0 mean
            for s in range(N_SLOTS):
                m = np.array([r["slot"] == s for r in cal]); z = m & (y == 0) & np.isfinite(v)
                if f != "dphi" and z.any(): v[m] = v[m] - v[z].mean()
            for tag in ("raw", "filtered"):
                co = None
                if tag == "raw": w = v.copy()
                else:
                    m = null & np.isfinite(v)
                    if m.sum() < 7: continue
                    co, *_ = np.linalg.lstsq(A[m], v[m], rcond=None); w = np.full(len(v), NAN)
                    for i in range(len(v)):
                        if not (np.isfinite(v[i]) and okX[i]): continue
                        c_ = co
                        if m[i]: mm = m.copy(); mm[i] = False; c_, *_ = np.linalg.lstsq(A[mm], v[mm], rcond=None)
                        w[i] = v[i] - A[i] @ c_ + co[0]
                ok = np.isfinite(w)
                if (ok & (y == 0)).sum() < 3 or (ok & (y == 1)).sum() < 3: continue
                pred = np.full(len(w), -1)
                for i in np.where(ok)[0]:
                    k = ok.copy(); k[i] = False; m0 = w[k & (y == 0)].mean(); m1 = w[k & (y == 1)].mean(); pred[i] = int((w[i] > (m0 + m1) / 2) == (m1 > m0))
                acc = float((pred[ok] == y[ok]).mean())
                if best is None or acc > best["acc"]:
                    m0 = w[ok & (y == 0)].mean(); m1 = w[ok & (y == 1)].mean()
                    slot0 = {}
                    if f != "dphi":
                        raw = np.array([r.get(f, NAN) for r in cal], float)
                        for s in range(N_SLOTS):
                            z = np.array([r["slot"] == s for r in cal]) & (y == 0) & np.isfinite(raw)
                            slot0[str(s)] = float(raw[z].mean()) if z.any() else 0.0
                    best = {"feat": f, "tag": tag, "acc": acc, "thr": float((m0 + m1) / 2), "sign": 1 if m1 > m0 else -1, "m0": float(m0), "m1": float(m1),
                            "coef": None if co is None else [float(q) for q in co], "mu": mu.tolist(), "sd": sd.tolist(), "slot0": slot0, "n": int(ok.sum())}
        H = np.array([[r["h_amp"], r["h_dc"]] for r in cal], float); win = {}
        for j, k in enumerate(("h_amp", "h_dc")):
            col = H[:, j]; col = col[np.isfinite(col)]
            if len(col) >= 5:
                med = float(np.median(col)); mad = float(np.median(np.abs(col - med))) * 1.4826 or float(col.std()) or 1.0; win[k] = [med - 4 * mad, med + 4 * mad]
        fr["chips"][str(c)] = dict(best or {"feat": None, "acc": NAN}, herald=win)
    return fr


def value(r, fr):
    b = fr["chips"].get(str(r["chip"])) or {}
    if not b.get("feat"): return NAN
    off = {tuple(int(x) for x in k.split("-")): v for k, v in fr["offsets"].items()}
    v = raw_value(r, b["feat"], off)
    if b["feat"] != "dphi" and v == v: v -= b["slot0"].get(str(r["slot"]), 0.0)
    if b["tag"] == "filtered" and v == v:
        x = np.array(covars(r), float)
        if not np.isfinite(x).all(): return NAN
        a = np.r_[1.0, (x - np.array(b["mu"])) / np.array(b["sd"])]; v = v - a @ np.array(b["coef"]) + b["coef"][0]
    return v


def herald_ok(r, fr):
    win = (fr["chips"].get(str(r["chip"])) or {}).get("herald", {})
    for k, (lo, hi) in win.items():
        v = r.get(k, NAN)
        if not (v == v) or v < lo or v > hi: return False
    return True


def freeze(log=print):
    global FROZEN
    FROZEN = fit_freeze(probe_rows()); raw = json.dumps(FROZEN, indent=1, default=float).encode("utf-8")
    sha = hashlib.sha256(raw).hexdigest()
    if SESSION_DIR is not None: (SESSION_DIR / "choices_frozen.json").write_bytes(raw)
    log(f"FROZEN readout before any benchmark shot: sha256 {sha} — " + "; ".join(
        f"chip {c}: {FROZEN['chips'][str(c)].get('feat')} {FROZEN['chips'][str(c)].get('tag', '')} LOO {FROZEN['chips'][str(c)].get('acc', NAN):.2f}" for c in range(1, 5)))
    return sha


def bit_frozen(r, fr, thr=None):
    v = value(r, fr); b = fr["chips"].get(str(r["chip"])) or {}
    if v != v or not b.get("feat"): return 0
    t = thr if thr is not None else b["thr"]
    return int((v - t) * b["sign"] > 0)


# ------------------------------------------------------------------------------------------------ QED-C executor
class Result:
    def __init__(self, counts, t): self._c = counts; self.exec_time = t
    def get_counts(self, qc=None): return self._c


def run(qc, backend_name=None, backend=None, shots=100, **kw):
    global _counter
    from qiskit import transpile, qasm2
    from qiskit.transpiler.passes import RemoveBarriers
    _counter += 1; cid = f"c{_counter:03d}_{qc.name}".replace(" ", "_")
    tqc = transpile(RemoveBarriers()(qc), basis_gates=["rz", "sx", "x", "cx", "id"], optimization_level=3, seed_transpiler=0)
    ops, probes, dropped = compile_ops(tqc, CFG); n_cl = qc.num_clbits or qc.num_qubits
    if not probes: probes = [{"q": i, "clbit": i} for i in range(qc.num_qubits)]
    n_shots = min(shots, SHOTS) if SHOTS else shots; ideal = T1.ideal_dist(qc); mq = sorted({p["q"] for p in probes})
    ref_cost = 2 * (len(mq) // 2 * 4 + len(mq))
    if PLAN:
        PLAN_LOG.append({"circuit": cid, "num_qubits": qc.num_qubits, "ops": len(ops), "probes": len(probes), "shots": n_shots, "ref_ops": ref_cost})
        key = max(ideal, key=ideal.get) if "error" not in ideal else "0" * n_cl
        return Result({key: n_shots}, 0.0)
    cdir = SESSION_DIR / "circuits" / cid; cdir.mkdir(parents=True, exist_ok=True)
    for nm, c in (("circuit_original.qasm", qc), ("circuit_black_native.qasm", tqc)):
        try: (cdir / nm).write_text(qasm2.dumps(c))
        except Exception as e: (cdir / nm).write_text(f"// {e}\n")
    (cdir / "program.json").write_text(json.dumps({"ops": ops, "probes": probes, "dropped_frame_rotations": dropped, "transpiled_depth": tqc.depth()}, indent=1))
    per = (len(ops) + len(probes)) * sec_per_op()
    LOG(f"  {cid}: {qc.num_qubits} qubits, {len(ops)} operations + {len(probes)} probes per shot, {n_shots} real + {n_shots} sham (ABBA) + 2 pattern references; "
        f"~{(2 * n_shots * per + ref_cost * sec_per_op()) / 60:.0f} min at {sec_per_op():.1f} s per operation")
    P = patterns(1, mq, seed=100 + _counter); t0 = time.time(); counts, sham_counts = {}, {}; ids = []
    order = ["refP"] + sum((["real", "sham"] if k % 2 == 0 else ["sham", "real"] for k in range(n_shots)), []) + ["refQ"]
    for kind in order:
        if kind.startswith("ref"):
            pr = P[0] if kind == "refP" else P[1]
            s = run_shot("ref", X_ops([q for q in mq if pr[q]]), [{"q": q, "clbit": -1} for q in mq], True, circuit=cid, prep=pr)
        else:
            s = run_shot(kind, ops, probes, kind == "real", circuit=cid)
            rows = probe_rows([s]); bits = ["0"] * n_cl
            for r in rows:
                if r["clbit"] >= 0: bits[n_cl - 1 - r["clbit"]] = str(bit_frozen(r, FROZEN))
            key = "".join(bits); D = counts if kind == "real" else sham_counts; D[key] = D.get(key, 0) + 1
            LOG(f"    {kind:4s} {key}  rotation/op " + " ".join(f"q{o['q']}:{math.degrees(o['dphi']):+.0f}" for o in s["ops"][:6]) + (" ..." if len(s["ops"]) > 6 else ""))
        ids.append(s["i"])
    et = time.time() - t0; checkpoint()
    (cdir / "counts.json").write_text(json.dumps({"circuit": cid, "num_qubits": qc.num_qubits, "shots": n_shots, "counts_real_R0_online": counts,
                                                  "counts_sham_R0_online": sham_counts, "ideal": ideal, "shot_ids": ids, "exec_time_s": et}, indent=1))
    idx = SESSION_DIR / "circuit_index.csv"; new = not idx.exists()
    with idx.open("a", newline="") as f:
        w = csv.writer(f)
        if new: w.writerow(["circuit", "num_qubits", "shots", "ops_per_shot", "probes", "exec_time_s", "ideal", "counts_real", "counts_sham"])
        w.writerow([cid, qc.num_qubits, n_shots, len(ops), len(probes), round(et, 1), json.dumps(ideal), json.dumps(counts), json.dumps(sham_counts)])
    return Result(counts, et)


# ================================================================================================ analysis (after the run)
def _circ(v):
    v = np.asarray([x for x in v if x == x], float)
    if not len(v): return NAN, NAN, 0
    z = np.exp(1j * v).mean(); return float(np.angle(z)), float(abs(z)), len(v)


def _gauss_circ(ts, vals_deg, t, w, skip=None):
    ts = np.asarray(ts, float); v = np.radians(np.asarray(vals_deg, float)); g = np.exp(-0.5 * ((ts - t) / w) ** 2)
    if skip is not None: g[skip] = 0
    if g.sum() < 1e-9: return 0.0
    return math.degrees(math.atan2((g * np.sin(v)).sum(), (g * np.cos(v)).sum()))


def _threshold_bits(vals, labs, test_vals):
    """midpoint threshold and side from labelled values; LOO accuracy on the labelled ones."""
    vals = np.asarray(vals, float); labs = np.asarray(labs); ok = np.isfinite(vals)
    if (ok & (labs == 0)).sum() < 2 or (ok & (labs == 1)).sum() < 2: return np.zeros(len(test_vals), int), NAN
    pred = []
    for i in np.where(ok)[0]:
        k = ok.copy(); k[i] = False; m0 = vals[k & (labs == 0)].mean(); m1 = vals[k & (labs == 1)].mean()
        pred.append(int((vals[i] > (m0 + m1) / 2) == (m1 > m0)) == labs[i])
    m0 = vals[ok & (labs == 0)].mean(); m1 = vals[ok & (labs == 1)].mean(); t = np.asarray(test_vals, float)
    return np.where(np.isfinite(t), ((t > (m0 + m1) / 2) == (m1 > m0)).astype(int), 0), float(np.mean(pred))


def readouts(rows, fr, cfg_lb=None, lb_frozen=None):
    """bits per probe row for R0..R5; returns {name: (bits array, {chip: LOO accuracy or note})}."""
    out = {}; n = len(rows); off = slot_offsets(rows)
    lab = np.array([r["label"] if r["label"] is not None else -1 for r in rows])
    # R0 frozen + block re-reference
    b0 = np.zeros(n, int); acc0 = {}
    blocks = {}
    for k, r in enumerate(rows): blocks.setdefault(r["circuit"], []).append(k)
    for c in range(1, 5): acc0[c] = (fr["chips"].get(str(c)) or {}).get("acc", NAN)
    for cid, ks in blocks.items():
        for c in range(1, 5):
            kc = [k for k in ks if rows[k]["chip"] == c]; ref = [k for k in kc if lab[k] >= 0 and rows[k]["kind"] == "ref"]
            v0 = [value(rows[k], fr) for k in ref if lab[k] == 0]; v1 = [value(rows[k], fr) for k in ref if lab[k] == 1]
            v0 = [x for x in v0 if x == x]; v1 = [x for x in v1 if x == x]
            thr = (np.mean(v0) + np.mean(v1)) / 2 if (len(v0) >= 2 and len(v1) >= 2) else None
            for k in kc: b0[k] = bit_frozen(rows[k], fr, thr)
    out["R0 frozen (p8) + block re-reference"] = (b0, acc0)
    # phase values
    ph = np.array([_deg(math.degrees(r["dphi"]) - off[(r["chip"], r["slot"])]) if r["dphi"] == r["dphi"] else NAN for r in rows])
    hph = np.array([math.degrees(r["h_dphi"]) if r["h_dphi"] == r["h_dphi"] else NAN for r in rows])
    ts = np.array([r["t"] for r in rows]); idx = np.array([r["i"] for r in rows], float)
    for name, mk in (("R1 no-op curve", "noop"), ("R2 background (herald)", "bg"), ("R3 trajectory", "traj")):
        bits = np.zeros(n, int); accs = {}
        for c in range(1, 5):
            kc = np.array([k for k in range(n) if rows[k]["chip"] == c])
            if not len(kc): continue
            if mk == "noop":
                z = [k for k in kc if lab[k] == 0 and np.isfinite(ph[k])]
                v = np.array([_deg(ph[k] - _gauss_circ(ts[z], ph[z], ts[k], 12.0, skip=[j for j, zz in enumerate(z) if zz == k] or None)) if np.isfinite(ph[k]) else NAN for k in kc])
            elif mk == "bg":
                z = [k for k in kc if np.isfinite(hph[k])]
                v = np.array([_deg(ph[k] - _gauss_circ(ts[z], hph[z], ts[k], 3.0)) if np.isfinite(ph[k]) else NAN for k in kc])
            if mk in ("noop", "bg"):
                L = [j for j, k in enumerate(kc) if lab[k] >= 0]
                bb, a = _threshold_bits(v[L], lab[kc][L], v); bits[kc] = bb; accs[c] = a
            else:
                vv = np.array([_deg(ph[k] - (hph[k] if np.isfinite(hph[k]) else 0.0)) if np.isfinite(ph[k]) else NAN for k in kc])
                r0 = [j for j, k in enumerate(kc) if lab[k] == 0 and np.isfinite(vv[j])]; r1 = [j for j, k in enumerate(kc) if lab[k] == 1 and np.isfinite(vv[j])]
                if len(r0) < 2 or len(r1) < 2: accs[c] = NAN; continue
                def nearer(j, w):
                    a0 = _gauss_circ(idx[kc][r0], vv[r0], idx[kc][j], w, skip=[r0.index(j)] if j in r0 else None)
                    a1 = _gauss_circ(idx[kc][r1], vv[r1], idx[kc][j], w, skip=[r1.index(j)] if j in r1 else None)
                    return int(abs(_deg(vv[j] - a1)) < abs(_deg(vv[j] - a0))) if np.isfinite(vv[j]) else 0
                best = None
                for w in (4, 8, 16, 32):
                    F = np.mean([nearer(j, w) == lab[kc][j] for j in r0 + r1])
                    if best is None or F > best[0]: best = (F, w)
                accs[c] = f"{best[0]:.2f} (window {best[1]} shots)"; bits[kc] = [nearer(j, best[1]) for j in range(len(kc))]
        out[name] = (bits, accs)
    # R4 Legendre-Bessel on the references, R5 frozen coefficients
    try:
        from scipy.special import eval_legendre, jv
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import cross_val_predict, StratifiedKFold
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        lo, bo = [0, 1, 2, 3], [0, 1, 2]
        vv = np.array([_deg(ph[k] - (hph[k] if np.isfinite(hph[k]) else 0.0)) if np.isfinite(ph[k]) else 0.0 for k in range(n)])
        def feats(ks, kap):
            F = []
            for k in ks:
                r = rows[k]; b = [eval_legendre(l, r["x"]) for l in lo] + [jv(m, kap * r["hr"]) for m in bo]; v = math.radians(vv[k])
                F.append([bk * f for bk in b for f in (math.cos(v), math.sin(v), 1.0)])
            return np.array(F)
        bits = np.zeros(n, int); accs = {}; coeffs = {"legendre_orders": lo, "bessel_orders": bo, "chips": {}}
        for c in range(1, 5):
            kc = [k for k in range(n) if rows[k]["chip"] == c]; L = [k for k in kc if lab[k] >= 0]; y = lab[L]
            if len(L) < 10 or min((y == 0).sum(), (y == 1).sum()) < 4: accs[c] = "too few references"; continue
            cv = StratifiedKFold(n_splits=min(5, int(min((y == 0).sum(), (y == 1).sum()))), shuffle=True, random_state=5); best = None
            for kap in (2, 5, 10):
                X = feats(L, kap)
                for C in (0.03, 0.1, 0.3, 1.0):
                    a = float(np.mean(cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000)), X, y, cv=cv) == y))
                    if best is None or a > best[0]: best = (a, kap, C)
            a, kap, C = best; m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000)).fit(feats(L, kap), y)
            bits[kc] = m.predict(feats(kc, kap)); accs[c] = f"{a:.2f} (kappa {kap}, C {C}, cross-validated)"
            sc, lr = m.named_steps["standardscaler"], m.named_steps["logisticregression"]
            coeffs["chips"][str(c)] = {"kappa": kap, "C": C, "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(), "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0]), "cv_acc": a}
        out["R4 Legendre-Bessel history (fitted on references)"] = (bits, accs)
        if lb_frozen:
            bits = np.zeros(n, int); accs = {}
            for c in range(1, 5):
                q = lb_frozen["chips"].get(str(c))
                if not q: accs[c] = "no frozen coefficients"; continue
                kc = [k for k in range(n) if rows[k]["chip"] == c]; X = (feats(kc, q["kappa"]) - np.array(q["mean"])) / np.array(q["scale"])
                bits[kc] = ((X @ np.array(q["coef"]) + q["intercept"]) > 0).astype(int)
                L = [j for j, k in enumerate(kc) if lab[k] >= 0]; accs[c] = f"{np.mean(bits[np.array(kc)[L]] == lab[np.array(kc)[L]]):.2f} on this run's references (no refit)" if L else "–"
            out["R5 Legendre-Bessel, coefficients frozen from an earlier run"] = (bits, accs)
        out["_lb_coefficients"] = coeffs
    except Exception as e:
        out["_lb_error"] = repr(e)
    return out


def rotation_tables(shots):
    """continuous rotation: per chip and gate, own-line phase step per operation, real vs sham; cumulative vs op count."""
    rows = []
    for s in shots:
        for k, o in enumerate(s["ops"]):
            c, sl = T1.q_to_cs(o["q"]); rows.append({"kind": s["kind"], "real": s["real"], "chip": c, "slot": sl, "gate": o["gate"], "dphi": o["dphi"], "ph_edge": o.get("ph_edge", NAN)})
    tab = []
    for c in range(1, 5):
        for gate in sorted({r["gate"] for r in rows}):
            a = [r["dphi"] for r in rows if r["chip"] == c and r["gate"] == gate and r["real"]]
            b = [r["dphi"] for r in rows if r["chip"] == c and r["gate"] == gate and not r["real"]]
            if len(a) < 3: continue
            ma, Ra, na = _circ(a); mb, Rb, nb = _circ(b); dd, pp = (G.circ_test(a, b, 2000) if len(b) >= 3 else (NAN, NAN))
            tab.append({"chip": c, "gate": gate, "real_mean_deg": math.degrees(ma), "real_R": Ra, "n_real": na, "sham_mean_deg": math.degrees(mb) if mb == mb else NAN,
                        "sham_R": Rb, "n_sham": nb, "diff_deg": dd, "p": pp})
    fire = []
    for c in range(1, 5):
        for sl in range(N_SLOTS):
            v = [r["ph_edge"] for r in rows if r["chip"] == c and r["slot"] == sl]
            m, R, k = _circ(v)
            if k: fire.append({"chip": c, "slot": sl, "intended_deg": T1.slot_phase(c, sl), "achieved_deg": math.degrees(m), "R": R, "n": k})
    cumu = {}
    for s in shots:
        if s["kind"] not in ("cal", "ref", "real", "sham"): continue
        seen = {}
        for o in s["ops"]:
            seen[o["q"]] = seen.get(o["q"], 0) + 1; key = ("real" if s["real"] else "sham", T1.q_to_cs(o["q"])[0], seen[o["q"]])
            cumu.setdefault(key, []).append(o["cum"])
    cum = [{"arm": a, "chip": c, "op": k, "mean_deg": math.degrees(_circ(v)[0]), "R": _circ(v)[1], "n": len(v)} for (a, c, k), v in sorted(cumu.items()) if len(v) >= 3]
    return tab, fire, cum
