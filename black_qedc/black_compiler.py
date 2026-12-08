"""
Compile a Qiskit QuantumCircuit into a Black-device pulse program using gate_map in black_config.json.

Single-qubit recipes are shared ("single") and use {q} = chip number (qubit index + 1).
Two-qubit recipes use {q0} (control chip) and {q1} (target chip).
A "together" group issues its pulses back to back in one op.

Output ops:
    {"op": "pulse", "lines": ["GATE1"], "ms": 20, "gate": "x", "qubits": [0]}
    {"op": "pulse", "lines": ["GATE1", "GATE3"], "ms": 20, "gate": "cx", "qubits": [0, 2]}
    {"op": "wait", "s": 0.2}
    {"op": "virtual_z", "qubit": 0, "angle": 1.57}
    {"op": "measure", "qubit": 0, "clbit": 0}
"""
import math


def _fmt(line, qs):
    chips = [q + 1 for q in qs]
    out = line.replace("{q}", str(chips[0]))
    for i, c in enumerate(chips):
        out = out.replace("{q%d}" % i, str(c))
    return out


def compile_circuit(qc, cfg):
    gm = cfg["gate_map"]
    n_phys = len([k for k in cfg["qubits"] if not k.startswith("_")])
    if qc.num_qubits > n_phys:
        raise ValueError(f"circuit uses {qc.num_qubits} qubits; Black config maps {n_phys}")

    ops, unmapped, counts = [], [], {}
    gap = cfg["timing"]["inter_pulse_gap_s"]
    qidx = {q: i for i, q in enumerate(qc.qubits)}
    cidx = {c: i for i, c in enumerate(qc.clbits)}

    for inst in qc.data:
        name = inst.operation.name.lower()
        qs = [qidx[q] for q in inst.qubits]
        counts[name] = counts.get(name, 0) + 1
        if name == "barrier":
            continue
        if name == "measure":
            ops.append({"op": "measure", "qubit": qs[0], "clbit": cidx[inst.clbits[0]]})
            continue

        table = gm["single"] if len(qs) == 1 else gm.get("two_qubit", {})
        if name not in table:
            unmapped.append({"gate": name, "qubits": qs, "params": [float(p) for p in inst.operation.params]})
            continue

        theta = float(inst.operation.params[0]) if inst.operation.params else None
        for spec in table[name]:
            if spec.get("virtual_z"):
                ops.append({"op": "virtual_z", "qubit": qs[0], "angle": theta if theta is not None else math.pi / 2})
                continue
            if "wait_s" in spec:
                ops.append({"op": "wait", "s": spec["wait_s"]})
                continue
            if "count_per_pi" in spec and theta is not None:
                k = max(1, int(round(abs(theta) / math.pi * spec["count_per_pi"])))
            else:
                k = int(spec.get("count", 1))
            if "together" in spec:
                lines = [_fmt(p["pulse"], qs) for p in spec["together"]]
                ms = spec["together"][0]["ms"]
            else:
                lines, ms = [_fmt(spec["pulse"], qs)], spec["ms"]
            for _ in range(k):
                ops.append({"op": "pulse", "lines": lines, "ms": ms, "gate": name, "qubits": qs})
                ops.append({"op": "wait", "s": gap})

    return {"ops": ops, "unmapped": unmapped, "gate_counts": counts,
            "n_pulses": sum(len(o["lines"]) for o in ops if o["op"] == "pulse")}
