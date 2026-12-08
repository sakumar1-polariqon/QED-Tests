#
# PolariQon Executor Interface
#
# Implements the QED-C 'executor' intercept so every benchmark circuit is routed to
# the PolariQon device (or its control software) instead of a Qiskit backend.
# Pattern follows bluequbit_executor.py / fire_opal_executor.py in this folder.
#
# Contract (called once per circuit by qedclib.qiskit.execute):
#     run(qc, backend_name, backend, shots=100, **exec_options) -> object with get_counts()
#
# Counts must be a dict of bitstring -> integer, e.g. {"0101": 37, "1010": 63},
# bit ordering = Qiskit convention (little-endian: rightmost char is qubit 0).
#

import time

verbose = False


class PolariQonResult(object):
    """Minimal Result wrapper the benchmarks expect (get_counts(qc) + exec_time)."""

    def __init__(self, counts, exec_time=0.0):
        self.counts = counts
        self.exec_time = exec_time

    def get_counts(self, qc=None):
        return self.counts


def polariqon_run(qc, shots):
    """
    >>> REPLACE THIS BODY with the call into PolariQon's control stack. <<<

    Input:  qc    - qiskit.QuantumCircuit (already transpiled if transpilation is on)
            shots - number of repetitions requested
    Output: dict  - {bitstring: count}

    Suggested path: export the circuit (qc.qasm() / qiskit.qasm3.dumps(qc), or walk
    qc.data for (gate, qubits, params)), hand it to the OSC-44 / dashboard driver,
    collect the per-shot readout bitstrings, and tally them here.
    """
    raise NotImplementedError("Wire polariqon_run() to the PolariQon control stack")


def run(qc, backend_name, backend, shots=100, **kwargs):
    if verbose:
        print(f"  ... executing {qc.name} ({qc.num_qubits} qubits) on PolariQon, shots={shots}")

    ts = time.time()
    counts = polariqon_run(qc, shots)
    exec_time = time.time() - ts

    return PolariQonResult(counts, exec_time)
