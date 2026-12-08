"""
Firmware-timed sampled pulses for the Black device (sketch_BK1_r5):
    <LINE> PULSE <us> PRE p READ r DURING
returns the firmware's PRE / DUR / T+ sample lines until "OK".

Every sample is kept with its tag and firmware timestamp so the readout can be
edge-locked (response in a window after the edge vs the readings just before it) and
charge-compensated (the pre-edge level is logged with every pulse).

Dry-run simulator: an emitter model with the pickups' observed idle scatter scaled down,
a per-edge level response on the pulsed chip (fast rise, 0.15 s decay, small opposite
swing), additive over pulses, so the calibration/decision code is exercised end to end.
"""
import math
import random
import re
import time

RX = re.compile(r"(?:T\+([\d.]+)ms |PRE(\d+) |DUR T-([\d.]+)ms |GAP(\d+) T\+([\d.]+)ms )?ADC Measurements \(V\): "
                r"Ch0:\s*([-\d.]+), Ch1:\s*([-\d.]+), Ch2:\s*([-\d.]+), Ch3:\s*([-\d.]+)")

SAMPLE_S = 0.037      # measured firmware read spacing at ESPAVG 16 (~43 ms) / ESPAVG 4 (~25 ms); used for time estimates only


def parse_line(ln):
    """-> (tag, t_ms, [ch0..ch3]) or None. tag in pre/dur/post/gap; t_ms relative to the edge
    (negative = before the pulse ends for DUR, positive after the last edge for post)."""
    m = RX.search(ln)
    if not m:
        return None
    g = m.groups()
    vals = [float(x) for x in g[5:9]]
    if g[1] is not None:
        return ("pre", None, vals)
    if g[2] is not None:
        return ("dur", -float(g[2]), vals)
    if g[3] is not None:
        return ("gap", float(g[4]), vals)
    if g[0] is not None:
        return ("post", float(g[0]), vals)
    return ("read", None, vals)


class Simulator:
    """Minimal emitter model for --dry-run. State per chip: level offset that each edge on that
    chip's GATE line kicks up by `kick` V and that relaxes with tau; lasers kick the chip's level down."""
    def __init__(self, lines_to_chip, idle=(2.40, 2.33, 2.35, 2.59), noise=0.015, kick=0.03, tau=1.5, seed=1):
        self.rng = random.Random(seed)
        self.idle, self.noise, self.kick, self.tau = idle, noise, kick, tau
        self.off = [0.0, 0.0, 0.0, 0.0]
        self.t = 0.0
        self.lines_to_chip = lines_to_chip
        self.n = 1

    def _relax(self, dt):
        self.off = [o * math.exp(-dt / self.tau) for o in self.off]
        self.t += dt

    def _sample(self):
        return [self.idle[c] + self.off[c] + self.rng.gauss(0, self.noise) for c in range(4)]

    def run(self, lines, us, pre, nread, during, espavg=4):
        dt = 0.012 + 0.0035 * espavg
        out = []
        for k in range(pre):
            self._relax(dt); out.append(("pre", None, self._sample()))
        t0 = self.t
        # edge: deposit kick on the pulsed chips
        for ln in lines:
            c = self.lines_to_chip.get(ln)
            if c is not None:
                self.off[c] += self.kick if ln.startswith("GATE") else -0.5 * self.kick
        if during:
            while self.t - t0 < us / 1e6:
                self._relax(dt); out.append(("dur", -(us / 1e6 - (self.t - t0)) * 1000, self._sample()))
        else:
            self._relax(us / 1e6)
        t1 = self.t
        for k in range(nread):
            self._relax(dt); out.append(("post", (self.t - t1) * 1000, self._sample()))
        return out


def capture(dev, cmd, dur_s, extra_lines=0):
    """Send a sampled PULSE command and collect its sample lines until OK. Returns (samples, raw_tail)."""
    ser = dev.ser
    ser.reset_input_buffer()
    ser.write((cmd + "\n").encode())
    rows, raw = [], []
    t0 = time.time()
    budget = dur_s + extra_lines * 0.06 + 4.0
    ok = False
    while time.time() - t0 < budget:
        ln = ser.readline().decode(errors="ignore").strip()
        if not ln:
            continue
        if len(raw) < 4:
            raw.append(ln)
        if ln.startswith("OK"):
            ok = True
            break
        if ln.startswith("ERR") or ln.startswith("Invalid"):
            raise RuntimeError(f"firmware rejected '{cmd}': {ln}")
        p = parse_line(ln)
        if p:
            rows.append(p)
    if not ok:
        raise RuntimeError(f"no OK after '{cmd}' within {budget:.1f} s ({len(rows)} samples)")
    return rows
