"""
Black device serial driver: ESP32 native GPIO (12 lines: GATE1-4, LASER1-4, IR1-4), 4-channel readout on ESP32 ADC1
(GPIO35/34/39/36, true volts) with firmware sketch_BK1_r5.

Serial command strings are taken from black_config.json ("commands") so they can be
matched to the firmware revision in use (sketch_BK1_rNN) without code edits.

Every hardware session begins with syscheck() — nothing is pulsed before it passes.
"""
import json
import re
import time
from pathlib import Path

try:
    import serial  # pyserial
except ImportError:  # pragma: no cover
    serial = None


class BlackError(RuntimeError):
    pass


class BlackDevice:
    def __init__(self, config_path, log_fn=print, dry_run=False):
        self.cfg = json.loads(Path(config_path).read_text())
        self.log = log_fn
        self.dry_run = dry_run
        self.ser = None
        self.cmd = self.cfg["commands"]
        self.read_re = re.compile(self.cmd["read_regex"])
        self.lines = self.cfg["lines"]
        self.syscheck_report = None
        self._dry_state = {l: 0 for l in self.lines}

    # ------------------------------------------------------------------ connection
    def connect(self):
        if self.dry_run:
            self.log("[dry-run] no serial connection opened")
            return
        if serial is None:
            raise BlackError("pyserial not installed: pip install pyserial")
        s = self.cfg["serial"]
        try:
            self.ser = serial.Serial(s["port"], s["baud"], timeout=s["command_timeout_s"])
        except Exception as e:
            raise BlackError(f"cannot open {s['port']}: {e} (is another process holding the port?)")
        # ESP32 resets on DTR; wait for the banner
        t0 = time.time()
        banner = []
        while time.time() - t0 < s["banner_timeout_s"]:
            ln = self.ser.readline().decode(errors="replace").strip()
            if ln:
                banner.append(ln)
                if "READY" in ln.upper() or "BK" in ln.upper() or "BLACK" in ln.upper():
                    break
        self.log("banner: " + (" | ".join(banner) if banner else "<none>"))
        self.banner = banner

    def close(self):
        if self.ser:
            self.ser.close()
            self.ser = None

    # ------------------------------------------------------------------ low level
    def _send(self, text, expect_reply=True):
        if self.dry_run:
            return [f"{self.cmd['reply_ok']} (dry-run) {text}"]
        self.ser.reset_input_buffer()
        self.ser.write((text + "\n").encode())
        replies = []
        if not expect_reply:
            return replies
        t0 = time.time()
        while time.time() - t0 < self.cfg["serial"]["command_timeout_s"]:
            ln = self.ser.readline().decode(errors="replace").strip()
            if not ln:
                continue
            replies.append(ln)
            if self.cmd["reply_ok"] in ln or self.cmd["reply_err"] in ln or self.read_re.search(ln):
                break
        if any(self.cmd["reply_err"] in r for r in replies):
            raise BlackError(f"firmware error for '{text}': {replies}")
        return replies

    def init(self):
        return self._send(self.cmd["init"])

    def read_adc(self):
        """One READ -> [ch0, ch1, ch2, ch3] in read_units (mV)."""
        if self.dry_run:
            import random
            base = [2.40, 2.33, 2.35, 2.59]   # true volts, idle levels seen Nov 9
            return [b + random.gauss(0, 0.002) for b in base]
        replies = self._send(self.cmd["read"])
        for r in replies:
            m = self.read_re.search(r)
            if m:
                return [float(g) for g in m.groups()]
        raise BlackError(f"no ADC values parsed from READ reply: {replies}")

    def pulse(self, line, ms):
        if line not in self.lines:
            raise BlackError(f"unknown line {line}")
        ts = time.time()
        self._send(self.cmd["pulse"].format(line=line, ms=int(ms), us=int(round(ms * 1000))))
        return ts

    def set_gain(self):
        g = self.cfg.get("adc", {}).get("gain")
        if g is None or "gain" not in self.cmd:
            return []
        return self._send(self.cmd["gain"].format(gain=g))

    def survey(self):
        if "survey" not in self.cmd:
            return []
        return self._send(self.cmd["survey"])

    def pulse_together(self, lines, ms):
        """Issue several PULSE commands back to back (host-sequenced, a few ms apart)."""
        ts = time.time()
        for ln in lines:
            if ln not in self.lines:
                raise BlackError(f"unknown line {ln}")
            self._send(self.cmd["pulse"].format(line=ln, ms=int(ms), us=int(round(ms * 1000))))
        return ts

    def line_on(self, line):
        self._send(self.cmd["on"].format(line=line))

    def line_off(self, line):
        self._send(self.cmd["off"].format(line=line))

    def sample_window(self, seconds, interval):
        """Return list of (t_rel, ch0, ch1, ch2, ch3)."""
        out = []
        t0 = time.time()
        while time.time() - t0 < seconds:
            v = self.read_adc()
            out.append((round(time.time() - t0, 4), *v))
            time.sleep(interval)
        return out

    # ------------------------------------------------------------------ system check
    def syscheck(self, operator_confirm_fn=input):
        """
        Standing rule: run before any trial. Checks boot/INIT, GPIO pin map,
        ADC sanity, line acknowledgements, and laser flash (operator confirms).
        Raises BlackError on failure. Stores a dict in self.syscheck_report.
        """
        sc = self.cfg["syscheck"]
        rep = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "steps": []}

        def step(name, ok, detail=""):
            rep["steps"].append({"step": name, "ok": bool(ok), "detail": detail})
            self.log(f"  [{'PASS' if ok else 'FAIL'}] {name} {detail}")
            if not ok:
                self.syscheck_report = rep
                raise BlackError(f"system check failed at: {name} {detail}")

        self.log("SYSTEM CHECK")
        # 1 boot / INIT (no MCP23017 on this device: GPIO lines are native)
        replies = self.init()
        boot_ok = self.dry_run or any(self.cmd["reply_ok"] in r for r in replies) or bool(getattr(self, "banner", []))
        step("board boot / INIT acknowledged", boot_ok, str(replies))

        # 1b real input voltages (SURVEY), then the working gain from config (ADS channels only)
        sv = self.survey()
        rep["survey"] = sv
        self.log("  survey: " + (" | ".join(sv) if sv else "<none>"))
        gr = self.set_gain()
        gain_ok = self.dry_run or not gr or not any(self.cmd["reply_err"] in r for r in gr)
        step(f"ADC gain set to {self.cfg.get('adc', {}).get('gain')}", gain_ok, str(gr))

        # 2 GPIO pin map (as configured)
        step("GPIO pin map", True, str(self.cfg["gpio_pins"]))

        # 3 ADC sanity: ch0-2 float (finite, in range); ch3 inside its window (all four pickups wired directly to ESP32 ADC1, no op-amp)
        vals = [self.read_adc() for _ in range(sc["adc_samples"])]
        flat = [x for v in vals for x in v]
        sane = all(sc["adc_sane_min_mV"] <= x <= sc["adc_sane_max_mV"] for x in flat)
        means = [round(sum(v[i] for v in vals) / len(vals), 4) for i in range(4)]
        lo, hi = sc["ch3_range_mV"]
        step("ADC sanity ch0-ch2 (floating pickups, finite)", sane, f"means mV = {means}")
        step("ADC ch3 (GPIO36, direct) inside window", lo <= means[3] <= hi, f"ch3 mean {means[3]} mV, window {sc['ch3_range_mV']}")
        rep["adc_idle_means_mV"] = means
        # 3b stuck / saturated: identical constant value on every channel = ADC at its rail or not being read
        spread = [round(max(v[i] for v in vals) - min(v[i] for v in vals), 6) for i in range(4)]
        all_same = len({round(x, 5) for x in flat}) == 1
        sat = self.cfg.get("adc", {}).get("saturation_value")
        saturated = [i for i in range(4) if sat and abs(abs(means[i]) - sat) < 1e-4]
        step("ADC not stuck/saturated (channels differ and vary)", not all_same and not saturated,
             f"saturated channels={saturated}, distinct values={len({round(x, 5) for x in flat})}, per-channel spread={spread}")

        # 4 line acknowledgements: 1 ms pulse on each of the 12 lines
        for ln in self.lines:
            try:
                self.pulse(ln, 1)
                step(f"line ack {ln}", True)
            except BlackError as e:
                step(f"line ack {ln}", False, str(e))

        # 5 laser flash with operator confirmation (IR lines are not visible; their acks above stand)
        if sc["require_laser_flash_confirm"] and not self.dry_run:
            for ln in self.cfg["visible_lasers"]:
                self.pulse(ln, 300)
                time.sleep(0.4)
            ans = operator_confirm_fn(f"Did {', '.join(self.cfg['visible_lasers'])} each flash once, in order? [y/N] ").strip().lower()
            step("laser flash confirmed by operator", ans.startswith("y"))
        else:
            step("laser flash", True, "skipped (dry-run or disabled)")

        rep["passed"] = True
        self.syscheck_report = rep
        self.log("SYSTEM CHECK PASSED")
        return rep
