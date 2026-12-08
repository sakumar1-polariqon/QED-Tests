# QED-Tests — QED-C benchmarks on the PolariQon Black device

Software to run the QED-C Application-Oriented Benchmarks on PolariQon's room-temperature quantum computer (the
"Black" device, 4 chips), with the full capture-filter stack used in our published runs.

Every run executes as designed in this order: **system check → baseline → calibration → benchmark circuits → report.**
No gate pulse or laser is applied before the baseline (pre-window) readings are taken.

## Contents

| Path | What it is |
|---|---|
| `run_qedc_black_tdm44_v2.py` | Latest runner: QED-C circuits at up to 44 qubits (4 chips × 11 phase slots), GCAP capture + filter stack |
| `run_qedc_black_v2.py` | Protocol-v2 runner (2–4 qubits, real shot + sham twin per shot, in-session calibration); see `README_BLACK_V2.txt` |
| `black_qedc/` | Device layer: serial driver and system check (`black_driver.py`), compiler, capture, executors, TDM engine (`black_tdm.py`, `black_tdm2.py`), GCAP analysis (`gcap.py`), far-field filter (`farfield.py`), calibration, config |
| `antenna_calib.py`, `farfield_check.py` | Pickup/antenna calibration and far-field filter check |
| `burst_fit_test.py`, `gate_phase_test.py` | Gate burst fit and gate phase-jump tests (use `gcap.py`) |
| `firmware/sketch_BK1_r11/sketch_BK1_r11.ino` | ESP32 firmware the runners require (GCAP command) |
| `qedcbench/`, `qedclib/` | QED-C benchmark programs (BV, DJ, HS, QFT, Grover, PE, AE) and execution library — upstream SRI International / QED-C, Apache-2.0 |
| `BLACK_DEVICE_KNOWLEDGE.md` | Operating notes for the device |

## The filter stack

Applied to every capture (`black_qedc/gcap.py`, used by `black_tdm2.py`):

- Each capture spans a gate: pre window → pulse(s) → post window, sampled through the firmware.
- Each window is least-squares fitted with: DC; all four chip lines (the own chip's frequency searched, coarse 0.25 Hz then
  fine 0.02 Hz); their 2nd/3rd harmonics (aliased at the frame rate); the six inter-chip beats; 2×(f4−f3); mains 60/120/180 Hz.
- Line lock at the start of a session and rolling line tracking during it.
- The phase jump of a line is the phase just after the last pulse minus the phase predicted by free running from just before the first pulse.
- `farfield.py` removes the common far-field component across pickups and keeps the local (near-field) part per pickup.
- Readout is charge-compensated: the pre-edge level is logged with every pulse.

## Setup

```bash
python -m pip install -r requirements.txt     # Python 3.10+
```

1. Flash `firmware/sketch_BK1_r11` to the device's ESP32 (Arduino IDE, ESP32 core). Close the Serial Monitor afterwards.
2. Set the serial port in `black_qedc/black_config.json`, or pass `--port COMx`.

## Run (from the repository root)

```bash
# no hardware needed
python run_qedc_black_tdm44_v2.py --plan                                              # circuits, operations, estimated hours
python run_qedc_black_tdm44_v2.py --dry-run --widths 4 --num_shots 1 --calib_pairs 1  # full pipeline on the simulator (~2 min)
python run_qedc_black_v2.py --dry-run --profile quick                                 # protocol-v2 pipeline (~2 min)

# on the device (powered, PC on battery)
python run_qedc_black_tdm44_v2.py --widths 4,22,44 --num_shots 3
python run_qedc_black_v2.py --profile standard
python run_qedc_black_tdm44_v2.py --analyze <session folder>                         # re-run the analysis on a saved session
```

Output goes to `../qedc_black/<stamp>_.../`: `syscheck.json`, calibration, every raw capture, per-circuit counts, the QED-C
metrics files and plots, and `REPORT_<stamp>.md`.

## Licence

`qedcbench/` and `qedclib/` are from the QED-C Application-Oriented Benchmarks
(https://github.com/SRI-International/QC-App-Oriented-Benchmarks), Apache License 2.0 (`LICENSE`). The Black-device layer,
runners, tests and firmware are Copyright © 2026 PolariQon, Inc. All rights reserved.
