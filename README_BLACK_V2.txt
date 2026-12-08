QED-C on the Black device, protocol v2 (Nov 10, 2026)
======================================================
Applies the FR-1/Black characterisation findings: system check first; baseline before any pulse; every pulse
firmware-timed and sampled through (PRE 4 / DURING / READ 16); charge-compensated level readout with the pre level
logged; envelope (radiation) and edge-sum statistics alongside; in-session calibration (WAIT null vs X recipe per chip)
sets each chip's decision rule and reports d' and cross-talk; a sham twin for every real shot; rotation by pulse
count with H.H cancelled at compile time; optional E1 discharge measurement sets the reset wait.

Files (repo root): run_qedc_black_v2.py; black_qedc\black_capture.py, black_executor2.py, black_calib.py (+ updated
black_config.json, black_driver.py). Firmware: sketch_BK1_r5 (ESP32 ADC1 readout, PULSE ... PRE/READ/DURING).

RUN (PC on battery, CoolTerm closed, flash r5 first)
  python run_qedc_black_v2.py --dry-run                       pipeline check, no hardware (~1 min)
  python run_qedc_black_v2.py --profile quick                 BV, DJ, HS at 2-3 qubits, 6 real + 6 sham shots, calib 6/arm  (~35-45 min)
  python run_qedc_black_v2.py --profile standard              all 7 programs, 2-3 qubits, 8+8 shots, calib 8/arm          (~2-2.5 h)
  python run_qedc_black_v2.py --profile full --e1             all 7, 2-4 qubits, 2 circuits/width, 10+10 shots, E1 first    (~5 h)
  options: --port COM4  --reset 8  --calib_n 10  --num_shots 10  --benchmarks bernstein_vazirani,grovers  --max_qubits 2

WHAT A SHOT IS
  reset wait -> WAIT PULSE 1000 PRE 12 READ 1 (pre window = charge state) -> for each pulse: <LINE> PULSE 20000 PRE 4 READ 16 DURING,
  0.8 s pacing -> WAIT PULSE 1000 PRE 0 READ 16 (final window). Sham twin: same with WAIT for every line, random order.
  Stats per chip: level = mean(final) - mean(pre); env = sd(final)/sd(pre); edgesum = sum of (0-300 ms after edge - its PRE) over the
  chip's own edges. Bit from calibration.json rule (largest |d'| statistic, midpoint threshold, sign).

OUTPUT  ..\qedc_black\<stamp>_v2\
  syscheck.json  calibration.json (rules, d' table, cross-talk, every calibration trial)  e1.json  config_snapshot.json  run.log
  circuits\<id>\ program.json, circuit_original.qasm, circuit_black_native.qasm, raw_samples.csv (every firmware sample with
                 shot/kind/pulse/line/tag/t_ms), shots.json (features, edges, bits per real and sham shot), counts.json (real, sham, ideal)
  benchmarks\<name>\ QED-C DATA-*.json + plots\     REPORT_<stamp>.md (headline, procedure, system check, calibration, real vs sham
                 per circuit with HF(real,ideal) / HF(sham,ideal) / HD(real,sham), edge-locked fingerprints per line, side-by-side)
