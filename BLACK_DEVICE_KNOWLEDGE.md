# Black device — complete working record (kept with the code)

Last updated 2026-11-12. This file, `black_qedc/black_knowledge.py` (the same facts in code form, quoted in every report)
and `..\qedc_black\black_history.json` (one entry per session, appended automatically) are the device's memory.
Every new finding goes into all three.

## 1. Hardware
- ESP32, native GPIO (no MCP23017). GATE1-4 = GPIO 17/19/26/32, LASER1-4 = 4/5/14/25, IR1-4 = 16/18/27/33.
- 4 chips (~15 × 15 mm) at the corners of a ~12 × 6 cm rectangle, radiating from their edges; pickups on a plane ~1 cm below.
- Pickups ch0..ch3 = GPIO35/34/39/36, capacitively coupled (plain capacitor), wired **directly** to ESP32 ADC1 — no op-amp in any path.
  Chip k's own pickup is ch(k−1).
- Red laser ~650 nm, ~5 mm spot. Voltage spikes on the chip reach ~600 V.
- Runs on battery: wall power couples 60 Hz through the USB ground.

## 2. Firmware (one revision per folder: `runs\sketch_BK1_rNN\sketch_BK1_rNN.ino`)
| rev | what it added / fixed |
|---|---|
| r4 | per-channel SRC ADS / ESP; ch0 on GPIO35 (ADS1115 saturated at gain 16) |
| r5 | all four channels on ESP32 ADC1; PULSE `<LINE> PULSE <us> READ n PRE n DURING` (READ before PRE) |
| r6–r8 | boot loop: `driver/adc.h` conflicts with the core 3.x one-shot ADC driver — **never include it** |
| r9 | r8 without the legacy header; SPECTRUM / BURST / CPU |
| r10 | `SYNC ON|OFF [periods]` whole-period averaging of the ~2.4 kHz line; true burst timestamps; ESPAVG max 256 |
| r11 | `GCAP <LINE[+LINE]|WAIT> <width_us> <gap_us> <k> <chA> <chB|-1> <pre_ms> <post_ms> <period_us> <phase|-1>` — 8 kS/s capture of 1–2 pickups across the pulse, base64 reply, optional phase lock. Banner "BK-1 r11" |

## 3. What the signal is
- **Four oscillators, one per chip**, ~2.4 kHz relaxation lines, present only with device power (power-off test, Nov 10):
  chip1 ~2366–2377, chip2 ~2351–2361, chip3 ~2386–2400, chip4 ~2453–2463 Hz; order f2 < f1 < f3 < f4.
  Drift 1–2 Hz within a run, 10–14 Hz common shift day to day.
- **Coupling matrix**: every pickup hears all four chips. Diagonal stable; off-diagonal terms moved 2–4× within 55 min on Nov 12
  (chip 1 on ch1 151→407 mV, on ch3 238→54 mV) and changed after a power cycle on Nov 10. Measured at start and end of every v4 run.
- **Beats and intermodulation**: fi − fj (f4 − f3 ≈ 63–67 Hz strongest, 200–390 mV on ch2/ch3), 2fi − fj, sums, harmonics to the 4th;
  91.5 % of strong-peak power assigned. Readings: clipping at the 3.1 V rail (16–27 % of samples) vs chip-to-chip injection coupling —
  a 2:1 divider on one pickup would separate them.
- **The beats set the level-read floor**: a 10 ms window keeps 73–185 mV; whole beat periods are best (ch3: 2 periods 9 mV, 3 periods 6 mV).
  In the 44 ms read stream the beat aliases to 3.5–5 Hz.
- **Charge**: the chip stores charge; sham arms read stored charge; responsiveness falls during the day.
- **ESP32 ADC capture order** (found Nov 12): in a two-channel GCAP frame the second-read channel shows its own chip line 1.4–1.7× larger
  (ch0 513 vs 312, ch1 469 vs 289, ch3 274 vs 192 mV). Every capture now uses a fixed order (lower pickup first) in all arms.

## 4. Filter / readout stack (all in the QED-C runner, in this order)
1. System check (boot, pin map, ADC sanity, 12 line acks, laser flash) before any trial.
2. SYNC level reads (24 whole periods), ESPAVG 256 fallback; 48 pre reads before any pulse; 64 final reads.
3. Oscillation capture on four pickups before and after each shot (frequency df, amplitude ar per chip).
4. In-session far-field pattern (whitened PC1 of hold responses) removed → ffres; common mode per read removed → levelcm; amplitude regression → ccar.
5. Stored-charge regression (slope vs pre-window deviation, fitted on WAIT trials).
6. Line-removed DC (LS fit of all lines + beats + mains 60/120/180 Hz) → dcjsum; dccc = dcjsum with its WAIT-fitted stored-charge (pre level) dependence removed; ccar = cc with its WAIT-fitted oscillation-amplitude (ar) dependence removed.
7. **GCAP per pulse** (v4): pre 80 ms / pulse / post 150 ms at 8 kS/s on the pulsed chip's pickup + partner/neighbour; fitted with DC + 4 lines +
   2nd/3rd harmonics + 6 beats + mains; own frequency searched 0.25 Hz then 0.02 Hz; phase jump = θ_post − θ_pre − 2π f̄ (ps − pe).
   Per chip and shot: ph_sum, ph_pp, phproj/phsin (vs leave-one-out X reference), b43_sum/bproj, dfsum, arprod, edgemean (0–50 ms), dcjsum,
   pre/during/post spectra. Self-test recovers planted jumps to 0.4–3°.
8. Rolling chip-line tracking from every capture; coupling matrix start/end; `--power` logged.
9. Calibration: two WAIT null arms (WAIT_A ch0+ch1, WAIT_B ch2+ch3) + X recipe per chip; each chip's rule = the statistic with the largest |d'|
   among 25 (level, phase and regression-filtered domains).
10. Statistics: d' ; circular mean, R, permutation test on the mean resultant; FFT per-bin Welch t on log amplitude with a family-wise threshold
    from 300 label shuffles (never below 4.2); Fisher one-sided for real-vs-sham bit counts.

## 5. Gate map (assigned, to be calibrated)
x = 4 × 20 ms GATE pulses; sx = h = 2; ry = LASER pulses (200 ms); cx = control + target GATE back to back ×2; H·H cancelled at compile; rz dropped (counted).
Calibration program (§7 of the Successful Run package): response curve per line → axis test → composition → two-qubit primitive → write the map.

## 6. Results so far
| when | run | result |
|---|---|---|
| 11-10 19:38 | noise | ~2.4 kHz line traced to the powered chip side |
| 11-10 20:20 | ladder GATE3 | k=8: chip-3 line −0.4 Hz, ×0.993 (d' −1.5); ch2 level sign flip k=1 vs k≥2 (n=6) |
| 11-11 11:38 | full run r10 | level floor 1.6 mV after filters; no own-chip gate effect on level, frequency or amplitude |
| 11-11 16:57 | gate determination | patterns A–F; C, D vanish under charge regression; F survives all filters, not across runs |
| 11-12 FFT | all data | 4 oscillators + beats + intermodulation; beats set the floor; gates change no line, amplitude or beat after/during a hold |
| 11-12 13:51 | QED-C v4 (GCAP), battery, 1,056 captures, 0 failures | real vs sham 12/12 vs 6/12 (p 0.007): BV chip1 edge level 6/6 v 3/6, HS chip2 DC jump 6/6 v 3/6; HS chip1 edge sign flipped vs BV (1/6 real v 5/6 sham on the driven side, p 0.04) — depends on circuit/partner/pulse count; GATE4×4 → chip4 phase −60° (−14°/pulse) p 0.04; BV chip3 real vs sham phase 40° apart p 0.012; chips 1–3 own-line rotation < ~10° per 4 pulses; WAIT phase stable (R 0.86–0.94); capture-order effect found and fixed |

| 11-12 19:56 | gate phase GATE4 k=1,2,4,8 vs matched WAIT (battery, n=12, order fixed) | single pulse −10° (p 0.11; QED-C −14°/pulse); k=2 +1°, k=4 −8° (not separable) — the QED-C −60° for 4 separate pulses 0.8 s apart did not reappear as a 4-pulse train 40 ms apart; k=8 train +41° p 0.001 with chip-4 frequency +0.23 Hz (d' +1.4): phase advance by frequency pull (k=8 pull also on chip 3, Nov 10, −0.4 Hz); FFT: nothing over the family-wise threshold during/post; own-line amplitude ratio 0.96–1.01 with matched order, confirming the QED-C ×0.6–0.7 was the ADC order effect. Line finder fixed (chip 2 had locked onto chip 1) |
| 11-13 15:43 | QED-C v4 repeat (battery, 12+12 shots, calib 10/arm, all fixes) | run complete; rules weaker (d' 0.65-1.06); Nov-12 real/sham separation not repeated (BV 4/12 v 6/12, HS chip2 8/12 v 8/12; HS chip1 7/12 v 2/12 p 0.045); X-vs-WAIT phase none (GATE4 -5 deg p 0.59, per pulse -0.3); circuit FFT real vs sham: no bin over threshold; chip-1 edge by partner keeps Nov-12 signs (with GATE3 -14.5 mV, with GATE2 +7.5 mV, not significant); run 15:43-17:36 (later in the day than Nov 12 13:51) |

Reports: `qedc_black\20261111_113811_full\PolariQon_Black_Successful_Run_20261111_113811.docx`, `PolariQon_Black_Status_Table_20261111.docx`,
`qedc_black\PolariQon_Black_FFT_Patterns_20261112.docx` (§6 = the v4 run), `PolariQon_Black_FFT_Tables_20261112.xlsx`, `PolariQon_Black_AllTests_20261109-11.xlsx`.

Line finding: each chip's line is taken from its OWN pickup and kept ≥ 4 Hz from lines already taken (gcap.session_lines / pick_lines,
used by coupling_matrix and gate_phase_test) — searching only ch2/ch3 let chip 2 lock onto chip 1 on Nov 12 19:56.

## 7. Scripts (repo root = this folder)
| script | purpose |
|---|---|
| `run_qedc_black_v2.py` | QED-C runner, protocol v4 (everything in §4); `--dry-run`, `--power`, `--no-gcap`, `--gcap-pre/post`, `--phase-deg`, `--num_shots`, `--calib_n` |
| `gate_phase_test.py` | 26-arm phase/gate test: pulse count, width, firing phase, laser, composition, two-chip; `--selftest`, `--analyze` |
| `black_qedc\gcap.py` | GCAP capture, fit, phase jump, spectra, coupling matrix, FFT t-test, synthetic captures |
| `black_qedc\black_executor2.py` | program execution, per-pulse GCAP, shot features, real/sham shots |
| `black_qedc\black_calib.py` | in-session calibration, phase references, phase and FFT tables |
| `black_qedc\black_knowledge.py` | facts, prior results, history, combined real-vs-sham, edge-by-context, Excel export |
| `gate_matrix_test.py`, `gate_determination.py`, `noise_source_test.py`, `burst_fit_test.py`, `rotation_ladder.py`, `circuit_seq_test.py`, `black_full_test.py` | earlier tests (Nov 10–11) |

Backups: `*_v2backup`, `*_v3backup`, `black_executor2_v4a.py` (before the capture-order fix), `gate_phase_test_prev.py`.

## 8. Every run produces (session folder `..\qedc_black\<session>`)
`run.log`, `REPORT_<session>.md` (headline first; phase, FFT, coupling, real vs sham per circuit and combined, edge by context, device history,
known facts, side by side), `PolariQon_Black_<session>_tables.xlsx`, `captures.csv` (one row per capture), `calibration.json`,
`calibration_spectra.npz`, `circuits\<id>\{shots.json, counts.json, spectra.npz}`, `coupling.json`, `fft_calibration.png`, `phase_calibration.png`;
and appends to `..\qedc_black\black_history.json`.

## 9. Standing rules
System check first · baseline before any pulse · sham twin per shot, random order · PC on battery · firmware named by revision ·
Windows CMD without trailing comments · report opens with "run executed as designed" and stays open-ended · ways, not verdicts ·
conventional vs device reading side by side (the analysis frame is the conventional one) · do not dismiss non-conforming results ·
Black-only references (not FR-1) · after-effects not required: read at/during the gate · Excel tables + docx with graphs for analysis.

## 10. Open items / next
1. Repeat v4 with `--num_shots 12 --calib_n 10` (capture order fixed): GATE4 rotation, BV chip-3 phase, real/sham separation at n = 12.
2. Chip-1 edge sign by partner line / position (report section "Edge response by pulse context").
3. GATE4 pulse-count law: `gate_phase_test.py` k = 1, 2, 4, 8 and four firing phases.
4. 2:1 divider on one pickup to locate the mixing (clipping vs chip coupling).

## How we got here — Nov 14–15, 2026 (record for building the next devices)
1. Nov 12: per-pulse GCAP capture (r11) + filter stack (line/beat/mains fit, SYNC, far field, charge regression, own-pickup line finder, fixed ADC capture order) -> real vs sham 12/12 vs 6/12 (p 0.007); GATE4 x8 +41 deg (p 0.0005).
2. Nov 14 (retest_suite.py, 20261114_152238_retest): laser held during the gate (Lh:G) -> -7.2 deg per operation on chip 2, same sign at every position. Each operation = one rotation (per-operation analysis built in). Operation memory: a x4 trial shifts the next trial -13 deg (p 0.001); chip 2 builds +0.1 deg per earlier operation (p 0.005). Random interleaving / A-B halves replaced by history-controlled fixed sequences.
3. Nov 15 12:13 (qedc_laser.py, 20261115_121344_qedclaser): laser-primed gates; probe readout frozen with SHA-256 before testing; chip 1 prepared X read on fresh shots +23 deg (p 0.01), 73 % accuracy.
4. Nov 15 14:00-18:13 (p8_suite.py via p8_chain.py; 20261115_140017_p8, _152945_p8, _164936_p8): laser-primed (Lp>G) operations rotate ~0 deg per operation (+1.9 +/- 2.7, +0.1 +/- 1.5 deg over 1,416 ops) -> Lp>G is not the rotating mode. Positive patterns: relaxation after X (chip 2 probe -14 deg at 0.1 s vs +11 deg relaxed, p < 0.001; tau 0.39 s chip 2 frequency, 0.24 s chip 1 amplitude); laser-only 200 ms operation rotates chip 3 by -16 deg/op (p 0.001; add a 200 ms WAIT control); after H + CNOT chip 4's probe differs from the product sequence (p 0.038); chip 1 DC rises under operations, falls under WAIT; lag-1 memory chip 2 r +0.08, chip 3 r -0.14.
5. Analysis rules: keep every shot; model each operation with the ones before it (charge left behind); curve-fit (linear / exponential / sine by AIC); exploratory search on the positive side, with the number of comparisons stated.
6. Next: p9_rotation.py on battery (laser prime + laser held during the gate, X defined by measured rotation, history model of charge build-up, ~10 shots/arm), fixed relaxation block (X then 0.05-2 s), 200 ms WAIT control for the laser-only rotation, ~3.1 kHz chip 1 laser+gate spectral check.
Paper: qedc_black/PolariQon_RoomTemperature_QEDC_Paper_20261114.docx (Santosh Kumar, Shalender Singh).
