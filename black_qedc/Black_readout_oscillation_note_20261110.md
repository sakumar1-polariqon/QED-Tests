# Black device readout: the ~2.4 kHz pickup oscillation (found 2026-11-10, session 20261110_193824_noise)

## Headline — run executed as designed
System check passed (19 steps) before any capture. Firmware BK-1 r9 (r5 + on-demand SPECTRUM/BURST/CPU; the r6/r7/r8 boot loops were the legacy
`driver/adc.h` header conflicting with the core's one-shot ADC driver, not the hardware). Raw single-channel captures at 23.9 kS/s (15.4 kS/s at CPU 80),
WAIT-hold scatter and edge-locked 4-channel bursts were taken under four conditions: CPU 240 MHz, CPU 80 MHz, PC on battery, pickup leads moved.

## What every pickup carries
| pickup | tone | rms | samples at 3.1 V rail | waveform |
|---|---|---|---|---|
| ch0 (GPIO35) | 2375 Hz (+4750 Hz) | 823 mV | 25 % | spike to rail, drop to 0, ramp 1.6→1.3 V, repeat every ~10 samples |
| ch1 (GPIO34) | 2360 Hz (+4720 Hz) | 808 mV | 20 % | same |
| ch2 (GPIO39) | 2400 Hz (+4800 Hz) | 813 mV | 16 % | same |
| ch3 (GPIO36, op-amp) | 2465 Hz (+4925 Hz) | 488 mV | 27 % | same, smaller |

Unchanged (frequency and amplitude) at CPU 80 vs 240 MHz, on battery vs mains, with the leads moved; the tone stayed put while the sample rate
changed 23.9→15.4 kS/s, so it is a real ~2.4 kHz component, not an alias. Four distinct frequencies = four independent oscillators, one per
pickup/chip. 85 % of the noise power is at ≥2 kHz; <10 % lies below 100 Hz where the gate effects live. True peaks exceed the 3.1 V rail (clipping).

## What it explains (applied to the gate-firing dataset 20261110_185445_gatefire, ESPAVG 16)
| quantity | predicted from the raw waveform alone | measured in the dataset |
|---|---|---|
| per-READ sd, ESPAVG 16 | 304 / 276 / 289 / 203 mV | 259 / 261 / 249 / 151 mV |
| WAIT window-mean sd (12 pre reads) | ≈ 260/√12 ≈ 75 mV | 77 / 72 / 61 / 28 mV |
| ESPAVG 4 per-sample scatter (earlier sessions) | 530 / 515 / 510 / 325 mV | ≈ 480 mV |

The whole scatter floor of every Black session to date is this oscillation sampled at random phase. The mean is the correct window estimator
(median/trimmed mean are worse: WAIT sd 90–105 mV vs 61–77 mV) and the phase is random per READ, so the stored data cannot be cleaned further
offline; the gate/laser own-pickup shifts stay at −40…+23 mV with SE 10–30 mV, |d'| ≤ 0.7, under every estimator. Gate and laser edges do not
start, stop or re-phase the oscillation in the 2 kS/s bursts (pre/during/after means move <100 mV, same as WAIT).

## Where it comes from — to be settled with three SPECTRUM 0 200 captures
(a) each chip's HV node relaxation-oscillating (charge builds, breaks down, dumps — a continuous ~2.4 kHz self-discharge);
(b) each chip's HV feed / boost module switching at ~2.4 kHz; (c) the clamp+divider in front of each ADC pin oscillating by itself.
Test: HV/chip supply ON, HV OFF, ch0 pickup lead lifted at the chip end. Tone gone with HV off → (a)/(b); survives HV off → (c);
gone with the lead lifted → it arrives from the chip node, not the front end.

## Filter policy from now on
1. Acquisition: ESPAVG 256 (firmware maximum, ≈11 ms per READ) is the default in black_config.json and in every Black script. Predicted per-READ sd falls to
   120 / 91 / 143 / 21 mV (from 304/276/289/203 at ESPAVG 16); averaging alone cannot go much further because the oscillator jitters
   (sd ∝ ~1/√k, 45 mV at 42 ms), and longer reads lose the 20 ms gate window.
2. Hardware (recommended, decided by the source test): RC low-pass at each ADC pin after the divider/clamp, 100 kΩ series + 0.47 µF to GND
   (−3 dB ≈ 3 Hz). Removes the tone and the clipping before the ADC; the slow level the protocol scores is untouched. Do this only if the
   source is (b) or (c); if it is (a) the oscillation is the chip's own signal and should be measured, not removed.
3. Per-pulse fit on bursts: `BURST 8000 50 300` then `<LINE> PULSE <us> BURST` (8 kS/s/channel, no aliasing). Fit frequency, amplitude and
   phase of the sawtooth per pulse and subtract; the residual is the gate signal, and the fitted frequency/amplitude per pulse is a second
   readout — if the chip is the oscillator, a gate may show as a frequency shift that no level statistic sees.
4. Every report keeps the side-by-side: conventional reading (instrumental oscillation of the front end) vs the device reading (a continuous
   self-discharge of the stored charge at each chip); the data above fit both until the source test is done.
