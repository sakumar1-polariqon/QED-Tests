// sketch_BK1_r11.ino - PolariQon "Black device" controller, native ESP32 GPIO (no MCP23017), readout on the ESP32's own ADC1.
//   r11: GCAP — one continuous capture spanning a gate, for phase / frequency / amplitude / beat analysis of each chip's
//        oscillation across the pulse (r10 + this command only; nothing new at boot):
//        GCAP <LINE[+LINE]|WAIT> <width_us> <gap_us> <k> <chA> <chB|-1> <pre_ms> <post_ms> <period_us> <phase_deg|-1>
//        samples chA (and chB in the same frame) every period_us; after pre_ms fires k pulses of width_us with gap_us
//        between them; if phase_deg >= 0 the first pulse waits for the next oscillation spike on chA and then
//        phase_deg/360 of the oscillation period measured during pre (falls back to unlocked after 6 ms without a spike);
//        keeps sampling for post_ms after the last pulse. Reply: "C <frames> <nch> <chA> <chB> <period_us> <dt_us> <locked>
//        <osc_period_us> <n_edges> <edge frames...>", then the raw 12-bit samples packed 2 per 4 base64 characters
//        (frame-interleaved A,B), 64 characters per line, then "OK GCAP". Buffer: 16384 samples.
//   r10: SYNC readout. Every pickup carries a ~2.4 kHz relaxation waveform (~3 Vpp) from the chip side; a plain average of
//        rtcEspAvg samples leaves ~100-150 mV of it per READ. With SYNC ON, each ESP read waits for a rising spike of that
//        waveform (mV rising through 3000) and then averages all samples up to the P-th following spike = exactly P whole
//        periods from a fixed phase, so the oscillation averages out. Falls back to a plain average if no spike is seen in 4 ms.
//        SYNC ON|OFF [<periods>]  (persisted; default ON, 24 periods ~ 10 ms). Also BURST frames now carry the true micros()
//        time of each frame (r9 assumed the requested rate; four analogRead calls take ~165 us, so 8 kS/s was really ~6 kS/s).
//   r9: same as r8 but WITHOUT the legacy ADC driver header. On core 3.x that header conflicts with the
//       new one-shot driver used by analogReadMilliVolts and the IDF aborts in a startup constructor -> r6/r7/r8 boot loop.
//       Fast capture now uses the core's analogRead() (raw 12-bit counts).
//   r8: r5 + three on-demand commands:
//       SPECTRUM <ch> <ms>        one channel, raw analogRead as fast as the core allows (~15-30 kS/s), <= 400 ms / 16384 samples,
//                                 streamed after capture as "S <fs_hz> <n>" then 16 raw counts per line, then "OK SPECTRUM"
//       BURST [<hz> <pre_ms> <post_ms>]   set the edge-locked burst (default 2000 Hz/channel, 50 ms pre, 300 ms post)
//       <LINE> PULSE <us> BURST   4-channel burst around the edge: "BURST ..." header, "B <t_ms> <c0> <c1> <c2> <c3>" lines (raw
//                                 counts, t relative to the rising edge), then OK <cmd>
//       CPU 80|160|240            change the CPU clock now (not persisted; boot stays at the default)
//   r5: all four readout channels on native ESP32 ADC1 pins: Ch0 = GPIO35, Ch1 = GPIO34, Ch2 = GPIO39, Ch3 = GPIO36 (all input-only).
//   r5: all four readout channels on native ESP32 ADC1 pins: Ch0 = GPIO35, Ch1 = GPIO34, Ch2 = GPIO39, Ch3 = GPIO36 (all input-only).
//       The ADS1115 is no longer required; if one is still on the I2C bus it is detected and any channel can be pointed back at it
//       with SRC <ch> ADS. READ reports all four channels in TRUE volts (0 .. ~3.1 V, unipolar). GAIN/RATE only affect ADS channels.
//   r4: SRC <ch> ADS | SRC <ch> ESP <gpio>   choose the source of readout channel ch (0..3). r5 default: 35, 34, 39, 36.
//       Persists across watchdog/software resets (RTC memory). SRC alone prints the table. ESPAVG <n> sets samples averaged per ESP read (default 16).
//       ESP32 channels are read with analogReadMilliVolts (factory-calibrated, 11 dB attenuation, ~0 .. 3.1 V) and reported in TRUE volts
//       in READ (the ADS1115 channels keep the raw x 78.125 uV convention). ESP32 ADC is UNIPOLAR: negative swings read as 0 ("FLOOR"),
//       inputs above ~3.1 V read full scale ("SAT+"), and anything above 3.6 V damages the pin - the chip node sees ~600 V spikes, so
//       a GPIO35 input must sit behind an HV-rated divider plus clamp (Schottky to 3V3 and GND) and a series resistor. ADC1 pins only
//       (32..39); 32 (GATE4) and 33 (IR4) are output lines here, so use 34, 35, 36 or 39 (input-only, no pull-ups).
// Command protocol identical to FR-1 r19 so the existing Python scripts (syscheck, gate_test*, pulse_train, discharge_test,
// readout_audit, event_rate) run unchanged; the banner starts "BK-1 r11" and syscheck recognises it.
//
// Pin table as given 2026-10-31 (TO BE CONFIRMED with WALK):
//   GATE1 17  GATE2 19  GATE3 26  GATE4 32     LASER1 4  LASER2 5  LASER3 14  LASER4 25     IR1 16  IR2 18  IR3 27  IR4 33
//   Note: GPIO 5 and 14 are ESP32 strapping/clock-out pins and may glitch briefly at reset; GPIO 32/33 are output-capable.
//
// Commands
//   WALK                         each line HIGH for 1 s in turn (others LOW), printing which; watch lasers/IR, scope the gates
//   HI <gpio> | LO <gpio>        drive any GPIO directly (pin confirmation)
//   PINS                         print the line -> GPIO table;  PIN <LINE> <gpio> remaps a line at runtime (resets on reboot)
//   LASERn ON|OFF  GATEn HIGH|LOW  IRn ON|OFF   (n = 1..4)   static control; GATE "HIGH" = GPIO high unless INVERT
//   INVERT <LINE> ON|OFF         polarity per line (default all true polarity on this device)
//   READ                         one 4-channel ADS1115 reading, "ADC Measurements (V): Ch0: x, ..." (78.125 uV per raw count,
//                                the FR-1 unit convention, so the Python level thresholds are unchanged)
//   RATE 8|16|32|64|128|250|475|860   ADS1115 data rate (default 128)
//   GAIN 16|8|4|2|1|0                 PGA gain (0 = 2/3). Full-scale: 16 -> +/-256 mV (default), 8 -> 512 mV, 4 -> 1.024 V, 2 -> 2.048 V,
//                                     1 -> 4.096 V, 2/3 -> 6.144 V (inputs must stay below VDD+0.3 V regardless). READ keeps the 78.125 uV
//                                     unit convention at every gain (raw counts are what the scripts recover); use VOLTS for real volts.
//   VOLTS                        one 4-channel reading in TRUE volts at the current gain, with the raw counts and saturation flags
//   (boot) SURVEY                the boot text also prints a VOLTS line taken at GAIN 1 before switching to GAIN 16, so the real input
//                                voltages are on record every reset; SURVEY repeats it on demand
//   <LINE> PULSE <us> [READ n] [PRE n] [DURING]
//   <LINE> PULSES <us> <gap_us> <n> [READ n] [PRE n] [DURING]
//        LINE = GATE1..4 LASER1..4 IR1..4 | GATES (GATE1+GATE2) | LASERS (LASER1+LASER2) | IRS (IR1+IR2)
//               | ALLGATES | ALLLASERS | WAIT (no line: timing only)
//        pairs/groups switch in the same clock cycle via the GPIO set/clear registers
//   INIT                         re-initialise the ADC (no expander on this device; kept for script compatibility)
//   r3: hardware task watchdog (core default, ~5 s) - a hung loop resets the board instead of leaving it silent; the chosen GAIN and
//       RATE survive that reset (RTC memory) so a script's readout does not silently return to gain 16; reset reason printed at boot.
#include <Wire.h>
#include <Adafruit_ADS1X15.h>
#include "soc/gpio_reg.h"
#include <esp_task_wdt.h>
#include <esp_system.h>
extern int rtcSrc[4];
void linesWrite(const int* ids, int n, bool on);
int burstRate = 2000, burstPreMs = 50, burstPostMs = 300;
static uint16_t capBuf[16384];
static uint32_t tBuf[4096];
void spectrum(int ch, int ms) {
  if (ch < 0 || ch > 3 || rtcSrc[ch] < 0) { Serial.println("ERR SPECTRUM (channel must be an ESP pin)"); return; }
  int pin = rtcSrc[ch]; analogReadResolution(12);
  ms = constrain(ms, 10, 400); uint32_t n = 0; uint32_t t0 = micros();
  while (n < 16384 && (uint32_t)(micros() - t0) < (uint32_t)ms * 1000UL) { capBuf[n++] = analogRead(pin); if ((n & 2047) == 0) esp_task_wdt_reset(); }
  uint32_t dt = micros() - t0; float fs = n * 1e6f / dt;
  Serial.print("S "); Serial.print(fs, 1); Serial.print(" "); Serial.println(n);
  for (uint32_t i = 0; i < n; i++) { Serial.print(capBuf[i]); Serial.print((i % 16 == 15 || i == n - 1) ? '\n' : ' '); if ((i & 1023) == 0) esp_task_wdt_reset(); }
  Serial.println("OK SPECTRUM");
}
void burstPulse(const int* ids, int n_ids, uint32_t us) {
  int pin[4]; analogReadResolution(12);
  for (int c = 0; c < 4; c++) pin[c] = rtcSrc[c] >= 0 ? rtcSrc[c] : 35;
  uint32_t period = 1000000UL / (uint32_t)burstRate;
  uint32_t nPre = (uint32_t)burstPreMs * 1000UL / period, nPost = ((uint32_t)burstPostMs * 1000UL + us) / period;
  if (nPre < 1) nPre = 1; if ((nPre + nPost) * 4 > 16384) nPost = 16384 / 4 - nPre;
  uint32_t idx = 0; uint32_t tNext = micros();
  for (uint32_t k = 0; k < nPre; k++) { while ((int32_t)(micros() - tNext) < 0) {} tNext += period; uint32_t f = idx % nPre; tBuf[f] = micros(); for (int c = 0; c < 4; c++) capBuf[f * 4 + c] = analogRead(pin[c]); idx++; if ((k & 255) == 0) esp_task_wdt_reset(); }
  uint32_t tEdge = micros(); if (n_ids) linesWrite(ids, n_ids, true);
  uint32_t base = nPre * 4; bool released = false;
  for (uint32_t k = 0; k < nPost; k++) {
    while ((int32_t)(micros() - tNext) < 0) {} tNext += period;
    if (!released && (uint32_t)(micros() - tEdge) >= us) { if (n_ids) linesWrite(ids, n_ids, false); released = true; }
    tBuf[nPre + k] = micros(); for (int c = 0; c < 4; c++) capBuf[base + k * 4 + c] = analogRead(pin[c]);
    if ((k & 255) == 0) esp_task_wdt_reset();
  }
  if (!released && n_ids) linesWrite(ids, n_ids, false);
  Serial.print("BURST "); Serial.print(burstRate); Serial.print(" Hz pre "); Serial.print(nPre); Serial.print(" post "); Serial.print(nPost); Serial.print(" pulse_us "); Serial.println(us);
  uint32_t start = idx % nPre;
  for (uint32_t k = 0; k < nPre; k++) { uint32_t f = (start + k) % nPre; float t = (float)((int32_t)(tBuf[f] - tEdge)) / 1000.0f;
    Serial.print("B "); Serial.print(t, 2); for (int c = 0; c < 4; c++) { Serial.print(' '); Serial.print(capBuf[f * 4 + c]); } Serial.println(); if ((k & 255) == 0) esp_task_wdt_reset(); }
  for (uint32_t k = 0; k < nPost; k++) { float t = (float)((int32_t)(tBuf[nPre + k] - tEdge)) / 1000.0f;
    Serial.print("B "); Serial.print(t, 2); for (int c = 0; c < 4; c++) { Serial.print(' '); Serial.print(capBuf[base + k * 4 + c]); } Serial.println(); if ((k & 255) == 0) esp_task_wdt_reset(); }
}
RTC_DATA_ATTR int rtcGain = 16;      // persists across software/watchdog resets (not across power-off)
RTC_DATA_ATTR int rtcRate = 128;

Adafruit_ADS1115 ads;
bool adsOk = false;
RTC_DATA_ATTR int rtcSrc[4] = { 35, 34, 39, 36 };   // per readout channel: ESP32 ADC1 GPIO number, or -1 = ADS1115 input Ch
RTC_DATA_ATTR int rtcEspAvg = 16;                   // samples averaged per ESP32 read (SYNC OFF)
RTC_DATA_ATTR int rtcSync = 1;                      // 1 = synchronous whole-period averaging
RTC_DATA_ATTR int rtcSyncPer = 24;                  // periods averaged per read when SYNC ON
const float ESP_SAT_MV = 3100.0f, ESP_FLOOR_MV = 5.0f;
bool espPinAllowed(int p) { return p == 34 || p == 35 || p == 36 || p == 39 || p == 32 || p == 33; }   // ADC1 only
bool pinIsOutputLine(int p);
void espSetup() {
  analogReadResolution(12);
  for (int c = 0; c < 4; c++) if (rtcSrc[c] >= 0) { pinMode(rtcSrc[c], INPUT); analogSetPinAttenuation(rtcSrc[c], ADC_11db); }
}
float espReadPlain(int pin) { uint32_t acc = 0; int n = constrain(rtcEspAvg, 1, 256); for (int k = 0; k < n; k++) acc += analogReadMilliVolts(pin); return (float)acc / n; }
void syncValidate() { if (rtcSync != 0 && rtcSync != 1) rtcSync = 1; if (rtcSyncPer < 1 || rtcSyncPer > 200) rtcSyncPer = 24; }   // RTC values survive re-flash as garbage
float espReadMv(int pin) {
  syncValidate(); if (rtcSync != 1) return espReadPlain(pin);
  int P = constrain(rtcSyncPer, 1, 200); uint32_t t0 = micros(); int prev = analogReadMilliVolts(pin);
  while ((uint32_t)(micros() - t0) < 4000) { int v = analogReadMilliVolts(pin); if (prev < 2600 && v >= 3000) break; prev = v; }
  if ((uint32_t)(micros() - t0) >= 4000) return espReadPlain(pin);
  uint32_t acc = 0, n = 0; int spikes = 0; prev = 3000; t0 = micros();
  while (spikes < P && (uint32_t)(micros() - t0) < 120000) {
    int v = analogReadMilliVolts(pin);
    if (prev < 2600 && v >= 3000) { spikes++; if (spikes >= P) break; }
    acc += v; n++; prev = v;
  }
  return n ? (float)acc / n : espReadPlain(pin);
}
// unified 4-channel read: volts[] in reporting units (ADS: raw*78.125uV convention; ESP: true volts), raw[] native counts/mV
void readAll(float* volts, int32_t* raw, bool* isEsp) {
  for (uint8_t c = 0; c < 4; c++) {
    if (rtcSrc[c] >= 0) { float mv = espReadMv(rtcSrc[c]); volts[c] = mv / 1000.0f; raw[c] = (int32_t)(mv + 0.5f); isEsp[c] = true; }
    else { int16_t v = adsOk ? ads.readADC_SingleEnded(c) : 0; volts[c] = v * 0.000078125f; raw[c] = v; isEsp[c] = false; }
  }
}
void printSrc() {
  Serial.print("SRC:"); for (int c = 0; c < 4; c++) { Serial.print(" Ch"); Serial.print(c); Serial.print("=");
    if (rtcSrc[c] >= 0) { Serial.print("ESP"); Serial.print(rtcSrc[c]); } else Serial.print("ADS"); }
  syncValidate(); Serial.print("  ESPAVG "); Serial.print(rtcEspAvg); Serial.print("  SYNC "); Serial.print(rtcSync == 1 ? "ON" : "OFF"); Serial.print(" periods "); Serial.println(rtcSyncPer);
}
const float VOLTS_PER_LSB = 0.000078125f;     // FR-1 unit convention (reported volts = raw * 78.125 uV)
int gainCode = 16;                              // 16,8,4,2,1,0(=2/3)
float trueLSB() { switch (gainCode) { case 16: return 7.8125e-6f; case 8: return 15.625e-6f; case 4: return 31.25e-6f; case 2: return 62.5e-6f; case 1: return 125e-6f; default: return 187.5e-6f; } }
bool setGainCode(int g) {
  adsGain_t ag; switch (g) { case 16: ag = GAIN_SIXTEEN; break; case 8: ag = GAIN_EIGHT; break; case 4: ag = GAIN_FOUR; break; case 2: ag = GAIN_TWO; break;
                             case 1: ag = GAIN_ONE; break; case 0: ag = GAIN_TWOTHIRDS; break; default: return false; }
  gainCode = g; rtcGain = g; if (adsOk) ads.setGain(ag); return true;
}
void printVolts(const char* tag) {
  float vv[4]; int32_t rw[4]; bool esp[4]; readAll(vv, rw, esp);
  Serial.print(tag); Serial.print("VOLTS (gain "); Serial.print(gainCode == 0 ? "2/3" : String(gainCode)); Serial.print(", FS +/-");
  Serial.print(trueLSB() * 32768.0f, 3); Serial.print(" V):");
  for (int c = 0; c < 4; c++) {
    Serial.print(" Ch"); Serial.print(c); Serial.print(" ");
    if (esp[c]) { Serial.print(vv[c], 5); Serial.print(" V (ESP"); Serial.print(rtcSrc[c]); Serial.print(" mV "); Serial.print(rw[c]);
                  if (rw[c] >= ESP_SAT_MV) Serial.print(" SAT+"); else if (rw[c] <= ESP_FLOOR_MV) Serial.print(" FLOOR"); Serial.print(")"); }
    else { Serial.print(rw[c] * trueLSB(), 5); Serial.print(" V (raw "); Serial.print(rw[c]);
           if (rw[c] >= 32700) Serial.print(" SAT+"); else if (rw[c] <= -32700) Serial.print(" SAT-"); Serial.print(")"); }
    if (c < 3) Serial.print(",");
  }
  Serial.println();
}
void survey() {           // real input voltages (ADS channels at gain 1, ESP channels as-is), then back to the working gain
  int keep = gainCode; setGainCode(1); delay(20); printVolts("SURVEY "); setGainCode(keep);
}

const int NL = 12;
const char* NAMES[NL] = {"GATE1", "GATE2", "GATE3", "GATE4", "LASER1", "LASER2", "LASER3", "LASER4", "IR1", "IR2", "IR3", "IR4"};
int PINS_[NL]         = { 17,      19,      26,      32,      4,        5,        14,       25,       16,    18,    27,    33   };
bool inv[NL]          = { false, false, false, false, false, false, false, false, false, false, false, false };

int idx(const String& n) { for (int i = 0; i < NL; i++) if (n == NAMES[i]) return i; return -1; }

void gpioSet(uint32_t lo, uint32_t hi, bool on) {   // same-cycle set/clear for pins <32 (lo mask) and 32-39 (hi mask, bit = pin-32)
  if (on) { if (lo) REG_WRITE(GPIO_OUT_W1TS_REG, lo); if (hi) REG_WRITE(GPIO_OUT1_W1TS_REG, hi); }
  else    { if (lo) REG_WRITE(GPIO_OUT_W1TC_REG, lo); if (hi) REG_WRITE(GPIO_OUT1_W1TC_REG, hi); }
}
void addMask(int pin, bool level, uint32_t& sLo, uint32_t& sHi, uint32_t& cLo, uint32_t& cHi) {
  if (level) { if (pin < 32) sLo |= 1u << pin; else sHi |= 1u << (pin - 32); }
  else       { if (pin < 32) cLo |= 1u << pin; else cHi |= 1u << (pin - 32); }
}
// drive a set of line indices to logical "on"/"off" simultaneously (polarity applied per line)
void linesWrite(const int* ids, int n, bool on) {
  uint32_t sLo = 0, sHi = 0, cLo = 0, cHi = 0;
  for (int k = 0; k < n; k++) { int i = ids[k]; bool lv = inv[i] ? !on : on; addMask(PINS_[i], lv, sLo, sHi, cLo, cHi); }
  if (sLo) REG_WRITE(GPIO_OUT_W1TS_REG, sLo); if (sHi) REG_WRITE(GPIO_OUT1_W1TS_REG, sHi);
  if (cLo) REG_WRITE(GPIO_OUT_W1TC_REG, cLo); if (cHi) REG_WRITE(GPIO_OUT1_W1TC_REG, cHi);
}
void lineWrite(int i, bool on) { linesWrite(&i, 1, on); }

// group resolution: returns number of indices written into ids, 0 for WAIT, -1 unknown
int groupOf(const String& name, int* ids) {
  if (name == "WAIT") return 0;
  if (name == "GATES")     { ids[0] = 0; ids[1] = 1; return 2; }
  if (name == "LASERS")    { ids[0] = 4; ids[1] = 5; return 2; }
  if (name == "IRS")       { ids[0] = 8; ids[1] = 9; return 2; }
  if (name == "ALLGATES")  { for (int i = 0; i < 4; i++) ids[i] = i; return 4; }
  if (name == "ALLLASERS") { for (int i = 0; i < 4; i++) ids[i] = 4 + i; return 4; }
  int i = idx(name); if (i < 0) return -1; ids[0] = i; return 1;
}

void printReading(const char* pfx) {
  esp_task_wdt_reset();
  float vv[4]; int32_t rw[4]; bool esp[4]; readAll(vv, rw, esp);
  Serial.print(pfx); Serial.print("ADC Measurements (V): Ch0: "); Serial.print(vv[0], 6);
  Serial.print(", Ch1: "); Serial.print(vv[1], 6); Serial.print(", Ch2: "); Serial.print(vv[2], 6);
  Serial.print(", Ch3: "); Serial.println(vv[3], 6);
}

bool pinIsOutputLine(int p) { for (int i = 0; i < NL; i++) if (PINS_[i] == p) return true; return false; }
bool duringReads = false;
void holdFor(uint32_t t0, uint32_t us, const char* tag) {   // wait `us` from t0, sampling if duringReads
  if (duringReads) {
    while ((uint32_t)(micros() - t0) < us) {
      uint32_t tr = micros(); char buf[32];
      snprintf(buf, sizeof(buf), "%s T-%.1fms ", tag, (us - (tr - t0)) / 1000.0f); printReading(buf);
    }
  } else { while ((uint32_t)(micros() - t0) < us) { esp_task_wdt_reset(); if (us - (micros() - t0) > 2000) delay(1); } }
}


// ---------------- r11: GCAP ----------------
static const char B64C[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
void emitB64(const uint16_t* v, uint32_t n) {
  char line[72]; int lp = 0;
  for (uint32_t i = 0; i < n; i += 2) {
    uint32_t a = v[i] & 0xFFF, b = (i + 1 < n) ? (v[i + 1] & 0xFFF) : 0;
    uint32_t w = (a << 12) | b;
    line[lp++] = B64C[(w >> 18) & 63]; line[lp++] = B64C[(w >> 12) & 63]; line[lp++] = B64C[(w >> 6) & 63]; line[lp++] = B64C[w & 63];
    if (lp >= 64) { line[lp] = 0; Serial.println(line); lp = 0; esp_task_wdt_reset(); }
  }
  if (lp) { line[lp] = 0; Serial.println(line); }
}
void handleGcap(const String& c) {
  String tok[12]; int nt = 0; String s = c;
  while (nt < 12) { s.trim(); if (!s.length()) break; int sp = s.indexOf(' '); if (sp < 0) { tok[nt++] = s; break; } tok[nt++] = s.substring(0, sp); s = s.substring(sp + 1); }
  if (nt != 11) { Serial.println("ERR " + c); return; }
  int ids[8]; int n_ids = 0; String lines = tok[1];
  if (lines != "WAIT") {
    int st = 0;
    while (st < (int)lines.length()) {
      int pl = lines.indexOf('+', st); String nm = (pl < 0) ? lines.substring(st) : lines.substring(st, pl);
      int tmp[4]; int g = groupOf(nm, tmp);
      if (g < 0 || n_ids + g > 8) { Serial.println("ERR " + c); return; }
      for (int q = 0; q < g; q++) ids[n_ids++] = tmp[q];
      if (pl < 0) break; st = pl + 1;
    }
  }
  long width = tok[2].toInt(), gap = tok[3].toInt(), k = tok[4].toInt();
  int chA = tok[5].toInt(), chB = tok[6].toInt();
  long preMs = tok[7].toInt(), postMs = tok[8].toInt(), per = tok[9].toInt(), ph = tok[10].toInt();
  if (width < 50 || width > 2000000 || gap < 0 || gap > 2000000 || k < 1 || k > 16 || chA < 0 || chA > 3 || chB > 3 || per < 60 || per > 2000 || preMs < 5 || preMs > 2000 || postMs < 5 || postMs > 2000 || ph > 359) { Serial.println("ERR " + c); return; }
  if (rtcSrc[chA] < 0 || (chB >= 0 && rtcSrc[chB] < 0)) { Serial.println("ERR GCAP (channels must be ESP pins)"); return; }
  int pA = rtcSrc[chA], pB = (chB >= 0) ? rtcSrc[chB] : -1; uint32_t nch = (chB >= 0) ? 2 : 1;
  analogReadResolution(12);
  uint32_t maxFrames = 16384 / nch;
  uint64_t needUs = (uint64_t)preMs * 1000 + (uint64_t)k * width + (uint64_t)(k - 1) * gap + (uint64_t)postMs * 1000 + 30000;
  uint32_t needFrames = (uint32_t)(needUs / (uint32_t)per);
  if (needFrames > maxFrames) { Serial.println("ERR GCAP too long for buffer (" + String(needFrames) + " > " + String(maxFrames) + " frames)"); return; }
  uint32_t edges[34]; int ne = 0;
  const uint16_t HI_ = 3960, LO_ = 3430; uint16_t prevA = 4095;
  uint32_t nSp = 0, firstSpF = 0, lastSpF = 0, oscPeriodUs = 0;
  int state = 0; bool on = false, locked = false; long pulseI = 0;
  uint32_t nf = 0, t0 = micros(), tNext = t0, preEnd = t0 + (uint32_t)preMs * 1000, tFire = 0, tState = 0, tPostEnd = 0, tLast = t0;
  while (true) {
    while ((int32_t)(micros() - tNext) < 0) {}
    uint32_t now = micros(); tLast = now; tNext += (uint32_t)per;
    uint16_t a = analogRead(pA); capBuf[nf * nch] = a;
    if (nch == 2) capBuf[nf * nch + 1] = analogRead(pB);
    bool spike = (prevA < LO_ && a >= HI_); prevA = a;
    if (state == 0) {
      if (spike) { if (nSp == 0) firstSpF = nf; lastSpF = nf; nSp++; }
      if ((int32_t)(now - preEnd) >= 0) {
        if (nSp >= 3) oscPeriodUs = (uint32_t)((uint64_t)(lastSpF - firstSpF) * (uint32_t)per / (nSp - 1));
        if (ph >= 0 && oscPeriodUs > 0) { state = 1; tState = now; } else { state = 3; tFire = now; }
      }
    } else if (state == 1) {
      if (spike) { locked = true; state = 2; tFire = now + (uint32_t)((uint64_t)oscPeriodUs * (uint32_t)ph / 360); }
      else if ((uint32_t)(now - tState) > 6000) { state = 3; tFire = now; }
    } else if (state == 2) {
      if ((int32_t)(now - tFire) >= 0) state = 3;
    }
    if (state == 3) {
      if (!on && pulseI < k && (int32_t)(now - tFire) >= 0) {
        if (n_ids) linesWrite(ids, n_ids, true); on = true; if (ne < 34) edges[ne++] = nf; tFire = now + (uint32_t)width;
      } else if (on && (int32_t)(now - tFire) >= 0) {
        if (n_ids) linesWrite(ids, n_ids, false); on = false; if (ne < 34) edges[ne++] = nf; pulseI++; tFire = now + (uint32_t)gap;
        if (pulseI >= k) { state = 4; tPostEnd = now + (uint32_t)postMs * 1000; }
      }
    }
    nf++;
    if (state == 4 && (int32_t)(now - tPostEnd) >= 0) break;
    if (nf >= maxFrames) break;
    if ((nf & 511) == 0) esp_task_wdt_reset();
  }
  if (on && n_ids) linesWrite(ids, n_ids, false);
  uint32_t dtUs = tLast - t0;
  Serial.print("C "); Serial.print(nf); Serial.print(' '); Serial.print(nch); Serial.print(' '); Serial.print(chA); Serial.print(' '); Serial.print(chB);
  Serial.print(' '); Serial.print(per); Serial.print(' '); Serial.print(dtUs); Serial.print(' '); Serial.print(locked ? 1 : 0); Serial.print(' '); Serial.print(oscPeriodUs);
  Serial.print(' '); Serial.print(ne); for (int i = 0; i < ne; i++) { Serial.print(' '); Serial.print(edges[i]); } Serial.println();
  emitB64(capBuf, nf * nch);
  Serial.println("OK GCAP");
}

bool handlePulse(const String& cmd) {
  int s1 = cmd.indexOf(' '); if (s1 < 0) return false;
  String name = cmd.substring(0, s1); String rest = cmd.substring(s1 + 1); rest.trim();
  bool multi = rest.startsWith("PULSES "); if (!multi && !rest.startsWith("PULSE ")) return false;
  int ids[4]; int n_ids = groupOf(name, ids);
  if (n_ids < 0) { Serial.println("ERR " + cmd); return true; }
  rest = rest.substring(multi ? 7 : 6); rest.trim();
  if (!multi && rest.indexOf("BURST") >= 0) { long us = rest.toInt(); if (us <= 0 || us > 2000000) { Serial.println("ERR " + cmd); return true; }
    burstPulse(ids, n_ids, (uint32_t)us); Serial.println("OK " + cmd); return true; }
  duringReads = rest.indexOf("DURING") >= 0; if (duringReads) { int d = rest.indexOf("DURING"); rest = rest.substring(0, d) + rest.substring(d + 6); rest.trim(); }
  long nread = 0, npre = 0;
  int pr = rest.indexOf("PRE"); if (pr >= 0) { npre = rest.substring(pr + 3).toInt(); rest = rest.substring(0, pr); rest.trim(); npre = constrain(npre, 0, 200); }
  int r = rest.indexOf("READ"); if (r >= 0) { nread = rest.substring(r + 4).toInt(); rest = rest.substring(0, r); rest.trim(); nread = constrain(nread, 1, 200); }
  long us = rest.toInt(), gap = 0, n = 1;
  if (multi) { int a = rest.indexOf(' '), b = rest.indexOf(' ', a + 1); if (a < 0 || b < 0) { Serial.println("ERR " + cmd); return true; }
               gap = rest.substring(a + 1, b).toInt(); n = rest.substring(b + 1).toInt(); }
  if (us <= 0 || us > 10000000 || n < 1 || n > 10000) { Serial.println("ERR " + cmd); return true; }
  for (long k = 0; k < npre; k++) { char buf[16]; snprintf(buf, sizeof(buf), "PRE%ld ", k); printReading(buf); }
  for (long i = 0; i < n; i++) {
    uint32_t t0 = micros(); if (n_ids) linesWrite(ids, n_ids, true);
    holdFor(t0, (uint32_t)us, "DUR");
    if (n_ids) linesWrite(ids, n_ids, false);
    if (i + 1 < n && gap > 0) {
      uint32_t g0 = micros();
      if (duringReads) { while ((uint32_t)(micros() - g0) < (uint32_t)gap) { char buf[24]; snprintf(buf, sizeof(buf), "GAP%ld T+%.1fms ", i, (micros() - g0) / 1000.0f); printReading(buf); } }
      else { if (gap <= 2000) delayMicroseconds(gap); else { uint32_t g1 = millis(); while (millis() - g1 < gap / 1000) { esp_task_wdt_reset(); delay(1); } } }
    }
  }
  uint32_t tEnd = micros();
  for (long k = 0; k < nread; k++) { char buf[24]; snprintf(buf, sizeof(buf), "T+%.1fms ", (micros() - tEnd) / 1000.0f); printReading(buf); }
  Serial.println("OK " + cmd);
  return true;
}

void initADC() {
  adsOk = ads.begin();
  if (adsOk) { setGainCode(rtcGain); Serial.print("ADS1115 OK (gain "); Serial.print(rtcGain == 0 ? "2/3" : String(rtcGain)); Serial.println(")"); } else Serial.println("ADS1115 not present (fine on r5: all channels on ESP32 ADC1 unless SRC <ch> ADS is used)");
}

void setup() {
  Serial.begin(115200); delay(1000);
  esp_reset_reason_t rr = esp_reset_reason();
  Serial.print("reset reason: "); Serial.println(rr == ESP_RST_POWERON ? "power-on" : rr == ESP_RST_TASK_WDT || rr == ESP_RST_WDT || rr == ESP_RST_INT_WDT ? "WATCHDOG" : rr == ESP_RST_SW ? "software" : rr == ESP_RST_BROWNOUT ? "BROWNOUT" : "other");
  esp_task_wdt_add(NULL);      // register the main loop with the core's task watchdog (default ~5 s); a hung loop resets the board
  for (int i = 0; i < NL; i++) { pinMode(PINS_[i], OUTPUT); lineWrite(i, false); }
  Wire.begin(); Wire.setClock(100000);
  Serial.println("I2C scan:");
  for (uint8_t a = 1; a < 127; a++) { Wire.beginTransmission(a); if (Wire.endTransmission() == 0) { Serial.print("  found 0x"); Serial.println(a, HEX); } }
  initADC();
  espSetup(); printSrc();
  if (adsOk && rtcRate != 128) { String rc = "RATE " + String(rtcRate); /* re-apply persisted rate */
    if (rtcRate == 250) ads.setDataRate(RATE_ADS1115_250SPS); else if (rtcRate == 475) ads.setDataRate(RATE_ADS1115_475SPS); else if (rtcRate == 860) ads.setDataRate(RATE_ADS1115_860SPS);
    else if (rtcRate == 64) ads.setDataRate(RATE_ADS1115_64SPS); else if (rtcRate == 32) ads.setDataRate(RATE_ADS1115_32SPS); else if (rtcRate == 16) ads.setDataRate(RATE_ADS1115_16SPS); else if (rtcRate == 8) ads.setDataRate(RATE_ADS1115_8SPS);
    Serial.println(rc + " SPS (restored)"); }
  survey();
  Serial.println("MCP23017 OK (none on this device - native GPIO lines)");   // keeps syscheck r17+ happy; see syscheck for the BK path
  Serial.println("BK-1 r11 (Black device, native GPIO, ESP32 ADC1 readout; +SPECTRUM/BURST/CPU on demand). Setup complete. Commands: GCAP <LINE[+LINE]|WAIT> <width_us> <gap_us> <k> <chA> <chB|-1> <pre_ms> <post_ms> <period_us> <phase_deg|-1>, SYNC ON|OFF [<periods>], SPECTRUM <ch> <ms>, BURST [<hz> <pre_ms> <post_ms>], <LINE> PULSE <us> BURST, CPU 80|160|240, SRC [<ch> ADS|ESP <gpio>], ESPAVG <n>, NOISE, WALK, HI <gpio>, LO <gpio>, PINS, PIN <LINE> <gpio>, INVERT <LINE> ON|OFF, LASERn ON|OFF, GATEn HIGH|LOW, IRn ON|OFF, READ, VOLTS, SURVEY, GAIN <g>, RATE <sps>, <LINE|GATES|LASERS|IRS|ALLGATES|ALLLASERS|WAIT> PULSE <us> [READ n] [PRE n] [DURING], ... PULSES <us> <gap_us> <n>, INIT");
}

void loop() {
  esp_task_wdt_reset();
  if (!Serial.available()) return;
  String c = Serial.readStringUntil('\n'); c.trim(); if (!c.length()) return;
  if (c == "READ") { printReading(""); return; }
  if (c == "VOLTS") { printVolts(""); return; }
  if (c == "SRC") { printSrc(); return; }
  if (c.startsWith("SRC ")) {           // SRC <ch> ADS | SRC <ch> ESP <gpio>
    int ch = c.substring(4, 5).toInt(); String rest = c.substring(5); rest.trim();
    if (ch < 0 || ch > 3) { Serial.println("ERR " + c); return; }
    if (rest == "ADS") { rtcSrc[ch] = -1; printSrc(); return; }
    if (rest.startsWith("ESP")) { int p = rest.substring(3).toInt();
      if (!espPinAllowed(p)) { Serial.println("ERR " + c + " (ADC1 pins only: 34 35 36 39)"); return; }
      if (pinIsOutputLine(p)) { Serial.println("ERR " + c + " (GPIO is an output line, see PINS)"); return; }
      rtcSrc[ch] = p; espSetup(); printSrc(); return; }
    Serial.println("ERR " + c); return; }
  if (c.startsWith("SPECTRUM")) { int a = c.indexOf(' '), b = c.indexOf(' ', a + 1); int ch = c.substring(a + 1, b < 0 ? c.length() : b).toInt(); int ms = b < 0 ? 200 : c.substring(b + 1).toInt(); spectrum(ch, ms); return; }
  if (c.startsWith("BURST")) { int a = c.indexOf(' '); if (a > 0) { int r, p, q; if (sscanf(c.c_str() + a + 1, "%d %d %d", &r, &p, &q) == 3) { burstRate = constrain(r, 200, 8000); burstPreMs = constrain(p, 0, 500); burstPostMs = constrain(q, 10, 2000); } }
    Serial.println("BURST " + String(burstRate) + " Hz, pre " + String(burstPreMs) + " ms, post " + String(burstPostMs) + " ms"); return; }
  if (c.startsWith("CPU")) { int m = c.substring(3).toInt(); if (m == 80 || m == 160 || m == 240) { setCpuFrequencyMhz(m); Serial.println("CPU " + String(getCpuFrequencyMhz()) + " MHz"); } else Serial.println("ERR " + c); return; }
  if (c == "NOISE") {                 // 100 READs per channel: mean and std in mV, to set thresholds
    float sum[4] = {0, 0, 0, 0}, sq[4] = {0, 0, 0, 0}; const int N = 100;
    for (int k = 0; k < N; k++) { float vv[4]; int32_t rw[4]; bool esp[4]; readAll(vv, rw, esp); for (int ch = 0; ch < 4; ch++) { sum[ch] += vv[ch]; sq[ch] += vv[ch] * vv[ch]; } esp_task_wdt_reset(); }
    Serial.print("NOISE (100 reads, mV):");
    for (int ch = 0; ch < 4; ch++) { float m = sum[ch] / N, v = sq[ch] / N - m * m; if (v < 0) v = 0;
      Serial.print(" Ch"); Serial.print(ch); Serial.print(" mean "); Serial.print(m * 1000.0f, 2); Serial.print(" sd "); Serial.print(sqrtf(v) * 1000.0f, 2); if (ch < 3) Serial.print(","); }
    Serial.println(); return; }
  if (c.startsWith("SYNC")) { String r = c.substring(4); r.trim(); if (r.startsWith("ON")) { rtcSync = 1; int p = r.substring(2).toInt(); if (p >= 1 && p <= 200) rtcSyncPer = p; } else if (r.startsWith("OFF")) rtcSync = 0; else if (r.length()) { Serial.println("ERR " + c); return; } printSrc(); return; }
  if (c.startsWith("ESPAVG")) { int n = c.substring(6).toInt(); if (n < 1 || n > 256) { Serial.println("ERR " + c); return; } rtcEspAvg = n; printSrc(); return; }
  if (c == "SURVEY") { survey(); return; }
  if (c.startsWith("GAIN")) { String a = c.substring(4); a.trim(); int g = (a == "2/3") ? 0 : a.toInt();
    if (!setGainCode(g)) { Serial.println("ERR " + c); return; }
    Serial.print("GAIN "); Serial.print(g == 0 ? "2/3" : String(g)); Serial.print(" (FS +/-"); Serial.print(trueLSB() * 32768.0f, 3); Serial.print(" V, true LSB "); Serial.print(trueLSB() * 1e6, 4); Serial.println(" uV)"); return; }
  if (c.startsWith("GCAP ")) { handleGcap(c); return; }
  if (handlePulse(c)) return;
  if (c == "PINS") { Serial.print("GPIO pins:"); for (int i = 0; i < NL; i++) { Serial.print(i ? ", " : " "); Serial.print(NAMES[i]); Serial.print(" "); Serial.print(PINS_[i]); if (inv[i]) Serial.print("(inv)"); } Serial.println(); return; }
  if (c == "WALK") {
    for (int i = 0; i < NL; i++) {
      for (int j = 0; j < NL; j++) lineWrite(j, j == i);
      Serial.print("WALK "); Serial.print(NAMES[i]); Serial.print(" (GPIO "); Serial.print(PINS_[i]); Serial.println(") HIGH for 1 s");
      for (int q = 0; q < 10; q++) { esp_task_wdt_reset(); delay(100); }
    }
    for (int j = 0; j < NL; j++) lineWrite(j, false); Serial.println("WALK done, all LOW"); return;
  }
  if (c.startsWith("HI ") || c.startsWith("LO ")) { int p = c.substring(3).toInt(); if (p < 0 || p > 39) { Serial.println("ERR " + c); return; }
    pinMode(p, OUTPUT); digitalWrite(p, c.startsWith("HI") ? HIGH : LOW); Serial.println((c.startsWith("HI") ? "GPIO HIGH " : "GPIO LOW ") + String(p)); return; }
  if (c.startsWith("PIN ")) { int sp = c.indexOf(' ', 4); String ln = c.substring(4, sp < 0 ? c.length() : sp); ln.trim(); int i = idx(ln); int p = sp < 0 ? -1 : c.substring(sp + 1).toInt();
    if (i < 0 || p < 0 || p > 39) { Serial.println("ERR " + c); return; } lineWrite(i, false); PINS_[i] = p; pinMode(p, OUTPUT); lineWrite(i, false); Serial.println("PIN " + ln + " = GPIO " + String(p)); return; }
  if (c.startsWith("INVERT ")) { int sp = c.indexOf(' ', 7); String ln = c.substring(7, sp < 0 ? c.length() : sp); ln.trim(); int i = idx(ln);
    if (i < 0) { Serial.println("ERR " + c); return; } inv[i] = c.endsWith("ON"); lineWrite(i, false); Serial.println("INVERT " + ln + (inv[i] ? " ON" : " OFF")); return; }
  if (c.startsWith("RATE")) { int r = c.substring(4).toInt();
    if (!adsOk) { Serial.println("ERR no ADC"); return; }
    if (r == 128) ads.setDataRate(RATE_ADS1115_128SPS); else if (r == 250) ads.setDataRate(RATE_ADS1115_250SPS); else if (r == 475) ads.setDataRate(RATE_ADS1115_475SPS);
    else if (r == 860) ads.setDataRate(RATE_ADS1115_860SPS); else if (r == 64) ads.setDataRate(RATE_ADS1115_64SPS); else if (r == 32) ads.setDataRate(RATE_ADS1115_32SPS);
    else if (r == 16) ads.setDataRate(RATE_ADS1115_16SPS); else if (r == 8) ads.setDataRate(RATE_ADS1115_8SPS); else { Serial.println("ERR " + c); return; }
    rtcRate = r; Serial.println("RATE " + String(r) + " SPS"); return; }
  if (c == "INIT") { initADC(); espSetup(); printSrc(); Serial.println("MCP23017 OK (none on this device - native GPIO lines)"); return; }
  // static line commands: <NAME> ON|OFF|HIGH|LOW
  int sp = c.indexOf(' ');
  if (sp > 0) { String ln = c.substring(0, sp), st = c.substring(sp + 1); st.trim(); int i = idx(ln);
    if (i >= 0 && (st == "ON" || st == "HIGH" || st == "OFF" || st == "LOW")) { bool on = (st == "ON" || st == "HIGH"); lineWrite(i, on);
      if (ln.startsWith("GATE")) Serial.println("Gate " + ln.substring(4) + (on ? " set to HIGH." : " set to LOW."));
      else if (ln.startsWith("LASER")) Serial.println("Laser " + ln.substring(5) + (on ? " turned ON." : " turned OFF."));
      else Serial.println("IR " + ln.substring(2) + (on ? " turned ON." : " turned OFF.")); return; } }
  Serial.println("Invalid command.");
}
