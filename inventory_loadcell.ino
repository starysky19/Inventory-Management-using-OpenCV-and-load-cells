/*
  NEXUSTEKFUSION - 4 CHANNEL DIGITAL WEIGHING MACHINE
  ESP32 + 4 × HX711 (Olav Kallhovd HX711_ADC library)

  FIRMWARE v5 — FAST FILTER + PER-CHANNEL SELF-TEST & HEALTH MONITOR
  ------------------------------------------------------------------
  v5 adds (on top of v4's fast adaptive filter):
    * Boot self-test: each channel sampled 25× with no load; reports
      raw spread and classifies as OK / NOISY / NO_SIGNAL before the
      first weighing line is emitted.
    * Runtime HEALTH line every 5 s per channel (raw min/max/spread)
      so you can watch all 4 channels while physically loading them.
    * DIAG command: one-shot snapshot of every channel's filter state.
    * sendWeights() still uses cached lastFiltered[] — no second
      getData() call, so M1 and M4 stay as fresh as M2 and M3.
    * Tare offset is only persisted after tareComplete[ch] for that ch.

  Serial protocol (115200 baud):
    RUN / STOP / ZERO_ALL / TARE,n / SPAN_ZERO,n / SPAN_SET,n,grams
    THRESHOLD,n,grams / GET / DIAG

  Output line format (unchanged):
    MACHINE i: <grams> g,STABLE,<progress%>
    MACHINE i: <grams> g,UNSTABLE,<progress%>

  Added output lines (ignored by the Python GUI, harmless):
    SELFTEST,<ch>,<raw_spread>,<verdict>
    HEALTH,<ch>,<min>,<max>,<spread>,<factor>,<offset>,<verdict>
    DIAG,<ch>,<raw>,<filtered>,<stable>,<progress>,<factor>,<offset>
*/
#include <HX711_ADC.h>
#include <EEPROM.h>
#include <math.h>

/* -------- pin map (unchanged) -------- */
#define DT1 16
#define SCK1 17
#define DT2 18
#define SCK2 19
#define DT3 21
#define SCK3 22
#define DT4 23
#define SCK4 25

HX711_ADC cell1(DT1, SCK1), cell2(DT2, SCK2), cell3(DT3, SCK3), cell4(DT4, SCK4);
HX711_ADC* cells[4] = {&cell1, &cell2, &cell3, &cell4};

/* -------- EEPROM layout (unchanged) -------- */
const int EEPROM_SIZE       = 128;
const int FACTOR_ADDR[4]    = {0, 4, 8, 12};
const int OFFSET_ADDR[4]    = {16, 20, 24, 28};
const int MAGIC_ADDR        = 32;
const int THRESHOLD_ADDR[4] = {36, 40, 44, 48};
const uint32_t MAGIC        = 0x4E585334UL;

float factors[4]    = {1, 1, 1, 1};
long  offsets[4]    = {0, 0, 0, 0};
float thresholds[4] = {5, 5, 5, 5};

/* =====================================================================
 * FAST ADAPTIVE FILTER  (identical to v4)
 * ===================================================================== */
const int   STABLE_WINDOW        = 10;
const int   SAMPLE_INTERVAL_MS   = 200;
const int   SNAP_CONFIRM_SAMPLES = 2;
const float ALPHA_FAST           = 0.85f;
const float ALPHA_SLOW           = 0.20f;
const float SETTLE_BAND          = 1.0f;

struct FastFilter {
  float buf3[3];
  int   buf3_idx;
  int   buf3_count;
  float ema;
  bool  ema_init;
  float win[STABLE_WINDOW];
  int   win_idx;
  int   win_count;
  int   overCount;
  float lastRaw;
};

FastFilter filters[4];

void resetFilter(int i) {
  FastFilter &f = filters[i];
  f.buf3_idx   = 0;
  f.buf3_count = 0;
  for (int k = 0; k < 3; k++)              f.buf3[k] = 0;
  f.ema_init = false;
  f.ema      = 0;
  f.win_idx  = 0;
  f.win_count = 0;
  for (int k = 0; k < STABLE_WINDOW; k++)  f.win[k] = 0;
  f.overCount = 0;
  f.lastRaw   = 0;
}

static float median3(float a, float b, float c) {
  if (a > b) { float t = a; a = b; b = t; }
  if (b > c) { b = c; }
  if (a > b) { b = a; }
  return b;
}

float filterUpdate(int i, float raw) {
  FastFilter &f = filters[i];

  f.buf3[f.buf3_idx] = raw;
  f.buf3_idx = (f.buf3_idx + 1) % 3;
  if (f.buf3_count < 3) f.buf3_count++;

  float med = (f.buf3_count >= 3)
            ? median3(f.buf3[0], f.buf3[1], f.buf3[2])
            : raw;
  f.lastRaw = med;

  if (!f.ema_init) {
    f.ema = med;
    f.ema_init = true;
    f.win[0] = med;
    f.win_idx = 1 % STABLE_WINDOW;
    f.win_count = 1;
    return med;
  }

  float delta = med - f.ema;
  float snap_thresh = thresholds[i] * 2.0f;
  if (snap_thresh < 10.0f) snap_thresh = 10.0f;

  if (fabsf(delta) > snap_thresh) {
    f.overCount++;
    if (f.overCount >= SNAP_CONFIRM_SAMPLES) {
      f.ema = med;
      f.win_count = 0;
      f.win_idx = 0;
      f.overCount = 0;
    }
  } else {
    f.overCount = 0;
    float alpha = (fabsf(delta) > SETTLE_BAND) ? ALPHA_FAST : ALPHA_SLOW;
    f.ema += alpha * delta;
  }

  f.win[f.win_idx] = f.ema;
  f.win_idx = (f.win_idx + 1) % STABLE_WINDOW;
  if (f.win_count < STABLE_WINDOW) f.win_count++;

  return f.ema;
}

bool filterStable(int i) {
  FastFilter &f = filters[i];
  if (f.win_count < STABLE_WINDOW) return false;
  float mn = f.win[0], mx = f.win[0];
  for (int k = 1; k < STABLE_WINDOW; k++) {
    if (f.win[k] < mn) mn = f.win[k];
    if (f.win[k] > mx) mx = f.win[k];
  }
  return (mx - mn) <= SETTLE_BAND;
}

int filterProgress(int i) {
  int pct = filters[i].win_count * 100 / STABLE_WINDOW;
  if (pct > 100) pct = 100;
  return pct;
}

/* =====================================================================
 * STATE
 * ===================================================================== */
bool  ready[4]         = {false, false, false, false};
bool  systemReady      = false;
bool  outputEnabled    = true;
bool  tareActive       = false;
bool  tareComplete[4]  = {false, false, false, false};
int   tareTarget       = -1;
int   spanChannel      = -1;
bool  spanZeroPending  = false;

unsigned long lastPrint  = 0;
unsigned long lastHealth = 0;
const unsigned long PRINT_MS  = SAMPLE_INTERVAL_MS;
const unsigned long HEALTH_MS = 5000UL;

float lastFiltered[4] = {0, 0, 0, 0};

/* Per-channel raw min/max tracker for HEALTH line */
float healthMin[4] = { 1e9f,  1e9f,  1e9f,  1e9f};
float healthMax[4] = {-1e9f, -1e9f, -1e9f, -1e9f};

void updateCells() { for (int i = 0; i < 4; i++) cells[i]->update(); }

/* =====================================================================
 * PERSISTENCE
 * ===================================================================== */
bool saveSettings() {
  for (int i = 0; i < 4; i++) {
    EEPROM.put(FACTOR_ADDR[i], factors[i]);
    if (tareComplete[i] || !tareActive) {
      offsets[i] = cells[i]->getTareOffset();
      EEPROM.put(OFFSET_ADDR[i], offsets[i]);
    }
  }
  EEPROM.put(MAGIC_ADDR, MAGIC);
  return EEPROM.commit();
}

void loadSettings() {
  uint32_t m = 0;
  EEPROM.get(MAGIC_ADDR, m);
  bool valid = (m == MAGIC);

  for (int i = 0; i < 4; i++) {
    float f = 1.0f;
    EEPROM.get(FACTOR_ADDR[i], f);
    if (valid && isfinite(f) && fabsf(f) > 1e-6f && fabsf(f) < 1e9f) factors[i] = f;

    if (valid) EEPROM.get(OFFSET_ADDR[i], offsets[i]);
    else offsets[i] = 0;

    float t = 5.0f;
    if (valid) EEPROM.get(THRESHOLD_ADDR[i], t);
    if (isfinite(t) && t >= 0.0f && t <= 1000.0f) thresholds[i] = t;
  }
}

/* =====================================================================
 * TARE
 * ===================================================================== */
void beginTare(int channel) {
  if (!systemReady || tareActive) { Serial.println("ERROR,BUSY_OR_NOT_READY"); return; }
  tareTarget = channel;
  for (int i = 0; i < 4; i++) {
    tareComplete[i] = (channel >= 0 && i != channel);
    if (channel < 0 || i == channel) cells[i]->tareNoDelay();
  }
  tareActive = true;
  outputEnabled = false;
  Serial.println(channel < 0 ? "EVENT,TARE_ALL_STARTED" : "EVENT,TARE_STARTED");
}

void serviceTare() {
  if (!tareActive) return;
  bool all = true;
  for (int i = 0; i < 4; i++) {
    if (!tareComplete[i] && cells[i]->getTareStatus()) {
      tareComplete[i] = true;
      resetFilter(i);
      Serial.print("EVENT,TARE_DONE,"); Serial.println(i + 1);
    }
    if (!tareComplete[i]) all = false;
  }
  if (all) {
    bool ok = saveSettings();
    tareActive = false;
    if (spanChannel >= 0 && tareTarget == spanChannel) {
      spanZeroPending = true;
      Serial.print("EVENT,SPAN_ZERO_READY,"); Serial.println(spanChannel + 1);
    }
    Serial.println(ok ? "EVENT,TARE_SAVED" : "ERROR,EEPROM_SAVE_FAILED");
    outputEnabled = true;
  }
}

/* =====================================================================
 * SPAN CALIBRATION
 * ===================================================================== */
void setSpanCalibration(int ch, float knownGrams) {
  if (ch < 0 || ch > 3 || !isfinite(knownGrams) || knownGrams <= 0) {
    Serial.println("ERROR,INVALID_SPAN_ARGUMENT"); return;
  }
  if (!spanZeroPending || spanChannel != ch) {
    Serial.println("ERROR,SPAN_ZERO_REQUIRED_FIRST"); return;
  }

  Serial.print("EVENT,SPAN_WAITING,"); Serial.println(ch + 1);

  unsigned long start        = millis();
  unsigned long lastProgress = 0;

  while (millis() - start < 6000) {
    updateCells();
    delay(20);
    float raw = cells[ch]->getData();
    if (isfinite(raw)) filterUpdate(ch, raw);

    if (millis() - lastProgress > 500) {
      lastProgress = millis();
      int pct = filterProgress(ch);
      Serial.print("EVENT,SPAN_PROGRESS,"); Serial.print(ch + 1);
      Serial.print(','); Serial.print(pct);
      Serial.print(','); Serial.println((millis() - start) / 1000);
    }
    if (filterStable(ch)) break;
  }

  if (!filterStable(ch)) {
    Serial.println("ERROR,SPAN_TIMEOUT_NOT_STABLE");
    return;
  }

  float sum = 0;
  for (int k = 0; k < STABLE_WINDOW; k++) sum += filters[ch].win[k];
  float avgOut = sum / (float)STABLE_WINDOW;
  float rawDelta = avgOut * factors[ch];

  if (!isfinite(rawDelta) || fabsf(rawDelta) < 1.0f) {
    Serial.println("ERROR,REFERENCE_WEIGHT_NOT_DETECTED"); return;
  }

  float newFactor = rawDelta / knownGrams;
  if (!isfinite(newFactor) || fabsf(newFactor) < 1e-6f || fabsf(newFactor) > 1e9f) {
    Serial.println("ERROR,INVALID_CALIBRATION_FACTOR"); return;
  }

  factors[ch] = newFactor;
  cells[ch]->setCalFactor(newFactor);
  resetFilter(ch);

  bool ok = saveSettings();
  spanZeroPending = false;
  spanChannel = -1;

  Serial.print("EVENT,SPAN_SAVED,"); Serial.print(ch + 1); Serial.print(',');
  Serial.print(newFactor, 6); Serial.print(','); Serial.println(ok ? "OK" : "EEPROM_FAIL");
}

/* =====================================================================
 * OUTPUT
 * ===================================================================== */
void sendWeights() {
  for (int i = 0; i < 4; i++) {
    float g = lastFiltered[i];

    float floor_g = thresholds[i];
    if (floor_g < 1.0f)  floor_g = 1.0f;
    if (floor_g > 50.0f) floor_g = 50.0f;
    if (fabsf(g) < floor_g) g = 0.0f;

    int  pct = filterProgress(i);
    bool st  = filterStable(i);

    Serial.print("MACHINE "); Serial.print(i + 1); Serial.print(": ");
    Serial.print(g, 2);
    Serial.print(st ? " g,STABLE," : " g,UNSTABLE,");
    Serial.println(pct);
  }
}

/* =====================================================================
 * SELF-TEST & HEALTH
 * ===================================================================== */
void runBootSelfTest() {
  /* For each channel, read 25 samples with whatever is physically
     on the platform, and report raw ADC spread. This does NOT require
     an empty platform — it just tells you whether the ADC is alive. */
  const int N = 25;
  for (int i = 0; i < 4; i++) {
    float mn =  1e9f, mx = -1e9f;
    int   got = 0;
    for (int k = 0; k < N; k++) {
      updateCells();
      delay(20);
      float raw = cells[i]->getData();
      if (!isfinite(raw)) continue;
      got++;
      if (raw < mn) mn = raw;
      if (raw > mx) mx = raw;
    }
    float spread = (got > 0) ? (mx - mn) : 0.0f;
    const char* verdict = "OK";
    if (got < N / 2)                   verdict = "NO_SIGNAL";
    else if (!isfinite(spread) ||
             spread > 500.0f)          verdict = "NOISY";

    Serial.print("SELFTEST,"); Serial.print(i + 1); Serial.print(',');
    Serial.print(spread, 2); Serial.print(','); Serial.println(verdict);

    healthMin[i] = mn;
    healthMax[i] = mx;

    if (strcmp(verdict, "NO_SIGNAL") == 0) {
      Serial.print("ERROR,CH"); Serial.print(i + 1); Serial.println("_NO_SIGNAL");
    } else if (strcmp(verdict, "NOISY") == 0) {
      Serial.print("ERROR,CH"); Serial.print(i + 1); Serial.println("_NOISY");
    }
  }
}

void sendHealth() {
  for (int i = 0; i < 4; i++) {
    float mn = healthMin[i], mx = healthMax[i];
    float spread = (mx > mn) ? (mx - mn) : 0.0f;
    const char* verdict = "OK";
    if (!isfinite(spread) || spread > 500.0f) verdict = "NOISY";
    else if (mn > 1e8f)                       verdict = "NO_DATA";

    Serial.print("HEALTH,"); Serial.print(i + 1); Serial.print(',');
    Serial.print(mn, 2); Serial.print(','); Serial.print(mx, 2); Serial.print(',');
    Serial.print(spread, 2); Serial.print(','); Serial.print(factors[i], 6); Serial.print(',');
    Serial.print(offsets[i]); Serial.print(','); Serial.println(verdict);

    /* Reset window so the next line reports the NEXT 5 s of activity */
    healthMin[i] =  1e9f;
    healthMax[i] = -1e9f;
  }
}

void sendDiag() {
  for (int i = 0; i < 4; i++) {
    float raw = filters[i].lastRaw;
    float filt = lastFiltered[i];
    bool  st   = filterStable(i);
    int   pct  = filterProgress(i);
    long  off  = cells[i]->getTareOffset();
    Serial.print("DIAG,"); Serial.print(i + 1); Serial.print(',');
    Serial.print(raw, 2); Serial.print(','); Serial.print(filt, 2); Serial.print(',');
    Serial.print(st ? "STABLE" : "UNSTABLE"); Serial.print(','); Serial.print(pct); Serial.print(',');
    Serial.print(factors[i], 6); Serial.print(','); Serial.println(off);
  }
}

/* =====================================================================
 * COMMAND PARSER
 * ===================================================================== */
void command(String s) {
  s.trim(); s.toUpperCase();

  if (s == "RUN") {
    if (!tareActive) { outputEnabled = true; Serial.println("EVENT,WEIGHING_STARTED"); }
  }
  else if (s == "STOP") { outputEnabled = false; Serial.println("EVENT,WEIGHING_STOPPED"); }
  else if (s == "ZERO_ALL") { spanChannel = -1; spanZeroPending = false; beginTare(-1); }
  else if (s == "GET")  { sendWeights(); }
  else if (s == "DIAG") { sendDiag(); }
  else if (s.startsWith("TARE,")) {
    int ch = s.substring(5).toInt() - 1;
    if (ch >= 0 && ch < 4) { spanChannel = -1; spanZeroPending = false; beginTare(ch); }
    else Serial.println("ERROR,INVALID_CHANNEL");
  }
  else if (s.startsWith("SPAN_ZERO,")) {
    int ch = s.substring(10).toInt() - 1;
    if (ch >= 0 && ch < 4) { spanChannel = ch; spanZeroPending = false; beginTare(ch); }
    else Serial.println("ERROR,INVALID_CHANNEL");
  }
  else if (s.startsWith("SPAN_SET,")) {
    int comma = s.indexOf(',', 9);
    if (comma < 0) { Serial.println("ERROR,USE_SPAN_SET_CHANNEL_GRAMS"); return; }
    int   ch    = s.substring(9, comma).toInt() - 1;
    float grams = s.substring(comma + 1).toFloat();
    setSpanCalibration(ch, grams);
  }
  else if (s.startsWith("THRESHOLD,")) {
    int comma = s.indexOf(',', 10);
    if (comma < 0) { Serial.println("ERROR,USE_THRESHOLD_CHANNEL_GRAMS"); return; }
    int   ch    = s.substring(10, comma).toInt() - 1;
    float grams = s.substring(comma + 1).toFloat();
    if (ch < 0 || ch > 3 || !isfinite(grams) || grams < 0) {
      Serial.println("ERROR,INVALID_THRESHOLD"); return;
    }
    thresholds[ch] = grams;
    EEPROM.put(THRESHOLD_ADDR[ch], grams);
    EEPROM.commit();
    Serial.print("EVENT,THRESHOLD_SAVED,"); Serial.print(ch + 1);
    Serial.print(','); Serial.println(grams, 2);
  }
  else if (s.length()) {
    Serial.print("ERROR,UNKNOWN_COMMAND,"); Serial.println(s);
  }
}

/* =====================================================================
 * SETUP
 * ===================================================================== */
void setup() {
  Serial.begin(115200); delay(400);
  if (!EEPROM.begin(EEPROM_SIZE)) {
    Serial.println("ERROR,EEPROM_INIT_FAILED");
    while (true) delay(1000);
  }
  loadSettings();

  for (int i = 0; i < 4; i++) {
    cells[i]->begin();
    cells[i]->setCalFactor(factors[i]);
    resetFilter(i);
  }

  Serial.println("NEXUSTEKFUSION 4CH DIGITAL SCALE (v5 self-test)");

  unsigned long start = millis();
  while (!(ready[0] && ready[1] && ready[2] && ready[3])) {
    updateCells();
    for (int i = 0; i < 4; i++)
      if (!ready[i]) ready[i] = cells[i]->startMultiple(2000, false);

    if (millis() - start > 15000) {
      for (int i = 0; i < 4; i++)
        if (!ready[i]) { Serial.print("ERROR,HX711_NOT_READY,"); Serial.println(i + 1); }
      start = millis();
    }
    delay(1);
  }

  for (int i = 0; i < 4; i++) {
    if (cells[i]->getTareTimeoutFlag() || cells[i]->getSignalTimeoutFlag()) {
      Serial.print("ERROR,HX711_INIT_ERROR,"); Serial.println(i + 1);
    }
    cells[i]->setCalFactor(factors[i]);
    cells[i]->setTareOffset(offsets[i]);
    resetFilter(i);
  }

  /* Boot self-test on all 4 channels BEFORE announcing ESP32_READY.
     The GUI's load step ignores unknown lines, so this is safe. */
  runBootSelfTest();

  systemReady = true;
  Serial.println("EVENT,ESP32_READY");
  Serial.println("EVENT,WEIGHING_STARTED");
}

/* =====================================================================
 * LOOP
 * ===================================================================== */
void loop() {
  if (!systemReady) return;

  updateCells();
  serviceTare();

  if (outputEnabled && !tareActive && millis() - lastPrint >= PRINT_MS) {
    lastPrint = millis();

    for (int i = 0; i < 4; i++) {
      float raw = cells[i]->getData();
      if (!isfinite(raw)) raw = 0;

      /* health tracking */
      if (raw < healthMin[i]) healthMin[i] = raw;
      if (raw > healthMax[i]) healthMax[i] = raw;

      lastFiltered[i] = filterUpdate(i, raw);
    }
    sendWeights();
  }

  /* Health line every 5 s, independent of outputEnabled so you can
     inspect all four channels even while STOP is active. */
  if (millis() - lastHealth >= HEALTH_MS) {
    lastHealth = millis();
    sendHealth();
  }

  static String line;
  while (Serial.available()) {
    char c = (char)Serial.read();
    if (c == '\n' || c == '\r') {
      if (line.length()) { command(line); line = ""; }
    } else if (line.length() < 100) {
      line += c;
    }
  }
}