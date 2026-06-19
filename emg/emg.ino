/*
 * ╔══════════════════════════════════════════════════════════════╗
 * ║     Real-Time EMG Acquisition Firmware                      ║
 * ║     Hardware: Arduino Uno + Muscle BioAmp Patchy            ║
 * ║     Output : CSV over Serial @ 115200 baud                  ║
 * ║     Format : timestamp_ms,raw_adc (0–1023)                  ║
 * ╚══════════════════════════════════════════════════════════════╝
 *
 * Wiring:
 *   Patchy OUTPUT pin  →  Arduino A0
 *   Patchy VCC         →  Arduino 3.3V  (preferred; keeps noise low)
 *   Patchy GND         →  Arduino GND
 *
 * Sampling strategy:
 *   Timer1 fires an ISR at exactly TARGET_HZ.
 *   This is far more accurate than delay()-based loops, which drift
 *   when Serial.print() takes variable time.
 *
 * Target sample rate: 500 Hz
 *   (Nyquist for 250 Hz max EMG bandwidth; well above 20–150 Hz band)
 */

#include <TimerOne.h>   // Install via Library Manager: "TimerOne by Jesse Tane"

// ── Configuration ─────────────────────────────────────────────
const int    EMG_PIN      = A0;
const int    TARGET_HZ    = 500;          // samples per second
const long   PERIOD_US    = 1000000L / TARGET_HZ;  // 2000 µs

// ── State ─────────────────────────────────────────────────────
volatile bool  sampleReady = false;
volatile int   sampleValue = 0;
volatile unsigned long sampleTime = 0;

// ── ISR: fires at TARGET_HZ ───────────────────────────────────
void sampleISR() {
  sampleValue = analogRead(EMG_PIN);
  sampleTime  = millis();
  sampleReady = true;
}

// ── Setup ─────────────────────────────────────────────────────
void setup() {
  Serial.begin(115200);

  // Send header so Python knows the format
  Serial.println("# EMG_STREAM_V1");
  Serial.println("# FORMAT: timestamp_ms,adc_raw");
  Serial.println("# SAMPLE_RATE: 500");
  Serial.println("# ADC_BITS: 10");
  Serial.println("# ADC_REF_V: 5.0");
  Serial.println("# BEGIN");

  // Configure Timer1 for precise periodic interrupts
  Timer1.initialize(PERIOD_US);
  Timer1.attachInterrupt(sampleISR);
}

// ── Main loop ─────────────────────────────────────────────────
void loop() {
  if (sampleReady) {
    // Grab atomically (ISR won't update partials, but be safe)
    noInterrupts();
    int   val  = sampleValue;
    unsigned long ts = sampleTime;
    sampleReady = false;
    interrupts();

    // CSV line: <timestamp_ms>,<adc_0-1023>
    Serial.print(ts);
    Serial.print(',');
    Serial.println(val);
  }
}
