"""
╔══════════════════════════════════════════════════════════════════════════╗
║   Real-Time Multimodal Physiological State Dashboard                     ║
║   Signal source : Muscle BioAmp Patchy → Arduino Uno → USB Serial        ║
║   Stack         : PySerial + SciPy DSP + PyQtGraph + PyQt5               ║
╠══════════════════════════════════════════════════════════════════════════╣
║  Install deps (once):                                                    ║
║    pip install pyserial scipy numpy pyqtgraph PyQt5                      ║
╠══════════════════════════════════════════════════════════════════════════╣
║  Usage:                                                                  ║
║    python emg_dashboard.py --port COM3          (Windows)                ║
║    python emg_dashboard.py --port /dev/ttyUSB0  (Linux)                  ║
║    python emg_dashboard.py --port /dev/cu.usbmodem* (macOS)              ║
║    python emg_dashboard.py --demo               (no hardware needed)     ║
╚══════════════════════════════════════════════════════════════════════════╝

"""

import sys
import argparse
import time
import math
import random
import threading
import collections
from dataclasses import dataclass, field
from typing import Optional
 
import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi
 
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets
import pyqtgraph.exporters
 
# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
SAMPLE_RATE     = 500       # Hz (must match firmware)
ADC_REF_V       = 5.0       # Arduino Uno reference voltage
ADC_BITS        = 10        # 10-bit ADC → 0–1023
BAUD_RATE       = 115200
 
# DSP parameters
BP_LOW_HZ       = 20.0      # bandpass lower edge (removes motion artifact)
BP_HIGH_HZ      = 180.0     # bandpass upper edge (< Nyquist = 250 Hz at 500 SR)
NOTCH_HZ        = 50.0      # powerline (use 60.0 for Americas)
FILTER_ORDER    = 4
RMS_WINDOW_MS   = 200       # ms — RMS envelope window
SMOOTH_WINDOW   = 25        # samples — post-RMS display smoothing
 
# Feature extraction windows
FEAT_WIN_S      = 1.0       # seconds — feature window for classification
FEAT_HOP_S      = 0.25      # seconds — update interval
 
# Display buffers (how many seconds to show on waveform)
DISPLAY_S       = 5
DISPLAY_SAMPLES = DISPLAY_S * SAMPLE_RATE
 
# Fatigue: median frequency shift
FFT_WIN_S       = 2.0       # seconds
FFT_WIN_N       = int(FFT_WIN_S * SAMPLE_RATE)
 
# Classification thresholds (tune per user via calibration)
RMS_THRESH_LOW  = 0.010     # V — below = resting
RMS_THRESH_MED  = 0.040     # V — moderate
RMS_THRESH_HIGH = 0.100     # V — strong contraction
 
MNF_FATIGUE_HZ  = 70.0      # below this → fatigue signature
 
# ─────────────────────────────────────────────────────────────────────────────
# COLOUR PALETTE  (dark neuro-monitor aesthetic)
# ─────────────────────────────────────────────────────────────────────────────
BG          = "#0D0F14"
PANEL_BG    = "#13161E"
BORDER      = "#1E2330"
EMG_GREEN   = "#00FF9C"
ENV_CYAN    = "#00D4FF"
ACCENT_GOLD = "#FFB800"
RED         = "#FF4D6D"
PURPLE      = "#9B5DE5"
TEXT_PRI    = "#E8EAF6"
TEXT_SEC    = "#8891A8"
STATE_COLORS = {
    "RELAXED":    "#00FF9C",
    "FOCUSED":    "#00D4FF",
    "ACTIVE":     ACCENT_GOLD,
    "OVERLOADED": "#FF7043",
    "FATIGUED":   "#FF4D6D",
    "CALIBRATING":"#9B5DE5",
}
 
# ─────────────────────────────────────────────────────────────────────────────
# DSP FILTER BANK
# ─────────────────────────────────────────────────────────────────────────────
def _butter_bandpass_sos(low, high, fs, order=4):
    nyq = fs / 2.0
    return butter(order, [low / nyq, high / nyq], btype='band', output='sos')
 
def _butter_notch_sos(freq, fs, Q=30.0):
    w0 = freq / (fs / 2.0)
    bw = w0 / Q
    return butter(2, [w0 - bw / 2, w0 + bw / 2], btype='bandstop', output='sos')
 
class FilterBank:
    """Stateful real-time filter bank — call .process(sample) sample by sample."""
 
    def __init__(self):
        self.bp_sos  = _butter_bandpass_sos(BP_LOW_HZ, BP_HIGH_HZ, SAMPLE_RATE, FILTER_ORDER)
        self.ntch_sos = _butter_notch_sos(NOTCH_HZ, SAMPLE_RATE)
 
        # Initial conditions — keeps continuity across blocks
        self.bp_zi   = sosfilt_zi(self.bp_sos)
        self.ntch_zi = sosfilt_zi(self.ntch_sos)
 
    def process(self, raw_v: float) -> float:
        """Return filtered voltage for one sample."""
        # Bandpass
        y, self.bp_zi = sosfilt(self.bp_sos, [raw_v], zi=self.bp_zi)
        # Notch
        y, self.ntch_zi = sosfilt(self.ntch_sos, y, zi=self.ntch_zi)
        return float(y[0])
 
 
# ─────────────────────────────────────────────────────────────────────────────
# FEATURE EXTRACTION
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class EMGFeatures:
    rms:        float = 0.0   # Root Mean Square  (V)
    mav:        float = 0.0   # Mean Absolute Value (V)
    variance:   float = 0.0   # Signal variance
    peak:       float = 0.0   # Peak amplitude (V)
    zcr:        float = 0.0   # Zero crossing rate (crossings/s)
    wl:         float = 0.0   # Waveform length
    mnf:        float = 120.0 # Mean frequency (Hz) — fatigue indicator
    mdf:        float = 120.0 # Median frequency (Hz)
    activation: float = 0.0   # Muscle activation % (0–100)
    timestamp:  float = field(default_factory=time.time)
 
 
def extract_features(window: np.ndarray, fs: float = SAMPLE_RATE) -> EMGFeatures:
    """Extract a rich feature set from a filtered EMG window."""
    n = len(window)
    if n < 2:
        return EMGFeatures()
 
    rms      = float(np.sqrt(np.mean(window ** 2)))
    mav      = float(np.mean(np.abs(window)))
    variance = float(np.var(window))
    peak     = float(np.max(np.abs(window)))
    wl       = float(np.sum(np.abs(np.diff(window))))
 
    # Zero crossing rate
    signs    = np.sign(window)
    zcr      = float(np.sum(np.abs(np.diff(signs))) / 2) / (n / fs)
 
    # Frequency domain (Welch-like via FFT)
    freqs    = np.fft.rfftfreq(n, d=1.0 / fs)
    psd      = np.abs(np.fft.rfft(window * np.hanning(n))) ** 2
    mask     = (freqs >= BP_LOW_HZ) & (freqs <= BP_HIGH_HZ)
    f_sel    = freqs[mask]
    p_sel    = psd[mask]
 
    mnf = float(np.sum(f_sel * p_sel) / np.sum(p_sel)) if p_sel.sum() > 0 else 120.0
    cum = np.cumsum(p_sel)
    mdf_idx = np.searchsorted(cum, cum[-1] / 2) if len(cum) > 0 else 0
    mdf = float(f_sel[min(mdf_idx, len(f_sel) - 1)]) if len(f_sel) > 0 else 120.0
 
    # Activation %: normalise RMS against a reference (0.15 V ~ max voluntary)
    MAX_RMS_REF = 0.15
    activation  = min(100.0, (rms / MAX_RMS_REF) * 100.0)
 
    return EMGFeatures(
        rms=rms, mav=mav, variance=variance, peak=peak,
        zcr=zcr, wl=wl, mnf=mnf, mdf=mdf, activation=activation,
        timestamp=time.time()
    )
 
 
# ─────────────────────────────────────────────────────────────────────────────
# STATE CLASSIFICATION  (rule-based; expandable to ML)
# ─────────────────────────────────────────────────────────────────────────────
class StateClassifier:
    """
    Bayesian-inspired soft rule engine with hysteresis.
 
    State history smooths rapid transitions using a voting window.
    """
 
    STATES = ["RELAXED", "FOCUSED", "ACTIVE", "OVERLOADED", "FATIGUED"]
 
    def __init__(self, history_len: int = 8):
        self.history = collections.deque(["RELAXED"] * history_len, maxlen=history_len)
        self._rms_baseline = None
        self._baseline_samples = []
        self.calibrated = False
        self.calibration_start = None
 
    def start_calibration(self):
        self.calibrated = False
        self._baseline_samples = []
        self.calibration_start = time.time()
 
    def update_calibration(self, feat: EMGFeatures):
        if self.calibrated:
            return
        self._baseline_samples.append(feat.rms)
        if time.time() - self.calibration_start > 3.0:  # 3s baseline
            self._rms_baseline = float(np.percentile(self._baseline_samples, 25))
            self.calibrated = True
 
    def classify(self, feat: EMGFeatures) -> str:
        if not self.calibrated:
            return "CALIBRATING"
 
        rms   = feat.rms
        mnf   = feat.mnf
        var   = feat.variance
        base  = self._rms_baseline or RMS_THRESH_LOW
 
        # Fatigue: sustained contraction + mean freq drops below threshold
        if mnf < MNF_FATIGUE_HZ and rms > base * 3:
            state = "FATIGUED"
 
        # Overloaded: very high RMS, high variance (irregular bursts)
        elif rms > RMS_THRESH_HIGH and var > 1e-4:
            state = "OVERLOADED"
 
        # Active: strong, clean contraction
        elif rms > RMS_THRESH_MED:
            state = "ACTIVE"
 
        # Focused: gentle sustained tension (typing, holding posture)
        elif rms > base * 2.5:
            state = "FOCUSED"
 
        # Relaxed: near-baseline
        else:
            state = "RELAXED"
 
        self.history.append(state)
 
        # Majority vote over history window — prevents flicker
        counts = {s: self.history.count(s) for s in self.STATES}
        return max(counts, key=counts.get)
 
 
# ─────────────────────────────────────────────────────────────────────────────
# SERIAL ACQUISITION THREAD
# ─────────────────────────────────────────────────────────────────────────────
class SerialReader(threading.Thread):
    """Runs in background; pushes (timestamp, raw_voltage) to a queue."""
 
    def __init__(self, port: str, queue: collections.deque):
        super().__init__(daemon=True)
        self.port   = port
        self.queue  = queue
        self._stop  = threading.Event()
 
    def run(self):
        import serial
        try:
            ser = serial.Serial(self.port, BAUD_RATE, timeout=1.0)
            time.sleep(2.0)  # Arduino resets on connect
            ser.reset_input_buffer()
        except Exception as e:
            print(f"[SerialReader] Could not open {self.port}: {e}")
            return
 
        while not self._stop.is_set():
            try:
                line = ser.readline().decode('ascii', errors='ignore').strip()
                if not line or line.startswith('#'):
                    continue
                parts = line.split(',')
                if len(parts) != 2:
                    continue
                ts_ms, adc_raw = int(parts[0]), int(parts[1])
                voltage = (adc_raw / (2 ** ADC_BITS - 1)) * ADC_REF_V
                # Remove DC offset (centre around 0 V; Patchy centres at VCC/2)
                voltage -= ADC_REF_V / 2.0
                self.queue.append((ts_ms / 1000.0, voltage))
            except Exception:
                pass
 
        ser.close()
 
    def stop(self):
        self._stop.set()
 
 
# ─────────────────────────────────────────────────────────────────────────────
# DEMO SIGNAL GENERATOR  (no hardware needed)
# ─────────────────────────────────────────────────────────────────────────────
class DemoSignalThread(threading.Thread):
    """Generates synthetic EMG with realistic amplitude modulation."""
 
    def __init__(self, queue: collections.deque):
        super().__init__(daemon=True)
        self.queue = queue
        self._stop = threading.Event()
        self._phase = 0.0
        self._state_time = 0.0
        self._cur_state = 0   # cycles through physiological states
 
    def _state_rms(self) -> float:
        phases = [0.008, 0.045, 0.12, 0.18, 0.035]   # volts RMS per state
        return phases[self._cur_state % len(phases)]
 
    def run(self):
        dt = 1.0 / SAMPLE_RATE
        t  = 0.0
        while not self._stop.is_set():
            amp = self._state_rms() * math.sqrt(2)
            # Bandlimited noise-like signal (sum of random harmonics)
            sig = amp * (
                0.5 * math.sin(2 * math.pi * 80  * t + self._phase) +
                0.3 * math.sin(2 * math.pi * 120 * t + self._phase * 1.3) +
                0.2 * random.gauss(0, 1)
            )
            self.queue.append((t, sig))
            t += dt
            self._state_time += dt
            if self._state_time > 5.0:   # change state every 5 s
                self._state_time = 0.0
                self._cur_state  += 1
                self._phase = random.uniform(0, 2 * math.pi)
 
            time.sleep(dt)
 
    def stop(self):
        self._stop.set()
 
 
# ─────────────────────────────────────────────────────────────────────────────
# RMS ENVELOPE (rolling)
# ─────────────────────────────────────────────────────────────────────────────
class RMSEnvelope:
    def __init__(self, window_ms: int = RMS_WINDOW_MS, fs: float = SAMPLE_RATE):
        self.n = int(window_ms * fs / 1000)
        self.buf = collections.deque([0.0] * self.n, maxlen=self.n)
 
    def update(self, sample: float) -> float:
        self.buf.append(sample ** 2)
        return math.sqrt(sum(self.buf) / len(self.buf))
 
 
# ─────────────────────────────────────────────────────────────────────────────
# MAIN DASHBOARD
# ─────────────────────────────────────────────────────────────────────────────
class EMGDashboard:
    def __init__(self, port: Optional[str] = None, demo: bool = False):
        self.demo = demo
        self.port = port
 
        # Shared ring buffer between acquisition thread and UI
        self.raw_queue: collections.deque = collections.deque(maxlen=10000)
 
        # DSP
        self.filters   = FilterBank()
        self.rms_env   = RMSEnvelope()
        self.classifier = StateClassifier()
 
        # Display buffers
        self.raw_buf  = collections.deque([0.0] * DISPLAY_SAMPLES, maxlen=DISPLAY_SAMPLES)
        self.filt_buf = collections.deque([0.0] * DISPLAY_SAMPLES, maxlen=DISPLAY_SAMPLES)
        self.env_buf  = collections.deque([0.0] * DISPLAY_SAMPLES, maxlen=DISPLAY_SAMPLES)
        self.t_buf    = np.linspace(-DISPLAY_S, 0, DISPLAY_SAMPLES)
 
        # Feature window
        self.feat_window: collections.deque = collections.deque(
            maxlen=int(FEAT_WIN_S * SAMPLE_RATE)
        )
        self._last_feat_update = 0.0
        self.current_features = EMGFeatures()
        self.current_state    = "CALIBRATING"
 
        # History for trend plots
        self.hist_len   = 120    # 2 min at 1 Hz
        self.rms_hist   = collections.deque([0.0] * self.hist_len, maxlen=self.hist_len)
        self.mnf_hist   = collections.deque([120.0] * self.hist_len, maxlen=self.hist_len)
        self.act_hist   = collections.deque([0.0] * self.hist_len, maxlen=self.hist_len)
        self._last_hist = 0.0
 
        # --- Build GUI ---
        self._build_app()
        self._build_layout()
 
        # --- Start acquisition ---
        if demo:
            self.reader = DemoSignalThread(self.raw_queue)
        else:
            self.reader = SerialReader(port, self.raw_queue)
        self.reader.start()
 
        # Auto-calibrate for first 3 s
        self.classifier.start_calibration()
 
        # Timer drives the update loop
        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self._update)
        self.timer.start(20)   # ~50 fps
 
    # ── App & window ──────────────────────────────────────────────────────────
    def _build_app(self):
        self.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
        self.app.setStyle("Fusion")
        pg.setConfigOptions(antialias=True, foreground=TEXT_PRI, background=BG)
 
        self.win = QtWidgets.QMainWindow()
        self.win.setWindowTitle("⚡ Physiological Intelligence Monitor — EMG Edition")
        self.win.resize(1440, 900)
        self.win.setStyleSheet(f"""
            QMainWindow, QWidget {{ background: {BG}; color: {TEXT_PRI}; font-family: 'JetBrains Mono', 'Consolas', monospace; }}
            QLabel {{ color: {TEXT_PRI}; }}
        """)
 
    # ── Layout ────────────────────────────────────────────────────────────────
    def _build_layout(self):
        central = QtWidgets.QWidget()
        self.win.setCentralWidget(central)
        root = QtWidgets.QVBoxLayout(central)
        root.setSpacing(8)
        root.setContentsMargins(12, 8, 12, 8)
 
        # ── Top bar ──
        topbar = self._make_topbar()
        root.addWidget(topbar)
 
        # ── Row 1: waveform (wide) + state panel ──
        row1 = QtWidgets.QHBoxLayout()
        row1.setSpacing(8)
        root.addLayout(row1, stretch=3)
 
        self.wave_widget = self._make_waveform_panel()
        row1.addWidget(self.wave_widget, stretch=4)
 
        self.state_widget = self._make_state_panel()
        row1.addWidget(self.state_widget, stretch=1)
 
        # ── Row 2: three metric gauges + frequency plot ──
        row2 = QtWidgets.QHBoxLayout()
        row2.setSpacing(8)
        root.addLayout(row2, stretch=2)
 
        self.rms_gauge    = self._make_bar_gauge("MUSCLE ACTIVATION",  "%",   EMG_GREEN)
        self.stress_gauge = self._make_bar_gauge("EFFORT LEVEL",       "/ 100", ACCENT_GOLD)
        self.fatigue_gauge= self._make_bar_gauge("FATIGUE INDEX",      "/ 100", RED)
        row2.addWidget(self.rms_gauge[0],     stretch=1)
        row2.addWidget(self.stress_gauge[0],  stretch=1)
        row2.addWidget(self.fatigue_gauge[0], stretch=1)
 
        self.freq_widget = self._make_freq_panel()
        row2.addWidget(self.freq_widget, stretch=2)
 
        # ── Row 3: trend history ──
        self.trend_widget = self._make_trend_panel()
        root.addWidget(self.trend_widget, stretch=1)
 
        # Status bar
        self.status_label = QtWidgets.QLabel("⬤  Waiting for signal…")
        self.status_label.setStyleSheet(f"color: {TEXT_SEC}; font-size: 11px; padding: 2px 4px;")
        root.addWidget(self.status_label)
 
        self.win.show()
 
    def _panel(self, title: str = "") -> QtWidgets.QGroupBox:
        gb = QtWidgets.QGroupBox(title)
        gb.setStyleSheet(f"""
            QGroupBox {{
                background: {PANEL_BG};
                border: 1px solid {BORDER};
                border-radius: 6px;
                font-size: 11px;
                color: {TEXT_SEC};
                margin-top: 6px;
                padding-top: 4px;
            }}
            QGroupBox::title {{
                subcontrol-origin: margin;
                left: 10px;
                letter-spacing: 2px;
            }}
        """)
        return gb
 
    # ── Topbar ────────────────────────────────────────────────────────────────
    def _make_topbar(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        w.setFixedHeight(44)
        w.setStyleSheet(f"background: {PANEL_BG}; border-bottom: 1px solid {BORDER}; border-radius: 6px;")
        h = QtWidgets.QHBoxLayout(w)
        h.setContentsMargins(16, 4, 16, 4)
 
        title = QtWidgets.QLabel("◈  PHYSIOLOGICAL INTELLIGENCE MONITOR")
        title.setStyleSheet(f"color: {EMG_GREEN}; font-size: 13px; font-weight: bold; letter-spacing: 3px;")
        h.addWidget(title)
        h.addStretch()
 
        self.source_label = QtWidgets.QLabel("SOURCE: DEMO" if self.demo else f"SOURCE: {self.port}")
        self.source_label.setStyleSheet(f"color: {TEXT_SEC}; font-size: 11px;")
        h.addWidget(self.source_label)
 
        h.addSpacing(24)
        self.fps_label = QtWidgets.QLabel("FPS: —")
        self.fps_label.setStyleSheet(f"color: {TEXT_SEC}; font-size: 11px;")
        h.addWidget(self.fps_label)
 
        return w
 
    # ── Waveform panel ────────────────────────────────────────────────────────
    def _make_waveform_panel(self) -> QtWidgets.QWidget:
        gb = self._panel("  EMG SIGNAL")
        layout = QtWidgets.QVBoxLayout(gb)
        layout.setSpacing(2)
        layout.setContentsMargins(4, 8, 4, 4)
 
        self.wave_plot = pg.PlotWidget(background=PANEL_BG)
        self.wave_plot.showGrid(x=False, y=True, alpha=0.15)
        self.wave_plot.setLabel('left', 'Amplitude', units='V',
                                 **{'color': TEXT_SEC, 'font-size': '10px'})
        self.wave_plot.setLabel('bottom', 'Time', units='s',
                                 **{'color': TEXT_SEC, 'font-size': '10px'})
        self.wave_plot.setYRange(-0.5, 0.5)
        self.wave_plot.setMouseEnabled(x=False, y=False)
        self.wave_plot.getAxis('bottom').setStyle(tickFont=pg.QtGui.QFont('Consolas', 8))
        self.wave_plot.getAxis('left').setStyle(tickFont=pg.QtGui.QFont('Consolas', 8))
 
        pen_raw  = pg.mkPen(color=EMG_GREEN + "55", width=1)
        pen_filt = pg.mkPen(color=EMG_GREEN,         width=1)
        pen_env  = pg.mkPen(color=ENV_CYAN,           width=2)
 
        self.curve_raw  = self.wave_plot.plot(pen=pen_raw,  name="Raw")
        self.curve_filt = self.wave_plot.plot(pen=pen_filt, name="Filtered")
        self.curve_env  = self.wave_plot.plot(pen=pen_env,  name="RMS Envelope")
 
        legend = self.wave_plot.addLegend(offset=(10, 5))
        legend.setBrush(pg.mkBrush(PANEL_BG))
 
        layout.addWidget(self.wave_plot)
        return gb
 
    # ── State panel ───────────────────────────────────────────────────────────
    def _make_state_panel(self) -> QtWidgets.QWidget:
        gb = self._panel("  COGNITIVE STATE")
        v = QtWidgets.QVBoxLayout(gb)
        v.setSpacing(6)
        v.setContentsMargins(8, 12, 8, 8)
        v.addStretch()
 
        self.state_label = QtWidgets.QLabel("CALIBRATING")
        self.state_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.state_label.setStyleSheet(f"""
            color: {PURPLE};
            font-size: 22px;
            font-weight: bold;
            letter-spacing: 4px;
            padding: 16px;
            border: 2px solid {PURPLE};
            border-radius: 8px;
        """)
        v.addWidget(self.state_label)
 
        v.addSpacing(8)
        self.state_desc = QtWidgets.QLabel("Establishing baseline…")
        self.state_desc.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.state_desc.setWordWrap(True)
        self.state_desc.setStyleSheet(f"color: {TEXT_SEC}; font-size: 10px;")
        v.addWidget(self.state_desc)
 
        v.addSpacing(12)
 
        # Mini feature readouts
        for attr, label, color in [
            ("_feat_rms",    "RMS",     EMG_GREEN),
            ("_feat_mav",    "MAV",     ENV_CYAN),
            ("_feat_mnf",    "MNF",     ACCENT_GOLD),
            ("_feat_zcr",    "ZCR",     PURPLE),
        ]:
            row = QtWidgets.QHBoxLayout()
            lbl = QtWidgets.QLabel(label)
            lbl.setStyleSheet(f"color: {TEXT_SEC}; font-size: 10px;")
            val = QtWidgets.QLabel("—")
            val.setStyleSheet(f"color: {color}; font-size: 10px; font-weight: bold;")
            val.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight)
            row.addWidget(lbl)
            row.addStretch()
            row.addWidget(val)
            v.addLayout(row)
            setattr(self, attr, val)
 
        v.addStretch()
        return gb
 
    # ── Bar gauge ─────────────────────────────────────────────────────────────
    def _make_bar_gauge(self, title: str, unit: str, color: str):
        gb = self._panel(f"  {title}")
        v  = QtWidgets.QVBoxLayout(gb)
        v.setSpacing(4)
        v.setContentsMargins(8, 12, 8, 8)
 
        val_label = QtWidgets.QLabel("—")
        val_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        val_label.setStyleSheet(f"color: {color}; font-size: 32px; font-weight: bold;")
        v.addWidget(val_label)
 
        unit_label = QtWidgets.QLabel(unit)
        unit_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        unit_label.setStyleSheet(f"color: {TEXT_SEC}; font-size: 10px;")
        v.addWidget(unit_label)
 
        bar = QtWidgets.QProgressBar()
        bar.setRange(0, 100)
        bar.setValue(0)
        bar.setTextVisible(False)
        bar.setFixedHeight(8)
        bar.setStyleSheet(f"""
            QProgressBar {{
                border: none;
                background: {BORDER};
                border-radius: 4px;
            }}
            QProgressBar::chunk {{
                background: {color};
                border-radius: 4px;
            }}
        """)
        v.addWidget(bar)
        v.addStretch()
        return gb, val_label, bar
 
    # ── Frequency plot ────────────────────────────────────────────────────────
    def _make_freq_panel(self) -> QtWidgets.QWidget:
        gb = self._panel("  FREQUENCY SPECTRUM")
        layout = QtWidgets.QVBoxLayout(gb)
        layout.setContentsMargins(4, 8, 4, 4)
 
        self.freq_plot = pg.PlotWidget(background=PANEL_BG)
        self.freq_plot.showGrid(x=True, y=True, alpha=0.15)
        self.freq_plot.setLabel('left', 'Power', **{'color': TEXT_SEC, 'font-size': '10px'})
        self.freq_plot.setLabel('bottom', 'Freq (Hz)', **{'color': TEXT_SEC, 'font-size': '10px'})
        self.freq_plot.setXRange(0, 250)
        self.freq_plot.setMouseEnabled(x=False, y=False)
 
        self.curve_psd = self.freq_plot.plot(
            pen=pg.mkPen(color=PURPLE, width=1.5),
            fillLevel=0,
            brush=pg.mkBrush(PURPLE + "22")
        )
 
        # MNF vertical line
        self.mnf_line = pg.InfiniteLine(pos=120, angle=90,
                                         pen=pg.mkPen(ACCENT_GOLD, width=1, style=QtCore.Qt.PenStyle.DashLine))
        self.freq_plot.addItem(self.mnf_line)
 
        layout.addWidget(self.freq_plot)
        return gb
 
    # ── Trend panel ───────────────────────────────────────────────────────────
    def _make_trend_panel(self) -> QtWidgets.QWidget:
        gb = self._panel("  TRENDS  (2-MIN WINDOW)")
        layout = QtWidgets.QHBoxLayout(gb)
        layout.setContentsMargins(4, 8, 4, 4)
        layout.setSpacing(8)
 
        for attr, color, label in [
            ("trend_rms",  EMG_GREEN,   "RMS (mV)"),
            ("trend_mnf",  ACCENT_GOLD, "Mean Freq (Hz)"),
            ("trend_act",  ENV_CYAN,    "Activation (%)"),
        ]:
            pw = pg.PlotWidget(background=PANEL_BG)
            pw.showGrid(x=False, y=True, alpha=0.12)
            pw.setLabel('left', label, **{'color': TEXT_SEC, 'font-size': '9px'})
            pw.setMouseEnabled(x=False, y=False)
            curve = pw.plot(pen=pg.mkPen(color=color, width=1.5))
            layout.addWidget(pw)
            setattr(self, attr, curve)
 
        return gb
 
    # ── Update loop ───────────────────────────────────────────────────────────
    _fps_times: collections.deque = collections.deque(maxlen=30)
 
    def _update(self):
        now = time.time()
        self._fps_times.append(now)
 
        # Drain queue
        new_samples = []
        while self.raw_queue:
            ts, v = self.raw_queue.popleft()
            new_samples.append(v)
 
        if not new_samples:
            return
 
        # Process each sample through DSP pipeline
        for v in new_samples:
            filtered = self.filters.process(v)
            envelope = self.rms_env.update(filtered)
 
            self.raw_buf.append(v)
            self.filt_buf.append(filtered)
            self.env_buf.append(envelope)
            self.feat_window.append(filtered)
 
        # Feature extraction at FEAT_HOP_S intervals
        if now - self._last_feat_update >= FEAT_HOP_S and len(self.feat_window) >= 50:
            win = np.array(self.feat_window)
            self.current_features = extract_features(win)
 
            # Calibration
            if not self.classifier.calibrated:
                self.classifier.update_calibration(self.current_features)
            else:
                self.current_state = self.classifier.classify(self.current_features)
 
            self._last_feat_update = now
 
            # PSD update
            n   = len(win)
            fft = np.abs(np.fft.rfft(win * np.hanning(n))) ** 2
            frq = np.fft.rfftfreq(n, d=1.0 / SAMPLE_RATE)
            self.curve_psd.setData(frq, fft)
            self.mnf_line.setValue(self.current_features.mnf)
 
        # History
        if now - self._last_hist >= 1.0:
            f = self.current_features
            self.rms_hist.append(f.rms * 1000)   # convert to mV
            self.mnf_hist.append(f.mnf)
            self.act_hist.append(f.activation)
            self._last_hist = now
            self.trend_rms.setData(list(self.rms_hist))
            self.trend_mnf.setData(list(self.mnf_hist))
            self.trend_act.setData(list(self.act_hist))
 
        # ── Waveform ──
        self.curve_raw.setData(self.t_buf, list(self.raw_buf))
        self.curve_filt.setData(self.t_buf, list(self.filt_buf))
        self.curve_env.setData(self.t_buf, list(self.env_buf))
        self.curve_env.setData(self.t_buf, [v for v in self.env_buf])
 
        # ── Gauges ──
        f = self.current_features
        act_pct = int(f.activation)
 
        # Effort = normalised RMS (0–100 clipped)
        effort = min(100, int((f.rms / RMS_THRESH_HIGH) * 100))
 
        # Fatigue index: inversely related to MNF (lower freq → more fatigue)
        mnf_ratio = max(0.0, min(1.0, (120 - f.mnf) / 80))  # 120 Hz baseline
        fatigue_idx = int(mnf_ratio * 100)
 
        _, rms_val, rms_bar     = self.rms_gauge
        _, eff_val, eff_bar     = self.stress_gauge
        _, fat_val, fat_bar     = self.fatigue_gauge
 
        rms_val.setText(f"{act_pct}")
        rms_bar.setValue(act_pct)
        eff_val.setText(f"{effort}")
        eff_bar.setValue(effort)
        fat_val.setText(f"{fatigue_idx}")
        fat_bar.setValue(fatigue_idx)
 
        # ── State label ──
        state  = self.current_state
        scolor = STATE_COLORS.get(state, TEXT_SEC)
        self.state_label.setText(state)
        self.state_label.setStyleSheet(f"""
            color: {scolor};
            font-size: 20px;
            font-weight: bold;
            letter-spacing: 3px;
            padding: 12px;
            border: 2px solid {scolor};
            border-radius: 8px;
        """)
        descs = {
            "RELAXED":    "Low muscle tone. Rest or idle state.",
            "FOCUSED":    "Gentle sustained tension. Cognitive engagement.",
            "ACTIVE":     "Strong contraction. Physical task execution.",
            "OVERLOADED": "Erratic high-amplitude bursts. Reduce load.",
            "FATIGUED":   "Power dropping. Mean frequency shifted down.",
            "CALIBRATING":"Hold still. Establishing resting baseline…",
        }
        self.state_desc.setText(descs.get(state, ""))
 
        # ── Feature readouts ──
        self._feat_rms.setText(f"{f.rms * 1000:.2f} mV")
        self._feat_mav.setText(f"{f.mav * 1000:.2f} mV")
        self._feat_mnf.setText(f"{f.mnf:.1f} Hz")
        self._feat_zcr.setText(f"{f.zcr:.1f} /s")
 
        # ── FPS ──
        if len(self._fps_times) >= 2:
            elapsed = self._fps_times[-1] - self._fps_times[0]
            fps = (len(self._fps_times) - 1) / elapsed if elapsed > 0 else 0
            self.fps_label.setText(f"FPS: {fps:.0f}")
 
        # ── Status bar ──
        q_size = len(self.raw_queue)
        mode   = "DEMO" if self.demo else f"{self.port}"
        cal    = "✓ CALIBRATED" if self.classifier.calibrated else "◐ CALIBRATING…"
        self.status_label.setText(
            f"⬤  {mode}  |  {cal}  |  BUF: {q_size}  |  "
            f"RMS: {f.rms*1000:.2f} mV  |  MNF: {f.mnf:.1f} Hz  |  "
            f"PEAK: {f.peak*1000:.1f} mV"
        )
 
    def run(self):
        self.win.show()
        sys.exit(self.app.exec())
 
 
# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="EMG Physiological State Dashboard")
    parser.add_argument("--port", default=None,
                        help="Serial port e.g. COM3 or /dev/ttyUSB0")
    parser.add_argument("--demo", action="store_true",
                        help="Run with synthetic demo signal (no hardware)")
    args = parser.parse_args()
 
    if not args.demo and args.port is None:
        print("ERROR: Provide --port <serial_port> or use --demo")
        print("  Example: python emg_dashboard.py --port COM3")
        print("  Example: python emg_dashboard.py --demo")
        sys.exit(1)
 
    dashboard = EMGDashboard(port=args.port, demo=args.demo)
    dashboard.run()
 
 
if __name__ == "__main__":
    main()
 