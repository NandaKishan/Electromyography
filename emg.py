import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt

# -------------------------------
# CONFIGURATION
# -------------------------------
fs = 1000  # sampling frequency (Hz)
duration = 3  # seconds
threshold = 0.5  # decision threshold

# -------------------------------
# TIME AXIS
# -------------------------------
t = np.linspace(0, duration, duration * fs)

# -------------------------------
# SIMULATED EMG SIGNAL
# -------------------------------
signal = 0.2 * np.random.randn(len(t))  # baseline noise

def add_burst(start, end, amplitude=2, freq=50):
    signal[start:end] += amplitude * np.sin(2 * np.pi * freq * t[start:end])

# Simulated muscle activations
add_burst(400, 800)
add_burst(1200, 1600)
add_burst(2200, 2600)

# -------------------------------
# SIGNAL PROCESSING
# -------------------------------

# 1. Rectification
rectified = np.abs(signal)

# 2. Low-pass filter (envelope extraction)
def lowpass(data, cutoff=5, fs=1000, order=4):
    b, a = butter(order, cutoff / (0.5 * fs), btype='low')
    return filtfilt(b, a, data)

filtered = lowpass(rectified)

# -------------------------------
# FEATURE EXTRACTION
# -------------------------------
window = filtered[-300:]  # last 300 samples (~0.3s)
mean_val = np.mean(window)
rms_val = np.sqrt(np.mean(window**2))

# -------------------------------
# DECISION LOGIC
# -------------------------------
if mean_val > threshold:
    decision = "MOVE"
    action = "🚗 Robot Moving Forward"
else:
    decision = "STOP"
    action = "⛔ Robot Stopped"

# -------------------------------
# VISUALIZATION
# -------------------------------
plt.style.use('dark_background')

plt.figure(figsize=(12, 5))

plt.plot(t, signal, label="Raw EMG (Simulated)", alpha=0.4)
plt.plot(t, filtered, label="Processed Signal (Envelope)", linewidth=2)

plt.axhline(threshold, linestyle='--', label="Threshold")

plt.title("EMG Signal Processing Pipeline Demo")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.legend()

plt.tight_layout()
plt.show()

# -------------------------------
# OUTPUT
# -------------------------------
print("\n--- FEATURE VALUES ---")
print(f"Mean (MAV): {mean_val:.3f}")
print(f"RMS: {rms_val:.3f}")

print("\n--- CONTROL DECISION ---")
print("Decision:", decision)
print("Action:", action)



