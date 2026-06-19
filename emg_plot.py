import serial
import numpy as np
import matplotlib.pyplot as plt
from collections import deque

PORT = "/dev/cu.usbmodem1101"
BAUD = 115200

print("Connecting...")

ser = serial.Serial(PORT, BAUD)

print("Connected!")

WINDOW = 500

data = deque([512]*WINDOW, maxlen=WINDOW)

plt.ion()

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12,8))

line, = ax1.plot(data)

ax1.set_ylim(400,1100)
ax1.set_title("EMG Signal")

bar = ax2.bar(["Activation"], [0])

ax2.set_ylim(0,100)

while True:

    try:

        line_text = ser.readline().decode().strip()

        if line_text == "":
            continue

        value = int(line_text)

        data.append(value)

        signal = np.array(data)

        rms = np.sqrt(np.mean((signal - np.mean(signal))**2))

        activation = min(100, rms/2)

        line.set_ydata(signal)

        bar[0].set_height(activation)

        ax1.set_title(f"EMG Signal | RMS = {rms:.2f}")

        ax2.set_title(f"Activation = {activation:.1f}%")

        plt.pause(0.001)

    except Exception as e:
        print(e)