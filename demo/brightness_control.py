import serial
import time
import subprocess

PORT = "/dev/cu.usbmodem1101"
BAUD = 115200

print("Connecting...")

ser = serial.Serial(PORT, BAUD)
time.sleep(2)

print("EMG Brightness Control Started")
print("Relax = dim")
print("Squeeze = bright")

while True:
    try:
        line = ser.readline().decode().strip()

        if not line:
            continue

        if line.startswith("#"):
            continue

        parts = line.split(",")

        if len(parts) != 2:
            continue

        value = int(parts[1])

        # Convert raw ADC to EMG intensity
        emg = abs(value - 512)

        # Ignore tiny fluctuations
        if emg < 10:
            emg = 0

        # Scale EMG to brightness
        brightness = emg / 250.0

        if brightness > 1.0:
            brightness = 1.0

        if brightness < 0.1:
            brightness = 0.1

        print(
            f"ADC={value:4d} | EMG={emg:3d} | Brightness={brightness:.2f}"
        )

        subprocess.run(
            ["brightness", str(brightness)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )

        time.sleep(0.1)

    except Exception as e:
        print("ERROR:", e)