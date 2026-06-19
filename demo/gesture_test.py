import serial
import time
import subprocess

PORT = "/dev/cu.usbmodem1101"
BAUD = 115200

ser = serial.Serial(PORT, BAUD)
time.sleep(2)

triggered = False

print("Waiting for EMG...")

while True:
    try:
        line = ser.readline().decode().strip()

        if line.startswith("#"):
            continue

        parts = line.split(",")

        if len(parts) != 2:
            continue

        timestamp = int(parts[0])
        value = int(parts[1])

        print(value)

        if value > 800 and not triggered:
            print("SQUEEZE DETECTED!")

            subprocess.Popen([
                "open",
                "-a",
                "Google Chrome"
            ])

            triggered = True

        if value < 650:
            triggered = False

    except Exception as e:
        print(e)