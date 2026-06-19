import serial
import time
import subprocess

PORT = "/dev/cu.usbmodem1101"
BAUD = 115200

ser = serial.Serial(PORT, BAUD)
time.sleep(2)

triggered = False

print("EMG Volume Control Started")

while True:
    try:
        line = ser.readline().decode().strip()

        if line.startswith("#"):
            continue

        parts = line.split(",")

        if len(parts) != 2:
            continue

        value = int(parts[1])

        # Strong squeeze
        if value > 800 and not triggered:

            print("Volume Up")

            subprocess.run([
                "osascript",
                "-e",
                "set volume output volume ((output volume of (get volume settings)) + 10)"
            ])

            triggered = True

        # Reset trigger after relaxing
        if value < 650:
            triggered = False

    except Exception as e:
        print(e)