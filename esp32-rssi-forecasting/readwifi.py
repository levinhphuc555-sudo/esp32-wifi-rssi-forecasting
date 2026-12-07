import serial
import pandas as pd
import time

# ============================
# CHON COM PORT
# ============================

ser = serial.Serial(
    'COM3',   # SUA COM
    115200
)

data = []

print("BAT DAU THU RSSI TU ESP32")

# ============================
# THU 300 MAU
# ============================

while len(data) < 1500:

    try:

        # Doc Serial
        line = ser.readline().decode().strip()

        # Chuyen thanh int
        rssi = int(line)

        print(
            f"Mau {len(data)+1}: "
            f"RSSI = {rssi} dBm"
        )

        data.append(rssi)

    except Exception as e:

        print("LOI:", e)

# ============================
# LUU CSV
# ============================

df = pd.DataFrame(
    data,
    columns=['RSSI']
)

df.to_csv(
    "wifi_rssi_real.csv",
    index=False
)

print("\nDA LUU FILE wifi_rssi_real.csv")

print(df.head())