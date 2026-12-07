import serial
import numpy as np
from collections import deque
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
import time

# =========================
# SERIAL ESP32
# =========================

ser = serial.Serial(
    'COM3',
    115200
)

time.sleep(2)

# =========================
# LOAD MODEL
# =========================

model = load_model(
    "wifi_lstm_model.h5",
    compile=False
)

# =========================
# BUFFER
# =========================

buffer = deque(maxlen=20)

# =========================
# SCALER
# =========================

scaler = MinMaxScaler(
    feature_range=(0,1)
)

fake_range = np.array([
    [-100],
    [-30]
])

scaler.fit(fake_range)

print("BAT DAU REALTIME")

# =========================
# LOOP
# =========================

while True:

    if ser.in_waiting:

        line = ser.readline().decode(
            'utf-8',
            errors='ignore'
        ).strip()

        print("NHAN:", line)

        # BO QUA DONG RONG
        if line == "":
            continue

        try:

            # RSSI TU ESP32
            rssi = int(line)

            print("RSSI:", rssi)

            buffer.append(rssi)

            # DU 20 MAU MOI PREDICT
            if len(buffer) == 20:

                arr = np.array(
                    buffer
                ).reshape(-1,1)

                scaled = scaler.transform(arr)

                X = scaled.reshape(
                    1,
                    20,
                    1
                )

                pred = model.predict(
                    X,
                    verbose=0
                )

                pred_inv = scaler.inverse_transform(
                    pred
                )

                pred_value = int(l
                    pred_inv[0][0]
                )

                print(
                    "PREDICT:",
                    pred_value
                )

                # GUI VE ESP32
                ser.write(
                    f"{pred_value}\n".encode()
                )

        except:

            pass