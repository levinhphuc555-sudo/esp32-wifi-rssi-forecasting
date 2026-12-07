# ESP32 Wi-Fi RSSI Time-Series Forecasting

This project collects real-time Wi-Fi Received Signal Strength Indicator (RSSI) data using an ESP32 microcontroller and evaluates time-series forecasting models (AR Baseline, LSTM, and GRU) across 1-step, 5-step, and 10-step prediction horizons.

## Repository Structure

* `readwifi.py`: Reads live RSSI values from the ESP32 via Serial (115200 baud) and logs them to CSV.
* `wifi_rssi_real.csv`: Collected Wi-Fi RSSI dataset.
* `do_an_wifi.py`: Data preprocessing, model training, and evaluation script for AR Baseline, LSTM, and GRU.
* `wifi_lstm_model.h5`: Saved trained LSTM model weights.
* `realtime.py`: Real-time RSSI prediction script using the trained model.
* `Ket_Qua_AR_Baseline.png`: Prediction plots for the AR Baseline model.
* `Ket_Qua_LSTM.png`: Prediction plots for the LSTM model.
* `Ket_Qua_GRU.png`: Prediction plots for the GRU model.

## Methodology

1. **Data Collection**: An ESP32 scans Wi-Fi RSSI signals and streams readings to a PC over UART (115200 baud).
2. **Preprocessing**: Applies a Moving Average filter (window size `W = 2`) to reduce instantaneous fading spikes, then formats the sequence using a sliding window (`look_back = 20`).
3. **Models & Horizons**: Compares a linear Autoregressive (AR) baseline against deep learning architectures (LSTM and GRU) for 1-step, 5-step, and 10-step horizons.

## Experimental Results

### 1. AR Baseline
![AR Baseline Results](Ket_Qua_AR_Baseline.png)

### 2. LSTM Model
![LSTM Results](Ket_Qua_LSTM.png)

### 3. GRU Model
![GRU Results](Ket_Qua_GRU.png)

## Usage

Install the required Python packages:

```bash
pip install pyserial pandas numpy matplotlib scikit-learn tensorflow
