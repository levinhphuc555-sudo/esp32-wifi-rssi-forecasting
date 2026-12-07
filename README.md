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
<img width="3496" height="3225" alt="Ket_Qua_AR_Baseline" src="https://github.com/user-attachments/assets/2c8c6f62-43a2-4108-a5e3-d2a848e23d7b" />

### 2. LSTM Model
<img width="3496" height="3225" alt="Ket_Qua_LSTM" src="https://github.com/user-attachments/assets/e880d573-22ba-4609-9656-70987bf43d4b" />

### 3. GRU Model
<img width="3496" height="3225" alt="Ket_Qua_GRU" src="https://github.com/user-attachments/assets/089c31bb-a8af-4d84-a076-2825ce813c82" />

## Usage

Install the required Python packages:

```bash
pip install pyserial pandas numpy matplotlib scikit-learn tensorflow
