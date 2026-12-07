import sys
import io 
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
from sklearn.linear_model import LinearRegression
from tensorflow.keras.callbacks import EarlyStopping
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, GRU, Flatten
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import math

# =====================================================
# 1. DOC DU LIEU RSSI THAT TU FILE CSV
# =====================================================

df = pd.read_csv("wifi_rssi_real.csv")

print("5 MAU DAU TIEN:")
print(df.head())

rssi_data = df['RSSI'].values.reshape(-1,1)

# =====================================================
# 2. LOC NHIEU DON GIAN (MOVING AVERAGE)
# =====================================================

window_size = 2

rssi_filtered = pd.Series(
    rssi_data.flatten()
).rolling(window=window_size).mean()

# Loai bo NaN
rssi_filtered = rssi_filtered.dropna()

rssi_filtered = np.array(
    rssi_filtered
).reshape(-1,1)

# =====================================================
# 3. CHUAN HOA DU LIEU
# =====================================================

scaler = MinMaxScaler(feature_range=(0,1))

rssi_scaled = scaler.fit_transform(
    rssi_filtered
)

# =====================================================
# 4. CHIA TRAIN / TEST THEO THOI GIAN
# =====================================================

train_size = int(len(rssi_scaled) * 0.8)

train_data = rssi_scaled[:train_size]

test_data = rssi_scaled[train_size:]

# =====================================================
# 5. TAO TIME SERIES DATASET
# =====================================================

def create_dataset(dataset, look_back=40, horizon=1):

    X = []
    Y = []

    for i in range(
        len(dataset) - look_back - horizon + 1
    ):

        X.append(
            dataset[i:(i + look_back), 0]
        )

        Y.append(
            dataset[
                i + look_back :
                i + look_back + horizon,
                0
            ]
        )

    return np.array(X), np.array(Y)

look_back = 20

horizons = [1,5,10]

model_types = [
    'AR_Baseline',
    'GRU',
    'LSTM'
]

results = []

# =====================================================
# 6. TRAIN VA TEST
# =====================================================

for h in horizons:

    print("\n")
    print("="*50)
    print(f"DANG TRAIN HORIZON {h}-STEP")
    print("="*50)
  
    X_train, Y_train = create_dataset(
     train_data,
        look_back,
        h
    )

    X_test, Y_test = create_dataset(
        test_data,
        look_back,
        h
    )

    # Reshape cho RNN
    X_train_rnn = np.reshape(
        X_train,
        (X_train.shape[0],
         X_train.shape[1],
         1)
    )

    X_test_rnn = np.reshape(
        X_test,
        (X_test.shape[0],
         X_test.shape[1],
         1)
    )
    dict_predictions = {}
    for m_name in model_types:

        print(f"\nDang train model: {m_name}")

        # =========================================
        # BASELINE: HỒI QUY TUYẾN TÍNH OLS (SCIKIT-LEARN)
        # =========================================
        if m_name == 'AR_Baseline':
            print("Chạy thuật toán OLS ma trận truyền thống...")
            
            # Khởi tạo mô hình OLS
            model = LinearRegression()
            
            # Huấn luyện: Không cần Epoch, không cần hàm tối ưu.
            # Lưu ý: Đưa X_train (2D) vào chứ không phải X_train_rnn (3D)
            model.fit(X_train, Y_train)
            
            # Dự đoán
            test_predict = model.predict(X_test)

        # =========================================
        # MÔ HÌNH AI: GRU VÀ LSTM (KERAS)
        # =========================================
        else:
            model = Sequential()

            if m_name == 'GRU':
                model.add(GRU(64, input_shape=(look_back, 1)))
                model.add(Dense(h))

            elif m_name == 'LSTM':
                model.add(LSTM(64, input_shape=(look_back, 1)))
                model.add(Dense(h))

            # Compile và Train với Gradient Descent
            model.compile(loss='mse', optimizer='adam')
            early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
            # Train model
            history = model.fit(
                X_train_rnn, 
                Y_train, 
                epochs=200, 
                validation_split=0.1,
                batch_size=32, 
                callbacks=[early_stop],
                verbose=1
            )
            
            # Dự đoán
            test_predict = model.predict(X_test_rnn, verbose=0)
            
            if m_name == 'LSTM' and h == 1:
                model.save("wifi_lstm_model.h5")
                print("DA SAVE MODEL")

        # =========================================
        # INVERSE SCALE (ÁP DỤNG CHUNG CHO CẢ 3 MÔ HÌNH)
        # =========================================
        
        # Reshape về 1 cột để scaler hiểu, sau đó trả lại h cột
        test_predict_inv = scaler.inverse_transform(
            test_predict.reshape(-1, 1)
        ).reshape(-1, h)

        Y_test_inv = scaler.inverse_transform(
            Y_test.reshape(-1, 1)
        ).reshape(-1, h)
        dict_predictions[m_name] = test_predict_inv

        # =========================================
        # TINH MAE / RMSE
        # =========================================

        mae = mean_absolute_error(
            Y_test_inv,
            test_predict_inv
        )

        rmse = math.sqrt(
            mean_squared_error(
                Y_test_inv,
                test_predict_inv
            )
        )

        results.append({

            'Horizon': f'{h}-step',

            'Model': m_name,

            'MAE': round(mae,3),

            'RMSE': round(rmse,3)

        })

        print(f"MAE  = {mae:.3f}")
        print(f"RMSE = {rmse:.3f}")
        if m_name == 'LSTM' and h == 1:

            model.save("wifi_lstm_model.h5")

            print("DA SAVE MODEL")

        
    # =========================================
    # VẼ ĐỒ THỊ SO SÁNH TỔNG HỢP 3 MÔ HÌNH
    # =========================================
    if h in [1, 5, 10]:
        # Tạo khung hình lớn hơn một chút để dễ nhìn
        plt.figure(figsize=(14, 6))

        # 1. Vẽ đường Thực tế (Nét liền, đậm, màu xanh dương mặc định)
        plt.plot(Y_test_inv[:70, 0], label='Actual RSSI (Thực tế)', linewidth=2)

        # 2. Vẽ đường AR_Baseline (Nét đứt mỏng, màu xanh lá cây)
        if 'AR_Baseline' in dict_predictions:
            plt.plot(dict_predictions['AR_Baseline'][:70, 0], '--', color='green', alpha=0.7, label='AR_Baseline')

        # 3. Vẽ đường GRU (Nét chấm gạch, màu đỏ)
        if 'GRU' in dict_predictions:
            plt.plot(dict_predictions['GRU'][:70, 0], '-.', color='red', alpha=0.9, label='GRU')

        # 4. Vẽ đường LSTM (Nét chấm chấm, màu cam)
        if 'LSTM' in dict_predictions:
            plt.plot(dict_predictions['LSTM'][:70, 0], ':', color='orange', alpha=0.9, label='LSTM')

        # Trang trí đồ thị
        plt.title(f'So sánh Khả năng Dự đoán RSSI của 3 Mô hình ({h}-step Horizon)')
        plt.xlabel('Thời gian (Index / Mẫu)')
        plt.ylabel('RSSI (dBm)')
        plt.legend(loc='best') # Tự động tìm góc trống để đặt chú thích
        plt.grid(True)
        plt.tight_layout()
        plt.show()

# =====================================================
# 7. BANG KET QUA
# =====================================================

print("\n")
print("="*65)
print("BANG TONG HOP KET QUA")
print("="*65)

print(
    f"{'Horizon':<10} | "
    f"{'Model':<15} | "
    f"{'MAE':<10} | "
    f"{'RMSE':<10}"
)

print("-"*65)

for r in results:

    print(
        f"{r['Horizon']:<10} | "
        f"{r['Model']:<15} | "
        f"{r['MAE']:<10} | "
        f"{r['RMSE']:<10}"
    )