import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import mean_absolute_error

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

print("正在加载数据并处理异常值...")
df = pd.read_csv('data/final_fusion_data.csv', index_col=0, parse_dates=True)
df = df.sort_index()

df['Demand'] = df['Demand'].fillna(0).astype(float)
df['Sentiment_Score'] = df['Sentiment_Score'].fillna(df['Sentiment_Score'].mean()).astype(float)

scaler_x = MinMaxScaler(feature_range=(0, 1))
scaler_y = MinMaxScaler(feature_range=(0, 1))

scaled_features = scaler_x.fit_transform(df[['Demand', 'Sentiment_Score']])
scaled_target = scaler_y.fit_transform(df[['Demand']])


def create_dataset(features, target, window_size=6):
    X, y = [], []
    for i in range(len(features) - window_size):
        X.append(features[i:(i + window_size), :])
        y.append(target[i + window_size, 0])
    return np.array(X), np.array(y)


window_size = 6
X, y = create_dataset(scaled_features, scaled_target, window_size)

train_size = int(len(X) * 0.8)
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

model = Sequential([
    LSTM(64, activation='tanh', input_shape=(X_train.shape[1], X_train.shape[2]), return_sequences=True),
    Dropout(0.2),
    LSTM(32, activation='tanh'),
    Dropout(0.2),
    Dense(1)
])

model.compile(optimizer='adam', loss='mse')

early_stop = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)

print("开始深度训练模型...")
history = model.fit(
    X_train, y_train,
    epochs=200,
    batch_size=4,
    validation_data=(X_test, y_test),
    callbacks=[early_stop],
    verbose=1,
    shuffle=False
)


print("正在计算预测结果...")
predictions_scaled = model.predict(X_test)
inv_predictions = scaler_y.inverse_transform(predictions_scaled).flatten()
y_test_original = scaler_y.inverse_transform(y_test.reshape(-1, 1)).flatten()

mae_score = mean_absolute_error(y_test_original, inv_predictions)
print(f"\n📊 最终优化后的 MAE: {mae_score:.2f}")

plt.figure(figsize=(14, 7))
test_dates = df.index[-len(y_test):]

plt.plot(test_dates, y_test_original, label='实际需求 (Actual)', color='#1f77b4', marker='o', markersize=4)
plt.plot(test_dates, inv_predictions, label='LSTM 预测 (Predicted)', color='#d62728', linestyle='--', marker='x', markersize=4)

plt.title(f'食品工业需求预测 - 多变量 LSTM 模型\n最终 MAE 指标: {mae_score:.2f}', fontsize=14)
plt.xlabel('日期', fontsize=12)
plt.ylabel('需求量 (评论数)', fontsize=12)
plt.legend()
plt.grid(True, alpha=0.3)

plt.savefig('plot/lstm_forecast_result.png', dpi=300, bbox_inches='tight')
plt.show()

print("✅ 全部流程运行完毕，预测图已保存为 plot/lstm_forecast_result.png")
