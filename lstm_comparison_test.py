import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from sklearn.metrics import mean_absolute_error

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

df = pd.read_csv('data/final_fusion_data.csv', index_col=0, parse_dates=True).sort_index()
df['Demand'] = df['Demand'].fillna(0).astype(float)
df['Sentiment_Score'] = df['Sentiment_Score'].fillna(df['Sentiment_Score'].mean()).astype(float)

features_with_s = df[['Demand', 'Sentiment_Score']].values
features_no_s = df[['Demand']].values
target = df[['Demand']].values


def train_and_predict(features, target_val, label):
    sc_x = MinMaxScaler(feature_range=(0, 1))
    sc_y = MinMaxScaler(feature_range=(0, 1))

    x_scaled = sc_x.fit_transform(features)
    y_scaled = sc_y.fit_transform(target_val)

    window_size = 6
    X, y = [], []
    for i in range(len(x_scaled) - window_size):
        X.append(x_scaled[i:i + window_size, :])
        y.append(y_scaled[i + window_size, 0])
    X, y = np.array(X), np.array(y)

    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    model = Sequential([
        LSTM(64, activation='tanh', input_shape=(X_train.shape[1], X_train.shape[2]), return_sequences=True),
        Dropout(0.2),
        LSTM(32, activation='tanh'),
        Dropout(0.2),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    model.fit(X_train, y_train, epochs=100, batch_size=4, verbose=0, shuffle=False)

    pred = model.predict(X_test)
    inv_pred = sc_y.inverse_transform(pred).flatten()
    actual = sc_y.inverse_transform(y_test.reshape(-1, 1)).flatten()

    return actual, inv_pred, mean_absolute_error(actual, inv_pred)


print("正在训练：纯销量 LSTM...")
act, pred_no, mae_no = train_and_predict(features_no_s, target, "纯销量")

print("正在训练：销量+情感 LSTM...")
_, pred_with, mae_with = train_and_predict(features_with_s, target, "带情感")

plt.figure(figsize=(12, 6))
plt.plot(act, label='实际需求', color='black', linewidth=2)
plt.plot(pred_no, label=f'纯销量预测 (MAE: {mae_no:.2f})', linestyle='--')
plt.plot(pred_with, label=f'销量+情感预测 (MAE: {mae_with:.2f})', color='red')
plt.title('情感分析对 LSTM 预测精度的影响对比')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('plot/lstm_sentiment_impact_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

print(f"\n实验结论：")
print(f"不带情感分析的 MAE: {mae_no:.2f}")
print(f"带情感分析后的 MAE: {mae_with:.2f}")
print(f"精度提升比例: {((mae_no - mae_with) / mae_no * 100):.2f}%")
