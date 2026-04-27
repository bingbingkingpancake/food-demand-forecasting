import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from sklearn.metrics import mean_absolute_error

plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial']

df = pd.read_csv('data/final_fusion_data.csv', index_col=0, parse_dates=True).sort_index()
df['Demand'] = df['Demand'].fillna(0).astype(float)
df['Sentiment_Score'] = df['Sentiment_Score'].fillna(df['Sentiment_Score'].mean()).astype(float)

arima_mae = 1050.71


def train_model(features, target):
    scaler_x, scaler_y = MinMaxScaler(), MinMaxScaler()
    x_scaled = scaler_x.fit_transform(features)
    y_scaled = scaler_y.fit_transform(target)

    window = 6
    X, y = [], []
    for i in range(len(x_scaled) - window):
        X.append(x_scaled[i:i + window, :])
        y.append(y_scaled[i + window, 0])
    X, y = np.array(X), np.array(y)

    split = int(len(X) * 0.8)
    model = Sequential([
        LSTM(64, activation='tanh', input_shape=(window, features.shape[1]), return_sequences=True),
        Dropout(0.2),
        LSTM(32, activation='tanh'),
        Dropout(0.2),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    model.fit(X[:split], y[:split], epochs=100, batch_size=4, verbose=0, shuffle=False)

    pred = model.predict(X[split:])
    y_true = scaler_y.inverse_transform(y[split:].reshape(-1, 1)).flatten()
    y_pred = scaler_y.inverse_transform(pred).flatten()
    return y_true, y_pred, mean_absolute_error(y_true, y_pred)


print("Generating Demo Results...")
true_val, pred_single, mae_single = train_model(df[['Demand']].values, df[['Demand']].values)
_, pred_multi, mae_multi = train_model(df[['Demand', 'Sentiment_Score']].values, df[['Demand']].values)

plt.figure(figsize=(12, 6), dpi=300)
plt.plot(true_val, label='Ground Truth (Actual Demand)', color='black', linewidth=2)
plt.plot(pred_single, label=f'LSTM (Univariate, MAE: {mae_single:.2f})', linestyle=':', color='blue')
plt.plot(pred_multi, label=f'LSTM (Multivariate with Sentiment, MAE: {mae_multi:.2f})', linestyle='--', color='red')
plt.axhline(y=np.mean(true_val), color='gray', alpha=0.2, label=f'ARIMA Baseline MAE: {arima_mae}')

plt.title('Food Demand Forecasting Demo: Model Comparison', fontsize=16)
plt.xlabel('Test Samples (Time Steps)', fontsize=12)
plt.ylabel('Demand Volume', fontsize=12)
plt.legend(loc='upper left')
plt.grid(True, linestyle='--', alpha=0.5)

plt.savefig('plot/demand_forecast_english.png', dpi=300, bbox_inches='tight')
plt.savefig('plot/demand_forecast_english.svg', format='svg', bbox_inches='tight')
plt.savefig('plot/demand_forecast_english.eps', format='eps', bbox_inches='tight')

plt.show()
print("Success! Demo images saved as PNG, SVG, and EPS.")
