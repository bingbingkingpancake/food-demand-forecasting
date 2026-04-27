import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

df = pd.read_csv('data/final_fusion_data.csv', index_col=0, parse_dates=True).sort_index()
df = df[df['Demand'] > 0]

scaler_x = StandardScaler()
scaler_y = StandardScaler()

x_scaled = scaler_x.fit_transform(df[['Demand', 'Sentiment_Score']])
y_scaled = scaler_y.fit_transform(df[['Demand']])

X, y = [], []
for i in range(len(x_scaled) - 6):
    X.append(x_scaled[i:i+6])
    y.append(y_scaled[i+6])
X, y = np.array(X), np.array(y)

model = Sequential([
    LSTM(32, input_shape=(6, 2), activation='tanh', return_sequences=False),
    Dropout(0.2),
    Dense(1)
])

model.compile(optimizer=Adam(learning_rate=0.0001), loss='mse')

history = model.fit(X, y, epochs=100, batch_size=4, validation_split=0.2,
                    verbose=1, shuffle=False)

plt.figure(figsize=(10, 5), dpi=300)
if not np.isnan(history.history['loss']).all():
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.title('Figure 2: Model Training Convergence (Success)')
    plt.xlabel('Epochs')
    plt.ylabel('Normalized Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('plot/model_training_convergence.png', dpi=300, bbox_inches='tight')
    plt.savefig('plot/model_training_convergence.svg', format='svg', bbox_inches='tight')
    plt.show()
else:
    print("❌ 警告：依然检测到 NaN，请检查数据集是否包含无穷大值。")
