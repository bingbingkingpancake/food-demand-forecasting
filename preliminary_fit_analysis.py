import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

df = pd.read_csv("data/Reviews.csv")
df["date"] = pd.to_datetime(df["Time"], unit="s")
df = df.set_index("date")

ts = df["Id"].resample("ME").count()
data = ts.values.reshape(-1, 1)

scaler = MinMaxScaler()
data_scaled = scaler.fit_transform(data)


def create_sequences(data, time_step=1):
    X, y = [], []
    for i in range(len(data) - time_step):
        X.append(data[i : i + time_step, 0])
        y.append(data[i + time_step, 0])
    return np.array(X), np.array(y)


time_step = 1
X, y = create_sequences(data_scaled, time_step)
X = X.reshape(X.shape[0], X.shape[1], 1)

model = Sequential()
model.add(LSTM(50, return_sequences=True, input_shape=(time_step, 1)))
model.add(LSTM(50, return_sequences=False))
model.add(Dense(25))
model.add(Dense(1))
model.compile(optimizer="adam", loss="mean_squared_error")

model.fit(X, y, batch_size=2, epochs=50)

predictions = model.predict(X)
predictions = scaler.inverse_transform(predictions)
y_true = scaler.inverse_transform(y.reshape(-1, 1))

plt.figure(figsize=(12, 5))
plt.plot(y_true, label="Actual Demand", linewidth=2)
plt.plot(predictions, label="LSTM Predicted Demand", linewidth=2)
plt.title("Preliminary Fit Analysis of the LSTM Model")
plt.xlabel("Time Index")
plt.ylabel("Demand Count")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("plot/LSTM_Preliminary_Fit.png", dpi=300)
plt.show()
