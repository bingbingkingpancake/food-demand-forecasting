import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

df = pd.read_csv("data/Reviews.csv")

df["date"] = pd.to_datetime(df["Time"], unit='s')
df = df.set_index("date")

ts = df["Id"].resample("ME").count()

ts_diff = ts.diff().dropna()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

plot_acf(ts_diff, lags=15, ax=ax1)
ax1.set_title("Autocorrelation Function (ACF)")

plot_pacf(ts_diff, lags=15, ax=ax2)
ax2.set_title("Partial Autocorrelation Function (PACF)")

plt.tight_layout()
plt.savefig("plot/ACF_PACF.png", dpi=300)
plt.show()
