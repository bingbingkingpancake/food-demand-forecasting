import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer

file_path = 'data/Reviews.csv'
df = pd.read_csv(file_path)

df['datetime'] = pd.to_datetime(df['Time'], unit='s')
df['year_month'] = df['datetime'].dt.to_period('M')

print("Step 1: Data Cleaning Completed.")

monthly_demand = df.groupby('year_month').size().to_timestamp()

plt.figure(figsize=(10, 5))
monthly_demand.plot(title='Food Demand Trend (Monthly Reviews)', marker='o', color='teal')
plt.ylabel('Volume (Number of Reviews)')
plt.grid(True)
plt.savefig('plot/food_demand_trend_monthly.png', dpi=300, bbox_inches='tight')
plt.show()

series = monthly_demand.asfreq('MS').fillna(0)
train, test = series[:-6], series[-6:]

model = ARIMA(train, order=(1, 1, 1))
model_fit = model.fit()
forecast = model_fit.forecast(steps=6)

mae = mean_absolute_error(test, forecast)
print(f"\nStep 3: Baseline Model Evaluation")
print(f"Baseline MAE: {mae:.2f}")

plt.figure(figsize=(10, 5))
plt.plot(test.index, test, label='Actual Demand', marker='o')
plt.plot(test.index, forecast, label='ARIMA Forecast', color='red', linestyle='--', marker='s')
plt.title('Demand Forecasting: Actual vs Baseline (ARIMA)')
plt.legend()
plt.savefig('plot/arima_forecast_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

print("\nStep 4: Running Sentiment Analysis...")
nltk.download('vader_lexicon')
sia = SentimentIntensityAnalyzer()

sample_df = df.head(1000).copy()
sample_df['sentiment_score'] = sample_df['Text'].apply(lambda x: sia.polarity_scores(str(x))['compound'])

sample_df['sentiment_category'] = sample_df['sentiment_score'].apply(
    lambda c: 'Positive' if c >= 0.05 else ('Negative' if c <= -0.05 else 'Neutral')
)

print("--- Sentiment Overview (Top 1000 samples) ---")
print(sample_df['sentiment_category'].value_counts(normalize=True))

plt.figure(figsize=(8, 6))
sns.countplot(x='sentiment_category', data=sample_df, hue='sentiment_category', palette='RdYlGn', order=['Positive', 'Neutral', 'Negative'], legend=False)
plt.title('Consumer Sentiment Distribution')
plt.ylabel('Number of Reviews')
plt.savefig('plot/consumer_sentiment_distribution.png', dpi=300, bbox_inches='tight')
plt.show()

print("\nAll tasks for Mid-term finished successfully!")
