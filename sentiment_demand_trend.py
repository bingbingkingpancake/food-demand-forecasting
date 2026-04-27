import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial']

df = pd.read_csv('data/final_fusion_data.csv', index_col=0, parse_dates=True).sort_index()

fig, ax1 = plt.subplots(figsize=(14, 6), dpi=300)

ax1.plot(df.index, df['Demand'], color='blue', linewidth=1.2, label='Monthly Demand')
ax1.set_xlabel('Time', fontsize=12)
ax1.set_ylabel('Demand Volume', color='blue', fontsize=12)
ax1.tick_params(axis='y', labelcolor='blue')

ax2 = ax1.twinx()
ax2.plot(df.index, df['Sentiment_Score'], color='red', linewidth=1.2, alpha=0.8, label='Sentiment Score')
ax2.set_ylabel('Sentiment Score (VADER)', color='red', fontsize=12)
ax2.tick_params(axis='y', labelcolor='red')

plt.title('Correlation between Consumer Sentiment and Food Demand', fontsize=14)

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right')

plt.tight_layout()
plt.savefig('plot/sentiment_demand_trend.png', dpi=300, bbox_inches='tight')
plt.show()
print("Figure 4 saved to plot/sentiment_demand_trend.png")
