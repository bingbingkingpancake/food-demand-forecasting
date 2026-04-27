import pandas as pd
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from tqdm import tqdm
import nltk
import os

nltk.download('vader_lexicon')
sia = SentimentIntensityAnalyzer()
tqdm.pandas()


def run_full_process():
    raw_input_path = "data/Reviews.csv"
    output_path = 'data/final_fusion_data.csv'

    if not os.path.exists(raw_input_path):
        print(f"错误：在路径下找不到原始文件：{raw_input_path}")
        return

    print("正在读取原始数据 (56.8万条)...")
    df = pd.read_csv(raw_input_path, usecols=['Id', 'Time', 'Text'])

    print("正在进行基础清洗...")
    df['datetime'] = pd.to_datetime(df['Time'], unit='s')
    df = df.dropna(subset=['Text'])

    print("正在分析评论情感（VADER算法）...")
    df['sentiment_score'] = df['Text'].astype(str).progress_apply(
        lambda x: sia.polarity_scores(x)['compound']
    )

    print("正在按月合并销量与情感分...")
    df.set_index('datetime', inplace=True)

    monthly_data = df.resample('MS').agg({
        'Id': 'count',
        'sentiment_score': 'mean'
    }).rename(columns={'Id': 'Demand', 'sentiment_score': 'Sentiment_Score'})

    monthly_data.to_csv(output_path)
    print(f"\n✅ 处理完成！")
    print(f"融合后的数据已保存至当前目录下的: {output_path}")
    print("前5行预览：")
    print(monthly_data.head())


if __name__ == "__main__":
    run_full_process()
