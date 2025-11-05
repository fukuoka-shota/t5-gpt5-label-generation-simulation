import pandas as pd
import statistics

df = pd.read_csv("gpt_5_bertscore.csv")
print(df)

precision_list = df["precision"].tolist()
recall_list = df["recall"].tolist()
f1_list = df["f1"].tolist()

precision_mean = statistics.mean(precision_list)
precision_median = statistics.median(precision_list)
precision_sample_std = statistics.stdev(precision_list)
print(f"適合率(precision)の平均値 : {precision_mean}")
print(f"適合率(precision)の中央値 : {precision_median}")
print(f"適合率(precision)の標準偏差 : {precision_sample_std}")

recall_mean = statistics.mean(recall_list)
recall_median = statistics.median(recall_list)
recall_sample_std = statistics.stdev(recall_list)
print(f"再現率(recall)の平均値 : {recall_mean}")
print(f"再現率(recall)の中央値 : {recall_median}")
print(f"再現率(recall)の標準偏差 : {recall_sample_std}")

f1_mean = statistics.mean(f1_list)
f1_median = statistics.median(f1_list)
f1_sample_std = statistics.stdev(f1_list)
print(f"F1値の平均値 : {f1_mean}")
print(f"F1値の中央値 : {f1_median}")
print(f"F1値の標準偏差 : {f1_sample_std}")