import matplotlib as plt
import pandas as pd
from matplotlib import pyplot as plt

plt.rcParams['font.family'] = 'MS Gothic'

df_100 = pd.read_csv("t5_bertscore_dataset_100.csv")
df_300 = pd.read_csv("t5_bertscore_dataset_300.csv")
df_500 = pd.read_csv("t5_bertscore_dataset_500.csv")
df_700 = pd.read_csv("t5_bertscore_dataset_700.csv")
df_900 = pd.read_csv("t5_bertscore_dataset_900.csv")
df_1100 = pd.read_csv("t5_bertscore_dataset_1100.csv")
df_1300 = pd.read_csv("t5_bertscore_dataset_1300.csv")
df_1500 = pd.read_csv("t5_bertscore_dataset_1500.csv")
df_1700 = pd.read_csv("t5_bertscore_dataset_1700.csv")

# f1 の平均と標準偏差
f1_means = [df_100["f1"].mean(), df_300["f1"].mean(), df_500["f1"].mean(), df_700["f1"].mean(), df_900["f1"].mean(), df_1100["f1"].mean(), df_1300["f1"].mean(), df_1500["f1"].mean(), df_1700["f1"].mean()]
f1_stds  = [df_100["f1"].std(),  df_300["f1"].std(),  df_500["f1"].std(), df_700["f1"].std(), df_900["f1"].std(), df_1100["f1"].std(), df_1300["f1"].std(), df_1500["f1"].std(), df_1700["f1"].std()]
dataset_sizes = [100, 300, 500, 700, 900, 1100, 1300, 1500, 1700]

# プロット
plt.errorbar(dataset_sizes, f1_means, yerr=f1_stds, fmt="o", capsize=5,
             ecolor="red", elinewidth=1.5, markersize=8)

# 軸ラベルと凡例
plt.xlabel("Dataset size (n)")
plt.ylabel("BERTScore (F1)")
plt.xticks(dataset_sizes)

# 図の下にタイトルを配置
plt.figtext(0.5, -0.1, "図. データセット数の変化に対するBERTScore(F1値)",
            wrap=True, ha="center", fontsize=12)

plt.grid(False)
plt.show()