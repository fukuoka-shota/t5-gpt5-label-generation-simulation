import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'MS Gothic'

# --- T5: 各csv読込 ---
df_100  = pd.read_csv("t5_bertscore_dataset_100.csv")
df_300  = pd.read_csv("t5_bertscore_dataset_300.csv")
df_500  = pd.read_csv("t5_bertscore_dataset_500.csv")
df_700  = pd.read_csv("t5_bertscore_dataset_700.csv")
df_900  = pd.read_csv("t5_bertscore_dataset_900.csv")
df_1100 = pd.read_csv("t5_bertscore_dataset_1100.csv")
df_1300 = pd.read_csv("t5_bertscore_dataset_1300.csv")
df_1500 = pd.read_csv("t5_bertscore_dataset_1500.csv")
df_1700 = pd.read_csv("t5_bertscore_dataset_1700.csv")

dataset_sizes = [100, 300, 500, 700, 900, 1100, 1300, 1500, 1700]
dfs = [df_100, df_300, df_500, df_700, df_900, df_1100, df_1300, df_1500, df_1700]

f1_means = [d["f1"].mean() for d in dfs]
f1_stds  = [d["f1"].std()  for d in dfs]

# --- GPT-5: 平均と標準偏差（f1） ---
df_gpt5 = pd.read_csv("gpt_5_bertscore.csv")
gpt5_mean = df_gpt5["f1"].mean()
gpt5_std  = df_gpt5["f1"].std()

# --- プロット（黒、点小さめ） ---
plt.errorbar(
    dataset_sizes,
    f1_means,
    yerr=f1_stds,
    fmt="o",
    color="black",
    ecolor="black",
    elinewidth=1.2,
    capsize=4,
    markersize=4,
    label="T5(mean ± SD)"   # ここはそのままでOK（必要なら平均も入れられる）
)

# --- GPT-5: 平均=実線、±1SD=点線（凡例に数値を表示） ---
plt.axhline(
    gpt5_mean,
    color="black",
    linestyle="-",
    linewidth=1.5,
    label=f"GPT-5 mean = {gpt5_mean:.3f}"
)
plt.axhline(
    gpt5_mean + gpt5_std,
    color="black",
    linestyle=":",
    linewidth=1.2,
    label=f"GPT-5 ± SD"
)
plt.axhline(gpt5_mean - gpt5_std, color="black", linestyle=":", linewidth=1.2)

plt.xlabel("Dataset size (n)")
plt.ylabel("BERTScore (F1)")
plt.xticks(dataset_sizes)

plt.figtext(
    0.5, -0.1,
    "図. データセット数の変化に対するBERTScore(F1値)",
    wrap=True, ha="center", fontsize=12
)

plt.grid(False)
plt.legend()
plt.tight_layout()
plt.show()

