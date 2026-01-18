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

# --- GPT-5: csv読込 ---
df_gpt5 = pd.read_csv("gpt_5_bertscore.csv")

def plot_metric(metric: str, title_jp: str):
    # T5: 平均・標準偏差
    means = [d[metric].mean() for d in dfs]
    stds  = [d[metric].std()  for d in dfs]

    # GPT-5: 平均・標準偏差
    gpt_mean = df_gpt5[metric].mean()
    gpt_std  = df_gpt5[metric].std()

    # --- プロット（黒、点小さめ） ---
    plt.figure()
    plt.errorbar(
        dataset_sizes,
        means,
        yerr=stds,
        fmt="o",
        color="black",
        ecolor="black",
        elinewidth=1.2,
        capsize=4,
        markersize=4,
        label=f"T5({metric}) mean ± SD"
    )

    # --- GPT-5: 平均=実線、±1SD=点線（凡例に数値を表示） ---
    plt.axhline(
        gpt_mean,
        color="black",
        linestyle="-",
        linewidth=1.5,
        label=f"GPT-5 mean = {gpt_mean:.3f}"
    )
    plt.axhline(
        gpt_mean + gpt_std,
        color="black",
        linestyle=":",
        linewidth=1.2,
        label="GPT-5 ± SD"
    )
    plt.axhline(gpt_mean - gpt_std, color="black", linestyle=":", linewidth=1.2)

    plt.xlabel("Dataset size (n)")
    plt.ylabel(f"BERTScore ({metric})")
    plt.xticks(dataset_sizes)

    plt.figtext(
        0.5, -0.1,
        title_jp,
        wrap=True, ha="center", fontsize=12
    )

    plt.grid(False)
    plt.legend()
    plt.tight_layout()
    plt.show()

# --- 3つ出す ---
plot_metric("precision", "図. データセット数の変化に対するBERTScore(Precision)")
plot_metric("recall",    "図. データセット数の変化に対するBERTScore(Recall)")
plot_metric("f1",        "図. データセット数の変化に対するBERTScore(F1値)")
