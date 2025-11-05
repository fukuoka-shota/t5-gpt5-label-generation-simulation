import pandas as pd
from openai import OpenAI
import re
import bert_score
from tqdm import tqdm
import time
import sys
import csv
import os

os.environ["TRANSFORMERS_OFFLINE"] = "1"

def callGPT_API(df:pd.DataFrame, n_sample:int):
    df = df.sample(n=n_sample)
    df = df.reset_index(drop=True)
    df = df.rename(columns={"label":"actual_label"})
    df["generated_label"] = "None"

    client = OpenAI()

    for i in tqdm(range(n_sample)):
        text = df.at[i, "text"]

        prompt = f"""
            質的データ分析SCAT(Steps for Coding and Theorization)を与えられたテクストに対して行ってください。

            SCATは質的データ分析の困難さを克服するために開発された手法です。

            SCATに対する私たちの研究グループの合意した仕様(プロファイル)は以下の通りです。

            プロファイル :
            SCATは以下のようにステップバイステップで、コードを付していきます。質的データ分析SCATは、発話データの文脈を読み取りながら段階的に進めていくため、分析の途中の過程を追うことができます。テキストの文脈を元に段階的にコード化されたコードは後から見直したときに、分析過程の明示化が可能となります。

            以上のプロファイルを基に、下記の通りにステップバイステップで質的データ分析SCATを実行してください。

            <1>データ中の注目すべき語句　(説明 : テクスト中の重要な部分を改変せず、必要に応じて複数抽出し、セミコロン（；）で区切って記入してください。なお、名詞または名詞句で抽出し、一字一句変えずにコードを記入してください。)
            <2>それを言い換えるためのテクスト外の語句 (説明 : <1>で抜き出し、セミコロン(;)で区切られた全ての語句に対して、言い換えるような、テクストにない語句を記入してください。<1>で抜き出した語句が関連する分野や領域の用語を参照し、コードを記入してください。なお、<1>の1つのコードに対して<2>を1つ書いてもかまわないし、2つ以上書いてもかまわないです。ただし、コード間はセミコロン(;)で区切ってください。尚、最大のコード数を9としてください。)
            <3>それを説明するようなテクスト外の概念 (説明 : <2>のコードを説明することのできる概念、語句、文字列を記入してください。<2>で考慮した分野・領域に対して、別分野、別領域の概念の探索を行ってください。なお、複数の<2>のコードに対して、複数の<3>のコードを書いても良いし、複数の<2>に対して1つの<3>を書いても良いです。ただし、コード間はセミコロン(;)で区切ってください。尚、最大のコード数を9としてください。)
            <4>そこから浮かび上がるテーマ・構成概念 (説明 : <1><2><3>のコードに基づいて、それらを表すようなテーマを記入してください。新たな構成概念を創り出して、コード10種類ほど検討し、その中で最適な1つのコードを記入してください。)

            テクスト : {text}

            ...の部分にコードを代入し、以下のような形式で出力してください。それぞれ1つずつコードを生成し、...の部分に代入してください。
            <1>...
            <2>...
            <3>...
            <4>...
            """

        result = client.responses.create(
            model="gpt-5",
            input=prompt,
            reasoning={ "effort": "low" },
            text={ "verbosity": "low" },
        )

        # Responseオブジェクトから文字列を取り出す
        generated_text = result.output_text

        # <4> の部分を正規表現で抽出
        match = re.search(r"<4>(.*)", generated_text)
        if match:
            generated_label = match.group(1).strip()
        else:
            generated_label = "None"

        df.at[i, "generated_label"] = generated_label

    return df

def compute_bertscore(
    predictions: list[str], references: list[str]
) -> dict[str, float]:
    """BERTScoreを算出"""
    # BERTScoreを計算する
    scorer = bert_score.BERTScorer(
        model_type=bert_score.utils.lang2model["ja"],
    )
    p, r, f = scorer.score(
        cands=predictions, refs=references
    )
    return {
        "precision": sum(p.tolist()) / len(p),
        "recall": sum(r.tolist()) / len(r),
        "f1": sum(f.tolist()) / len(f)
    }

start = time.time()

df = pd.read_csv("dataset.csv",keep_default_na=False)
csv_file = "prompt_engineering_bertscore.csv"

for i in tqdm(range(30)):
    df_calledGPT = callGPT_API(df,200) #add n items(n = 100, 300, ..., 1700) as train dataset
    actual_label_list = df_calledGPT["actual_label"].tolist()
    generated_label_list = df_calledGPT["generated_label"].tolist()
    ref_titles = [actual_label.strip() for actual_label in actual_label_list]
    generated_titles = [generated_label.strip() for generated_label in generated_label_list]
    if "None" not in generated_titles:
        bertscore_results = compute_bertscore(generated_titles, ref_titles)
    else:
        sys.exit()

    with open(csv_file, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, ["precision", "recall", "f1"])
        if f.tell() == 0:
            writer.writeheader()
        writer.writerow(bertscore_results)
    print(bertscore_results)
    print(generated_titles)
    print(ref_titles)

end = time.time()
execution_time = end - start
print(f"実行時間 : {execution_time} 秒")