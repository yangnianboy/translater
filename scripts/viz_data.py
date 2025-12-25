from __future__ import annotations

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.tokenizer import SpmTokenizer
from src.utils import ensure_dir, read_lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default="data")
    ap.add_argument("--out_dir", type=str, default="runs/viz")
    ap.add_argument("--max_lines", type=int, default=50000)
    ap.add_argument("--spm_model", type=str, default="")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = ensure_dir(args.out_dir)
    max_lines = None if args.max_lines <= 0 else int(args.max_lines)

    en = list(read_lines(data_dir / "train.en", max_lines=max_lines))
    zh = list(read_lines(data_dir / "train.zh", max_lines=max_lines))
    n = min(len(en), len(zh))
    en, zh = en[:n], zh[:n]

    df = pd.DataFrame(
        {
            "en_chars": [len(x) for x in en],
            "zh_chars": [len(x) for x in zh],
        }
    )

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.histplot(df["en_chars"], bins=60, ax=axes[0], color="#4C72B0")
    axes[0].set_title("EN 字符长度分布")
    sns.histplot(df["zh_chars"], bins=60, ax=axes[1], color="#55A868")
    axes[1].set_title("ZH 字符长度分布")
    plt.tight_layout()
    fig.savefig(out_dir / "len_chars.png", dpi=160)
    plt.close(fig)

    if args.spm_model:
        tok = SpmTokenizer(args.spm_model)
        en_tok = [len(tok.encode("<2zh> " + x, add_bos_eos=True)) for x in en]
        zh_tok = [len(tok.encode("<2en> " + x, add_bos_eos=True)) for x in zh]
        df2 = pd.DataFrame({"en_tok_len": en_tok, "zh_tok_len": zh_tok})

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        sns.histplot(df2["en_tok_len"], bins=60, ax=axes[0], color="#4C72B0")
        axes[0].set_title("EN token 长度分布（含方向标记/BOS/EOS）")
        sns.histplot(df2["zh_tok_len"], bins=60, ax=axes[1], color="#55A868")
        axes[1].set_title("ZH token 长度分布（含方向标记/BOS/EOS）")
        plt.tight_layout()
        fig.savefig(out_dir / "len_tokens.png", dpi=160)
        plt.close(fig)

    sample_path = out_dir / "samples.tsv"
    with open(sample_path, "w", encoding="utf-8") as f:
        f.write("en\tzh\n")
        for i in range(min(50, n)):
            f.write(en[i].replace("\t", " ") + "\t" + zh[i].replace("\t", " ") + "\n")

    corr = float(np.corrcoef(df["en_chars"].to_numpy(), df["zh_chars"].to_numpy())[0, 1])
    with open(out_dir / "summary.txt", "w", encoding="utf-8") as f:
        f.write(f"lines={n}\n")
        f.write(f"en_chars_mean={df['en_chars'].mean():.2f}\n")
        f.write(f"zh_chars_mean={df['zh_chars'].mean():.2f}\n")
        f.write(f"corr_en_zh_chars={corr:.4f}\n")

    print(str(out_dir))


if __name__ == "__main__":
    main()


