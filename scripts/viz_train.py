from __future__ import annotations

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import argparse

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.utils import ensure_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", type=str, required=True)
    ap.add_argument("--out_dir", type=str, default="")
    args = ap.parse_args()

    log_path = Path(args.log)
    out_dir = ensure_dir(args.out_dir or log_path.parent)
    df = pd.read_csv(log_path)

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(1, 1, figsize=(10, 4))
    sns.lineplot(data=df, x="step", y="loss", ax=ax, color="#4C72B0")
    ax.set_title("训练 loss 曲线")
    ax.set_xlabel("step")
    ax.set_ylabel("loss")
    plt.tight_layout()
    fig.savefig(out_dir / "train_loss.png", dpi=160)
    plt.close(fig)

    if "ppl" in df.columns:
        fig, ax = plt.subplots(1, 1, figsize=(10, 4))
        sns.lineplot(data=df, x="step", y="ppl", ax=ax, color="#55A868")
        ax.set_title("训练 PPL 曲线")
        ax.set_xlabel("step")
        ax.set_ylabel("ppl")
        plt.tight_layout()
        fig.savefig(out_dir / "train_ppl.png", dpi=160)
        plt.close(fig)

    print(str(out_dir))


if __name__ == "__main__":
    main()


