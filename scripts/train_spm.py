from __future__ import annotations

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import argparse

from src.tokenizer import train_sentencepiece_joint
from src.utils import ensure_dir, read_lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default="data")
    ap.add_argument("--out_dir", type=str, default="runs/exp1/spm")
    ap.add_argument("--vocab_size", type=int, default=16000)
    ap.add_argument("--model_type", type=str, default="bpe")
    ap.add_argument("--character_coverage", type=float, default=0.9995)
    ap.add_argument("--max_lines", type=int, default=0)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = ensure_dir(args.out_dir)
    max_lines = None if args.max_lines <= 0 else int(args.max_lines)

    model_path = train_sentencepiece_joint(
        en_lines=read_lines(data_dir / "train.en", max_lines=max_lines),
        zh_lines=read_lines(data_dir / "train.zh", max_lines=max_lines),
        out_dir=out_dir,
        vocab_size=args.vocab_size,
        model_type=args.model_type,
        character_coverage=args.character_coverage,
    )
    print(str(model_path))


if __name__ == "__main__":
    main()


