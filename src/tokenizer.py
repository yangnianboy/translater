from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import sentencepiece as spm

from .utils import SpecialTokens


class SpmTokenizer:
    def __init__(self, model_path: str | Path):
        self.model_path = str(model_path)
        self.sp = spm.SentencePieceProcessor()
        self.sp.Load(self.model_path)
        self.special = SpecialTokens(
            pad_id=int(self.sp.pad_id()),
            bos_id=int(self.sp.bos_id()),
            eos_id=int(self.sp.eos_id()),
        )

    @property
    def vocab_size(self) -> int:
        return int(self.sp.GetPieceSize())

    def encode(self, text: str, add_bos_eos: bool = True) -> list[int]:
        ids = list(self.sp.EncodeAsIds(text))
        if add_bos_eos:
            ids = [self.special.bos_id] + ids + [self.special.eos_id]
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        ids = [int(x) for x in ids]
        ids = [x for x in ids if x not in (self.special.bos_id, self.special.eos_id, self.special.pad_id)]
        return self.sp.DecodeIds(ids)


def train_sentencepiece_joint(
    en_lines: Iterable[str],
    zh_lines: Iterable[str],
    out_dir: str | Path,
    vocab_size: int = 16000,
    model_type: str = "bpe",
    character_coverage: float = 0.9995,
) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_txt = out_dir / "spm_train.txt"
    with open(train_txt, "w", encoding="utf-8") as f:
        for x in en_lines:
            f.write(x.replace("\t", " ").strip() + "\n")
        for x in zh_lines:
            f.write(x.replace("\t", " ").strip() + "\n")

    prefix = str(out_dir / "spm")
    spm.SentencePieceTrainer.Train(
        input=str(train_txt),
        model_prefix=prefix,
        vocab_size=int(vocab_size),
        model_type=model_type,
        character_coverage=float(character_coverage),
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,
        user_defined_symbols=["<2en>", "<2zh>"],
    )
    return Path(prefix + ".model")


