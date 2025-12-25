from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import torch
from torch.utils.data import IterableDataset

from .tokenizer import SpmTokenizer
from .utils import read_lines


@dataclass
class Batch:
    src: torch.Tensor
    tgt_in: torch.Tensor
    tgt_out: torch.Tensor
    src_key_padding_mask: torch.Tensor
    tgt_key_padding_mask: torch.Tensor


def pad_2d(seqs: Sequence[Sequence[int]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(x) for x in seqs)
    bsz = len(seqs)
    out = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    pad_mask = torch.ones((bsz, max_len), dtype=torch.bool)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        pad_mask[i, : len(s)] = False
    return out, pad_mask


class ParallelIterableDataset(IterableDataset):
    def __init__(
        self,
        en_path: str | Path,
        zh_path: str | Path,
        tokenizer: SpmTokenizer,
        direction: str,
        max_lines: int | None = None,
    ):
        self.en_path = str(en_path)
        self.zh_path = str(zh_path)
        self.tok = tokenizer
        self.direction = direction
        self.max_lines = max_lines

    def __iter__(self) -> Iterator[tuple[list[int], list[int]]]:
        en_it = read_lines(self.en_path, self.max_lines)
        zh_it = read_lines(self.zh_path, self.max_lines)
        for en, zh in zip(en_it, zh_it):
            if self.direction == "zh2en":
                src_ids = self.tok.encode("<2en> " + zh, add_bos_eos=True)
                tgt_ids = self.tok.encode(en, add_bos_eos=True)
                yield src_ids, tgt_ids
            elif self.direction == "en2zh":
                src_ids = self.tok.encode("<2zh> " + en, add_bos_eos=True)
                tgt_ids = self.tok.encode(zh, add_bos_eos=True)
                yield src_ids, tgt_ids
            elif self.direction == "both":
                src_ids = self.tok.encode("<2en> " + zh, add_bos_eos=True)
                tgt_ids = self.tok.encode(en, add_bos_eos=True)
                yield src_ids, tgt_ids
                src_ids = self.tok.encode("<2zh> " + en, add_bos_eos=True)
                tgt_ids = self.tok.encode(zh, add_bos_eos=True)
                yield src_ids, tgt_ids
            else:
                raise ValueError("direction must be zh2en/en2zh/both")


def batch_by_tokens(
    examples: Iterator[tuple[list[int], list[int]]],
    max_tokens: int,
) -> Iterator[list[tuple[list[int], list[int]]]]:
    buf: list[tuple[list[int], list[int]]] = []
    max_src = 0
    max_tgt = 0
    for src, tgt in examples:
        max_src = max(max_src, len(src))
        max_tgt = max(max_tgt, len(tgt))
        est = (len(buf) + 1) * (max_src + max_tgt)
        if buf and est > max_tokens:
            yield buf
            buf = []
            max_src = len(src)
            max_tgt = len(tgt)
        buf.append((src, tgt))
    if buf:
        yield buf


def collate_parallel(batch: list[tuple[list[int], list[int]]], pad_id: int) -> Batch:
    src_seqs = [x[0] for x in batch]
    tgt_seqs = [x[1] for x in batch]
    src, src_pad_mask = pad_2d(src_seqs, pad_id=pad_id)
    tgt, tgt_pad_mask = pad_2d(tgt_seqs, pad_id=pad_id)
    tgt_in = tgt[:, :-1]
    tgt_out = tgt[:, 1:]
    tgt_pad_mask_in = tgt_pad_mask[:, :-1]
    return Batch(
        src=src,
        tgt_in=tgt_in,
        tgt_out=tgt_out,
        src_key_padding_mask=src_pad_mask,
        tgt_key_padding_mask=tgt_pad_mask_in,
    )


