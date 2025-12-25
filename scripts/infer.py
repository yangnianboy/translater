from __future__ import annotations

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import argparse

import torch

from src.data import pad_2d
from src.model import TransformerNMT
from src.tokenizer import SpmTokenizer
from src.utils import device as get_device


def load_latest_ckpt(work_dir: Path) -> Path:
    ckpts = sorted(work_dir.glob("ckpt_step_*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not ckpts:
        raise FileNotFoundError(f"work_dir 下未找到 ckpt_step_*.pt: {work_dir}")
    return ckpts[0]


@torch.no_grad()
def greedy_decode(
    model: TransformerNMT,
    tok: SpmTokenizer,
    src_ids: list[int],
    max_len: int,
) -> list[int]:
    dev = next(model.parameters()).device
    src, src_pad = pad_2d([src_ids], pad_id=tok.special.pad_id)
    memory = model.encode(src.to(dev), src_pad.to(dev))

    ys = [tok.special.bos_id]
    for _ in range(max_len):
        tgt_in, tgt_pad = pad_2d([ys], pad_id=tok.special.pad_id)
        logits = model.decode_step(memory, src_pad.to(dev), tgt_in.to(dev), tgt_pad.to(dev))
        next_id = int(torch.argmax(logits, dim=-1).item())
        ys.append(next_id)
        if next_id == tok.special.eos_id:
            break
    return ys


@torch.no_grad()
def beam_decode(
    model: TransformerNMT,
    tok: SpmTokenizer,
    src_ids: list[int],
    max_len: int,
    beam_size: int,
    length_penalty: float,
) -> list[int]:
    dev = next(model.parameters()).device
    src, src_pad = pad_2d([src_ids], pad_id=tok.special.pad_id)
    memory = model.encode(src.to(dev), src_pad.to(dev))

    beams: list[tuple[list[int], float, bool]] = [([tok.special.bos_id], 0.0, False)]
    for _ in range(max_len):
        new_beams: list[tuple[list[int], float, bool]] = []
        for seq, score, done in beams:
            if done:
                new_beams.append((seq, score, done))
                continue
            tgt_in, tgt_pad = pad_2d([seq], pad_id=tok.special.pad_id)
            logits = model.decode_step(memory, src_pad.to(dev), tgt_in.to(dev), tgt_pad.to(dev))
            logp = torch.log_softmax(logits, dim=-1).squeeze(0)
            topv, topi = torch.topk(logp, k=beam_size)
            for v, i in zip(topv.tolist(), topi.tolist()):
                nxt = int(i)
                seq2 = seq + [nxt]
                done2 = nxt == tok.special.eos_id
                new_beams.append((seq2, score + float(v), done2))

        def norm(s: float, l: int) -> float:
            return s / ((l ** length_penalty) if length_penalty > 0 else 1.0)

        new_beams.sort(key=lambda x: norm(x[1], len(x[0])), reverse=True)
        beams = new_beams[:beam_size]
        if all(d for _, _, d in beams):
            break
    return beams[0][0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work_dir", type=str, default="runs/exp1")
    ap.add_argument("--direction", type=str, choices=["zh2en", "en2zh"], required=True)
    ap.add_argument("--text", type=str, required=True)
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--beam_size", type=int, default=4)
    ap.add_argument("--length_penalty", type=float, default=0.8)
    ap.add_argument("--greedy", action="store_true")
    args = ap.parse_args()

    work_dir = Path(args.work_dir)
    spm_model = work_dir / "spm" / "spm.model"
    if not spm_model.exists():
        raise FileNotFoundError(f"缺少 {spm_model}")

    ckpt_path = load_latest_ckpt(work_dir)
    state = torch.load(ckpt_path, map_location="cpu")
    cfg = state["cfg"]

    tok = SpmTokenizer(spm_model)
    dev = get_device()
    mcfg = cfg["model"]
    model = TransformerNMT(
        vocab_size=tok.vocab_size,
        pad_id=tok.special.pad_id,
        d_model=int(mcfg["d_model"]),
        nhead=int(mcfg["nhead"]),
        num_encoder_layers=int(mcfg["num_encoder_layers"]),
        num_decoder_layers=int(mcfg["num_decoder_layers"]),
        dim_feedforward=int(mcfg["dim_feedforward"]),
        dropout=float(mcfg["dropout"]),
        share_embeddings=bool(mcfg["share_embeddings"]),
        max_len=int(mcfg["max_len"]),
    ).to(dev)
    model.load_state_dict(state["model"])
    model.eval()

    if args.direction == "zh2en":
        src = "<2en> " + args.text
    else:
        src = "<2zh> " + args.text
    src_ids = tok.encode(src, add_bos_eos=True)

    if args.greedy or args.beam_size <= 1:
        out_ids = greedy_decode(model, tok, src_ids, max_len=args.max_len)
    else:
        out_ids = beam_decode(
            model,
            tok,
            src_ids,
            max_len=args.max_len,
            beam_size=args.beam_size,
            length_penalty=args.length_penalty,
        )
    print(tok.decode(out_ids))


if __name__ == "__main__":
    main()


