from __future__ import annotations

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import argparse
import math
import time

import pandas as pd
import torch
import torch.nn as nn
import yaml
from tqdm import tqdm

from src.data import ParallelIterableDataset, batch_by_tokens, collate_parallel
from src.model import TransformerNMT
from src.tokenizer import SpmTokenizer
from src.utils import device as get_device, ensure_dir, set_seed


def load_cfg(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def linear_warmup(step: int, warmup_steps: int) -> float:
    if warmup_steps <= 0:
        return 1.0
    return min(1.0, step / warmup_steps)


def latest_ckpt(work_dir: Path) -> Path | None:
    ckpts = sorted(work_dir.glob("ckpt_step_*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    return ckpts[0] if ckpts else None


@torch.no_grad()
def eval_loss(
    model: TransformerNMT,
    batches: list[list[tuple[list[int], list[int]]]],
    pad_id: int,
    criterion: nn.Module,
    dev: torch.device,
) -> float:
    model.eval()
    total = 0.0
    n = 0
    for group in batches:
        b = collate_parallel(group, pad_id=pad_id)
        logits = model(
            b.src.to(dev),
            b.tgt_in.to(dev),
            b.src_key_padding_mask.to(dev),
            b.tgt_key_padding_mask.to(dev),
        )
        loss = criterion(logits.reshape(-1, logits.size(-1)), b.tgt_out.to(dev).reshape(-1))
        total += float(loss.item())
        n += 1
    model.train()
    return total / max(1, n)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="config.yaml")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    cfg = load_cfg(args.config)
    set_seed(int(cfg.get("seed", 42)))

    data_dir = Path(cfg["data_dir"])
    work_dir = ensure_dir(cfg["work_dir"])
    spm_dir = ensure_dir(work_dir / "spm")
    spm_model = spm_dir / "spm.model"
    if not spm_model.exists():
        raise FileNotFoundError(f"缺少 {spm_model}，先运行: python scripts/train_spm.py --data_dir {data_dir} --out_dir {spm_dir}")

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

    tcfg = cfg["train"]
    lr = float(tcfg["lr"])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=float(tcfg["weight_decay"]))
    criterion = nn.CrossEntropyLoss(
        ignore_index=tok.special.pad_id,
        label_smoothing=float(tcfg.get("label_smoothing", 0.0)),
    )

    step = 0
    if args.resume:
        ckpt = latest_ckpt(work_dir)
        if ckpt is not None:
            state = torch.load(ckpt, map_location="cpu")
            model.load_state_dict(state["model"])
            opt.load_state_dict(state["opt"])
            step = int(state.get("step", 0))

    en_path = data_dir / "train.en"
    zh_path = data_dir / "train.zh"

    max_lines = tcfg.get("max_lines")
    max_lines = None if max_lines in (None, "null") else int(max_lines)

    valid_pairs: list[tuple[list[int], list[int]]] = []
    valid_n = 2000
    tmp_it = iter(ParallelIterableDataset(en_path, zh_path, tok, direction="both", max_lines=max_lines))
    for _ in range(valid_n):
        try:
            valid_pairs.append(next(tmp_it))
        except StopIteration:
            break
    valid_batches = list(batch_by_tokens(iter(valid_pairs), max_tokens=int(tcfg["max_tokens_per_batch"])))
    skip_examples = len(valid_pairs)

    def make_train_iter():
        it = iter(ParallelIterableDataset(en_path, zh_path, tok, direction="both", max_lines=max_lines))
        for _ in range(skip_examples):
            try:
                next(it)
            except StopIteration:
                break
        return it

    log_path = work_dir / "train_log.csv"
    rows: list[dict] = []

    model.train()
    pbar = tqdm(total=int(tcfg["epochs"]), desc="epochs", dynamic_ncols=True)
    start_time = time.time()

    try:
        for epoch in range(int(tcfg["epochs"])):
            ex_iter = make_train_iter()
            for group in batch_by_tokens(ex_iter, max_tokens=int(tcfg["max_tokens_per_batch"])):
                step += 1
                b = collate_parallel(group, pad_id=tok.special.pad_id)

                warm = linear_warmup(step, int(tcfg["warmup_steps"]))
                for pg in opt.param_groups:
                    pg["lr"] = lr * warm

                logits = model(
                    b.src.to(dev),
                    b.tgt_in.to(dev),
                    b.src_key_padding_mask.to(dev),
                    b.tgt_key_padding_mask.to(dev),
                )
                loss = criterion(logits.reshape(-1, logits.size(-1)), b.tgt_out.to(dev).reshape(-1))

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(tcfg["clip_grad_norm"]))
                opt.step()

                if step % int(tcfg["log_every"]) == 0:
                    elapsed = time.time() - start_time
                    rows.append(
                        {
                            "step": step,
                            "epoch": epoch,
                            "loss": float(loss.item()),
                            "ppl": float(math.exp(min(20.0, loss.item()))),
                            "lr": float(opt.param_groups[0]["lr"]),
                            "sec": float(elapsed),
                        }
                    )
                    pd.DataFrame(rows).to_csv(log_path, index=False)
                    rows.clear()

                if step % int(tcfg["eval_every"]) == 0 and valid_batches:
                    v = eval_loss(
                        model, valid_batches[: min(50, len(valid_batches))], tok.special.pad_id, criterion, dev
                    )
                    with open(work_dir / "eval.txt", "a", encoding="utf-8") as f:
                        f.write(f"{step}\t{v}\t{math.exp(min(20.0, v))}\n")

                if step % int(tcfg["save_every"]) == 0:
                    ckpt_path = work_dir / f"ckpt_step_{step}.pt"
                    torch.save(
                        {
                            "step": step,
                            "cfg": cfg,
                            "spm_model": str(spm_model),
                            "model": model.state_dict(),
                            "opt": opt.state_dict(),
                        },
                        ckpt_path,
                    )

            pbar.update(1)
    except KeyboardInterrupt:
        pass
    finally:
        pbar.close()
    ckpt_path = work_dir / f"ckpt_step_{step}.pt"
    torch.save(
        {
            "step": step,
            "cfg": cfg,
            "spm_model": str(spm_model),
            "model": model.state_dict(),
            "opt": opt.state_dict(),
        },
        ckpt_path,
    )
    print(str(ckpt_path))


if __name__ == "__main__":
    main()


