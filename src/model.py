from __future__ import annotations

import math

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 512):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


def generate_square_subsequent_mask(sz: int, device: torch.device) -> torch.Tensor:
    m = torch.triu(torch.ones(sz, sz, device=device), diagonal=1).bool()
    return m


class TransformerNMT(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        pad_id: int,
        d_model: int = 512,
        nhead: int = 8,
        num_encoder_layers: int = 6,
        num_decoder_layers: int = 6,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        share_embeddings: bool = True,
        max_len: int = 512,
    ):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.pad_id = int(pad_id)
        self.d_model = int(d_model)

        self.src_embed = nn.Embedding(self.vocab_size, self.d_model, padding_idx=self.pad_id)
        self.tgt_embed = self.src_embed if share_embeddings else nn.Embedding(
            self.vocab_size, self.d_model, padding_idx=self.pad_id
        )
        self.pos = PositionalEncoding(self.d_model, dropout=dropout, max_len=max_len)
        try:
            self.tf = nn.Transformer(
                d_model=self.d_model,
                nhead=nhead,
                num_encoder_layers=num_encoder_layers,
                num_decoder_layers=num_decoder_layers,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                batch_first=True,
                enable_nested_tensor=False,
            )
        except TypeError:
            self.tf = nn.Transformer(
                d_model=self.d_model,
                nhead=nhead,
                num_encoder_layers=num_encoder_layers,
                num_decoder_layers=num_decoder_layers,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                batch_first=True,
            )
        self.proj = nn.Linear(self.d_model, self.vocab_size, bias=False)
        if share_embeddings:
            self.proj.weight = self.src_embed.weight

    def forward(
        self,
        src: torch.Tensor,
        tgt_in: torch.Tensor,
        src_key_padding_mask: torch.Tensor,
        tgt_key_padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        dev = src.device
        tgt_mask = generate_square_subsequent_mask(tgt_in.size(1), device=dev)

        src_e = self.pos(self.src_embed(src) * math.sqrt(self.d_model))
        tgt_e = self.pos(self.tgt_embed(tgt_in) * math.sqrt(self.d_model))
        out = self.tf(
            src=src_e,
            tgt=tgt_e,
            tgt_mask=tgt_mask,
            src_key_padding_mask=src_key_padding_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=src_key_padding_mask,
        )
        return self.proj(out)

    @torch.no_grad()
    def encode(self, src: torch.Tensor, src_key_padding_mask: torch.Tensor) -> torch.Tensor:
        src_e = self.pos(self.src_embed(src) * math.sqrt(self.d_model))
        return self.tf.encoder(src_e, src_key_padding_mask=src_key_padding_mask)

    @torch.no_grad()
    def decode_step(
        self,
        memory: torch.Tensor,
        src_key_padding_mask: torch.Tensor,
        tgt_in: torch.Tensor,
        tgt_key_padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        dev = memory.device
        tgt_mask = generate_square_subsequent_mask(tgt_in.size(1), device=dev)
        tgt_e = self.pos(self.tgt_embed(tgt_in) * math.sqrt(self.d_model))
        out = self.tf.decoder(
            tgt=tgt_e,
            memory=memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=src_key_padding_mask,
        )
        logits = self.proj(out[:, -1:, :])
        return logits.squeeze(1)


