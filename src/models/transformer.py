"""Encoder/decoder Transformer using explicit attention operations.

Adapted from the project's research notebook. All Boolean masks use True for
blocked keys, matching data.dataset.collate_translation. No nn.Transformer or
nn.MultiheadAttention is used. Width, depth, weight tying (Vaswani et al.,
Section 3.4), and Pre-Norm residual placement (Xiong et al., 2020) remain
configurable while defaulting to the original post-norm untied layout for
full backward compatibility with existing checkpoints and regression tests.
"""

from __future__ import annotations

import math

import torch
from torch import nn


class SelfAttention(nn.Module):
    def __init__(self, embed_size: int, heads: int, dropout: float = 0.0):
        super().__init__()
        if embed_size < 1 or heads < 1 or embed_size % heads:
            raise ValueError("embed_size must be positive and divisible by heads")
        self.heads, self.head_dim = heads, embed_size // heads
        self.values = nn.Linear(embed_size, embed_size, bias=False)
        self.keys = nn.Linear(embed_size, embed_size, bias=False)
        self.queries = nn.Linear(embed_size, embed_size, bias=False)
        self.fc_out = nn.Linear(embed_size, embed_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, values, keys, query, mask=None):
        def split(projection, x):
            return projection(x).reshape(x.size(0), x.size(1), self.heads, self.head_dim).transpose(1, 2)

        values, keys, queries = split(self.values, values), split(self.keys, keys), split(self.queries, query)
        scores = queries @ keys.transpose(-2, -1) / math.sqrt(self.head_dim)
        if mask is not None:
            if mask.dtype != torch.bool:
                raise TypeError("Attention mask must be Boolean; True = blocked")
            scores = scores.masked_fill(mask, float("-inf"))
            # Avoid undefined softmax gradients when every key is blocked.
            scores = scores.masked_fill(mask.all(dim=-1, keepdim=True), 0.0)
        weights = torch.softmax(scores, dim=-1)
        if mask is not None:
            weights = weights.masked_fill(mask, 0.0)
        attended = self.dropout(weights) @ values
        attended = attended.transpose(1, 2).contiguous().reshape(query.shape)
        return self.fc_out(attended)


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, embed_size: int, max_length: int):
        super().__init__()
        if embed_size < 1 or max_length < 1:
            raise ValueError("Position dimensions must be positive")
        positions = torch.arange(max_length).unsqueeze(1)
        frequencies = torch.exp(torch.arange(0, embed_size, 2) * (-math.log(10000.0) / embed_size))
        pe = torch.zeros(max_length, embed_size)
        pe[:, 0::2] = torch.sin(positions * frequencies)
        pe[:, 1::2] = torch.cos(positions * frequencies[:embed_size // 2])
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        if x.size(1) > self.pe.size(1):
            raise ValueError("Sequence exceeds configured positional capacity; do not truncate silently")
        return x + self.pe[:, :x.size(1)].to(dtype=x.dtype)


class EncoderBlock(nn.Module):
    def __init__(self, embed_size, heads, dropout, forward_expansion, pre_norm: bool = False):
        super().__init__()
        self.pre_norm = pre_norm
        self.attention = SelfAttention(embed_size, heads, dropout)
        self.norm1, self.norm2 = nn.LayerNorm(embed_size), nn.LayerNorm(embed_size)
        self.feed_forward = nn.Sequential(
            nn.Linear(embed_size, forward_expansion * embed_size), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(forward_expansion * embed_size, embed_size),
        )
        self.attention_dropout, self.ffn_dropout = nn.Dropout(dropout), nn.Dropout(dropout)

    def forward(self, x, mask=None):
        if self.pre_norm:
            h = self.norm1(x)
            x = x + self.attention_dropout(self.attention(h, h, h, mask))
            return x + self.ffn_dropout(self.feed_forward(self.norm2(x)))
        x = self.norm1(x + self.attention_dropout(self.attention(x, x, x, mask)))
        return self.norm2(x + self.ffn_dropout(self.feed_forward(x)))


class DecoderBlock(nn.Module):
    def __init__(self, embed_size, heads, forward_expansion, dropout, pre_norm: bool = False):
        super().__init__()
        self.pre_norm = pre_norm
        self.self_attention = SelfAttention(embed_size, heads, dropout)
        self.cross_attention = SelfAttention(embed_size, heads, dropout)
        self.feed_forward = nn.Sequential(
            nn.Linear(embed_size, forward_expansion * embed_size), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(forward_expansion * embed_size, embed_size),
        )
        self.norm1, self.norm2, self.norm3 = (nn.LayerNorm(embed_size) for _ in range(3))
        self.dropout1, self.dropout2, self.dropout3 = (nn.Dropout(dropout) for _ in range(3))

    def forward(self, x, enc_out, src_mask=None, trg_mask=None):
        if self.pre_norm:
            h = self.norm1(x)
            x = x + self.dropout1(self.self_attention(h, h, h, trg_mask))
            x = x + self.dropout2(self.cross_attention(enc_out, enc_out, self.norm2(x), src_mask))
            return x + self.dropout3(self.feed_forward(self.norm3(x)))
        x = self.norm1(x + self.dropout1(self.self_attention(x, x, x, trg_mask)))
        x = self.norm2(x + self.dropout2(self.cross_attention(enc_out, enc_out, x, src_mask)))
        return self.norm3(x + self.dropout3(self.feed_forward(x)))


class Encoder(nn.Module):
    def __init__(self, vocab_size, embed_size, layers, heads, expansion, dropout, max_length, pad_idx,
                 pre_norm: bool = False):
        super().__init__()
        self.word_embedding = nn.Embedding(vocab_size, embed_size, padding_idx=pad_idx)
        self.position_encoding = SinusoidalPositionalEncoding(embed_size, max_length)
        self.layers = nn.ModuleList(
            [EncoderBlock(embed_size, heads, dropout, expansion, pre_norm=pre_norm) for _ in range(layers)]
        )
        self.final_norm = nn.LayerNorm(embed_size) if pre_norm else nn.Identity()
        self.dropout, self.scale = nn.Dropout(dropout), math.sqrt(embed_size)

    def forward(self, ids, mask):
        x = self.dropout(self.position_encoding(self.word_embedding(ids) * self.scale))
        for layer in self.layers:
            x = layer(x, mask)
        return self.final_norm(x)


class Decoder(nn.Module):
    def __init__(self, vocab_size, embed_size, layers, heads, expansion, dropout, max_length, pad_idx,
                 pre_norm: bool = False):
        super().__init__()
        self.word_embedding = nn.Embedding(vocab_size, embed_size, padding_idx=pad_idx)
        self.position_encoding = SinusoidalPositionalEncoding(embed_size, max_length)
        self.layers = nn.ModuleList(
            [DecoderBlock(embed_size, heads, expansion, dropout, pre_norm=pre_norm) for _ in range(layers)]
        )
        self.final_norm = nn.LayerNorm(embed_size) if pre_norm else nn.Identity()
        self.dropout, self.scale = nn.Dropout(dropout), math.sqrt(embed_size)
        self.fc_out = nn.Linear(embed_size, vocab_size)

    def forward(self, ids, memory, src_mask, trg_mask):
        x = self.dropout(self.position_encoding(self.word_embedding(ids) * self.scale))
        for layer in self.layers:
            x = layer(x, memory, src_mask, trg_mask)
        return self.fc_out(self.final_norm(x))


class Transformer(nn.Module):
    def __init__(self, src_vocab_size, trg_vocab_size, src_pad_idx=0, trg_pad_idx=0,
                 embed_size=512, num_layers=6, forward_expansion=4, heads=8,
                 dropout=0.1, max_length=256, tie_weights: bool = False, pre_norm: bool = False):
        super().__init__()
        if num_layers < 1 or forward_expansion < 1:
            raise ValueError("Layer count and feed-forward expansion must be positive")
        self.src_pad_idx, self.trg_pad_idx = src_pad_idx, trg_pad_idx
        self.max_length, self.trg_vocab_size = max_length, trg_vocab_size
        self.encoder = Encoder(src_vocab_size, embed_size, num_layers, heads,
                               forward_expansion, dropout, max_length, src_pad_idx, pre_norm=pre_norm)
        self.decoder = Decoder(trg_vocab_size, embed_size, num_layers, heads,
                               forward_expansion, dropout, max_length, trg_pad_idx, pre_norm=pre_norm)
        self._init_weights(embed_size)
        if tie_weights:
            if src_vocab_size != trg_vocab_size:
                raise ValueError("tie_weights requires shared source and target vocab size")
            self.decoder.word_embedding.weight = self.encoder.word_embedding.weight
            self.decoder.fc_out.weight = self.decoder.word_embedding.weight

    def _init_weights(self, embed_size: int):
        for parameter in self.parameters():
            if parameter.dim() > 1:
                nn.init.xavier_uniform_(parameter)
        std = embed_size ** -0.5
        for embedding, pad_idx in (
            (self.encoder.word_embedding, self.src_pad_idx),
            (self.decoder.word_embedding, self.trg_pad_idx),
        ):
            nn.init.normal_(embedding.weight, mean=0.0, std=std)
            if pad_idx is not None:
                with torch.no_grad():
                    embedding.weight[pad_idx].zero_()

    def make_src_mask(self, src):
        return src.eq(self.src_pad_idx)[:, None, None, :]

    def make_trg_mask(self, trg):
        causal = torch.ones(trg.size(1), trg.size(1), dtype=torch.bool, device=trg.device).triu(1)
        return trg.eq(self.trg_pad_idx)[:, None, None, :] | causal[None, None]

    def encode(self, src):
        if src.ndim != 2 or src.size(1) == 0 or src.eq(self.src_pad_idx).all(dim=1).any():
            raise ValueError("Source must contain at least one non-PAD token per sequence")
        mask = self.make_src_mask(src)
        return self.encoder(src, mask), mask

    def decode(self, trg, memory, src_mask):
        if trg.ndim != 2 or trg.size(1) == 0 or trg[:, 0].eq(self.trg_pad_idx).any():
            raise ValueError("Decoder input must begin with a non-PAD token")
        return self.decoder(trg, memory, src_mask, self.make_trg_mask(trg))

    def forward(self, src, trg_input):
        memory, src_mask = self.encode(src)
        return self.decode(trg_input, memory, src_mask)
