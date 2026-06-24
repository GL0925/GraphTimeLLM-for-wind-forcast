"""
Reprogramming Layer — 与 Time-LLM 原论文一致

多头交叉注意力：query = patch embedding, key/value = word embeddings
将时序 patch 表示映射到 LLM 的隐藏空间。
"""

from math import sqrt

import torch
import torch.nn as nn


class ReprogrammingLayer(nn.Module):
    """Reprogramming Layer（与 TimeLLM 原论文一致）。"""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_llm: int = 768,
        d_keys: int | None = None,
        attention_dropout: float = 0.1,
    ):
        super().__init__()
        d_keys = d_keys or (d_model // n_heads)
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_llm, d_keys * n_heads)
        self.value_projection = nn.Linear(d_llm, d_keys * n_heads)
        self.out_projection = nn.Linear(d_keys * n_heads, d_llm)
        self.n_heads = n_heads
        self.dropout = nn.Dropout(attention_dropout)

    def forward(
        self,
        target_embedding: torch.Tensor,
        source_embedding: torch.Tensor,
        value_embedding: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, seq_len, _ = target_embedding.shape
        num_source, _ = source_embedding.shape
        num_heads = self.n_heads

        query = self.query_projection(target_embedding).view(
            batch_size, seq_len, num_heads, -1)
        key = self.key_projection(source_embedding).view(
            num_source, num_heads, -1)
        value = self.value_projection(value_embedding).view(
            num_source, num_heads, -1)

        head_dim = query.shape[-1]
        scale = 1.0 / sqrt(head_dim)
        scores = torch.einsum("blhe,she->bhls", query, key)
        attention = self.dropout(torch.softmax(scale * scores, dim=-1))
        reprogrammed = torch.einsum("bhls,she->blhe", attention, value)

        reprogrammed = reprogrammed.reshape(batch_size, seq_len, -1)
        return self.out_projection(reprogrammed)
