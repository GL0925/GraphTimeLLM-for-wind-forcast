"""
LoRA (Low-Rank Adaptation) 模块

LoRALinear: 冻结原始层权重，旁路加入低秩更新。
  output = frozen_layer(x) + scale * B(A(x))

兼容 nn.Linear 和 HuggingFace transformers 的 Conv1D（GPT2 MLP 使用）。
"""

from math import sqrt

import torch
import torch.nn as nn


def _get_features(layer: nn.Module) -> tuple[int, int]:
    """获取层的 (in_features, out_features)，兼容 nn.Linear 和 HF Conv1D。

    HuggingFace Conv1D 的权重 shape 为 (nx, nf)，其中 nx=in, nf=out。
    nn.Linear 的权重 shape 为 (out, in)。
    """
    if hasattr(layer, "in_features"):
        return layer.in_features, layer.out_features
    elif hasattr(layer, "nf"):
        return layer.weight.shape[0], layer.nf
    else:
        weight = layer.weight
        if hasattr(layer, "nf"):
            return weight.shape[0], weight.shape[1]
        return weight.shape[1], weight.shape[0]


class LoRALinear(nn.Module):
    """LoRA 包装层：冻结原始层，旁路加入低秩更新。

    兼容 nn.Linear 和 HuggingFace Conv1D。
    """

    def __init__(self, original_layer: nn.Module, rank: int = 4, alpha: float = 1.0):
        super().__init__()
        self.original_layer = original_layer
        in_features, out_features = _get_features(original_layer)

        for param in self.original_layer.parameters():
            param.requires_grad = False

        self.lora_down = nn.Linear(in_features, rank, bias=False)
        self.lora_up = nn.Linear(rank, out_features, bias=False)
        self.scale = alpha / rank

        nn.init.kaiming_uniform_(self.lora_down.weight, a=sqrt(5))
        nn.init.zeros_(self.lora_up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        original_output = self.original_layer(x)
        lora_output = self.lora_up(self.lora_down(x)) * self.scale
        return original_output + lora_output
