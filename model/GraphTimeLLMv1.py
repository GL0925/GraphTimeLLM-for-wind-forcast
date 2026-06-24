"""GraphTimeLLMv1 first-stage refactor.

This version keeps the public class name and joint-input contract, but replaces
the previous LLM-heavy pipeline with a two-part spatiotemporal backbone:

1. Spatial graph mixing over stations for each time patch.
2. Temporal Transformer encoding over patches for each station.

The output is a direct multi-step regression head that predicts the next
pred_len steps for every station at once.
"""

from __future__ import annotations

import os
from typing import Optional

import torch
import torch.nn as nn

from model.model_layers.decomposition import FourierDecomp, series_decomp
from model.model_layers.spatial_graph import GATLayer, build_knn_graph, load_station_coords
try:
    from transformers import GPT2Model
except Exception:  # pragma: no cover - optional dependency
    GPT2Model = None
try:
    from transformers import GPT2Config
except Exception:
    GPT2Config = None
try:
    from safetensors.torch import safe_open
except Exception:
    safe_open = None


class RevIN(nn.Module):
    """Per-station RevIN for [B, S, T, F] or [B, T, F] inputs."""

    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        self.mean = None
        self.stdev = None
        if self.affine:
            self.affine_weight = nn.Parameter(torch.ones(self.num_features))
            self.affine_bias = nn.Parameter(torch.zeros(self.num_features))

    def forward(self, x: torch.Tensor, mode: str):
        if mode == "norm":
            reduce_dim = x.ndim - 2
            self.mean = torch.mean(x, dim=reduce_dim, keepdim=True).detach()
            self.stdev = torch.sqrt(
                torch.var(x, dim=reduce_dim, keepdim=True, unbiased=False) + self.eps
            ).detach()
            x = (x - self.mean) / self.stdev
            if self.affine:
                x = x * self.affine_weight + self.affine_bias
            return x
        if mode == "denorm":
            if self.affine:
                x = (x - self.affine_bias) / (self.affine_weight + self.eps * self.eps)
            return x * self.stdev + self.mean
        raise ValueError(f"Unsupported mode: {mode}")


class PatchEmbedding(nn.Module):
    def __init__(self, c_in: int, d_model: int, patch_len: int, stride: int, seq_len: int, dropout: float):
        super().__init__()
        self.c_in = c_in
        self.d_model = d_model
        self.patch_len = patch_len
        self.stride = stride
        self.seq_len = seq_len
        self.padding = nn.ReplicationPad1d((0, stride))
        self.proj = nn.Linear(patch_len * c_in, d_model)
        self.dropout = nn.Dropout(dropout)
        self.patch_nums = (seq_len - patch_len) // stride + 1 + 1
        self.position = nn.Parameter(torch.randn(1, self.patch_nums, d_model) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, num_stations, seq_len, num_features = x.shape
        x = x.reshape(batch_size * num_stations, seq_len, num_features).permute(0, 2, 1)
        x = self.padding(x)
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        num_patches = x.shape[2]
        x = x.permute(0, 2, 1, 3).reshape(batch_size * num_stations, num_patches, -1)
        x = self.proj(x)
        x = self.dropout(x)
        x = x + self.position[:, :num_patches, :]
        return x.reshape(batch_size, num_stations, num_patches, self.d_model)


class SpatialGraphBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float):
        super().__init__()
        self.gat = GATLayer(d_model, d_model, num_heads=num_heads, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, adj_weight: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.gat(x, adj_weight)
        x = self.norm1(x + residual)
        residual = x
        x = self.ffn(x)
        x = self.norm2(x + residual)
        return x


class ForecastHead(nn.Module):
    def __init__(self, d_model: int, d_ff: int, pred_len: int, dropout: float):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(d_model * 2, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, pred_len),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = x.mean(dim=-1)
        last_token = x[..., -1]
        x = torch.cat([pooled, last_token], dim=-1)
        return self.proj(x)





class GPT2TemporalEncoder(nn.Module):
    """Use GPT-2 transformer layers as a temporal encoder.

    Maps continuous patch embeddings into GPT-2 hidden space, runs the
    first `n_layers` transformer blocks, and projects back.
    """

    def __init__(self, d_model: int, gpt2_path: str = "gpt2", n_layers: int = 3, freeze: bool = True):
        super().__init__()
        if GPT2Model is None:
            raise RuntimeError("transformers.GPT2Model is required for GPT2TemporalEncoder")

        # Prefer safetensors partial loading when available
        if safe_open is not None and os.path.isdir(gpt2_path):
            # look for a .safetensors file in the folder
            candidates = [os.path.join(gpt2_path, fn) for fn in os.listdir(gpt2_path) if fn.endswith('.safetensors')]
            safetensors_path = candidates[0] if candidates else None
        elif safe_open is not None and os.path.isfile(gpt2_path) and gpt2_path.endswith('.safetensors'):
            safetensors_path = gpt2_path
        else:
            safetensors_path = None

        if safetensors_path is not None and GPT2Config is not None:
            # load config and build a small GPT2Model with n_layers and tiny embeddings
            cfg = GPT2Config.from_pretrained(gpt2_path)
            cfg.n_layer = int(n_layers)
            # reduce vocab size so embedding tensors are small in memory (we won't use them)
            cfg.vocab_size = 1
            small_model = GPT2Model(cfg)
            # load only transformer block weights and ln_f (skip wte/wpe to save memory unless requested)
            state = {}
            with safe_open(safetensors_path, framework='pt', device='cpu') as f:
                keys = list(f.keys())
                prefixes = []
                for i in range(int(n_layers)):
                    prefixes.append(f'h.{i}.')
                for k in keys:
                    if any(k.startswith(p) for p in prefixes) or k.startswith('ln_f'):
                        state[k] = f.get_tensor(k)
                    # embeddings omitted to save memory (not needed when passing inputs_embeds)
            # load into small_model
            small_model.load_state_dict(state, strict=False)
            self.gpt = small_model
            gpt_hidden = cfg.n_embd
        else:
            # fallback to HF loader (may load whole model into memory)
            self.gpt = GPT2Model.from_pretrained(gpt2_path)
            # keep only the first n_layers
            self.gpt.h = nn.ModuleList(self.gpt.h[:max(1, int(n_layers))])
            gpt_hidden = self.gpt.config.n_embd
        self.in_proj = nn.Linear(d_model, gpt_hidden)
        self.out_proj = nn.Linear(gpt_hidden, d_model)

        if freeze:
            for p in self.gpt.parameters():
                p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, seq, d_model]
        inputs_embeds = self.in_proj(x)
        outputs = self.gpt(inputs_embeds=inputs_embeds, return_dict=True)
        h = outputs.last_hidden_state
        return self.out_proj(h)


def _normalize_adjacency(adj_weight: torch.Tensor) -> torch.Tensor:
    row_sum = adj_weight.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return adj_weight / row_sum


def _build_default_adjacency(num_stations: int) -> torch.Tensor:
    if num_stations <= 1:
        return torch.ones(num_stations, num_stations, dtype=torch.float32)
    adj = torch.full((num_stations, num_stations), 1.0 / num_stations, dtype=torch.float32)
    adj.fill_diagonal_(1.0)
    return _normalize_adjacency(adj)


def _resolve_station_ids(
    num_stations: int,
    station_ids: Optional[list[int]] = None,
    turb_ids: Optional[list[int]] = None,
) -> Optional[list[int]]:
    ids = station_ids if station_ids is not None else turb_ids
    if ids is None:
        return None
    if len(ids) != num_stations:
        return None
    return [int(station_id) for station_id in ids]


class GraphTimeLLMv1(nn.Module):
    """First-stage GraphTimeLLMv1: graph + temporal transformer + direct 24-step head.

    Public contract:
      - input:  [B, S, T, F]
      - output: [B, S, pred_len]

    The constructor exposes only the parameters used by the first-stage model.
    """

    def __init__(
        self,
        seq_len: int = 96,
        pred_len: int = 24,
        num_stations: int = 27,
        d_model: int = 64,
        d_ff: int = 128,
        patch_len: int = 16,
        stride: int = 8,
        dropout: float = 0.1,
        feature_names: Optional[list[str]] = None,
        use_decomposition: bool = True,
        gpt2_path: str = "",
        gpt2_layers: int = 3,
        freeze_gpt2: bool = True,
        decomposition: str = "moving_avg",
        decomp_kernel: int = 25,
        decomp_cutoff_ratio: float = 0.2,
        branch_mix_init: float = 0.5,
        use_norm: bool = True,
    ):
        super().__init__()

        self.feature_names = feature_names or ["Wspd"]
        self.num_features = len(self.feature_names)
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.num_stations = num_stations
        self.d_model = d_model
        self.d_ff = d_ff
        self.patch_len = patch_len
        self.stride = stride
        self.use_norm = use_norm
        self.use_decomposition = use_decomposition
        self.gpt2_path = gpt2_path or "gpt2"
        self.gpt2_layers = int(gpt2_layers)
        self.freeze_gpt2 = bool(freeze_gpt2)
        self.decomposition = decomposition.lower()

        self.patch_embed = PatchEmbedding(
            c_in=self.num_features,
            d_model=d_model,
            patch_len=patch_len,
            stride=stride,
            seq_len=seq_len,
            dropout=dropout,
        )
        self.patch_nums = self.patch_embed.patch_nums

        self.revin = RevIN(self.num_features, affine=True) if use_norm else None

        # 使用 GPT-2 作为时序编码器
        self.temporal_encoder = GPT2TemporalEncoder(d_model=d_model, gpt2_path=self.gpt2_path, n_layers=self.gpt2_layers, freeze=self.freeze_gpt2)

        self.head = ForecastHead(
            d_model=d_model,
            d_ff=d_ff,
            pred_len=pred_len,
            dropout=dropout,
        )

        if self.use_decomposition:
            if self.decomposition == "moving_avg":
                self.decomp = series_decomp(decomp_kernel)
            elif self.decomposition == "fourier":
                self.decomp = FourierDecomp(cutoff_ratio=decomp_cutoff_ratio)
            elif self.decomposition in {"none", "off", "false"}:
                self.decomp = None
            else:
                raise ValueError(f"Unsupported decomposition: {decomposition}")
            self.branch_mix = nn.Parameter(torch.tensor(float(branch_mix_init)))
        else:
            self.decomp = None
            self.branch_mix = None

        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        print(
            f"[GraphTimeLLMv1] Total: {total:,}, Trainable: {trainable:,} "
            f"({100 * trainable / total:.2f}%)"
        )

    def _validate_input(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 4:
            if x.shape[1] == 1:
                x = x[:, 0, :, :]
            elif x.shape[1] != self.num_stations:
                raise ValueError(
                    f"GraphTimeLLMv1 期望输入为 [B,S,T,F]，其中 S={self.num_stations}，当前得到: {tuple(x.shape)}"
                )
        elif x.ndim != 3:
            raise ValueError(f"GraphTimeLLMv1 现在只接收 [B,T,F] 或 [B,S,T,F] 输入，当前得到: {tuple(x.shape)}")

        if x.ndim == 3 and x.shape[-1] != self.num_features:
            raise ValueError(
                f"GraphTimeLLMv1 期望特征数为 {self.num_features}，但收到 {x.shape[-1]}"
            )
        if x.ndim == 4 and x.shape[-1] != self.num_features:
            raise ValueError(
                f"GraphTimeLLMv1 期望特征数为 {self.num_features}，但收到 {x.shape[-1]}"
            )
        return x

    def _temporal_encoding(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, num_stations, num_patches, d_model = x.shape
        h = x.reshape(batch_size * num_stations, num_patches, d_model)
        h = self.temporal_encoder(h)
        return h.reshape(batch_size, num_stations, num_patches, d_model)

    def _encode_branch(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x)
        x = self._temporal_encoding(x)

        batch_size, num_stations, _, _ = x.shape
        out = self.head(x.reshape(batch_size * num_stations, self.patch_nums, self.d_model).transpose(1, 2))
        return out.view(batch_size, num_stations, self.pred_len)

    def _decompose(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.decomp is None:
            return x, x.new_zeros(x.shape)

        batch_size, num_stations, seq_len, num_features = x.shape
        x_flat = x.reshape(batch_size * num_stations, seq_len, num_features)
        seasonal, trend = self.decomp(x_flat)
        seasonal = seasonal.reshape(batch_size, num_stations, seq_len, num_features)
        trend = trend.reshape(batch_size, num_stations, seq_len, num_features)
        return seasonal, trend

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self._validate_input(x)

        if x.ndim == 3:
            x = x.unsqueeze(1)

        if self.use_norm:
            x = self.revin(x, "norm")

        if self.use_decomposition:
            seasonal, trend = self._decompose(x)
            seasonal_out = self._encode_branch(seasonal)
            trend_out = self._encode_branch(trend)
            branch_gate = torch.sigmoid(self.branch_mix)
            out = branch_gate * seasonal_out + (1.0 - branch_gate) * trend_out
        else:
            out = self._encode_branch(x)

        if self.use_norm:
            target_mean = self.revin.mean[..., 0]
            target_stdev = self.revin.stdev[..., 0]
            out = out * target_stdev + target_mean

        return out


Model = GraphTimeLLMv1