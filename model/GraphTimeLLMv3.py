"""GraphTimeLLMv1 baseline copy for ablation.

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

from model.model_layers.decomposition import series_decomp
from model.model_layers.spatial_graph import GATLayer, build_knn_graph, load_station_coords
try:
    from transformers import GPT2Model
except Exception:  # pragma: no cover - optional dependency
    GPT2Model = None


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

class CoordEncoding(nn.Module):
    """坐标位置编码：归一化 (x, y) 后投影到 d_model 空间。

    Args:
        d_model: 特征维度
    """
    def __init__(self, d_model: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(2, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, d_model),
        )

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        """coords: [S, 2]  →  out: [S, d_model]"""
        # 归一化坐标到 [0, 1]，防止数值过大导致训练不稳定
        c_min = coords.amin(dim=0, keepdim=True)  # [1, 2]
        c_max = coords.amax(dim=0, keepdim=True)
        scale = (c_max - c_min).clamp_min(1.0)
        coords_norm = (coords - c_min) / scale    # [S, 2]
        return self.mlp(coords_norm)


class GPT2TemporalEncoder(nn.Module):
    """基于 transformers 原生 GPT-2 组件的时序编码器。

    加载完整 GPT-2 → 只保留需要的 block → 丢弃其余 → 自定义 forward。
    在每个 block 的 attn 和 mlp 之间预留钩子，方便插入自定义模块。

    Args:
        d_model: 输入/输出维度
        gpt2_path: GPT-2 模型路径
        n_layers: 使用前 n 层 block
        freeze: 是否冻结 GPT-2 参数
    """

    def __init__(self, d_model: int, gpt2_path: str = "gpt2", n_layers: int = 3, freeze: bool = True):
        super().__init__()
        if GPT2Model is None:
            raise RuntimeError("transformers.GPT2Model is required")

        # 加载完整 GPT-2（12 层），只保留需要的 block
        full_gpt = GPT2Model.from_pretrained(gpt2_path)
        cfg = full_gpt.config
        gpt_hidden = cfg.n_embd

        # 用原生组件组装自定义 block（保留权重，控制 forward 流程）
        self.blocks = nn.ModuleList()
        for i in range(min(n_layers, len(full_gpt.h))):
            orig = full_gpt.h[i]
            block = nn.ModuleDict({
                'ln_1': orig.ln_1,
                'attn': orig.attn,
                'ln_2': orig.ln_2,
                'mlp': orig.mlp,
            })
            self.blocks.append(block)

        # 保留 wpe 和 ln_f
        self.wpe = full_gpt.wpe
        self.ln_f = full_gpt.ln_f

        # 丢弃完整模型（释放显存）
        del full_gpt

        # 投影层
        self.in_proj = nn.Linear(d_model, gpt_hidden)
        self.out_proj = nn.Linear(gpt_hidden, d_model)

        # 打印加载信息
        loaded = [f"block.{i}" for i in range(len(self.blocks))]
        print(f"  GPT-2 loaded: {', '.join(loaded)} (from {cfg.n_layer} total)")

        # 冻结 GPT-2 参数（in_proj/out_proj 保持可训练）
        if freeze:
            for p in self.blocks.parameters():
                p.requires_grad = False
            for p in self.wpe.parameters():
                p.requires_grad = False
            for p in self.ln_f.parameters():
                p.requires_grad = False

        # 记录每个 block 的原始组件类型（用于检测替换）
        self._original_types = {}
        for i, block in enumerate(self.blocks):
            for key, module in block.items():
                self._original_types[f'block.{i}.{key}'] = type(module).__name__

    def print_block_status(self):
        """打印每个 block 的组件状态（pretrained / custom）"""
        for i, block in enumerate(self.blocks):
            parts = []
            for key, module in block.items():
                tag = 'pretrained' if type(module).__name__ == self._original_types.get(f'block.{i}.{key}', '') else 'custom'
                parts.append(f'{key}={tag}')
            print(f"  block.{i}: {', '.join(parts)}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, seq, d_model]
        batch_size, seq_len, _ = x.shape

        # in_proj → 位置编码
        h = self.in_proj(x)
        position_ids = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(batch_size, -1)
        h = h + self.wpe(position_ids)

        # 逐层调用（原生组件，自定义 forward 流程）
        for block in self.blocks:
            # --- GPT2Block forward 拆解 ---
            residual = h
            h = block['ln_1'](h)
            h, _ = block['attn'](h)  # 原生 attn 返回 (output, weights)
            h = residual + h

            # >>> 在 attn 和 mlp 之间可以插入自定义模块 <<<

            residual = h
            h = block['ln_2'](h)
            h = block['mlp'](h)
            h = residual + h

        h = self.ln_f(h)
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


class GraphTimeLLMv3(nn.Module):
    """GraphTimeLLMv3 — 基于 v2，使用 transformers 原生 GPT-2 block。

    相比 v1 新增：
      - coord_encoding: 将归一化 (x, y) 坐标编码加入站点 patch 特征

    Public contract:
      - input:  [B, S, T, F]
      - output: [B, S, pred_len]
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
        coord_csv_path: str = "",
        turb_ids: Optional[list[int]] = None,
        station_ids: Optional[list[int]] = None,
        knn_k: int = 5,
        gat_heads: int = 4,
        gat_layers: int = 2,
        use_decomposition: bool = True,
        gpt2_path: str = "",
        gpt2_layers: int = 3,
        freeze_gpt2: bool = True,
        decomposition: str = "moving_avg",
        decomp_kernel: int = 25,
        decomp_cutoff_ratio: float = 0.2,
        branch_mix_init: float = 0.5,
        use_norm: bool = True,
        station_embed: bool = True,
        # ── v2 消融：坐标位置编码 ──
        use_coord_encoding: bool = True,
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
        self.use_coord_encoding = use_coord_encoding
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

        self.station_embed = nn.Embedding(num_stations, d_model) if station_embed else None

        # ── 坐标加载（KNN 图 + 坐标编码共用）──
        resolved_station_ids = _resolve_station_ids(num_stations, station_ids=station_ids, turb_ids=turb_ids)
        has_coords = coord_csv_path and resolved_station_ids and os.path.isfile(coord_csv_path)
        if has_coords:
            coords = load_station_coords(coord_csv_path, resolved_station_ids)
            # KNN 图
            _, adj_weight = build_knn_graph(coords, k=min(knn_k, max(1, num_stations - 1)))
            # 存储坐标给坐标编码用
            self.register_buffer("station_coords", coords)  # [S, 2]
        else:
            adj_weight = _build_default_adjacency(num_stations)
        self.register_buffer("adj_weight", adj_weight)

        # ── 坐标位置编码 ──
        self.coord_enc = CoordEncoding(d_model) if (use_coord_encoding and getattr(self, 'station_coords', None) is not None) else None

        self.spatial_blocks = nn.ModuleList(
            [SpatialGraphBlock(d_model=d_model, num_heads=gat_heads, dropout=dropout) for _ in range(gat_layers)]
        )

        # ── 时序编码器 ──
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
                from model.model_layers.decomposition import FourierDecomp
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
            f"[GraphTimeLLMv3] Total: {total:,}, Trainable: {trainable:,} "
            f"({100 * trainable / total:.2f}%), "
            f"coord_enc={use_coord_encoding}"
        )

    def _validate_input(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 4:
            if x.shape[1] == 1:
                x = x[:, 0, :, :]
            elif x.shape[1] != self.num_stations:
                raise ValueError(
                    f"GraphTimeLLMv3 期望输入为 [B,S,T,F]，其中 S={self.num_stations}，当前得到: {tuple(x.shape)}"
                )
        elif x.ndim != 3:
            raise ValueError(f"GraphTimeLLMv3 现在只接收 [B,T,F] 或 [B,S,T,F] 输入，当前得到: {tuple(x.shape)}")

        if x.shape[-1] != self.num_features:
            raise ValueError(
                f"GraphTimeLLMv3 期望特征数为 {self.num_features}，但收到 {x.shape[-1]}"
            )
        return x

    def _add_station_embedding(self, x: torch.Tensor) -> torch.Tensor:
        if self.station_embed is None:
            return x
        station_ids = torch.arange(x.shape[1], device=x.device)
        station_bias = self.station_embed(station_ids).unsqueeze(0).unsqueeze(2)
        return x + station_bias

    def _spatial_mixing(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, num_stations, num_patches, d_model = x.shape
        h = x.permute(0, 2, 1, 3).reshape(batch_size * num_patches, num_stations, d_model)
        adj = self.adj_weight.to(device=x.device, dtype=x.dtype)
        for block in self.spatial_blocks:
            h = block(h, adj)
        return h.reshape(batch_size, num_patches, num_stations, d_model).permute(0, 2, 1, 3)

    def _encode_branch(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x)                          # [B, S, P, d]
        x = self._add_station_embedding(x)                # [B, S, P, d]

        # ── 坐标位置编码 ──
        _coords = getattr(self, 'station_coords', None)
        if self.coord_enc is not None and _coords is not None:
            coord_emb = self.coord_enc(_coords)  # [S, d]
            x = x + coord_emb.unsqueeze(0).unsqueeze(2)      # [B, S, P, d]

        x = self._spatial_mixing(x)                      # [B, S, P, d]

        # ── 时序编码（内联）──
        batch_size, num_stations, num_patches, d_model = x.shape
        x = x.reshape(batch_size * num_stations, num_patches, d_model)
        x = self.temporal_encoder(x)
        x = x.reshape(batch_size, num_stations, num_patches, d_model)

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


Model = GraphTimeLLMv3
