import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RevIN(nn.Module):
    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = True, subtract_last: bool = False):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        self.subtract_last = subtract_last
        self.mean = None
        self.stdev = None
        self.last = None
        if self.affine:
            self._init_params()

    def _init_params(self):
        self.affine_weight = nn.Parameter(torch.ones(self.num_features))
        self.affine_bias = nn.Parameter(torch.zeros(self.num_features))

    def _get_statistics(self, x):
        dim2reduce = tuple(range(1, x.ndim - 1))
        if self.subtract_last:
            self.last = x[:, -1:, :].detach()
        else:
            self.mean = torch.mean(x, dim=dim2reduce, keepdim=True).detach()
        self.stdev = torch.sqrt(torch.var(x, dim=dim2reduce, keepdim=True, unbiased=False) + self.eps).detach()

    def _normalize(self, x):
        if self.subtract_last:
            x = x - self.last
        else:
            x = x - self.mean
        x = x / self.stdev
        if self.affine:
            x = x * self.affine_weight + self.affine_bias
        return x

    def _denormalize(self, x):
        if self.affine:
            x = x - self.affine_bias
            x = x / (self.affine_weight + self.eps * self.eps)
        x = x * self.stdev
        if self.subtract_last:
            x = x + self.last
        else:
            x = x + self.mean
        return x

    def forward(self, x, mode: str):
        if mode == "norm":
            self._get_statistics(x)
            return self._normalize(x)
        if mode == "denorm":
            return self._denormalize(x)
        raise ValueError(f"Unsupported mode: {mode}")


def _make_list(value, length):
    if isinstance(value, (list, tuple)):
        if len(value) != length:
            raise ValueError(f"Expected length {length}, got {len(value)} for {value}")
        return list(value)
    return [value for _ in range(length)]


def _stem_length(seq_len: int, patch_size: int, patch_stride: int) -> int:
    padded_len = seq_len + max(patch_size - patch_stride, 0)
    return (padded_len - patch_size) // patch_stride + 1


def _downsample_length(length: int, ratio: int) -> int:
    if length % ratio != 0:
        length += ratio - (length % ratio)
    return length // ratio


class ReparamLargeKernelConv(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        groups: int | None = None,
        small_kernel: int = 5,
        small_kernel_merged: bool = False,
    ):
        super().__init__()
        if groups is None:
            groups = in_channels

        padding = kernel_size // 2
        self.large_branch = nn.Sequential(
            nn.Conv1d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm1d(out_channels),
        )

        self.small_kernel_merged = small_kernel_merged
        self.small_branch = None
        if small_kernel and small_kernel > 0 and not small_kernel_merged:
            self.small_branch = nn.Sequential(
                nn.Conv1d(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=small_kernel,
                    stride=stride,
                    padding=small_kernel // 2,
                    groups=groups,
                    bias=False,
                ),
                nn.BatchNorm1d(out_channels),
            )

    def forward(self, x):
        out = self.large_branch(x)
        if self.small_branch is not None:
            out = out + self.small_branch(x)
        return out

    def merge_kernel(self):
        self.small_kernel_merged = True


class Block(nn.Module):
    def __init__(self, large_size, small_size, dmodel, dff, nvars, dw_model, small_kernel_merged=False, drop=0.1):
        super().__init__()
        self.dw = ReparamLargeKernelConv(
            in_channels=nvars * dmodel,
            out_channels=nvars * dmodel,
            kernel_size=large_size,
            stride=1,
            groups=nvars * dmodel,
            small_kernel=small_size,
            small_kernel_merged=small_kernel_merged,
        )
        self.norm = nn.BatchNorm1d(dmodel)

        self.ffn1pw1 = nn.Conv1d(
            in_channels=nvars * dmodel,
            out_channels=nvars * dff,
            kernel_size=1,
            stride=1,
            padding=0,
            groups=nvars,
        )
        self.ffn1act = nn.GELU()
        self.ffn1drop1 = nn.Dropout(drop)
        self.ffn1pw2 = nn.Conv1d(
            in_channels=nvars * dff,
            out_channels=nvars * dmodel,
            kernel_size=1,
            stride=1,
            padding=0,
            groups=nvars,
        )
        self.ffn1drop2 = nn.Dropout(drop)

        self.ffn2pw1 = nn.Conv1d(
            in_channels=dmodel * nvars,
            out_channels=dw_model * nvars,
            kernel_size=1,
            stride=1,
            padding=0,
            groups=dmodel,
        )
        self.ffn2act = nn.GELU()
        self.ffn2drop1 = nn.Dropout(drop)
        self.ffn2pw2 = nn.Conv1d(
            in_channels=dw_model * nvars,
            out_channels=dmodel * nvars,
            kernel_size=1,
            stride=1,
            padding=0,
            groups=dmodel,
        )
        self.ffn2drop2 = nn.Dropout(drop)

    def forward(self, x):
        residual = x
        batch_size, num_vars, d_model, length = x.shape

        x = x.reshape(batch_size, num_vars * d_model, length)
        x = self.dw(x)
        x = x.reshape(batch_size, num_vars, d_model, length)

        x = x.reshape(batch_size * num_vars, d_model, length)
        x = self.norm(x)
        x = x.reshape(batch_size, num_vars, d_model, length)

        x = x.reshape(batch_size, num_vars * d_model, length)
        x = self.ffn1drop1(self.ffn1pw1(x))
        x = self.ffn1act(x)
        x = self.ffn1drop2(self.ffn1pw2(x))
        x = x.reshape(batch_size, num_vars, d_model, length)

        x = x.permute(0, 2, 1, 3).reshape(batch_size, d_model * num_vars, length)
        x = self.ffn2drop1(self.ffn2pw1(x))
        x = self.ffn2act(x)
        x = self.ffn2drop2(self.ffn2pw2(x))
        x = x.reshape(batch_size, d_model, num_vars, length).permute(0, 2, 1, 3)

        return residual + x


class Stage(nn.Module):
    def __init__(self, ffn_ratio, num_blocks, large_size, small_size, dmodel, dw_model, nvars, small_kernel_merged=False, drop=0.1):
        super().__init__()
        d_ffn = dmodel * ffn_ratio
        self.blocks = nn.ModuleList(
            [
                Block(
                    large_size=large_size,
                    small_size=small_size,
                    dmodel=dmodel,
                    dff=d_ffn,
                    nvars=nvars,
                    dw_model=dw_model,
                    small_kernel_merged=small_kernel_merged,
                    drop=drop,
                )
                for _ in range(num_blocks)
            ]
        )

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


class FlattenHead(nn.Module):
    def __init__(self, input_dim: int, pred_len: int, num_features: int, head_dropout: float = 0.0, individual: bool = False):
        super().__init__()
        self.pred_len = pred_len
        self.num_features = num_features
        self.individual = individual
        self.dropout = nn.Dropout(head_dropout)

        if individual:
            self.linears = nn.ModuleList([nn.Linear(input_dim, pred_len) for _ in range(num_features)])
        else:
            self.linear = nn.Linear(input_dim, pred_len)

    def forward(self, x):
        batch_size, num_vars, d_model, length = x.shape
        x = x.reshape(batch_size, num_vars, d_model * length)
        x = self.dropout(x)

        if self.individual:
            outputs = [self.linears[idx](x[:, idx, :]) for idx in range(num_vars)]
            return torch.stack(outputs, dim=1)

        return self.linear(x)


class ModernTCN(nn.Module):
    """ModernTCN adapted to the current project's single-station multi-feature contract."""

    def __init__(
        self,
        seq_len=96,
        pred_len=24,
        num_stations=27,
        feature_names=None,
        patch_size=16,
        patch_stride=8,
        stem_ratio=1,
        downsample_ratio=2,
        ffn_ratio=2,
        num_blocks=(2, 2),
        large_size=(31, 31),
        small_size=(5, 5),
        dims=(32, 64),
        dw_dims=None,
        small_kernel_merged=False,
        backbone_dropout=0.1,
        head_dropout=0.1,
        use_multi_scale=True,
        revin=True,
        affine=True,
        subtract_last=False,
        freq=None,
        c_in=None,
        individual=False,
        target_window=None,
    ):
        super().__init__()
        self.feature_names = feature_names or ["Wspd"]
        self.num_features = len(self.feature_names)
        self.seq_len = seq_len
        self.pred_len = pred_len if target_window is None else target_window
        self.num_stations = num_stations
        self.patch_size = patch_size
        self.patch_stride = patch_stride
        self.stem_ratio = stem_ratio
        self.downsample_ratio = downsample_ratio
        self.ffn_ratio = ffn_ratio
        self.use_multi_scale = use_multi_scale
        self.individual = individual

        self.num_stage = len(num_blocks) if isinstance(num_blocks, (list, tuple)) else 1
        self.num_blocks = _make_list(num_blocks, self.num_stage)
        self.large_size = _make_list(large_size, self.num_stage)
        self.small_size = _make_list(small_size, self.num_stage)
        self.dims = _make_list(dims, self.num_stage)
        if dw_dims is None:
            dw_dims = self.dims
        self.dw_dims = _make_list(dw_dims, self.num_stage)

        self.revin = revin
        if self.revin:
            self.revin_layer = RevIN(self.num_features, affine=affine, subtract_last=subtract_last)

        self.stage_lengths = [_stem_length(self.seq_len, self.patch_size, self.patch_stride)]
        for _ in range(1, self.num_stage):
            self.stage_lengths.append(_downsample_length(self.stage_lengths[-1], self.downsample_ratio))

        self.downsample_layers = nn.ModuleList()
        self.downsample_layers.append(
            nn.Sequential(
                nn.Conv1d(1, self.dims[0], kernel_size=self.patch_size, stride=self.patch_stride),
                nn.BatchNorm1d(self.dims[0]),
            )
        )
        for idx in range(1, self.num_stage):
            self.downsample_layers.append(
                nn.Sequential(
                    nn.Conv1d(
                        in_channels=self.dims[idx - 1],
                        out_channels=self.dims[idx],
                        kernel_size=self.downsample_ratio,
                        stride=self.downsample_ratio,
                    ),
                    nn.BatchNorm1d(self.dims[idx]),
                )
            )

        self.stages = nn.ModuleList(
            [
                Stage(
                    ffn_ratio=ffn_ratio,
                    num_blocks=self.num_blocks[idx],
                    large_size=self.large_size[idx],
                    small_size=self.small_size[idx],
                    dmodel=self.dims[idx],
                    dw_model=self.dw_dims[idx],
                    nvars=self.num_features,
                    small_kernel_merged=small_kernel_merged,
                    drop=backbone_dropout,
                )
                for idx in range(self.num_stage)
            ]
        )

        self.align_dim = self.dims[-1]
        self.align_length = self.stage_lengths[-1]
        if self.use_multi_scale:
            self.lat_layers = nn.ModuleList(
                [nn.Conv1d(self.dims[idx], self.align_dim, kernel_size=1) for idx in range(self.num_stage)]
            )
            self.smooth_layers = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Conv1d(
                            self.align_dim,
                            self.align_dim,
                            kernel_size=3,
                            padding=1,
                            groups=self.align_dim,
                            bias=False,
                        ),
                        nn.BatchNorm1d(self.align_dim),
                        nn.GELU(),
                    )
                    for _ in range(self.num_stage)
                ]
            )

        head_input_dim = self.align_dim * self.align_length
        self.head = FlattenHead(
            input_dim=head_input_dim,
            pred_len=self.pred_len,
            num_features=self.num_features,
            head_dropout=head_dropout,
            individual=individual,
        )

        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        print(f"[ModernTCN] Total: {total:,}, Trainable: {trainable:,} ({100 * trainable / total:.2f}%)")

    def forward_feature(self, x):
        batch_size, num_vars, length = x.shape
        x = x.unsqueeze(-2)
        scale_outputs = []

        for stage_idx in range(self.num_stage):
            batch_size, num_vars, d_model, current_length = x.shape
            x = x.reshape(batch_size * num_vars, d_model, current_length)

            if stage_idx == 0:
                if self.patch_size != self.patch_stride:
                    pad_len = self.patch_size - self.patch_stride
                    pad = x[:, :, -1:].repeat(1, 1, pad_len)
                    x = torch.cat([x, pad], dim=-1)
            else:
                if current_length % self.downsample_ratio != 0:
                    pad_len = self.downsample_ratio - (current_length % self.downsample_ratio)
                    x = torch.cat([x, x[:, :, -pad_len:]], dim=-1)

            x = self.downsample_layers[stage_idx](x)
            _, stage_dim, stage_length = x.shape
            x = x.reshape(batch_size, num_vars, stage_dim, stage_length)
            x = self.stages[stage_idx](x)

            if self.use_multi_scale:
                fused = x.reshape(batch_size * num_vars, stage_dim, stage_length)
                fused = self.lat_layers[stage_idx](fused)
                if stage_length != self.align_length:
                    fused = F.interpolate(fused, size=self.align_length, mode="linear", align_corners=False)
                fused = self.smooth_layers[stage_idx](fused)
                scale_outputs.append(fused.reshape(batch_size, num_vars, self.align_dim, self.align_length))

        if self.use_multi_scale:
            x = torch.stack(scale_outputs, dim=0).mean(dim=0)

        return x

    def forecast(self, x):
        if self.revin:
            x = self.revin_layer(x, "norm")

        x = x.permute(0, 2, 1)
        x = self.forward_feature(x)
        x = self.head(x)
        x = x[:, :1, :].permute(0, 2, 1)

        if self.revin:
            x = self.revin_layer(x, "denorm")

        return x[:, :, 0]

    def forward(self, x):
        if x.ndim == 4:
            if x.shape[1] != 1:
                raise ValueError(
                    f"ModernTCN 现在只接收单站点输入 [B,T,F]，或 [B,1,T,F]，当前得到: {tuple(x.shape)}"
                )
            x = x[:, 0, :, :]
        elif x.ndim != 3:
            raise ValueError(f"ModernTCN 现在只接收 [B,T,F] 输入，当前得到: {tuple(x.shape)}")

        if x.shape[-1] != self.num_features:
            raise ValueError(
                f"ModernTCN 期望最后一维特征数为 {self.num_features}，但收到 {x.shape[-1]}"
            )

        return self.forecast(x)


Model = ModernTCN
