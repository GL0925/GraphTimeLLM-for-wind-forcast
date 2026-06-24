import torch
import torch.nn as nn


class RevIN(nn.Module):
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

    def forward(self, x, mode: str):
        if mode == "norm":
            dim2reduce = tuple(range(1, x.ndim - 1))
            self.mean = torch.mean(x, dim=dim2reduce, keepdim=True).detach()
            self.stdev = torch.sqrt(torch.var(x, dim=dim2reduce, keepdim=True, unbiased=False) + self.eps).detach()
            x = (x - self.mean) / self.stdev
            if self.affine:
                x = x * self.affine_weight + self.affine_bias
            return x
        if mode == "denorm":
            if self.affine:
                x = (x - self.affine_bias) / (self.affine_weight + self.eps * self.eps)
            return x * self.stdev + self.mean
        raise ValueError(f"Unsupported mode: {mode}")


class ScalarMemoryCell(nn.Module):
    """轻量 xLSTM 风格单元。

    论文摘要里强调 scalar memories，这里用门控记忆状态 + 残差归一化做近似复现。
    """

    def __init__(self, input_size: int, hidden_size: int, dropout: float = 0.0):
        super().__init__()
        self.hidden_size = hidden_size
        self.in_proj = nn.Linear(input_size, 4 * hidden_size)
        self.h_proj = nn.Linear(hidden_size, 4 * hidden_size, bias=False)
        self.mem_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.out_norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x_t: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor]):
        h_prev, c_prev = state
        gates = self.in_proj(x_t) + self.h_proj(h_prev)
        i, f, o, g = gates.chunk(4, dim=-1)

        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        o = torch.sigmoid(o)
        g = torch.tanh(g)

        c = f * c_prev + i * g
        memory = torch.tanh(c)
        h = o * memory
        h = self.out_norm(h + self.dropout(self.mem_proj(memory)))
        return h, (h, c)


class XLSTMBlock(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, dropout: float = 0.1):
        super().__init__()
        self.input_proj = nn.Linear(input_size, hidden_size)
        self.cell = ScalarMemoryCell(hidden_size, hidden_size, dropout=dropout)
        self.ffn = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 4, hidden_size),
            nn.Dropout(dropout),
        )
        self.res_norm = nn.LayerNorm(hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, C]
        x = self.input_proj(x)
        batch_size, seq_len, hidden_size = x.shape
        h = torch.zeros(batch_size, hidden_size, device=x.device, dtype=x.dtype)
        c = torch.zeros(batch_size, hidden_size, device=x.device, dtype=x.dtype)
        outputs = []

        for step in range(seq_len):
            h, (h, c) = self.cell(x[:, step, :], (h, c))
            outputs.append(h)

        out = torch.stack(outputs, dim=1)
        out = self.res_norm(out + x)
        out = out + self.ffn(out)
        return out


class XLSTMBranch(nn.Module):
    def __init__(self, input_dim: int, seq_len: int, pred_len: int, d_model: int, d_ff: int, num_layers: int, dropout: float):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.input_proj = nn.Linear(input_dim, d_model)
        self.blocks = nn.ModuleList([XLSTMBlock(d_model, d_model, dropout=dropout) for _ in range(num_layers)])
        self.token_norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model * 2, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, pred_len),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, C]
        x = self.input_proj(x)
        for block in self.blocks:
            x = block(x)
        x = self.token_norm(x)
        pooled = torch.cat([x[:, -1, :], x.mean(dim=1)], dim=-1)
        return self.head(pooled)


class xLSTMMixer(nn.Module):
    """xLSTM-Mixer 适配版。

    按论文摘要做三段式近似复现：
    1. shared linear forecast across variates
    2. temporal xLSTM branch + variate xLSTM branch
    3. gate fusion and residual correction

    输出与本项目其他 backbone 一致，返回单站点目标特征的预测 (B, pred_len)。
    """

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        feature_size: int,
        feature_names=None,
        d_model: int = 64,
        d_ff: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
        use_revin: bool = True,
    ):
        super().__init__()
        self.feature_names = feature_names or ["Wspd"]
        self.num_features = feature_size
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.use_revin = use_revin

        self.revin = RevIN(self.num_features, affine=True) if use_revin else None

        # shared linear forecast across variates
        self.shared_linear = nn.Linear(seq_len, pred_len)

        # two complementary views: temporal tokens and variate tokens
        self.temporal_branch = XLSTMBranch(
            input_dim=feature_size,
            seq_len=seq_len,
            pred_len=pred_len,
            d_model=d_model,
            d_ff=d_ff,
            num_layers=num_layers,
            dropout=dropout,
        )
        self.variate_branch = XLSTMBranch(
            input_dim=seq_len,
            seq_len=feature_size,
            pred_len=pred_len,
            d_model=d_model,
            d_ff=d_ff,
            num_layers=max(1, num_layers - 1),
            dropout=dropout,
        )

        self.view_gate = nn.Sequential(
            nn.Linear(pred_len * 3, pred_len),
            nn.Sigmoid(),
        )
        self.view_fusion = nn.Sequential(
            nn.Linear(pred_len * 3, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, pred_len),
        )

    def _forward_single_station(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_revin:
            x = self.revin(x, mode="norm")

        shared = self.shared_linear(x.transpose(1, 2))[:, 0, :]
        temporal = self.temporal_branch(x)
        variate = self.variate_branch(x.transpose(1, 2))

        fusion_input = torch.cat([shared, temporal, variate], dim=-1)
        gate = self.view_gate(fusion_input)
        fused = self.view_fusion(fusion_input)
        out = shared + gate * fused + (1.0 - gate) * (temporal + variate) * 0.5

        if self.use_revin:
            target_mean = self.revin.mean[:, :, 0]
            target_stdev = self.revin.stdev[:, :, 0]
            out = out * target_stdev + target_mean

        return out

    def forward(self, x: torch.Tensor):
        if x.ndim == 4:
            if x.shape[1] != 1:
                raise ValueError(f"xLSTM-Mixer 现在只接收单站点输入 [B,T,F]，或 [B,1,T,F]，当前得到: {tuple(x.shape)}")
            x = x[:, 0, :, :]
        elif x.ndim != 3:
            raise ValueError(f"xLSTM-Mixer 现在只接收 [B,T,F] 输入，当前得到: {tuple(x.shape)}")

        return self._forward_single_station(x)
