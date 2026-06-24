import torch
import torch.nn as nn
import torch.nn.functional as F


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


class NonNegativeMixing(nn.Module):
    """Non-negative matrix mixing layer used for FlowMixer's constrained flow."""

    def __init__(self, size: int, mode: str = "standard", init_scale: float = 8.0):
        super().__init__()
        self.size = size
        self.mode = mode
        self.init_scale = init_scale
        self.raw_weight = nn.Parameter(torch.empty(size, size))
        self.reset_parameters()

    def reset_parameters(self):
        with torch.no_grad():
            self.raw_weight.fill_(-self.init_scale)
            diag = torch.arange(self.size)
            self.raw_weight[diag, diag] = self.init_scale

    def weight(self):
        if self.mode == "exp":
            weight = torch.exp(self.raw_weight.clamp(min=-10.0, max=10.0))
        elif self.mode == "periodic":
            weight = F.softplus(torch.sin(self.raw_weight))
        else:
            weight = F.softplus(self.raw_weight)

        weight = weight / weight.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        return weight

    def forward(self, x: torch.Tensor, axis: str) -> torch.Tensor:
        weight = self.weight().to(dtype=x.dtype, device=x.device)
        if axis == "time":
            return torch.einsum("btf,ts->bsf", x, weight)
        if axis == "feature":
            return torch.einsum("btf,fg->btg", x, weight)
        raise ValueError(f"Unsupported mixing axis: {axis}")


class FlowMixerBlock(nn.Module):
    """Single constrained FlowMixer block: reversible normalization + time/feature mixing."""

    def __init__(self, seq_len: int, feature_size: int, mixer_type: str = "standard", dropout: float = 0.0):
        super().__init__()
        self.time_mixing = NonNegativeMixing(seq_len, mode=mixer_type)
        self.feature_mixing = NonNegativeMixing(feature_size, mode=mixer_type)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mixed = self.time_mixing(x, axis="time")
        mixed = self.feature_mixing(mixed, axis="feature")
        mixed = self.dropout(mixed)
        return mixed


class FlowMixer(nn.Module):
    """
    FlowMixer model adapted to this repository.

    Paper-level structure:
    - reversible normalization around the core operator
    - non-negative time mixing W_t
    - non-negative feature mixing W_f
    - direct interpretable Kronecker-structured eigenmodes via W_t and W_f

    Project contract:
    - input:  (B, T, F) or (B, 1, T, F)
    - output: (B, pred_len), the first feature forecast
    """

    def __init__(
        self,
        seq_len,
        pred_len,
        feature_size,
        feature_names=None,
        mixer_type="standard",
        dropout=0.0,
        use_revin=True,
        revin_affine=True,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.feature_size = feature_size
        self.feature_names = feature_names or ["Wspd"]
        self.use_revin = use_revin

        self.revin = RevIN(feature_size, affine=revin_affine) if use_revin else None
        self.core = FlowMixerBlock(seq_len=seq_len, feature_size=feature_size, mixer_type=mixer_type, dropout=dropout)
        self.horizon_head = nn.Linear(seq_len, pred_len, bias=False)

        self._init_horizon_head()

    def _init_horizon_head(self):
        with torch.no_grad():
            self.horizon_head.weight.fill_(1.0 / self.seq_len)

    def _validate_input(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 4:
            if x.shape[1] != 1:
                raise ValueError(
                    f"FlowMixer 现在只接收单站点输入 [B,T,F]，或 [B,1,T,F]，当前得到: {tuple(x.shape)}"
                )
            x = x[:, 0, :, :]
        elif x.ndim != 3:
            raise ValueError(f"FlowMixer 现在只接收 [B,T,F] 输入，当前得到: {tuple(x.shape)}")

        if x.shape[1] != self.seq_len:
            raise ValueError(f"FlowMixer 的输入序列长度应为 {self.seq_len}，但得到 {x.shape[1]}")
        if x.shape[2] != self.feature_size:
            raise ValueError(f"FlowMixer 的特征维度应为 {self.feature_size}，但得到 {x.shape[2]}")
        return x

    def get_kronecker_koopman_modes(self):
        """Return a simple Kronecker-Koopman style eigendecomposition snapshot for analysis."""
        time_w = self.core.time_mixing.weight().detach()
        feat_w = self.core.feature_mixing.weight().detach()
        time_eval, time_evec = torch.linalg.eig(time_w)
        feat_eval, feat_evec = torch.linalg.eig(feat_w)
        kk_modes = torch.kron(feat_evec, time_evec)
        kk_evals = torch.outer(time_eval, feat_eval).reshape(-1)
        return {
            "time_eigenvalues": time_eval,
            "feature_eigenvalues": feat_eval,
            "kronecker_modes": kk_modes,
            "kronecker_eigenvalues": kk_evals,
        }

    def forecast(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_revin:
            x = self.revin(x, mode="norm")

        x = self.core(x)
        x = self.horizon_head(x.transpose(1, 2)).transpose(1, 2)

        if self.use_revin:
            x = self.revin(x, mode="denorm")

        return x[:, :, 0]

    def forward(self, x):
        x = self._validate_input(x)
        return self.forecast(x)