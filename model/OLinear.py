import os
from types import SimpleNamespace

import numpy as np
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


class LinearEncoder(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float, activation: str = "gelu", token_num: int = 1, CovMat=None):
        super().__init__()
        self.proj1 = nn.Linear(d_model, d_ff)
        self.proj2 = nn.Linear(d_ff, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.gelu if activation.lower() == "gelu" else F.relu

    def forward(self, x):
        y = self.proj2(self.dropout(self.activation(self.proj1(x))))
        return self.norm(x + self.dropout(y))


class Encoder_ori(nn.Module):
    def __init__(self, layers, norm_layer=None, one_output=True, CKA_flag=False):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.norm_layer = norm_layer

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        if self.norm_layer is not None:
            x = self.norm_layer(x)
        return x


class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.seq_len = configs.seq_len
        self.hidden_size = self.d_model = configs.d_model
        self.d_ff = configs.d_ff

        self.Q_chan_indep = configs.Q_chan_indep

        device = torch.device("cpu")

        q_mat_dir = configs.Q_MAT_file if self.Q_chan_indep else configs.q_mat_file
        q_mat = self._load_q_matrix(
            q_mat_dir=q_mat_dir,
            root_path=configs.root_path,
            default_rows=(self.enc_in if self.Q_chan_indep else self.seq_len),
            default_cols=self.seq_len,
            chan_indep=self.Q_chan_indep,
            device=device,
        )
        self.register_buffer("Q_mat", q_mat)

        q_out_mat_dir = configs.Q_OUT_MAT_file if self.Q_chan_indep else configs.q_out_mat_file
        q_out_mat = self._load_q_matrix(
            q_mat_dir=q_out_mat_dir,
            root_path=configs.root_path,
            default_rows=(self.enc_in if self.Q_chan_indep else self.pred_len),
            default_cols=self.pred_len,
            chan_indep=self.Q_chan_indep,
            device=device,
        )
        self.register_buffer("Q_out_mat", q_out_mat)

        self.patch_len = configs.temp_patch_len
        self.stride = configs.temp_stride

        self.embed_size = configs.embed_size
        self.embeddings = nn.Parameter(torch.randn(1, self.embed_size))

        self.fc = nn.Sequential(
            nn.Linear(self.pred_len * self.embed_size, self.d_ff),
            nn.GELU(),
            nn.Linear(self.d_ff, self.pred_len),
        )

        self.revin_layer = RevIN(self.enc_in, affine=True)
        self.dropout = nn.Dropout(configs.dropout)

        self.encoder = Encoder_ori(
            [
                LinearEncoder(
                    d_model=configs.d_model,
                    d_ff=configs.d_ff,
                    CovMat=None,
                    dropout=configs.dropout,
                    activation=configs.activation,
                    token_num=self.enc_in,
                )
                for _ in range(configs.e_layers)
            ],
            norm_layer=nn.LayerNorm(configs.d_model),
            one_output=True,
            CKA_flag=configs.CKA_flag,
        )
        self.ortho_trans = nn.Sequential(
            nn.Linear(self.seq_len * self.embed_size, self.d_model),
            self.encoder,
            nn.Linear(self.d_model, self.pred_len * self.embed_size),
        )

        self.delta1 = nn.Parameter(torch.zeros(1, self.enc_in, 1, self.seq_len))
        self.delta2 = nn.Parameter(torch.zeros(1, self.enc_in, 1, self.pred_len))

    @staticmethod
    def _load_q_matrix(q_mat_dir, root_path, default_rows, default_cols, chan_indep, device):
        if q_mat_dir and os.path.isfile(q_mat_dir):
            arr = np.load(q_mat_dir)
            return torch.from_numpy(arr).to(torch.float32).to(device)

        if q_mat_dir and root_path:
            candidate = os.path.join(root_path, q_mat_dir)
            if os.path.isfile(candidate):
                arr = np.load(candidate)
                return torch.from_numpy(arr).to(torch.float32).to(device)

        if chan_indep:
            eye = torch.eye(default_cols, dtype=torch.float32, device=device)
            return eye.unsqueeze(0).repeat(default_rows, 1, 1)
        return torch.eye(default_rows, default_cols, dtype=torch.float32, device=device)

    def tokenEmb(self, x, embeddings):
        if self.embed_size <= 1:
            return x.transpose(-1, -2).unsqueeze(-1)
        x = x.transpose(-1, -2)
        x = x.unsqueeze(-1)
        return x * embeddings

    def Fre_Trans(self, x):
        B, N, T, D = x.shape
        assert T == self.seq_len
        x = x.transpose(-1, -2)
        q_mat = self.Q_mat.to(x.device)
        q_out_mat = self.Q_out_mat.to(x.device)

        if self.Q_chan_indep:
            x_trans = torch.einsum("bndt,ntv->bndv", x, q_mat.transpose(-1, -2))
        else:
            x_trans = torch.einsum("bndt,tv->bndv", x, q_mat.transpose(-1, -2)) + self.delta1

        assert x_trans.shape[-1] == self.seq_len

        x_trans = self.ortho_trans(x_trans.flatten(-2)).reshape(B, N, D, self.pred_len)

        if self.Q_chan_indep:
            x = torch.einsum("bndt,ntv->bndv", x_trans, q_out_mat)
        else:
            x = torch.einsum("bndt,tv->bndv", x_trans, q_out_mat) + self.delta2

        x = x.transpose(-1, -2)
        return x

    def forward(self, x, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        B, T, N = x.shape

        x = self.revin_layer(x, mode="norm")
        x_ori = x

        x = self.tokenEmb(x_ori, self.embeddings)
        x = self.Fre_Trans(x)

        out = self.fc(x.flatten(-2)).transpose(-1, -2)

        out = self.dropout(out)

        out = self.revin_layer(out, mode="denorm")

        return out


class OLinear(nn.Module):
    """项目接口适配器：
    - 输入: (B,T,F) 或 (B,1,T,F)
    - 输出: (B,pred_len)，返回第一个特征预测
    """

    def __init__(
        self,
        seq_len,
        pred_len,
        feature_size,
        feature_names=None,
        d_model=64,
        d_ff=128,
        e_layers=2,
        dropout=0.1,
        embed_size=1,
        activation="gelu",
        q_chan_indep=False,
        q_mat_file="",
        q_out_mat_file="",
        Q_MAT_file="",
        Q_OUT_MAT_file="",
        root_path="",
        temp_patch_len=16,
        temp_stride=8,
        CKA_flag=False,
        individual=False,
    ):
        super().__init__()
        self.pred_len = pred_len
        cfg = SimpleNamespace(
            pred_len=pred_len,
            enc_in=feature_size,
            seq_len=seq_len,
            d_model=d_model,
            d_ff=d_ff,
            Q_chan_indep=q_chan_indep,
            q_mat_file=q_mat_file,
            q_out_mat_file=q_out_mat_file,
            Q_MAT_file=Q_MAT_file,
            Q_OUT_MAT_file=Q_OUT_MAT_file,
            root_path=root_path,
            temp_patch_len=temp_patch_len,
            temp_stride=temp_stride,
            embed_size=embed_size,
            dropout=dropout,
            e_layers=e_layers,
            activation=activation,
            CKA_flag=CKA_flag,
        )
        self.model = Model(cfg)

    def forward(self, x):
        if x.ndim == 4:
            if x.shape[1] != 1:
                raise ValueError(f"OLinear 只支持单站点输入，收到: {tuple(x.shape)}")
            x = x[:, 0, :, :]
        elif x.ndim != 3:
            raise ValueError(f"OLinear 只接收 [B,T,F] 或 [B,1,T,F]，收到: {tuple(x.shape)}")

        out = self.model(x)
        return out[:, :, 0]
