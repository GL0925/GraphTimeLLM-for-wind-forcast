import torch
import torch.nn as nn
import torch.nn.functional as F

from model.model_layers.Embed import DataEmbedding_inverted


class Normalize(nn.Module):
    def __init__(self, num_features: int, eps: float = 1e-5):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.mean = None
        self.stdev = None

    def forward(self, x, mode: str):
        if mode == "norm":
            dim2reduce = tuple(range(1, x.ndim - 1))
            self.mean = torch.mean(x, dim=dim2reduce, keepdim=True).detach()
            self.stdev = torch.sqrt(
                torch.var(x, dim=dim2reduce, keepdim=True, unbiased=False) + self.eps
            ).detach()
            return (x - self.mean) / self.stdev
        if mode == "denorm":
            return x * self.stdev + self.mean
        raise ValueError(f"Unsupported mode: {mode}")


class TimeSeriesHead(nn.Module):
    def __init__(self, d_model: int, pred_len: int, num_vars: int, dropout: float):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.projection = nn.Linear(d_model, pred_len)
        self.num_vars = num_vars

    def forward(self, x):
        # x: [B, N, D] -> [B, N, pred_len] -> [B, pred_len, N]
        x = self.dropout(x)
        x = self.projection(x).permute(0, 2, 1).contiguous()
        return x


class Model(nn.Module):
    """
    iTransformer: Inverted Transformers Are Effective for Time Series Forecasting
    Paper link: https://arxiv.org/abs/2310.06625

    Adaptation for this repository:
      - input:  [B, T, F]
      - invert to token-per-variable representation
      - forecast only the first feature to keep the existing training/inference contract
    """

    def __init__(
        self,
        seq_len=96,
        pred_len=24,
        num_stations=27,
        feature_names=None,
        d_model=32,
        d_ff=128,
        e_layers=2,
        factor=3,
        n_heads=8,
        dropout=0.1,
        embed="timeF",
        freq="h",
        use_norm=True,
        task_name="long_term_forecast",
        num_class=7,
    ):
        super().__init__()
        self.task_name = task_name
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.feature_names = feature_names or ["Wspd"]
        self.num_features = len(self.feature_names)

        self.use_norm = use_norm
        self.revin = Normalize(self.num_features)

        self.enc_embedding = DataEmbedding_inverted(
            seq_len,
            d_model,
            embed,
            freq,
            dropout,
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=e_layers,
            norm=nn.LayerNorm(d_model),
        )

        self.projection = TimeSeriesHead(
            d_model=d_model,
            pred_len=pred_len,
            num_vars=self.num_features,
            dropout=dropout,
        )

        if self.task_name == "classification":
            self.act = F.gelu
            self.dropout = nn.Dropout(dropout)
            self.classifier = nn.Linear(d_model * self.num_features, num_class)

        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        print(
            f"[iTransformer] Total: {total:,}, Trainable: {trainable:,} "
            f"({100 * trainable / total:.2f}%)"
        )

    def forecast(self, x_enc):
        if self.use_norm:
            x_enc = self.revin(x_enc, "norm")

        enc_out = self.enc_embedding(x_enc, None)
        enc_out = self.encoder(enc_out)

        dec_out = self.projection(enc_out)  # [B, pred_len, F]
        first_feature = dec_out[:, :, :1]

        if self.use_norm:
            mean = self.revin.mean[:, :, :1]
            stdev = self.revin.stdev[:, :, :1]
            first_feature = first_feature * stdev + mean

        return first_feature[:, :, 0]

    def classification(self, x_enc):
        x_enc = self.revin(x_enc, "norm") if self.use_norm else x_enc
        enc_out = self.enc_embedding(x_enc, None)
        enc_out = self.encoder(enc_out)
        output = self.act(enc_out)
        output = self.dropout(output)
        output = output.reshape(output.shape[0], -1)
        output = self.classifier(output)
        return output

    def forward(self, x):
        if x.ndim == 4:
            if x.shape[1] != 1:
                raise ValueError(
                    f"iTransformer 现在只接收单站点输入 [B,T,F]，或 [B,1,T,F]，当前得到: {tuple(x.shape)}"
                )
            x = x[:, 0, :, :]
        elif x.ndim != 3:
            raise ValueError(f"iTransformer 现在只接收 [B,T,F] 输入，当前得到: {tuple(x.shape)}")

        if self.task_name == "classification":
            return self.classification(x)

        return self.forecast(x)