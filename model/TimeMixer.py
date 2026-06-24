import torch
import torch.nn as nn
import torch.nn.functional as F

from model.model_layers.decomposition import series_decomp
from model.model_layers.Embed import PositionalEmbedding, TokenEmbedding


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


class SeriesEmbedding(nn.Module):
    def __init__(self, c_in: int, d_model: int, dropout: float):
        super().__init__()
        self.value_embedding = TokenEmbedding(c_in=c_in, d_model=d_model)
        self.position_embedding = PositionalEmbedding(d_model=d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, x_mark=None):
        return self.dropout(self.value_embedding(x) + self.position_embedding(x))


class MultiScaleSeasonMixing(nn.Module):
    """Bottom-up season mixing, adapted from the official TimeMixer design."""

    def __init__(self, scale_lengths):
        super().__init__()
        self.down_sampling_layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(scale_lengths[i], scale_lengths[i + 1]),
                    nn.GELU(),
                    nn.Linear(scale_lengths[i + 1], scale_lengths[i + 1]),
                )
                for i in range(len(scale_lengths) - 1)
            ]
        )

    def forward(self, season_list):
        out_high = season_list[0]
        out_season_list = [out_high.permute(0, 2, 1)]

        for i in range(len(season_list) - 1):
            out_low_res = self.down_sampling_layers[i](out_high)
            out_low = season_list[i + 1] + out_low_res
            out_high = out_low
            out_season_list.append(out_high.permute(0, 2, 1))

        return out_season_list


class MultiScaleTrendMixing(nn.Module):
    """Top-down trend mixing, adapted from the official TimeMixer design."""

    def __init__(self, scale_lengths):
        super().__init__()
        self.up_sampling_layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(scale_lengths[-(i + 1)], scale_lengths[-(i + 2)]),
                    nn.GELU(),
                    nn.Linear(scale_lengths[-(i + 2)], scale_lengths[-(i + 2)]),
                )
                for i in range(len(scale_lengths) - 1)
            ]
        )

    def forward(self, trend_list):
        trend_list_reverse = list(trend_list)
        trend_list_reverse.reverse()

        out_low = trend_list_reverse[0]
        out_high = trend_list_reverse[1]
        out_trend_list = [out_low.permute(0, 2, 1)]

        for i in range(len(trend_list_reverse) - 1):
            out_high_res = self.up_sampling_layers[i](out_low)
            out_high = out_high + out_high_res
            out_low = out_high
            if i + 2 <= len(trend_list_reverse) - 1:
                out_high = trend_list_reverse[i + 2]
            out_trend_list.append(out_low.permute(0, 2, 1))

        out_trend_list.reverse()
        return out_trend_list


class PastDecomposableMixing(nn.Module):
    def __init__(self, d_model: int, d_ff: int, seq_len: int, pred_len: int, scale_lengths,
                 moving_avg: int, dropout: float, channel_independence: bool):
        super().__init__()
        self.channel_independence = channel_independence
        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        self.decompsition = series_decomp(moving_avg)

        if not channel_independence:
            self.cross_layer = nn.Sequential(
                nn.Linear(in_features=d_model, out_features=d_ff),
                nn.GELU(),
                nn.Linear(in_features=d_ff, out_features=d_model),
            )

        self.mixing_multi_scale_season = MultiScaleSeasonMixing(scale_lengths)
        self.mixing_multi_scale_trend = MultiScaleTrendMixing(scale_lengths)

        self.out_cross_layer = nn.Sequential(
            nn.Linear(in_features=d_model, out_features=d_ff),
            nn.GELU(),
            nn.Linear(in_features=d_ff, out_features=d_model),
        )

    def forward(self, x_list):
        length_list = []
        for x in x_list:
            _, T, _ = x.size()
            length_list.append(T)

        season_list = []
        trend_list = []
        for x in x_list:
            season, trend = self.decompsition(x)
            if not self.channel_independence:
                season = self.cross_layer(season)
                trend = self.cross_layer(trend)
            season_list.append(season.permute(0, 2, 1))
            trend_list.append(trend.permute(0, 2, 1))

        out_season_list = self.mixing_multi_scale_season(season_list)
        out_trend_list = self.mixing_multi_scale_trend(trend_list)

        out_list = []
        for ori, out_season, out_trend, length in zip(x_list, out_season_list, out_trend_list, length_list):
            out = out_season + out_trend
            if self.channel_independence:
                out = ori + self.out_cross_layer(out)
            else:
                out = self.layer_norm(out)
                out = ori + self.dropout(self.out_cross_layer(out))
            out_list.append(out[:, :length, :])
        return out_list


class TimeMixer(nn.Module):
    """TimeMixer adapted to this repository's single-site multi-feature forecasting setup."""

    def __init__(
        self,
        seq_len=96,
        pred_len=24,
        num_stations=27,
        feature_names=None,
        d_model=32,
        d_ff=64,
        e_layers=3,
        down_sampling_layers=3,
        down_sampling_window=2,
        down_sampling_method="avg",
        moving_avg=25,
        dropout=0.1,
        use_norm=True,
        channel_independence=False,
    ):
        super().__init__()
        self.feature_names = feature_names or ["Wspd"]
        self.num_features = len(self.feature_names)
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.num_stations = num_stations
        self.d_model = d_model
        self.d_ff = d_ff
        self.layer = e_layers
        self.down_sampling_layers = down_sampling_layers
        self.down_sampling_window = down_sampling_window
        self.down_sampling_method = down_sampling_method
        self.use_norm = use_norm
        self.channel_independence = channel_independence

        if self.channel_independence:
            raise NotImplementedError(
                "当前项目的 TimeMixer 适配版聚焦多特征联合建模，暂未开放 channel_independence=True。"
            )

        self.input_dim = self.num_features
        self.scale_lengths = [seq_len // (down_sampling_window ** i) for i in range(down_sampling_layers + 1)]

        self.revin = Normalize(self.input_dim)
        self.enc_embedding = SeriesEmbedding(self.input_dim, d_model, dropout)
        self.pdm_blocks = nn.ModuleList(
            [
                PastDecomposableMixing(
                    d_model=d_model,
                    d_ff=d_ff,
                    seq_len=seq_len,
                    pred_len=pred_len,
                    scale_lengths=self.scale_lengths,
                    moving_avg=moving_avg,
                    dropout=dropout,
                    channel_independence=channel_independence,
                )
                for _ in range(e_layers)
            ]
        )
        self.predict_layers = nn.ModuleList(
            [nn.Linear(length, pred_len) for length in self.scale_lengths]
        )
        self.projection_layer = nn.Linear(d_model, 1, bias=True)

        if down_sampling_method == "conv":
            padding = 1 if torch.__version__ >= "1.5.0" else 2
            self.down_sampling = nn.Conv1d(
                in_channels=self.input_dim,
                out_channels=self.input_dim,
                kernel_size=3,
                stride=down_sampling_window,
                padding=padding,
                padding_mode="circular",
                bias=False,
            )
        elif down_sampling_method == "max":
            self.down_sampling = nn.MaxPool1d(down_sampling_window, stride=down_sampling_window)
        else:
            self.down_sampling = nn.AvgPool1d(down_sampling_window, stride=down_sampling_window)

        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        print(
            f"[TimeMixer] Total: {total:,}, Trainable: {trainable:,} "
            f"({100 * trainable / total:.2f}%)"
        )

    def __multi_scale_process_inputs(self, x_enc):
        x_enc_sampling_list = [x_enc]
        x_enc_ori = x_enc.permute(0, 2, 1)

        for _ in range(self.down_sampling_layers):
            x_enc_sampling = self.down_sampling(x_enc_ori)
            x_enc_sampling_list.append(x_enc_sampling.permute(0, 2, 1))
            x_enc_ori = x_enc_sampling

        return x_enc_sampling_list

    def future_multi_mixing(self, enc_out_list):
        dec_out_list = []
        for i, enc_out in enumerate(enc_out_list):
            dec_out = self.predict_layers[i](enc_out.permute(0, 2, 1)).permute(0, 2, 1)
            dec_out = self.projection_layer(dec_out)
            dec_out_list.append(dec_out)
        return dec_out_list

    def forecast(self, x_enc):
        x_enc = self.revin(x_enc, "norm") if self.use_norm else x_enc

        x_list = self.__multi_scale_process_inputs(x_enc)

        enc_out_list = [self.enc_embedding(x, None) for x in x_list]

        for i in range(self.layer):
            enc_out_list = self.pdm_blocks[i](enc_out_list)

        dec_out_list = self.future_multi_mixing(enc_out_list)
        dec_out = torch.stack(dec_out_list, dim=-1).sum(-1)

        if self.use_norm:
            mean = self.revin.mean[:, :, :1]
            stdev = self.revin.stdev[:, :, :1]
            dec_out = dec_out * stdev + mean

        return dec_out[:, :, 0]

    def forward(self, x):
        if x.ndim == 4:
            if x.shape[1] != 1:
                raise ValueError(
                    f"TimeMixer 现在只接收单站点输入 [B,T,F]，或 [B,1,T,F]，当前得到: {tuple(x.shape)}"
                )
            x = x[:, 0, :, :]
        elif x.ndim != 3:
            raise ValueError(f"TimeMixer 现在只接收 [B,T,F] 输入，当前得到: {tuple(x.shape)}")

        return self.forecast(x)