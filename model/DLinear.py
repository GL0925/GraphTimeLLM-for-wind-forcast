import torch
import torch.nn as nn
from model.model_layers.decomposition import series_decomp

class DLinear(nn.Module):
    """
    DLinear模型实现。
    论文: Are Transformers Effective for Time Series Forecasting?
    """

    def __init__(self, seq_len, pred_len, individual, feature_size,
                 feature_names=None, moving_avg=25):
        super(DLinear, self).__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.individual = individual
        self.channels = feature_size
        self.feature_names = feature_names or ["Wspd"]

        # 官方实现使用 moving average 分解
        self.decompsition = series_decomp(moving_avg)

        if self.individual:
            self.Linear_Res = nn.ModuleList()
            self.Linear_Trend = nn.ModuleList()
            for _ in range(self.channels):
                seasonal_layer = nn.Linear(self.seq_len, self.pred_len)
                trend_layer = nn.Linear(self.seq_len, self.pred_len)
                seasonal_layer.weight = nn.Parameter((1 / self.seq_len) * torch.ones([self.pred_len, self.seq_len]))
                trend_layer.weight = nn.Parameter((1 / self.seq_len) * torch.ones([self.pred_len, self.seq_len]))
                self.Linear_Res.append(seasonal_layer)
                self.Linear_Trend.append(trend_layer)
        else:
            self.Linear_Res = nn.Linear(self.seq_len, self.pred_len)
            self.Linear_Trend = nn.Linear(self.seq_len, self.pred_len)
            self.Linear_Res.weight = nn.Parameter((1 / self.seq_len) * torch.ones([self.pred_len, self.seq_len]))
            self.Linear_Trend.weight = nn.Parameter((1 / self.seq_len) * torch.ones([self.pred_len, self.seq_len]))

    def encoder(self, x):
        seasonal_init, trend_init = self.decompsition(x)
        seasonal_init = seasonal_init.permute(0, 2, 1)
        trend_init = trend_init.permute(0, 2, 1)

        if self.individual:
            seasonal_output = torch.zeros(
                [seasonal_init.size(0), seasonal_init.size(1), self.pred_len],
                dtype=seasonal_init.dtype,
            ).to(seasonal_init.device)
            trend_output = torch.zeros(
                [trend_init.size(0), trend_init.size(1), self.pred_len],
                dtype=trend_init.dtype,
            ).to(trend_init.device)
            for i in range(self.channels):
                seasonal_output[:, i, :] = self.Linear_Res[i](seasonal_init[:, i, :])
                trend_output[:, i, :] = self.Linear_Trend[i](trend_init[:, i, :])
        else:
            seasonal_output = self.Linear_Res(seasonal_init)
            trend_output = self.Linear_Trend(trend_init)

        x = seasonal_output + trend_output
        return x.permute(0, 2, 1)

    def forward(self, x):
        """
        Args:
            x: (B, T, F) 单站点多特征输入
        Returns:
            output: (B, T) 第一个特征的预测
        """
        if x.ndim != 3:
            raise ValueError(f"DLinear 现在只接收 [B,T,F] 输入，当前得到: {tuple(x.shape)}")

        out = self.encoder(x)
        return out[:, :, 0]
