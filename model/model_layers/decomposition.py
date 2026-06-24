import math
import torch
import torch.nn as nn


class moving_avg(nn.Module):
    """Moving average block used for trend extraction."""

    def __init__(self, kernel_size, stride=1):
        super(moving_avg, self).__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x):
        # pad both ends
        front = x[:, 0:1, :].repeat(1, self.kernel_size - 1 - math.floor((self.kernel_size - 1) // 2), 1)
        end = x[:, -1:, :].repeat(1, math.floor((self.kernel_size - 1) // 2), 1)
        x = torch.cat([front, x, end], dim=1)
        x = self.avg(x.permute(0, 2, 1))
        x = x.permute(0, 2, 1)
        return x


class series_decomp(nn.Module):
    """Series decomposition using moving average."""

    def __init__(self, kernel_size):
        super(series_decomp, self).__init__()
        self.moving_avg = moving_avg(kernel_size, stride=1)

    def forward(self, x):
        moving_mean = self.moving_avg(x)
        res = x - moving_mean
        return res, moving_mean


class FourierDecomp(nn.Module):
    """Fourier decomposition splitting low/high frequency components."""

    def __init__(self, cutoff_ratio=0.2):
        super(FourierDecomp, self).__init__()
        self.cutoff_ratio = cutoff_ratio

    def forward(self, x):
        original_dtype = x.dtype
        x_ft = torch.fft.rfft(x.float(), dim=1)
        num_freqs = x_ft.size(1)
        cutoff = int(num_freqs * self.cutoff_ratio)
        cutoff = max(1, cutoff)

        x_ft_trend = x_ft.clone()
        x_ft_trend[:, cutoff:, :] = 0

        x_ft_res = x_ft - x_ft_trend

        trend = torch.fft.irfft(x_ft_trend, dim=1, n=x.size(1)).to(original_dtype)
        res = torch.fft.irfft(x_ft_res, dim=1, n=x.size(1)).to(original_dtype)

        return res, trend
