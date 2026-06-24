"""
空间图模块 — 纯 PyTorch 实现（无 torch_geometric 依赖）

包含:
  1. load_station_coords: 从 CSV 读取站点坐标
  2. build_knn_graph: 基于站点坐标构建 KNN 邻接矩阵
  3. GATLayer: 单层图注意力（GAT）
"""

import csv
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


def load_station_coords(csv_path: str, turb_ids: list[int]) -> torch.Tensor:
    """从 CSV 读取站点坐标，按 turb_ids 顺序返回。

    Args:
        csv_path: CSV 文件路径 (TurbID, x, y)
        turb_ids: 保留的站点 ID 列表（有序）

    Returns:
        coords: (S, 2) 坐标张量
    """
    coord_map: dict[int, tuple[float, float]] = {}
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            tid = int(row["TurbID"])
            coord_map[tid] = (float(row["x"]), float(row["y"]))

    coords = [coord_map[tid] for tid in turb_ids]
    return torch.tensor(coords, dtype=torch.float32)


def build_knn_graph(
    coords: torch.Tensor,
    k: int = 5,
    sigma: Optional[float] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """基于坐标构建 KNN 图。

    Args:
        coords: (S, 2) 站点坐标
        k: 每个节点的邻居数
        sigma: 高斯衰减参数，None 则自动设为平均距离

    Returns:
        adj_matrix: (S, S) 邻接权重矩阵（对称，含自环）
        edge_weight: (S, S) 归一化边权重
    """
    num_stations = coords.shape[0]
    diff = coords.unsqueeze(0) - coords.unsqueeze(1)
    dist_matrix = torch.norm(diff, dim=-1)

    _, knn_indices = torch.topk(dist_matrix, k + 1, dim=-1, largest=False)

    adj_matrix = torch.zeros(num_stations, num_stations)
    for i in range(num_stations):
        for j_idx in range(knn_indices.shape[1]):
            j = knn_indices[i, j_idx].item()
            adj_matrix[i, j] = 1.0
            adj_matrix[j, i] = 1.0

    if sigma is None:
        nonzero_dists = dist_matrix[adj_matrix > 0]
        sigma = float(nonzero_dists.mean())

    edge_weight = torch.exp(-dist_matrix ** 2 / (2 * sigma ** 2))
    edge_weight = edge_weight * adj_matrix

    row_sum = edge_weight.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    edge_weight = edge_weight / row_sum

    return adj_matrix, edge_weight


class GATLayer(nn.Module):
    """单层图注意力网络（GAT），纯 PyTorch 实现。

    对节点特征做多头注意力，注意力权重受邻接矩阵约束（非邻居 mask 掉）。
    """

    def __init__(self, d_in: int, d_out: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        assert d_out % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads

        self.query_proj = nn.Linear(d_in, d_out)
        self.key_proj = nn.Linear(d_in, d_out)
        self.value_proj = nn.Linear(d_in, d_out)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, adj_weight: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (*, S, d_in) 节点特征
            adj_weight: (S, S) 归一化邻接权重矩阵

        Returns:
            out: (*, S, d_out)
        """
        leading_dims = x.shape[:-2]
        num_nodes = x.shape[-2]

        query = self.query_proj(x)
        key = self.key_proj(x)
        value = self.value_proj(x)

        query = query.view(*leading_dims, num_nodes, self.num_heads, self.head_dim).transpose(-3, -2)
        key = key.view(*leading_dims, num_nodes, self.num_heads, self.head_dim).transpose(-3, -2)
        value = value.view(*leading_dims, num_nodes, self.num_heads, self.head_dim).transpose(-3, -2)

        scale = self.head_dim ** 0.5
        scores = torch.matmul(query, key.transpose(-1, -2)) / scale

        mask = (adj_weight == 0).unsqueeze(-3)
        scores = scores.masked_fill(mask, float("-inf"))

        edge_bias = torch.log(adj_weight.clamp(min=1e-8)).unsqueeze(-3)
        scores = scores + edge_bias

        attn = self.dropout(F.softmax(scores, dim=-1))

        out = torch.matmul(attn, value)
        out = out.transpose(-3, -2).contiguous().view(*leading_dims, num_nodes, -1)
        return self.out_proj(out)



