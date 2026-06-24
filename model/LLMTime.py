"""
LLMTime: Large Language Models Are Zero-Shot Time Series Forecasters
论文: https://arxiv.org/abs/2310.07820 (NeurIPS 2023)
官方实现: https://github.com/ngruver/llmtime

原论文核心思想:
  将时序数值序列化为文本字符串 (如 "3.14, 2.71, ..."), 直接让 LLM 做
  next-token prediction, 纯 zero-shot, 不训练任何参数。

本实现 (可训练版本):
  保留原论文 "将数值编码为 token" 的核心思想, 但改造为可端到端训练:
    1. Channel-Independent: 每个变量独立处理 (与 GPT4TS 一致)
  2. RevIN: per-instance per-channel 归一化 (模拟原论文的 quantile scaling)
  3. SerializationEmbedding: 将每个时间步的标量值通过可学习的
     soft-discretization 编码为 token embedding (模拟文本 token 化)
  4. 序列扩展 + Frozen LLM forward (GPT-2 / LLaMA)
  5. DeserializationHead: 将 LLM 输出映射回连续

模型接口（适配项目框架）:
  forward(x: Tensor) -> prediction
    x: (B, T, F)  单站点多特征输入, T=时间步, F=特征数
    prediction: (B, pred_length)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2Model, LlamaModel


class SerializationEmbedding(nn.Module):
    """
    Serialization Embedding: 模拟 LLMTime 将数值序列化为文本 token 的过程。

    原论文将每个数值转为字符串 (如 "3.14"), 每个字符对应一个 token。
    本实现用可学习的 soft-discretization 替代:
      1. 将标量值映射到 num_bins 个 bin 的 soft 权重 (模拟数字字符的 token 化)
      2. 加权求和 bin embeddings 得到 token embedding
      3. 保留连续值的残差路径, 通过门控融合
    """

    def __init__(self, d_llm, num_bins=128, num_features=1):
        super().__init__()
        self.num_bins = num_bins

        # 可学习的 bin embeddings (模拟 LLM 词表中数字 token 的 embedding)
        self.bin_embeddings = nn.Embedding(num_bins, d_llm)

        # 多特征值 -> bin logits (模拟数值到文本 token 的映射)
        self.value_to_logits = nn.Sequential(
            nn.Linear(num_features, 128),
            nn.GELU(),
            nn.Linear(128, num_bins),
        )

        # 连续值残差路径: 多特征直接映射到 d_llm
        self.continuous_proj = nn.Linear(num_features, d_llm)

        # 门控融合
        self.gate = nn.Sequential(
            nn.Linear(d_llm * 2, d_llm),
            nn.Sigmoid(),
        )

    def forward(self, x):
        """
        Args:
            x: (B, T, C) — 多特征时间序列，C=num_features
        Returns:
            token_emb: (B, T, d_llm)
        """
        # 离散路径: soft tokenization
        bin_logits = self.value_to_logits(x)                    # (B, T, num_bins)
        bin_weights = F.softmax(bin_logits, dim=-1)             # (B, T, num_bins)
        discrete_emb = torch.matmul(
            bin_weights, self.bin_embeddings.weight
        )                                                       # (B, T, d_llm)

        # 连续路径
        continuous_emb = self.continuous_proj(x)                # (B, T, d_llm)

        # 门控融合
        combined = torch.cat([discrete_emb, continuous_emb], dim=-1)
        gate_value = self.gate(combined)                        # (B, T, d_llm)
        return gate_value * discrete_emb + (1 - gate_value) * continuous_emb


class DeserializationHead(nn.Module):
    """
    Deserialization Head: 将 LLM 输出的 hidden state 映射回标量值。
    模拟 LLMTime 中对 LLM 文本输出进行 deserialization 的过程。
    """

    def __init__(self, d_llm):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(d_llm, 256),
            nn.GELU(),
            nn.Linear(256, 1),
        )

    def forward(self, hidden_states):
        """
        Args:
            hidden_states: (B, T, d_llm)
        Returns:
            values: (B, T, 1)
        """
        return self.projection(hidden_states)


class LLMTime(nn.Module):
    """
    LLMTime 可训练版本

        流程 (保留原论文核心思想, 适配训练框架):
            1. 输入 (B, T, F)
            2. Instance Normalization (RevIN): per-channel 归一化
            3. SerializationEmbedding: 标量 -> token embedding -> (B, T, d_llm)
            4. 序列扩展: (B, T, d_llm) -> (B, T+pred, d_llm)
            5. Frozen LLM forward -> (B, T+pred, d_llm)
            6. DeserializationHead: -> (B, T+pred, 1)
            7. 取最后 pred_len 步 + denorm -> (B, pred_len)
    """

    def __init__(
        self,
        seq_len=96,
        pred_len=24,
        num_stations=27,
        num_bins=128,
        llm_model_name="GPT2",
        llm_path="../pretrained/gpt2",
        llm_layers=6,
        dropout=0.1,
        feature_names=None,
        gradient_checkpointing=False,
        llm_chunk_size=256,
    ):
        super().__init__()
        self.feature_names = feature_names or ["Wspd"]
        self.num_features = len(self.feature_names)
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.num_stations = num_stations

        # ---- 加载 LLM ----
        self.llm_model_name = llm_model_name
        if llm_model_name == "GPT2":
            self.llm = GPT2Model.from_pretrained(llm_path)
            self.d_llm = self.llm.config.n_embd
            self.llm.h = self.llm.h[:llm_layers]
        elif llm_model_name == "LLAMA":
            self.llm = LlamaModel.from_pretrained(llm_path)
            self.d_llm = self.llm.config.hidden_size
            self.llm.layers = self.llm.layers[:llm_layers]
        else:
            raise ValueError(f"不支持的 LLM: {llm_model_name}, 可选: GPT2 / LLAMA")

        # 冻结 LLM 参数, 只训练 LayerNorm / 位置编码
        for name, param in self.llm.named_parameters():
            if "ln" in name or "norm" in name or "wpe" in name:
                param.requires_grad = True
            else:
                param.requires_grad = False

        # Gradient Checkpointing（用时间换显存，训练时大幅降低激活显存）
        if gradient_checkpointing:
            self.llm.gradient_checkpointing_enable()
        self.llm_chunk_size = llm_chunk_size

        # ---- Serialization / Deserialization (原论文核心) ----
        # 多特征: 直接将 C 个特征映射到 d_llm，每个时间步作为一个 token
        self.serialization = SerializationEmbedding(
            d_llm=self.d_llm, num_bins=num_bins, num_features=self.num_features,
        )
        self.deserialization = DeserializationHead(d_llm=self.d_llm)

        # ---- 序列扩展: T -> T + pred_len ----
        self.seq_extension = nn.Linear(seq_len, seq_len + pred_len)

        # ---- Dropout ----
        self.dropout = nn.Dropout(dropout)

        # 打印参数统计
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        print(f"[LLMTime-{llm_model_name}] Total: {total:,}, Trainable: {trainable:,} "
              f"({100 * trainable / total:.2f}%)")

    def _forward_single_station(self, x_s):
        """处理单个站点的多特征时序数据。
        Args:
            x_s: (B, T, C) 单站点多特征序列，C=num_features
        Returns:
            (B, pred_len)
        """
        # Serialization: 多特征 -> token embedding
        token_emb = self.serialization(x_s)                # (B, T, d_llm)

        # 序列扩展: (B, T, d_llm) -> (B, T+pred, d_llm)
        token_emb_ext = self.seq_extension(
            token_emb.permute(0, 2, 1)
        ).permute(0, 2, 1)                                 # (B, T+pred, d_llm)
        token_emb_ext = self.dropout(token_emb_ext)

        # LLM forward
        llm_output = self.llm(inputs_embeds=token_emb_ext).last_hidden_state

        # Deserialization: hidden state -> 标量
        decoded = self.deserialization(llm_output)         # (B, T+pred, 1)

        # 取最后 pred_len 步
        return decoded[:, -self.pred_len:, 0]              # (B, pred_len)

    def forward(self, x):
        """
        Args:
            x: (B, T, F) 单站点多特征输入；兼容 (B, 1, T, F)
        Returns:
            output: (B, pred_len)
        """
        if x.ndim == 4:
            if x.shape[1] != 1:
                raise ValueError(f"LLMTime 现在只接收单站点输入 [B,T,F]，或 [B,1,T,F]，当前得到: {tuple(x.shape)}")
            x = x[:, 0, :, :]
        elif x.ndim != 3:
            raise ValueError(f"LLMTime 现在只接收 [B,T,F] 输入，当前得到: {tuple(x.shape)}")

        # 单站点 forward (多特征直接送入)
        output = self._forward_single_station(x)          # (B, pred_len)

        return output
