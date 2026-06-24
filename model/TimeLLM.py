"""
Time-LLM: Time Series Forecasting by Reprogramming Large Language Models
论文: https://arxiv.org/abs/2310.01728 (ICLR 2024)
官方实现: https://github.com/KimMeen/Time-LLM

标准实现要点 (严格遵循原论文):
    1. 输入 (B, T, F) 单站点多变量时序, F = num_features
    2. Channel-Independent: (B, T, M) -> (B*M, T, 1)
    3. PatchEmbedding: ReplicationPad + unfold + Conv1d(patch_len, d_model)
    4. Prompt-as-Prefix: tokenizer 编码时序统计信息 prompt
    5. ReprogrammingLayer: 多头交叉注意力, query=patch_emb, key/value=word_embeddings
    6. FlattenHead: 展平 + Linear 输出
    7. 取第一个特征对应的 S 个通道 -> (B, S, pred_len)

模型接口（适配项目框架）:
  forward(x: Tensor) -> prediction
    x: (B, T, F)  单站点多特征输入, T=时间步, F=特征数
    prediction: (B, pred_length)
"""

from math import sqrt

import torch
import torch.nn as nn
from transformers import (
    GPT2Model, GPT2Tokenizer, GPT2Config,
    LlamaModel, LlamaConfig,
    AutoTokenizer,
)
import transformers

transformers.logging.set_verbosity_error()


class ReplicationPad1d(nn.Module):
    """右侧复制填充（与原论文一致）。"""

    def __init__(self, padding):
        super().__init__()
        self.padding = padding

    def forward(self, x):
        replicate_padding = x[:, :, -1].unsqueeze(-1).repeat(1, 1, self.padding[-1])
        return torch.cat([x, replicate_padding], dim=-1)


class TokenEmbedding(nn.Module):
    """Conv1d token embedding（与原论文一致）。"""

    def __init__(self, c_in, d_model):
        super().__init__()
        self.token_conv = nn.Conv1d(
            in_channels=c_in, out_channels=d_model,
            kernel_size=3, padding=1, padding_mode="circular", bias=False,
        )
        for module in self.modules():
            if isinstance(module, nn.Conv1d):
                nn.init.kaiming_normal_(module.weight, mode="fan_in", nonlinearity="leaky_relu")

    def forward(self, x):
        return self.token_conv(x.permute(0, 2, 1)).transpose(1, 2)


class PatchEmbedding(nn.Module):
    """Patch Embedding（通道方式）: padding + unfold + Conv1d projection。
    输入 (B, S, T)，输出 (B, num_patches, d_model)
    """

    def __init__(self, d_model, patch_len, stride, dropout, num_stations):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.num_stations = num_stations
        self.padding_patch_layer = ReplicationPad1d((0, stride))
        # TokenEmbedding 输入维度为 patch_len * num_stations
        self.value_embedding = TokenEmbedding(patch_len * num_stations, d_model)
        self.dropout = nn.Dropout(dropout)
        

    def forward(self, x):
        # x: (B, S, T)
        batch_size, num_stations, seq_len = x.shape
        
        # Permute to (B, T, S) for padding
        x = x.permute(0, 2, 1)  # (B, T, S)
        
        # Padding
        x = self.padding_patch_layer(x)  # (B, T+stride, S)
        
        # Unfold along time dimension: (B, num_patches, S, patch_len)
        x = x.unfold(dimension=1, size=self.patch_len, step=self.stride)
        
        # Reshape to (B, num_patches, S * patch_len)
        x = x.reshape(batch_size, x.shape[1], -1)
        
        # TokenEmbedding: (B, num_patches, S * patch_len) -> (B, num_patches, d_model)
        x = self.value_embedding(x)
        
        return self.dropout(x)


class ReprogrammingLayer(nn.Module):
    """Reprogramming Layer（与原论文一致）。"""

    def __init__(self, d_model, n_heads, d_keys=None, d_llm=768, attention_dropout=0.1):
        super().__init__()
        d_keys = d_keys or (d_model // n_heads)
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_llm, d_keys * n_heads)
        self.value_projection = nn.Linear(d_llm, d_keys * n_heads)
        self.out_projection = nn.Linear(d_keys * n_heads, d_llm)
        self.n_heads = n_heads
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, target_embedding, source_embedding, value_embedding):
        batch_size, seq_len, _ = target_embedding.shape
        num_source, _ = source_embedding.shape
        num_heads = self.n_heads

        target_embedding = self.query_projection(target_embedding).view(
            batch_size, seq_len, num_heads, -1)
        source_embedding = self.key_projection(source_embedding).view(
            num_source, num_heads, -1)
        value_embedding = self.value_projection(value_embedding).view(
            num_source, num_heads, -1)

        head_dim = target_embedding.shape[-1]
        scale = 1.0 / sqrt(head_dim)
        scores = torch.einsum("blhe,she->bhls", target_embedding, source_embedding)
        attention = self.dropout(torch.softmax(scale * scores, dim=-1))
        reprogrammed = torch.einsum("bhls,she->blhe", attention, value_embedding)

        reprogrammed = reprogrammed.reshape(batch_size, seq_len, -1)
        return self.out_projection(reprogrammed)


class FlattenHead(nn.Module):
    """Flatten + Linear 输出头（与原论文一致）。"""

    def __init__(self, nf, target_window, head_dropout=0.0):
        super().__init__()
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):
        x = self.flatten(x)
        x = self.linear(x)
        return self.dropout(x)


class Normalize(nn.Module):
    """Instance Normalization / RevIN（与原论文一致）。"""

    def __init__(self, num_features, eps=1e-5):
        super().__init__()
        self.num_features = num_features
        self.eps = eps

    def forward(self, x, mode):
        if mode == "norm":
            self._get_statistics(x)
            return self._normalize(x)
        elif mode == "denorm":
            return self._denormalize(x)
        raise NotImplementedError

    def _get_statistics(self, x):
        dim2reduce = tuple(range(1, x.ndim - 1))
        self.mean = torch.mean(x, dim=dim2reduce, keepdim=True).detach()
        self.stdev = torch.sqrt(
            torch.var(x, dim=dim2reduce, keepdim=True, unbiased=False) + self.eps
        ).detach()

    def _normalize(self, x):
        return (x - self.mean) / self.stdev

    def _denormalize(self, x):
        return x * self.stdev + self.mean


class TimeLLM(nn.Module):
    """
    Time-LLM 标准实现 (严格遵循原论文)

        流程:
            1. 输入 (B, T, F)
            2. Instance Normalization (RevIN)
            3. PatchEmbedding -> (B, num_patches, d_model)
            4. Prompt-as-Prefix: 统计信息 prompt
            5. ReprogrammingLayer: patch_emb x word_embeddings -> d_llm
            6. Concat [prompt, reprogrammed] -> LLM forward
            7. FlattenHead -> (B, pred_len)
            8. Reshape + denorm -> (B, pred_len)
    """

    def __init__(
        self,
        seq_len=96,
        pred_len=24,
        num_stations=27,
        d_model=32,
        d_ff=128,
        patch_len=16,
        stride=8,
        n_heads=8,
        num_source_tokens=1000,
        llm_model_name="GPT2",
        llm_path="../pretrained/gpt2",
        llm_layers=6,
        dropout=0.1,
        prompt_domain=True,
        description="Wind power dataset with 27 turbines, 10-minute intervals, predicting wind speed.",
        feature_names=None,
        gradient_checkpointing=False,
    ):
        super().__init__()
        self.feature_names = feature_names or ["Wspd"]
        self.num_features = len(self.feature_names)
        # RevIN / Instance normalization used for Time-LLM preprocessing
        self.revin = Normalize(num_features=self.num_features)
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.num_stations = num_stations
        self.d_ff = d_ff
        self.patch_len = patch_len
        self.stride = stride
        self.top_k = 5

        # ---- 加载 LLM + Tokenizer ----
        self.llm_model_name = llm_model_name
        if llm_model_name == "GPT2":
            config = GPT2Config.from_pretrained(llm_path)
            config.num_hidden_layers = llm_layers
            config.output_attentions = False
            config.output_hidden_states = False
            self.llm = GPT2Model.from_pretrained(llm_path, config=config)
            self.tokenizer = GPT2Tokenizer.from_pretrained(llm_path)
            self.d_llm = config.n_embd
        elif llm_model_name == "LLAMA":
            config = LlamaConfig.from_pretrained(llm_path)
            config.num_hidden_layers = llm_layers
            config.output_attentions = False
            config.output_hidden_states = False
            self.llm = LlamaModel.from_pretrained(llm_path, config=config)
            self.tokenizer = AutoTokenizer.from_pretrained(llm_path)
            self.d_llm = config.hidden_size
        else:
            raise ValueError(f"不支持的 LLM: {llm_model_name}, 可选: GPT2 / LLAMA")

        # 设置 pad token
        if self.tokenizer.eos_token:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        else:
            self.tokenizer.add_special_tokens({"pad_token": "[PAD]"})
            self.tokenizer.pad_token = "[PAD]"

        # 冻结 LLM 全部参数
        for param in self.llm.parameters():
            param.requires_grad = False

        # Gradient Checkpointing（用时间换显存，训练时大幅降低激活显存）
        if gradient_checkpointing:
            self.llm.gradient_checkpointing_enable()
        self.llm_chunk_size = 64 if gradient_checkpointing else 128

        # ---- Prompt 配置 ----
        if prompt_domain:
            self.description = description
        else:
            self.description = "Time series dataset for forecasting."

        # ---- Patch: padding + unfold，每个 patch 包含 patch_len * C 维 ----
        self.padding_patch_layer = nn.ReplicationPad1d((0, stride))
        self.patch_nums = (seq_len - patch_len) // stride + 1 + 1  # +1 for padding
        # 多特征 patch 映射: Linear(patch_len * C, d_model)
        self.patch_proj = nn.Linear(patch_len * self.num_features, d_model)

        # ---- Word Embeddings + Mapping Layer (原论文标准) ----
        self.word_embeddings: torch.Tensor = self.llm.get_input_embeddings().weight  # pyright: ignore[reportAttributeAccessIssue]
        self.vocab_size: int = int(self.word_embeddings.shape[0])
        self.num_tokens = num_source_tokens
        self.mapping_layer = nn.Linear(self.vocab_size, self.num_tokens)

        # ---- Reprogramming Layer ----
        self.reprogramming_layer = ReprogrammingLayer(
            d_model=d_model, n_heads=n_heads, d_keys=None, d_llm=self.d_llm,  # pyright: ignore[reportArgumentType]
            attention_dropout=dropout,
        )

        # ---- Output Head ----
        self.head_nf = d_ff * self.patch_nums
        self.output_projection = FlattenHead(
            nf=self.head_nf, target_window=pred_len, head_dropout=dropout,
        )

        self.dropout = nn.Dropout(dropout)

        # 打印参数统计
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        print(f"[TimeLLM-{llm_model_name}] Total: {total:,}, Trainable: {trainable:,} "
              f"({100 * trainable / total:.2f}%)")

    def _calculate_lags(self, x_enc):
        """计算 top-k 自相关 lag（与原论文一致）。
        强制使用 float32 进行 FFT，避免 AMP 半精度下 cuFFT 仅支持 2 的幂次长度的限制。
        """
        x_perm = x_enc.permute(0, 2, 1).contiguous().float()
        q_fft = torch.fft.rfft(x_perm, dim=-1)
        k_fft = torch.fft.rfft(x_perm, dim=-1)
        res = q_fft * torch.conj(k_fft)
        corr = torch.fft.irfft(res, dim=-1)
        mean_value = torch.mean(corr, dim=1)
        _, lags = torch.topk(mean_value, self.top_k, dim=-1)
        return lags

    def _forward_single_station(self, x_s, prompt_embeddings, source_embeddings):
        """处理单个站点的多特征时序数据。
        Args:
            x_s: (B, T, C) 单站点多特征序列，C=num_features
            prompt_embeddings: (B, prompt_len, d_llm) 预计算的 prompt embeddings
            source_embeddings: (num_tokens, d_llm) 预计算的 source embeddings
        Returns:
            (B, pred_len)
        """
        batch_size, seq_len, num_features = x_s.shape

        # Patch: 对每个特征通道独立 padding + unfold，然后拼接特征维度
        # (B, T, C) → (B, C, T)
        x_enc = x_s.permute(0, 2, 1)     # (B, C, T)
        x_enc = self.padding_patch_layer(x_enc)              # (B, C, T+stride)
        # unfold → (B, C, patch_nums, patch_len)
        x_enc = x_enc.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        # 拼接特征维度 → (B, patch_nums, C * patch_len)
        x_enc = x_enc.permute(0, 2, 1, 3).reshape(batch_size, self.patch_nums, -1)

        # patch_proj: (C * patch_len) → d_model
        enc_out = self.patch_proj(x_enc)                     # (B, patch_nums, d_model)
        enc_out = self.dropout(enc_out)

        # Reprogramming: (B, patch_nums, d_model) → (B, patch_nums, d_llm)
        enc_out = self.reprogramming_layer(enc_out, source_embeddings, source_embeddings)

        # Concat prompt + reprogrammed → LLM forward
        llm_input = torch.cat([prompt_embeddings, enc_out], dim=1)
        llm_output = self.llm(inputs_embeds=llm_input).last_hidden_state

        # 截取 reprogrammed 部分，取前 d_ff 维
        dec_out = llm_output[:, -enc_out.shape[1]:, :self.d_ff]  # (B, patch_nums, d_ff)

        # FlattenHead: (B, patch_nums, d_ff) → (B, pred_len)
        out = self.output_projection(dec_out)
        return out

    def forward(self, x):
        """
        Args:
            x: (B, T, F) 单站点多特征输入；兼容 (B, 1, T, F)
        Returns:
            output: (B, pred_len)
        """
        if x.ndim == 4:
            if x.shape[1] != 1:
                raise ValueError(f"TimeLLM 现在只接收单站点输入 [B,T,F]，或 [B,1,T,F]，当前得到: {tuple(x.shape)}")
            x = x[:, 0, :, :]
        elif x.ndim != 3:
            raise ValueError(f"TimeLLM 现在只接收 [B,T,F] 输入，当前得到: {tuple(x.shape)}")

        batch_size, seq_len, num_features = x.shape

        # RevIN: 按时间维对每个特征统计 [B,1,F] 并归一化
        x_norm = self.revin(x, "norm")

        # 1. 预计算 Prompt (对整个 batch 的第一个特征计算统计信息)
        x_target = x[:, :, 0]                             # (B, T) 取第一个特征
        min_values = torch.min(x_target, dim=1)[0]
        max_values = torch.max(x_target, dim=1)[0]
        medians = torch.median(x_target, dim=1).values
        x_for_lags = x_target.unsqueeze(-1).contiguous()   # (B, T, 1)
        lags = self._calculate_lags(x_for_lags)
        trends = x_target.diff(dim=1).sum(dim=1)

        prompt_list = []
        for b_idx in range(batch_size):
            prompt_text = (
                f"<|start_prompt|>Dataset description: {self.description}"
                f"Task description: forecast the next {self.pred_len} steps "
                f"given the previous {self.seq_len} steps information; "
                f"Input statistics: "
                f"min value {min_values[b_idx].item():.4f}, "
                f"max value {max_values[b_idx].item():.4f}, "
                f"median value {medians[b_idx].item():.4f}, "
                f"the trend of input is {'upward' if trends[b_idx] > 0 else 'downward'}, "
                f"top 5 lags are : {lags[b_idx].tolist()}<|<end_prompt>|>"
            )
            prompt_list.append(prompt_text)

        prompt_tokens = self.tokenizer(
            prompt_list, return_tensors="pt", padding=True,
            truncation=True, max_length=2048,
        ).input_ids.to(x.device)
        prompt_embeddings = self.llm.get_input_embeddings()(prompt_tokens)

        # 2. Source embeddings (预计算，所有站点共享)
        source_embeddings = self.mapping_layer(
            self.word_embeddings.permute(1, 0)
        ).permute(1, 0)

        # 3. 单站点 forward
        output = self._forward_single_station(x_norm, prompt_embeddings, source_embeddings)  # (B, pred_len)

        # 用输入窗口(第一个目标特征)的统计量反归一化输出
        target_mean = self.revin.mean[:, 0, 0].unsqueeze(-1)   # (B,1)
        target_stdev = self.revin.stdev[:, 0, 0].unsqueeze(-1) # (B,1)
        output = output * target_stdev + target_mean

        return output
