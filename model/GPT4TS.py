import torch
import torch.nn as nn
from transformers import GPT2Model

class GPT4TS(nn.Module):
    def __init__(
        self,
        seq_len=96,
        pred_len=24,
        num_stations=27,
        patch_size=16,
        stride=8,
        llm_model_name="GPT2",
        llm_path="../pretrained/gpt2",
        llm_layers=6,
        freeze=True,
        dropout=0.1,
        feature_names=None,
    ):
        super().__init__()
        self.feature_names = feature_names or ["Wspd"]
        self.num_features = len(self.feature_names)
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.num_stations = num_stations
        self.patch_size = patch_size
        self.stride = stride

        self.dropout = nn.Dropout(dropout)

        # ---- Patch 计算 ----
        self.padding_patch_layer = nn.ReplicationPad1d((0, stride))
        self.patch_num = (seq_len - patch_size) // stride + 1 + 1  # +1 for padding

        # ---- 加载 LLM ----
        self.llm_model_name = llm_model_name
        self.d_llm: int = 768
        if llm_model_name != "GPT2":
            raise ValueError(f"GPT4TS 当前仅恢复为官方 GPT2 版本，不支持: {llm_model_name}")

        self.llm = GPT2Model.from_pretrained(llm_path)
        self.d_llm = int(self.llm.config.n_embd)
        self.llm.h = self.llm.h[:llm_layers]

        # 冻结 LLM 参数，只训练 LayerNorm 和位置编码
        if freeze:
            for name, param in self.llm.named_parameters():
                if "ln" in name or "norm" in name or "wpe" in name:
                    param.requires_grad = True
                else:
                    param.requires_grad = False

        # ---- 输入/输出映射层 ----
        # 每个 patch 包含 patch_size 个时间步 × C 个特征，映射到 d_llm
        self.in_layer = nn.Linear(patch_size * self.num_features, self.d_llm)
        self.out_layer = nn.Linear(self.d_llm * self.patch_num, pred_len)

        # 打印参数统计
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        print(
            f"[GPT4TS-GPT2] Total: {total:,}, Trainable: {trainable:,} "
            f"({100 * trainable / total:.2f}%)"
        )

    def _forward_single_station(self, x_s):
        """处理单个站点的多特征时序数据。
        Args:
            x_s: (B, T, C) 单站点多特征序列，C=num_features
        Returns:
            (B, pred_len)
        """
        batch_size, seq_len, num_features = x_s.shape

        # Patch: 对每个特征通道独立 padding + unfold，然后拼接特征维度
        # (B, T, C) → (B, C, T)
        x_enc = x_s.permute(0, 2, 1)                       # (B, C, T)
        x_enc = self.padding_patch_layer(x_enc)             # (B, C, T+stride)
        # unfold → (B, C, patch_num, patch_size)
        x_enc = x_enc.unfold(dimension=-1, size=self.patch_size, step=self.stride)
        # 拼接特征维度 → (B, patch_num, C * patch_size)
        x_enc = x_enc.permute(0, 2, 1, 3).reshape(batch_size, self.patch_num, -1)

        # in_layer: (C * patch_size) → d_llm，每个 patch 作为一个 LLM token
        x_enc = self.dropout(self.in_layer(x_enc))          # (B, patch_num, d_llm)

        # LLM forward
        llm_output = self.llm(inputs_embeds=x_enc).last_hidden_state  # (B, patch_num, d_llm)

        # out_layer: flatten + linear → pred_len
        output = self.out_layer(self.dropout(llm_output.reshape(batch_size, -1)))   # (B, pred_len)
        return output

    def forward(self, x):
        """
        Args:
            x: (B, T, F) 单站点多特征输入；兼容 (B, 1, T, F)
        Returns:
            output: (B, pred_len)
        """
        if x.ndim == 4:
            if x.shape[1] != 1:
                raise ValueError(f"GPT4TS 现在只接收单站点输入 [B,T,F]，或 [B,1,T,F]，当前得到: {tuple(x.shape)}")
            x = x[:, 0, :, :]
        elif x.ndim != 3:
            raise ValueError(f"GPT4TS 现在只接收 [B,T,F] 输入，当前得到: {tuple(x.shape)}")

        # 单站点 forward (多特征直接送入)
        output = self._forward_single_station(x)          # (B, pred_len)

        return output