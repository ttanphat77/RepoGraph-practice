"""
Sprint 1 - Buổi 1: Tự cài đặt một Decoder Block chuẩn Llama/Qwen hiện đại bằng PyTorch thuần.

Mục tiêu:
1. RMSNorm: chuẩn hóa không trừ mean, chỉ chia theo RMS.
2. RoPE (Rotary Position Embedding): mã hóa vị trí tương đối bằng phép xoay trên từng cặp chiều (2i, 2i+1).
3. GroupedQueryAttention (GQA) + KV Cache:
   - n_heads >= n_kv_heads (khi n_kv_heads == 1 -> MQA, n_kv_heads == n_heads -> MHA).
   - Hỗ trợ cả prefill (seq_len > 1) lẫn incremental decode (seq_len == 1, dùng kv_cache).
4. SwiGLU FFN: down_proj(SiLU(gate_proj(x)) * up_proj(x)).
5. LlamaDecoderBlock: Pre-Norm Residual Connection.

Chạy kiểm thử bằng:
    pytest sprint1_transformer_internals/tests/test_llama_block.py -v
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class LlamaConfig:
    d_model: int = 256
    n_heads: int = 8
    n_kv_heads: int = 2
    d_ff: int = 688
    max_seq_len: int = 512
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6

    @property
    def head_dim(self) -> int:
        assert self.d_model % self.n_heads == 0, "d_model must be divisible by n_heads"
        assert self.n_heads % self.n_kv_heads == 0, "n_heads must be divisible by n_kv_heads"
        return self.d_model // self.n_heads


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization: y = (x / sqrt(mean(x^2) + eps)) * weight."""

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO (Buổi 1 - Bài 1):
        # 1. Tính trên float32 để tránh tràn số khi chạy bf16/fp16.
        # 2. rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        # 3. Trả về (x_fp32 * rms).to(x.dtype) * self.weight
        raise NotImplementedError("Hãy cài đặt RMSNorm.forward")


def precompute_rope_freqs(
    head_dim: int,
    max_seq_len: int,
    theta: float = 10000.0,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Tính trước bảng (cos, sin) cho RoPE.
    - freqs_i = 1 / (theta ** (2i / head_dim)), với i = 0 .. head_dim/2 - 1
    - positions = [0, 1, ..., max_seq_len - 1]
    - angles = outer(positions, freqs) -> shape (max_seq_len, head_dim // 2)
    Trả về:
        cos, sin: mỗi tensor có shape (max_seq_len, head_dim // 2)
    """
    # TODO (Buổi 1 - Bài 2a): Cài đặt precompute_rope_freqs
    raise NotImplementedError("Hãy cài đặt precompute_rope_freqs")


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """
    Áp dụng phép xoay RoPE lên tensor x.
    Args:
        x: shape (batch, n_heads, seq_len, head_dim)
        cos: shape (seq_len, head_dim // 2)
        sin: shape (seq_len, head_dim // 2)
    Returns:
        x_rot: shape (batch, n_heads, seq_len, head_dim)

    Gợi ý (half-split style của HuggingFace/Llama):
        x1 = x[..., : head_dim // 2]
        x2 = x[..., head_dim // 2 :]
        rot_x1 = x1 * cos - x2 * sin
        rot_x2 = x1 * sin + x2 * cos
        return torch.cat([rot_x1, rot_x2], dim=-1)
    """
    # TODO (Buổi 1 - Bài 2b): Cài đặt apply_rope (nhớ broadcast cos, sin sang (1, 1, seq_len, head_dim // 2))
    raise NotImplementedError("Hãy cài đặt apply_rope")


class GroupedQueryAttention(nn.Module):
    """Grouped-Query Attention (GQA) với Causal Masking và KV Cache."""

    def __init__(self, cfg: LlamaConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.head_dim = cfg.head_dim

        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * self.head_dim, cfg.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Args:
            x: (B, T, d_model)
            cos, sin: (T, head_dim // 2) tương ứng đúng vị trí [pos_offset : pos_offset + T]
            kv_cache: optional (cached_k, cached_v), mỗi tensor có shape (B, n_kv_heads, T_past, head_dim)
        Returns:
            out: (B, T, d_model)
            new_kv_cache: (k_full, v_full) với shape (B, n_kv_heads, T_past + T, head_dim)
        """
        # TODO (Buổi 1 - Bài 3):
        # 1. Project Q, K, V và reshape sang (B, heads, T, head_dim).
        # 2. Áp dụng apply_rope lên Q và K (KHÔNG áp dụng lên V).
        # 3. Nếu kv_cache != None: nối (cat theo dim=2) với cached_k, cached_v -> lưu new_kv_cache.
        # 4. Lặp K, V theo n_rep (repeat_interleave trên dim=1) để khớp n_heads.
        # 5. Tính Scaled Dot-Product Attention: scores = (Q @ K^T) / sqrt(head_dim).
        # 6. Áp dụng causal mask khi T > 1 (chú ý khi có T_past > 0: query thứ i chỉ thấy key <= T_past + i).
        # 7. Softmax -> nhân V -> reshape (B, T, d_model) -> qua self.o_proj.
        raise NotImplementedError("Hãy cài đặt GroupedQueryAttention.forward")


class SwiGLU(nn.Module):
    """SwiGLU Feed-Forward Network: W_down(SiLU(W_gate(x)) * W_up(x))."""

    def __init__(self, cfg: LlamaConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.up_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.down_proj = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO (Buổi 1 - Bài 4): Cài đặt SwiGLU
        raise NotImplementedError("Hãy cài đặt SwiGLU.forward")


class LlamaDecoderBlock(nn.Module):
    """Pre-Norm Transformer Decoder Block."""

    def __init__(self, cfg: LlamaConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.attn = GroupedQueryAttention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.ffn = SwiGLU(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        # TODO (Buổi 1 - Bài 5):
        # h, new_cache = self.attn(self.attn_norm(x), cos, sin, kv_cache=kv_cache)
        # x = x + h
        # x = x + self.ffn(self.ffn_norm(x))
        # return x, new_cache
        raise NotImplementedError("Hãy cài đặt LlamaDecoderBlock.forward")
