"""
Unit tests cho Sprint 1 - Buổi 1 (llama_block.py).
Chạy bằng: pytest sprint1_transformer_internals/tests/test_llama_block.py -v
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llama_block import (
    GroupedQueryAttention,
    LlamaConfig,
    LlamaDecoderBlock,
    RMSNorm,
    SwiGLU,
    apply_rope,
    precompute_rope_freqs,
)


def test_rmsnorm_scale_invariance():
    torch.manual_seed(0)
    norm = RMSNorm(64, eps=1e-6)
    x = torch.randn(2, 10, 64)
    y1 = norm(x)
    y2 = norm(x * 7.5)
    assert y1.shape == x.shape
    # RMSNorm gần như bất biến với phép nhân hằng số dương (chỉ lệch rất nhỏ do eps)
    assert torch.allclose(y1, y2, atol=1e-4)


def test_rope_preserves_norm_and_relative_dot_product():
    torch.manual_seed(0)
    head_dim, max_len = 32, 64
    cos, sin = precompute_rope_freqs(head_dim, max_len)
    assert cos.shape == (max_len, head_dim // 2)
    assert sin.shape == (max_len, head_dim // 2)

    q = torch.randn(1, 2, 1, head_dim)
    k = torch.randn(1, 2, 1, head_dim)

    # 1. Phép xoay bảo toàn chuẩn L2
    q_rot = apply_rope(q, cos[5:6], sin[5:6])
    assert torch.allclose(q.norm(dim=-1), q_rot.norm(dim=-1), atol=1e-5)

    # 2. Tích vô hướng Q(pos=m) . K(pos=n) chỉ phụ thuộc vào hiệu vị trí (m - n)
    q_m = apply_rope(q, cos[10:11], sin[10:11])
    k_n = apply_rope(k, cos[3:4], sin[3:4])
    dot_1 = (q_m * k_n).sum(dim=-1)

    q_m2 = apply_rope(q, cos[27:28], sin[27:28])
    k_n2 = apply_rope(k, cos[20:21], sin[20:21])
    dot_2 = (q_m2 * k_n2).sum(dim=-1)
    assert torch.allclose(dot_1, dot_2, atol=1e-5), "RoPE phải giữ bất biến tích vô hướng theo khoảng cách (m - n)!"


def test_gqa_kv_cache_matches_full_prefill():
    """Bài test quan trọng nhất: Prefill 1 lượt vs. Decode từng token có KV Cache phải cho kết quả y hệt."""
    torch.manual_seed(42)
    cfg = LlamaConfig(d_model=64, n_heads=4, n_kv_heads=2, d_ff=176, max_seq_len=32)
    block = LlamaDecoderBlock(cfg).eval()
    cos, sin = precompute_rope_freqs(cfg.head_dim, cfg.max_seq_len)

    x = torch.randn(2, 12, cfg.d_model)

    with torch.no_grad():
        # Cách 1: Chạy full sequence một lượt
        out_full, _ = block(x, cos[:12], sin[:12], kv_cache=None)

        # Cách 2: Prefill 7 token đầu, sau đó decode từng token 1..5 với kv_cache
        out_prefill, cache = block(x[:, :7], cos[:7], sin[:7], kv_cache=None)
        step_outs = [out_prefill]
        for pos in range(7, 12):
            out_step, cache = block(
                x[:, pos : pos + 1],
                cos[pos : pos + 1],
                sin[pos : pos + 1],
                kv_cache=cache,
            )
            step_outs.append(out_step)
        out_cached = torch.cat(step_outs, dim=1)

    assert out_full.shape == out_cached.shape
    assert torch.allclose(out_full, out_cached, atol=1e-5), (
        f"Max diff = {(out_full - out_cached).abs().max().item():.6f}. "
        "Kiểm tra lại RoPE offset hoặc causal mask khi có kv_cache!"
    )


def test_backward_gradient_flow():
    torch.manual_seed(0)
    cfg = LlamaConfig(d_model=64, n_heads=4, n_kv_heads=2, d_ff=176, max_seq_len=32)
    block = LlamaDecoderBlock(cfg)
    cos, sin = precompute_rope_freqs(cfg.head_dim, cfg.max_seq_len)

    x = torch.randn(2, 8, cfg.d_model, requires_grad=True)
    out, _ = block(x, cos[:8], sin[:8])
    loss = out.pow(2).mean()
    loss.backward()

    assert x.grad is not None and torch.isfinite(x.grad).all()
    for name, p in block.named_parameters():
        assert p.grad is not None, f"Tham số {name} không có gradient!"
        assert torch.isfinite(p.grad).all(), f"Gradient của {name} bị NaN/Inf!"
