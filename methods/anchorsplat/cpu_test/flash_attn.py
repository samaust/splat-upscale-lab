"""CPU stand-in for FlashAttention, for the smoke test only. Same maths, without the speed."""
import torch
import torch.nn.functional as F


def flash_attn_varlen_qkvpacked_func(qkv, cu_seqlens, max_seqlen, dropout_p=0.0, softmax_scale=None):
    q, k, v = qkv.float().permute(1, 2, 0, 3)  # each (heads, points, channels)
    default_scale = q.shape[-1] ** -0.5
    q = q * ((softmax_scale or default_scale) / default_scale)
    bounds = cu_seqlens.tolist()
    parts = [
        F.scaled_dot_product_attention(q[:, a:b], k[:, a:b], v[:, a:b], dropout_p=dropout_p)
        for a, b in zip(bounds, bounds[1:])
    ]
    return torch.cat(parts, dim=1).transpose(0, 1).to(qkv.dtype)
