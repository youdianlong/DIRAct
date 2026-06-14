

import torch.nn as nn
import time
from torch.autograd import Function
import torch
import torch.nn.functional as F
class GradReverse(Function):
    @staticmethod
    def forward(ctx, x, lambd=1.0):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        # 反向梯度乘以 -lambda
        return grad_output.neg() * ctx.lambd, None

def grad_reverse(x, lambd=1.0):
    return GradReverse.apply(x, lambd)


class Attention(nn.Module):
    def __init__(self, embed_dim, num_heads=1, dropout=0.0,causal=False):
        super(Attention,self).__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"

        self.casual = causal

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        # Query, Key, Value projections
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)

        # Final output projection
        self.out_proj = nn.Linear(embed_dim, embed_dim)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        """
        x: Tensor of shape [batch_size, seq_len, embed_dim]
        mask: Optional attention mask of shape [seq_len, seq_len]
        causal: 是否使用因果mask (用于解码器)
        """
        B, N, C = x.shape  # Batch, Sequence length, Embedding dim

        # Linear projections
        q = self.q_proj(x)  # [B, N, C]
        k = self.k_proj(x)
        v = self.v_proj(x)

        # Reshape for multi-head: [B, N, C] → [B, num_heads, N, head_dim]
        q = q.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)


        # Scaled dot-product attention
        attn_scores = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)  # [B, heads, N, N]

        if mask is not None:
            mask = mask.unsqueeze(0).unsqueeze(0)  # [1, 1, L, L]
            attn_scores = attn_scores.masked_fill(mask == 0, float("-inf"))

        if self.casual:  # causal mask (下三角)
            causal_mask = torch.tril(torch.ones(N, N, device=x.device)).bool()  # [N, N]
            attn_scores = attn_scores.masked_fill(~causal_mask, float('-inf'))

        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        attn_output = attn_weights @ v  # [B, heads, N, head_dim]

        # Concatenate heads
        attn_output = attn_output.transpose(1, 2).reshape(B, N, C)

        # Final linear projection
        out = self.out_proj(attn_output)
        return out



class FlashAttention(nn.Module):
    def __init__(self, embed_dim, num_heads=1, dropout=0.0, causal=False):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"

        self.causal = causal
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        # Query, Key, Value projections
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)

        # Final output projection
        self.out_proj = nn.Linear(embed_dim, embed_dim)

        self.dropout = dropout  # 注意：传给 F.scaled_dot_product_attention

    def forward(self, x, mask=None):
        """
        x: [B, N, C]
        attn_mask: Optional mask of shape [N, N] or [B, N, N] (bool or float)
                   True/1 = keep, False/0 = mask
        """
        B, N, C = x.shape

        # Linear projections
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # Reshape for multi-head
        q = q.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)  # [B, heads, N, head_dim]
        k = k.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        # 使用 PyTorch 2.0 内置 FlashAttention
        # attn_mask 支持 bool/float (additive mask)

        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=mask,  # e.g. [B, 1, N, N] or None
            dropout_p=self.dropout ,
            is_causal=self.causal
        )  # [B, heads, N, head_dim]

        # 合并多头
        out = out.transpose(1, 2).reshape(B, N, C)
        return self.out_proj(out)


class CrossAttention(nn.Module):
    def __init__(self, embed_dim, num_heads=1, dropout=0.0):
        super(CrossAttention,self).__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        # 分别为 Q, K, V 建立 projection
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        # 输出投影
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key_value, mask=None):
        """
        query:      [B, T_q, C]，来自一个输入（如解码器）
        key_value:  [B, T_kv, C]，来自另一个输入（如编码器）
        mask:       [B, T_q, T_kv]，可选的 attention mask（如 padding）
        """
        B, T_q, C = query.shape
        T_kv = key_value.shape[1]
        # 投影到 Q, K, V
        q = self.q_proj(query)
        k = self.k_proj(key_value)
        v = self.v_proj(key_value)

        # reshape 为多头注意力格式 [B, heads, T, head_dim]
        q = q.view(B, T_q, self.num_heads, self.head_dim).transpose(1, 2)  # [B, heads, T_q, head_dim]
        k = k.view(B, T_kv, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T_kv, self.num_heads, self.head_dim).transpose(1, 2)
        # 计算注意力分数
        attn_scores = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)  # [B, heads, T_q, T_kv]

        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, float("-inf"))

        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # 得到注意力加权输出
        attn_output = attn_weights @ v  # [B, heads, T_q, head_dim]

        # 合并多头
        attn_output = attn_output.transpose(1, 2).reshape(B, T_q, C)
        out = self.out_proj(attn_output)
        return out




class FlashCrossAttention(nn.Module):
    def __init__(self, embed_dim, num_heads=1, dropout=0.0, causal=False):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"

        self.causal = causal
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        # Q from x
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        # K, V from context
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)

        # Final output projection
        self.out_proj = nn.Linear(embed_dim, embed_dim)

        self.dropout = dropout

    def forward(self, x, context, mask=None):
        """
        x: [B, Nq, C]   (query sequence)
        context: [B, Nk, C] (key/value sequence)
        mask: Optional attention mask, shape [B, 1, Nq, Nk] or [Nq, Nk]
              True/1 = keep, False/0 = mask
        """
        B, Nq, C = x.shape
        Nk = context.size(1)

        # Projections
        q = self.q_proj(x)
        k = self.k_proj(context)
        v = self.v_proj(context)

        # Reshape for multi-head
        q = q.view(B, Nq, self.num_heads, self.head_dim).transpose(1, 2)  # [B, heads, Nq, head_dim]
        k = k.view(B, Nk, self.num_heads, self.head_dim).transpose(1, 2)  # [B, heads, Nk, head_dim]
        v = v.view(B, Nk, self.num_heads, self.head_dim).transpose(1, 2)

        # FlashAttention
        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=mask,          # e.g. [B, 1, Nq, Nk] or None
            dropout_p=self.dropout ,
            is_causal=self.causal
        )  # [B, heads, Nq, head_dim]

        # Merge heads
        out = out.transpose(1, 2).reshape(B, Nq, C)
        return self.out_proj(out)



class TransformerBlock(nn.Module):
    def __init__(self, embed_dim,attention, dropout=0.0 , ):
        super(TransformerBlock, self).__init__()

        self.attn = attention
        self.layernorm1 = nn.LayerNorm(embed_dim)

        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
            nn.Dropout(dropout)
        )

        self.layernorm2 = nn.LayerNorm(embed_dim)

    def forward(self ,query ,key_value=None , mask=None):
        if key_value == None:

            x = query + self.attn(self.layernorm1(query),mask=mask)
            x = x + self.mlp(self.layernorm2(x))
        else:
            x = query + self.attn(self.layernorm1(query),self.layernorm1(key_value),mask=mask)
            x = x + self.mlp(self.layernorm2(x))
        return x


# ====== Benchmark ======
def benchmark(attn_cls, B=4, N=4096, C=256, heads=8, causal=False):
    x = torch.randn(B, N, C, device="cuda", dtype=torch.float16)

    model = attn_cls(C, num_heads=heads ).cuda().half()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    # 预热
    for _ in range(5):
        _ = model(x,x)

    torch.cuda.synchronize()
    start = time.time()
    torch.cuda.reset_peak_memory_stats()

    for _ in range(10):
        _ = model(x,x)

    torch.cuda.synchronize()
    end = time.time()

    mem = torch.cuda.max_memory_allocated() / 1024**2
    return (end - start) / 10, mem

# if __name__ == '__main__':
#     B =1
#     L = 64
#     hidden_dim = 128
#     attn = Attention(hidden_dim, num_heads=8,causal=True).cuda()
#     cross_attn = CrossAttention(hidden_dim, num_heads=8).cuda()
#     block = TransformerBlock(hidden_dim,attn).cuda()
#     x = torch.randn(B,L, hidden_dim).cuda()
#     z = torch.randn(B,L, hidden_dim).cuda()
#
#     y = block(x)
#
#
#     print(y.shape)

if __name__ == "__main__":
    B, N, C, H = 4, 4096, 256, 8

    t1, m1 = benchmark(CrossAttention, B, N, C, H)
    t2, m2 = benchmark(FlashCrossAttention, B, N, C, H)

    print(f"Standard Attention: {t1:.4f} sec/iter, {m1:.1f} MB")
    print(f"Flash Attention:    {t2:.4f} sec/iter, {m2:.1f} MB")


