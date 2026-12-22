import math
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

try:
    import torch_npu
    HAS_NPU_OPS = True
except ImportError:
    HAS_NPU_OPS = False

@dataclass
class MiniMoEConfig:
    vocab_size: int = 32000
    dim: int = 640
    n_layers: int = 10
    n_heads: int = 10
    n_kv_heads: int = 2
    intermediate_size: int = 1280
    n_routed_experts: int = 4
    top_k: int = 2
    n_shared_experts: int = 1
    max_seq_len: int = 1024
    rms_eps: float = 1e-6
    aux_loss_coef: float = 1e-2
    use_fused_ops: bool = False
    use_ckpt: bool = False


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, use_fused: bool = False):
        super().__init__()
        self.eps = eps
        self.use_fused = use_fused and HAS_NPU_OPS
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_fused and x.device.type == "npu":
            out, _ = torch_npu.npu_rms_norm(x, self.weight.to(x.dtype), epsilon=self.eps)
            return out
        orig_dtype = x.dtype
        x_fp32 = x.float()
        var = x_fp32.pow(2).mean(-1, keepdim=True)
        return (x_fp32 * torch.rsqrt(var + self.eps)).to(orig_dtype) * self.weight


def precompute_rope_cos_sin(head_dim: int, max_seq_len: int, base: float = 10000.0, device=None):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(max_seq_len, device=device).float()
    freqs = torch.outer(t, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos()[None, None, :, :], emb.sin()[None, None, :, :]


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, use_fused: bool = False):
    if use_fused and HAS_NPU_OPS and x.device.type == "npu":
        return torch_npu.npu_rotary_mul(x, cos.to(x.dtype), sin.to(x.dtype))
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    rotated = torch.cat((-x2, x1), dim=-1)
    return (x * cos.to(x.dtype)) + (rotated * sin.to(x.dtype))


class SwiGLUMLP(nn.Module):
    def __init__(self, dim: int, inter_dim: int, use_fused: bool = False):
        super().__init__()
        self.use_fused = use_fused and HAS_NPU_OPS
        if self.use_fused:
            self.gate_up = nn.Linear(dim, inter_dim * 2, bias=False)
        else:
            self.gate = nn.Linear(dim, inter_dim, bias=False)
            self.up = nn.Linear(dim, inter_dim, bias=False)
        self.down = nn.Linear(inter_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_fused and x.device.type == "npu":
            gu = self.gate_up(x)
            act = torch_npu.npu_swiglu(gu, dim=-1)
            return self.down(act)
        return self.down(F.silu(self.gate(x)) * self.up(x))


class GQAAttention(nn.Module):
    def __init__(self, cfg: MiniMoEConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.head_dim = cfg.dim // cfg.n_heads
        self.use_fused = cfg.use_fused_ops

        self.wq = nn.Linear(cfg.dim, cfg.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(cfg.dim, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(cfg.dim, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(cfg.n_heads * self.head_dim, cfg.dim, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, s, _ = x.shape
        q = self.wq(x).view(b, s, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(b, s, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(b, s, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos[:, :, :s, :], sin[:, :, :s, :], self.use_fused)
        k = apply_rope(k, cos[:, :, :s, :], sin[:, :, :s, :], self.use_fused)

        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(b, s, -1)
        return self.wo(out)


class DeepSeekStyleMoE(nn.Module):
    def __init__(self, cfg: MiniMoEConfig):
        super().__init__()
        self.n_experts = cfg.n_routed_experts
        self.top_k = cfg.top_k
        self.use_fused = cfg.use_fused_ops and HAS_NPU_OPS
        self.gate = nn.Linear(cfg.dim, self.n_experts, bias=False)
        self.experts = nn.ModuleList([
            SwiGLUMLP(cfg.dim, cfg.intermediate_size, cfg.use_fused_ops)
            for _ in range(self.n_experts)
        ])
        self.shared_expert = SwiGLUMLP(
            cfg.dim, cfg.intermediate_size * cfg.n_shared_experts, cfg.use_fused_ops
        )

    def forward(self, x: torch.Tensor):
        b, s, d = x.shape
        flat_x = x.view(-1, d)
        logits = self.gate(flat_x)

        if self.use_fused and x.device.type == "npu":
            # npu_moe_gating_top_k_softmax 返回 (y_weights, expert_idx, row_idx)
            topk_weights, topk_idx, _ = torch_npu.npu_moe_gating_top_k_softmax(logits, k=self.top_k)
            probs = F.softmax(logits.float(), dim=-1)
        else:
            probs = F.softmax(logits.float(), dim=-1).to(x.dtype)
            topk_weights, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)

        topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-6)

        expert_mask = F.one_hot(topk_idx[:, 0].long(), num_classes=self.n_experts).float()
        f_i = expert_mask.mean(dim=0)
        p_i = probs.float().mean(dim=0)
        aux_loss = self.n_experts * torch.sum(f_i * p_i)

        out = self.shared_expert(flat_x)
        for e_id, expert in enumerate(self.experts):
            token_pos, k_pos = torch.where(topk_idx == e_id)
            if token_pos.numel() > 0:
                w = topk_weights[token_pos, k_pos].unsqueeze(-1).to(x.dtype)
                out.index_add_(0, token_pos, expert(flat_x[token_pos]) * w)

        return out.view(b, s, d), aux_loss


class DecoderBlock(nn.Module):
    def __init__(self, cfg: MiniMoEConfig):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.dim, cfg.rms_eps, cfg.use_fused_ops)
        self.attn = GQAAttention(cfg)
        self.ffn_norm = RMSNorm(cfg.dim, cfg.rms_eps, cfg.use_fused_ops)
        self.moe = DeepSeekStyleMoE(cfg)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        x = x + self.attn(self.attn_norm(x), cos, sin)
        moe_out, aux_loss = self.moe(self.ffn_norm(x))
        x = x + moe_out
        return x, aux_loss


class MiniMoEForCausalLM(nn.Module):
    def __init__(self, cfg: MiniMoEConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.layers = nn.ModuleList([DecoderBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.dim, cfg.rms_eps, cfg.use_fused_ops)
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        head_dim = cfg.dim // cfg.n_heads
        cos, sin = precompute_rope_cos_sin(head_dim, cfg.max_seq_len)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self._init_weights()

    def _init_weights(self):
        std = 0.02
        residual_std = std / math.sqrt(2 * self.cfg.n_layers)
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                # 对残差汇入层 (wo 和专家 down 投影) 做深度缩放，保证深层激活方差稳定为 1
                s = residual_std if (name.endswith(".wo") or name.endswith(".down")) else std
                nn.init.normal_(module.weight, mean=0.0, std=s)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=std)

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor = None):
        x = self.tok_emb(input_ids)
        total_aux_loss = torch.zeros((), device=x.device, dtype=torch.float32)

        for layer in self.layers:
            if self.cfg.use_ckpt and self.training:
                x, aux = checkpoint(layer, x, self.rope_cos, self.rope_sin, use_reentrant=False)
            else:
                x, aux = layer(x, self.rope_cos, self.rope_sin)
            total_aux_loss = total_aux_loss + aux

        logits = self.lm_head(self.norm(x))
        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            ce_loss = F.cross_entropy(
                shift_logits.view(-1, self.cfg.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,
            )
            loss = ce_loss + self.cfg.aux_loss_coef * (total_aux_loss / self.cfg.n_layers)
        return logits, loss
