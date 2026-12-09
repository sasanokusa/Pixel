"""Modernized Pixel (RGB 3-byte tokenizer-free) architectures + matched Byte/BPE baselines.

Includes:
  1. PixelOriginalWrapper  : Faithful Summer110622/Pixel architecture (float Linear(3,d) + independent R/G/B heads)
  2. PixelCondHead         : Paper Section 4 ablation (float Linear(3,d) + within-triplet R->G->B autoregressive head)
  3. PixelV2Config / PixelV2ForCausalLM (HF PreTrainedModel compatible, tokenizer-free pixel_values [B,T,3]):
       - Discrete byte embeddings + strictly-causal depthwise byte Conv1d across pixel boundaries
       - Optional BLT/Engram-style causal multi-scale byte/RGB n-gram hash conditional memory with context gating
       - Modern 2026 Transformer backbone: RoPE, RMSNorm, QK-Norm, GQA, ReLU^2 or SwiGLU, x0 & v0 residuals, logit softcap
       - Within-triplet 3-step Local Autoregressive Decoder (R -> G -> B) with exact phase-aware generation
  4. ModernTokenLM         : Matched 2026 Transformer backbone for Byte-level (V=256) and BPE (V=32768) controls
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import pixel_lab  # noqa: F401  # masks broken `kernels` pkg before transformers import
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput

PAD_BYTE = 254  # 0xFE: invalid UTF-8 byte used for doc end padding (masked from loss)
EOS_BYTE = 255  # 0xFF: invalid UTF-8 byte; (255,255,255) white pixel marks <EOS>/<BOS>


def rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return F.rms_norm(x, (x.size(-1),), eps=eps)


def apply_rotary_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D], cos/sin: [1, 1, T, D//2]
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)


class RotaryCache(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int, base: float = 10000.0):
        super().__init__()
        self.head_dim = head_dim
        self.base = base
        self._build(max_seq_len, device=torch.device("cpu"))

    def _build(self, seq_len: int, device: torch.device):
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.head_dim, 2, device=device, dtype=torch.float32) / self.head_dim))
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("cos", freqs.cos()[None, None, :, :].to(torch.bfloat16), persistent=False)
        self.register_buffer("sin", freqs.sin()[None, None, :, :].to(torch.bfloat16), persistent=False)
        self.max_len = seq_len

    def get(self, seq_len: int, device: torch.device, dtype: torch.dtype):
        if seq_len > self.max_len or self.cos.device != device:
            self._build(max(seq_len, self.max_len), device)
        return self.cos[:, :, :seq_len].to(dtype), self.sin[:, :, :seq_len].to(dtype)


class ModernAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, use_v0_res: bool = True):
        super().__init__()
        assert d_model % n_heads == 0 and n_heads % n_kv_heads == 0
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.n_rep = n_heads // n_kv_heads
        self.wq = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.use_v0_res = use_v0_res
        if use_v0_res:
            self.v_lambda = nn.Parameter(torch.tensor(0.5))

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        v0: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, C = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if v0 is None:
            v0_out = v
        else:
            v0_out = v0
            if self.use_v0_res:
                lam = torch.sigmoid(self.v_lambda).to(v.dtype)
                v = (1.0 - lam) * v + lam * v0
        q = apply_rotary_emb(rms_norm(q), cos, sin)
        k = apply_rotary_emb(rms_norm(k), cos, sin)
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v_attn = v.repeat_interleave(self.n_rep, dim=1)
        else:
            v_attn = v
        y = F.scaled_dot_product_attention(q, k, v_attn, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.wo(y), v0_out


class ModernMLP(nn.Module):
    def __init__(self, d_model: int, intermediate_size: int, mlp_type: str = "relu2"):
        super().__init__()
        self.mlp_type = mlp_type
        if mlp_type == "relu2":
            self.w_in = nn.Linear(d_model, intermediate_size, bias=False)
            self.w_out = nn.Linear(intermediate_size, d_model, bias=False)
        elif mlp_type == "swiglu":
            self.w_gate = nn.Linear(d_model, intermediate_size, bias=False)
            self.w_up = nn.Linear(d_model, intermediate_size, bias=False)
            self.w_out = nn.Linear(intermediate_size, d_model, bias=False)
        else:
            raise ValueError(f"Unknown mlp_type={mlp_type}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mlp_type == "relu2":
            return self.w_out(F.relu(self.w_in(x)).square())
        return self.w_out(F.silu(self.w_gate(x)) * self.w_up(x))


class ModernBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, intermediate_size: int, mlp_type: str = "relu2", use_v0_res: bool = True):
        super().__init__()
        self.attn = ModernAttention(d_model, n_heads, n_kv_heads, use_v0_res=use_v0_res)
        self.mlp = ModernMLP(d_model, intermediate_size, mlp_type=mlp_type)
        self.resid_lambda = nn.Parameter(torch.tensor(1.0))
        self.x0_lambda = nn.Parameter(torch.tensor(0.1))

    def forward(
        self,
        x: torch.Tensor,
        x0: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        v0: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.resid_lambda.to(x.dtype) * x + self.x0_lambda.to(x.dtype) * x0
        a, v0 = self.attn(rms_norm(x), cos, sin, v0=v0)
        x = x + a
        x = x + self.mlp(rms_norm(x))
        return x, v0


class CausalEngramMemory(nn.Module):
    """DeepSeek Engram (2026) + Meta BLT (2025) inspired tokenizer-free causal byte n-gram conditional memory.

    Strictly causal: for pixel t (bytes 3t, 3t+1, 3t+2), hashes only bytes <= 3t+2:
      - exact RGB triplet (b_{3t}, b_{3t+1}, b_{3t+2}) -> captures every 3-byte Japanese char & aligned EN trigram
      - cross-boundary 3-grams ending at 3t and 3t+1  -> phase-invariant 3-byte coverage
      - cross-boundary 4-gram ending at 3t+2          -> short subwords / words
      - cross-boundary 6-gram (2-pixel span) ending at 3t+2 -> 2-kanji compounds & 6-char English stems
    Retrieved embeddings pass through a context-aware Engram gate before entering the residual stream.
    """

    def __init__(self, d_model: int, num_buckets: int = 65537, hash_dim: int = 64, context_gated: bool = True):
        super().__init__()
        self.num_buckets = num_buckets
        self.n_tables = 5  # tri_0, tri_1, tri_2, quad, hex
        self.tables = nn.ModuleList([nn.Embedding(num_buckets, hash_dim) for _ in range(self.n_tables)])
        for emb in self.tables:
            nn.init.normal_(emb.weight, mean=0.0, std=0.02)
        in_dim = self.n_tables * hash_dim
        self.context_gated = context_gated
        self.proj_v = nn.Linear(in_dim, d_model, bias=False)
        nn.init.zeros_(self.proj_v.weight)  # zero-init residual injection for smooth training start
        if context_gated:
            self.proj_k = nn.Linear(in_dim, d_model, bias=False)
            self.gate_scale = d_model ** -0.5

    def _compute_hashes(self, pixel_values_long: torch.Tensor) -> list[torch.Tensor]:
        # pixel_values_long: [B, T, 3] int64 in 0..255
        B, T, _ = pixel_values_long.shape
        raw = pixel_values_long.reshape(B, T * 3)
        # Left-pad by 5 zeros (strictly causal)
        padded = F.pad(raw, (5, 0), value=0)
        # Indices of pixel t's three bytes in `padded` are:
        #   b0 (3t)   -> offset 5 + 3t
        #   b1 (3t+1) -> offset 6 + 3t
        #   b2 (3t+2) -> offset 7 + 3t
        # Previous bytes:
        #   bm3 (3t-3) -> offset 2 + 3t
        #   bm2 (3t-2) -> offset 3 + 3t
        #   bm1 (3t-1) -> offset 4 + 3t
        bm3 = padded[:, 2 : 2 + 3 * T : 3]
        bm2 = padded[:, 3 : 3 + 3 * T : 3]
        bm1 = padded[:, 4 : 4 + 3 * T : 3]
        b0 = padded[:, 5 : 5 + 3 * T : 3]
        b1 = padded[:, 6 : 6 + 3 * T : 3]
        b2 = padded[:, 7 : 7 + 3 * T : 3]

        M = self.num_buckets
        # Multiplicative-XOR polynomial hashes with distinct large odd primes (fits safely in int64)
        h_tri2 = ((b0 * 1315423911) ^ (b1 * 2654435761) ^ (b2 * 97531)) % M
        h_tri0 = ((bm2 * 1000003) ^ (bm1 * 15485863) ^ (b0 * 32452843)) % M
        h_tri1 = ((bm1 * 49979687) ^ (b0 * 67867967) ^ (b1 * 86028121)) % M
        h_quad = ((bm1 * 104729) ^ (b0 * 224737) ^ (b1 * 350377) ^ (b2 * 479909)) % M
        h_hex = (
            (bm3 * 611953)
            ^ (bm2 * 746773)
            ^ (bm1 * 882377)
            ^ (b0 * 1020379)
            ^ (b1 * 1159523)
            ^ (b2 * 1299709)
        ) % M
        return [h_tri2, h_tri0, h_tri1, h_quad, h_hex]

    def forward(self, x: torch.Tensor, pixel_values_long: torch.Tensor) -> torch.Tensor:
        hashes = self._compute_hashes(pixel_values_long)
        e = torch.cat([tbl(h) for tbl, h in zip(self.tables, hashes)], dim=-1).to(x.dtype)
        v = self.proj_v(e)
        if not self.context_gated:
            return x + v
        k = rms_norm(self.proj_k(e))
        q = rms_norm(x)
        # Scalar context gate per position (Engram Eq. 4)
        gate = torch.sigmoid((q * k).sum(dim=-1, keepdim=True) * self.gate_scale)
        return x + gate * v


class WithinTripletARDecoder(nn.Module):
    """Exact within-triplet autoregressive local decoder: p(R|h) * p(G|h, R) * p(B|h, R, G).

    Operates on sequence length 3 (the 3 RGB channels of the target pixel),
    so training is 100% parallel across all B*T positions (<4% backbone compute),
    and generation handles arbitrary prompt lengths cleanly without NUL padding artifacts.
    """

    def __init__(self, d_model: int, d_local: int = 384, n_local_layers: int = 2, n_local_heads: int = 6, logit_softcap: float = 30.0):
        super().__init__()
        self.d_local = d_local
        self.logit_softcap = logit_softcap
        self.h_proj = nn.Linear(d_model, d_local, bias=False)
        self.byte_emb = nn.Embedding(256, d_local)
        self.channel_pos = nn.Embedding(3, d_local)
        self.blocks = nn.ModuleList([
            _LocalBlock(d_local, n_local_heads) for _ in range(n_local_layers)
        ])
        # Shared 256-way byte head (phase-equivariant across R, G, B) + per-channel bias
        self.lm_head = nn.Linear(d_local, 256, bias=False)
        self.channel_bias = nn.Parameter(torch.zeros(3, 256))

    def _run_local(self, u: torch.Tensor) -> torch.Tensor:
        # u: [N, 3, d_local]
        for blk in self.blocks:
            u = blk(u)
        logits = self.lm_head(rms_norm(u)) + self.channel_bias[None, :, :]
        if self.logit_softcap > 0:
            logits = self.logit_softcap * torch.tanh(logits / self.logit_softcap)
        return logits

    def forward(self, h: torch.Tensor, target_pixels: torch.Tensor) -> torch.Tensor:
        """Teacher-forced exact joint logits for predicting `target_pixels` [B, T, 3] from `h` [B, T, d_model].
        Returns logits of shape [B, T, 3, 256].
        """
        B, T, _ = h.shape
        h_loc = self.h_proj(rms_norm(h))  # [B, T, d_local]
        r_emb = self.byte_emb(target_pixels[..., 0])  # known R for predicting G
        g_emb = self.byte_emb(target_pixels[..., 1])  # known G for predicting B
        zeros = torch.zeros_like(r_emb)
        # Step 0 sees [h], Step 1 sees [h + emb(R)], Step 2 sees [h + emb(G)] (and attends to Step 1 which saw R!)
        prev_byte_embs = torch.stack((zeros, r_emb, g_emb), dim=2)  # [B, T, 3, d_local]
        pos = self.channel_pos.weight[None, None, :, :].to(h_loc.dtype)
        u = h_loc.unsqueeze(2) + prev_byte_embs + pos
        logits = self._run_local(u.reshape(B * T, 3, self.d_local))
        return logits.view(B, T, 3, 256)

    @torch.no_grad()
    def sample_pixel(
        self,
        h_last: torch.Tensor,
        temperature: float = 0.8,
        top_k: int = 40,
        top_p: float = 0.95,
        forced_prefix: Optional[list[int]] = None,
    ) -> torch.Tensor:
        """Autoregressively decode 1 RGB triplet [B, 3] from backbone state h_last [B, d_model].
        If `forced_prefix` has length 1 or 2 (partial UTF-8 prompt tail), forces those channels and samples the rest!
        """
        B = h_last.shape[0]
        device = h_last.device
        h_loc = self.h_proj(rms_norm(h_last))  # [B, d_local]
        pos = self.channel_pos.weight.to(h_loc.dtype)  # [3, d_local]
        out_bytes = torch.zeros((B, 3), dtype=torch.long, device=device)
        prefix = forced_prefix or []

        for c in range(3):
            if c < len(prefix):
                out_bytes[:, c] = prefix[c]
                continue
            # Build causal prefix [0..c]
            seq = []
            for j in range(c + 1):
                if j == 0:
                    eb = torch.zeros_like(h_loc)
                else:
                    eb = self.byte_emb(out_bytes[:, j - 1])
                seq.append(h_loc + eb + pos[j])
            u = torch.stack(seq, dim=1)  # [B, c+1, d_local]
            for blk in self.blocks:
                u = blk(u)
            scores = self.lm_head(rms_norm(u[:, -1])) + self.channel_bias[c]
            if self.logit_softcap > 0:
                scores = self.logit_softcap * torch.tanh(scores / self.logit_softcap)
            # Never sample PAD_BYTE (254) during generation
            scores[:, PAD_BYTE] = float("-inf")
            if temperature <= 0.0:
                nxt = scores.argmax(dim=-1)
            else:
                scores = scores / temperature
                if top_k and top_k < 256:
                    thresh = scores.topk(top_k, dim=-1).values[..., -1, None]
                    scores = scores.masked_fill(scores < thresh, float("-inf"))
                probs = F.softmax(scores, dim=-1)
                if top_p < 1.0:
                    sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                    cdf = sorted_probs.cumsum(dim=-1)
                    mask = cdf - sorted_probs > top_p
                    sorted_probs = sorted_probs.masked_fill(mask, 0.0)
                    sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                    sampled_sorted = torch.multinomial(sorted_probs, 1)
                    nxt = sorted_idx.gather(-1, sampled_sorted).squeeze(-1)
                else:
                    nxt = torch.multinomial(probs, 1).squeeze(-1)
            out_bytes[:, c] = nxt
        return out_bytes


class _LocalBlock(nn.Module):
    """Tiny causal Transformer block for T_local <= 3 (uses fast explicit 3x3 matmul attention)."""

    def __init__(self, d: int, n_heads: int):
        super().__init__()
        assert d % n_heads == 0
        self.h = n_heads
        self.hd = d // n_heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        self.w1 = nn.Linear(d, 3 * d, bias=False)
        self.w2 = nn.Linear(3 * d, d, bias=False)
        mask = torch.triu(torch.full((3, 3), float("-inf")), diagonal=1)
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [N, L, D] with L <= 3
        N, L, D = x.shape
        qkv = self.qkv(rms_norm(x)).view(N, L, 3, self.h, self.hd)
        q, k, v = qkv.unbind(2)
        q = rms_norm(q).transpose(1, 2)  # [N, H, L, hd]
        k = rms_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        att = torch.matmul(q, k.transpose(-2, -1)) * (self.hd ** -0.5)
        att = att + self.causal_mask[:L, :L].to(att.dtype)
        w = F.softmax(att, dim=-1)
        y = torch.matmul(w, v).transpose(1, 2).contiguous().view(N, L, D)
        x = x + self.wo(y)
        x = x + self.w2(F.relu(self.w1(rms_norm(x))).square())
        return x


class ByteStreamLocalDecoder(nn.Module):
    """BLT/MEGABYTE/H-Net-inspired continuous byte-stream local decoder specialized for RGB P=3.

    Receives:
      - 3 disentangled channel conditioning slots per pixel from the Global RGB Backbone: H -> [B, T-1, 3, d_local]
      - Shifted previous raw byte embeddings (+ optional causal local encoder U-Net skip!)
    Runs `n_local_layers` fast causal Transformer layers (cuDNN FlashAttention) over length 3*(T-1),
    eliminating RGB 3-byte boundary seams completely while keeping >90% of FLOPs in the 3x-compressed global backbone!
    """

    def __init__(
        self,
        d_model: int,
        d_local: int = 384,
        n_local_layers: int = 2,
        n_local_heads: int = 6,
        max_byte_len: int = 4096,
        logit_softcap: float = 30.0,
        use_enc_skip: bool = True,
    ):
        super().__init__()
        self.d_local = d_local
        self.logit_softcap = logit_softcap
        self.use_enc_skip = use_enc_skip
        self.h_to_slots = nn.Linear(d_model, 3 * d_local, bias=False)
        self.byte_emb = nn.Embedding(256, d_local)
        self.channel_pos = nn.Embedding(3, d_local)
        if use_enc_skip:
            self.skip_lambda = nn.Parameter(torch.tensor(-1.5))
        self.rope = RotaryCache(d_local // n_local_heads, max_byte_len)
        self.blocks = nn.ModuleList([
            ModernBlock(d_local, n_local_heads, n_local_heads, int(d_local * 3), mlp_type="relu2", use_v0_res=False)
            for _ in range(n_local_layers)
        ])
        self.lm_head = nn.Linear(d_local, 256, bias=False)
        self.channel_bias = nn.Parameter(torch.zeros(3, 256))

    def forward(
        self,
        h_global: torch.Tensor,
        raw_bytes: torch.Tensor,
        enc_byte_states: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        h_global:        [B, T-1, d_model] (backbone outputs for pixels 0..T-2)
        raw_bytes:       [B, 3*T]          (full byte sequence; predicts raw_bytes[:, 3:])
        enc_byte_states: [B, 3*T, d_local] (strictly causal local encoder byte states, optional)
        Returns logits:  [B, T-1, 3, 256]
        """
        B, Tm1, _ = h_global.shape
        L = Tm1 * 3
        slots = self.h_to_slots(rms_norm(h_global)).view(B, L, self.d_local)
        # Strictly causal previous byte for target index (3 + k) is raw_bytes[:, 2 + k]
        prev_bytes = raw_bytes[:, 2 : 2 + L]
        phase = torch.arange(3, device=raw_bytes.device).repeat(Tm1)
        u = slots + self.byte_emb(prev_bytes) + self.channel_pos(phase)[None, :, :]
        if self.use_enc_skip and enc_byte_states is not None:
            u = u + torch.sigmoid(self.skip_lambda).to(u.dtype) * enc_byte_states[:, 2 : 2 + L]
        u = rms_norm(u)
        u0 = u
        cos, sin = self.rope.get(L, u.device, u.dtype)
        v0 = None
        for blk in self.blocks:
            u, v0 = blk(u, u0, cos, sin, v0)
        logits = self.lm_head(rms_norm(u)).view(B, Tm1, 3, 256) + self.channel_bias[None, None, :, :]
        if self.logit_softcap > 0:
            logits = self.logit_softcap * torch.tanh(logits / self.logit_softcap)
        return logits


class PixelV2Config(PretrainedConfig):
    model_type = "pixel_v2"

    def __init__(
        self,
        hidden_size: int = 768,
        num_hidden_layers: int = 12,
        num_attention_heads: int = 12,
        num_key_value_heads: int = 6,
        intermediate_size: int = 3072,
        max_position_embeddings: int = 1024,
        mlp_type: str = "relu2",
        input_mode: str = "discrete_conv",  # "linear_float" | "discrete" | "discrete_conv" | "byte_local_enc"
        head_mode: str = "ar_local",        # "parallel" | "ar_local" | "byte_stream_local"
        d_local: int = 384,
        n_enc_layers: int = 1,
        n_local_layers: int = 2,
        n_local_heads: int = 6,
        use_engram: bool = True,
        engram_buckets: int = 65537,
        engram_hash_dim: int = 64,
        engram_layer: int = 2,
        engram_context_gated: bool = True,
        use_v0_res: bool = True,
        logit_softcap: float = 30.0,
        byte_emb_dim: int = 256,
        conv_kernel: int = 6,
        rope_base: float = 10000.0,
        channels: int = 3,
        **kwargs,
    ):
        if channels != 3:
            raise ValueError("PixelV2 requires 3 RGB channels")
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.intermediate_size = intermediate_size
        self.max_position_embeddings = max_position_embeddings
        self.mlp_type = mlp_type
        self.input_mode = input_mode
        self.head_mode = head_mode
        self.d_local = d_local
        self.n_enc_layers = n_enc_layers
        self.n_local_layers = n_local_layers
        self.n_local_heads = n_local_heads
        self.use_engram = use_engram
        self.engram_buckets = engram_buckets
        self.engram_hash_dim = engram_hash_dim
        self.engram_layer = engram_layer
        self.engram_context_gated = engram_context_gated
        self.use_v0_res = use_v0_res
        self.logit_softcap = logit_softcap
        self.byte_emb_dim = byte_emb_dim
        self.conv_kernel = conv_kernel
        self.rope_base = rope_base
        self.channels = channels
        super().__init__(**kwargs)


class PixelV2ForCausalLM(PreTrainedModel):
    config_class = PixelV2Config
    base_model_prefix = "pixel_v2"
    main_input_name = "pixel_values"

    def __init__(self, config: PixelV2Config):
        super().__init__(config)
        d = config.hidden_size
        self.input_mode = config.input_mode
        self.head_mode = config.head_mode

        if config.input_mode == "linear_float":
            self.input_projection = nn.Linear(3, d)
        elif config.input_mode == "discrete":
            self.byte_emb = nn.Embedding(256, config.byte_emb_dim)
            self.phase_emb = nn.Embedding(3, config.byte_emb_dim)
            self.pixel_proj = nn.Linear(3 * config.byte_emb_dim, d, bias=False)
        elif config.input_mode == "discrete_conv":
            self.byte_emb = nn.Embedding(256, config.byte_emb_dim)
            self.phase_emb = nn.Embedding(3, config.byte_emb_dim)
            self.byte_conv = nn.Conv1d(
                config.byte_emb_dim,
                config.byte_emb_dim,
                kernel_size=config.conv_kernel,
                groups=config.byte_emb_dim,
                bias=True,
            )
            self.pixel_proj = nn.Linear(3 * config.byte_emb_dim, d, bias=False)
        elif config.input_mode == "byte_local_enc":
            dl = config.d_local
            self.byte_emb = nn.Embedding(256, dl)
            self.phase_emb = nn.Embedding(3, dl)
            self.byte_conv = nn.Conv1d(dl, dl, kernel_size=config.conv_kernel, groups=dl, bias=True)
            self.enc_rope = RotaryCache(dl // config.n_local_heads, config.max_position_embeddings * 3 + 16, base=config.rope_base)
            self.enc_blocks = nn.ModuleList([
                ModernBlock(dl, config.n_local_heads, config.n_local_heads, int(dl * 3), mlp_type="relu2", use_v0_res=False)
                for _ in range(config.n_enc_layers)
            ])
            self.pixel_proj = nn.Linear(3 * dl, d, bias=False)
        else:
            raise ValueError(f"Unknown input_mode={config.input_mode}")

        self.rope = RotaryCache(d // config.num_attention_heads, config.max_position_embeddings, base=config.rope_base)
        self.blocks = nn.ModuleList([
            ModernBlock(
                d,
                config.num_attention_heads,
                config.num_key_value_heads,
                config.intermediate_size,
                mlp_type=config.mlp_type,
                use_v0_res=config.use_v0_res,
            )
            for _ in range(config.num_hidden_layers)
        ])

        self.use_engram = config.use_engram
        if config.use_engram:
            self.engram = CausalEngramMemory(
                d_model=d,
                num_buckets=config.engram_buckets,
                hash_dim=config.engram_hash_dim,
                context_gated=config.engram_context_gated,
            )
            self.engram_layer = min(config.engram_layer, config.num_hidden_layers - 1)

        if config.head_mode == "parallel":
            self.channel_heads = nn.ModuleList([nn.Linear(d, 256, bias=True) for _ in range(3)])
        elif config.head_mode == "ar_local":
            self.local_decoder = WithinTripletARDecoder(
                d_model=d,
                d_local=config.d_local,
                n_local_layers=config.n_local_layers,
                n_local_heads=config.n_local_heads,
                logit_softcap=config.logit_softcap,
            )
        elif config.head_mode == "byte_stream_local":
            self.local_decoder = ByteStreamLocalDecoder(
                d_model=d,
                d_local=config.d_local,
                n_local_layers=config.n_local_layers,
                n_local_heads=config.n_local_heads,
                max_byte_len=config.max_position_embeddings * 3 + 16,
                logit_softcap=config.logit_softcap,
                use_enc_skip=(config.input_mode == "byte_local_enc"),
            )
        else:
            raise ValueError(f"Unknown head_mode={config.head_mode}")

        self.apply(self._init_weights)
        # Zero-init residual output projections (muP / modded-nanogpt stability)
        for blk in self.blocks:
            nn.init.zeros_(blk.attn.wo.weight)
            nn.init.zeros_(blk.mlp.w_out.weight)
        if config.input_mode == "byte_local_enc":
            for blk in self.enc_blocks:
                nn.init.zeros_(blk.attn.wo.weight)
                nn.init.zeros_(blk.mlp.w_out.weight)
        if config.head_mode == "byte_stream_local":
            for blk in self.local_decoder.blocks:
                nn.init.zeros_(blk.attn.wo.weight)
                nn.init.zeros_(blk.mlp.w_out.weight)
        if config.use_engram:
            nn.init.zeros_(self.engram.proj_v.weight)

    def _init_weights(self, m: nn.Module):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, nn.Conv1d):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def encode_pixels(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        pv_long = pixel_values.long().clamp(0, 255)
        B, T, _ = pv_long.shape
        enc_byte_states = None
        if self.input_mode == "linear_float":
            x = self.input_projection(pixel_values.to(self.input_projection.weight.dtype) / 127.5 - 1.0)
        elif self.input_mode == "discrete":
            e = self.byte_emb(pv_long) + self.phase_emb.weight[None, None, :, :]
            x = self.pixel_proj(e.reshape(B, T, -1))
        elif self.input_mode == "discrete_conv":
            # Strictly causal byte-level depthwise Conv1d across pixel boundaries
            raw = pv_long.reshape(B, T * 3)
            phase = torch.arange(3, device=raw.device).repeat(T)
            eb = self.byte_emb(raw) + self.phase_emb(phase)[None, :, :]  # [B, 3T, db]
            eb_t = eb.transpose(1, 2)  # [B, db, 3T]
            eb_pad = F.pad(eb_t, (self.config.conv_kernel - 1, 0))
            eb_conv = eb + F.silu(self.byte_conv(eb_pad)).transpose(1, 2)
            x = self.pixel_proj(eb_conv.reshape(B, T, -1))
        else:
            # byte_local_enc: causal byte conv + lightweight byte-level causal Transformer encoder
            raw = pv_long.reshape(B, T * 3)
            L = T * 3
            phase = torch.arange(3, device=raw.device).repeat(T)
            eb = self.byte_emb(raw) + self.phase_emb(phase)[None, :, :]
            eb_pad = F.pad(eb.transpose(1, 2), (self.config.conv_kernel - 1, 0))
            eb = rms_norm(eb + F.silu(self.byte_conv(eb_pad)).transpose(1, 2))
            eb0 = eb
            cos, sin = self.enc_rope.get(L, eb.device, eb.dtype)
            v0 = None
            for blk in self.enc_blocks:
                eb, v0 = blk(eb, eb0, cos, sin, v0)
            enc_byte_states = eb
            x = self.pixel_proj(eb.reshape(B, T, -1))
        return rms_norm(x), pv_long, enc_byte_states

    def forward_backbone(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        B, T, C = pixel_values.shape
        if C != 3:
            raise ValueError("pixel_values must have shape [B, T, 3]")
        x, pv_long, enc_byte_states = self.encode_pixels(pixel_values)
        x0 = x
        cos, sin = self.rope.get(T, x.device, x.dtype)
        v0 = None
        for idx, blk in enumerate(self.blocks):
            x, v0 = blk(x, x0, cos, sin, v0)
            if self.use_engram and idx == self.engram_layer:
                x = self.engram(x, pv_long)
        return x, pv_long, enc_byte_states

    def forward(
        self,
        pixel_values: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        ignore_pad: bool = True,
        **kwargs,
    ) -> CausalLMOutput:
        h, pv_long, enc_byte_states = self.forward_backbone(pixel_values)
        loss = None
        if self.head_mode == "parallel":
            h_n = rms_norm(h)
            logits = torch.stack([head(h_n) for head in self.channel_heads], dim=2)  # [B, T, 3, 256]
            if self.config.logit_softcap > 0:
                logits = self.config.logit_softcap * torch.tanh(logits / self.config.logit_softcap)
            if labels is not None:
                tgt = labels[:, 1:].long()
                loss = F.cross_entropy(
                    logits[:, :-1].reshape(-1, 256),
                    tgt.reshape(-1),
                    ignore_index=PAD_BYTE if ignore_pad else -100,
                )
        elif self.head_mode == "ar_local":
            tgt = (labels if labels is not None else pv_long)[:, 1:].long()
            logits = self.local_decoder(h[:, :-1], tgt)  # [B, T-1, 3, 256]
            if labels is not None:
                loss = F.cross_entropy(
                    logits.reshape(-1, 256),
                    tgt.reshape(-1),
                    ignore_index=PAD_BYTE if ignore_pad else -100,
                )
        else:
            # byte_stream_local: continuous byte-stream causal local decoder across all 3*(T-1) bytes!
            raw_bytes = pv_long.reshape(pv_long.shape[0], -1)
            logits = self.local_decoder(h[:, :-1], raw_bytes, enc_byte_states=enc_byte_states)
            if labels is not None:
                tgt = labels[:, 1:].long()
                loss = F.cross_entropy(
                    logits.reshape(-1, 256),
                    tgt.reshape(-1),
                    ignore_index=PAD_BYTE if ignore_pad else -100,
                )
        return CausalLMOutput(loss=loss, logits=logits)

    @staticmethod
    def _sample_from_scores(scores: torch.Tensor, temperature: float, top_k: int, top_p: float) -> torch.Tensor:
        scores = scores.clone()
        scores[:, PAD_BYTE] = float("-inf")
        if temperature <= 0.0:
            return scores.argmax(dim=-1)
        scores = scores / temperature
        if top_k and top_k < 256:
            thresh = scores.topk(top_k, dim=-1).values[..., -1, None]
            scores = scores.masked_fill(scores < thresh, float("-inf"))
        probs = F.softmax(scores, dim=-1)
        if top_p < 1.0:
            sp, si = torch.sort(probs, descending=True, dim=-1)
            cdf = sp.cumsum(dim=-1)
            sp = sp.masked_fill(cdf - sp > top_p, 0.0)
            sp = sp / sp.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            return si.gather(-1, torch.multinomial(sp, 1)).squeeze(-1)
        return torch.multinomial(probs, 1).squeeze(-1)

    @torch.no_grad()
    def generate_text(
        self,
        prompt: str,
        max_new_pixels: int = 96,
        temperature: float = 0.8,
        top_k: int = 40,
        top_p: float = 0.95,
        stop_on_eos: bool = True,
        prepend_bos: bool = True,
    ) -> str:
        """Phase-exact tokenizer-free UTF-8 generation from arbitrary-length prompts."""
        was_training = self.training
        self.eval()
        try:
            return self._generate_text_impl(
                prompt=prompt,
                max_new_pixels=max_new_pixels,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                stop_on_eos=stop_on_eos,
                prepend_bos=prepend_bos,
            )
        finally:
            if was_training:
                self.train()

    def _generate_text_impl(
        self,
        prompt: str,
        max_new_pixels: int = 96,
        temperature: float = 0.8,
        top_k: int = 40,
        top_p: float = 0.95,
        stop_on_eos: bool = True,
        prepend_bos: bool = True,
    ) -> str:
        device = next(self.parameters()).device
        raw = prompt.encode("utf-8")
        max_ctx = self.config.max_position_embeddings

        if self.head_mode == "byte_stream_local":
            # Byte-by-byte decoding inside each RGB triplet (backbone runs ONCE per 3 bytes!)
            byte_buf = bytearray([EOS_BYTE, EOS_BYTE, EOS_BYTE] if prepend_bos else [])
            byte_buf.extend(raw)
            if len(byte_buf) < 3:
                byte_buf = bytearray([EOS_BYTE, EOS_BYTE, EOS_BYTE]) + byte_buf
            gen_bytes = bytearray(raw)
            total_new_bytes = max_new_pixels * 3
            for _ in range(total_new_bytes):
                # Number of complete pixels available as backbone input:
                # We are predicting byte at index `cur = len(byte_buf)`.
                # Its owning pixel is `cur // 3`, which needs backbone state `h[:, cur//3 - 1]`
                # (i.e. pixels `0 .. cur//3 - 1`, total `n_full = cur // 3` complete pixels).
                cur = len(byte_buf)
                # Keep within context window (aligned to 3-byte pixel boundary!)
                max_bytes = (max_ctx - 1) * 3
                if cur > max_bytes:
                    drop_pix = (cur - max_bytes + 2) // 3
                    view = byte_buf[drop_pix * 3 :]
                else:
                    view = byte_buf
                n_full = len(view) // 3
                rem = len(view) % 3
                # Pad view to (n_full + 1) pixels so local_decoder produces logits for pixel `n_full`, channel `rem`!
                # Note: strictly causal — dummy bytes at positions >= len(view) NEVER influence logits at index `rem`!
                padded = bytes(view) + bytes([0] * (3 - rem))
                pv = torch.from_numpy(np.frombuffer(padded, dtype=np.uint8).copy().reshape(1, -1, 3)).to(device=device, dtype=torch.long)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    logits = self(pixel_values=pv).logits  # [1, n_full, 3, 256]
                    scores = logits[:, -1, rem, :]
                nxt_b = int(self._sample_from_scores(scores, temperature, top_k, top_p).item())
                if stop_on_eos and nxt_b == EOS_BYTE:
                    break
                byte_buf.append(nxt_b)
                if nxt_b != PAD_BYTE and nxt_b != EOS_BYTE:
                    gen_bytes.append(nxt_b)
            return bytes(gen_bytes).decode("utf-8", errors="replace")

        full_pixels_n = len(raw) // 3
        rem = list(raw[full_pixels_n * 3 :])

        prefix_list = []
        if prepend_bos:
            prefix_list.append([EOS_BYTE, EOS_BYTE, EOS_BYTE])
        for i in range(full_pixels_n):
            prefix_list.append([raw[3 * i], raw[3 * i + 1], raw[3 * i + 2]])
        if not prefix_list:
            prefix_list.append([EOS_BYTE, EOS_BYTE, EOS_BYTE])

        out = torch.tensor(prefix_list, dtype=torch.long, device=device).unsqueeze(0)  # [1, T, 3]
        gen_bytes = bytearray(raw)

        # Complete partial prompt pixel seamlessly if len(raw) % 3 != 0
        if rem and self.head_mode == "ar_local":
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                h, _, _ = self.forward_backbone(out[:, -max_ctx:])
                nxt = self.local_decoder.sample_pixel(
                    h[:, -1], temperature=temperature, top_k=top_k, top_p=top_p, forced_prefix=rem
                )
            out = torch.cat((out, nxt.unsqueeze(1)), dim=1)
            for b in nxt[0].tolist()[len(rem) :]:
                if b == EOS_BYTE and stop_on_eos:
                    return bytes(gen_bytes).decode("utf-8", errors="replace")
                if b != PAD_BYTE and b != EOS_BYTE:
                    gen_bytes.append(b)
            max_new_pixels = max(0, max_new_pixels - 1)
        elif rem:
            padded = rem + [0] * (3 - len(rem))
            out = torch.cat((out, torch.tensor([[padded]], dtype=torch.long, device=device)), dim=1)

        for _ in range(max_new_pixels):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                h, _, _ = self.forward_backbone(out[:, -max_ctx:])
                if self.head_mode == "ar_local":
                    nxt = self.local_decoder.sample_pixel(
                        h[:, -1], temperature=temperature, top_k=top_k, top_p=top_p
                    )
                else:
                    h_n = rms_norm(h[:, -1])
                    nxt_c = [
                        self._sample_from_scores(head(h_n), temperature, top_k, top_p)
                        for head in self.channel_heads
                    ]
                    nxt = torch.stack(nxt_c, dim=-1)
            out = torch.cat((out, nxt.unsqueeze(1)), dim=1)
            trip = nxt[0].tolist()
            if stop_on_eos and (trip == [EOS_BYTE, EOS_BYTE, EOS_BYTE] or EOS_BYTE in trip):
                for b in trip:
                    if b == EOS_BYTE:
                        break
                    if b != PAD_BYTE:
                        gen_bytes.append(b)
                break
            for b in trip:
                if b != PAD_BYTE and b != EOS_BYTE:
                    gen_bytes.append(b)
        return bytes(gen_bytes).decode("utf-8", errors="replace")


class PixelOriginalBaseline(nn.Module):
    """Faithful re-implementation of Summer110622/Pixel (`PixelForCausalLM`) using efficient causal SDPA
    (numerically identical math to `nn.MultiheadAttention` with causal mask, so GPU wall-clock comparison is fair!).
    Can toggle `within_triplet_ar=True` for the exact ablation proposed in paper/pixel.tex Section 4.
    """

    def __init__(
        self,
        hidden_size: int = 512,
        num_hidden_layers: int = 8,
        num_attention_heads: int = 8,
        intermediate_size: int = 2048,
        max_position_embeddings: int = 512,
        within_triplet_ar: bool = False,
        d_local: int = 256,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.max_position_embeddings = max_position_embeddings
        self.within_triplet_ar = within_triplet_ar
        self.input_projection = nn.Linear(3, hidden_size)
        self.position = nn.Embedding(max_position_embeddings, hidden_size)
        self.blocks = nn.ModuleList([
            _OriginalPixelBlock(hidden_size, num_attention_heads, intermediate_size)
            for _ in range(num_hidden_layers)
        ])
        self.norm = nn.LayerNorm(hidden_size, eps=1e-5)
        if within_triplet_ar:
            self.local_decoder = WithinTripletARDecoder(
                d_model=hidden_size, d_local=d_local, n_local_layers=2, n_local_heads=4, logit_softcap=0.0
            )
        else:
            self.channel_heads = nn.ModuleList([nn.Linear(hidden_size, 256) for _ in range(3)])
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, pixel_values: torch.Tensor, labels: Optional[torch.Tensor] = None, ignore_pad: bool = True):
        B, T, _ = pixel_values.shape
        x = self.input_projection(pixel_values.to(self.input_projection.weight.dtype) / 127.5 - 1.0)
        x = x + self.position(torch.arange(T, device=pixel_values.device))[None]
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        loss = None
        if self.within_triplet_ar:
            tgt = (labels if labels is not None else pixel_values)[:, 1:].long()
            logits = self.local_decoder(x[:, :-1], tgt)
            if labels is not None:
                loss = F.cross_entropy(
                    logits.reshape(-1, 256),
                    tgt.reshape(-1),
                    ignore_index=PAD_BYTE if ignore_pad else -100,
                )
        else:
            logits = torch.stack([head(x) for head in self.channel_heads], dim=2)
            if labels is not None:
                tgt = labels[:, 1:].long()
                loss = F.cross_entropy(
                    logits[:, :-1].reshape(-1, 256),
                    tgt.reshape(-1),
                    ignore_index=PAD_BYTE if ignore_pad else -100,
                )
        return CausalLMOutput(loss=loss, logits=logits)


class _OriginalPixelBlock(nn.Module):
    """Exact math of PixelBlock (Pre-LayerNorm + MHA + GELU MLP), using SDPA causal kernel."""

    def __init__(self, h: int, n_heads: int, inter: int):
        super().__init__()
        self.h = n_heads
        self.hd = h // n_heads
        self.n1 = nn.LayerNorm(h, eps=1e-5)
        self.qkv = nn.Linear(h, 3 * h)
        self.proj = nn.Linear(h, h)
        self.n2 = nn.LayerNorm(h, eps=1e-5)
        self.mlp = nn.Sequential(nn.Linear(h, inter), nn.GELU(), nn.Linear(inter, h))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(self.n1(x)).view(B, T, 3, self.h, self.hd)
        q, k, v = qkv.unbind(2)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
        x = x + self.proj(y.transpose(1, 2).contiguous().view(B, T, C))
        return x + self.mlp(self.n2(x))


class ModernTokenLM(nn.Module):
    """Matched 2026 SOTA Transformer backbone for Byte-level (V=256) and BPE (V=32768) comparisons."""

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int = 512,
        num_hidden_layers: int = 8,
        num_attention_heads: int = 8,
        num_key_value_heads: int = 4,
        intermediate_size: int = 2048,
        max_position_embeddings: int = 2048,
        mlp_type: str = "relu2",
        tie_embeddings: bool = True,
        logit_softcap: float = 30.0,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.logit_softcap = logit_softcap
        self.tok_emb = nn.Embedding(vocab_size, hidden_size)
        self.rope = RotaryCache(hidden_size // num_attention_heads, max_position_embeddings)
        self.blocks = nn.ModuleList([
            ModernBlock(hidden_size, num_attention_heads, num_key_value_heads, intermediate_size, mlp_type=mlp_type)
            for _ in range(num_hidden_layers)
        ])
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        if tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight
        self.apply(self._init_weights)
        for blk in self.blocks:
            nn.init.zeros_(blk.attn.wo.weight)
            nn.init.zeros_(blk.mlp.w_out.weight)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, input_ids: torch.Tensor, labels: Optional[torch.Tensor] = None, ignore_index: int = -100):
        B, T = input_ids.shape
        x = rms_norm(self.tok_emb(input_ids))
        x0 = x
        cos, sin = self.rope.get(T, x.device, x.dtype)
        v0 = None
        for blk in self.blocks:
            x, v0 = blk(x, x0, cos, sin, v0)
        logits = self.lm_head(rms_norm(x))
        if self.logit_softcap > 0:
            logits = self.logit_softcap * torch.tanh(logits / self.logit_softcap)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, self.vocab_size), labels[:, 1:].reshape(-1), ignore_index=ignore_index)
        return CausalLMOutput(loss=loss, logits=logits)


def build_muon_adamw_optimizers(
    model: nn.Module,
    muon_lr: float = 0.003,
    adamw_lr: float = 0.0015,
    emb_lr: float = 0.005,
    weight_decay: float = 0.05,
    adjust_lr_fn: str = "match_rms_adamw",
) -> tuple[Optional[torch.optim.Optimizer], torch.optim.Optimizer]:
    """Partition parameters cleanly into:
      - Muon: all 2D hidden Transformer block weight matrices (excluding embeddings, lm_head, 3-ch input proj)
      - AdamW: embeddings (higher LR, zero WD), lm_head / channel_heads / conv / 1D norms & scalars
    """
    muon_params = []
    adam_emb_params = []
    adam_other_params = []
    seen = set()

    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        is_emb = any(k in name for k in ("emb", "tables", "position", "channel_pos", "pos_in_chunk"))
        is_head_or_io = any(
            k in name
            for k in (
                "lm_head", "out_head", "channel_heads", "input_projection", "channel_bias",
                "to_backbone", "from_backbone", "ple_proj", "router",
            )
        )
        if p.ndim == 2 and not is_emb and not is_head_or_io and min(p.shape) >= 16:
            muon_params.append(p)
        elif is_emb:
            adam_emb_params.append(p)
        else:
            adam_other_params.append(p)

    opt_muon = None
    if muon_params:
        opt_muon = torch.optim.Muon(
            muon_params,
            lr=muon_lr,
            weight_decay=weight_decay,
            momentum=0.95,
            nesterov=True,
            ns_steps=5,
            adjust_lr_fn=adjust_lr_fn,
        )
    adam_groups = []
    if adam_emb_params:
        adam_groups.append({"params": adam_emb_params, "lr": emb_lr, "weight_decay": 0.0})
    if adam_other_params:
        adam_groups.append({"params": adam_other_params, "lr": adamw_lr, "weight_decay": 0.01})
    opt_adamw = torch.optim.AdamW(adam_groups, betas=(0.9, 0.95), eps=1e-8, fused=torch.cuda.is_available())
    return opt_muon, opt_adamw


def count_params(model: nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    engram = sum(p.numel() for n, p in model.named_parameters() if "engram.tables" in n)
    emb = sum(p.numel() for n, p in model.named_parameters() if any(k in n for k in ("emb", "tables", "position")))
    return {"total": total, "non_emb": total - emb, "engram_tables": engram, "active_dense": total - engram}
