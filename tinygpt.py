import torch
import torch.nn as nn
import torch.nn.functional as F
import math


MOE_DEFAULTS = dict(moe=False, num_experts=4, moe_top_k=2, moe_aux_loss_weight=0.01)


class LayerNorm(nn.Module):
    def __init__(self, d_model, eps=1e-5):
        super().__init__()
        self.d_model = d_model
        self.eps = eps

        # Learnable parameters: γ (scale) and β (bias)
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.beta = nn.Parameter(torch.zeros(d_model))

    def forward(self, x):
        """
        x: (batch_size, context_length, d_model)
        """
        return F.layer_norm(x, (self.d_model,), self.gamma, self.beta, self.eps)


class SelfAttention(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.d_model = d_model

        # Learnable projection matrices
        self.W_q = nn.Parameter(
            torch.randn(d_model, d_model) * (1 / math.sqrt(d_model))
        )
        self.W_k = nn.Parameter(
            torch.randn(d_model, d_model) * (1 / math.sqrt(d_model))
        )
        self.W_v = nn.Parameter(
            torch.randn(d_model, d_model) * (1 / math.sqrt(d_model))
        )

    def forward(self, x):
        """
        x: (B, C, d_model)
        """
        B, C, d = x.shape

        Q = x @ self.W_q
        K = x @ self.W_k
        V = x @ self.W_v

        # scaled dot-product attention
        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(d)

        # causal mask: prevent looking ahead
        mask = torch.tril(torch.ones(C, C, device=x.device))
        scores = scores.masked_fill(mask == 0, float("-inf"))

        attn_weights = F.softmax(scores, dim=-1)
        attn_out = attn_weights @ V  # (B, C, d_model)

        return attn_out


class QKRMSNorm(nn.Module):
    """Normalize each head over its features, sharing learned scales across heads."""
    def __init__(self, d_head, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_head))
        self.eps = eps

    def forward(self, x):
        # Accumulate statistics in FP32, then preserve the attention kernel dtype.
        value = x.float()
        value = value * torch.rsqrt(value.square().mean(dim=-1, keepdim=True) + self.eps)
        return (value * self.weight.float()).to(x.dtype)


class LayerKVCache:
    """Inference buffers for one attention layer in a single generation."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.keys = self.values = None

    def write(self, keys, values, position):
        if self.keys is None:
            batch, heads, _, width = keys.shape
            shape = (batch, heads, self.capacity, width)
            self.keys = keys.new_empty(shape)
            self.values = values.new_empty(shape)
        end = position + keys.size(2)
        self.keys[:, :, position:end].copy_(keys)
        self.values[:, :, position:end].copy_(values)
        return self.keys[:, :, :end], self.values[:, :, :end]


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model, num_heads, qk_norm=False):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads

        # Combined projection for Q, K, V (for efficiency)
        self.W_qkv = nn.Linear(d_model, 3 * d_model)
        # Output projection after concatenating all heads
        self.W_o = nn.Linear(d_model, d_model)
        self.q_norm = QKRMSNorm(self.d_head) if qk_norm else nn.Identity()
        self.k_norm = QKRMSNorm(self.d_head) if qk_norm else nn.Identity()

    def forward(self, x, kv_cache=None, position=0):
        B, C, D = x.shape  # (batch, context_len, d_model)

        # Project once, then split into Q, K, V
        qkv = self.W_qkv(x)  # (B, C, 3*d_model)
        qkv = qkv.reshape(B, C, 3, self.num_heads, self.d_head).permute(2, 0, 3, 1, 4)
        Q, K, V = qkv[0], qkv[1], qkv[2]  # each (B, num_heads, C, d_head)
        Q, K = self.q_norm(Q), self.k_norm(K)

        if kv_cache is not None:
            K, V = kv_cache.write(K, V, position)
        # Prefill uses a causal mask. A single appended query sees all stored keys.
        attn_out = F.scaled_dot_product_attention(Q, K, V, is_causal=position == 0)

        # Recombine heads
        attn_out = attn_out.transpose(1, 2).contiguous().reshape(B, C, D)

        # Final linear projection
        return self.W_o(attn_out)


class FeedForward(nn.Module):
    def __init__(self, d_model, expansion=4):
        super().__init__()
        hidden = expansion * d_model
        self.fc1 = nn.Linear(d_model, hidden)
        self.fc2 = nn.Linear(hidden, d_model)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class MixtureOfExperts(nn.Module):
    """Dropless top-k routing; each expert receives only its assigned tokens."""
    def __init__(self, d_model, num_experts, top_k):
        super().__init__()
        self.top_k = top_k
        self.router = nn.Linear(d_model, num_experts, bias=False)
        self.experts = nn.ModuleList([FeedForward(d_model) for _ in range(num_experts)])

    @torch.compiler.disable
    def forward(self, x):
        flat = x.reshape(-1, x.shape[-1])
        with torch.autocast(device_type=x.device.type, enabled=False):
            probabilities = F.softmax(self.router(flat.float()), dim=-1)
        weights, indices = probabilities.topk(self.top_k, dim=-1)
        # Retain the gate probability for top-1 so task loss trains the router.
        if self.top_k > 1:
            weights = weights / weights.sum(dim=-1, keepdim=True)
        output = torch.zeros_like(flat)
        for index, expert in enumerate(self.experts):
            tokens, slots = torch.where(indices == index)
            if tokens.numel():
                values = expert(flat[tokens])
                values = values * weights[tokens, slots, None].to(values.dtype)
                output = output.index_add(0, tokens, values.to(output.dtype))
        fractions = F.one_hot(indices, len(self.experts)).float().mean(dim=(0, 1))
        balance = len(self.experts) * (fractions * probabilities.mean(dim=0)).sum()
        return output.reshape_as(x), balance


class TransformerBlock(nn.Module):
    def __init__(self, d_model, d_heads, qk_norm=False, moe=False, num_experts=4, moe_top_k=2):
        super().__init__()
        self.ln1 = LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, d_heads, qk_norm=qk_norm)
        self.ln2 = LayerNorm(d_model)
        self.mlp = MixtureOfExperts(d_model, num_experts, moe_top_k) if moe else FeedForward(d_model)

    def forward(self, x, return_aux=False, kv_cache=None, position=0):
        x = x + self.attn(self.ln1(x), kv_cache=kv_cache, position=position)
        if isinstance(self.mlp, MixtureOfExperts):
            residual, aux = self.mlp(self.ln2(x))
        else:
            residual, aux = self.mlp(self.ln2(x)), x.new_zeros(())
        x = x + residual
        return (x, aux) if return_aux else x


class TinyGPT(nn.Module):
    def __init__(
        self, vocab_size=1920, context_length=256, d_model=512, n_heads=8, num_layers=6,
        qk_norm=False, moe=False, num_experts=4, moe_top_k=2, moe_aux_loss_weight=0.01
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.d_model = d_model
        self.num_layers = num_layers
        self.n_heads = n_heads
        self.qk_norm = qk_norm
        if num_experts < 1 or not 1 <= moe_top_k <= num_experts:
            raise ValueError("MoE requires 1 <= moe_top_k <= num_experts")
        if not math.isfinite(moe_aux_loss_weight) or moe_aux_loss_weight < 0:
            raise ValueError("MoE auxiliary loss weight must be finite and nonnegative")
        self.moe = moe
        self.num_experts = num_experts
        self.moe_top_k = moe_top_k
        self.moe_aux_loss_weight = moe_aux_loss_weight

        # Embeddings
        self.E = nn.Parameter(torch.randn(vocab_size, d_model) * 0.02)
        self.pos_E = nn.Parameter(torch.randn(context_length, d_model) * 0.02)

        # Stack of transformer layers
        self.layers = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, qk_norm=qk_norm, moe=moe,
                              num_experts=num_experts, moe_top_k=moe_top_k) for _ in range(num_layers)]
        )

        # Each block contributes two residual branches. Scale their output
        # projections at initialization to limit growth across deep stacks.
        if num_layers:
            residual_scale = 1 / math.sqrt(2 * num_layers)
            with torch.no_grad():
                for layer in self.layers:
                    mlps = layer.mlp.experts if moe else [layer.mlp]
                    for projection in [layer.attn.W_o] + [mlp.fc2 for mlp in mlps]:
                        projection.weight.mul_(residual_scale)
                        if projection.bias is not None:
                            projection.bias.zero_()

        # Final normalization
        self.final_ln = LayerNorm(d_model)

    def compile_qk_norms(self):
        """Compile normalization calls in place without changing state_dict keys."""
        if not self.qk_norm:
            raise ValueError("Compiled QK normalization requires a QK-normalized model")
        for layer in self.layers:
            layer.attn.q_norm.compile(fullgraph=True)
            layer.attn.k_norm.compile(fullgraph=True)

    def forward(self, token_ids, return_aux=False, *, kv_cache=None, position=0, last_token_only=False):
        B, C = token_ids.shape
        if position and (kv_cache is None or C != 1):
            raise ValueError("A nonzero position requires a KV cache and one new token")

        # Input embedding
        tok_emb = F.embedding(token_ids, self.E)
        pos_emb = self.pos_E[position:position + C]
        x = tok_emb + pos_emb

        # Pass through N transformer layers
        aux = x.new_zeros(())
        for index, layer in enumerate(self.layers):
            cache = kv_cache[index] if kv_cache is not None else None
            if return_aux:
                x, layer_aux = layer(x, return_aux=True, kv_cache=cache, position=position)
                aux = aux + layer_aux
            else:
                x = layer(x, kv_cache=cache, position=position)

        # Final normalization
        x = self.final_ln(x[:, -1:] if last_token_only else x)

        # Weight-tied projection to logits
        logits = x @ self.E.T
        return (logits, aux / max(1, self.num_layers)) if return_aux else logits


@torch.no_grad()
def generate_token_ids(model, prompt_ids, max_new_tokens, device, temperature, top_k, *, use_kv_cache=True,
                       on_sample=None):
    """Yield token IDs, keeping the attention cache local to this generation."""
    limit = model.context_length
    window = torch.tensor([prompt_ids[-limit:]], dtype=torch.long, device=device)
    inputs = window
    position = 0
    cache = None
    if use_kv_cache and isinstance(model, TinyGPT) and window.size(1) < limit and max_new_tokens > 1:
        capacity = min(limit, window.size(1) + max_new_tokens - 1)
        cache = [LayerKVCache(capacity) for _ in model.layers]

    for _ in range(max_new_tokens):
        if isinstance(model, TinyGPT):
            logits = model(inputs, kv_cache=cache, position=position, last_token_only=True)[:, -1]
        else:
            logits = model(inputs)[:, -1]
        if temperature == 0:
            token = logits.argmax(dim=-1, keepdim=True)
        else:
            logits = logits / temperature
            if top_k:
                cutoff = logits.topk(min(top_k, logits.size(-1))).values[:, -1:]
                logits = logits.masked_fill(logits < cutoff, float("-inf"))
            token = torch.multinomial(logits.softmax(dim=-1), num_samples=1)
        if on_sample is not None:
            # Expose the actual sampling logits before advancing the KV cache.
            on_sample(logits, token)
        yield token.item()

        if window.size(1) == limit:
            # Sliding changes the absolute position embedding of every retained token.
            cache = None
            window = window[:, 1:]
        window = torch.cat((window, token), dim=1)
        if cache is None:
            inputs, position = window, 0
        else:
            inputs, position = token, window.size(1) - 1
