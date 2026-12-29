import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict

MAX_CACHE_LEN = 8192


@dataclass
class KVCache:
    k: torch.Tensor
    v: torch.Tensor
    length: int


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, seq_len, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0, 'd_model must be divisible by n_heads'
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        assert (self.head_dim % 2) == 0, 'head_dim must be even for RoPE'
        self.scale = self.head_dim ** -0.5
        self.seq_len = seq_len

        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)

        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

        self.dropout = nn.Dropout(dropout)

        self.use_sdpa = hasattr(F, 'scaled_dot_product_attention')
        if self.use_sdpa:
            try:
                q = torch.randn(1, 1, 1, self.head_dim)
                _ = F.scaled_dot_product_attention(q, q, q, is_causal=True)
            except (RuntimeError, NotImplementedError):
                self.use_sdpa = False
        if self.use_sdpa and torch.cuda.is_available():
            prop = torch.cuda.get_device_properties(0)
            compiled_arch = f"sm_{prop.major}{prop.minor}"
            if compiled_arch not in torch.cuda.get_arch_list():
                self.use_sdpa = False
        inv_freq = 1.0 / (10000 ** (torch.arange(0, self.head_dim, 2).float() / (self.head_dim)))
        t = torch.arange(seq_len, dtype=torch.float)
        freqs = torch.einsum('i,j->ij', t, inv_freq)
        sin = torch.sin(freqs)
        cos = torch.cos(freqs)
        sin = torch.repeat_interleave(sin, 2, dim=-1)
        cos = torch.repeat_interleave(cos, 2, dim=-1)
        self.register_buffer('sin', sin, persistent=False)
        self.register_buffer('cos', cos, persistent=False)
        self._rope_cache = OrderedDict()

    def _rotate_half(self, x):
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)

    def _grow_rope(self, required_len: int):
        cur = self.sin.shape[0]
        if required_len <= cur:
            return
        new_len = max(required_len, cur * 2)
        inv_freq = 1.0 / (10000 ** (torch.arange(0, self.head_dim, 2).float() / (self.head_dim)))
        t = torch.arange(new_len, dtype=torch.float)
        freqs = torch.einsum('i,j->ij', t, inv_freq)
        sin = torch.sin(freqs)
        cos = torch.cos(freqs)
        sin = torch.repeat_interleave(sin, 2, dim=-1)
        cos = torch.repeat_interleave(cos, 2, dim=-1)
        try:
            device = self.sin.device
            dtype = self.sin.dtype
            self._buffers['sin'] = sin.to(device=device, dtype=dtype)
            self._buffers['cos'] = cos.to(device=device, dtype=dtype)
        except Exception:
            self.sin = sin
            self.cos = cos
        try:
            self._rope_cache.clear()
        except Exception:
            self._rope_cache = OrderedDict()

    def _apply_rope(self, x, seq_len, offset=0):
        required = offset + seq_len + 1
        if self.sin.shape[0] < required:
            self._grow_rope(required)

        key = (x.device, x.dtype)
        cache = getattr(self, '_rope_cache', None)
        if cache is None:
            cache = OrderedDict()
            self._rope_cache = cache
        if key not in cache:
            cache[key] = (self.sin.to(device=x.device, dtype=x.dtype), self.cos.to(device=x.device, dtype=x.dtype))
        else:
            cache.move_to_end(key)
        if len(cache) > 8:
            cache.popitem(last=False)
        sin, cos = cache[key]
        sin = sin[offset:offset + seq_len]
        cos = cos[offset:offset + seq_len]
        sin = sin.unsqueeze(0).unsqueeze(0)
        cos = cos.unsqueeze(0).unsqueeze(0)
        return x * cos + self._rotate_half(x) * sin

    def forward(self, x, attn_mask=None, key_padding_mask=None, past_cache=None, use_cache=False, past_pos=0):
        B, T, C = x.shape
        x_ln = self.ln1(x)

        qkv = self.qkv_proj(x_ln)
        qkv = qkv.view(B, T, self.n_heads, 3, self.head_dim).permute(0, 2, 1, 3, 4)
        q, k_new, v_new = qkv.unbind(dim=3)

        cache_out = None
        if use_cache:
            q = self._apply_rope(q, T, offset=past_pos)
            k_new = self._apply_rope(k_new, T, offset=past_pos)

            if past_cache is None:
                init_cap = max(16, T * 2)
                k_buf = torch.empty((B, self.n_heads, init_cap, self.head_dim), device=k_new.device, dtype=k_new.dtype)
                v_buf = torch.empty((B, self.n_heads, init_cap, self.head_dim), device=v_new.device, dtype=v_new.dtype)
                cur_len = 0
            else:
                if isinstance(past_cache, KVCache):
                    k_buf, v_buf, cur_len = past_cache.k, past_cache.v, past_cache.length
                elif isinstance(past_cache, tuple) and len(past_cache) == 3:
                    k_buf, v_buf, cur_len = past_cache
                else:
                    cur_len = past_cache[0].size(2)
                    init_cap = max(16, cur_len + T) * 2
                    k_buf = torch.empty((B, self.n_heads, init_cap, self.head_dim), device=past_cache[0].device, dtype=past_cache[0].dtype)
                    v_buf = torch.empty((B, self.n_heads, init_cap, self.head_dim), device=past_cache[1].device, dtype=past_cache[1].dtype)
                    k_buf[:, :, :cur_len, :] = past_cache[0]
                    v_buf[:, :, :cur_len, :] = past_cache[1]

            cap = k_buf.size(2)
            if cur_len + T > cap:
                new_cap = max(cap * 2, cur_len + T)
                k_new_buf = torch.empty((B, self.n_heads, new_cap, self.head_dim), device=k_buf.device, dtype=k_buf.dtype)
                v_new_buf = torch.empty((B, self.n_heads, new_cap, self.head_dim), device=v_buf.device, dtype=v_buf.dtype)
                k_new_buf[:, :, :cur_len, :] = k_buf[:, :, :cur_len, :]
                v_new_buf[:, :, :cur_len, :] = v_buf[:, :, :cur_len, :]
                k_buf = k_new_buf
                v_buf = v_new_buf

            k_buf[:, :, cur_len:cur_len + T, :] = k_new
            v_buf[:, :, cur_len:cur_len + T, :] = v_new
            cur_len = cur_len + T

            if cur_len > MAX_CACHE_LEN:
                raise RuntimeError(f"KV cache exceeded maximum supported length ({MAX_CACHE_LEN})")
            k = k_buf[:, :, :cur_len, :]
            v = v_buf[:, :, :cur_len, :]
            cache_out = KVCache(k=k_buf, v=v_buf, length=cur_len)
        else:
            q = self._apply_rope(q, T, offset=0)
            k = self._apply_rope(k_new, T, offset=0)
            v = v_new

        if key_padding_mask is not None and key_padding_mask.dtype != torch.bool:
            key_padding_mask = key_padding_mask.bool()

        use_sdpa_now = self.use_sdpa and not (use_cache and past_cache is not None)
        if use_sdpa_now:
            if key_padding_mask is None:
                attn_mask_sdpa = None
            else:
                attn_mask_sdpa = (~key_padding_mask)[:, None, None, :]
            attn_out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask_sdpa,
                dropout_p=(self.dropout.p if self.training else 0.0),
                is_causal=True,
            )
        else:
            attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            mask_value = torch.finfo(attn_scores.dtype).min
            total_len = k.size(2)
            q_pos = total_len - T
            key_pos = torch.arange(total_len, device=attn_scores.device).unsqueeze(0)
            query_pos = torch.arange(q_pos, q_pos + T, device=attn_scores.device).unsqueeze(1)
            causal_mask_small = key_pos > query_pos
            attn_scores = attn_scores.masked_fill(causal_mask_small.unsqueeze(0).unsqueeze(0), mask_value)
            if key_padding_mask is not None:
                kpm = key_padding_mask[:, None, None, :]
                attn_scores = attn_scores.masked_fill(kpm, mask_value)
            if attn_mask is not None:
                attn_scores = attn_scores + attn_mask
            attn_probs = torch.softmax(attn_scores, dim=-1)
            attn_probs = self.dropout(attn_probs)
            attn_out = torch.matmul(attn_probs, v)
        

        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, C)
        attn_out = self.out_proj(attn_out)
        attn_out = self.dropout(attn_out)
        x = x + attn_out

        ff_out = self.ff(self.ln2(x))
        x = x + ff_out

        if use_cache:
            return x, cache_out
        return x, None


class TransformerLM(nn.Module):
    def __init__(self, vocab_size, d_model=256, n_layers=6, n_heads=4, d_ff=1024, seq_len=192):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.seq_len = seq_len
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([TransformerBlock(d_model, n_heads, d_ff, seq_len) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self._init_weights()
        self.head.weight = self.tok_emb.weight

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                if hasattr(m, 'weight') and m.weight is not None:
                    nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if hasattr(m, 'bias') and m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=False, return_past=False, position_offset=0):
        b, t = input_ids.shape
        
        if not use_cache:
            assert t <= self.seq_len, 'input sequence length exceeds configured seq_len; enable cache for longer generation'
        x = self.tok_emb(input_ids)

        key_padding_mask = None
        if attention_mask is not None:
            key_padding_mask = attention_mask == 0

        new_past = []
        for i, layer in enumerate(self.layers):
            pk = None
            if past_key_values is not None:
                pk = past_key_values[i]
            x, kv = layer(x, attn_mask=None, key_padding_mask=key_padding_mask, past_cache=pk, use_cache=use_cache, past_pos=position_offset)
            new_past.append(kv)

        x = self.ln_f(x)
        logits = self.head(x)
        if return_past:
            return logits, new_past
        return logits

    def generate(self, input_ids, max_new_tokens=64, temperature=0.8, top_k=50, top_p=0.0,
                 greedy=False, repetition_penalty=1.2, stop_sequences=None):
        device = next(self.parameters()).device
        ids = input_ids.clone()
        if ids.shape[1] > self.seq_len:
            ids = ids[:, -self.seq_len:]
        B = ids.size(0)
        V = self.vocab_size
        stop_sequences = [list(sequence) for sequence in (stop_sequences or [])]
        if any(not sequence for sequence in stop_sequences):
            raise ValueError('stop sequences must not be empty')
        if stop_sequences and B != 1:
            raise ValueError('stop sequences currently require a batch size of 1')
        stop_sequences = [
            torch.tensor(sequence, dtype=ids.dtype, device=device)
            for sequence in stop_sequences
        ]
        seen_counts = torch.zeros((B, V), dtype=torch.int64, device=device)
        ids_clamped = ids.clamp(0, V - 1)
        seen_counts.scatter_add_(1, ids_clamped, torch.ones_like(ids_clamped, dtype=torch.int64))

        with torch.inference_mode():
            logits, past_key_values = self.forward(ids, use_cache=True, return_past=True, position_offset=0)
            cur_pos = ids.shape[1]

            for _ in range(max_new_tokens):
                next_logits = logits[:, -1, :]
                prev_mask = (seen_counts > 0) if (repetition_penalty is not None and repetition_penalty > 1.0) else None

                if greedy:
                    if prev_mask is not None:
                        penalized = torch.where(next_logits < 0, next_logits * repetition_penalty, next_logits / repetition_penalty)
                        next_logits = torch.where(prev_mask, penalized, next_logits)
                    next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
                else:
                    next_logits = next_logits / max(temperature, 1e-5)
                    if top_k > 0:
                        v, _ = torch.topk(next_logits, top_k)
                        minv = v[:, -1].unsqueeze(1)
                        next_logits = torch.where(next_logits < minv, torch.full_like(next_logits, -1e10), next_logits)
                    if top_p and 0.0 < top_p < 1.0:
                        probs_tmp = torch.softmax(next_logits, dim=-1)
                        sorted_probs, sorted_idx = torch.sort(probs_tmp, descending=True)
                        cum_probs = torch.cumsum(sorted_probs, dim=-1)
                        mask = cum_probs > top_p
                        mask[:, 0] = False
                        to_mask = torch.zeros_like(next_logits, dtype=torch.bool)
                        to_mask.scatter_(1, sorted_idx, mask)
                        next_logits = torch.where(to_mask, torch.full_like(next_logits, -1e10), next_logits)
                    if prev_mask is not None:
                        penalized = torch.where(next_logits < 0, next_logits * repetition_penalty, next_logits / repetition_penalty)
                        next_logits = torch.where(prev_mask, penalized, next_logits)
                    probs = torch.softmax(next_logits, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)

                ids = torch.cat([ids, next_token], dim=1)
                next_token_clamped = next_token.clamp(0, V - 1)
                seen_counts.scatter_add_(1, next_token_clamped, torch.ones_like(next_token_clamped, dtype=torch.int64))

                if any(
                    ids.size(1) >= stop_sequence.numel()
                    and torch.equal(ids[0, -stop_sequence.numel():], stop_sequence)
                    for stop_sequence in stop_sequences
                ):
                    break

                logits, past_key_values = self.forward(next_token, past_key_values=past_key_values, use_cache=True, return_past=True, position_offset=cur_pos)
                cur_pos += 1

        return ids
