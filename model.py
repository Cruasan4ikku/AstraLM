import math
import torch
import torch.nn as nn

class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ln1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )
        self.ln2 = nn.LayerNorm(d_model)

    def forward(self, x, attn_mask=None):
        res = x
        attn_out, _ = self.attn(x, x, x, attn_mask=attn_mask)
        x = self.ln1(attn_out + res)
        res = x
        x = self.ff(x)
        x = self.ln2(x + res)
        return x

class TransformerLM(nn.Module):
    def __init__(self, vocab_size, d_model=256, n_layers=6, n_heads=4, d_ff=1024, seq_len=192):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.seq_len = seq_len

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, input_ids):
        b, t = input_ids.shape
        assert t <= self.seq_len
        pos = torch.arange(t, device=input_ids.device).unsqueeze(0)
        x = self.tok_emb(input_ids) + self.pos_emb(pos)

        attn_mask = torch.triu(torch.ones((t, t), device=input_ids.device), diagonal=1).bool()
        for layer in self.layers:
            x = layer(x, attn_mask=attn_mask)
        x = self.ln_f(x)
        logits = self.head(x)
        return logits

    def generate(self, input_ids, max_new_tokens=64, temperature=0.8, top_k=50, greedy=False, repetition_penalty=1.2):
        device = next(self.parameters()).device
        ids = input_ids.clone()
        for _ in range(max_new_tokens):
            logits = self(ids)
            next_logits = logits[:, -1, :]
            if greedy:
                if repetition_penalty is not None and repetition_penalty > 1.0:
                    for i in range(ids.size(0)):
                        prev = ids[i].tolist()
                        if len(prev) == 0:
                            continue
                        mask = torch.zeros(next_logits.size(1), device=device)
                        mask[prev] = repetition_penalty
                        next_logits[i] = next_logits[i] - mask
                next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                next_logits = next_logits / max(temperature, 1e-5)
                if top_k > 0:
                    v, _ = torch.topk(next_logits, top_k)
                    minv = v[:, -1].unsqueeze(1)
                    next_logits = torch.where(next_logits < minv, torch.full_like(next_logits, -1e10), next_logits)
                if repetition_penalty is not None and repetition_penalty > 1.0:
                    for i in range(ids.size(0)):
                        prev = ids[i].tolist()
                        if len(prev) == 0:
                            continue
                        mask = torch.zeros(next_logits.size(1), device=device)
                        mask[prev] = repetition_penalty
                        next_logits[i] = next_logits[i] - mask
                probs = torch.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            ids = torch.cat([ids, next_token], dim=1)
            if ids.shape[1] > self.seq_len:
                ids = ids[:, -self.seq_len:]
        return ids
