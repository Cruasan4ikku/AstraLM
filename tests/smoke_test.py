import torch
from llm.core.model import TransformerLM

m = TransformerLM(vocab_size=1000, d_model=64, n_layers=2, n_heads=4, d_ff=256, seq_len=32)
m.eval()

inp = torch.randint(0, 1000, (2, 16))
out = m(inp)
print('forward out shape:', out.shape)

g = m.generate(inp, max_new_tokens=3)
print('generate out shape:', g.shape)
