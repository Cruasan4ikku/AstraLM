import torch
import torch.nn.functional as F

print("has sdpa func:", hasattr(F, "scaled_dot_product_attention"))
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    prop = torch.cuda.get_device_properties(0)
    print("device name:", prop.name)
    print("SM major:", getattr(prop, "major", None), "minor:", getattr(prop, "minor", None))

try:
    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    q = torch.randn(1, 1, 1, 64, device=dev)
    k = q.clone(); v = q.clone()
    _ = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    print("sdpa test: OK")
except Exception as e:
    print("sdpa test failed:", repr(e))