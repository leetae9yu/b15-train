import sys
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from train import build, cap_memory, lm_loss

cap_memory()
mx.random.seed(0)
model = build("ffn_s")
x = mx.random.randint(0, 50257, (2, 1024))
y = mx.random.randint(0, 50257, (2, 1024))
l1, g1 = nn.value_and_grad(model, lambda m, x, y: lm_loss(m, x, y, 0))(model, x, y)
l2, g2 = nn.value_and_grad(model, lambda m, x, y: lm_loss(m, x, y, 256))(model, x, y)
f1, f2 = dict(tree_flatten(g1)), dict(tree_flatten(g2))
worst = max(mx.abs(f1[k] - f2[k]).max().item() / (mx.abs(f1[k]).max().item() + 1e-12) for k in f1)
head_g = mx.abs(f2["lm_head.weight"]).sum().item()
ok = abs(l1.item() - l2.item()) < 1e-4 and worst < 1e-3 and head_g > 0
print(f"CHUNKCHECK loss_full={l1.item():.6f} loss_chunk={l2.item():.6f} worst_rel_grad_diff={worst:.2e} lm_head_grad_sum={head_g:.3e} {'PASS' if ok else 'FAIL'}", flush=True)
sys.exit(0 if ok else 1)
