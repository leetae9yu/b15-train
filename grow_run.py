import argparse, os, time
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from common import CONFIGS, ROOT, SEQ, batch_at, log_jsonl, tokens
from grow import grow
from train import build, cap_memory, evaluate, load_weights, set_weights


def mlp_inputs(model, x):
    h = model.model.embed_tokens(x)
    outs = []
    for layer in model.model.layers:
        h = h + layer.self_attn(layer.input_layernorm(h), "causal", None)
        m_in = layer.post_attention_layernorm(h)
        outs.append(m_in)
        h = h + layer.mlp(m_in)
    return outs


def calibration(model, batches):
    per_layer = [[] for _ in model.model.layers]
    for x in batches:
        for i, m_in in enumerate(mlp_inputs(model, mx.array(x))):
            per_layer[i].append(np.array(m_in.astype(mx.float32)).reshape(-1, m_in.shape[-1]))
    return [np.concatenate(v) for v in per_layer]


def taylor_scores(model, batches):
    def loss_fn(m, x, y):
        return nn.losses.cross_entropy(m(x).astype(mx.float32), y, reduction="mean")

    vg = nn.value_and_grad(model, loss_fn)
    acc = None
    for x, y in batches:
        _, g = vg(model, mx.array(x), mx.array(y))
        layers = []
        for lw, lg in zip(model.model.layers, g["model"]["layers"]):
            s = 0
            for n in ("gate_proj", "up_proj"):
                s = s + mx.abs(getattr(lw.mlp, n).weight * lg["mlp"][n]["weight"]).sum(axis=1)
            s = s + mx.abs(lw.mlp.down_proj.weight * lg["mlp"]["down_proj"]["weight"]).sum(axis=0)
            layers.append(np.array(s.astype(mx.float32)))
        acc = layers if acc is None else [a + b for a, b in zip(acc, layers)]
    assert acc is not None
    return [a + 1e-12 for a in acc]


class FlatWeights(dict[str, mx.array]):
    def __init__(self, model):
        super().__init__(tree_flatten(model.parameters()))

    def __getitem__(self, k):
        return np.array(super().__getitem__(k).astype(mx.float32))


def to_bf16(a):
    t = mx.array(a).astype(mx.bfloat16)
    mx.eval(t)
    return t


def run(small, cs, cb, method, data_batches, val_fn, seed, eps):
    calib = scores = None
    t0 = time.time()
    if method == "interp":
        calib = calibration(small, [x for x, _ in data_batches])
    if method == "split":
        scores = taylor_scores(small, data_batches)
    grown_w, info = grow(FlatWeights(small), CONFIGS[cs], CONFIGS[cb], method, seed=seed, eps=eps, calib=calib, scores=scores, emit=to_bf16)
    big = build(cb)
    set_weights(big, grown_w)
    return big, grown_w, info, time.time() - t0, val_fn(small), val_fn(big)


def self_test(eps):
    mx.random.seed(0)
    rng = np.random.default_rng(0)
    rand = lambda: (rng.integers(0, 50257, (4, SEQ)), rng.integers(0, 50257, (4, SEQ)))
    probe = mx.array(rng.integers(0, 50257, (2, 256)))
    for cs, cb in (("pilot_s", "pilot_b"), ("ffn_s", "ffn_b")):
        small = build(cs)
        mx.eval(small.parameters())
        ref = small(probe).astype(mx.float32)
        for method in ("clone", "interp", "split"):
            big, _, info, _, _, _ = run(small, cs, cb, method, [rand() for _ in range(2)], lambda m: 0.0, 0, eps)
            out = big(probe).astype(mx.float32)
            err = mx.abs(out - ref).max().item()
            lsm = lambda z: z - mx.logsumexp(z, axis=-1, keepdims=True)
            kl = (mx.softmax(ref, -1) * (lsm(ref) - lsm(out))).sum(-1).mean().item()
            print(f"SELFTEST eps={eps} {cs}->{cb} {method} max_logit_err={err:.2e} kl={kl:.2e} info={info.get(0, '')}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--small-cfg")
    p.add_argument("--big-cfg")
    p.add_argument("--small-weights")
    p.add_argument("--method", choices=["clone", "interp", "split"])
    p.add_argument("--tag")
    p.add_argument("--calib-start", type=int, default=0)
    p.add_argument("--calib-batches", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eps", type=float, default=1e-2, help="zero-sum noise across copies, relative to each weight's std; breaks copy symmetry")
    a = p.parse_args()
    cap_memory()
    if a.self_test:
        return self_test(a.eps)
    train, val = tokens("train"), tokens("val")
    small = build(a.small_cfg)
    set_weights(small, load_weights(a.small_weights))
    batches = [batch_at(train, a.calib_start + i * 8 * (SEQ + 1), 8) for i in range(a.calib_batches)]
    _, grown_w, info, secs, v_small, v_big = run(small, a.small_cfg, a.big_cfg, a.method, batches,
                                                  lambda m: evaluate(m, val, 2_000_000), a.seed, a.eps)
    out = os.path.join(ROOT, "ckpt", a.tag, "grown.safetensors")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    mx.save_safetensors(out, grown_w)
    log_jsonl(os.path.join(ROOT, "results", "grow.jsonl"),
              dict(tag=a.tag, method=a.method, small_val=v_small, grown_val=v_big, grow_seconds=secs,
                   info={str(k): v for k, v in info.items()}))
    print(f"GROW {a.tag} small_val={v_small:.4f} grown_val={v_big:.4f} secs={secs:.0f}", flush=True)


if __name__ == "__main__":
    main()
