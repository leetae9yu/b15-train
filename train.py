import argparse, json, math, os, sys, time
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map, tree_unflatten
from mlx_lm.models import qwen3
from mlx_lm.tuner.trainer import grad_checkpoint
from common import CONFIGS, ROOT, VOCAB, SEQ, batch_at, in_blackout, log_jsonl, tokens, train_flops

EXIT_BLACKOUT = 75
MEM_LIMIT = 12 * 2**30
PRECISIONS = ("fp32", "bf16", "sr", "kahan")


def cap_memory():
    mx.set_memory_limit(MEM_LIMIT)
    mx.set_cache_limit(1 * 2**30)


def build(cfg_name):
    args = qwen3.ModelArgs(model_type="qwen3", vocab_size=VOCAB, rms_norm_eps=1e-6, rope_theta=1e6,
                           max_position_embeddings=4096, tie_word_embeddings=False, **CONFIGS[cfg_name])
    return qwen3.Model(args)


def load_weights(path):
    if path.endswith(".safetensors"):
        return mx.load(path)
    import numpy as np
    return {k: mx.array(v) for k, v in dict(np.load(path)).items()}


def set_weights(model, flat):
    model.update(tree_unflatten([(k, mx.array(v)) for k, v in flat.items()]))


def evaluate(model, val, n_tokens, batch=8):
    total, count = 0.0, 0
    for start in range(0, n_tokens, batch * (SEQ + 1)):
        x, y = batch_at(val, start, batch)
        loss = nn.losses.cross_entropy(model(mx.array(x)).astype(mx.float32), mx.array(y), reduction="sum")
        total += loss.item()
        count += y.size
    return total / count


def make_opt(kind, lr):
    if kind == "adamw":
        return optim.AdamW(learning_rate=lr, betas=[0.9, 0.95], weight_decay=0.1)
    if kind == "lion":
        return optim.Lion(learning_rate=lr, betas=[0.9, 0.99], weight_decay=0.1)
    if kind == "adafactor":
        return optim.Adafactor(learning_rate=lr, relative_step=False, scale_parameter=False, beta_1=None)
    raise ValueError(kind)


def subtree(tree, path):
    for key in path.split("."):
        tree = tree[int(key)] if isinstance(tree, list) else tree[key]
    return tree


def stochastic_round(x32):
    bits = x32.view(mx.uint32)
    noise = mx.random.randint(0, 1 << 16, x32.shape, dtype=mx.uint32)
    return ((bits + noise) & mx.array(0xFFFF0000, dtype=mx.uint32)).view(mx.float32).astype(mx.bfloat16)


class Trainer:
    """Optimizer step for bf16 weights. fp32 keeps a full fp32 master copy; bf16 rounds to nearest;
    sr rounds stochastically; kahan carries the rounding error in a bf16 compensation buffer.
    Non-fp32 modes update one tensor at a time so no full-size fp32 copy is ever live."""

    def __init__(self, model, opt, prec):
        self.model, self.opt, self.prec = model, opt, prec
        params = model.parameters()
        self.master = {}
        if prec == "fp32":
            self.master = {k: v.astype(mx.float32) for k, v in tree_flatten(params)}
            opt.init(tree_unflatten(list(self.master.items())))
        else:
            opt.init(params)
            self._state_to_fp32()
        self.comp = {k: mx.zeros_like(v) for k, v in tree_flatten(params)} if prec == "kahan" else {}

    def _state_to_fp32(self):
        def walk(t):
            if isinstance(t, dict):
                return {k: walk(v) for k, v in t.items()}
            if isinstance(t, list):
                return [walk(v) for v in t]
            return t.astype(mx.float32) if isinstance(t, mx.array) and t.dtype == mx.bfloat16 else t
        self.opt.state = walk(self.opt.state)

    def step(self, grads, lr, measure=False):
        self.opt.learning_rate = mx.array(lr)
        self.opt.state["step"] = self.opt.step + 1
        params = dict(tree_flatten(self.model.parameters()))
        new, unchanged, total = [], 0, 0
        for k, g in tree_flatten(grads):
            p = params[k]
            s = subtree(self.opt.state, k)
            g32 = g.astype(mx.float32)
            if self.prec == "fp32":
                self.master[k] = self.opt.apply_single(g32, self.master[k], s)
                q = self.master[k].astype(mx.bfloat16)
            elif self.prec == "bf16":
                q = self.opt.apply_single(g32, p.astype(mx.float32), s).astype(mx.bfloat16)
            elif self.prec == "sr":
                q = stochastic_round(self.opt.apply_single(g32, p.astype(mx.float32), s))
            else:
                target = self.opt.apply_single(g32, p.astype(mx.float32), s) + self.comp[k].astype(mx.float32)
                q = target.astype(mx.bfloat16)
                self.comp[k] = (target - q.astype(mx.float32)).astype(mx.bfloat16)
            if measure:
                unchanged += (q == p).sum().item()
                total += p.size
            new.append((k, q))
            mx.eval(q, s, self.master.get(k, q), self.comp.get(k, q))
        self.model.update(tree_unflatten(new))
        return unchanged / total if measure else None

    def save(self, path, step):
        flat = {"p." + k: v for k, v in tree_flatten(self.model.parameters())}
        flat.update({"o." + k: v for k, v in tree_flatten(self.opt.state)})
        flat.update({"m." + k: v for k, v in self.master.items()})
        flat.update({"c." + k: v for k, v in self.comp.items()})
        flat["__step"] = mx.array(step)
        tmp = path + ".tmp.safetensors"
        mx.save_safetensors(tmp, flat)
        os.replace(tmp, path)

    def load(self, path):
        st = mx.load(path)
        self.model.update(tree_unflatten([(k[2:], v) for k, v in st.items() if k.startswith("p.")]))
        self.opt.state = tree_unflatten([(k[2:], v) for k, v in st.items() if k.startswith("o.")])
        self.master = {k[2:]: v for k, v in st.items() if k.startswith("m.")}
        self.comp = {k[2:]: v for k, v in st.items() if k.startswith("c.")}
        return int(st["__step"].item())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cfg", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--init", default="")
    p.add_argument("--start-tok", type=int, default=0)
    p.add_argument("--tokens", type=int, required=True)
    p.add_argument("--flops-offset", type=float, default=0.0)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--min-lr-frac", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--micro", type=int, default=0, help="micro batch; batch/micro accumulation steps")
    p.add_argument("--opt", default="adamw", choices=["adamw", "adafactor", "lion"])
    p.add_argument("--prec", default="fp32", choices=PRECISIONS)
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--eval-every", type=int, default=20_000_000)
    p.add_argument("--eval-tokens", type=int, default=524_288)
    p.add_argument("--final-eval-tokens", type=int, default=2_000_000)
    p.add_argument("--ckpt-every", type=int, default=1800, help="seconds")
    p.add_argument("--measure-every", type=int, default=0, help="steps between unchanged-weight measurements")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    cap_memory()
    micro = a.micro or a.batch
    assert a.batch % micro == 0

    ck_dir = os.path.join(ROOT, "ckpt", a.tag)
    os.makedirs(ck_dir, exist_ok=True)
    log = os.path.join(ROOT, "results", f"{a.tag}.jsonl")
    os.makedirs(os.path.dirname(log), exist_ok=True)
    cfg = CONFIGS[a.cfg]
    mx.random.seed(a.seed)
    model = build(a.cfg)
    resume = os.path.join(ck_dir, "state.safetensors")
    if a.init and not os.path.exists(resume):
        set_weights(model, load_weights(a.init))
    model.set_dtype(mx.bfloat16)
    tok_step = a.batch * SEQ
    total_steps = a.tokens // tok_step

    def lr_at(step):
        if step < a.warmup:
            return a.lr * (step + 1) / a.warmup
        prog = (step - a.warmup) / max(1, total_steps - a.warmup)
        lo = a.min_lr_frac
        return a.lr * (lo + (1 - lo) * 0.5 * (1 + math.cos(math.pi * min(1.0, prog))))

    trainer = Trainer(model, make_opt(a.opt, a.lr), a.prec)
    step = 0
    if os.path.exists(resume):
        step = trainer.load(resume)
        print(f"resumed at step {step}", flush=True)
    if a.grad_ckpt:
        grad_checkpoint(model.layers[0])

    def loss_fn(m, x, y):
        return nn.losses.cross_entropy(m(x).astype(mx.float32), y, reduction="mean")

    vg = nn.value_and_grad(model, loss_fn)
    train, val = tokens("train"), tokens("val")
    flops_at = lambda s: a.flops_offset + train_flops(cfg, s * tok_step)

    def record(kind, **kw):
        rec = dict(tag=a.tag, cfg=a.cfg, kind=kind, step=step, tokens=step * tok_step, flops=flops_at(step), time=time.time(), **kw)
        log_jsonl(log, rec)
        print(json.dumps(rec), flush=True)

    if step == 0:
        record("eval", val_loss=evaluate(model, val, a.eval_tokens), eval_tokens=a.eval_tokens)
    last_save, t_win, tok_win = time.time(), time.time(), 0
    eval_steps = max(1, a.eval_every // tok_step)
    while step < total_steps:
        if in_blackout():
            trainer.save(resume, step)
            record("blackout_exit")
            sys.exit(EXIT_BLACKOUT)
        x, y = batch_at(train, a.start_tok + step * tok_step, a.batch)
        g, loss = None, mx.array(0.0)
        for i in range(0, a.batch, micro):
            l, gi = vg(model, mx.array(x[i:i + micro]), mx.array(y[i:i + micro]))
            g = gi if g is None else tree_map(mx.add, g, gi)
            loss = loss + l * (micro / a.batch)
            mx.eval(g, loss)
        if micro < a.batch:
            g = tree_map(lambda t: t * (micro / a.batch), g)
        measure = a.measure_every and (step + 1) % a.measure_every == 0
        frac = trainer.step(g, lr_at(step), measure=bool(measure))
        mx.eval(loss)
        step += 1
        tok_win += tok_step
        if frac is not None:
            record("unchanged", frac_unchanged=frac, lr=lr_at(step))
        if step % 50 == 0:
            dt = time.time() - t_win
            record("train", train_loss=loss.item(), lr=lr_at(step), tok_s=tok_win / dt, peak_gb=mx.get_peak_memory() / 2**30)
            t_win, tok_win = time.time(), 0
        if step % eval_steps == 0 or step == total_steps:
            n = a.final_eval_tokens if step == total_steps else a.eval_tokens
            record("eval", val_loss=evaluate(model, val, n), eval_tokens=n)
        if time.time() - last_save > a.ckpt_every:
            trainer.save(resume, step)
            last_save = time.time()
    mx.save_safetensors(os.path.join(ck_dir, "final.safetensors"), dict(tree_flatten(model.parameters())))
    record("done", peak_gb=mx.get_peak_memory() / 2**30, micro=micro)
    if os.path.exists(resume):
        os.remove(resume)


if __name__ == "__main__":
    main()
