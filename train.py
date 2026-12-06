import argparse, collections, json, math, os, shutil, sys, time
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map, tree_unflatten
from mlx_lm.models import qwen3
from mlx_lm.tuner.trainer import grad_checkpoint
from common import CONFIGS, ROOT, VOCAB, SEQ, ShardedTokens, batch_at, gft_busy, log_jsonl, stop_requested, tokens, train_flops, write_position

EXIT_BUSY = 75
EXIT_DAILY = 76
EXIT_STOP = 77
EXIT_SPIKE = 78
MEM_LIMIT = 12 * 2**30
PRECISIONS = ("fp32", "bf16", "sr", "kahan")
SAVE_LAYERS_PER_PART = 3


def cap_memory():
    mx.set_memory_limit(MEM_LIMIT)
    mx.set_cache_limit(1 * 2**30)


def build(cfg_name):
    args = qwen3.ModelArgs(model_type="qwen3", vocab_size=VOCAB, rms_norm_eps=1e-6, rope_theta=1e6,
                           max_position_embeddings=4096, tie_word_embeddings=False, **CONFIGS[cfg_name])
    return qwen3.Model(args)


def load_weights(path):
    if os.path.isdir(path):
        w = {}
        for name in json.load(open(os.path.join(path, "manifest.json")))["parts"]:
            if name.startswith("p"):
                w.update({k[2:]: v for k, v in mx.load(os.path.join(path, name + ".safetensors")).items() if k.startswith("p.")})
        return w
    if path.endswith(".safetensors"):
        w = mx.load(path)
        if any(k.startswith("p.") for k in w):
            return {k[2:]: v for k, v in w.items() if k.startswith("p.")}
        return w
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


def lm_loss(m, x, y, chunk=0):
    if not chunk:
        return nn.losses.cross_entropy(m(x).astype(mx.float32), y, reduction="mean")
    h = m.model(x)

    params = m.lm_head.trainable_parameters()
    total = 0
    for i in range(0, y.shape[1], chunk):
        def head_loss(p, hc, yc=y[:, i:i + chunk]):
            m.lm_head.update(p)
            return nn.losses.cross_entropy(m.lm_head(hc).astype(mx.float32), yc, reduction="sum")
        total = total + mx.checkpoint(head_loss)(params, h[:, i:i + chunk])
    return total / y.size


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
        """grads: list of (name, array); consumed and released one tensor at a time to cap peak memory."""
        self.opt.learning_rate = mx.array(lr)
        self.opt.state["step"] = self.opt.step + 1
        params = dict(tree_flatten(self.model.parameters()))
        unchanged, total = 0, 0
        while grads:
            k, g = grads.pop()
            p = params.pop(k)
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
            mx.eval(q, s, self.master.get(k, q), self.comp.get(k, q))
            parent, leaf = k.rsplit(".", 1)
            subtree(self.model, parent)[leaf] = q
            del g, g32, p, q
        return unchanged / total if measure else None

    def _parts(self):
        params = dict(tree_flatten(self.model.parameters()))
        groups = {}
        for prefix, src in (("p", params), ("m", self.master), ("c", self.comp)):
            for k, v in src.items():
                layer = k.split(".")[2] if k.startswith("model.layers.") else "x"
                part = f"{prefix}{int(layer) // SAVE_LAYERS_PER_PART if layer != 'x' else 'x'}"
                groups.setdefault(part, {})[f"{prefix}.{k}"] = v
        groups["o"] = {"o." + k: v for k, v in tree_flatten(self.opt.state)}
        return groups

    def save(self, path, step, meta):
        os.makedirs(path, exist_ok=True)
        names = []
        for name, flat in self._parts().items():
            flat = dict(flat, __step=mx.array(step))
            tmp = os.path.join(path, name + ".tmp.safetensors")
            mx.save_safetensors(tmp, flat)
            os.replace(tmp, os.path.join(path, name + ".safetensors"))
            names.append(name)
        manifest = dict(meta, step=step, parts=names)
        tmp = os.path.join(path, "manifest.json.tmp")
        json.dump(manifest, open(tmp, "w"))
        os.replace(tmp, os.path.join(path, "manifest.json"))

    def load(self, path):
        man = json.load(open(os.path.join(path, "manifest.json")))
        st, steps = {}, {}
        for name in man["parts"]:
            part = mx.load(os.path.join(path, name + ".safetensors"))
            steps[name] = int(part.pop("__step").item())
            st.update(part)
        p_steps = {s for n, s in steps.items() if n.startswith("p")}
        if len(set(steps.values())) > 1:
            print(f"checkpoint parts disagree {steps}; keeping newest params, resetting optimizer and compensation", flush=True)
            man["step"] = max(p_steps)
            st = {k: v for k, v in st.items() if k.startswith("p.")}
        self.model.update(tree_unflatten([(k[2:], v) for k, v in st.items() if k.startswith("p.")]))
        if any(k.startswith("o.") for k in st):
            self.opt.state = tree_unflatten([(k[2:], v) for k, v in st.items() if k.startswith("o.")])
        for prefix, target in (("m.", self.master), ("c.", self.comp)):
            loaded = {k[2:]: v for k, v in st.items() if k.startswith(prefix)}
            target.update(loaded)
        if self.prec == "fp32" and not any(k.startswith("m.") for k in st):
            self.master.update({k: v.astype(mx.float32) for k, v in tree_flatten(self.model.parameters())})
        return man


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cfg", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--init", default="")
    p.add_argument("--start-tok", type=int, default=0)
    p.add_argument("--tokens", type=int, required=True, help="token budget; with --time-budget only an upper bound")
    p.add_argument("--time-budget", type=float, default=0, help="training seconds; fixes total steps from measured speed after warmup")
    p.add_argument("--flops-offset", type=float, default=0.0)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--min-lr-frac", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--spike-guard", type=float, default=0, help="during warmup, stop when the 200-step mean loss rises this far above the first 200 steps")
    p.add_argument("--rewarm", default="", help="START:STEPS ramps the learning rate up again from step START, e.g. after a mid-stage lr change")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--micro", type=int, default=0, help="micro batch; batch/micro accumulation steps")
    p.add_argument("--opt", default="adamw", choices=["adamw", "adafactor", "lion"])
    p.add_argument("--prec", default="fp32", choices=PRECISIONS)
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--eval-every", type=int, default=20_000_000)
    p.add_argument("--eval-tokens", type=int, default=524_288)
    p.add_argument("--eval-batch", type=int, default=8)
    p.add_argument("--max-run-seconds", type=float, default=0, help="save and exit with code 76 after this long, for the daily eval")
    p.add_argument("--loss-chunk", type=int, default=0, help="sequence chunk for the output layer + loss, recomputed in backward; 0 = whole sequence")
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
    resume = os.path.join(ck_dir, "state")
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
        lr = a.lr * (lo + (1 - lo) * 0.5 * (1 + math.cos(math.pi * min(1.0, prog))))
        if a.rewarm:
            start, steps = map(int, a.rewarm.split(":"))
            if start <= step < start + steps:
                lr *= (step - start + 1) / steps
        return lr

    trainer = Trainer(model, make_opt(a.opt, a.lr), a.prec)
    step, train_secs, spike_base = 0, 0.0, None
    if os.path.exists(os.path.join(resume, "manifest.json")):
        meta = trainer.load(resume)
        step, train_secs = int(meta["step"]), float(meta.get("train_secs", 0.0))
        total_steps = int(meta.get("total_steps", total_steps))
        spike_base = meta.get("spike_base")
        print(f"resumed at step {step} total_steps {total_steps}", flush=True)
    budget_fixed = not a.time_budget or step > a.warmup
    save_meta = lambda: dict(total_steps=total_steps, train_secs=train_secs, spike_base=spike_base)
    recent_losses = collections.deque(maxlen=4)
    if a.grad_ckpt:
        grad_checkpoint(model.layers[0])
    print(json.dumps(dict(kind="init_peak", peak_gb=mx.get_peak_memory() / 2**30, active_gb=mx.get_active_memory() / 2**30)), flush=True)
    mx.reset_peak_memory()

    vg = nn.value_and_grad(model, lambda m, x, y: lm_loss(m, x, y, a.loss_chunk))
    train, val = tokens("train"), tokens("val")
    flops_at = lambda s: a.flops_offset + train_flops(cfg, s * tok_step)

    def record(kind, **kw):
        rec = dict(tag=a.tag, cfg=a.cfg, kind=kind, step=step, tokens=step * tok_step, flops=flops_at(step), time=time.time(), **kw)
        log_jsonl(log, rec)
        print(json.dumps(rec), flush=True)

    last_eval_step = -1
    if step == 0:
        record("eval", val_loss=evaluate(model, val, a.eval_tokens, a.eval_batch), eval_tokens=a.eval_tokens,
               peak_gb=mx.get_peak_memory() / 2**30)
        mx.reset_peak_memory()
        last_eval_step = 0
    last_save, t_win, tok_win = time.time(), time.time(), 0
    run_start = time.time()
    eval_steps = max(1, a.eval_every // tok_step)
    while step < total_steps:
        if stop_requested():
            trainer.save(resume, step, save_meta())
            record("stop_exit")
            sys.exit(EXIT_STOP)
        busy = gft_busy()
        if busy or (a.max_run_seconds and time.time() - run_start > a.max_run_seconds):
            trainer.save(resume, step, save_meta())
            record("busy_exit" if busy else "daily_exit")
            sys.exit(EXIT_BUSY if busy else EXIT_DAILY)
        t_step = time.time()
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
        flat_g = tree_flatten(g)
        del g
        frac = trainer.step(flat_g, lr_at(step), measure=bool(measure))
        mx.eval(loss)
        step += 1
        tok_win += tok_step
        train_secs += time.time() - t_step
        if not budget_fixed and step == a.warmup:
            total_steps = min(total_steps, int(a.time_budget / (train_secs / step)))
            budget_fixed = True
            record("budget", total_steps=total_steps, sec_per_step=train_secs / step)
        if frac is not None:
            record("unchanged", frac_unchanged=frac, lr=lr_at(step))
        if step % 50 == 0:
            if isinstance(train, ShardedTokens):
                write_position(a.start_tok + step * tok_step)
            dt = time.time() - t_win
            record("train", train_loss=loss.item(), lr=lr_at(step), tok_s=tok_win / dt, peak_gb=mx.get_peak_memory() / 2**30)
            t_win, tok_win = time.time(), 0
            recent_losses.append(loss.item())
            if a.spike_guard and step <= a.warmup and len(recent_losses) == recent_losses.maxlen:
                mean = sum(recent_losses) / len(recent_losses)
                if spike_base is None:
                    spike_base = mean
                elif mean > spike_base + a.spike_guard:
                    trainer.save(resume, step, save_meta())
                    record("spike", base=spike_base, mean=mean, lr=lr_at(step))
                    sys.exit(EXIT_SPIKE)
        if step % eval_steps == 0 or step == total_steps:
            n = a.final_eval_tokens if step == total_steps else a.eval_tokens
            record("eval", val_loss=evaluate(model, val, n, a.eval_batch), eval_tokens=n)
            last_eval_step = step
        if time.time() - last_save > a.ckpt_every:
            trainer.save(resume, step, save_meta())
            last_save = time.time()
    if last_eval_step != step:
        record("eval", val_loss=evaluate(model, val, a.final_eval_tokens, a.eval_batch), eval_tokens=a.final_eval_tokens)
    mx.save_safetensors(os.path.join(ck_dir, "final.safetensors"), dict(tree_flatten(model.parameters())))
    record("done", peak_gb=mx.get_peak_memory() / 2**30, micro=micro)
    if os.path.exists(resume):
        shutil.rmtree(resume)


if __name__ == "__main__":
    main()
