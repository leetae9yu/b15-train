import argparse, json, os, sys, time
import lm_eval
from lm_eval.api.model import LM

TASKS = ["lambada_openai", "piqa", "arc_easy", "winogrande", "sciq"]
ROOT = os.path.dirname(os.path.abspath(__file__))


class MLXLM(LM):
    def __init__(self, cfg, weights, dtype="bfloat16", batch=8):
        super().__init__()
        import mlx.core as mx
        import tiktoken
        sys.path.insert(0, ROOT)
        from train import build, cap_memory, load_weights, set_weights
        cap_memory()
        self.mx, self.enc, self.batch = mx, tiktoken.get_encoding("gpt2"), batch
        self.model = build(cfg)
        set_weights(self.model, load_weights(weights))
        self.model.set_dtype(getattr(mx, dtype))

    def _score(self, items):
        mx = self.mx
        out = []
        for i in range(0, len(items), self.batch):
            chunk = items[i:i + self.batch]
            seqs = [(ctx + cont)[-1025:] for ctx, cont in chunk]
            lens = [min(len(cont), len(s) - 1) for (_, cont), s in zip(chunk, seqs)]
            width = max(len(s) for s in seqs) - 1
            x = mx.array([s[:-1] + [0] * (width - len(s) + 1) for s in seqs])
            logp = self.model(x).astype(mx.float32)
            logp = logp - mx.logsumexp(logp, axis=-1, keepdims=True)
            for row, s, n in zip(range(len(seqs)), seqs, lens):
                T = len(s) - 1
                tgt = mx.array(s[T - n + 1:T + 1])
                lp = logp[row, T - n:T]
                ll = mx.take_along_axis(lp, tgt[:, None], axis=-1).sum().item()
                greedy = bool((lp.argmax(-1) == tgt).all().item())
                out.append((ll, greedy))
        return out

    def loglikelihood(self, requests):
        items = []
        for r in requests:
            ctx, cont = r.args
            c = self.enc.encode_ordinary(ctx) if ctx else [self.enc.eot_token]
            items.append((c, self.enc.encode_ordinary(cont)))
        return self._score(items)

    def loglikelihood_rolling(self, requests):
        raise NotImplementedError

    def generate_until(self, requests):
        raise NotImplementedError


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hf", help="HF repo for a reference model, e.g. EleutherAI/pythia-1.4b")
    p.add_argument("--revision", default="main")
    p.add_argument("--device", default="cpu", help="MPS half precision corrupts GPT-NeoX logits (NaN eager, degraded SDPA); keep cpu")
    p.add_argument("--dtype", default="float32")
    p.add_argument("--model-extra", default="", help="extra comma-separated HF model_args, e.g. attn_implementation=eager")
    p.add_argument("--cfg")
    p.add_argument("--weights")
    p.add_argument("--mlx-dtype", default="bfloat16", choices=["bfloat16", "float32"])
    p.add_argument("--mlx-batch", type=int, default=8, help="sequences per forward; lower it when eval shares memory with training")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--meta", default="{}", help="JSON merged into the output record")
    a = p.parse_args()
    t0 = time.time()
    if a.hf:
        model = "hf"
        model_args = f"pretrained={a.hf},revision={a.revision},dtype={a.dtype},device={a.device}"
        if a.model_extra:
            model_args += "," + a.model_extra
        res = lm_eval.simple_evaluate(model=model, model_args=model_args, tasks=TASKS, num_fewshot=0,
                                      batch_size=8, limit=a.limit)
    else:
        res = lm_eval.simple_evaluate(model=MLXLM(a.cfg, a.weights, a.mlx_dtype, a.mlx_batch), tasks=TASKS, num_fewshot=0, limit=a.limit)
    scores = {}
    for t in TASKS:
        r = res["results"][t]
        scores[t] = {k.split(",")[0]: v for k, v in r.items() if k.split(",")[0] in ("acc", "perplexity") and "stderr" not in k}
    rec = dict(json.loads(a.meta), scores=scores, seconds=time.time() - t0, limit=a.limit, time=time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(a.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print("EVAL_DONE " + json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
