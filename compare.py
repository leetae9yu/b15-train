import json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TASKS = ["lambada_openai", "piqa", "arc_easy", "winogrande", "sciq"]
PYTHIA_TOK_PER_STEP = 2_097_152
PYTHIA_STEPS = [256, 512, 1000, 3000]
NEAR = 0.1  # our eval counts for a Pythia step when its token count is within this fraction of the step's


def load(evals_path, pythia_path):
    ours = [json.loads(l) for l in open(evals_path)]
    ours = [r for r in ours if "scores" in r and "cum_tokens" in r and r.get("limit") is None]
    # A checkpoint measured in both bf16 and fp32 is compared on its fp32 record, like the fp32 references.
    by_tokens = {}
    for r in ours:
        if r["cum_tokens"] not in by_tokens or r.get("mlx_dtype") == "float32":
            by_tokens[r["cum_tokens"]] = r
    ours = sorted(by_tokens.values(), key=lambda r: r["cum_tokens"])
    pythia = json.load(open(pythia_path))
    return ours, pythia


def table(ours, pythia):
    rows = ["| Pythia 스텝 | 토큰 | 모델 | " + " | ".join(TASKS) + " |", "|" + "---|" * (3 + len(TASKS))]
    for s in PYTHIA_STEPS:
        tok = s * PYTHIA_TOK_PER_STEP
        p = pythia[str(s)]
        rows.append(f"| {s} | {tok/1e9:.2f}B | Pythia-1.4B | " + " | ".join(f"{p[t]['acc']:.4f}" for t in TASKS) + " |")
        near = min(ours, key=lambda r: abs(r["cum_tokens"] - tok), default=None)
        if near and abs(near["cum_tokens"] - tok) <= NEAR * tok:
            r = near
            rows.append(f"| {s} | {r['cum_tokens']/1e9:.2f}B | 우리({r['stage']}) | " + " | ".join(f"{r['scores'][t]['acc']:.4f}" for t in TASKS) + " |")
        else:
            rows.append(f"| {s} | - | 우리(측정 없음) | " + " | ".join("-" for _ in TASKS) + " |")
    return "\n".join(rows)


def figure(ours, pythia, out):
    fig, axes = plt.subplots(1, len(TASKS), figsize=(4 * len(TASKS), 3.5))
    for ax, t in zip(axes, TASKS):
        ax.plot([s * PYTHIA_TOK_PER_STEP / 1e9 for s in PYTHIA_STEPS], [pythia[str(s)][t]["acc"] for s in PYTHIA_STEPS], "o-", label="Pythia-1.4B")
        ax.plot([r["cum_tokens"] / 1e9 for r in ours], [r["scores"][t]["acc"] for r in ours], "s-", label="ours")
        ax.set_title(t)
        ax.set_xlabel("tokens (B)")
        ax.set_xscale("log")
    axes[0].set_ylabel("acc")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out, dpi=120)


if __name__ == "__main__":
    ours, pythia = load(sys.argv[1], sys.argv[2])
    print(table(ours, pythia))
    figure(ours, pythia, sys.argv[3])
