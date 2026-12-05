"""Build the tracked report data from raw run records (results/ is not tracked)."""
import json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

recs = [json.loads(l) for l in open("results/s100.jsonl")]


def latest_per_step(rs):
    """A restart from an older checkpoint logs some steps twice; the later record is the run that continued."""
    return sorted({r["step"]: r for r in rs}.values(), key=lambda r: r["step"])


train = latest_per_step(r for r in recs if r["kind"] == "train")
val = latest_per_step(r for r in recs if r["kind"] == "eval" and "val_loss" in r and r.get("step") is not None)
with open("report/data/s100_val_loss.json", "w") as f:
    json.dump([dict(step=r["step"], tokens=r["tokens"], val_loss=round(r["val_loss"], 4)) for r in val], f, indent=1)
window = 20
avg = [dict(step=train[i]["step"], tokens=train[i]["tokens"],
            train_loss=round(sum(r["train_loss"] for r in train[i - window + 1:i + 1]) / window, 4), lr=train[i]["lr"])
       for i in range(window - 1, len(train), window)]
with open("report/data/s100_train_loss.json", "w") as f:
    json.dump(avg, f, indent=1)
evals = [json.loads(l) for l in open("results/evals.jsonl")]
with open("report/data/evals.jsonl", "w") as f:
    for r in evals:
        if r.get("limit") is None and "step" in r:
            f.write(json.dumps(r) + "\n")
with open("report/data/baselines_s100.jsonl", "w") as f:
    f.write(open("results/baselines_s100.jsonl").read())

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot([r["tokens"] / 1e9 for r in avg], [r["train_loss"] for r in avg], lw=0.8, color="#9bb7d4", label="train loss (1,000-step mean)")
ax.plot([r["tokens"] / 1e9 for r in val], [r["val_loss"] for r in val], "o-", ms=3, color="#c0392b", label="validation loss")
ax.set_xlabel("tokens seen (B)")
ax.set_ylabel("loss (nats/token)")
ax.set_ylim(3.6, 6.0)
ax.set_title("100M stage (s100)")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("report/loss_s100.png", dpi=130)
print(len(train), "train records,", len(val), "val points; last val", val[-1]["step"], val[-1]["val_loss"], "; train step interval", train[1]["step"] - train[0]["step"])
