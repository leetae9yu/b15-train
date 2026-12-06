import argparse, hashlib, json, os, re, signal, subprocess, sys, time
from typing import Any
from common import CONFIGS, ROOT, STOP_FILE, gft_busy, shard_index, stop_requested, train_flops

PY = os.path.join(ROOT, "..", "grow-exp", ".venv", "bin", "python")
EVAL_PY = os.path.join(ROOT, ".venv-eval", "bin", "python")
DAY_SECONDS = 68_700
EXIT_BUSY = 75
EXIT_DAILY = 76
EXIT_STOP = 77
EXIT_SPIKE = 78
SPIKE_GUARD = 0.1
# 1e-2 left the copied halves of b300 within 3-7% of each other after 1,908 steps.
GROW_EPS = 0.2
# Pythia-1.4B checkpoints of the final comparison (steps x 2,097,152 tokens); an eval within
# TARGET_TOLERANCE of one counts as measured at that point.
TOKEN_TARGETS = [s * 2_097_152 for s in (256, 512, 1000, 3000)]
TARGET_TOLERANCE = 0.005
DAILY_SECONDS = 86400
MAX_GUARD_RETRIES = 3
# Each eval measures both precisions on the same weights: bf16 is what trains, fp32 is what the
# reference models are measured in, so comparisons use the fp32 scores. (dtype, sequences per forward)
EVAL_PRECISIONS = (("bfloat16", 8), ("float32", 2))
EVENTS = os.path.join(ROOT, "logs", "main_events.log")
RUN_STATE = os.path.join(ROOT, "ckpt", "run_state.json")

STAGES: list[dict[str, Any]] = [
    dict(tag="s100", cfg="s100", frac=0.10, lr=6e-4, opt="adamw", prec="fp32", batch=8, micro=8, ckpt=False, warmup=200, eval_batch=8),
    dict(tag="b300", cfg="b300", frac=0.15, lr=3e-4, opt="adamw", prec="fp32", batch=8, micro=4, ckpt=True, warmup=1000, eval_batch=8),
    dict(tag="m700", cfg="m700", frac=0.25, lr=3e-4, opt="adafactor", prec=None, batch=8, micro=4, ckpt=True, warmup=1000, eval_batch=4),
    dict(tag="p15w", cfg="p15w", frac=0.50, lr=2e-4, opt="adafactor", prec=None, batch=4, micro=4, ckpt=True, warmup=1000, eval_batch=2),
]
# A grown stage starts from weights that already sit in a narrow minimum: at the previous stage's
# full peak lr, b300 forgot the 100M solution within 1,000 steps (val 3.67 -> 4.35).
GROWN_LR_FRACTION = 1 / 3


def stage_lr(index):
    lr = STAGES[0]["lr"]
    for st in STAGES[1:index + 1]:
        lr = min(st["lr"], lr * GROWN_LR_FRACTION)
    return lr


def wait_not_busy(stage):
    if gft_busy():
        event("busy_wait")
        while gft_busy():
            if stop_requested():
                stop_run(stage)
            time.sleep(30)
        event("busy_clear")


def stop_run(stage):
    pid = json.load(open(RUN_STATE)).get("rotator_pid")
    if rotator_alive(pid):
        os.kill(pid, signal.SIGTERM)
    event("stopped", stage=stage, stage_tokens=stage_tokens_done(stage))
    sys.exit(0)


def event(kind, **kw):
    # An eval record brings its own time field; keyword arguments would collide with it.
    rec = {"kind": kind, "time": time.strftime("%Y-%m-%d %H:%M:%S"), **kw}
    with open(EVENTS, "a") as f:
        f.write("B15EVENT " + json.dumps(rec, ensure_ascii=False) + "\n")
    print("B15EVENT " + json.dumps(rec), flush=True)


def guarded(prefix, cmd, wall):
    env = dict(os.environ, GUARD_WALL_SECONDS=str(int(wall)))
    out = subprocess.run([PY, "guard.py", prefix, "--"] + cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    m = re.search(r"GUARD_RESULT=(\S+)", out.stdout)
    return m.group(1) if m else f"noresult:{out.returncode}", out.stdout[-2000:] + out.stderr[-2000:]


def records(tag):
    path = os.path.join(ROOT, "results", f"{tag}.jsonl")
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []


def stage_tokens_done(tag):
    """Tokens the stage has trained on, from its newest record.

    Not the largest: a restart from an older checkpoint leaves records of steps that were lost.
    """
    rs = [r for r in records(tag) if r["kind"] in ("train", "eval", "done", "busy_exit", "daily_exit", "stop_exit")]
    return rs[-1]["tokens"] if rs else 0


def seconds_to_daily_eval():
    """Wall-clock seconds until the next daily eval is due, counted from the last full eval (or the first event).

    The trainer's own run timer restarts on every gft-busy pause, so it never reaches a day on its own.
    Evals run beside training by eval_side.sh land in the same evals.jsonl and count too.
    """
    times = []
    evals = os.path.join(ROOT, "results", "evals.jsonl")
    if os.path.exists(evals):
        times = [r["time"] for r in map(json.loads, open(evals)) if r.get("limit") is None and "time" in r]
    if not times and os.path.exists(EVENTS):
        times = [json.loads(l.split(" ", 1)[1])["time"] for l in open(EVENTS) if l.startswith("B15EVENT ")][:1]
    last = time.mktime(time.strptime(times[-1], "%Y-%m-%d %H:%M:%S")) if times else time.time()
    return max(60, DAILY_SECONDS - (time.time() - last))


def next_token_target(cum_tokens):
    """The next Pythia comparison point not yet reached, in cumulative tokens."""
    return next((t for t in TOKEN_TARGETS if cum_tokens < t * (1 - TARGET_TOLERANCE)), None)


def seconds_to_token_target(tag, cum_tokens):
    """Run time until the next comparison point, from the last measured speed of this stage.

    Without a speed yet the trainer runs half an hour first, so the next launch can aim.
    """
    target = next_token_target(cum_tokens)
    if target is None:
        return float("inf")
    rates = [r["tok_s"] for r in records(tag) if r["kind"] == "train" and r.get("tok_s")]
    return max(60, (target - cum_tokens) / rates[-1]) if rates else 1800


def stale_records():
    """Stages whose record file says "done" or "stage end" although the run cannot have finished them.

    A finished stage has no checkpoint left (the trainer removes it) and every stage before it is
    finished too; the stage-end marker comes only after "done". Anything else is a leftover,
    e.g. from a rehearsal: see drop_rehearsal_records.py.
    """
    stale, earlier_unfinished = [], False
    for st in STAGES:
        ck = os.path.join(ROOT, "ckpt", st["tag"])
        recs = records(st["tag"])
        done = any(r["kind"] == "done" for r in recs)
        if done and (earlier_unfinished or os.path.exists(os.path.join(ck, "state", "manifest.json"))) \
                or not done and any(r.get("stage_end") for r in recs):
            stale.append(st["tag"])
        earlier_unfinished = earlier_unfinished or not (done or os.path.exists(os.path.join(ck, "final.safetensors")))
    return stale


def rotator_alive(pid):
    # The pid survives in run_state.json across reboots, where another process may have taken it.
    if pid is None:
        return False
    cmd = subprocess.run(["ps", "-p", str(pid), "-o", "command="], capture_output=True, text=True).stdout
    return "prep_data.py rotate" in cmd


def run_eval(weights, cfg, meta, limit=None):
    out = os.path.join(ROOT, "results", "evals.jsonl")
    for dtype, batch in EVAL_PRECISIONS:
        tagged = dict(meta, mlx_dtype=dtype)
        res, tail = guarded(os.path.join("logs", "eval"), [EVAL_PY, "eval_lm.py", "--cfg", cfg, "--weights", weights,
                                                             "--mlx-dtype", dtype, "--mlx-batch", str(batch),
                                                             "--out", out, "--meta", json.dumps(tagged)] + (["--limit", str(limit)] if limit else []), 4 * 3600)
        m = re.search(r"EVAL_DONE (\{.*\})", tail)
        event("eval", result=res, **(json.loads(m.group(1)) if m else dict(tagged, error=tail[-500:])))


def grown_stage_proven(st, prev):
    """Until the grown stage beats the previous stage's last val loss, its inputs are the only way back."""
    prev_vals = [r["val_loss"] for r in records(prev["tag"]) if r["kind"] == "eval" and r.get("val_loss") is not None]
    vals = [r["val_loss"] for r in records(st["tag"]) if r["kind"] == "eval" and r.get("step", 0) > 0 and r.get("val_loss") is not None]
    return bool(prev_vals and vals and min(vals) < prev_vals[-1])


def archived(path):
    """The server wrote <file>.archived.json after checking the gdrive copy; the file still matches it."""
    marker = path.replace(".safetensors", ".archived.json")
    if not os.path.exists(marker):
        return False
    m = json.load(open(marker))
    if os.path.getsize(path) != m["bytes"]:
        return False
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest() == m["sha256"]


def drop_inputs(st, prev, ck):
    if prev is None or not os.path.exists(os.path.join(ck, "state", "manifest.json")) and not os.path.exists(os.path.join(ck, "final.safetensors")):
        return
    if not grown_stage_proven(st, prev):
        return
    for path in (os.path.join(ROOT, "ckpt", st["tag"] + "_grow", "grown.safetensors"),
                 os.path.join(ROOT, "ckpt", prev["tag"], "final.safetensors")):
        if os.path.exists(path) and (not path.endswith("final.safetensors") or archived(path)):
            os.remove(path)
            event("disk_free_input", stage=st["tag"], removed=os.path.relpath(path, ROOT))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--days", type=float, default=28)
    p.add_argument("--big-prec", required=True, choices=["fp32", "bf16", "sr", "kahan"])
    p.add_argument("--eval-limit", type=int, default=None, help="dry runs only: examples per task")
    a = p.parse_args()
    os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
    total = a.days * DAY_SECONDS
    # The data start is fixed at the first launch: consumed shards are deleted, so a restart that
    # recomputed it from the shard index would shift every later read position.
    os.makedirs(os.path.dirname(RUN_STATE), exist_ok=True)
    if stop_requested():
        sys.exit(f"{STOP_FILE} exists: delete it to start the run")
    if stale_records():
        sys.exit(f"stale done or stage-end records for {stale_records()}: run drop_rehearsal_records.py first")
    run = json.load(open(RUN_STATE)) if os.path.exists(RUN_STATE) else {}
    resumed = "data_start" in run
    if not resumed:
        run["data_start"] = next(s["start"] for s in shard_index()["shards"] if not s.get("deleted"))
    first_live = run["data_start"]
    tok_offset, flops_offset, prev = first_live, 0.0, None
    if not rotator_alive(run.get("rotator_pid")):
        run["rotator_pid"] = subprocess.Popen([PY, "prep_data.py", "rotate"], cwd=ROOT,
                                              stdout=open(os.path.join(ROOT, "logs", "rotate.out"), "a"), stderr=subprocess.STDOUT).pid
    with open(RUN_STATE, "w") as f:
        json.dump(run, f)
    event("run_start", data_start=first_live, rotator_pid=run["rotator_pid"], resumed=resumed)
    for st in STAGES:
        tag, cfg = st["tag"], st["cfg"]
        ck = os.path.join(ROOT, "ckpt", tag)
        final = os.path.join(ck, "final.safetensors")
        budget = total * st["frac"]
        # After the next stage starts, this stage's final weights are deleted to free disk, so a
        # restart recognises a finished stage by its "done" record and a started one by its checkpoint.
        started = os.path.exists(os.path.join(ck, "state", "manifest.json"))
        if not os.path.exists(final) and not any(r["kind"] == "done" for r in records(tag)):
            init = []
            if prev is not None and not started:
                grown = os.path.join(ROOT, "ckpt", tag + "_grow", "grown.safetensors")
                if not os.path.exists(grown):
                    wait_not_busy(tag)
                    res, tail = guarded(os.path.join("logs", tag + "_grow"), [
                        PY, "grow_run.py", "--small-cfg", prev["cfg"], "--big-cfg", cfg, "--method", "interp",
                        "--tag", tag + "_grow", "--small-weights", os.path.join(ROOT, "ckpt", prev["tag"], "final.safetensors"),
                        "--calib-start", str(tok_offset), "--eps", str(GROW_EPS)], 3600)
                    if res != "ok":
                        event("halt", stage=tag, reason=f"grow {res}", tail=tail[-500:])
                        sys.exit(1)
                    g = re.search(r"GROW \S+ small_val=(\S+) grown_val=(\S+)", tail)
                    event("grow", stage=tag, small_val=g and float(g.group(1)), grown_val=g and float(g.group(2)))
                init = ["--init", grown]
            if not started:
                event("stage_start", stage=tag, cum_tokens=tok_offset - first_live, budget_seconds=budget)
            cmd = [PY, "train.py", "--cfg", cfg, "--tag", tag, "--start-tok", str(tok_offset), "--tokens", str(10**11),
                   "--time-budget", str(budget), "--flops-offset", str(flops_offset), "--lr", str(stage_lr(STAGES.index(st))),
                   "--opt", st["opt"], "--prec", st["prec"] or a.big_prec, "--batch", str(st["batch"]),
                   "--micro", str(st["micro"]), "--eval-every", "50000000", "--ckpt-every", "1800",
                   "--warmup", str(st["warmup"]), "--eval-batch", str(st["eval_batch"])] + init
            if prev is not None:
                cmd += ["--spike-guard", str(SPIKE_GUARD)]
            if st["ckpt"]:
                cmd.append("--grad-ckpt")
            retries = 0
            while True:
                wait_not_busy(tag)
                cum = tok_offset - first_live + stage_tokens_done(tag)
                target = next_token_target(cum)
                limit = min(seconds_to_daily_eval(), seconds_to_token_target(tag, cum))
                res, tail = guarded(os.path.join("logs", tag), cmd + ["--max-run-seconds", str(limit)], 30 * 86400)
                drop_inputs(st, prev, ck)
                if res == "ok":
                    break
                if res == f"exit:{EXIT_BUSY}":
                    event("busy_pause", stage=tag)
                    continue
                if res == f"exit:{EXIT_STOP}":
                    stop_run(tag)
                if res == f"exit:{EXIT_SPIKE}":
                    spike = [r for r in records(tag) if r["kind"] == "spike"][-1]
                    event("spike_halt", stage=tag, step=spike["step"], base=spike["base"], mean=spike["mean"], lr=spike["lr"])
                    stop_run(tag)
                if res == f"exit:{EXIT_DAILY}":
                    cum = tok_offset - first_live + stage_tokens_done(tag)
                    at_target = target is not None and cum >= target * (1 - TARGET_TOLERANCE)
                    if at_target or seconds_to_daily_eval() <= 60:
                        wait_not_busy(tag)
                        run_eval(os.path.join(ck, "state"), cfg, dict(stage=tag, cum_tokens=cum, daily=not at_target, token_target=target if at_target else None), a.eval_limit)
                    continue
                retries += 1
                event("retry", stage=tag, result=res, retries=retries, tail=tail[-500:])
                if retries > MAX_GUARD_RETRIES:
                    event("halt", stage=tag, reason=f"guard {res} x{retries}")
                    sys.exit(1)
        done = [r for r in records(tag) if r["kind"] == "eval"]
        stage_tok = stage_tokens_done(tag)
        if not any(r.get("stage_end") for r in done):
            event("stage_end", stage=tag, stage_tokens=stage_tok, cum_tokens=tok_offset - first_live + stage_tok,
                  val_loss=done[-1]["val_loss"] if done else None)
            run_eval(final, cfg, dict(stage=tag, cum_tokens=tok_offset - first_live + stage_tok, stage_end=True), a.eval_limit)
            with open(os.path.join(ROOT, "results", f"{tag}.jsonl"), "a") as f:
                f.write(json.dumps(dict(kind="eval", stage_end=True, tokens=stage_tok, val_loss=done[-1]["val_loss"] if done else None)) + "\n")
        tok_offset += stage_tok
        flops_offset += train_flops(CONFIGS[cfg], stage_tok)
        prev = st
    if rotator_alive(run["rotator_pid"]):
        os.kill(run["rotator_pid"], signal.SIGTERM)
    os.remove(RUN_STATE)
    event("done", cum_tokens=tok_offset - first_live)


if __name__ == "__main__":
    main()
