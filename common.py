import datetime, json, os
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
VOCAB = 50257
SEQ = 1024

CONFIGS = {
    "pilot_s": dict(hidden_size=128, num_hidden_layers=4, intermediate_size=384, num_attention_heads=4, num_key_value_heads=2, head_dim=32),
    "pilot_b": dict(hidden_size=256, num_hidden_layers=4, intermediate_size=1024, num_attention_heads=8, num_key_value_heads=4, head_dim=32),
    "ffn_s": dict(hidden_size=256, num_hidden_layers=4, intermediate_size=704, num_attention_heads=4, num_key_value_heads=2, head_dim=64),
    "ffn_b": dict(hidden_size=256, num_hidden_layers=4, intermediate_size=1728, num_attention_heads=4, num_key_value_heads=2, head_dim=64),
    "s100": dict(hidden_size=512, num_hidden_layers=12, intermediate_size=1536, num_attention_heads=8, num_key_value_heads=4, head_dim=64),
    "b300": dict(hidden_size=1024, num_hidden_layers=12, intermediate_size=4096, num_attention_heads=16, num_key_value_heads=8, head_dim=64),
    "m700": dict(hidden_size=2048, num_hidden_layers=12, intermediate_size=5632, num_attention_heads=32, num_key_value_heads=16, head_dim=64),
    "p15w": dict(hidden_size=2048, num_hidden_layers=12, intermediate_size=13824, num_attention_heads=32, num_key_value_heads=16, head_dim=64),
}

KST = datetime.timezone(datetime.timedelta(hours=9))
BLACKOUT = ((2, 40), (7, 35))
BLACKOUT_FROM = datetime.date(2026, 12, 1)


def in_blackout(now=None):
    now = now or datetime.datetime.now(KST)
    t = (now.hour, now.minute)
    return now.date() >= BLACKOUT_FROM and BLACKOUT[0] <= t < BLACKOUT[1]


def seconds_until_blackout_end(now=None):
    now = now or datetime.datetime.now(KST)
    end = now.replace(hour=BLACKOUT[1][0], minute=BLACKOUT[1][1], second=0, microsecond=0)
    return max(0.0, (end - now).total_seconds())


def matmul_params(cfg):
    d, L, F = cfg["hidden_size"], cfg["num_hidden_layers"], cfg["intermediate_size"]
    q = cfg["num_attention_heads"] * cfg["head_dim"]
    kv = cfg["num_key_value_heads"] * cfg["head_dim"]
    return L * (d * q * 2 + d * kv * 2 + 3 * d * F) + d * VOCAB


def train_flops(cfg, tokens):
    return 6 * matmul_params(cfg) * tokens


def tokens(split):
    return np.memmap(os.path.join(ROOT, "data", f"{split}.bin"), dtype=np.uint16, mode="r")


def batch_at(data, start, batch):
    n = batch * (SEQ + 1)
    chunk = np.asarray(data[start:start + n], dtype=np.int32).reshape(batch, SEQ + 1)
    return chunk[:, :-1], chunk[:, 1:]


def log_jsonl(path, rec):
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")
