import datetime, json, os, time
from typing import Any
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


SHARD_DIR = os.path.join(ROOT, "data", "shards")
POSITION = os.path.join(ROOT, "data", "position.json")


def shard_index() -> dict[str, Any]:
    path = os.path.join(SHARD_DIR, "index.json")
    return json.load(open(path)) if os.path.exists(path) else {"shards": []}


class ShardedTokens:
    """Global token stream over data/shards/NNN.bin. index.json lists every shard ever prepared with its
    global start, including ones the rotator has deleted; reads past the prepared end wait for the rotator."""

    def __init__(self, wait_seconds=60):
        self.wait_seconds, self.maps = wait_seconds, {}

    def _shards(self):
        return shard_index()["shards"]

    def __len__(self):
        s = self._shards()
        return s[-1]["start"] + s[-1]["len"] if s else 0

    def _map(self, sid):
        if sid not in self.maps:
            self.maps[sid] = np.memmap(os.path.join(SHARD_DIR, f"{sid:03d}.bin"), dtype=np.uint16, mode="r")
        return self.maps[sid]

    def __getitem__(self, sl):
        start, stop = sl.start, sl.stop
        while len(self) < stop:
            print(f"waiting for shard data: need {stop}, have {len(self)}", flush=True)
            time.sleep(self.wait_seconds)
        parts = []
        for s in self._shards():
            lo, hi = max(start, s["start"]), min(stop, s["start"] + s["len"])
            if lo < hi:
                if s.get("deleted"):
                    raise IndexError(f"tokens {lo}-{hi} are in deleted shard {s['id']}")
                parts.append(self._map(s["id"])[lo - s["start"]:hi - s["start"]])
        return np.concatenate(parts)


def write_position(pos):
    tmp = POSITION + ".tmp"
    json.dump({"pos": int(pos), "time": time.time()}, open(tmp, "w"))
    os.replace(tmp, POSITION)


def tokens(split):
    if split == "train" and os.path.isdir(SHARD_DIR):
        return ShardedTokens()
    return np.memmap(os.path.join(ROOT, "data", f"{split}.bin"), dtype=np.uint16, mode="r")


def batch_at(data, start, batch):
    n = batch * (SEQ + 1)
    chunk = np.asarray(data[start:start + n], dtype=np.int32).reshape(batch, SEQ + 1)
    return chunk[:, :-1], chunk[:, 1:]


def log_jsonl(path, rec):
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")
