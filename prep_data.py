"""FineWeb-Edu sample-10BT -> GPT-2 token chunks with disk rotation.

data/val.bin holds the first 2M tokens of whole documents of parquet 0 (written by the original single-file prep).
data/shards/NNN.bin are CHUNK-token training chunks; data/shards/index.json lists every chunk ever written with
its global start (deleted ones stay, flagged) plus the parquet cursor to resume from.

  migrate : split the legacy data/train.bin into chunks in place (truncating from the end, so extra disk is one chunk)
  rotate  : loop - delete chunks that end before the trainer position (data/position.json), and while fewer than
            AHEAD tokens are prepared past it, stream the next parquet row groups from the hub (no parquet on disk)
            and write a new chunk, but only if free disk stays >= MIN_FREE + CKPT_RESERVE afterwards.
"""
import json, os, shutil, sys, time
import numpy as np, pyarrow.parquet as pq, tiktoken
from common import POSITION, SHARD_DIR, in_blackout, shard_index

CHUNK = 250_000_000
AHEAD = int(os.environ.get("B15_AHEAD", 500_000_000))
MIN_FREE = 5 * 2**30
CKPT_RESERVE = 3 * 2**30
CHUNK_BYTES = CHUNK * 2
N_PARQUET = 14
INDEX = os.path.join(SHARD_DIR, "index.json")
LOG = os.path.join(os.path.dirname(SHARD_DIR), "..", "logs", "rotate.jsonl")


def save_index(idx):
    tmp = INDEX + ".tmp"
    json.dump(idx, open(tmp, "w"))
    os.replace(tmp, INDEX)


def log(**kw):
    kw["time"] = time.time()
    with open(LOG, "a") as f:
        f.write(json.dumps(kw) + "\n")
    print(json.dumps(kw), flush=True)


def migrate():
    legacy = os.path.join(os.path.dirname(SHARD_DIR), "train.bin")
    st = json.load(open(os.path.join(os.path.dirname(SHARD_DIR), "prep_state.json")))
    os.makedirs(SHARD_DIR, exist_ok=True)
    total = os.path.getsize(legacy) // 2
    starts = list(range(0, total, CHUNK))
    shards = [dict(id=i, start=s, len=min(CHUNK, total - s)) for i, s in enumerate(starts)]
    with open(legacy, "r+b") as f:
        for sh in reversed(shards[1:]):
            f.seek(sh["start"] * 2)
            with open(os.path.join(SHARD_DIR, f"{sh['id']:03d}.bin"), "wb") as out:
                shutil.copyfileobj(f, out, length=64 * 2**20)
            f.truncate(sh["start"] * 2)
            f.seek(0)
    os.rename(legacy, os.path.join(SHARD_DIR, "000.bin"))
    save_index(dict(shards=shards, cursor=dict(parquet=max(st["done"]) + 1, row_group=0)))
    log(kind="migrate", chunks=len(shards), tokens=total)


def position():
    return json.load(open(POSITION))["pos"] if os.path.exists(POSITION) else 0


def delete_consumed(idx, pos):
    for sh in idx["shards"]:
        if not sh.get("deleted") and sh["start"] + sh["len"] <= pos:
            os.remove(os.path.join(SHARD_DIR, f"{sh['id']:03d}.bin"))
            sh["deleted"] = True
            save_index(idx)
            log(kind="delete", chunk=sh["id"], pos=pos)


def write_chunk(idx, enc, fs):
    cur = idx["cursor"]
    sid = len(idx["shards"])
    start = idx["shards"][-1]["start"] + idx["shards"][-1]["len"]
    tmp = os.path.join(SHARD_DIR, f"{sid:03d}.tmp")
    n, t0 = 0, time.time()
    with open(tmp, "wb") as out:
        while n < CHUNK and cur["parquet"] < N_PARQUET:
            pf = pq.ParquetFile(fs.open(f"datasets/HuggingFaceFW/fineweb-edu/sample/10BT/{cur['parquet']:03d}_00000.parquet"))
            while n < CHUNK and cur["row_group"] < pf.num_row_groups:
                texts = pf.read_row_group(cur["row_group"], columns=["text"]).column("text").to_pylist()
                for ids in enc.encode_ordinary_batch(texts, num_threads=2):
                    arr = np.array(ids + [enc.eot_token], dtype=np.uint16)
                    out.write(arr.tobytes())
                    n += len(arr)
                cur["row_group"] += 1
            if cur["row_group"] >= pf.num_row_groups:
                cur["parquet"], cur["row_group"] = cur["parquet"] + 1, 0
    os.rename(tmp, os.path.join(SHARD_DIR, f"{sid:03d}.bin"))
    idx["shards"].append(dict(id=sid, start=start, len=n))
    idx["cursor"] = cur
    save_index(idx)
    log(kind="chunk", chunk=sid, start=start, len=n, seconds=time.time() - t0,
        free_gb=shutil.disk_usage(SHARD_DIR).free / 2**30, cursor=dict(cur))


def rotate(once=False):
    from huggingface_hub import HfFileSystem
    os.nice(10)
    enc, fs = tiktoken.get_encoding("gpt2"), HfFileSystem()
    while True:
        idx = shard_index()
        pos = position()
        delete_consumed(idx, pos)
        end = idx["shards"][-1]["start"] + idx["shards"][-1]["len"]
        free = shutil.disk_usage(SHARD_DIR).free
        exhausted = idx["cursor"]["parquet"] >= N_PARQUET
        if end - pos < AHEAD and not exhausted and not in_blackout():
            if free - CHUNK_BYTES >= MIN_FREE + CKPT_RESERVE:
                write_chunk(idx, enc, fs)
                continue
            log(kind="wait_disk", free_gb=free / 2**30, ahead=end - pos)
        if once:
            return
        time.sleep(300)


if __name__ == "__main__":
    {"migrate": migrate, "rotate": rotate, "once": lambda: rotate(once=True)}[sys.argv[1]]()
