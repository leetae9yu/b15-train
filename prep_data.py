"""Tokenize FineWeb-Edu sample-10BT with the GPT-2 tokenizer into data/train.bin and data/val.bin.

Shards are processed in order and deleted after use; data/prep_state.json records finished shards
so a restart resumes at the next shard (a partly written shard is truncated back first).
val.bin is the first VAL_TOKENS tokens of whole documents of shard 0; documents never straddle files.
Stops when train reaches TARGET tokens or free disk would drop below MIN_FREE.
"""
import json, os, shutil, sys
import numpy as np, pyarrow.parquet as pq, tiktoken
from huggingface_hub import hf_hub_download

TARGET = int(sys.argv[1]) if len(sys.argv) > 1 else 6_000_000_000
VAL_TOKENS = 2_000_000
MIN_FREE = 8 * 2**30  # keep >=5GB after a 2GB shard download plus margin
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
STATE = os.path.join(OUT, "prep_state.json")
os.makedirs(OUT, exist_ok=True)
enc = tiktoken.get_encoding("gpt2")
st = json.load(open(STATE)) if os.path.exists(STATE) else {}
done: list[int] = list(st.get("done", []))
nt: int = int(st.get("train", 0))
nv: int = int(st.get("val", 0))
mode = "r+b" if os.path.exists(f"{OUT}/train.bin") else "wb"
train = open(f"{OUT}/train.bin", mode)
train.truncate(nt * 2)
train.seek(nt * 2)
for shard in range(14):
    if shard in done:
        continue
    if nt >= TARGET:
        break
    if shutil.disk_usage(OUT).free < MIN_FREE:
        print(f"PREP_STOP_DISK train={nt}", flush=True)
        break
    path = hf_hub_download("HuggingFaceFW/fineweb-edu", f"sample/10BT/{shard:03d}_00000.parquet",
                           repo_type="dataset", cache_dir=os.path.join(OUT, "hf"))
    pf = pq.ParquetFile(path)
    val = open(f"{OUT}/val.bin", "wb") if shard == 0 else None
    for rg in range(pf.num_row_groups):
        texts = pf.read_row_group(rg, columns=["text"]).column("text").to_pylist()
        for ids in enc.encode_ordinary_batch(texts, num_threads=4):
            arr = np.array(ids + [enc.eot_token], dtype=np.uint16)
            if val is not None and nv < VAL_TOKENS:
                val.write(arr.tobytes()); nv += len(arr)
            else:
                train.write(arr.tobytes()); nt += len(arr)
        if nt >= TARGET:
            break
    if val is not None:
        val.close()
    train.flush()
    os.fsync(train.fileno())
    shutil.rmtree(os.path.join(OUT, "hf"))
    done.append(shard)
    json.dump({"done": done, "train": nt, "val": nv}, open(STATE, "w"))
    print(f"shard {shard} done train={nt} val={nv} free_gb={shutil.disk_usage(OUT).free/2**30:.1f}", flush=True)
train.close()
print(f"PREP_DONE train={nt} val={nv} free_gb={shutil.disk_usage(OUT).free/2**30:.1f}", flush=True)
