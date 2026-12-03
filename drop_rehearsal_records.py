"""Move rehearsal records out of the stage record files, once, before the main run continues.

The rehearsal wrote to the same results/<stage>.jsonl files as the main run and left "done" and
stage-end records behind. run_main.py reads those records to decide whether a stage is finished
and whether its stage-end eval has run, so they must not be mixed with the main run's.

Usage: drop_rehearsal_records.py <main run start, epoch seconds> [--apply]
Records older than the start go to results/rehearsal/<stage>.jsonl; a record without a time
(the supervisor's stage-end marker) follows the record before it. Without --apply it only reports.
"""
import json, os, sys
from common import ROOT

STAGES = ["s100", "b300", "m700", "p15w"]


def split(lines, start):
    old, new, is_old = [], [], True
    for line in lines:
        t = json.loads(line).get("time")
        if t is not None:
            is_old = t < start
        (old if is_old else new).append(line)
    return old, new


def main():
    start, apply = float(sys.argv[1]), "--apply" in sys.argv
    for tag in STAGES:
        path = os.path.join(ROOT, "results", f"{tag}.jsonl")
        if not os.path.exists(path):
            continue
        old, new = split(open(path).readlines(), start)
        print(f"{tag}: {len(old)} rehearsal records, {len(new)} main-run records")
        if apply and old:
            os.makedirs(os.path.join(ROOT, "results", "rehearsal"), exist_ok=True)
            with open(os.path.join(ROOT, "results", "rehearsal", f"{tag}.jsonl"), "a") as f:
                f.writelines(old)
            tmp = path + ".tmp"
            with open(tmp, "w") as f:
                f.writelines(new)
            os.replace(tmp, path)
            if not new:
                os.remove(path)


if __name__ == "__main__":
    main()
