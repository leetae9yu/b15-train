"""Memory guard: run a command, poll every 1s, kill it on low memory or swap growth.

Usage: guard.py <log_prefix> -- <cmd...>
Writes <log_prefix>.guard.log (1 line/s) and prints GUARD_RESULT=<ok|OOM-guard|exit:N>.
"""
import os, signal, subprocess, sys, time
import psutil

# A side job (an eval next to training) may ask for a higher floor so it dies first; never lower than 3GB.
MIN_AVAIL = max(3.0, float(os.environ.get("GUARD_MIN_AVAIL_GB", "3"))) * 1024**3
MAX_SWAP_GROWTH = 1 * 1024**3
WALL_LIMIT_SECONDS = int(os.environ.get("GUARD_WALL_SECONDS", "600"))

prefix = sys.argv[1]
cmd = sys.argv[sys.argv.index("--") + 1:]
settle_deadline = time.time() + 120
while psutil.virtual_memory().available < 15 * 1024**3 and time.time() < settle_deadline:
    time.sleep(1)
baseline_avail = psutil.virtual_memory().available
swap0 = psutil.swap_memory().used
proc = subprocess.Popen(cmd, start_new_session=True)
t0 = time.time()
result = None
min_avail, max_swap = 1 << 62, 0
with open(prefix + ".guard.log", "w") as log:
    log.write(f"baseline avail={baseline_avail/2**30:.2f}G\n")
    while proc.poll() is None:
        vm, sw = psutil.virtual_memory(), psutil.swap_memory()
        min_avail = min(min_avail, vm.available)
        max_swap = max(max_swap, sw.used - swap0)
        log.write(f"{time.time()-t0:.0f}s avail={vm.available/2**30:.2f}G swap_growth={(sw.used-swap0)/2**30:.2f}G\n")
        log.flush()
        reason = None
        if vm.available < MIN_AVAIL:
            reason = "avail<3GB"
        elif sw.used - swap0 > MAX_SWAP_GROWTH:
            reason = "swap+1GB"
        elif time.time() - t0 > WALL_LIMIT_SECONDS:
            reason = "wall>limit"
        if reason:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            result = "OOM-guard" if reason != "wall>limit" else "timeout"
            log.write(f"KILL {reason}\n")
            break
        time.sleep(1)
if result is None:
    result = "ok" if proc.returncode == 0 else f"exit:{proc.returncode}"
print(f"GUARD_RESULT={result} min_avail_gb={min_avail/2**30:.2f} max_swap_growth_gb={max_swap/2**30:.2f}", flush=True)
