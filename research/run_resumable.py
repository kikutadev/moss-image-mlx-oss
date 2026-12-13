"""Continue exact stock checkpoints after recoverable GPU command failures.

Existing attempts are retained; stop on a repeated failure with no progress.
Run only after the GPU has recovered from a hang.
"""
import json,re,subprocess,sys,time
import numpy as np
from pathlib import Path

def completed_steps(checkpoint):
    if not checkpoint.exists():return 0
    with np.load(checkpoint,allow_pickle=False) as f:
        return len(json.loads(str(f["metadata"]))["steps"])

def main(prefix,cmd,continuing=False):
    prefix=Path(prefix)
    result=Path(str(prefix)+".json")
    checkpoint=Path(str(prefix)+".npz")
    durations=[]
    if continuing:
        if not checkpoint.is_file() or (result.exists() and result.stat().st_size):
            raise ValueError("Continuation requires an incomplete run with a checkpoint")
        for attempt in range(1,6):
            log=Path(f"{prefix}.attempt{attempt}.time")
            if not log.exists():break
            match=re.search(r"(?m)^\s*(\d+(?:\.\d+)?) real\s",log.read_text(errors="replace"))
            if not match:raise ValueError("Missing previous attempt timing")
            durations.append(float(match[1]))
    elif result.exists() or checkpoint.exists():
        raise ValueError("Use a fresh output prefix for a new benchmark")
    for attempt in range(len(durations)+1,6):
        before=completed_steps(checkpoint)
        log=Path(f"{prefix}.attempt{attempt}.time")
        t=time.perf_counter()
        with result.open("w") as out,log.open("w") as err:
            proc=subprocess.run(["/usr/bin/time","-l",*cmd,"--checkpoint",str(checkpoint)],stdout=out,stderr=err)
        durations.append(time.perf_counter()-t)
        if proc.returncode==0:
            d=json.loads(result.read_text())
            d["attempt_wall_s"]=durations
            d["total_process_wall_s"]=sum(durations)
            d["retry_count"]=attempt-1
            result.write_text(json.dumps(d,indent=2)+"\n")
            checkpoint.unlink(missing_ok=True)
            return 0
        reason=log.read_text(errors="replace")
        if not checkpoint.exists() or not any(s in reason for s in ("Impacting Interactivity","kIOGPUCommandBufferCallbackErrorHang")):
            return proc.returncode or 1
        if completed_steps(checkpoint)<=before:
            print(f"{prefix.name}: no forward progress; stopping retry",file=sys.stderr,flush=True)
            return proc.returncode or 1
        print(f"{prefix.name}: recoverable GPU command failure; exact checkpoint retained at step {completed_steps(checkpoint)}",file=sys.stderr,flush=True)
    return 1

if __name__=="__main__":
    args=sys.argv[1:]
    continuing=bool(args and args[0]=="--continue")
    if continuing:args=args[1:]
    raise SystemExit(main(args[0],args[1:],continuing))
