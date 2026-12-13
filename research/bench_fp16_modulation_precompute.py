"""Compare serial and batched FP32 conditioning precomputation on CPU."""
import argparse
import json
from pathlib import Path
import statistics
import time

import mlx.core as mx
import numpy as np

from bench_fp16_fixed import precompute_fp32_modulation
from moss_image_mlx.scheduler import timesteps_for, sigmas_for


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("original",type=Path)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():
        p.error("Choose a new report path")
    mx.set_default_device(mx.cpu)
    cfg=json.loads((a.original/"config.json").read_text())
    ts=timesteps_for(sigmas_for(50,5.))
    tables={}
    timings={"serial":[],"batched":[]}
    for name in ("serial","batched","batched","serial"):
        mx.clear_cache()
        start=time.perf_counter()
        table=precompute_fp32_modulation(a.original,cfg,ts,batched=name=="batched")
        mx.eval([v for pair in table.values() for v in pair])
        timings[name].append(time.perf_counter()-start)
        arrays=np.concatenate([np.concatenate([np.array(x).ravel() for x in pair])
                               for pair in table.values()])
        if name in tables and not np.array_equal(tables[name],arrays):
            raise RuntimeError(f"Non-reproducible result: {name}")
        tables[name]=arrays
        del table
    x,y=tables["serial"],tables["batched"]
    delta=x.astype(np.float64)-y.astype(np.float64)
    report=dict(device="CPU",schedule_steps=50,timings_s=timings,
                median_s={k:statistics.median(v) for k,v in timings.items()},
                table_bytes=x.nbytes,values=x.size,mismatches=int(np.count_nonzero(x!=y)),
                max_abs=float(np.abs(delta).max()),rmse=float(np.sqrt(np.mean(delta**2))),
                finite=bool(np.isfinite(y).all()))
    a.output.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
