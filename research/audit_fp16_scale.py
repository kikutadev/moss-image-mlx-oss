"""Audit FP16 power-of-two residual scale candidates on the actual SFT weights.

Only residual writers are affected by the choice of scale. Accumulate exact
BF16 bit-pattern histograms on those tensors, then evaluate FP16 cast loss
in original units, with and without hypothetical flushing of subnormals.
No GPU or derived checkpoint needed. Activation headroom is conditional
on the given residual magnitude, not a measured maximum.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from moss_image_mlx.fp16 import scale_for


def histograms(source, dim):
    groups = {}
    for path in sorted(source.glob("*.safetensors")):
        with path.open("rb") as f:
            length = int.from_bytes(f.read(8), "little")
            header = json.loads(f.read(length))
            for name, entry in header.items():
                if name == "__metadata__" or entry["dtype"] != "BF16":
                    continue
                shape = entry["shape"]
                count = int(np.prod(shape))
                # Skip ordinary weights; only inspect tensors with folded rows.
                if not name.startswith("shared_block_modulation.") and scale_for(name, dim, 0, 1, shape) == 1:
                    continue
                start, end = entry["data_offsets"]
                raw = np.memmap(path, mode="r", dtype="<u2", offset=8+length+start, shape=(count,))
                hist = np.zeros(65536, np.int64)
                for i in range(0, count, 2**20):
                    j = min(i+2**20,count)
                    mask = scale_for(name, dim, i,j,shape) != 1
                    if np.ndim(mask) == 0:
                        if not mask:
                            continue
                        bits = raw[i:j]
                    else:
                        bits = raw[i:j][mask]
                    hist += np.bincount(bits,minlength=65536)
                del raw
                group = "gates" if name.startswith("shared_block_modulation.") else (
                    "text_refiner" if name.startswith("text_embedder.blocks.") else "inputs")
                groups.setdefault(group,np.zeros(65536,np.int64))
                groups[group] += hist
    return groups


def metrics(hist, scale):
    bits = np.flatnonzero(hist)
    x = (bits.astype(np.uint32)<<16).view(np.float32)
    counts = hist[bits]
    y = x*scale
    with np.errstate(over="ignore",under="ignore"):
        fp = y.astype(np.float16)
    restored = fp.astype(np.float64)/scale
    sub = (fp!=0)&(np.abs(fp)<np.finfo(np.float16).tiny)
    zero = (x!=0)&(fp==0)
    ref = x.astype(np.float64)
    energy = np.dot(counts,ref**2)
    e = restored-ref
    ftz = np.where(sub,0,restored)-ref
    return dict(elements=int(counts.sum()), zero=int(counts[zero].sum()),
                subnormal=int(counts[sub].sum()), changed=int(counts[e!=0].sum()),
                overflow=int(counts[~np.isfinite(fp)].sum()),
                relative_l2=float(np.sqrt(np.dot(counts,e**2)/energy)),
                hypothetical_ftz_relative_l2=float(np.sqrt(np.dot(counts,ftz**2)/energy)),
                max_abs_error=float(np.abs(e).max()))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    cfg=json.loads((a.source/"config.json").read_text())
    h=histograms(a.source,cfg["dim"])
    h["all"]=sum(h.values())
    result={}
    for power in (0,1,2,3,4,5):
        scale=2.**-power
        result[str(power)] = dict(scale=scale, original_units_limit=65504/scale,
            nominal_headroom_at_62000=65504/scale/62000,
            groups={k:metrics(v,scale) for k,v in h.items()})
    report=dict(source_revision=a.source.parent.name, residual_magnitude_assumed=62000, results=result,
                note="Only residual writers. FTZ is a worst-case hypothetical, not an observed device behavior. No proof of safe activations.")
    a.output.write_text(json.dumps(report,indent=2)+"\n")
    for power,r in result.items():
        print(power,r["original_units_limit"],r["groups"]["all"],flush=True)

if __name__=="__main__":
    main()
