"""File-backed original BF16 DiT weights via MLX's zero-copy DLPack import.
FP16 is accepted only with an explicit experimental weight_dtype argument.

Each tensor is mapped with a page-aligned file offset, then sliced to its exact
16-bit data range. Tensor views retain their DLPack owner and never convert weights.
MAP_PRIVATE (NumPy mode 'c') prevents model writes from touching the file.
Requires MLX with zero-copy CPU DLPack support on unified memory.
"""
import json
from pathlib import Path
import math
import mmap
import numpy as np
import mlx.core as mx
from .dit import MOSSImageTransformer


def mapped_weights(directory, *, weight_dtype=mx.bfloat16):
    dtype_name = {mx.bfloat16: "BF16", mx.float16: "F16"}.get(weight_dtype)
    if dtype_name is None:
        raise ValueError("Mapped DiT supports BF16 or explicit FP16")
    weights={}
    for path in sorted(Path(directory).glob("*.safetensors")):
        size=path.stat().st_size
        with path.open("rb") as f:
            header_size=int.from_bytes(f.read(8),"little")
            if not 0<header_size<=100_000_000 or header_size+8>size:
                raise ValueError("Invalid safetensors header")
            header=json.loads(f.read(header_size))
        if size%2:
            raise ValueError("Expected even 16-bit shard size")
        for name,entry in header.items():
            if name in ("__metadata__","rope.bands"):
                continue
            if entry["dtype"] != dtype_name:
                raise ValueError(f"Mapped DiT requires {dtype_name} weights")
            start,end=entry["data_offsets"]
            start+=8+header_size;end+=8+header_size
            shape=entry["shape"]
            if not (0<=start<=end<=size and start%2==0 and end-start==2*math.prod(shape)):
                raise ValueError(f"Invalid tensor bounds: {name}")
            if name in weights:
                raise ValueError(f"Duplicate tensor: {name}")
            # Individual page-aligned ranges avoid >2^31 element shard dimensions.
            begin=start//mmap.PAGESIZE*mmap.PAGESIZE
            mapped=np.memmap(path,mode="c",dtype="<u2",offset=begin,shape=((end-begin)//2,))
            # Explicitly disallow silent copies.
            base=mx.from_dlpack(mapped,copy=False)
            weights[name]=base[(start-begin)//2:].view(weight_dtype).reshape(shape)
    return MOSSImageTransformer.sanitize(weights)


def load_mapped_transformer(directory, *, weight_dtype=mx.bfloat16):
    directory=Path(directory)
    config=json.loads((directory/"config.json").read_text())
    if config.get("moss_image_mlx"):
        raise ValueError("Mapped DiT requires a non-exported diffusers-layout checkpoint")
    keys=("dim","ffn_dim","num_heads","num_layers","text_dim","freq_dim","latent_channels","rope_base")
    model=MOSSImageTransformer(**{k:config[k] for k in keys if k in config})
    model.load_weights(list(mapped_weights(directory, weight_dtype=weight_dtype).items()),strict=True)
    mx.eval(model.parameters())
    return model
