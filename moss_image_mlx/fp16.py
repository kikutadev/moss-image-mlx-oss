"""Reproduce KBlueLeaf's c=1/16 SFT residual fold, with stock norm epsilon.

Source: https://huggingface.co/KBlueLeaf/MOSS-Image-FP16-fixed
No torch or GPU required. Stream chunks, preserve source shards and index.
Only output to a new directory; do not overwrite a checkpoint.
"""
import argparse
import json
import math
from pathlib import Path
import shutil
import tempfile

import numpy as np


def scale_for(name, dim, start, stop, shape):
    if name.startswith(("video_embedder.", "text_embedder.proj.")) or (
        name.startswith("text_embedder.blocks.") and
        name.split(".")[-2] in ("proj", "ffn_down")
    ):
        return np.float32(1 / 16)
    if name.startswith("shared_block_modulation."):
        if shape[0] != 6 * dim:
            raise ValueError(f"Unexpected modulation shape: {name} {shape}")
        row_width = math.prod(shape[1:])
        rows = np.arange(start, stop, dtype=np.int64) // row_width
        groups = rows // dim
        return np.where((groups == 2) | (groups == 5), np.float32(1 / 16), np.float32(1))
    return np.float32(1)


def convert(source, dest, chunk=2**20):
    source, dest = Path(source).resolve(), Path(dest).resolve()
    if dest.exists() or not dest.parent.is_dir():
        raise ValueError("Destination must be a new directory under an existing parent")
    config = json.loads((source / "config.json").read_text())
    dim = config["dim"]
    shards = sorted(source.glob("*.safetensors"))
    if not shards:
        raise ValueError("No source shards")
    if shutil.disk_usage(dest.parent).free < sum(p.stat().st_size for p in shards) + 2**30:
        raise OSError("Insufficient disk space")
    totals = dict(elements=0, scaled_elements=0, underflow_to_zero=0,
                  scaled_underflow_to_zero=0, subnormal=0, scaled_subnormal=0,
                  overflow=0, changed_after_inverse_scale=0)
    if chunk <= 0:
        raise ValueError("Chunk size must be positive")
    names = {}
    with tempfile.TemporaryDirectory(prefix=".fp16-convert-", dir=dest.parent) as tmp:
        tmp = Path(tmp)
        for path in shards:
            with path.open("rb") as f:
                n = int.from_bytes(f.read(8), "little")
                if not 0 < n <= 100_000_000 or n + 8 > path.stat().st_size:
                    raise ValueError(f"Invalid safetensors header: {path.name}")
                header = json.loads(f.read(n))
                # F32 rope bands are a derived constant, not a weight.
                out_header = {k: (dict(v, dtype="F16") if k != "__metadata__" and
                              v["dtype"] == "BF16" else v) for k, v in header.items()}
                encoded = json.dumps(out_header, separators=(",", ":")).encode()
                encoded += b" " * (-len(encoded) % 8)
                with (tmp / path.name).open("wb") as out:
                    out.write(len(encoded).to_bytes(8, "little"))
                    out.write(encoded)
                    entries = sorted(((k, v) for k, v in header.items() if k != "__metadata__"),
                                     key=lambda item: item[1]["data_offsets"][0])
                    cursor = 0
                    for name, entry in entries:
                        if name in names:
                            raise ValueError(f"Duplicate tensor: {name}")
                        names[name] = path.name
                        start, end = entry["data_offsets"]
                        shape = entry["shape"]
                        count = math.prod(shape)
                        if start != cursor or end < start:
                            raise ValueError(f"Non-contiguous offsets: {name}")
                        cursor = end
                        if name == "rope.bands" and entry["dtype"] == "F32":
                            if end-start != 4*count:
                                raise ValueError(name)
                            data = f.read(end-start)
                            if len(data) != end-start:
                                raise EOFError(name)
                            out.write(data)
                            continue
                        if entry["dtype"] != "BF16" or end-start != 2*count:
                            raise ValueError(f"Unexpected source tensor: {name}")
                        for i in range(0, count, chunk):
                            size = min(chunk, count-i)
                            bits = np.frombuffer(f.read(size*2), dtype="<u2")
                            if len(bits) != size:
                                raise EOFError(name)
                            x = (bits.astype(np.uint32) << 16).view(np.float32)
                            if not np.isfinite(x).all():
                                raise ValueError(f"Non-finite input: {name}")
                            scale = scale_for(name, dim, i, i+size, shape)
                            y = x * scale
                            with np.errstate(over="ignore", under="ignore"):
                                h = y.astype("<f2")
                            zero = (x != 0) & (h == 0)
                            sub = (h != 0) & (np.abs(h) < np.finfo(np.float16).tiny)
                            scaled = np.broadcast_to(scale != 1, x.shape)
                            overflow = ~np.isfinite(h)
                            totals["elements"] += size
                            totals["scaled_elements"] += int(np.count_nonzero(scaled))
                            totals["underflow_to_zero"] += int(np.count_nonzero(zero))
                            totals["scaled_underflow_to_zero"] += int(np.count_nonzero(zero & scaled))
                            totals["subnormal"] += int(np.count_nonzero(sub))
                            totals["scaled_subnormal"] += int(np.count_nonzero(sub & scaled))
                            totals["overflow"] += int(np.count_nonzero(overflow))
                            totals["changed_after_inverse_scale"] += int(np.count_nonzero(h.astype(np.float32) / scale != x))
                            if overflow.any():
                                raise ValueError(f"FP16 overflow: {name}")
                            out.write(h.tobytes())
                    if f.read(1):
                        raise ValueError(f"Trailing bytes: {path}")
            print(path.name, "converted", flush=True)
        index = source / "diffusion_pytorch_model.safetensors.index.json"
        if index.is_file():
            expected = json.loads(index.read_text())["weight_map"]
            if expected != names:
                raise ValueError("Index and tensors disagree")
            shutil.copyfile(index, tmp / index.name)
        shutil.copyfile(source / "config.json", tmp / "config.json")
        report = dict(source_revision=source.parent.name, scale=1/16, norm_eps=1e-6,
                      tensors=len(names), **totals)
        (tmp / "fp16_conversion.json").write_text(json.dumps(report, indent=2)+"\n")
        tmp.rename(dest)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(prog="moss-mlx-fp16", description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    a = p.parse_args(argv)
    try:
        print(json.dumps(convert(a.source.expanduser(), a.destination.expanduser()), indent=2))
    except (OSError, ValueError, KeyError) as exc:
        p.exit(1, f"moss-mlx-fp16: {exc}\n")


if __name__ == "__main__":
    main()
