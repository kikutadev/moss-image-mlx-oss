"""Compare original resident encoder to layer streaming in separate processes."""
import argparse, hashlib, json, time
from pathlib import Path
import mlx.core as mx
import numpy as np
from moss_image_mlx.text_encoder import TextEncoder
from moss_image_mlx.stream_text import StreamedTextEncoder

def main():
    p=argparse.ArgumentParser()
    p.add_argument("model_dir",type=Path)
    p.add_argument("mode",choices=["resident","stream"])
    p.add_argument("--long",action="store_true")
    a=p.parse_args()
    prompts=['A vintage bookstore poster. Large text at top reads "HELLO WORLD". A small red book below.','']
    if a.long: prompts.append("A typography layout with " + "a small red book and a blue sign, " * 30)
    mx.reset_peak_memory()
    t=time.perf_counter()
    cls=StreamedTextEncoder if a.mode=="stream" else TextEncoder
    enc=cls(a.model_dir/"text_encoder",a.model_dir/"tokenizer")
    load=time.perf_counter()-t
    q=time.perf_counter()
    outputs=enc.encode_many(prompts) if a.mode=="stream" else [enc.encode(x) for x in prompts]
    mx.eval(*outputs)
    print(json.dumps(dict(mode=a.mode,device=mx.device_info()["device_name"],mlx=mx.__version__,load_s=load,encode_s=time.perf_counter()-q,total_s=time.perf_counter()-t,peak_mlx_bytes=mx.get_peak_memory(),tokens=[x.shape[1] for x in outputs],sha256=[hashlib.sha256(np.array(x.view(mx.uint16)).tobytes()).hexdigest() for x in outputs]),indent=2))
if __name__=="__main__":main()
