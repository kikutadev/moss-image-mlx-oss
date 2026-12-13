"""Layer-streamed original BF16 text encoder, with identical unpadded prefill.

Load one decoder layer for all requested prompts, evaluate, and release its
weights. Embedding lookup reads only requested rows. No altered checkpoint or
quantization, no persistent duplicate weight storage.
"""
from pathlib import Path
import json
import numpy as np
import mlx.core as mx
from mlx_lm.models.qwen3_5 import DecoderLayer, TextModelArgs
from mlx_lm.models.base import create_attention_mask, create_ssm_mask
from .text_encoder import TextEncoder, OffsetRMSNorm, _use_reference_layer, sanitize, MAX_TOKENS

class BF16Checkpoint:
    def __init__(self, directory):
        self.directory=Path(directory)
        self.entries={}
        for path in sorted(self.directory.glob("*.safetensors")):
            with path.open("rb") as f:
                size=int.from_bytes(f.read(8),"little")
                header=json.loads(f.read(size))
            for name,entry in header.items():
                if name.startswith("language_model."):
                    if entry["dtype"]!="BF16":
                        raise ValueError(f"Original BF16 checkpoint required: {name}")
                    start,end=entry["data_offsets"]
                    if end-start!=2*np.prod(entry["shape"]):
                        raise ValueError(f"Invalid BF16 tensor size: {name}")
                    self.entries[name]=(path,8+size+start,tuple(entry["shape"]))
        if not self.entries:
            raise ValueError("Original OpenMOSS checkpoint required")

    def read(self,name,rows=None):
        path,offset,shape=self.entries[name]
        if rows is not None:
            mapped=np.memmap(path,mode="r",dtype="<u2",offset=offset,shape=shape)
            data=np.asarray(mapped[rows])
        else:
            with path.open("rb") as f:
                f.seek(offset)
                data=np.fromfile(f,dtype="<u2",count=int(np.prod(shape))).reshape(shape)
        return mx.array(data).view(mx.bfloat16)

    def layer(self,index):
        prefix=f"language_model.layers.{index}."
        weights=sanitize({name:self.read(name) for name in self.entries if name.startswith(prefix)})
        return [(name.removeprefix(f"layers.{index}."),value) for name,value in weights.items()]

class StreamedTextEncoder:
    token_ids=TextEncoder.token_ids

    def __init__(self,text_encoder_dir,tokenizer_dir):
        from transformers import AutoTokenizer
        config=json.loads((Path(text_encoder_dir)/"config.json").read_text())
        if config.get("moss_image_mlx"):
            raise ValueError("Streaming supports original OpenMOSS BF16 weights only")
        self.args=TextModelArgs.from_dict(config["text_config"])
        self.weights=BF16Checkpoint(text_encoder_dir)
        self.tokenizer=AutoTokenizer.from_pretrained(str(tokenizer_dir))

    def encode_many(self,prompts,max_tokens=MAX_TOKENS):
        if not prompts:return []
        xs=[self.weights.read("language_model.embed_tokens.weight",self.token_ids(p,max_tokens))[None] for p in prompts]
        mx.eval(*xs)
        masks=[(create_ssm_mask(x,None),create_attention_mask(x,None)) for x in xs]
        for i in range(self.args.num_hidden_layers):
            layer=DecoderLayer(self.args,i)
            _use_reference_layer(layer,self.args)
            layer.load_weights(self.weights.layer(i),strict=True)
            layer.eval()
            xs=[layer(x,mask=mask[0 if layer.is_linear else 1],cache=None) for x,mask in zip(xs,masks)]
            mx.eval(*xs)
            del layer
            # Do not retain a full encoder's worth of differently sized free buffers.
            mx.clear_cache()
        norm=OffsetRMSNorm(self.args.hidden_size,self.args.rms_norm_eps)
        weight=sanitize({"language_model.norm.weight":self.weights.read("language_model.norm.weight")})["norm.weight"]
        norm.load_weights([("weight",weight)],strict=True)
        xs=[norm(x) for x in xs]
        mx.eval(*xs)
        return xs

    def encode(self,prompt,max_tokens=MAX_TOKENS):
        return self.encode_many([prompt],max_tokens)[0]
