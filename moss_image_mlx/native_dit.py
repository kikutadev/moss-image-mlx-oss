"""Experimental persistent native Metal DiT blocks/head, MLX conditioning and Euler.

One subprocess per image size, shared across unpadded positive/negative/SLG
branches. The original checkpoint is mmap'd once in the native process.
Binary pipes are deliberately simple, with bounded payloads and explicit EOF.
The copies across the process boundary are measured, not called zero-copy.
"""
import subprocess
import struct
from pathlib import Path
import numpy as np
import mlx.core as mx
from .stream_dit import StreamedDiT
from .metal_ffn import tables

class NativeDiT(StreamedDiT):
    def __init__(self,directory,native_root):
        super().__init__(directory)
        if (self.config["dim"],self.config["ffn_dim"],self.config["num_heads"],self.config["num_layers"],self.config["latent_channels"])!=(3072,8192,24,42,128):
            raise ValueError("Native DiT requires the original 42-layer MOSS SFT/Base architecture")
        self.root=Path(native_root).resolve()
        self.binary=self.root/".build"/"moss-dit"
        if not self.binary.is_file():
            raise FileNotFoundError(f"Build the native executable first: {self.binary}")
        self._process=None
        self._capacity=None

    def _write(self,arr):
        self._process.stdin.write(memoryview(np.ascontiguousarray(np.array(arr.view(mx.uint16)))).cast("B"))

    def _start(self,capacity,image_tokens):
        self.close()
        self._process=subprocess.Popen([str(self.binary),"--serve",str(self._directory.resolve()),str(capacity),str(image_tokens)],cwd=self.root,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
        self._capacity=(capacity,image_tokens)
        try:
            gt,ht=tables()
            self._write(gt);self._write(ht);self._process.stdin.flush()
            if self._process.stdout.read(8)!=b"MOSSDIT1":
                raise RuntimeError("Native DiT handshake failed")
        except BaseException:
            self.close()
            raise

    def predict_branches(self,latents,timestep,branches,modulation=None):
        if getattr(self,"precise",False):
            raise ValueError("Native DiT supports original BF16 only")
        image_tokens=latents.shape[-2]*latents.shape[-1]
        capacity=image_tokens+max(c.shape[1] for c,_,_ in branches)
        if self._capacity is None or self._capacity[0]<capacity or self._capacity[1]!=image_tokens or self._process.poll() is not None:
            self._start(capacity,image_tokens)
        out=[]
        try:
            for context,skip,prepared in branches:
                x,(sn,cs),mod,head,_=self._begin(latents,timestep,context,prepared,modulation)
                mx.eval(x,sn,cs,mod,head)
                mask=sum(1<<i for i in set(skip or ()))
                self._process.stdin.write(struct.pack("<QQ",x.shape[1],mask))
                for arr in (x,mod,head,sn,cs):self._write(arr)
                self._process.stdin.flush()
                data=self._process.stdout.read(image_tokens*128*2)
                if len(data)!=image_tokens*128*2:
                    raise RuntimeError("Native DiT returned a truncated velocity")
                velocity=mx.array(np.frombuffer(data,dtype="<u2").copy()).view(mx.bfloat16)
                velocity=velocity.reshape(1,image_tokens,128).transpose(0,2,1).reshape(latents.shape)
                mx.eval(velocity);out.append(velocity)
        except BaseException:
            self.close()
            raise
        return out

    def close(self):
        proc=self._process
        self._process=None;self._capacity=None
        if proc is None:return
        try:
            if proc.stdin:proc.stdin.close()
        except BrokenPipeError:pass
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:proc.wait(timeout=5)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
        finally:
            if proc.stdout:proc.stdout.close()
    def __del__(self):
        if getattr(self,"_process",None) is not None:
            self.close()
