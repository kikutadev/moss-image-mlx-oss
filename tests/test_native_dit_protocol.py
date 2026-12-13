"""CPU-side binary protocol and branch semantics; not a GPU qualification."""
import sys
import mlx.core as mx
from moss_image_mlx.native_dit import NativeDiT

def test_native_protocol(tmp_path,monkeypatch):
    import moss_image_mlx.native_dit as native
    # A protocol-only peer verifies exact payload sizes and per-branch skip masks.
    script=tmp_path/"peer.py"
    script.write_text("""import struct,sys
import numpy as np
cap,im=map(int,sys.argv[-2:])
r,w=sys.stdin.buffer,sys.stdout.buffer
assert len(r.read(2*65536*2))==2*65536*2
w.write(b'MOSSDIT1');w.flush()
while True:
    header=r.read(16)
    if not header:break
    n,skip=struct.unpack('<QQ',header)
    assert im<=n<=cap
    sizes=(n*3072*2,6*3072*2,2*3072*2,n*128*2,n*128*2)
    for size in sizes:assert len(r.read(size))==size
    value=0x3f80 if skip==0 else 0x4000
    w.write(struct.pack('<H',value)*(im*128));w.flush()
""")
    build=tmp_path/".build";build.mkdir()
    binary=build/"moss-dit"
    binary.write_text("#!/bin/sh\nexec "+str(sys.executable)+" "+str(script)+' "$@"\n')
    binary.chmod(0o755)
    obj=NativeDiT.__new__(NativeDiT)
    obj.root=tmp_path;obj.binary=binary;obj._directory=tmp_path;obj._process=None;obj._capacity=None
    monkeypatch.setattr(native,"tables",lambda:(mx.zeros((65536,),mx.bfloat16),mx.zeros((65536,),mx.bfloat16)))
    def begin(latents,t,context,prepared,mod):
        n=latents.shape[-2]*latents.shape[-1]+context.shape[1]
        z=lambda shape:mx.zeros(shape,mx.bfloat16)
        return z((1,n,3072)),(z((1,n,1,128)),z((1,n,1,128))),z((1,6,3072)),z((1,2,3072)),False
    obj._begin=begin
    z=mx.zeros((1,128,2,3))
    pos=mx.zeros((1,7,4096),mx.bfloat16);neg=mx.zeros((1,3,4096),mx.bfloat16)
    try:
        a,b=obj.predict_branches(z,1.0,[(pos,(),None),(neg,(22,),None)])
        assert a.shape==b.shape==z.shape
        assert mx.all(a==1).item() and mx.all(b==2).item()
        proc=obj._process
        c=obj.predict_branches(z,.5,[(neg,(22,),None)])[0]
        assert obj._process is proc
        assert mx.all(c==2).item()
    finally:
        obj.close()
    assert proc.poll()==0
