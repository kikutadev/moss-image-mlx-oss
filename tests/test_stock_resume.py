import sys
from pathlib import Path
import mlx.core as mx
import pytest
from moss_image_mlx.pipeline import MOSSImagePipeline,Request,_sample
from moss_image_mlx.dit import MOSSImageTransformer
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"research"))
from stock_resume import sample,save,load

def test_default_dtype_token_attention_constructor(tmp_path):
    pipe=MOSSImagePipeline(tmp_path,cache_dir=False,token_attention=True,map_dit=True)
    assert pipe.token_attention
    with pytest.raises(ValueError):
        MOSSImagePipeline(tmp_path,cache_dir=False,token_attention=True,dit_dtype=mx.float32)

def test_vae_cache_budget(tmp_path):
    assert MOSSImagePipeline(tmp_path,cache_dir=False).vae_cache_mib==256
    assert MOSSImagePipeline(tmp_path,cache_dir=False,vae_cache_mib=1024).vae_cache_mib==1024
    with pytest.raises(ValueError):
        MOSSImagePipeline(tmp_path,cache_dir=False,vae_cache_mib=-1)

@pytest.mark.parametrize("reuse",[False,True])
def test_checkpoint_schedule_exact(tmp_path,reuse):
    mx.random.seed(19)
    m=MOSSImageTransformer(dim=128,ffn_dim=256,num_heads=4,num_layers=3,text_dim=64)
    m.set_dtype(mx.bfloat16)
    pos=mx.random.normal((1,9,64)).astype(mx.bfloat16)
    neg=mx.random.normal((1,3,64)).astype(mx.bfloat16)
    z=mx.random.normal((1,128,4,6))
    req=Request("test",height=64,width=96,steps=4,uncond_skip_layers=[1])
    ref=_sample(m,req,pos,neg,z,None,reuse_conditioning=reuse)
    path=tmp_path/"resume.npz";key={"test":True};steps=[]
    def complete(i,n,latent):
        steps.append(1)
        save(path,key,latent,steps,{"combined":1})
        if i==1:raise InterruptedError
    with pytest.raises(InterruptedError):
        sample(m,req,pos,neg,z,reuse=reuse,completed=complete)
    state,done,_=load(path,key)
    actual=sample(m,req,pos,neg,state,reuse=reuse,start=len(done))
    assert mx.array_equal(ref,actual).item()
    with pytest.raises(ValueError):
        load(path,{"test":False})
