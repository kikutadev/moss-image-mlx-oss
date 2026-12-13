import mlx.core as mx
import pytest

pytestmark = pytest.mark.skipif(mx.default_device() != mx.gpu, reason="Metal kernel parity requires a GPU reference")
from moss_image_mlx.dit import situ, _norm_modulate, MOSSImageTransformer
from moss_image_mlx.metal_ffn import situ_packed, norm_modulate
from moss_image_mlx.pipeline import Request, _sample


def test_situ_lookup_all_finite_bf16_patterns():
    v=mx.arange(65536,dtype=mx.uint32).astype(mx.uint16).view(mx.bfloat16)
    # Cover every finite BF16 code against a permutation of the full domain.
    # Replace NaN/Inf only, as network activations must be finite.
    v=mx.where(mx.isfinite(v),v,mx.zeros_like(v))
    other=mx.roll(v,12345)
    packed=mx.concatenate([v.reshape(128,512),other.reshape(128,512)],axis=-1)
    a=situ(*mx.split(packed,2,axis=-1));b=situ_packed(packed)
    assert mx.array_equal(a,b).item()


def test_norm_modulate_actual_width():
    mx.random.seed(29)
    x=mx.random.normal((1,37,3072)).astype(mx.bfloat16)
    w,s,t=[mx.random.normal((3072,)).astype(mx.bfloat16) for _ in range(3)]
    assert mx.array_equal(_norm_modulate(x,w,s,t),norm_modulate(x,w,s,t)).item()


def test_fused_ffn_sampler():
    mx.random.seed(211)
    m=MOSSImageTransformer(dim=256,ffn_dim=512,num_heads=2,num_layers=3,text_dim=64)
    m.set_dtype(mx.bfloat16)
    pos=mx.random.normal((1,23,64)).astype(mx.bfloat16)
    neg=mx.random.normal((1,5,64)).astype(mx.bfloat16)
    z=mx.random.normal((1,128,8,8))
    req=Request('test',height=128,width=128,steps=4,uncond_skip_layers=[1])
    a=_sample(m,req,pos,neg,z,None)
    m.enable_fused_ffn()
    b=_sample(m,req,pos,neg,z,None)
    assert mx.array_equal(a,b).item()
