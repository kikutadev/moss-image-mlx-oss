import json
import mlx.core as mx
import pytest
from mlx.utils import tree_flatten
from moss_image_mlx.dit import MOSSImageTransformer
from moss_image_mlx.mapped_dit import load_mapped_transformer
from moss_image_mlx.pipeline import Request, _sample


@pytest.mark.skipif(not mx.metal.is_available() or mx.default_device() != mx.gpu, reason="Requires unified-memory Metal GPU execution")
def test_mapped_dit(tmp_path):
    cfg=dict(dim=128,ffn_dim=256,num_heads=1,num_layers=3,text_dim=64)
    mx.random.seed(82)
    model=MOSSImageTransformer(**cfg)
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    path=tmp_path/"model.safetensors"
    (tmp_path/"config.json").write_text(json.dumps(cfg))
    mx.save_safetensors(str(path),dict(tree_flatten(model.parameters())))
    # MLX's saver can produce an odd header length; original OpenMOSS
    # shards have aligned BF16 data. Pad the synthetic header equivalently.
    raw=path.read_bytes()
    length=int.from_bytes(raw[:8],"little")
    if length%2:
        with pytest.raises(ValueError):
            load_mapped_transformer(tmp_path)
    padded=(length+7)//8*8
    path.write_bytes(padded.to_bytes(8,"little")+raw[8:8+length]+b" "*(padded-length)+raw[8+length:])
    before=path.read_bytes()
    mapped=load_mapped_transformer(tmp_path)
    pos=mx.random.normal((1,11,64)).astype(mx.bfloat16)
    neg=mx.random.normal((1,5,64)).astype(mx.bfloat16)
    z=mx.random.normal((1,128,4,4))
    req=Request("test",height=64,width=64,steps=2,guidance=3,uncond_skip_layers=[1])
    a=_sample(model,req,pos,neg,z,None)
    b=_sample(mapped,req,pos,neg,z,None)
    assert mx.array_equal(a,b).item()
    assert path.read_bytes()==before
