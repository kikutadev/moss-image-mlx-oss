import json
import mlx.core as mx
from mlx.utils import tree_flatten
from moss_image_mlx.dit import MOSSImageTransformer
from moss_image_mlx.stream_dit import StreamedDiT
from moss_image_mlx.pipeline import Request, _sample


def test_stream_dit_cfg_and_slg(tmp_path):
    mx.random.seed(82)
    cfg=dict(dim=128,ffn_dim=256,num_heads=1,num_layers=3,text_dim=64)
    resident=MOSSImageTransformer(**cfg)
    resident.set_dtype(mx.bfloat16)
    mx.eval(resident.parameters())
    (tmp_path/'config.json').write_text(json.dumps(cfg))
    mx.save_safetensors(str(tmp_path/'model.safetensors'),dict(tree_flatten(resident.parameters())))
    streamed=StreamedDiT(tmp_path)
    pos=mx.random.normal((1,11,64)).astype(mx.bfloat16)
    neg=mx.random.normal((1,5,64)).astype(mx.bfloat16)
    z=mx.random.normal((1,128,4,4))
    req=Request('test',height=64,width=64,steps=2,guidance=3,uncond_skip_layers=[1],slg_layers=[2],slg_scale=0.4)
    a=_sample(resident,req,pos,neg,z,None)
    b=_sample(streamed,req,pos,neg,z,None)
    assert mx.array_equal(a,b).item()
