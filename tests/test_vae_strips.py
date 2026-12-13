import mlx.core as mx
import mlx.nn as nn
from moss_image_mlx import vae

def test_flat_decoder_matches_nested(monkeypatch):
    mx.random.seed(42)
    decoder=vae.Decoder(8,[8,16],1,4)
    z=mx.random.normal((1,17,13,8))
    mx.eval(z)
    monkeypatch.setattr(vae,"CONV_STRIP_BYTES",13*8*4*8)
    def nested(block,x):
        for resnet in block.resnets:
            x=resnet(x)
        if "upsamplers" in block:
            x=block.upsamplers[0](x)
        return x
    h=decoder.mid_block(vae.conv3_strips(decoder.conv_in,z))
    for block in decoder.up_blocks:
        h=nested(block,h)
    stats=vae.group_stats(decoder.conv_norm_out,h)
    ref=vae.conv3_strips(decoder.conv_out,h,pre=lambda t:nn.silu(vae.group_apply(decoder.conv_norm_out,t,stats)))
    result=decoder(z)
    mx.eval(ref,result)
    assert mx.array_equal(ref,result).item()
