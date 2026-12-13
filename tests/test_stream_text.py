import mlx.core as mx
from moss_image_mlx.stream_text import BF16Checkpoint


def test_checkpoint_rows_and_layer_sanitize(tmp_path):
    embed=mx.arange(48).reshape(6,8).astype(mx.bfloat16)
    norm=mx.full((8,),0.125,dtype=mx.bfloat16)
    conv=mx.arange(24).reshape(8,1,3).astype(mx.bfloat16)
    mx.save_safetensors(str(tmp_path/'weights.safetensors'),{
        'language_model.embed_tokens.weight':embed,
        'language_model.layers.0.input_layernorm.weight':norm,
        'language_model.layers.0.linear_attn.conv1d.weight':conv,
        'vision_model.weight':mx.ones((3,)),
    })
    ckpt=BF16Checkpoint(tmp_path)
    assert mx.array_equal(ckpt.read('language_model.embed_tokens.weight',[5,0,5]),embed[mx.array([5,0,5])]).item()
    layer=dict(ckpt.layer(0))
    assert mx.array_equal(layer['input_layernorm.weight'],norm.astype(mx.float32)+1).item()
    assert mx.array_equal(layer['linear_attn.conv1d.weight'],conv.moveaxis(2,1)).item()
