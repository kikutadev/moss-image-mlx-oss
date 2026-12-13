import mlx.core as mx
import pytest

pytestmark = pytest.mark.skipif(mx.default_device() != mx.gpu, reason="Fused Metal kernel parity requires GPU execution")
from moss_image_mlx.dit import MOSSImageTransformer
from moss_image_mlx.pipeline import Request, _sample


@pytest.mark.parametrize('size', [64, 128])
@pytest.mark.parametrize('dtype', [mx.bfloat16, mx.float16])
def test_fused_qk_sampler_matches(size, dtype):
    mx.random.seed(191)
    model = MOSSImageTransformer(dim=256, ffn_dim=512, num_heads=2, num_layers=3, text_dim=64)
    model.set_dtype(dtype)
    pos = mx.random.normal((1, 23, 64)).astype(mx.bfloat16)
    neg = mx.random.normal((1, 5, 64)).astype(mx.bfloat16)
    latents = mx.random.normal((1, 128, size//16, size//16))
    req = Request('test', height=size, width=size, steps=4, guidance=3, uncond_skip_layers=[1])
    a = _sample(model, req, pos, neg, latents, None)
    model.enable_fused_qk()
    b = _sample(model, req, pos, neg, latents, None)
    assert mx.array_equal(a, b).item()
