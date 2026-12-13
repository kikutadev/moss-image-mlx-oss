import mlx.core as mx
import pytest

from moss_image_mlx.dit import MOSSImageTransformer
from moss_image_mlx.pipeline import Request, _sample
from moss_image_mlx.cli import default_model


@pytest.mark.parametrize('dtype,precise', [(mx.bfloat16, False), (mx.bfloat16, True), (mx.float32, False)])
@pytest.mark.parametrize('guidance,slg', [(1., 0.), (3., 0.), (3., 0.5)])
def test_conditioning_reuse_is_exact(dtype, precise, guidance, slg):
    mx.random.seed(123)
    model = MOSSImageTransformer(dim=128, ffn_dim=256, num_heads=4, num_layers=3, text_dim=64)
    model.set_dtype(dtype)
    model.precise = precise
    pos = mx.random.normal((1, 9, 64)).astype(dtype)
    neg = mx.random.normal((1, 3, 64)).astype(dtype)
    latents = mx.random.normal((1, 128, 4, 6))
    req = Request('test', height=64, width=96, steps=4, guidance=guidance, uncond_skip_layers=[1], slg_layers=[2], slg_scale=slg)
    a = _sample(model, req, pos, neg, latents, None, reuse_conditioning=False)
    b = _sample(model, req, pos, neg, latents, None, reuse_conditioning=True)
    assert mx.array_equal(a, b).item()


def test_default_is_nonquantized():
    assert default_model() == 'OpenMOSS-Team/MOSS-Image-SFT'
