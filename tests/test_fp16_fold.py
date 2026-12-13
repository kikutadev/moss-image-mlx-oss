import json
import numpy as np
import pytest
from moss_image_mlx.fp16 import convert, scale_for, main as fp16_main
import mlx.core as mx
from mlx.utils import tree_flatten
from moss_image_mlx.dit import MOSSImageTransformer
from moss_image_mlx.mapped_dit import load_mapped_transformer


def test_fold_gates_only():
    dim = 2
    actual = scale_for("shared_block_modulation.weight", dim, 1, 24, [12, 2])
    expected = np.repeat([1,1,1/16,1,1,1/16], 4)[1:]
    np.testing.assert_array_equal(actual, expected)
    assert scale_for("text_embedder.blocks.0.proj.bias", dim, 0, 2, [2]) == 1/16
    assert scale_for("layers.0.proj.o.weight", dim, 0, 4, [2,2]) == 1


def test_streamed_fold(tmp_path):
    src, dst = tmp_path/"source", tmp_path/"dest"
    src.mkdir()
    (src/"config.json").write_text(json.dumps({"dim": 2}))
    data = {"shared_block_modulation.bias": np.ones(12, np.float32),
            "video_embedder.bias": np.array([2., -4.], np.float32),
            "layers.0.proj.o.weight": np.array([2., 2**-30], np.float32)}
    header, payload = {}, bytearray()
    for k, v in data.items():
        start = len(payload)
        payload.extend((v.view(np.uint32)>>16).astype("<u2").tobytes())
        header[k] = dict(dtype="BF16", shape=list(v.shape), data_offsets=[start, len(payload)])
    h = json.dumps(header).encode()
    f = src/"weights.safetensors"
    f.write_bytes(len(h).to_bytes(8,"little")+h+payload)
    before = f.read_bytes()
    index=src/"diffusion_pytorch_model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map":{k:f.name for k in data}}))
    report = convert(src, dst, chunk=3)
    assert report["scaled_elements"] == 6
    assert report["underflow_to_zero"] == 1
    assert report["overflow"] == 0
    out = (dst/f.name).read_bytes()
    n = int.from_bytes(out[:8],"little")
    parsed = json.loads(out[8:8+n])
    for k, v in parsed.items():
        assert v["dtype"] == "F16"
        lo, hi = v["data_offsets"]
        a = np.frombuffer(out[8+n+lo:8+n+hi], dtype="<f2")
        scale = scale_for(k, 2, 0, len(a), list(a.shape))
        np.testing.assert_array_equal(a, (data[k]*scale).astype(np.float16))
    assert f.read_bytes() == before
    with pytest.raises(ValueError):
        convert(src, dst)
    index.write_text(json.dumps({"weight_map":{k:"wrong.safetensors" for k in data}}))
    with pytest.raises(ValueError, match="Index and tensors disagree"):
        convert(src,tmp_path/"bad-index")
    assert not (tmp_path/"bad-index").exists()
    assert f.read_bytes() == before


def test_fp16_cli_invalid_source(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        fp16_main([str(tmp_path/"missing"),str(tmp_path/"dest")])
    assert exc.value.code == 1
    assert "moss-mlx-fp16:" in capsys.readouterr().err
    assert not (tmp_path/"dest").exists()


def test_truncated_rope_rejected(tmp_path):
    src=tmp_path/"source"
    src.mkdir()
    (src/"config.json").write_text(json.dumps({"dim":2}))
    h=json.dumps({"rope.bands":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}).encode()
    (src/"weights.safetensors").write_bytes(len(h).to_bytes(8,"little")+h+b"1234")
    with pytest.raises(EOFError,match="rope.bands"):
        convert(src,tmp_path/"dest")
    assert not (tmp_path/"dest").exists()


@pytest.mark.parametrize("fused", [False, True])
def test_explicit_fp16_mapping(tmp_path, fused):
    cfg = dict(dim=128, ffn_dim=256, num_heads=1, num_layers=2, text_dim=64)
    mx.random.seed(82)
    model = MOSSImageTransformer(**cfg)
    model.set_dtype(mx.float16)
    mx.eval(model.parameters())
    (tmp_path/"config.json").write_text(json.dumps(cfg))
    path = tmp_path/"weights.safetensors"
    mx.save_safetensors(str(path), dict(tree_flatten(model.parameters())))
    raw = path.read_bytes()
    n = int.from_bytes(raw[:8], "little")
    pad = (-n) % 8
    before = (n+pad).to_bytes(8, "little")+raw[8:8+n]+b" "*pad+raw[8+n:]
    path.write_bytes(before)
    with pytest.raises(ValueError, match="BF16"):
        load_mapped_transformer(tmp_path)
    mapped = load_mapped_transformer(tmp_path, weight_dtype=mx.float16)
    z, context = mx.ones((1,128,2,2)), mx.ones((1,3,64))
    a, b = model(z, 500., context), mapped(z, 500., context)
    assert b.dtype == mx.float16
    assert mx.all(mx.isfinite(b)).item()
    assert mx.array_equal(a, b).item()
    assert path.read_bytes() == before
    from moss_image_mlx.pipeline import MOSSImagePipeline
    pipe = MOSSImagePipeline(tmp_path, transformer_dir=tmp_path, map_dit=True,
                             dit_dtype=mx.float16, cache_dir=False, fused_metal=fused)
    pipe._load_transformer()
    assert all(b.use_fused_qk == fused and not b.use_fused_ffn for b in pipe.transformer.layers)
    assert mx.array_equal(pipe.transformer(z, 500., context), b).item()
    pipe.free_transformer()


@pytest.mark.parametrize("options", [
    {}, {"map_dit": True}, {"stream_dit": True, "transformer_dir": "fixed"},
    {"map_dit": True, "transformer_dir": "fixed", "token_attention": True},
    {"map_dit": True, "transformer_dir": "fixed", "precise": True},
])
def test_fp16_requires_explicit_mapped_standard_path(tmp_path, options):
    from moss_image_mlx.pipeline import MOSSImagePipeline
    with pytest.raises(ValueError):
        MOSSImagePipeline(tmp_path, dit_dtype=mx.float16, cache_dir=False, **options)


def test_fp16_situ_lut_arithmetic():
    from moss_image_mlx.dit import situ
    from moss_image_mlx.metal_ffn import gate_term, hidden_term
    values = mx.arange(65536, dtype=mx.uint32).astype(mx.uint16).view(mx.float16)
    gt, ht = gate_term(values), hidden_term(values)
    rng = np.random.default_rng(42)
    a = mx.array(rng.integers(0, 65536, size=2**20, dtype=np.uint16))
    b = mx.array(rng.integers(0, 65536, size=2**20, dtype=np.uint16))
    x, y = a.view(mx.float16), b.view(mx.float16)
    valid = mx.isfinite(x) & mx.isfinite(y)
    out = situ(x, y)
    lut = ht[a] * gt[b]
    assert mx.all(~valid | mx.isfinite(out)).item()
    assert mx.all(~valid | (out == lut)).item()


def test_precomputed_fp32_modulation(tmp_path):
    from research.bench_fp16_fixed import precompute_fp32_modulation
    from moss_image_mlx.scheduler import sigmas_for, timesteps_for
    mx.random.seed(84)
    cfg = dict(dim=128, ffn_dim=256, num_heads=1, num_layers=2, text_dim=64)
    model = MOSSImageTransformer(**cfg)
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    path=tmp_path/"weights.safetensors"
    mx.save_safetensors(str(path),dict(tree_flatten(model.parameters())))
    raw=path.read_bytes()
    n=int.from_bytes(raw[:8],"little")
    pad=(-n)%8
    path.write_bytes((n+pad).to_bytes(8,"little")+raw[8:8+n]+b" "*pad+raw[8+n:])
    ts=timesteps_for(sigmas_for(4,5.))
    table=precompute_fp32_modulation(tmp_path,model.config,ts)
    model.set_dtype(mx.float32)
    factor=mx.array([1,1,1/16,1,1,1/16]).reshape(1,6,1)
    for t in ts:
        mod,head=model.modulation(float(t))
        a,b=table[float(t)]
        assert mx.array_equal(a,(mod*factor).astype(mx.float16)).item()
        assert mx.array_equal(b,head.astype(mx.float16)).item()
    model.modulation=lambda t:table[float(t)]
    assert mx.array_equal(model.modulation(float(ts[0]))[0],table[float(ts[0])][0]).item()


def test_streamed_fp32_reference(tmp_path):
    from research.bench_fp16_fixed import FP32Reference
    from moss_image_mlx.pipeline import Request, _sample
    mx.random.seed(83)
    cfg = dict(dim=128, ffn_dim=256, num_heads=1, num_layers=2, text_dim=64)
    model = MOSSImageTransformer(**cfg)
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    (tmp_path/"config.json").write_text(json.dumps(cfg))
    mx.save_safetensors(str(tmp_path/"weights.safetensors"), dict(tree_flatten(model.parameters())))
    streamed = FP32Reference(tmp_path)
    model.set_dtype(mx.float32)
    pos = mx.random.normal((1,11,64)).astype(mx.bfloat16)
    neg = mx.random.normal((1,5,64)).astype(mx.bfloat16)
    z = mx.random.normal((1,128,4,4))
    req = Request("test", height=64, width=64, steps=2, guidance=3, uncond_skip_layers=[1])
    a = _sample(model, req, pos, neg, z, None)
    b = _sample(streamed, req, pos, neg, z, None)
    assert a.dtype == b.dtype == mx.float32
    assert mx.array_equal(a,b).item()
