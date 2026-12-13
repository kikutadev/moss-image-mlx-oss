import mlx.core as mx
import numpy as np
import pytest
from moss_image_mlx import cli
from moss_image_mlx.pipeline import MOSSImagePipeline, Request


@pytest.mark.parametrize("args", [
    [], ["test", "--steps", "0"], ["test", "--width", "17"],
    ["test", "--low-memory-bf16", "--turbo"],
    ["test", "--low-memory-bf16", "--te-quant", "8"],
    ["test", "--low-memory-bf16", "--model", "8bit"],
    ["test", "-o", "bad.json"],
    ["--batch", "not-read.jsonl", "--seeds", "1,2"],
    ["test", "--seeds", "1,x"],
    ["test", "--dit-quant", "invalid"],
    ["test", "--turbo", "--steps", "0"],
    ["test", "--dit-dtype", "float16"],
    ["test", "--dit-dtype", "float16", "--map-dit"],
    ["test", "--dit-dtype", "float16", "--transformer", "fixed", "--stream-dit"],
    ["test", "--dit-dtype", "float16", "--map-dit", "--transformer", "fixed", "--token-attention"],
    ["test", "--dit-dtype", "float16", "--low-memory-bf16", "--transformer", "fixed"],
])
def test_invalid_cli_does_not_download(monkeypatch, args):
    def unexpected(*args):
        pytest.fail("invalid CLI reached model resolution")
    monkeypatch.setattr(cli, "resolve_model", unexpected)
    with pytest.raises(SystemExit) as exc:
        cli.main(args)
    assert exc.value.code == 2


@pytest.mark.parametrize("line", ["{", "[]", '{"prompt": "ok", "output": 123}', '{"unknown": true}'])
def test_invalid_batch_line(monkeypatch, tmp_path, capsys, line):
    batch = tmp_path / "jobs.jsonl"
    batch.write_text("\n" + line)
    monkeypatch.setattr(cli, "resolve_model", lambda _: pytest.fail("unexpected download"))
    with pytest.raises(SystemExit) as exc:
        cli.main(["--batch", str(batch)])
    assert exc.value.code == 2
    assert "batch line 2" in capsys.readouterr().err


def test_batch_duplicate_outputs_do_not_download(monkeypatch, tmp_path):
    import json
    output = tmp_path / "out.png"
    batch = tmp_path / "jobs.jsonl"
    batch.write_text("\n".join(json.dumps({"prompt": p, "output": str(output)}) for p in ("a", "b")))
    monkeypatch.setattr(cli, "resolve_model", lambda _: pytest.fail("unexpected model download"))
    with pytest.raises(SystemExit) as exc:
        cli.main(["--batch", str(batch)])
    assert exc.value.code == 2


@pytest.mark.parametrize("nax,explicit,expected", [(False,False,True),(True,False,False),(True,True,True)])
def test_preset_flags(monkeypatch, tmp_path,nax,explicit,expected):
    monkeypatch.setattr(mx.metal,"is_nax_available",lambda:nax)
    monkeypatch.setattr(cli, "resolve_model", lambda _: str(tmp_path))
    class Fake:
        timings = {}
        def __init__(self, *args, **kw):
            assert all(kw[key] for key in ("stream_text", "map_dit", "fused_metal", "low_memory"))
            assert kw["token_attention"] is expected
        def generate_many(self, requests, on_step=None):
            for req in requests:
                yield req, np.zeros((16, 16, 3), dtype=np.uint8)
    monkeypatch.setattr(cli, "MOSSImagePipeline", Fake)
    out = tmp_path / "out.png"
    cli.main(["test", "--low-memory-bf16", "-o", str(out)]+(["--token-attention"] if explicit else []))
    assert out.exists() and out.with_suffix(".json").exists()


def test_fp16_fused_cli(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "resolve_model", lambda _: str(tmp_path))
    class Fake:
        timings = {}
        def __init__(self, *args, **kw):
            assert kw["dit_dtype"] == mx.float16
            assert kw["map_dit"] and kw["fused_metal"]
            assert not kw["token_attention"]
        def generate_many(self, requests, on_step=None):
            for req in requests:
                yield req, np.zeros((16,16,3),dtype=np.uint8)
    monkeypatch.setattr(cli, "MOSSImagePipeline", Fake)
    out=tmp_path/"out.png"
    cli.main(["test","--dit-dtype","float16","--transformer",str(tmp_path),
              "--map-dit","--fused-metal","-o",str(out)])
    assert out.exists()


@pytest.mark.parametrize("fail", [False, True])
def test_low_memory_batch_releases_components(monkeypatch, tmp_path, fail):
    from moss_image_mlx import pipeline
    pipe = MOSSImagePipeline(tmp_path, cache_dir=False)
    monkeypatch.setattr(pipeline, "_free", lambda: None)
    def encode(prompts, limit, keep=False):
        pipe.text_encoder = object()
        return [mx.zeros((1, 1, 4)) for _ in prompts]
    def denoise(req, pos, neg, on_step=None, keep=False):
        assert pipe.text_encoder is None and pipe.vae is None and not keep
        pipe.transformer = object()
        if fail:
            raise RuntimeError("test failure")
        pipe.free_transformer()
        return mx.zeros((1, 128, 1, 1))
    def decode(latents, keep=False):
        assert pipe.transformer is None and not keep
        return np.zeros((16, 16, 3), dtype=np.uint8)
    monkeypatch.setattr(pipe, "encode", encode)
    monkeypatch.setattr(pipe, "denoise", denoise)
    monkeypatch.setattr(pipe, "decode", decode)
    requests = [Request("first"), Request("second")]
    if fail:
        with pytest.raises(RuntimeError, match="test failure"):
            list(pipe.generate_many(requests))
    else:
        assert len(list(pipe.generate_many(requests))) == 2
    assert pipe.text_encoder is pipe.transformer is pipe.vae is None
