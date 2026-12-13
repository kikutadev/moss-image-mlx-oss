from concurrent.futures import ThreadPoolExecutor
import os

import mlx.core as mx

from moss_image_mlx.cache import PromptCache, encoder_id


def fixture(tmp_path):
    te = tmp_path / "text_encoder"
    tok = tmp_path / "tokenizer"
    te.mkdir()
    tok.mkdir()
    (te / "config.json").write_text("{}")
    (te / "model.safetensors").write_bytes(b"aaaa")
    (tok / "tokenizer.json").write_text("one")
    return te, tok


def test_cache_identity_tracks_checkpoint_and_tokenizer(tmp_path):
    te, tok = fixture(tmp_path)
    initial = encoder_id(te, tok)
    weight = te / "model.safetensors"
    replacement = te / "new.safetensors"
    replacement.write_bytes(b"bbbb")
    os.replace(replacement, weight)
    changed = encoder_id(te, tok)
    assert changed != initial
    (tok / "tokenizer.json").write_text("two")
    assert encoder_id(te, tok) != changed


def test_cache_invalid_record_is_a_miss(tmp_path):
    te, tok = fixture(tmp_path)
    cache = PromptCache(te, tmp_path / "cache", tokenizer_dir=tok)
    cache.put("test", 8, mx.ones((1, 9, 4)))
    assert cache.get("test", 8) is None
    cache.put("test", 8, mx.ones((1, 4, 4), dtype=mx.int32))
    assert cache.get("test", 8) is None
    cache._path("test", 8).write_bytes(b"broken")
    assert cache.get("test", 8) is None


def test_concurrent_cache_publication(tmp_path, monkeypatch):
    te, tok = fixture(tmp_path)
    cache = PromptCache(te, tmp_path / "cache", tokenizer_dir=tok)
    from threading import Barrier
    barrier = Barrier(2)
    original = mx.save_safetensors
    paths = []

    def synchronized_save(path, data):
        paths.append(path)
        barrier.wait(timeout=5)
        # Avoid cross-thread lazy device evaluation; only the file
        # publication race is under test.
        original(path, data)

    monkeypatch.setattr(mx, "save_safetensors", synchronized_save)
    hidden = mx.ones((1, 4, 4))
    mx.eval(hidden)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = [pool.submit(cache.put, "test", 8, hidden) for _ in range(2)]
        for result in results:
            result.result(timeout=10)
    assert len(set(paths)) == 2
    assert mx.array_equal(cache.get("test", 8), hidden).item()
    assert list(cache.dir.iterdir()) == [cache._path("test", 8)]
