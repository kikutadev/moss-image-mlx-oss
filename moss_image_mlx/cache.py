"""On-disk cache of prompt embeddings, keyed by encoder and tokenizer identity."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from importlib.metadata import version
from pathlib import Path

import mlx.core as mx

ENCODER_NUMERICS_VERSION = "transformers-faithful-2"


def default_cache_dir() -> Path:
    return Path(os.environ.get("MOSS_MLX_CACHE", Path.home() / ".cache" / "moss-image-mlx")) / "prompt-embeds"


def encoder_id(text_encoder_dir: str | Path, tokenizer_dir: str | Path | None = None) -> str:
    d = Path(text_encoder_dir)
    h = hashlib.sha256(ENCODER_NUMERICS_VERSION.encode())
    h.update(json.dumps([mx.__version__, version("mlx-lm"), version("transformers"), version("tokenizers")]).encode())
    h.update((d / "config.json").read_bytes())
    # Identify large local weight files without reading gigabytes at startup.
    # This is a cache identity, not a cryptographic integrity check.
    for f in sorted(d.glob("*.safetensors")):
        s = f.stat()
        h.update(json.dumps([f.name, str(f.resolve()), s.st_dev, s.st_ino, s.st_size,
                             s.st_mtime_ns, s.st_ctime_ns]).encode())
    tokenizer = Path(tokenizer_dir) if tokenizer_dir is not None else d.parent / "tokenizer"
    if tokenizer.is_dir():
        for f in sorted(tokenizer.rglob("*")):
            if f.is_file() and f.suffix != ".safetensors":
                h.update(json.dumps([str(f.relative_to(tokenizer)), f.stat().st_size]).encode())
                with f.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        h.update(chunk)
    return h.hexdigest()[:32]


class PromptCache:
    def __init__(self, text_encoder_dir: str | Path, root: str | Path | None = None,
                 tag: str = "bf16", *, tokenizer_dir: str | Path | None = None):
        self.dir = Path(root or default_cache_dir()) / f"{encoder_id(text_encoder_dir, tokenizer_dir)}-{tag}"

    def _path(self, prompt: str, max_tokens: int) -> Path:
        key = hashlib.sha256(json.dumps([prompt, max_tokens], ensure_ascii=False).encode()).hexdigest()
        return self.dir / f"{key}.safetensors"

    def get(self, prompt: str, max_tokens: int) -> mx.array | None:
        path = self._path(prompt, max_tokens)
        if not path.exists():
            return None
        try:
            hidden = mx.load(str(path))["hidden"]
            if hidden.ndim != 3 or hidden.shape[0] != 1 or not 0 < hidden.shape[1] <= max_tokens or not mx.issubdtype(hidden.dtype, mx.floating):
                return None
            mx.eval(hidden)
            return hidden
        except Exception:
            return None

    def put(self, prompt: str, max_tokens: int, hidden: mx.array):
        self.dir.mkdir(parents=True, exist_ok=True)
        path = self._path(prompt, max_tokens)
        fd, name = tempfile.mkstemp(prefix=".embedding-", suffix=".safetensors", dir=self.dir)
        os.close(fd)
        tmp = Path(name)
        try:
            mx.save_safetensors(str(tmp), {"hidden": hidden})
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
