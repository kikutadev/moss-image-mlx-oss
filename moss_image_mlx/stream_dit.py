"""Exact original-BF16 layer-streamed DiT, sharing one layer across CFG branches.

MLX safetensors load creates lazy per-tensor Load nodes. Only the selected
layer is evaluated; no checkpoint conversion or duplicate weights on disk.
"""
import json
from pathlib import Path
import mlx.core as mx
from .dit import MOSSImageTransformer, Block


class StreamedDiT(MOSSImageTransformer):
    def __init__(self, directory):
        self._directory = Path(directory)
        cfg=json.loads((self._directory/'config.json').read_text())
        if cfg.get('moss_image_mlx'):
            raise ValueError('stream_dit supports the original BF16 checkpoint only')
        keys=('dim','ffn_dim','num_heads','num_layers','text_dim','freq_dim','latent_channels','rope_base')
        args={k:cfg[k] for k in keys if k in cfg}
        depth=args.pop('num_layers',42)
        super().__init__(num_layers=0,**args)
        self.config['num_layers']=depth
        self._files=sorted(self._directory.glob('*.safetensors'))
        self._fused_qk=False
        self._fused_ffn=False
        self._token_attention=False
        weights=self._read_weights()
        static={k:v for k,v in weights.items() if not k.startswith('layers.')}
        self.load_weights(list(static.items()),strict=True)
        mx.eval(self.parameters())

    def _read_weights(self):
        weights={}
        for path in self._files:
            weights.update(mx.load(str(path)))
        weights=self.sanitize(weights)
        if any(v.dtype != mx.bfloat16 for v in weights.values()):
            raise ValueError('stream_dit requires original BF16 tensors')
        return weights

    def enable_fused_qk(self,enabled=True):
        super().enable_fused_qk(enabled)
        self._fused_qk=enabled

    def enable_fused_ffn(self,enabled=True):
        self._fused_ffn=enabled

    def enable_token_attention(self,enabled=True):
        self._token_attention=enabled

    def predict_branches(self,latents,timestep,branches,modulation=None):
        """branches: [(context, skip_layers, prepared), ...], unpadded.
        Process all branches while a layer is live, then release it.
        """
        states=[self._begin(latents,timestep,c,p,modulation) for c,_,p in branches]
        xs=[s[0] for s in states]
        skips=[set(b[1] or ()) for b in branches]
        mx.eval(*xs)
        weights=self._read_weights()
        d=self.config
        previous=mx.set_cache_limit(256*1024**2)
        try:
            for i in range(d['num_layers']):
                prefix=f'layers.{i}.'
                names=[k for k in weights if k.startswith(prefix)]
                if all(i in skip for skip in skips):
                    for k in names: del weights[k]
                    continue
                layer=Block(d['dim'],d['ffn_dim'],d['num_heads'])
                layer.load_weights([(k.removeprefix(prefix),weights.pop(k)) for k in names],strict=True)
                layer.use_fused_qk=self._fused_qk
                layer.use_fused_ffn=self._fused_ffn
                layer.use_token_attention=self._token_attention
                for j,(_,rope,mod,_,precise) in enumerate(states):
                    if i not in skips[j]:
                        xs[j]=layer(xs[j],rope,mod,precise)
                        mx.eval(xs[j])
                del layer
            outputs=[self._finish(x,s[3],s[4],latents.shape) for x,s in zip(xs,states)]
            mx.eval(*outputs)
            return outputs
        finally:
            mx.set_cache_limit(previous)
            mx.clear_cache()

    def __call__(self,latents,timestep,context,skip_layers=(),*,prepared=None,modulation=None):
        return self.predict_branches(latents,timestep,[(context,skip_layers,prepared)],modulation)[0]
