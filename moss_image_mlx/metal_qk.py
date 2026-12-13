"""Experimental BF16/FP16 Q/K RMSNorm + RoPE, matching MLX 0.32.5 reduction order."""
import mlx.core as mx

HEADER = """
inline float rbf(float x) {
    uint b=as_type<uint>(x);
    return as_type<float>((b+0x7fffu+((b>>16)&1u))&0xffff0000u);
}
"""
SOURCE = """
uint lane=thread_position_in_grid.x%32;
uint row=thread_position_in_grid.x/32;
uint branch=thread_position_in_grid.y;
uint b=row*128+lane*4;
uint t=(row/H)*128+lane*4;
float4 v;
if (branch==0) v=float4(float(q[b]),float(q[b+1]),float(q[b+2]),float(q[b+3]));
else v=float4(float(k[b]),float(k[b+1]),float(k[b+2]),float(k[b+3]));
float ss=((v.x*v.x+v.y*v.y)+v.z*v.z)+v.w*v.w;
float inv=metal::precise::rsqrt(simd_sum(ss)/128.0f+1e-6f);
float4 w;
if (branch==0) w=float4(float(qw[lane*4]),float(qw[lane*4+1]),float(qw[lane*4+2]),float(qw[lane*4+3]));
else w=float4(float(kw[lane*4]),float(kw[lane*4+1]),float(kw[lane*4+2]),float(kw[lane*4+3]));
float4 z=float4(rbf(rbf(v.x*inv)*w.x),rbf(rbf(v.y*inv)*w.y),rbf(rbf(v.z*inv)*w.z),rbf(rbf(v.w*inv)*w.w));
float4 s=float4(float(sn[t]),float(sn[t+1]),float(sn[t+2]),float(sn[t+3]));
float4 c=float4(float(cs[t]),float(cs[t+1]),float(cs[t+2]),float(cs[t+3]));
float4 r=float4(simd_shuffle_xor(z.x,16),simd_shuffle_xor(z.y,16),simd_shuffle_xor(z.z,16),simd_shuffle_xor(z.w,16));
if(lane<16) r=-r;
float4 o=float4(rbf(rbf(z.x*c.x)+rbf(r.x*s.x)),rbf(rbf(z.y*c.y)+rbf(r.y*s.y)),rbf(rbf(z.z*c.z)+rbf(r.z*s.z)),rbf(rbf(z.w*c.w)+rbf(r.w*s.w)));
if(branch==0){qo[b]=T(o.x);qo[b+1]=T(o.y);qo[b+2]=T(o.z);qo[b+3]=T(o.w);}
else{ko[b]=T(o.x);ko[b+1]=T(o.y);ko[b+2]=T(o.z);ko[b+3]=T(o.w);}
"""
kernel=mx.fast.metal_kernel(name="moss_qk_rope_reference_order", input_names=["q","k","qw","kw","sn","cs"],output_names=["qo","ko"],source=SOURCE,header=HEADER,compile_options={"math_mode":"safe"})

half_kernel=mx.fast.metal_kernel(name="moss_qk_rope_fp16_reference_order",
    input_names=["q","k","qw","kw","sn","cs"],output_names=["qo","ko"],
    source=SOURCE,header="inline float rbf(float x) { return float(half(x)); }",
    compile_options={"math_mode":"safe"})

def fused_qk(q, k, qw, kw, rope, heads):
    sin, cos = rope
    if (q.ndim != 3 or q.shape[0] != 1 or q.shape[-1] != heads * 128
            or q.dtype not in (mx.bfloat16,mx.float16) or k.shape != q.shape
            or qw.shape != (128,) or kw.shape != (128,)
            or sin.shape != (1,q.shape[1],1,128) or cos.shape != sin.shape
            or any(t.dtype != q.dtype for t in (k,qw,kw,sin,cos))):
        raise ValueError("fused_qk requires matching BF16/FP16, batch 1 and 128-wide heads")
    n=q.shape[1]
    dispatch=half_kernel if q.dtype == mx.float16 else kernel
    return dispatch(inputs=[q,k,qw,kw,sin,cos],template=[("T",q.dtype),("H",heads)],grid=(n*heads*32,2,1),threadgroup=(32,1,1),output_shapes=[q.shape,k.shape],output_dtypes=[q.dtype,k.dtype])
