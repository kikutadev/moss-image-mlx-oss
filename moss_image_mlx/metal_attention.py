"""Experimental token-major BF16 attention adapted from moss-image-metal.
Original P-Image-OSS Metal attention (MIT), MLX Steel reduction ordering.
This module is a research candidate; no automatic dispatch.
"""
import mlx.core as mx
HEADER = r"""
// SPDX-License-Identifier: Apache-2.0
// Adapted from P-Image-OSS Metal attention (MIT), with MLX Steel's
// 16-key base-2 online softmax ordering. Token-major input/output avoid
// the head-major copies around the kernel. See third_party notices.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
struct AttentionShape { uint tokens, heads; };
inline float bf(ushort x) { return as_type<float>(uint(x)<<16); }
inline ushort br(float x) {
    uint u=as_type<uint>(x);
    return ushort((u+0x7fffu+((u>>16)&1u))>>16);
}
template<uint Groups,uint Pad,uint LoadTiles,bool SkipRescale,bool BFQK>
inline void attention(device const ushort* q,device const ushort* k,device const ushort* v,
    device ushort* out,thread const AttentionShape& s,uint2 group,uint lane,uint sg,uint tid,
    threadgroup float4* ks,threadgroup float4* vs) {
    constexpr uint D=128,BK=16,P=D+Pad,L=LoadTiles*BK;
    constexpr float scale=0.08838834764831845f*1.4426950408889634f;
    using QT=conditional_t<BFQK,bfloat,float>;
    uint h=group.y,t0=(group.x*Groups+sg)*8;
    uint fm=(lane/4&4)+(lane/2%4),fn=(lane/4&2)*2+(lane%2)*2;
    simdgroup_matrix<QT,8,8> qf[16];
    simdgroup_matrix<float,8,8> acc[16];
    #pragma clang loop unroll(full)
    for(uint d=0;d<16;d++){
        uint ix=((t0+fm)*s.heads+h)*D+d*8+fn;
        qf[d].thread_elements()[0]=t0+fm<s.tokens?QT(bf(q[ix])):QT(0);
        qf[d].thread_elements()[1]=t0+fm<s.tokens?QT(bf(q[ix+1])):QT(0);
        acc[d].thread_elements()[0]=0;acc[d].thread_elements()[1]=0;
    }
    float maxprev=-INFINITY,sumprev=0;
    for(uint chunk=0;chunk<s.tokens;chunk+=L){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint i=tid;i<L*D/4;i+=Groups*32){
            uint row=i/(D/4),c=(i%(D/4))*4;
            uint ix=((chunk+row)*s.heads+h)*D+c;
            ushort4 kk=chunk+row<s.tokens?*reinterpret_cast<device const ushort4*>(k+ix):ushort4(0);
            ushort4 vv=chunk+row<s.tokens?*reinterpret_cast<device const ushort4*>(v+ix):ushort4(0);
            ks[row*(P/4)+c/4]=as_type<float4>(uint4(kk)<<16);
            vs[row*(P/4)+c/4]=as_type<float4>(uint4(vv)<<16);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint sub=0;sub<LoadTiles && chunk+sub*BK<s.tokens;sub++){
            uint start=chunk+sub*BK;
            threadgroup float* kt=reinterpret_cast<threadgroup float*>(ks)+sub*BK*P;
            threadgroup float* vt=reinterpret_cast<threadgroup float*>(vs)+sub*BK*P;
            simdgroup_matrix<float,8,8> score[2];
            for(uint j=0;j<2;j++){
                score[j].thread_elements()[0]=0;score[j].thread_elements()[1]=0;
            }
            #pragma clang loop unroll(full)
            for(uint d=0;d<16;d++){
                #pragma clang loop unroll(full)
                for(uint j=0;j<2;j++){
                    simdgroup_matrix<QT,8,8> kk;
                    uint ix=(j*8+fn)*P+d*8+fm;
                    kk.thread_elements()[0]=QT(kt[ix]);kk.thread_elements()[1]=QT(kt[ix+P]);
                    simdgroup_multiply_accumulate(score[j],qf[d],kk,score[j]);
                }
            }
            float next=maxprev;
            #pragma clang loop unroll(full)
            for(uint j=0;j<2;j++){
                uint col=start+j*8+fn;
                float a=col<s.tokens?score[j].thread_elements()[0]*scale:-INFINITY;
                float b=col+1<s.tokens?score[j].thread_elements()[1]*scale:-INFINITY;
                score[j].thread_elements()[0]=a;score[j].thread_elements()[1]=b;
                float z=max(a,b);z=max(z,simd_shuffle_xor(z,1));z=max(z,simd_shuffle_xor(z,8));
                next=max(next,z);
            }
            float alpha=fast::exp2(maxprev-next),sum=0;
            #pragma clang loop unroll(full)
            for(uint j=0;j<2;j++){
                float a=fast::exp2(score[j].thread_elements()[0]-next);
                float b=fast::exp2(score[j].thread_elements()[1]-next);
                score[j].thread_elements()[0]=a;score[j].thread_elements()[1]=b;
                float z=a+b;z+=simd_shuffle_xor(z,1);z+=simd_shuffle_xor(z,8);sum+=z;
            }
            sumprev=fma(sumprev,alpha,sum);maxprev=next;
            if(!SkipRescale||!simd_all(alpha==1.0f)){
                #pragma clang loop unroll(full)
                for(uint d=0;d<16;d++){
                    acc[d].thread_elements()[0]*=alpha;acc[d].thread_elements()[1]*=alpha;
                }
            }
            #pragma clang loop unroll(full)
            for(uint j=0;j<2;j++){
                #pragma clang loop unroll(full)
                for(uint d=0;d<16;d++){
                    simdgroup_matrix<float,8,8> vv;
                    uint ix=(j*8+fm)*P+d*8+fn;
                    vv.thread_elements()[0]=vt[ix];vv.thread_elements()[1]=vt[ix+1];
                    simdgroup_multiply_accumulate(acc[d],score[j],vv,acc[d]);
                }
            }
        }
    }
    if(t0+fm<s.tokens){
        #pragma clang loop unroll(full)
        for(uint d=0;d<16;d++){
            uint ix=((t0+fm)*s.heads+h)*D+d*8+fn;
            out[ix]=br(acc[d].thread_elements()[0]/sumprev);
            out[ix+1]=br(acc[d].thread_elements()[1]/sumprev);
        }
    }
}

"""
SOURCE = r"""
AttentionShape s = {uint(q_shape[1]), uint(q_shape[2])};
threadgroup float4 ks[TILES*16*(128+PAD)/4],vs[TILES*16*(128+PAD)/4];
attention<GROUPS,PAD,TILES,SKIP,BFQK>(reinterpret_cast<device const ushort*>(q), reinterpret_cast<device const ushort*>(k), reinterpret_cast<device const ushort*>(v), reinterpret_cast<device ushort*>(out),s,threadgroup_position_in_grid.xy,thread_index_in_simdgroup,simdgroup_index_in_threadgroup,thread_position_in_threadgroup.x,ks,vs);
"""
kernel=mx.fast.metal_kernel(name="moss_token_major_sdpa",input_names=["q","k","v"],output_names=["out"],source=SOURCE,header=HEADER,compile_options={"math_mode":"safe"})

def token_attention(q,k,v,groups=8,skip=True,tiles=1,bfqk=False):
    if q.ndim!=4 or q.shape[0]!=1 or q.shape[-1]!=128 or q.dtype!=mx.bfloat16 or q.shape!=k.shape or q.shape!=v.shape or k.dtype!=q.dtype or v.dtype!=q.dtype:
        raise ValueError("Expected matching BF16 [1,N,H,128] tensors")
    n,h=q.shape[1:3]
    return kernel(inputs=[q,k,v],template=[("GROUPS",groups),("PAD",0 if groups==4 or tiles==2 else 8),("SKIP",skip),("TILES",tiles),("BFQK",bfqk)],grid=(((n+groups*8-1)//(groups*8))*groups*32,h,1),threadgroup=(groups*32,1,1),output_shapes=[q.shape],output_dtypes=[mx.bfloat16])[0]
