"""Optional FP32 CUDA implementation of the original state and scaled temporal covariance."""

import os

os.environ.setdefault("CUPY_CACHE_IN_MEMORY", "1")
import torch
import numpy as np
from functools import lru_cache

_SRC = r"""
// Threads produce normalized weights over the observed dates for consecutive pixels.
// Then transpose once in shared memory for 48 x T by T x 24 matrix products.
#define T NNNT
#define B 128
extern "C" __global__ void probabilities(const float* __restrict__ scores, const float* __restrict__ prior,
                       const float* __restrict__ dates, float* __restrict__ pairs,
                       const int area, const float ridge, const int mode) {
    const int id=threadIdx.x;
    const int offset=blockIdx.x*B;
    const int p=offset+id;
    const int k=blockIdx.y;
    const int b=blockIdx.z;
    const int base=(b*T*24+k)*area+p;
    __shared__ float weights[T][B+1];
    __shared__ float avg[B],norm[B],remainder[B];
    float row[T];
    float m=-1.e30f;
    #pragma unroll
    for (int t=0;t<T;++t) {
        float s=scores[base+t*24*area]+prior[(b*24+k)*T+t];
        row[t]=s;
        m=fmaxf(m,s);
    }
    float sum=0.f;
    #pragma unroll
    for (int t=0;t<T;++t) {
        float v=expf(row[t]-m);
        row[t]=v;sum+=v;
    }
    const float s0=1.f/sum;
    float mean=0.f;
    #pragma unroll
    for (int t=0;t<T;++t){
        float w=row[t]*s0;row[t]=w;
        mean+=w*dates[b*T+t];
        weights[t][id]=w;
    }
    float var=0.f,co=0.f;
    #pragma unroll
    for (int t=0;t<T;++t) {
        float dt=dates[b*T+t]-mean;
        var+=row[t]*dt*dt;
        co+=row[t]*dt;
    }
    avg[id]=mean; norm[id]=1.f/sqrtf(var+ridge);remainder[id]=co;
    __syncthreads();
    const int lane=id&31;const int warp=id>>5;
    for(int col=warp;col<B;col+=B/32){
        int out=((b*area+offset+col)*48+k*2)*T;
        #pragma unroll
        for(int t=lane;t<T;t+=32){
            float val=weights[t][col];
            pairs[out+t]=(mode==2)?0.f:val;
            pairs[out+T+t]=(mode==1)?0.f:val*((dates[b*T+t]-avg[col])-remainder[col])*norm[col];
        }
    }
}
"""


@lru_cache(None)
def kernel(n):
    import cupy as cp

    fn = cp.RawKernel(_SRC.replace("NNNT", str(n)), "probabilities", options=("--std=c++14",))
    fn.compile()
    return fn


def moments(net, f, s, days, valid):
    import cupy as cp

    b, t, channels, h, w = f.shape
    if channels != 24 or h * w % 128 or t > 64 or not f.is_cuda:
        return net.summarize(f, s, days, valid)
    centers, sigmas = net.window_parameters(f, days, valid)
    time = (days / net.time_scale).contiguous()
    dt = time[:, None, :] - (centers / net.time_scale)[:, :, None]
    bias = (
        (-0.5 * (dt / (sigmas / net.time_scale)[:, :, None]).square())
        .masked_fill(~valid[:, None, :], -torch.inf)
        .contiguous()
    )
    s = s.contiguous()
    pairs = torch.empty((b * h * w, 48, t), device=f.device, dtype=torch.float32)
    mode = 1 if net.variant in ("V1", "V5") else 2 if net.variant == "V4" else 0
    assert s.dtype == bias.dtype == time.dtype == f.dtype == torch.float32 and s.shape == (
        b,
        t,
        24,
        h,
        w,
    )
    args = tuple(np.uint64(q.data_ptr()) for q in [s, bias, time, pairs]) + (
        np.int32(h * w),
        np.float32(net.ridge),
        np.int32(mode),
    )
    with cp.cuda.Device(f.device.index):
        stream = cp.cuda.ExternalStream(torch.cuda.current_stream(f.device).cuda_stream)
        kernel(t)((h * w // 128, 24, b), (128,), args, stream=stream)
    values = f.permute(0, 3, 4, 1, 2).contiguous().view(b * h * w, t, 24)
    return torch.bmm(pairs, values).reshape(b, h, w, 24 * 48).permute(0, 3, 1, 2)


def fast_summary(net, x, dates, valid):
    shape = x.shape[:2]
    spectral = net.spectral(x.flatten(0, 1))
    loc = net.score[1](net.score[0](spectral))
    f = spectral + net.context_gain.tanh() * loc
    if net.variant == "V6":
        s = torch.zeros_like(loc).unflatten(0, shape)
    else:
        s = net.score[2](loc).unflatten(0, shape)
    return moments(net, f.unflatten(0, shape), s, dates, valid)
