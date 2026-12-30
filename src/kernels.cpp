#include "kernels.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#if (defined(__x86_64__) || defined(__i386__)) && !defined(SF_DISABLE_SIMD) && (defined(__GNUC__) || defined(__clang__))
#define SF_X86 1
#include <immintrin.h>
#endif
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(SF_DISABLE_SIMD)
#define SF_NEON 1
#include <arm_neon.h>
#endif
namespace sf {
const char* kernel_name(Kernel k) noexcept {
    switch(k){case Kernel::arena:return "arena";case Kernel::tuned:return "tuned";case Kernel::time_major:return "time_major";case Kernel::sse2:return "sse2";case Kernel::avx2:return "avx2";case Kernel::neon:return "neon";}return "invalid";
}
bool kernel_available(Kernel k) noexcept {
    if(k==Kernel::arena||k==Kernel::tuned||k==Kernel::time_major)return true;
#ifdef SF_X86
    if(k==Kernel::sse2)return __builtin_cpu_supports("sse2");
    if(k==Kernel::avx2)return __builtin_cpu_supports("avx2");
#endif
#ifdef SF_NEON
    if(k==Kernel::neon)return true; // AArch64 build explicitly exposing Advanced SIMD
#endif
    return false;
}
Kernel parse_kernel(const std::string& name){
    for(auto k:{Kernel::arena,Kernel::tuned,Kernel::time_major,Kernel::sse2,Kernel::avx2,Kernel::neon})if(name==kernel_name(k)){
        if(!kernel_available(k))throw std::runtime_error("requested ISA unavailable");
        return k;
    }
    throw std::runtime_error("unknown kernel");
}
namespace micro {
namespace {
float activate(float s){if(!std::isfinite(s))throw std::runtime_error("convolution overflow");return std::max(0.0f,s);}
float point(const float* x,const float* w,float bias,std::size_t ci,std::size_t t){
    float sum=bias;
    for(std::size_t i=0;i<ci;++i){
        const float* a=x+i*T+t;const float* b=w+i*3;
        if(t>0)sum+=a[-1]*b[0];
        sum+=a[0]*b[1];
        if(t+1<T)sum+=a[1]*b[2];
    }
    return activate(sum);
}
void original(const float* x,const float* w,const float* b,float* y,std::size_t ci,std::size_t co){
    for(std::size_t o=0;o<co;++o)for(std::size_t t=0;t<T;++t){
        float sum=b[o];
        for(std::size_t i=0;i<ci;++i)for(int k=0;k<3;++k){
            int p=static_cast<int>(t)+k-1;
            if(p>=0&&p<static_cast<int>(T))sum+=x[i*T+static_cast<std::size_t>(p)]*w[(o*ci+i)*3+static_cast<std::size_t>(k)];
        }
        y[o*T+t]=activate(sum);
    }
}
void tuned(const float* x,const float* w,const float* b,float* y,std::size_t ci,std::size_t co){
    for(std::size_t o=0;o<co;++o){
        const float* ww=w+o*ci*3;
        float* yy=y+o*T;
        yy[0]=point(x,ww,b[o],ci,0);
        for(std::size_t t=1;t<T-1;++t){
            float sum=b[o];
            for(std::size_t i=0;i<ci;++i){const float* a=x+i*T+t;const float* q=ww+i*3;sum+=a[-1]*q[0];sum+=a[0]*q[1];sum+=a[1]*q[2];}
            yy[t]=activate(sum);
        }
        yy[T-1]=point(x,ww,b[o],ci,T-1);
    }
}
void time_major(const float* x,const float* w,const float* b,float* y,std::size_t ci,std::size_t co){
    for(std::size_t t=0;t<T;++t)for(std::size_t o=0;o<co;++o){
        float sum=b[o];const float* q=w+o*ci*3;
        for(std::size_t i=0;i<ci;++i,q+=3){
            if(t>0)sum+=x[(t-1)*ci+i]*q[0];
            sum+=x[t*ci+i]*q[1];
            if(t+1<T)sum+=x[(t+1)*ci+i]*q[2];
        }
        y[t*co+o]=activate(sum);
    }
}
#ifdef SF_X86
// ISA-specific functions only called after runtime dispatch; generic code has no AVX2 flags.
// Accumulate the same products in the same order as the reference, across independent times.
#define SF_VECTOR(NAME,TYPE,N,SET,LOAD,MUL,ADD,STORE,MAX,ATTR) \
__attribute__((target(ATTR))) void NAME(const float* x,const float* w,const float* b,float* y,std::size_t ci,std::size_t co){ \
    for(std::size_t o=0;o<co;++o){ const float* ww=w+o*ci*3;float* yy=y+o*T; \
        yy[0]=point(x,ww,b[o],ci,0);std::size_t t=1; \
        for(;t+N<=T-1;t+=N){TYPE s=SET(b[o]); \
            for(std::size_t i=0;i<ci;++i){const float* a=x+i*T+t;const float* q=ww+i*3; \
                s=ADD(s,MUL(LOAD(a-1),SET(q[0])));s=ADD(s,MUL(LOAD(a),SET(q[1])));s=ADD(s,MUL(LOAD(a+1),SET(q[2]))); } \
            alignas(32) float lanes[N];STORE(lanes,s);for(float z:lanes)if(!std::isfinite(z))throw std::runtime_error("convolution overflow"); \
            STORE(yy+t,MAX(s,SET(0.0f))); } \
        for(;t<T;++t)yy[t]=point(x,ww,b[o],ci,t); \
    } }
SF_VECTOR(sse_conv,__m128,4,_mm_set1_ps,_mm_loadu_ps,_mm_mul_ps,_mm_add_ps,_mm_storeu_ps,_mm_max_ps,"sse2")
SF_VECTOR(avx_conv,__m256,8,_mm256_set1_ps,_mm256_loadu_ps,_mm256_mul_ps,_mm256_add_ps,_mm256_storeu_ps,_mm256_max_ps,"avx2")
#undef SF_VECTOR
__attribute__((target("sse2"))) float sse_dense(const float* x,const float* w,std::size_t n,float sum){
    std::size_t i=0;for(;i+4<=n;i+=4){float lane[4];_mm_storeu_ps(lane,_mm_mul_ps(_mm_loadu_ps(x+i),_mm_loadu_ps(w+i)));for(float z:lane)sum+=z;}for(;i<n;++i)sum+=x[i]*w[i];return sum;
}
__attribute__((target("avx2"))) float avx_dense(const float* x,const float* w,std::size_t n,float sum){
    std::size_t i=0;for(;i+8<=n;i+=8){float lane[8];_mm256_storeu_ps(lane,_mm256_mul_ps(_mm256_loadu_ps(x+i),_mm256_loadu_ps(w+i)));for(float z:lane)sum+=z;}for(;i<n;++i)sum+=x[i]*w[i];return sum;
}
#endif
#ifdef SF_NEON
void neon_conv(const float* x,const float* w,const float* b,float* y,std::size_t ci,std::size_t co){
    for(std::size_t o=0;o<co;++o){
        const float* ww=w+o*ci*3;float* yy=y+o*T;yy[0]=point(x,ww,b[o],ci,0);std::size_t t=1;
        for(;t+4<=T-1;t+=4){auto s=vdupq_n_f32(b[o]);for(std::size_t i=0;i<ci;++i){const float* a=x+i*T+t;const float* q=ww+i*3;
            s=vaddq_f32(s,vmulq_n_f32(vld1q_f32(a-1),q[0]));s=vaddq_f32(s,vmulq_n_f32(vld1q_f32(a),q[1]));s=vaddq_f32(s,vmulq_n_f32(vld1q_f32(a+1),q[2]));}
            float lanes[4];vst1q_f32(lanes,s);for(float z:lanes)if(!std::isfinite(z))throw std::runtime_error("convolution overflow");vst1q_f32(yy+t,vmaxq_f32(s,vdupq_n_f32(0)));}
        for(;t<T;++t)yy[t]=point(x,ww,b[o],ci,t);
    }
}
float neon_dense(const float* x,const float* w,std::size_t n,float sum){
    std::size_t i=0;for(;i+4<=n;i+=4){float lane[4];vst1q_f32(lane,vmulq_f32(vld1q_f32(x+i),vld1q_f32(w+i)));for(float z:lane)sum+=z;}for(;i<n;++i)sum+=x[i]*w[i];return sum;
}
#endif
}
void convolution(Kernel k,const float* x,const float* w,const float* b,float* y,std::size_t ci,std::size_t co){
    switch(k){case Kernel::arena:return original(x,w,b,y,ci,co);case Kernel::tuned:return tuned(x,w,b,y,ci,co);case Kernel::time_major:return time_major(x,w,b,y,ci,co);
#ifdef SF_X86
    case Kernel::sse2:return sse_conv(x,w,b,y,ci,co);case Kernel::avx2:return avx_conv(x,w,b,y,ci,co);
#endif
#ifdef SF_NEON
    case Kernel::neon:return neon_conv(x,w,b,y,ci,co);
#endif
    default:throw std::runtime_error("kernel unavailable");}
}
float dense(Kernel k,const float* x,const float* w,std::size_t n,float sum){
#ifdef SF_X86
    if(k==Kernel::sse2)return sse_dense(x,w,n,sum);
    if(k==Kernel::avx2)return avx_dense(x,w,n,sum);
#endif
#ifdef SF_NEON
    if(k==Kernel::neon)return neon_dense(x,w,n,sum);
#endif
    (void)k;for(std::size_t i=0;i<n;++i)sum+=w[i]*x[i];return sum;
}
}
}
