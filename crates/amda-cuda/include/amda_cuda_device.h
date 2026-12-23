/*
 * Copyright 2026 AMDA Contributors
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Clean-room CUDA/AMDGPU device & host C++ header for compiling `.cu` sources
 * directly via upstream Clang (`-x cuda -nocudainc -nocudalib` and
 * `-x hip -nogpuinc -nogpulib --offload-device-only`) with zero `nvcc` and
 * zero NVIDIA CUDA Toolkit headers.
 */

#ifndef AMDA_CUDA_DEVICE_H
#define AMDA_CUDA_DEVICE_H

#if defined(__cplusplus) && defined(__has_include)
#if __has_include(<stdlib.h>)
/* Satisfies Clang 20-23 + GCC 13 `cuda_wrappers/new` referencing `::malloc`/`::free`. */
#include <stdlib.h>
#endif
#endif

#ifdef __cplusplus
using size_t = decltype(sizeof(0));
#endif

#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__) || defined(__AMDGCN__) || defined(__NVPTX__)
#define AMDA_ON_DEVICE 1
#else
#define AMDA_ON_DEVICE 0
#endif

#if defined(__CUDACC__) || defined(__HIP__) || AMDA_ON_DEVICE
#ifndef __global__
#define __global__ __attribute__((global))
#endif
#ifndef __device__
#define __device__ __attribute__((device))
#endif
#ifndef __host__
#define __host__ __attribute__((host))
#endif
#ifndef __shared__
#define __shared__ __attribute__((shared))
#endif
#ifndef __constant__
#define __constant__ __attribute__((constant))
#endif
#ifndef __managed__
#define __managed__ __attribute__((managed))
#endif
#ifndef __launch_bounds__
#define __launch_bounds__(...) __attribute__((launch_bounds(__VA_ARGS__)))
#endif
#else
#ifndef __global__
#define __global__
#endif
#ifndef __device__
#define __device__
#endif
#ifndef __host__
#define __host__
#endif
#ifndef __shared__
#define __shared__
#endif
#ifndef __constant__
#define __constant__
#endif
#ifndef __managed__
#define __managed__
#endif
#ifndef __launch_bounds__
#define __launch_bounds__(...)
#endif
#endif

#ifndef __forceinline__
#define __forceinline__ __inline__ __attribute__((always_inline))
#endif

#include "amda_cuda.h"

#if defined(__HIP__) && defined(__cplusplus)
extern "C" {
unsigned int __hipPushCallConfiguration(
    dim3 gridDim,
    dim3 blockDim,
    size_t sharedMem = 0,
    cudaStream_t stream = 0
);
cudaError_t __hipPopCallConfiguration(
    dim3 *gridDim,
    dim3 *blockDim,
    size_t *sharedMem,
    cudaStream_t *stream
);
cudaError_t hipLaunchKernel(
    const void *func,
    dim3 gridDim,
    dim3 blockDim,
    void **args,
    size_t sharedMem = 0,
    cudaStream_t stream = 0
);
}
#endif

/* Standard vector types */
struct __attribute__((aligned(8)))  float2  { float x, y; };
struct                              float3  { float x, y, z; };
struct __attribute__((aligned(16))) float4  { float x, y, z, w; };
struct __attribute__((aligned(16))) double2 { double x, y; };
struct                              double3 { double x, y, z; };
struct __attribute__((aligned(16))) double4 { double x, y, z, w; };
struct __attribute__((aligned(8)))  int2    { int x, y; };
struct                              int3    { int x, y, z; };
struct __attribute__((aligned(16))) int4    { int x, y, z, w; };
struct __attribute__((aligned(8)))  uint2   { unsigned int x, y; };
struct                              uint3   { unsigned int x, y, z; };
struct __attribute__((aligned(16))) uint4   { unsigned int x, y, z, w; };
struct __attribute__((aligned(16))) ulong4  { unsigned long x, y, z, w; };
struct __attribute__((aligned(16))) longlong2  { long long x, y; };
struct __attribute__((aligned(16))) ulonglong2 { unsigned long long x, y; };
struct __attribute__((aligned(4)))  char4   { signed char x, y, z, w; };
struct __attribute__((aligned(4)))  uchar4  { unsigned char x, y, z, w; };

__host__ __device__ __forceinline__ float2 make_float2(float x, float y) { float2 r = {x, y}; return r; }
__host__ __device__ __forceinline__ float3 make_float3(float x, float y, float z) { float3 r = {x, y, z}; return r; }
__host__ __device__ __forceinline__ float4 make_float4(float x, float y, float z, float w) { float4 r = {x, y, z, w}; return r; }
__host__ __device__ __forceinline__ double2 make_double2(double x, double y) { double2 r = {x, y}; return r; }
__host__ __device__ __forceinline__ int2 make_int2(int x, int y) { int2 r = {x, y}; return r; }
__host__ __device__ __forceinline__ int3 make_int3(int x, int y, int z) { int3 r = {x, y, z}; return r; }
__host__ __device__ __forceinline__ int4 make_int4(int x, int y, int z, int w) { int4 r = {x, y, z, w}; return r; }
__host__ __device__ __forceinline__ uint2 make_uint2(unsigned int x, unsigned int y) { uint2 r = {x, y}; return r; }
__host__ __device__ __forceinline__ uint3 make_uint3(unsigned int x, unsigned int y, unsigned int z) { uint3 r = {x, y, z}; return r; }
__host__ __device__ __forceinline__ uint4 make_uint4(unsigned int x, unsigned int y, unsigned int z, unsigned int w) { uint4 r = {x, y, z, w}; return r; }
__host__ __device__ __forceinline__ ulong4 make_ulong4(unsigned long x, unsigned long y, unsigned long z, unsigned long w) { ulong4 r = {x, y, z, w}; return r; }

/* Clean-room IEEE 754 binary16 (`__half` / `half`) */
struct __attribute__((aligned(2))) __half {
    unsigned short __x;
    __host__ __device__ constexpr __half() : __x(0) {}
    __host__ __device__ explicit constexpr __half(unsigned short raw) : __x(raw) {}
#if defined(__AMDGCN__)
    __device__ __forceinline__ __half(float f) {
        _Float16 h = (_Float16)f;
        __builtin_memcpy(&__x, &h, 2);
    }
    __device__ __forceinline__ operator float() const {
        _Float16 h;
        __builtin_memcpy(&h, &__x, 2);
        return (float)h;
    }
#endif
};
typedef __half half;

__host__ __device__ __forceinline__ __half __float2half(float v) {
#if defined(__AMDGCN__)
    return __half(v);
#else
    uint32_t b = 0;
    __builtin_memcpy(&b, &v, 4);
    uint32_t s = (b >> 16) & 0x8000u;
    int32_t e = (int32_t)((b >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = b & 0x7FFFFFu;
    if (e <= 0) return __half((unsigned short)s);
    if (e >= 31) return __half((unsigned short)(s | 0x7C00u));
    return __half((unsigned short)(s | ((uint32_t)e << 10) | ((m + 0x1000u) >> 13)));
#endif
}

__host__ __device__ __forceinline__ float __half2float(__half h) {
#if defined(__AMDGCN__)
    return (float)h;
#else
    uint32_t s = (uint32_t)(h.__x & 0x8000u) << 16;
    uint32_t e = (h.__x >> 10) & 0x1Fu;
    uint32_t m = h.__x & 0x3FFu;
    uint32_t b = (e == 0) ? (s) : ((e == 31) ? (s | 0x7F800000u | (m << 13)) : (s | ((e + 112u) << 23) | (m << 13)));
    float out = 0.0f;
    __builtin_memcpy(&out, &b, 4);
    return out;
#endif
}

struct __attribute__((aligned(4))) __half2 {
    __half x, y;
    __host__ __device__ constexpr __half2() : x(), y() {}
    __host__ __device__ constexpr __half2(__half a, __half b) : x(a), y(b) {}
};
typedef __half2 half2;

__host__ __device__ __forceinline__ __half2 __halves2half2(__half a, __half b) {
    return __half2(a, b);
}
__host__ __device__ __forceinline__ __half2 __float2half2_rn(float a) {
    __half h = __float2half(a);
    return __half2(h, h);
}
__host__ __device__ __forceinline__ float __low2float(__half2 a) {
    return __half2float(a.x);
}
__host__ __device__ __forceinline__ float __high2float(__half2 a) {
    return __half2float(a.y);
}
__host__ __device__ __forceinline__ float2 __half22float2(__half2 a) {
    return make_float2(__half2float(a.x), __half2float(a.y));
}

#if AMDA_ON_DEVICE

#if defined(__AMDGCN__)

typedef const uint8_t __attribute__((address_space(4))) *__amda_const_as4_ptr;
typedef const uint16_t __attribute__((address_space(4))) *__amda_u16_as4_ptr;
typedef const uint32_t __attribute__((address_space(4))) *__amda_u32_as4_ptr;

__device__ __forceinline__ __amda_const_as4_ptr __amda_dispatch_ptr() {
    /* Read HSA AQL dispatch packet pointer directly from AMDGPU hardware SGPR s[0:1]
       only when referenced; using __builtin_amdgcn_dispatch_ptr() enables s[0:1] in `.kd`
       without appending any hidden implicit kernarg bytes! */
    return (__amda_const_as4_ptr)__builtin_amdgcn_dispatch_ptr();
}

struct __amda_thread_idx_t {
    struct __x { __device__ __forceinline__ operator unsigned int() const { return __builtin_amdgcn_workitem_id_x(); } } x;
    struct __y { __device__ __forceinline__ operator unsigned int() const { return __builtin_amdgcn_workitem_id_y(); } } y;
    struct __z { __device__ __forceinline__ operator unsigned int() const { return __builtin_amdgcn_workitem_id_z(); } } z;
};
struct __amda_block_idx_t {
    struct __x { __device__ __forceinline__ operator unsigned int() const { return __builtin_amdgcn_workgroup_id_x(); } } x;
    struct __y { __device__ __forceinline__ operator unsigned int() const { return __builtin_amdgcn_workgroup_id_y(); } } y;
    struct __z { __device__ __forceinline__ operator unsigned int() const { return __builtin_amdgcn_workgroup_id_z(); } } z;
};
struct __amda_block_dim_t {
    struct __x { __device__ __forceinline__ operator unsigned int() const { return (unsigned int)*((__amda_u16_as4_ptr)(__amda_dispatch_ptr() + 4)); } } x;
    struct __y { __device__ __forceinline__ operator unsigned int() const { return (unsigned int)*((__amda_u16_as4_ptr)(__amda_dispatch_ptr() + 6)); } } y;
    struct __z { __device__ __forceinline__ operator unsigned int() const { return (unsigned int)*((__amda_u16_as4_ptr)(__amda_dispatch_ptr() + 8)); } } z;
};
struct __amda_grid_dim_t {
    struct __x {
        __device__ __forceinline__ operator unsigned int() const {
            unsigned int bx = (unsigned int)*((__amda_u16_as4_ptr)(__amda_dispatch_ptr() + 4));
            unsigned int gx = *((__amda_u32_as4_ptr)(__amda_dispatch_ptr() + 12));
            return bx ? (gx / bx) : 0u;
        }
    } x;
    struct __y {
        __device__ __forceinline__ operator unsigned int() const {
            unsigned int by = (unsigned int)*((__amda_u16_as4_ptr)(__amda_dispatch_ptr() + 6));
            unsigned int gy = *((__amda_u32_as4_ptr)(__amda_dispatch_ptr() + 16));
            return by ? (gy / by) : 0u;
        }
    } y;
    struct __z {
        __device__ __forceinline__ operator unsigned int() const {
            unsigned int bz = (unsigned int)*((__amda_u16_as4_ptr)(__amda_dispatch_ptr() + 8));
            unsigned int gz = *((__amda_u32_as4_ptr)(__amda_dispatch_ptr() + 20));
            return bz ? (gz / bz) : 0u;
        }
    } z;
};

#if defined(__WAVE32__) || (defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32)
static constexpr int warpSize = 32;
#else
static constexpr int warpSize = 64;
#endif

__device__ __forceinline__ unsigned int __amda_lane_id() {
#if defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32
    return __builtin_amdgcn_mbcnt_lo(~0u, 0u);
#else
    return __builtin_amdgcn_mbcnt_hi(~0u, __builtin_amdgcn_mbcnt_lo(~0u, 0u));
#endif
}

__device__ __forceinline__ void __syncthreads() {
    __atomic_signal_fence(__ATOMIC_SEQ_CST);
    __builtin_amdgcn_s_barrier();
    __atomic_signal_fence(__ATOMIC_SEQ_CST);
}
__device__ __forceinline__ void __syncwarp(unsigned int = 0xffffffffu) {
    __atomic_signal_fence(__ATOMIC_SEQ_CST);
}
__device__ __forceinline__ void __threadfence() {
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
}
__device__ __forceinline__ void __threadfence_block() {
    __atomic_thread_fence(__ATOMIC_ACQ_REL);
}

/* Warp shuffles supporting width <= 64 natively on Wave64 CDNA and width <= 32 on Wave32 RDNA! */
__device__ __forceinline__ int __amda_shfl_b32_raw(int var, int src_lane) {
    return __builtin_amdgcn_ds_bpermute(src_lane << 2, var);
}
__device__ __forceinline__ int __shfl_xor_sync(unsigned long long, int var, int lane_mask, int width = 32) {
    int lid = (int)__amda_lane_id();
    int seg = lid & ~(width - 1);
    int dst = seg | ((lid & (width - 1)) ^ lane_mask);
    return __amda_shfl_b32_raw(var, dst);
}
__device__ __forceinline__ float __shfl_xor_sync(unsigned long long m, float var, int lane_mask, int width = 32) {
    int iv = 0;
    __builtin_memcpy(&iv, &var, 4);
    int ir = __shfl_xor_sync(m, iv, lane_mask, width);
    float fr = 0.0f;
    __builtin_memcpy(&fr, &ir, 4);
    return fr;
}
__device__ __forceinline__ int __shfl_down_sync(unsigned long long, int var, unsigned int delta, int width = 32) {
    int lid = (int)__amda_lane_id();
    int seg = lid & ~(width - 1);
    int in_seg = lid & (width - 1);
    int cand = in_seg + (int)delta;
    int dst = seg | (cand < width ? cand : in_seg);
    return __amda_shfl_b32_raw(var, dst);
}
__device__ __forceinline__ float __shfl_down_sync(unsigned long long m, float var, unsigned int delta, int width = 32) {
    int iv = 0;
    __builtin_memcpy(&iv, &var, 4);
    int ir = __shfl_down_sync(m, iv, delta, width);
    float fr = 0.0f;
    __builtin_memcpy(&fr, &ir, 4);
    return fr;
}
__device__ __forceinline__ int __shfl_sync(unsigned long long, int var, int src_lane, int width = 32) {
    int lid = (int)__amda_lane_id();
    int seg = lid & ~(width - 1);
    int dst = seg | (src_lane & (width - 1));
    return __amda_shfl_b32_raw(var, dst);
}
__device__ __forceinline__ float __shfl_sync(unsigned long long m, float var, int src_lane, int width = 32) {
    int iv = 0;
    __builtin_memcpy(&iv, &var, 4);
    int ir = __shfl_sync(m, iv, src_lane, width);
    float fr = 0.0f;
    __builtin_memcpy(&fr, &ir, 4);
    return fr;
}

__device__ __forceinline__ int __dp4a(int a, int b, int c) {
#if defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__) || defined(__gfx940__) || defined(__gfx941__) || defined(__gfx942__) || defined(__gfx950__) || defined(__gfx1030__)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
    return c + ((int)(signed char)(a) * (int)(signed char)(b))
             + ((int)(signed char)(a >> 8) * (int)(signed char)(b >> 8))
             + ((int)(signed char)(a >> 16) * (int)(signed char)(b >> 16))
             + ((int)(signed char)(a >> 24) * (int)(signed char)(b >> 24));
#endif
}

#else /* __NVPTX__ */

struct __amda_thread_idx_t {
    struct __x { __device__ __forceinline__ operator unsigned int() const { return __nvvm_read_ptx_sreg_tid_x(); } } x;
    struct __y { __device__ __forceinline__ operator unsigned int() const { return __nvvm_read_ptx_sreg_tid_y(); } } y;
    struct __z { __device__ __forceinline__ operator unsigned int() const { return __nvvm_read_ptx_sreg_tid_z(); } } z;
};
struct __amda_block_idx_t {
    struct __x { __device__ __forceinline__ operator unsigned int() const { return __nvvm_read_ptx_sreg_ctaid_x(); } } x;
    struct __y { __device__ __forceinline__ operator unsigned int() const { return __nvvm_read_ptx_sreg_ctaid_y(); } } y;
    struct __z { __device__ __forceinline__ operator unsigned int() const { return __nvvm_read_ptx_sreg_ctaid_z(); } } z;
};
struct __amda_block_dim_t {
    struct __x { __device__ __forceinline__ operator unsigned int() const { return __nvvm_read_ptx_sreg_ntid_x(); } } x;
    struct __y { __device__ __forceinline__ operator unsigned int() const { return __nvvm_read_ptx_sreg_ntid_y(); } } y;
    struct __z { __device__ __forceinline__ operator unsigned int() const { return __nvvm_read_ptx_sreg_ntid_z(); } } z;
};
struct __amda_grid_dim_t {
    struct __x { __device__ __forceinline__ operator unsigned int() const { return __nvvm_read_ptx_sreg_nctaid_x(); } } x;
    struct __y { __device__ __forceinline__ operator unsigned int() const { return __nvvm_read_ptx_sreg_nctaid_y(); } } y;
    struct __z { __device__ __forceinline__ operator unsigned int() const { return __nvvm_read_ptx_sreg_nctaid_z(); } } z;
};
static constexpr int warpSize = 32;

/* __syncthreads() is already a Clang builtin in -x cuda (__NVPTX__) mode */
__device__ __forceinline__ void __syncwarp(unsigned int = 0xffffffffu) {
    asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
}
__device__ __forceinline__ void __threadfence() { __nvvm_membar_gl(); }
__device__ __forceinline__ void __threadfence_block() { __nvvm_membar_cta(); }

__device__ __forceinline__ int __shfl_xor_sync(unsigned int mask, int var, int lane_mask, int width = 32) {
    int ret;
    int c = ((32 - width) << 8) | 0x1f;
    asm volatile("shfl.sync.bfly.b32 %0, %1, %2, %3, %4;" : "=r"(ret) : "r"(var), "r"(lane_mask), "r"(c), "r"(mask));
    return ret;
}
__device__ __forceinline__ float __shfl_xor_sync(unsigned int mask, float var, int lane_mask, int width = 32) {
    float ret;
    int c = ((32 - width) << 8) | 0x1f;
    asm volatile("shfl.sync.bfly.b32 %0, %1, %2, %3, %4;" : "=f"(ret) : "f"(var), "r"(lane_mask), "r"(c), "r"(mask));
    return ret;
}
__device__ __forceinline__ int __shfl_down_sync(unsigned int mask, int var, unsigned int delta, int width = 32) {
    int ret;
    int c = ((32 - width) << 8) | (width - 1);
    asm volatile("shfl.sync.down.b32 %0, %1, %2, %3, %4;" : "=r"(ret) : "r"(var), "r"(delta), "r"(c), "r"(mask));
    return ret;
}
__device__ __forceinline__ float __shfl_down_sync(unsigned int mask, float var, unsigned int delta, int width = 32) {
    float ret;
    int c = ((32 - width) << 8) | (width - 1);
    asm volatile("shfl.sync.down.b32 %0, %1, %2, %3, %4;" : "=f"(ret) : "f"(var), "r"(delta), "r"(c), "r"(mask));
    return ret;
}
__device__ __forceinline__ int __shfl_sync(unsigned int mask, int var, int src_lane, int width = 32) {
    int ret;
    int c = ((32 - width) << 8) | (width - 1);
    asm volatile("shfl.sync.idx.b32 %0, %1, %2, %3, %4;" : "=r"(ret) : "r"(var), "r"(src_lane), "r"(c), "r"(mask));
    return ret;
}
__device__ __forceinline__ float __shfl_sync(unsigned int mask, float var, int src_lane, int width = 32) {
    float ret;
    int c = ((32 - width) << 8) | (width - 1);
    asm volatile("shfl.sync.idx.b32 %0, %1, %2, %3, %4;" : "=f"(ret) : "f"(var), "r"(src_lane), "r"(c), "r"(mask));
    return ret;
}

__device__ __forceinline__ int __dp4a(int a, int b, int c) {
    int ret;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(ret) : "r"(a), "r"(b), "r"(c));
    return ret;
}

#endif /* __AMDGCN__ / __NVPTX__ */

static constexpr __amda_thread_idx_t threadIdx {};
static constexpr __amda_block_idx_t  blockIdx  {};
static constexpr __amda_block_dim_t  blockDim  {};
static constexpr __amda_grid_dim_t   gridDim   {};

/* Device math & bit-manipulation intrinsics */
__device__ __forceinline__ int __popc(unsigned int x) { return __builtin_popcount(x); }
__device__ __forceinline__ int __popcll(unsigned long long x) { return __builtin_popcountll(x); }
__device__ __forceinline__ float __fdiv_rn(float a, float b) { return a / b; }
__device__ __forceinline__ float __fdividef(float a, float b) { return a / b; }
__device__ __forceinline__ double __longlong_as_double(long long x) {
    double r = 0.0;
    __builtin_memcpy(&r, &x, 8);
    return r;
}
__device__ __forceinline__ long long __double_as_longlong(double x) {
    long long r = 0;
    __builtin_memcpy(&r, &x, 8);
    return r;
}
__device__ __forceinline__ int __float_as_int(float x) {
    int r = 0;
    __builtin_memcpy(&r, &x, 4);
    return r;
}
__device__ __forceinline__ float __int_as_float(int x) {
    float r = 0.0f;
    __builtin_memcpy(&r, &x, 4);
    return r;
}
__device__ __forceinline__ unsigned int __float_as_uint(float x) {
    unsigned int r = 0;
    __builtin_memcpy(&r, &x, 4);
    return r;
}
__device__ __forceinline__ float __uint_as_float(unsigned int x) {
    float r = 0.0f;
    __builtin_memcpy(&r, &x, 4);
    return r;
}
template <typename T>
__device__ __forceinline__ T __ldg(const T *ptr) {
    return *ptr;
}
__device__ __forceinline__ int __shfl_down(int var, unsigned int delta, int width = 32) {
    return __shfl_down_sync(0xffffffffu, var, delta, width);
}
__device__ __forceinline__ float __shfl_down(float var, unsigned int delta, int width = 32) {
    return __shfl_down_sync(0xffffffffu, var, delta, width);
}
__device__ __forceinline__ float __expf(float x)   { return __builtin_exp2f(x * 1.4426950408889634f); }
__device__ __forceinline__ float expf(float x)     { return __expf(x); }
__device__ __forceinline__ float exp2f(float x)    { return __builtin_exp2f(x); }
__device__ __forceinline__ float logf(float x)     { return __builtin_logf(x); }
__device__ __forceinline__ float log2f(float x)    { return __builtin_log2f(x); }
__device__ __forceinline__ float cosf(float x)     { return __builtin_cosf(x); }
__device__ __forceinline__ float sinf(float x)     { return __builtin_sinf(x); }
__device__ __forceinline__ float powf(float a, float b) { return __builtin_powf(a, b); }
__device__ __forceinline__ float floorf(float x)   { return __builtin_floorf(x); }
__device__ __forceinline__ float ceilf(float x)    { return __builtin_ceilf(x); }
__device__ __forceinline__ float sqrtf(float x)    { return __builtin_sqrtf(x); }
__device__ __forceinline__ float rsqrtf(float x)   { return 1.0f / __builtin_sqrtf(x); }
__device__ __forceinline__ float fabsf(float x)    { return __builtin_fabsf(x); }
__device__ __forceinline__ double fabs(double x)   { return __builtin_fabs(x); }
__device__ __forceinline__ float fmaf(float a, float b, float c) { return __builtin_fmaf(a, b, c); }
__device__ __forceinline__ float fmaxf(float a, float b) { return __builtin_fmaxf(a, b); }
__device__ __forceinline__ float fminf(float a, float b) { return __builtin_fminf(a, b); }
__device__ __forceinline__ int min(int a, int b) { return a < b ? a : b; }
__device__ __forceinline__ unsigned int min(unsigned int a, unsigned int b) { return a < b ? a : b; }
__device__ __forceinline__ float min(float a, float b) { return __builtin_fminf(a, b); }
__device__ __forceinline__ double min(double a, double b) { return __builtin_fmin(a, b); }
__device__ __forceinline__ int max(int a, int b) { return a > b ? a : b; }
__device__ __forceinline__ unsigned int max(unsigned int a, unsigned int b) { return a > b ? a : b; }
__device__ __forceinline__ float max(float a, float b) { return __builtin_fmaxf(a, b); }
__device__ __forceinline__ double max(double a, double b) { return __builtin_fmax(a, b); }
__device__ __forceinline__ float tanhf(float x) {
    float cx = x > 20.0f ? 20.0f : (x < -20.0f ? -20.0f : x);
    float e2 = __expf(2.0f * cx);
    return (e2 - 1.0f) / (e2 + 1.0f);
}

/* Device atomics */
__device__ __forceinline__ int atomicAdd(int *address, int val) {
    return __atomic_fetch_add(address, val, __ATOMIC_RELAXED);
}
__device__ __forceinline__ unsigned int atomicAdd(unsigned int *address, unsigned int val) {
    return __atomic_fetch_add(address, val, __ATOMIC_RELAXED);
}
__device__ __forceinline__ unsigned long long atomicAdd(unsigned long long *address, unsigned long long val) {
    return __atomic_fetch_add(address, val, __ATOMIC_RELAXED);
}
__device__ __forceinline__ float atomicAdd(float *address, float val) {
#if defined(__NVPTX__)
    float ret;
    asm volatile("atom.global.add.f32 %0, [%1], %2;" : "=f"(ret) : "l"(address), "f"(val) : "memory");
    return ret;
#else
    return __atomic_fetch_add(address, val, __ATOMIC_RELAXED);
#endif
}
__device__ __forceinline__ double atomicAdd(double *address, double val) {
#if defined(__NVPTX__)
    double ret;
    asm volatile("atom.global.add.f64 %0, [%1], %2;" : "=d"(ret) : "l"(address), "d"(val) : "memory");
    return ret;
#else
    return __atomic_fetch_add(address, val, __ATOMIC_RELAXED);
#endif
}
__device__ __forceinline__ int atomicMax(int *address, int val) {
    int old = *address, assumed;
    do {
        assumed = old;
        if (assumed >= val) break;
        old = __sync_val_compare_and_swap(address, assumed, val);
    } while (assumed != old);
    return old;
}
__device__ __forceinline__ int atomicCAS(int *address, int compare, int val) {
    return __sync_val_compare_and_swap(address, compare, val);
}
__device__ __forceinline__ unsigned int atomicCAS(unsigned int *address, unsigned int compare, unsigned int val) {
    return __sync_val_compare_and_swap(address, compare, val);
}
__device__ __forceinline__ unsigned long long atomicCAS(unsigned long long *address, unsigned long long compare, unsigned long long val) {
    return __sync_val_compare_and_swap(address, compare, val);
}

#endif /* AMDA_ON_DEVICE */

#endif /* AMDA_CUDA_DEVICE_H */
