// M9 multi-GPU collective and TP benchmark for AMDA (CUDA/cuBLAS/NCCL APIs).
#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "amda_cublas.h"
#include "amda_cuda.h"
#include "amda_nccl.h"

// Override with -DNRANKS=2 or -DNRANKS=4 for smaller machines.
// The power-of-two buffer sizes must split evenly across ranks.
#ifndef NRANKS
#define NRANKS 8
#endif
#if NRANKS != 2 && NRANKS != 4 && NRANKS != 8
#error "NRANKS must be 2, 4 or 8"
#endif

static float max_error(float current, float error) {
    return isfinite(error) ? fmaxf(current, error) : INFINITY;
}

#define CHECK_CUDA(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            fprintf(stderr, "CUDA error at %s:%d: %d (%s)\n",                  \
                    __FILE__, __LINE__, (int)err__, cudaGetErrorString(err__));\
            exit(1);                                                           \
        }                                                                      \
    } while (0)

#define CHECK_CU(call)                                                         \
    do {                                                                       \
        CUresult res__ = (call);                                               \
        if (res__ != CUDA_SUCCESS) {                                           \
            fprintf(stderr, "CU driver error at %s:%d: %d\n",                  \
                    __FILE__, __LINE__, (int)res__);                           \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

#define CHECK_CUBLAS(call)                                                     \
    do {                                                                       \
        cublasStatus_t st__ = (call);                                          \
        if (st__ != CUBLAS_STATUS_SUCCESS) {                                   \
            fprintf(stderr, "cuBLAS error at %s:%d: %d\n",                     \
                    __FILE__, __LINE__, (int)st__);                            \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

#define CHECK_NCCL(call)                                                       \
    do {                                                                       \
        ncclResult_t nres__ = (call);                                          \
        if (nres__ != ncclSuccess) {                                           \
            fprintf(stderr, "NCCL error at %s:%d: %d (%s)\n",                  \
                    __FILE__, __LINE__, (int)nres__, ncclGetErrorString(nres__));\
            exit(1);                                                           \
        }                                                                      \
    } while (0)

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint16_t f32_to_f16(float f) {
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = x & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t half = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t mid = 1u << (shift - 1u);
        if (rem > mid || (rem == mid && (half & 1u))) half++;
        return (uint16_t)(sign | half);
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
    uint32_t half = (uint32_t)(exp << 10) | (mant >> 13);
    uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) half++;
    return (uint16_t)(sign | half);
}

static float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 127 - 14;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x3ffu;
            out = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7f800000u | (mant << 13);
    } else {
        out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &out, sizeof(f));
    return f;
}

static uint16_t f32_to_bf16(float f) {
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    uint32_t lsb = (x >> 16) & 1u;
    uint32_t rounding_bias = 0x7fffu + lsb;
    return (uint16_t)((x + rounding_bias) >> 16);
}

static float bf16_to_f32(uint16_t b) {
    uint32_t x = (uint32_t)b << 16;
    float f;
    memcpy(&f, &x, sizeof(f));
    return f;
}

typedef struct {
    const char *name;
    ncclDataType_t nccl_dtype;
    cudaDataType_t cuda_dtype;
    size_t elem_size;
    float tol;
} DtypeSpec;

static const DtypeSpec DTYPE_SPECS[] = {
    {"f16",  ncclFloat16,  CUDA_R_16F,  2, 1.5e-2f},
    {"bf16", ncclBfloat16, CUDA_R_16BF, 2, 4.0e-2f},
    {"f32",  ncclFloat32,  CUDA_R_32F,  4, 1.0e-4f},
};

static void fill_pattern_host(void *buf, size_t count, int rank, size_t offset_elems, const DtypeSpec *dt) {
    for (size_t i = 0; i < count; i++) {
        size_t idx = offset_elems + i;
        int pat = (int)((idx * 17u + (size_t)rank * 7u + 3u) % 13u) - 6;
        float val = (float)pat * 0.0625f;
        if (dt->nccl_dtype == ncclFloat16) {
            ((uint16_t *)buf)[i] = f32_to_f16(val);
        } else if (dt->nccl_dtype == ncclBfloat16) {
            ((uint16_t *)buf)[i] = f32_to_bf16(val);
        } else {
            ((float *)buf)[i] = val;
        }
    }
}

static float read_elem_as_f32(const void *buf, size_t idx, const DtypeSpec *dt) {
    if (dt->nccl_dtype == ncclFloat16) {
        return f16_to_f32(((const uint16_t *)buf)[idx]);
    } else if (dt->nccl_dtype == ncclBfloat16) {
        return bf16_to_f32(((const uint16_t *)buf)[idx]);
    } else {
        return ((const float *)buf)[idx];
    }
}

static void write_elem_from_f32(void *buf, size_t idx, float val, const DtypeSpec *dt) {
    if (dt->nccl_dtype == ncclFloat16) {
        ((uint16_t *)buf)[idx] = f32_to_f16(val);
    } else if (dt->nccl_dtype == ncclBfloat16) {
        ((uint16_t *)buf)[idx] = f32_to_bf16(val);
    } else {
        ((float *)buf)[idx] = val;
    }
}

static double expected_allreduce_sum_at(size_t idx, const DtypeSpec *dt) {
    double sum = 0.0;
    for (int r = 0; r < NRANKS; r++) {
        int pat = (int)((idx * 17u + (size_t)r * 7u + 3u) % 13u) - 6;
        float val = (float)pat * 0.0625f;
        if (dt->nccl_dtype == ncclFloat16) val = f16_to_f32(f32_to_f16(val));
        else if (dt->nccl_dtype == ncclBfloat16) val = bf16_to_f32(f32_to_bf16(val));
        sum += (double)val;
    }
    return sum;
}

static void sync_all_streams(cudaStream_t streams[NRANKS]) {
    for (int r = 0; r < NRANKS; r++) {
        CHECK_CUDA(cudaSetDevice(r));
        CHECK_CUDA(cudaStreamSynchronize(streams[r]));
    }
}

static int run_allreduce_bench(ncclComm_t comms[NRANKS], cudaStream_t streams[NRANKS], int max_fail) {
    static const size_t SIZES[] = {
        4u * 1024u,
        16u * 1024u,
        64u * 1024u,
        256u * 1024u,
        1024u * 1024u,
        4u * 1024u * 1024u,
        16u * 1024u * 1024u,
        64u * 1024u * 1024u,
        128u * 1024u * 1024u,
        256u * 1024u * 1024u,
    };
    const size_t n_sizes = sizeof(SIZES) / sizeof(SIZES[0]);
    const size_t max_bytes = SIZES[n_sizes - 1];

    void *d_send[NRANKS];
    void *d_recv[NRANKS];
    void *h_init = malloc(max_bytes);
    void *h_out = malloc(max_bytes);
    if (!h_init || !h_out) {
        fprintf(stderr, "Host malloc failed\n");
        exit(1);
    }

    for (int r = 0; r < NRANKS; r++) {
        CHECK_CUDA(cudaSetDevice(r));
        CHECK_CUDA(cudaMalloc(&d_send[r], max_bytes));
        CHECK_CUDA(cudaMalloc(&d_recv[r], max_bytes));
    }

    printf("\n=== AMDA M9 %d GPUs AllReduce Sweep ===\n", NRANKS);
    printf("%-10s %-6s %-10s %-10s %-10s %-10s %-10s\n",
           "BYTES", "DTYPE", "MODE", "LAT_US", "ALGBW_GBS", "BUSBW_GBS", "MAX_ERR");

    int failures = 0;
    for (size_t di = 0; di < 3; di++) {
        const DtypeSpec *dt = &DTYPE_SPECS[di];
        for (size_t si = 0; si < n_sizes; si++) {
            size_t bytes = SIZES[si];
            size_t count = bytes / dt->elem_size;

            for (int inplace = 0; inplace <= 1; inplace++) {
                // Only run in-place check for representative sizes to keep total run crisp,
                // plus full sweep on out-of-place.
                if (inplace && !(bytes == 256u * 1024u || bytes == 128u * 1024u * 1024u)) {
                    continue;
                }

                for (int r = 0; r < NRANKS; r++) {
                    fill_pattern_host(h_init, count, r, 0, dt);
                    CHECK_CUDA(cudaSetDevice(r));
                    CHECK_CUDA(cudaMemcpy(d_send[r], h_init, bytes, cudaMemcpyHostToDevice));
                    if (!inplace) {
                        CHECK_CUDA(cudaMemset(d_recv[r], 0, bytes));
                    }
                }
                sync_all_streams(streams);

                int warmup = (bytes <= 1024u * 1024u) ? 20 : 5;
                int iters = (bytes <= 256u * 1024u) ? 200 : (bytes <= 16u * 1024u * 1024u ? 40 : 15);

                // Verify accuracy on one clean collective call first (before repeated in-place overwrites).
                CHECK_NCCL(ncclGroupStart());
                for (int r = 0; r < NRANKS; r++) {
                    void *dst = inplace ? d_send[r] : d_recv[r];
                    CHECK_CUDA(cudaSetDevice(r));
                    CHECK_NCCL(ncclAllReduce(d_send[r], dst, count, dt->nccl_dtype, ncclSum, comms[r], streams[r]));
                }
                CHECK_NCCL(ncclGroupEnd());
                sync_all_streams(streams);

                float max_err = 0.0f;
                for (int r = 0; r < NRANKS; r++) {
                    void *dst = inplace ? d_send[r] : d_recv[r];
                    size_t check_elems = count < 4096 ? count : 4096;
                    CHECK_CUDA(cudaSetDevice(r));
                    CHECK_CUDA(cudaMemcpy(h_out, dst, check_elems * dt->elem_size, cudaMemcpyDeviceToHost));
                    for (size_t i = 0; i < check_elems; i++) {
                        float got = read_elem_as_f32(h_out, i, dt);
                        float ref = (float)expected_allreduce_sum_at(i, dt);
                        float err = fabsf(got - ref);
                        max_err = max_error(max_err, err);
                    }
                    // Also check tail elements for large buffers.
                    if (count > 4096) {
                        size_t tail_off = count - 1024;
                        CHECK_CUDA(cudaMemcpy(h_out, (const char *)dst + tail_off * dt->elem_size,
                                              1024 * dt->elem_size, cudaMemcpyDeviceToHost));
                        for (size_t i = 0; i < 1024; i++) {
                            float got = read_elem_as_f32(h_out, i, dt);
                            float ref = (float)expected_allreduce_sum_at(tail_off + i, dt);
                            float err = fabsf(got - ref);
                            max_err = max_error(max_err, err);
                        }
                    }
                }
                if (max_err > dt->tol) {
                    fprintf(stderr, "ACCURACY FAIL AllReduce bytes=%zu dtype=%s inplace=%d max_err=%g > tol=%g\n",
                            bytes, dt->name, inplace, max_err, dt->tol);
                    failures++;
                    if (failures >= max_fail) return failures;
                }

                // Repeated in-place sums grow exponentially. Keep the timed
                // inputs finite after checking one nonzero reduction above.
                if (inplace) {
                    for (int r = 0; r < NRANKS; r++) {
                        CHECK_CUDA(cudaSetDevice(r));
                        CHECK_CUDA(cudaMemset(d_send[r], 0, bytes));
                        CHECK_CUDA(cudaDeviceSynchronize());
                    }
                }

                // Eager timing.
                for (int w = 0; w < warmup; w++) {
                    CHECK_NCCL(ncclGroupStart());
                    for (int r = 0; r < NRANKS; r++) {
                        void *dst = inplace ? d_send[r] : d_recv[r];
                        CHECK_CUDA(cudaSetDevice(r));
                        CHECK_NCCL(ncclAllReduce(d_send[r], dst, count, dt->nccl_dtype, ncclSum, comms[r], streams[r]));
                    }
                    CHECK_NCCL(ncclGroupEnd());
                }
                sync_all_streams(streams);

                double t0 = now_sec();
                for (int it = 0; it < iters; it++) {
                    CHECK_NCCL(ncclGroupStart());
                    for (int r = 0; r < NRANKS; r++) {
                        void *dst = inplace ? d_send[r] : d_recv[r];
                        CHECK_CUDA(cudaSetDevice(r));
                        CHECK_NCCL(ncclAllReduce(d_send[r], dst, count, dt->nccl_dtype, ncclSum, comms[r], streams[r]));
                    }
                    CHECK_NCCL(ncclGroupEnd());
                    // For out-of-place large transfers or small eager latency: sync each step to measure collective step time.
                    sync_all_streams(streams);
                }
                double t1 = now_sec();
                double lat_us = ((t1 - t0) / (double)iters) * 1e6;
                double algbw = ((double)bytes / (lat_us * 1e-6)) / 1e9;
                double busbw = algbw * (2.0 * (double)(NRANKS - 1) / (double)NRANKS);

                printf("%-10zu %-6s %-10s %-10.2f %-10.2f %-10.2f %-10.2e\n",
                       bytes, dt->name, inplace ? "eager-ip" : "eager-op",
                       lat_us, algbw, busbw, max_err);

                // CUDA Graph capture + replay timing (for out-of-place <= 128 MiB).
                if (!inplace && bytes <= 128u * 1024u * 1024u) {
                    cudaGraph_t graphs[NRANKS];
                    cudaGraphExec_t execs[NRANKS];
                    for (int r = 0; r < NRANKS; r++) {
                        CHECK_CUDA(cudaSetDevice(r));
                        CHECK_CUDA(cudaStreamBeginCapture(streams[r], cudaStreamCaptureModeRelaxed));
                    }
                    CHECK_NCCL(ncclGroupStart());
                    for (int r = 0; r < NRANKS; r++) {
                        CHECK_CUDA(cudaSetDevice(r));
                        CHECK_NCCL(ncclAllReduce(d_send[r], d_recv[r], count, dt->nccl_dtype, ncclSum, comms[r], streams[r]));
                    }
                    CHECK_NCCL(ncclGroupEnd());
                    for (int r = 0; r < NRANKS; r++) {
                        CHECK_CUDA(cudaSetDevice(r));
                        CHECK_CUDA(cudaStreamEndCapture(streams[r], &graphs[r]));
                        CHECK_CUDA(cudaGraphInstantiate(&execs[r], graphs[r], 0));
                    }

                    // Re-seed input and verify 1 graph replay accuracy.
                    for (int r = 0; r < NRANKS; r++) {
                        fill_pattern_host(h_init, count, r, 0, dt);
                        CHECK_CUDA(cudaSetDevice(r));
                        CHECK_CUDA(cudaMemcpy(d_send[r], h_init, bytes, cudaMemcpyHostToDevice));
                        CHECK_CUDA(cudaMemset(d_recv[r], 0, bytes));
                        // Finish clearing every rank before any graph can write peer memory.
                        // This barrier is outside the timed replay loop.
                        CHECK_CUDA(cudaDeviceSynchronize());
                    }
                    for (int r = 0; r < NRANKS; r++) {
                        CHECK_CUDA(cudaSetDevice(r));
                        CHECK_CUDA(cudaGraphLaunch(execs[r], streams[r]));
                    }
                    sync_all_streams(streams);

                    float g_err = 0.0f;
                    size_t check_elems = count < 4096 ? count : 4096;
                    for (int r = 0; r < NRANKS; r++) {
                        CHECK_CUDA(cudaSetDevice(r));
                        CHECK_CUDA(cudaMemcpy(h_out, d_recv[r], check_elems * dt->elem_size, cudaMemcpyDeviceToHost));
                        for (size_t i = 0; i < check_elems; i++) {
                            float got = read_elem_as_f32(h_out, i, dt);
                            float ref = (float)expected_allreduce_sum_at(i, dt);
                            float err = fabsf(got - ref);
                            g_err = max_error(g_err, err);
                        }
                    }
                    if (g_err > dt->tol) {
                        fprintf(stderr, "ACCURACY FAIL Graph AllReduce bytes=%zu dtype=%s err=%g\n",
                                bytes, dt->name, g_err);
                        failures++;
                    }

                    for (int w = 0; w < warmup; w++) {
                        for (int r = 0; r < NRANKS; r++) {
                            CHECK_CUDA(cudaSetDevice(r));
                            CHECK_CUDA(cudaGraphLaunch(execs[r], streams[r]));
                        }
                        sync_all_streams(streams);
                    }
                    double gt0 = now_sec();
                    for (int it = 0; it < iters; it++) {
                        for (int r = 0; r < NRANKS; r++) {
                            CHECK_CUDA(cudaSetDevice(r));
                            CHECK_CUDA(cudaGraphLaunch(execs[r], streams[r]));
                        }
                        sync_all_streams(streams);
                    }
                    double gt1 = now_sec();
                    double glat_us = ((gt1 - gt0) / (double)iters) * 1e6;
                    double galgbw = ((double)bytes / (glat_us * 1e-6)) / 1e9;
                    double gbusbw = galgbw * (2.0 * (double)(NRANKS - 1) / (double)NRANKS);

                    printf("%-10zu %-6s %-10s %-10.2f %-10.2f %-10.2f %-10.2e\n",
                           bytes, dt->name, "graph-op",
                           glat_us, galgbw, gbusbw, g_err);

                    if (bytes <= 2u * 1024u * 1024u || bytes >= 128u * 1024u * 1024u) {
                        double pt0 = now_sec();
                        for (int it = 0; it < iters; it++) {
                            for (int r = 0; r < NRANKS; r++) {
                                CHECK_CUDA(cudaSetDevice(r));
                                CHECK_CUDA(cudaGraphLaunch(execs[r], streams[r]));
                            }
                        }
                        sync_all_streams(streams);
                        double pt1 = now_sec();
                        double plat_us = ((pt1 - pt0) / (double)iters) * 1e6;
                        double palgbw = ((double)bytes / (plat_us * 1e-6)) / 1e9;
                        double pbusbw = palgbw * (2.0 * (double)(NRANKS - 1) / (double)NRANKS);
                        printf("%-10zu %-6s %-10s %-10.2f %-10.2f %-10.2f %-10.2e\n",
                               bytes, dt->name, "graph-pipe",
                               plat_us, palgbw, pbusbw, g_err);
                    }

                    for (int r = 0; r < NRANKS; r++) {
                        CHECK_CUDA(cudaSetDevice(r));
                        CHECK_CUDA(cudaGraphExecDestroy(execs[r]));
                        CHECK_CUDA(cudaGraphDestroy(graphs[r]));
                    }
                }
            }
        }
    }

    for (int r = 0; r < NRANKS; r++) {
        CHECK_CUDA(cudaSetDevice(r));
        CHECK_CUDA(cudaFree(d_send[r]));
        CHECK_CUDA(cudaFree(d_recv[r]));
    }
    free(h_init);
    free(h_out);
    return failures;
}

static int run_ag_rs_bench(ncclComm_t comms[NRANKS], cudaStream_t streams[NRANKS]) {
    static const size_t TOTAL_BYTES[] = {256u * 1024u, 16u * 1024u * 1024u, 128u * 1024u * 1024u};
    const size_t n_sizes = sizeof(TOTAL_BYTES) / sizeof(TOTAL_BYTES[0]);
    const size_t max_bytes = TOTAL_BYTES[n_sizes - 1];

    void *d_small[NRANKS];
    void *d_full[NRANKS];
    void *h_init = malloc(max_bytes);
    void *h_out = malloc(max_bytes);
    if (!h_init || !h_out) exit(1);

    for (int r = 0; r < NRANKS; r++) {
        CHECK_CUDA(cudaSetDevice(r));
        CHECK_CUDA(cudaMalloc(&d_small[r], max_bytes / NRANKS));
        CHECK_CUDA(cudaMalloc(&d_full[r], max_bytes));
    }

    printf("\n=== AMDA M9 %d GPUs AllGather & ReduceScatter (FP16 / BF16) ===\n", NRANKS);
    printf("%-14s %-10s %-6s %-10s %-10s %-10s %-10s\n",
           "OP", "TOTAL_B", "DTYPE", "LAT_US", "ALGBW_GBS", "BUSBW_GBS", "MAX_ERR");

    int failures = 0;
    for (size_t di = 0; di < 2; di++) {
        const DtypeSpec *dt = &DTYPE_SPECS[di]; // f16, bf16
        for (size_t si = 0; si < n_sizes; si++) {
            size_t total_b = TOTAL_BYTES[si];
            size_t total_count = total_b / dt->elem_size;
            size_t chunk_b = total_b / NRANKS;
            size_t chunk_count = total_count / NRANKS;
            int warmup = (total_b <= 256u * 1024u) ? 20 : 5;
            int iters = (total_b <= 256u * 1024u) ? 200 : (total_b <= 16u * 1024u * 1024u ? 40 : 15);

            // 1. AllGather
            for (int r = 0; r < NRANKS; r++) {
                fill_pattern_host(h_init, chunk_count, r, 0, dt);
                CHECK_CUDA(cudaSetDevice(r));
                CHECK_CUDA(cudaMemcpy(d_small[r], h_init, chunk_b, cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemset(d_full[r], 0, total_b));
            }
            CHECK_NCCL(ncclGroupStart());
            for (int r = 0; r < NRANKS; r++) {
                CHECK_CUDA(cudaSetDevice(r));
                CHECK_NCCL(ncclAllGather(d_small[r], d_full[r], chunk_count, dt->nccl_dtype, comms[r], streams[r]));
            }
            CHECK_NCCL(ncclGroupEnd());
            sync_all_streams(streams);

            float ag_err = 0.0f;
            for (int r = 0; r < NRANKS; r++) {
                CHECK_CUDA(cudaSetDevice(r));
                // Check first 512 elements of every source rank slice.
                for (int src = 0; src < NRANKS; src++) {
                    size_t nchk = chunk_count < 512 ? chunk_count : 512;
                    fill_pattern_host(h_init, nchk, src, 0, dt);
                    CHECK_CUDA(cudaMemcpy(h_out, (const char *)d_full[r] + (size_t)src * chunk_b,
                                          nchk * dt->elem_size, cudaMemcpyDeviceToHost));
                    for (size_t i = 0; i < nchk; i++) {
                        float err = fabsf(read_elem_as_f32(h_out, i, dt) - read_elem_as_f32(h_init, i, dt));
                        ag_err = max_error(ag_err, err);
                    }
                }
            }
            if (ag_err > 1e-5f) {
                fprintf(stderr, "ACCURACY FAIL AllGather total_b=%zu dtype=%s err=%g\n", total_b, dt->name, ag_err);
                failures++;
            }

            for (int w = 0; w < warmup; w++) {
                CHECK_NCCL(ncclGroupStart());
                for (int r = 0; r < NRANKS; r++) {
                    CHECK_CUDA(cudaSetDevice(r));
                    CHECK_NCCL(ncclAllGather(d_small[r], d_full[r], chunk_count, dt->nccl_dtype, comms[r], streams[r]));
                }
                CHECK_NCCL(ncclGroupEnd());
                sync_all_streams(streams);
            }
            double t0 = now_sec();
            for (int it = 0; it < iters; it++) {
                CHECK_NCCL(ncclGroupStart());
                for (int r = 0; r < NRANKS; r++) {
                    CHECK_CUDA(cudaSetDevice(r));
                    CHECK_NCCL(ncclAllGather(d_small[r], d_full[r], chunk_count, dt->nccl_dtype, comms[r], streams[r]));
                }
                CHECK_NCCL(ncclGroupEnd());
                sync_all_streams(streams);
            }
            double t1 = now_sec();
            double lat_us = ((t1 - t0) / (double)iters) * 1e6;
            double algbw = ((double)total_b / (lat_us * 1e-6)) / 1e9;
            double busbw = algbw * ((double)(NRANKS - 1) / (double)NRANKS);
            printf("%-14s %-10zu %-6s %-10.2f %-10.2f %-10.2f %-10.2e\n",
                   "AllGather", total_b, dt->name, lat_us, algbw, busbw, ag_err);

            // 2. ReduceScatter
            for (int r = 0; r < NRANKS; r++) {
                fill_pattern_host(h_init, total_count, r, 0, dt);
                CHECK_CUDA(cudaSetDevice(r));
                CHECK_CUDA(cudaMemcpy(d_full[r], h_init, total_b, cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemset(d_small[r], 0, chunk_b));
            }
            CHECK_NCCL(ncclGroupStart());
            for (int r = 0; r < NRANKS; r++) {
                CHECK_CUDA(cudaSetDevice(r));
                CHECK_NCCL(ncclReduceScatter(d_full[r], d_small[r], chunk_count, dt->nccl_dtype, ncclSum, comms[r], streams[r]));
            }
            CHECK_NCCL(ncclGroupEnd());
            sync_all_streams(streams);

            float rs_err = 0.0f;
            for (int r = 0; r < NRANKS; r++) {
                size_t nchk = chunk_count < 1024 ? chunk_count : 1024;
                CHECK_CUDA(cudaSetDevice(r));
                CHECK_CUDA(cudaMemcpy(h_out, d_small[r], nchk * dt->elem_size, cudaMemcpyDeviceToHost));
                size_t base_idx = (size_t)r * chunk_count;
                for (size_t i = 0; i < nchk; i++) {
                    float got = read_elem_as_f32(h_out, i, dt);
                    float ref = (float)expected_allreduce_sum_at(base_idx + i, dt);
                    float err = fabsf(got - ref);
                    rs_err = max_error(rs_err, err);
                }
            }
            if (rs_err > dt->tol) {
                fprintf(stderr, "ACCURACY FAIL ReduceScatter total_b=%zu dtype=%s err=%g\n", total_b, dt->name, rs_err);
                failures++;
            }

            for (int w = 0; w < warmup; w++) {
                CHECK_NCCL(ncclGroupStart());
                for (int r = 0; r < NRANKS; r++) {
                    CHECK_CUDA(cudaSetDevice(r));
                    CHECK_NCCL(ncclReduceScatter(d_full[r], d_small[r], chunk_count, dt->nccl_dtype, ncclSum, comms[r], streams[r]));
                }
                CHECK_NCCL(ncclGroupEnd());
                sync_all_streams(streams);
            }
            t0 = now_sec();
            for (int it = 0; it < iters; it++) {
                CHECK_NCCL(ncclGroupStart());
                for (int r = 0; r < NRANKS; r++) {
                    CHECK_CUDA(cudaSetDevice(r));
                    CHECK_NCCL(ncclReduceScatter(d_full[r], d_small[r], chunk_count, dt->nccl_dtype, ncclSum, comms[r], streams[r]));
                }
                CHECK_NCCL(ncclGroupEnd());
                sync_all_streams(streams);
            }
            t1 = now_sec();
            lat_us = ((t1 - t0) / (double)iters) * 1e6;
            algbw = ((double)total_b / (lat_us * 1e-6)) / 1e9;
            busbw = algbw * ((double)(NRANKS - 1) / (double)NRANKS);
            printf("%-14s %-10zu %-6s %-10.2f %-10.2f %-10.2f %-10.2e\n",
                   "ReduceScatter", total_b, dt->name, lat_us, algbw, busbw, rs_err);
        }
    }

    for (int r = 0; r < NRANKS; r++) {
        CHECK_CUDA(cudaSetDevice(r));
        CHECK_CUDA(cudaFree(d_small[r]));
        CHECK_CUDA(cudaFree(d_full[r]));
    }
    free(h_init);
    free(h_out);
    return failures;
}

static int run_tp_decode_graph_bench(ncclComm_t comms[NRANKS], cudaStream_t streams[NRANKS]) {
    typedef struct {
        int M;
        int K_local;
    } TpShape;
    static const TpShape SHAPES[] = {
        {4096, 512},
        {8192, 1024},
    };
    const char *fusion_env = getenv("AMDA_DISABLE_TP_FUSION");
    // This is the requested policy. Actual fusion depends on the captured graph.
    const char *mode_label = "auto";
    if (fusion_env && strcmp(fusion_env, "1") == 0) mode_label = "disabled";
    if (fusion_env && strcmp(fusion_env, "0") == 0) mode_label = "enabled";

    cublasHandle_t handles[NRANKS];
    CUmodule xgmi_mods[NRANKS];
    CUfunction res_f16[NRANKS], res_bf16[NRANKS];
    CUfunction rms_f16[NRANKS], rms_bf16[NRANKS];

    for (int r = 0; r < NRANKS; r++) {
        CHECK_CUDA(cudaSetDevice(r));
        CHECK_CUBLAS(cublasCreate(&handles[r]));
        CHECK_CUBLAS(cublasSetStream(handles[r], streams[r]));
        CHECK_CU(cuModuleLoadData(&xgmi_mods[r], "; AMDA_NCCL_XGMI_MODULE v1"));
        CHECK_CU(cuModuleGetFunction(&res_f16[r], xgmi_mods[r], "amda_tp_residual_add_f16"));
        CHECK_CU(cuModuleGetFunction(&res_bf16[r], xgmi_mods[r], "amda_tp_residual_add_bf16"));
        CHECK_CU(cuModuleGetFunction(&rms_f16[r], xgmi_mods[r], "amda_tp_rmsnorm_f16"));
        CHECK_CU(cuModuleGetFunction(&rms_bf16[r], xgmi_mods[r], "amda_tp_rmsnorm_bf16"));
    }

    printf("\n=== AMDA M9 %d GPUs TP Decode Layer Graph (%s) ===\n", NRANKS, mode_label);
    printf("%-12s %-6s %-10s %-10s %-10s\n",
           "SHAPE(MxKl)", "DTYPE", "MODE", "LAT_US", "MAX_ERR");

    int failures = 0;
    const float eps = 1e-5f;
    const float alpha = 1.0f;
    const float beta = 0.0f;

    for (size_t si = 0; si < sizeof(SHAPES) / sizeof(SHAPES[0]); si++) {
        int M = SHAPES[si].M;
        int K_local = SHAPES[si].K_local;
        for (size_t di = 0; di < 2; di++) {
            const DtypeSpec *dt = &DTYPE_SPECS[di]; // f16, bf16
            size_t elem_sz = dt->elem_size;
            size_t w_bytes = (size_t)M * (size_t)K_local * elem_sz;
            size_t x_bytes = (size_t)K_local * elem_sz;
            size_t v_bytes = (size_t)M * elem_sz;

            void *h_W = malloc(w_bytes);
            void *h_x = malloc(x_bytes);
            void *h_res = malloc(v_bytes);
            void *h_gamma = malloc(v_bytes);
            void *h_out = malloc(v_bytes);
            double *partial_sum = calloc((size_t)M, sizeof(double));
            double *hidden_ref = malloc((size_t)M * sizeof(double));
            if (!h_W || !h_x || !h_res || !h_gamma || !h_out || !partial_sum || !hidden_ref) exit(1);

            for (int m = 0; m < M; m++) {
                float rval = ((float)((m * 5 + 1) % 9) - 4.0f) * 0.0625f;
                float gval = 0.75f + ((float)(m % 5)) * 0.125f;
                write_elem_from_f32(h_res, (size_t)m, rval, dt);
                write_elem_from_f32(h_gamma, (size_t)m, gval, dt);
            }

            void *d_W[NRANKS], *d_x[NRANKS], *d_partial[NRANKS], *d_ar[NRANKS];
            void *d_res[NRANKS], *d_hidden[NRANKS], *d_gamma[NRANKS], *d_norm[NRANKS];

            for (int r = 0; r < NRANKS; r++) {
                for (int m = 0; m < M; m++) {
                    double dot = 0.0;
                    for (int k = 0; k < K_local; k++) {
                        int pat_w = ((m * 13 + k * 7 + r * 3) % 11) - 5;
                        int pat_x = ((k * 5 + r * 11 + 1) % 7) - 3;
                        float wv = (float)pat_w * 0.015625f;
                        float xv = (float)pat_x * 0.03125f;
                        size_t idx = (size_t)m * (size_t)K_local + (size_t)k;
                        write_elem_from_f32(h_W, idx, wv, dt);
                        if (m == 0) write_elem_from_f32(h_x, (size_t)k, xv, dt);
                        float wq = read_elem_as_f32(h_W, idx, dt);
                        float xq = read_elem_as_f32(h_x, (size_t)k, dt);
                        dot += (double)wq * (double)xq;
                    }
                    // Simulate rank intermediate dtype quantization before AllReduce.
                    write_elem_from_f32(h_out, 0, (float)dot, dt);
                    partial_sum[m] += (double)read_elem_as_f32(h_out, 0, dt);
                }

                CHECK_CUDA(cudaSetDevice(r));
                CHECK_CUDA(cudaMalloc(&d_W[r], w_bytes));
                CHECK_CUDA(cudaMalloc(&d_x[r], x_bytes));
                CHECK_CUDA(cudaMalloc(&d_partial[r], v_bytes));
                CHECK_CUDA(cudaMalloc(&d_ar[r], v_bytes));
                CHECK_CUDA(cudaMalloc(&d_res[r], v_bytes));
                CHECK_CUDA(cudaMalloc(&d_hidden[r], v_bytes));
                CHECK_CUDA(cudaMalloc(&d_gamma[r], v_bytes));
                CHECK_CUDA(cudaMalloc(&d_norm[r], v_bytes));

                CHECK_CUDA(cudaMemcpy(d_W[r], h_W, w_bytes, cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_x[r], h_x, x_bytes, cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_res[r], h_res, v_bytes, cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_gamma[r], h_gamma, v_bytes, cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemset(d_norm[r], 0, v_bytes));
            }

            double ss = 0.0;
            for (int m = 0; m < M; m++) {
                double h = partial_sum[m] + (double)read_elem_as_f32(h_res, (size_t)m, dt);
                hidden_ref[m] = h;
                ss += h * h;
            }
            double inv_rms = 1.0 / sqrt(ss / (double)M + (double)eps);

            // Capture one graph per rank: GEMV + AllReduce + ResidualAdd + RMSNorm
            cudaGraph_t graphs[NRANKS];
            cudaGraphExec_t execs[NRANKS];
            uint64_t u_count = (uint64_t)M;
            float f_eps = eps;

            for (int r = 0; r < NRANKS; r++) {
                CHECK_CUDA(cudaSetDevice(r));
                CHECK_CUDA(cudaStreamBeginCapture(streams[r], cudaStreamCaptureModeRelaxed));
                CHECK_CUBLAS(cublasGemmEx(
                    handles[r],
                    CUBLAS_OP_T, CUBLAS_OP_N,
                    M, 1, K_local,
                    &alpha,
                    d_W[r], dt->cuda_dtype, K_local,
                    d_x[r], dt->cuda_dtype, K_local,
                    &beta,
                    d_partial[r], dt->cuda_dtype, M,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT
                ));
            }

            CHECK_NCCL(ncclGroupStart());
            for (int r = 0; r < NRANKS; r++) {
                CHECK_CUDA(cudaSetDevice(r));
                CHECK_NCCL(ncclAllReduce(d_partial[r], d_ar[r], (size_t)M, dt->nccl_dtype, ncclSum, comms[r], streams[r]));
            }
            CHECK_NCCL(ncclGroupEnd());

            for (int r = 0; r < NRANKS; r++) {
                CHECK_CUDA(cudaSetDevice(r));
                void *res_args[] = {&d_hidden[r], &d_ar[r], &d_res[r], &u_count};
                void *rms_args[] = {&d_norm[r], &d_hidden[r], &d_gamma[r], &u_count, &f_eps};
                CUfunction fres = (dt->nccl_dtype == ncclFloat16) ? res_f16[r] : res_bf16[r];
                CUfunction frms = (dt->nccl_dtype == ncclFloat16) ? rms_f16[r] : rms_bf16[r];
                unsigned int grid_res = (unsigned int)((M + 255) / 256);
                CHECK_CU(cuLaunchKernel(fres, grid_res, 1, 1, 256, 1, 1, 0, streams[r], res_args, NULL));
                CHECK_CU(cuLaunchKernel(frms, 1, 1, 1, 256, 1, 1, 0, streams[r], rms_args, NULL));
                CHECK_CUDA(cudaStreamEndCapture(streams[r], &graphs[r]));
                CHECK_CUDA(cudaGraphInstantiate(&execs[r], graphs[r], 0));
            }

            // Launch once and validate norm_out on every rank.
            for (int r = 0; r < NRANKS; r++) {
                CHECK_CUDA(cudaSetDevice(r));
                CHECK_CUDA(cudaGraphLaunch(execs[r], streams[r]));
            }
            sync_all_streams(streams);

            float max_err = 0.0f;
            for (int r = 0; r < NRANKS; r++) {
                CHECK_CUDA(cudaSetDevice(r));
                CHECK_CUDA(cudaMemcpy(h_out, d_norm[r], v_bytes, cudaMemcpyDeviceToHost));
                for (int m = 0; m < M; m++) {
                    double ref = hidden_ref[m] * inv_rms * (double)read_elem_as_f32(h_gamma, (size_t)m, dt);
                    float got = read_elem_as_f32(h_out, (size_t)m, dt);
                    float err = fabsf(got - (float)ref);
                    max_err = max_error(max_err, err);
                }
            }
            float tp_tol = (dt->nccl_dtype == ncclFloat16) ? 1.5e-2f : 5.0e-2f;
            if (max_err > tp_tol) {
                fprintf(stderr, "ACCURACY FAIL TP Decode M=%d K=%d dtype=%s mode=%s max_err=%g\n",
                        M, K_local, dt->name, mode_label, max_err);
                failures++;
            }

            // Warmup & time 200 graph launches.
            for (int w = 0; w < 20; w++) {
                for (int r = 0; r < NRANKS; r++) {
                    CHECK_CUDA(cudaSetDevice(r));
                    CHECK_CUDA(cudaGraphLaunch(execs[r], streams[r]));
                }
                sync_all_streams(streams);
            }
            const int iters = 200;
            double t0 = now_sec();
            for (int it = 0; it < iters; it++) {
                for (int r = 0; r < NRANKS; r++) {
                    CHECK_CUDA(cudaSetDevice(r));
                    CHECK_CUDA(cudaGraphLaunch(execs[r], streams[r]));
                }
                sync_all_streams(streams);
            }
            double t1 = now_sec();
            double lat_us = ((t1 - t0) / (double)iters) * 1e6;

            char shape_buf[32];
            snprintf(shape_buf, sizeof(shape_buf), "%dx%d", M, K_local);
            printf("%-12s %-6s %-10s %-10.2f %-10.2e\n",
                   shape_buf, dt->name, mode_label, lat_us, max_err);

            double pt0 = now_sec();
            for (int it = 0; it < iters; it++) {
                for (int r = 0; r < NRANKS; r++) {
                    CHECK_CUDA(cudaSetDevice(r));
                    CHECK_CUDA(cudaGraphLaunch(execs[r], streams[r]));
                }
            }
            sync_all_streams(streams);
            double pt1 = now_sec();
            double plat_us = ((pt1 - pt0) / (double)iters) * 1e6;
            char pipe_label[32];
            snprintf(pipe_label, sizeof(pipe_label), "%s-pipe", mode_label);
            printf("%-12s %-6s %-10s %-10.2f %-10.2e\n",
                   shape_buf, dt->name, pipe_label, plat_us, max_err);

            for (int r = 0; r < NRANKS; r++) {
                CHECK_CUDA(cudaSetDevice(r));
                CHECK_CUDA(cudaGraphExecDestroy(execs[r]));
                CHECK_CUDA(cudaGraphDestroy(graphs[r]));
                CHECK_CUDA(cudaFree(d_W[r]));
                CHECK_CUDA(cudaFree(d_x[r]));
                CHECK_CUDA(cudaFree(d_partial[r]));
                CHECK_CUDA(cudaFree(d_ar[r]));
                CHECK_CUDA(cudaFree(d_res[r]));
                CHECK_CUDA(cudaFree(d_hidden[r]));
                CHECK_CUDA(cudaFree(d_gamma[r]));
                CHECK_CUDA(cudaFree(d_norm[r]));
            }
            free(h_W);
            free(h_x);
            free(h_res);
            free(h_gamma);
            free(h_out);
            free(partial_sum);
            free(hidden_ref);
        }
    }

    for (int r = 0; r < NRANKS; r++) {
        CHECK_CUDA(cudaSetDevice(r));
        CHECK_CU(cuModuleUnload(xgmi_mods[r]));
        CHECK_CUBLAS(cublasDestroy(handles[r]));
    }
    return failures;
}

int main(int argc, char **argv) {
    int do_allreduce = 1;
    int do_ag_rs = 1;
    int do_tp = 1;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--tp-only") == 0) {
            do_allreduce = 0;
            do_ag_rs = 0;
            do_tp = 1;
        } else if (strcmp(argv[i], "--allreduce-only") == 0) {
            do_allreduce = 1;
            do_ag_rs = 0;
            do_tp = 0;
        }
    }

    int ndev = 0;
    CHECK_CUDA(cudaGetDeviceCount(&ndev));
    if (ndev < NRANKS) {
        fprintf(stderr, "Need %d GPUs, found %d\n", NRANKS, ndev);
        return 1;
    }

    int devs[NRANKS];
    ncclComm_t comms[NRANKS];
    cudaStream_t streams[NRANKS];
    for (int r = 0; r < NRANKS; r++) {
        devs[r] = r;
        CHECK_CUDA(cudaSetDevice(r));
        CHECK_CUDA(cudaStreamCreate(&streams[r]));
    }
    CHECK_NCCL(ncclCommInitAll(comms, NRANKS, devs));

    int failures = 0;
    if (do_allreduce) failures += run_allreduce_bench(comms, streams, 5);
    if (do_ag_rs) failures += run_ag_rs_bench(comms, streams);
    if (do_tp) failures += run_tp_decode_graph_bench(comms, streams);

    for (int r = 0; r < NRANKS; r++) {
        CHECK_CUDA(cudaSetDevice(r));
        CHECK_CUDA(cudaStreamDestroy(streams[r]));
        CHECK_NCCL(ncclCommDestroy(comms[r]));
    }

    printf("\nSUMMARY: failures=%d\n", failures);
    return failures == 0 ? 0 : 1;
}
