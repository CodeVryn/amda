// AMDA M8 MI325X Benchmark & Correctness Harness:
//   [1] 4096^3 FP16 GEMM (cublasHgemm + cublasGemmEx, target >= 600 TFLOP/s) & BF16 GEMM
//   [2] 4096^3 Native FP8 GEMM (cublasLtMatmul E4M3xE4M3 & mixed E4M3xE5M2, target >= 1,050 TFLOP/s)
//       + bit-exact OCP FP8 (-0.0 / subnormals) accuracy test (max_abs_err < 1e-2)
//   [3] Non-square Stream-K GEMM (3584x512x3584, 18944x512x3584, 4096x256x4096) vs Data-Parallel
//   [4] GQA FlashAttention-2 (28Q/4KV, seq=2048, D=128, causal, Br=64 & Br=128, target >= 250 TFLOP/s)
//       + BF16 FlashAttention-2 + PagedAttention (FP16 KV & FP8 E4M3 KV)
//
// Build (Linux):
//   cc -O2 -Icrates/amda-cuda/include -Icrates/amda-cublas/include examples/c_m8_bench.c \
//      -Ltarget/release -lamda_cublas -lamda_cuda -Wl,-rpath,$PWD/target/release -lm -o c_m8_bench
#define _POSIX_C_SOURCE 200112L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "amda_cuda.h"
#include "amda_cublas.h"

#define LT_ATTR_TRANSA 3
#define LT_ATTR_TRANSB 4

#define CHECK_CUDA(expr)                                                              \
    do {                                                                              \
        cudaError_t _e = (expr);                                                      \
        if (_e != cudaSuccess) {                                                      \
            fprintf(stderr, "CUDA error %d (%s) at %s:%d\n", (int)_e,                 \
                    cudaGetErrorString(_e), __FILE__, __LINE__);                      \
            exit(1);                                                                  \
        }                                                                             \
    } while (0)

#define CHECK_CUBLAS(expr)                                                            \
    do {                                                                              \
        cublasStatus_t _s = (expr);                                                   \
        if (_s != CUBLAS_STATUS_SUCCESS) {                                            \
            fprintf(stderr, "cuBLAS error %d at %s:%d\n", (int)_s, __FILE__, __LINE__); \
            exit(1);                                                                  \
        }                                                                             \
    } while (0)

static double elapsed_ms_events(cudaEvent_t s, cudaEvent_t e) {
    float ms = 0.0f;
    CHECK_CUDA(cudaEventSynchronize(e));
    CHECK_CUDA(cudaEventElapsedTime(&ms, s, e));
    return (double)ms;
}

static uint16_t f32_to_f16(float v) {
    uint32_t b;
    memcpy(&b, &v, 4);
    uint32_t sign = (b >> 16) & 0x8000u;
    uint32_t exp_bits = (b >> 23) & 0xFFu;
    uint32_t mant = b & 0x7FFFFFu;
    if (exp_bits == 0xFFu) {
        return (uint16_t)(mant == 0u ? (sign | 0x7C00u) : (sign | 0x7E00u | (mant >> 13)));
    }
    int32_t exp = (int32_t)exp_bits - 127;
    if (exp > 15) return (uint16_t)(sign | 0x7C00u);
    if (exp < -14) {
        if (exp < -25) return (uint16_t)sign;
        uint32_t total_shift = (uint32_t)(-14 - exp) + 13u;
        uint32_t full_mant = mant | 0x00800000u;
        uint32_t half_lsb = 1u << (total_shift - 1u);
        uint32_t trunc = full_mant >> total_shift;
        uint32_t rem = full_mant & (half_lsb - 1u);
        uint32_t round_up = ((full_mant & half_lsb) != 0u) && (rem != 0u || (trunc & 1u) != 0u);
        return (uint16_t)(sign | (trunc + round_up));
    }
    uint32_t rounded = mant + 0x0FFFu + ((mant >> 13) & 1u);
    uint32_t combined = ((uint32_t)(exp + 15) << 10) + (rounded >> 13);
    if (combined >= 0x7C00u) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | combined);
}

static float f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (uint32_t)((h >> 10) & 0x1Fu);
    uint32_t m = (uint32_t)(h & 0x3FFu);
    uint32_t b;
    if (e == 0) {
        if (m == 0) {
            b = s;
        } else {
            int k = -14;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                k--;
            }
            m &= 0x3FFu;
            b = s | ((uint32_t)(k + 127) << 23) | (m << 13);
        }
    } else if (e == 31) {
        b = s | 0x7F800000u | (m << 13);
    } else {
        b = s | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    memcpy(&out, &b, 4);
    return out;
}

static uint16_t f32_to_bf16(float v) {
    uint32_t b;
    memcpy(&b, &v, 4);
    uint32_t lsb = (b >> 16) & 1u;
    return (uint16_t)((b + 0x7FFFu + lsb) >> 16);
}

static float bf16_to_f32(uint16_t h) {
    uint32_t b = (uint32_t)h << 16;
    float out;
    memcpy(&out, &b, 4);
    return out;
}

static uint8_t encode_e4m3(int sign, int exp4, int mant3) {
    return (uint8_t)(((sign & 1) << 7) | ((exp4 & 0xF) << 3) | (mant3 & 7));
}

static float e4m3_to_f32(uint8_t b) {
    float s = (b & 0x80u) ? -1.0f : 1.0f;
    int abs7 = b & 0x7Fu;
    if (abs7 == 0x7F) return NAN;
    int e = abs7 >> 3;
    int m = abs7 & 7;
    if (e == 0) return s * ((float)m / 8.0f) * (1.0f / 64.0f);
    return s * (1.0f + (float)m / 8.0f) * ldexpf(1.0f, e - 7);
}

static float e5m2_to_f32(uint8_t b) {
    uint16_t h = (uint16_t)((uint16_t)b << 8);
    return f16_to_f32(h);
}

static double check_gemm_sample_tn(
    int m, int n, int k,
    const float *a_f32, int lda,
    const float *b_f32, int ldb,
    const float *c_f32, int ldc,
    int sample_rows, int sample_cols
) {
    double max_err = 0.0;
    for (int i = 0; i < m; i += (m / sample_rows > 0 ? m / sample_rows : 1)) {
        for (int j = 0; j < n; j += (n / sample_cols > 0 ? n / sample_cols : 1)) {
            double acc = 0.0;
            for (int p = 0; p < k; p++) {
                acc += (double)a_f32[(size_t)i * lda + p] * (double)b_f32[(size_t)j * ldb + p];
            }
            double err = fabs((double)c_f32[(size_t)j * ldc + i] - acc);
            if (err > max_err) max_err = err;
        }
    }
    return max_err;
}

static int run_fp8_edge_test(cublasLtHandle_t lt) {
    const int M = 128, N = 128, K = 128;
    uint8_t *hA = (uint8_t *)malloc((size_t)M * K);
    uint8_t *hB = (uint8_t *)malloc((size_t)N * K);
    float *hAf = (float *)malloc((size_t)M * K * 4);
    float *hBf = (float *)malloc((size_t)N * K * 4);
    float *hCf = (float *)calloc((size_t)M * N, sizeof(float));
    if (!hA || !hB || !hAf || !hBf || !hCf) exit(1);

    for (size_t i = 0; i < (size_t)M * K; i++) {
        uint8_t v;
        if (i % 7 == 0) v = 0x80u; /* -0.0 in OCP E4M3 (0x80 = NaN on FNUZ without sanitizer!) */
        else if (i % 7 == 1) v = encode_e4m3((int)(i & 1), 0, (int)((i % 6) + 1)); /* subnormal */
        else v = encode_e4m3((int)(i & 1), 4 + (int)(i % 4), (int)(i % 8));
        hA[i] = v;
        hAf[i] = e4m3_to_f32(v);
    }
    for (size_t i = 0; i < (size_t)N * K; i++) {
        uint8_t v = (i % 5 == 0) ? 0x80u : encode_e4m3((int)(i & 1), 5 + (int)(i % 3), (int)(i % 8));
        hB[i] = v;
        hBf[i] = e4m3_to_f32(v);
    }

    void *dA = NULL, *dB = NULL, *dC = NULL;
    CHECK_CUDA(cudaMalloc(&dA, (size_t)M * K));
    CHECK_CUDA(cudaMalloc(&dB, (size_t)N * K));
    CHECK_CUDA(cudaMalloc(&dC, (size_t)M * N * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(dA, hA, (size_t)M * K, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dB, hB, (size_t)N * K, cudaMemcpyHostToDevice));

    cublasLtMatmulDesc_t desc;
    cublasLtMatrixLayout_t lA, lB, lC;
    CHECK_CUBLAS(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    int ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(desc, LT_ATTR_TRANSA, &ta, sizeof(ta)));
    CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(desc, LT_ATTR_TRANSB, &tb, sizeof(tb)));
    CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&lA, CUDA_R_8F_E4M3, K, M, K));
    CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&lB, CUDA_R_8F_E4M3, K, N, K));
    CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&lC, CUDA_R_32F, M, N, M));

    float alpha = 1.0f, beta = 0.0f;
    CHECK_CUBLAS(cublasLtMatmul(lt, desc, &alpha, dA, lA, dB, lB, &beta, dC, lC, dC, lC, NULL, NULL, 0, NULL));
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(hCf, dC, (size_t)M * N * sizeof(float), cudaMemcpyDeviceToHost));
    double err = check_gemm_sample_tn(M, N, K, hAf, K, hBf, K, hCf, M, 64, 64);
    printf("  [FP8 -0.0/subnormal check 128^3] max_abs_err = %.6f %s\n",
           err, err < 1e-2 ? "PASS" : "FAIL");

    cublasLtMatrixLayoutDestroy(lA);
    cublasLtMatrixLayoutDestroy(lB);
    cublasLtMatrixLayoutDestroy(lC);
    cublasLtMatmulDescDestroy(desc);
    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
    free(hA); free(hB); free(hAf); free(hBf); free(hCf);
    return err < 1e-2 ? 0 : 1;
}

static double bench_gemm_std(
    cublasHandle_t h, int M, int N, int K,
    cudaDataType_t dtype, int warmup, int iters,
    const char *label, double *out_err
) {
    size_t esz = 2;
    size_t szA = (size_t)M * K * esz;
    size_t szB = (size_t)N * K * esz;
    size_t szC = (size_t)M * N * esz;
    uint16_t *hA = (uint16_t *)malloc(szA);
    uint16_t *hB = (uint16_t *)malloc(szB);
    uint16_t *hC = (uint16_t *)malloc(szC);
    float *hAf = (float *)malloc((size_t)M * K * 4);
    float *hBf = (float *)malloc((size_t)N * K * 4);
    float *hCf = (float *)malloc((size_t)M * N * 4);
    if (!hA || !hB || !hC || !hAf || !hBf || !hCf) exit(1);

    int is_bf16 = (dtype == CUDA_R_16BF);
    for (size_t i = 0; i < (size_t)M * K; i++) {
        float v = ((float)((int)(i % 13) - 6)) * 0.0625f;
        hA[i] = is_bf16 ? f32_to_bf16(v) : f32_to_f16(v);
        hAf[i] = is_bf16 ? bf16_to_f32(hA[i]) : f16_to_f32(hA[i]);
    }
    for (size_t i = 0; i < (size_t)N * K; i++) {
        float v = ((float)((int)((i * 3) % 11) - 5)) * 0.0625f;
        hB[i] = is_bf16 ? f32_to_bf16(v) : f32_to_f16(v);
        hBf[i] = is_bf16 ? bf16_to_f32(hB[i]) : f16_to_f32(hB[i]);
    }

    void *dA = NULL, *dB = NULL, *dC = NULL;
    CHECK_CUDA(cudaMalloc(&dA, szA));
    CHECK_CUDA(cudaMalloc(&dB, szB));
    CHECK_CUDA(cudaMalloc(&dC, szC));
    CHECK_CUDA(cudaMemcpy(dA, hA, szA, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dB, hB, szB, cudaMemcpyHostToDevice));

    float alpha = 1.0f, beta = 0.0f;
    uint16_t alpha_h = f32_to_f16(1.0f), beta_h = f32_to_f16(0.0f);
    cublasComputeType_t ctype = CUBLAS_COMPUTE_32F;

    for (int i = 0; i < warmup; i++) {
        if (!is_bf16 && i == 0) {
            CHECK_CUBLAS(cublasHgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &alpha_h, dA, K, dB, K, &beta_h, dC, M));
        } else {
            CHECK_CUBLAS(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &alpha, dA, dtype, K, dB, dtype, K, &beta, dC, dtype, M, ctype, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    CHECK_CUDA(cudaEventRecord(ev0, NULL));
    for (int i = 0; i < iters; i++) {
        CHECK_CUBLAS(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &alpha, dA, dtype, K, dB, dtype, K, &beta, dC, dtype, M, ctype, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    CHECK_CUDA(cudaEventRecord(ev1, NULL));
    double ms = elapsed_ms_events(ev0, ev1) / (double)iters;

    CHECK_CUDA(cudaMemcpy(hC, dC, szC, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < (size_t)M * N; i++) hCf[i] = is_bf16 ? bf16_to_f32(hC[i]) : f16_to_f32(hC[i]);
    double err = check_gemm_sample_tn(M, N, K, hAf, K, hBf, K, hCf, M, 16, 16);
    if (out_err) *out_err = err;
    double flops = 2.0 * (double)M * (double)N * (double)K;
    double tflops = (flops / (ms * 1e-3)) / 1e12;
    printf("  [%-28s] %5dx%-5dx%-5d | %6.3f ms | %7.2f TFLOP/s | err=%.5f\n",
           label, M, N, K, ms, tflops, err);

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    free(hA); free(hB); free(hAf); free(hBf); free(hCf);
    return tflops;
}

static double bench_gemm_fp8_lt(
    cublasLtHandle_t lt, int M, int N, int K,
    cudaDataType_t typeA, cudaDataType_t typeB, int warmup, int iters,
    const char *label, double *out_err
) {
    uint8_t *hA = (uint8_t *)malloc((size_t)M * K);
    uint8_t *hB = (uint8_t *)malloc((size_t)N * K);
    uint16_t *hC = (uint16_t *)malloc((size_t)M * N * 2);
    float *hAf = (float *)malloc((size_t)M * K * 4);
    float *hBf = (float *)malloc((size_t)N * K * 4);
    float *hCf = (float *)malloc((size_t)M * N * 4);
    if (!hA || !hB || !hC || !hAf || !hBf || !hCf) exit(1);

    for (size_t i = 0; i < (size_t)M * K; i++) {
        uint8_t v = (typeA == CUDA_R_8F_E4M3)
            ? encode_e4m3((int)(i & 1), 3 + (int)(i % 3), (int)(i % 8))
            : (uint8_t)((((int)(i & 1)) << 7) | ((11 + (int)(i % 3)) << 2) | (int)(i & 3));
        hA[i] = v;
        hAf[i] = (typeA == CUDA_R_8F_E4M3) ? e4m3_to_f32(v) : e5m2_to_f32(v);
    }
    for (size_t i = 0; i < (size_t)N * K; i++) {
        uint8_t v = (typeB == CUDA_R_8F_E4M3)
            ? encode_e4m3((int)((i >> 1) & 1), 3 + (int)(i % 3), (int)(i % 8))
            : (uint8_t)((((int)((i >> 1) & 1)) << 7) | ((11 + (int)(i % 3)) << 2) | (int)(i & 3));
        hB[i] = v;
        hBf[i] = (typeB == CUDA_R_8F_E4M3) ? e4m3_to_f32(v) : e5m2_to_f32(v);
    }

    void *dA = NULL, *dB = NULL, *dC = NULL;
    CHECK_CUDA(cudaMalloc(&dA, (size_t)M * K));
    CHECK_CUDA(cudaMalloc(&dB, (size_t)N * K));
    CHECK_CUDA(cudaMalloc(&dC, (size_t)M * N * 2));
    CHECK_CUDA(cudaMemcpy(dA, hA, (size_t)M * K, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dB, hB, (size_t)N * K, cudaMemcpyHostToDevice));

    cublasLtMatmulDesc_t desc;
    cublasLtMatrixLayout_t lA, lB, lC;
    CHECK_CUBLAS(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    int ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(desc, LT_ATTR_TRANSA, &ta, sizeof(ta)));
    CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(desc, LT_ATTR_TRANSB, &tb, sizeof(tb)));
    CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&lA, typeA, K, M, K));
    CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&lB, typeB, K, N, K));
    CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&lC, CUDA_R_16F, M, N, M));

    float alpha = 1.0f, beta = 0.0f;
    for (int i = 0; i < warmup; i++) {
        CHECK_CUBLAS(cublasLtMatmul(lt, desc, &alpha, dA, lA, dB, lB, &beta, dC, lC, dC, lC, NULL, NULL, 0, NULL));
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    CHECK_CUDA(cudaEventRecord(ev0, NULL));
    for (int i = 0; i < iters; i++) {
        CHECK_CUBLAS(cublasLtMatmul(lt, desc, &alpha, dA, lA, dB, lB, &beta, dC, lC, dC, lC, NULL, NULL, 0, NULL));
    }
    CHECK_CUDA(cudaEventRecord(ev1, NULL));
    double ms = elapsed_ms_events(ev0, ev1) / (double)iters;

    CHECK_CUDA(cudaMemcpy(hC, dC, (size_t)M * N * 2, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < (size_t)M * N; i++) hCf[i] = f16_to_f32(hC[i]);
    double err = check_gemm_sample_tn(M, N, K, hAf, K, hBf, K, hCf, M, 16, 16);
    if (out_err) *out_err = err;
    double tflops = (2.0 * (double)M * (double)N * (double)K / (ms * 1e-3)) / 1e12;
    printf("  [%-28s] %5dx%-5dx%-5d | %6.3f ms | %7.2f TFLOP/s | err=%.5f\n",
           label, M, N, K, ms, tflops, err);

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cublasLtMatrixLayoutDestroy(lA);
    cublasLtMatrixLayoutDestroy(lB);
    cublasLtMatrixLayoutDestroy(lC);
    cublasLtMatmulDescDestroy(desc);
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    free(hA); free(hB); free(hAf); free(hBf); free(hCf);
    return tflops;
}

static double check_fa2_cpu_sample(
    const float *q, const float *k, const float *v, const float *o,
    int nh_q, int nh_kv, int sq, int skv, int d, float scale, int causal
) {
    int grp = nh_q / nh_kv;
    int q_off = causal ? (skv > sq ? skv - sq : 0) : 0;
    float *scores = (float *)malloc((size_t)skv * 4);
    if (!scores) exit(1);
    double max_err = 0.0;
    int qs_check[4] = {0, sq / 3, (2 * sq) / 3, sq - 1};
    for (int hq = 0; hq < nh_q; hq += (nh_q >= 4 ? nh_q / 4 : 1)) {
        int hkv = hq / grp;
        for (int qi_i = 0; qi_i < 4; qi_i++) {
            int qi = qs_check[qi_i];
            if (qi < 0 || qi >= sq) continue;
            const float *qr = q + ((size_t)hq * sq + qi) * d;
            const float *orow = o + ((size_t)hq * sq + qi) * d;
            float mx = -1e30f;
            int lim = causal ? (qi + q_off + 1 < skv ? qi + q_off + 1 : skv) : skv;
            for (int kj = 0; kj < lim; kj++) {
                const float *kr = k + ((size_t)hkv * skv + kj) * d;
                float dot = 0.0f;
                for (int di = 0; di < d; di++) dot += qr[di] * kr[di];
                float s = dot * scale;
                scores[kj] = s;
                if (s > mx) mx = s;
            }
            float sum = 0.0f;
            for (int kj = 0; kj < lim; kj++) {
                float p = expf(scores[kj] - mx);
                scores[kj] = p;
                sum += p;
            }
            for (int di = 0; di < d; di++) {
                double acc = 0.0;
                float inv = sum > 0.0f ? (1.0f / sum) : 0.0f;
                for (int kj = 0; kj < lim; kj++) {
                    acc += (double)(scores[kj] * inv) * (double)v[((size_t)hkv * skv + kj) * d + di];
                }
                double err = fabs((double)orow[di] - acc);
                if (err > max_err) max_err = err;
            }
        }
    }
    free(scores);
    return max_err;
}

static double bench_fa2(cublasHandle_t h, int is_bf16, const char *br_env, const char *label, double *out_err) {
    const int B = 1, NHQ = 28, NHKV = 4, SQ = 2048, SKV = 2048, D = 128, causal = 1;
    if (br_env) setenv("AMDA_FA2_BR", br_env, 1);
    else unsetenv("AMDA_FA2_BR");

    size_t q_elems = (size_t)B * NHQ * SQ * D;
    size_t kv_elems = (size_t)B * NHKV * SKV * D;
    uint16_t *hQ = (uint16_t *)malloc(q_elems * 2);
    uint16_t *hK = (uint16_t *)malloc(kv_elems * 2);
    uint16_t *hV = (uint16_t *)malloc(kv_elems * 2);
    uint16_t *hO = (uint16_t *)malloc(q_elems * 2);
    float *hQf = (float *)malloc(q_elems * 4);
    float *hKf = (float *)malloc(kv_elems * 4);
    float *hVf = (float *)malloc(kv_elems * 4);
    float *hOf = (float *)malloc(q_elems * 4);
    if (!hQ || !hK || !hV || !hO || !hQf || !hKf || !hVf || !hOf) exit(1);

    for (size_t i = 0; i < q_elems; i++) {
        float v = ((float)((int)((i * 7 + 3) % 29) - 14)) * 0.0625f;
        hQ[i] = is_bf16 ? f32_to_bf16(v) : f32_to_f16(v);
        hQf[i] = is_bf16 ? bf16_to_f32(hQ[i]) : f16_to_f32(hQ[i]);
    }
    for (size_t i = 0; i < kv_elems; i++) {
        float vk = ((float)((int)((i * 11 + 5) % 23) - 11)) * 0.0625f;
        float vv = ((float)((int)((i * 13 + 7) % 19) - 9)) * 0.0625f;
        hK[i] = is_bf16 ? f32_to_bf16(vk) : f32_to_f16(vk);
        hV[i] = is_bf16 ? f32_to_bf16(vv) : f32_to_f16(vv);
        hKf[i] = is_bf16 ? bf16_to_f32(hK[i]) : f16_to_f32(hK[i]);
        hVf[i] = is_bf16 ? bf16_to_f32(hV[i]) : f16_to_f32(hV[i]);
    }

    void *dQ = NULL, *dK = NULL, *dV = NULL, *dO = NULL;
    CHECK_CUDA(cudaMalloc(&dQ, q_elems * 2));
    CHECK_CUDA(cudaMalloc(&dK, kv_elems * 2));
    CHECK_CUDA(cudaMalloc(&dV, kv_elems * 2));
    CHECK_CUDA(cudaMalloc(&dO, q_elems * 2));
    CHECK_CUDA(cudaMemcpy(dQ, hQ, q_elems * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dK, hK, kv_elems * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dV, hV, kv_elems * 2, cudaMemcpyHostToDevice));

    float scale = 1.0f / sqrtf((float)D);
    for (int i = 0; i < 60; i++) {
        if (is_bf16) {
            CHECK_CUBLAS(amdaFlashAttentionBf16(h, dQ, dK, dV, dO, B, NHQ, NHKV, SQ, SKV, D, scale, causal));
        } else {
            CHECK_CUBLAS(amdaFlashAttentionF16(h, dQ, dK, dV, dO, B, NHQ, NHKV, SQ, SKV, D, scale, causal));
        }
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    CHECK_CUDA(cudaEventRecord(ev0, NULL));
    const int iters = 20;
    for (int i = 0; i < iters; i++) {
        if (is_bf16) {
            CHECK_CUBLAS(amdaFlashAttentionBf16(h, dQ, dK, dV, dO, B, NHQ, NHKV, SQ, SKV, D, scale, causal));
        } else {
            CHECK_CUBLAS(amdaFlashAttentionF16(h, dQ, dK, dV, dO, B, NHQ, NHKV, SQ, SKV, D, scale, causal));
        }
    }
    CHECK_CUDA(cudaEventRecord(ev1, NULL));
    double ms = elapsed_ms_events(ev0, ev1) / (double)iters;

    CHECK_CUDA(cudaMemcpy(hO, dO, q_elems * 2, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < q_elems; i++) hOf[i] = is_bf16 ? bf16_to_f32(hO[i]) : f16_to_f32(hO[i]);
    double err = check_fa2_cpu_sample(hQf, hKf, hVf, hOf, NHQ, NHKV, SQ, SKV, D, scale, causal);
    if (out_err) *out_err = err;
    /* Causal FA2 FLOPs = 2 * B * NHQ * SQ * SKV * D (half of 4*...) */
    double flops = 2.0 * (double)B * (double)NHQ * (double)SQ * (double)SKV * (double)D;
    double tflops = (flops / (ms * 1e-3)) / 1e12;
    printf("  [%-28s] 28Q/4KV S=%d D=%d | %6.3f ms | %7.2f TFLOP/s | err=%.5f\n",
           label, SQ, D, ms, tflops, err);

    unsetenv("AMDA_FA2_BR");
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(dQ); cudaFree(dK); cudaFree(dV); cudaFree(dO);
    free(hQ); free(hK); free(hV); free(hO); free(hQf); free(hKf); free(hVf); free(hOf);
    return tflops;
}

static int run_paged_fa2_test(cublasHandle_t h, int fp8_kv) {
    const int B = 2, NHQ = 8, NHKV = 2, SQ = 128, D = 128, BS = 16, MAX_BPS = 32;
    int cl[2] = {300, 196};
    int bt[2 * 32];
    int total_blocks = 0;
    for (int bi = 0; bi < B; bi++) {
        int nb = (cl[bi] + BS - 1) / BS;
        total_blocks += nb;
    }
    for (int i = 0; i < B * MAX_BPS; i++) bt[i] = 0;
    int cur = total_blocks - 1;
    for (int bi = 0; bi < B; bi++) {
        int nb = (cl[bi] + BS - 1) / BS;
        for (int lb = 0; lb < nb; lb++) bt[bi * MAX_BPS + lb] = cur--;
    }

    size_t q_elems = (size_t)B * NHQ * SQ * D;
    size_t cache_elems = (size_t)total_blocks * NHKV * BS * D;
    uint16_t *hQ = (uint16_t *)malloc(q_elems * 2);
    uint16_t *hO = (uint16_t *)malloc(q_elems * 2);
    float *hQf = (float *)malloc(q_elems * 4);
    float *hKf = (float *)malloc(cache_elems * 4);
    float *hVf = (float *)malloc(cache_elems * 4);
    uint16_t *hK16 = fp8_kv ? NULL : (uint16_t *)malloc(cache_elems * 2);
    uint16_t *hV16 = fp8_kv ? NULL : (uint16_t *)malloc(cache_elems * 2);
    uint8_t *hK8 = fp8_kv ? (uint8_t *)malloc(cache_elems) : NULL;
    uint8_t *hV8 = fp8_kv ? (uint8_t *)malloc(cache_elems) : NULL;

    for (size_t i = 0; i < q_elems; i++) {
        float v = ((float)((int)((i * 7 + 1) % 21) - 10)) * 0.0625f;
        hQ[i] = f32_to_f16(v);
        hQf[i] = f16_to_f32(hQ[i]);
    }
    for (size_t i = 0; i < cache_elems; i++) {
        if (fp8_kv) {
            hK8[i] = encode_e4m3((int)(i & 1), 4 + (int)(i % 4), (int)(i % 8));
            hV8[i] = encode_e4m3((int)((i >> 1) & 1), 4 + (int)((i + 2) % 4), (int)(i % 8));
            hKf[i] = e4m3_to_f32(hK8[i]);
            hVf[i] = e4m3_to_f32(hV8[i]);
        } else {
            float vk = ((float)((int)((i * 5 + 3) % 17) - 8)) * 0.0625f;
            float vv = ((float)((int)((i * 9 + 2) % 15) - 7)) * 0.0625f;
            hK16[i] = f32_to_f16(vk);
            hV16[i] = f32_to_f16(vv);
            hKf[i] = f16_to_f32(hK16[i]);
            hVf[i] = f16_to_f32(hV16[i]);
        }
    }

    void *dQ = NULL, *dK = NULL, *dV = NULL, *dO = NULL, *dBT = NULL, *dCL = NULL;
    CHECK_CUDA(cudaMalloc(&dQ, q_elems * 2));
    CHECK_CUDA(cudaMalloc(&dO, q_elems * 2));
    CHECK_CUDA(cudaMalloc(&dBT, sizeof(bt)));
    CHECK_CUDA(cudaMalloc(&dCL, sizeof(cl)));
    CHECK_CUDA(cudaMalloc(&dK, fp8_kv ? cache_elems : cache_elems * 2));
    CHECK_CUDA(cudaMalloc(&dV, fp8_kv ? cache_elems : cache_elems * 2));
    CHECK_CUDA(cudaMemcpy(dQ, hQ, q_elems * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dBT, bt, sizeof(bt), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dCL, cl, sizeof(cl), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dK, fp8_kv ? (void *)hK8 : (void *)hK16, fp8_kv ? cache_elems : cache_elems * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dV, fp8_kv ? (void *)hV8 : (void *)hV16, fp8_kv ? cache_elems : cache_elems * 2, cudaMemcpyHostToDevice));

    float scale = 1.0f / sqrtf((float)D), k_sc = 0.5f, v_sc = 0.25f;
    CHECK_CUBLAS(amdaFlashAttentionPaged(
        h, dQ, dK, dV, dO, (const int *)dBT, (const int *)dCL,
        B, NHQ, NHKV, SQ, D, BS, MAX_BPS, scale, 1, fp8_kv, k_sc, v_sc
    ));
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(hO, dO, q_elems * 2, cudaMemcpyDeviceToHost));

    double max_err = 0.0;
    int grp = NHQ / NHKV;
    float sc_eff = fp8_kv ? scale * k_sc : scale;
    float vs_eff = fp8_kv ? v_sc : 1.0f;
    float probs[512];
    for (int bi = 0; bi < B; bi++) {
        int skv = cl[bi];
        int q_off = skv - SQ;
        for (int hq = 0; hq < NHQ; hq += 2) {
            int hkv = hq / grp;
            for (int qi = 0; qi < SQ; qi += 31) {
                const float *qr = hQf + (((size_t)bi * NHQ + hq) * SQ + qi) * D;
                const uint16_t *orow = hO + (((size_t)bi * NHQ + hq) * SQ + qi) * D;
                float mx = -1e30f;
                int lim = qi + q_off + 1;
                for (int kj = 0; kj < lim; kj++) {
                    int pb = bt[bi * MAX_BPS + (kj / BS)];
                    int ib = kj % BS;
                    const float *kr = hKf + (((size_t)pb * NHKV + hkv) * BS + ib) * D;
                    float dot = 0.0f;
                    for (int di = 0; di < D; di++) dot += qr[di] * kr[di];
                    probs[kj] = dot * sc_eff;
                    if (probs[kj] > mx) mx = probs[kj];
                }
                float sum = 0.0f;
                for (int kj = 0; kj < lim; kj++) {
                    probs[kj] = expf(probs[kj] - mx);
                    sum += probs[kj];
                }
                float inv = vs_eff / sum;
                for (int di = 0; di < D; di++) {
                    double acc = 0.0;
                    for (int kj = 0; kj < lim; kj++) {
                        int pb = bt[bi * MAX_BPS + (kj / BS)];
                        int ib = kj % BS;
                        acc += (double)(probs[kj] * inv) * (double)hVf[(((size_t)pb * NHKV + hkv) * BS + ib) * D + di];
                    }
                    double err = fabs((double)f16_to_f32(orow[di]) - acc);
                    if (err > max_err) max_err = err;
                }
            }
        }
    }
    printf("  [PagedAttention %-8s] B=%d 8Q/2KV bs=%d  | max_abs_err = %.5f %s\n",
           fp8_kv ? "FP8 E4M3" : "FP16 KV", B, BS, max_err, max_err < 1e-2 ? "PASS" : "FAIL");

    cudaFree(dQ); cudaFree(dO); cudaFree(dBT); cudaFree(dCL); cudaFree(dK); cudaFree(dV);
    free(hQ); free(hO); free(hQf); free(hKf); free(hVf);
    free(hK16); free(hV16); free(hK8); free(hV8);
    return max_err < 1e-2 ? 0 : 1;
}

int main(void) {
    CHECK_CUDA(cudaSetDevice(0));
    cublasHandle_t h;
    cublasLtHandle_t lt;
    CHECK_CUBLAS(cublasCreate(&h));
    CHECK_CUBLAS(cublasLtCreate(&lt));

    int fails = 0;
    printf("=== M8 [1] Large GEMM Benchmarks (4096^3) ===\n");
    double err = 0.0;
    double fp16_tf = bench_gemm_std(h, 4096, 4096, 4096, CUDA_R_16F, 150, 50, "FP16 GEMM (tile256)", &err);
    if (err >= 1e-2) fails++;
    bench_gemm_std(h, 4096, 4096, 4096, CUDA_R_16BF, 150, 50, "BF16 GEMM (tile256)", &err);
    if (err >= 1e-2) fails++;

    printf("\n=== M8 [2] Native FP8 GEMM Benchmarks (4096^3) ===\n");
    double fp8_tf = bench_gemm_fp8_lt(lt, 4096, 4096, 4096, CUDA_R_8F_E4M3, CUDA_R_8F_E4M3, 300, 50, "FP8 E4M3xE4M3 (tile256)", &err);
    if (err >= 1e-2) fails++;
    bench_gemm_fp8_lt(lt, 4096, 4096, 4096, CUDA_R_8F_E4M3, CUDA_R_8F_E5M2, 300, 50, "FP8 E4M3xE5M2 (tile256)", &err);
    if (err >= 1e-2) fails++;
    fails += run_fp8_edge_test(lt);

    printf("\n=== M8 [3] Non-Square Stream-K vs Data-Parallel ===\n");
    const int sk_shapes[3][3] = {
        {3584, 512, 3584},
        {18944, 512, 3584},
        {4096, 256, 4096},
    };
    for (int i = 0; i < 3; i++) {
        int m = sk_shapes[i][0], n = sk_shapes[i][1], k = sk_shapes[i][2];
        setenv("AMDA_CUBLAS_STREAMK", "1", 1);
        double sk_tf = bench_gemm_std(h, m, n, k, CUDA_R_16F, 60, 30, "Stream-K FP16", &err);
        if (err >= 1e-2) fails++;
        setenv("AMDA_CUBLAS_STREAMK", "0", 1);
        double dp_tf = bench_gemm_std(h, m, n, k, CUDA_R_16F, 60, 30, "Data-Parallel FP16", &err);
        if (err >= 1e-2) fails++;
        printf("    -> Stream-K / DP speedup: %.2fx\n", sk_tf / (dp_tf > 0.0 ? dp_tf : 1.0));
        unsetenv("AMDA_CUBLAS_STREAMK");
    }

    printf("\n=== M8 [4] FlashAttention-2 & PagedAttention ===\n");
    double fa_br64_tf = bench_fa2(h, 0, "64", "FA2 F16 (Br=64)", &err);
    if (err >= 1e-2) fails++;
    double fa_br128_tf = bench_fa2(h, 0, "128", "FA2 F16 (Br=128)", &err);
    if (err >= 1e-2) fails++;
    bench_fa2(h, 1, NULL, "FA2 BF16 (Br=128)", &err);
    if (err >= 1e-2) fails++;
    fails += run_paged_fa2_test(h, 0);
    fails += run_paged_fa2_test(h, 1);

    printf("\n=== M8 Summary ===\n");
    printf("  4096^3 FP16 TFLOP/s : %7.2f (target >= 600)\n", fp16_tf);
    printf("  4096^3 FP8  TFLOP/s : %7.2f (target >= 1050)\n", fp8_tf);
    printf("  GQA FA2 Best TFLOP/s: %7.2f (target >= 250)\n",
           fa_br64_tf > fa_br128_tf ? fa_br64_tf : fa_br128_tf);
    printf("  Accuracy failures   : %d\n", fails);

    cublasLtDestroy(lt);
    cublasDestroy(h);
    return fails == 0 ? 0 : 1;
}
