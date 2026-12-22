// Device pointer-array cuBLAS regression and synchronized microbenchmark.
// g++ -std=c++17 -O3 -Icrates/amda-{cuda,cublas}/include examples/c_batched_indirect.cpp -Ltarget/release -lamda_cublas -lamda_cuda -o /tmp/batched
// LD_LIBRARY_PATH=target/release AMDA_BACKEND=kfd /tmp/batched [--large | --small-n]
// --small-n reports microseconds per call in groups of 64 to amortize synchronization.
#include "amda_cublas.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(call)                                                                                    \
    do {                                                                                               \
        int rc = (call);                                                                               \
        if (rc) {                                                                                      \
            std::fprintf(stderr, "%s failed: %d\n", #call, rc);                                        \
            std::exit(2);                                                                              \
        }                                                                                              \
    } while (0)

struct Buffer {
    unsigned char *ptr = nullptr;
    explicit Buffer(size_t bytes) { CHECK(cudaMalloc(reinterpret_cast<void **>(&ptr), bytes)); }
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
    ~Buffer() { CHECK(cudaFree(ptr)); }
    void put(const void *data, size_t bytes) {
        CHECK(cudaMemcpy(ptr, data, bytes, cudaMemcpyHostToDevice));
    }
};

static uint16_t pack(float x, bool bf) {
    if (bf) {
        uint32_t bits;
        std::memcpy(&bits, &x, 4);
        return (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
    }
    _Float16 half = static_cast<_Float16>(x);
    uint16_t bits;
    std::memcpy(&bits, &half, 2);
    return bits;
}

struct Shape {
    int m, n, k;
    bool ta, tb;
    int cache = 0; // nonzero for grouped, interleaved attention layouts
};

// Dyadic operands and an exactly representable reduction let us check every
// output without a large CPU GEMM. The two K parities use different factors.
static int factor(int head, int row, int parity) {
    return (head * 13 + row * (parity ? 7 : 3) + parity * 5) % 17 - 8;
}

static void run(cublasHandle_t h, cudaStream_t stream, Shape s, bool bf, bool narrow,
                int repeats = 1) {
    const auto [m, n, k, ta, tb, cache] = s;
    const int batch = cache ? 16 : 3;
    const int lda = cache ? (bf ? 1024 : cache) : (ta ? k : m) + 3;
    const int ldb = cache ? (bf ? 2048 : k) : (tb ? n : k) + 5;
    const int ldc = cache ? m : m + 3;
    const size_t sa = cache ? (bf ? 128 : cache * 128) : lda * (ta ? m : k) + 7;
    const size_t sb = cache ? (bf ? 128 : k * n) : ldb * (tb ? k : n) + 13;
    const size_t sc = ldc * n + (cache ? 0 : 9);
    const size_t width = narrow ? 2 : 4;
    std::vector<uint16_t> a(cache ? 1024 * (bf ? m : cache) : sa * batch, 0);
    std::vector<uint16_t> b(cache && bf ? ldb * n : sb * batch, 0);
    std::vector<unsigned char> initial(sc * batch * width, 0), out(initial.size());
    Buffer da(a.size() * 2), db(b.size() * 2), dc(out.size());
    std::vector<const void *> ap(batch), bp(batch);
    std::vector<void *> cp(batch);
    Buffer pa(batch * sizeof(void *)), pb(batch * sizeof(void *)), pc(batch * sizeof(void *));
    const float alpha = 1, beta = cache ? 0 : 0.5f;
    const uint16_t ah = pack(alpha, false), bh = pack(beta, false);
    const bool half_scale = !bf && narrow;
    const auto type = bf ? CUDA_R_16BF : CUDA_R_16F;
    auto multiply = [&] {
        CHECK(cublasGemmBatchedEx(h, ta ? CUBLAS_OP_T : CUBLAS_OP_N, tb ? CUBLAS_OP_T : CUBLAS_OP_N, m,
                                  n, k, half_scale ? static_cast<const void *>(&ah) : &alpha,
                                  reinterpret_cast<const void *const *>(pa.ptr), type, lda,
                                  reinterpret_cast<const void *const *>(pb.ptr), type, ldb,
                                  half_scale ? static_cast<const void *>(&bh) : &beta,
                                  reinterpret_cast<void *const *>(pc.ptr), narrow ? type : CUDA_R_32F,
                                  ldc, batch, half_scale ? CUBLAS_COMPUTE_16F : CUBLAS_COMPUTE_32F,
                                  CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    };
    auto store = [&](std::vector<unsigned char> &buf, size_t idx, float x) {
        if (narrow) {
            uint16_t v = pack(x, bf);
            std::memcpy(&buf[idx * 2], &v, 2);
        } else
            std::memcpy(&buf[idx * 4], &x, 4);
    };
    for (int z = 0; z < batch; ++z) {
        const int head = cache ? z / 2 : z;
        for (int i = 0; i < m; ++i)
            for (int l = 0; l < k; ++l)
                a[sa * head + (ta ? i * lda + l : l * lda + i)] =
                    pack(factor(head, i, l % 2) / 32.f, bf);
        ap[z] = da.ptr + sa * head * 2;
        cp[z] = dc.ptr + sc * z * width;
    }
    da.put(a.data(), a.size() * 2);
    pa.put(ap.data(), batch * sizeof(void *));
    pc.put(cp.data(), batch * sizeof(void *));
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    for (int pass = 0; pass < 3; ++pass) {
        for (int z = 0; z < batch; ++z) {
            for (int j = 0; j < n; ++j)
                for (int l = 0; l < k; ++l)
                    b[sb * z + (tb ? l * ldb + j : j * ldb + l)] =
                        pack(factor(z + pass * 3, j + 1, l % 2) / 32.f, bf);
            bp[z] = db.ptr + sb * ((z + pass) % batch) * 2;
            if (!cache)
                for (int j = 0; j < n; ++j)
                    for (int i = 0; i < m; ++i)
                        store(initial, z * sc + j * ldc + i, 0.25f);
        }
        db.put(b.data(), b.size() * 2);
        pb.put(bp.data(), batch * sizeof(void *));
        dc.put(initial.data(), initial.size());
        if (!pass)
            multiply();
        else
            CHECK(cudaGraphLaunch(exec, stream));
        CHECK(cudaStreamSynchronize(stream));
        CHECK(cudaMemcpy(out.data(), dc.ptr, out.size(), cudaMemcpyDeviceToHost));
        auto expected = initial;
        for (int z = 0; z < batch; ++z)
            for (int j = 0; j < n; ++j)
                for (int i = 0; i < m; ++i) {
                    const int ha = cache ? z / 2 : z, hb = (z + pass) % batch + pass * 3;
                    float sum = 0;
                    for (int p = 0; p < 2; ++p)
                        sum += ((k + 1 - p) / 2) * factor(ha, i, p) * factor(hb, j + 1, p) / 1024.f;
                    store(expected, z * sc + j * ldc + i, sum + beta * 0.25f);
                }
        if (out != expected) {
            size_t off = std::mismatch(out.begin(), out.end(), expected.begin()).first - out.begin();
            std::fprintf(stderr,
                         "mismatch m=%d n=%d k=%d bf=%d narrow=%d pass=%d byte=%zu got=%u want=%u\n", m,
                         n, k, bf, narrow, pass, off, out[off], expected[off]);
            std::exit(1);
        }
        if (!pass) {
            CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            multiply();
            CHECK(cudaStreamEndCapture(stream, &graph));
            CHECK(cudaGraphInstantiate(&exec, graph, 0));
        }
    }
    if (exec) {
        CHECK(cudaGraphExecDestroy(exec));
        CHECK(cudaGraphDestroy(graph));
    }
    std::vector<double> us;
    for (int i = 0; i < 9; ++i) {
        auto start = std::chrono::steady_clock::now();
        for (int j = 0; j < repeats; ++j)
            multiply();
        CHECK(cudaStreamSynchronize(stream));
        us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start)
                         .count() / repeats);
    }
    std::sort(us.begin(), us.end());
    std::printf("%s,%d,%d,%d,%d,%d,%d,%d,%d,%.3f,%.3f,%.3f\n", bf ? "bf16" : "f16", m, n, k, ta, tb,
                narrow, batch, cache, us[4], us[0], us[8]);
}

int main(int argc, char **argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    cublasHandle_t handle;
    cudaStream_t stream;
    CHECK(cudaStreamCreate(&stream));
    CHECK(cublasCreate(&handle));
    CHECK(cublasSetStream(handle, stream));
    std::puts("dtype,m,n,k,ta,tb,narrow,batch,cache,median_us,min_us,max_us");
    for (bool bf : {false, true}) {
        if (argc == 2 && !std::strcmp(argv[1], "--small-n")) {
            for (bool narrow : {false, true}) {
                for (int n : {1, 4, 8, 15})
                    for (int k : {128, 512, 2048})
                        run(handle, stream, {128, n, k, true, false}, bf, narrow, 64);
                for (int n : {1, 8, 15}) {
                    run(handle, stream, {512, n, 2048, true, false}, bf, narrow, 64);
                    run(handle, stream, {2048, n, 128, true, false}, bf, narrow, 64);
                }
                run(handle, stream, {16, 16, 16, true, false}, bf, narrow, 64);
            }
            continue;
        }
        for (bool narrow : {false, true})
            for (Shape s : {Shape{7, 9, 5, false, false},
                            {33, 65, 17, false, true},
                            {64, 64, 64, true, false},
                            {79, 71, 63, true, true},
                            {128, 128, 256, true, false}})
                run(handle, stream, s, bf, narrow);
        if (argc == 2 && !std::strcmp(argv[1], "--large")) {
            for (int len : {256, 512, 1024, 1536, 2048}) {
                int n = len == 256 ? 128 : 512;
                int ctx = len <= 512 ? 1024 : 2304;
                run(handle, stream, {bf ? len : 128, n, bf ? 128 : len, true, false, ctx}, bf, !bf);
            }
            if (!bf)
                run(handle, stream, {128, 512, 512, true, false, 2304}, false, true);
        }
    }
    CHECK(cublasDestroy(handle));
    CHECK(cudaStreamDestroy(stream));
}
