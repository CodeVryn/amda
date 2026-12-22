// g++ -O3 -std=c++17 -Icrates/amda-cuda/include examples/c_q8_mmvq.cpp -Ltarget/release -lamda_cuda -o /tmp/q8
// AMDA_BACKEND=kfd LD_LIBRARY_PATH=target/release /tmp/q8
// Independent dense Q8_0 x Q8_1 regression for the embedded native code objects.
// The ABI follows the public kernel metadata in amda-compiler's q4_gemv.rs.
#include "amda_cuda.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include <utility>
#define CHECK(expr)                                                                                    \
    do {                                                                                               \
        int rc = (expr);                                                                               \
        if (rc) {                                                                                      \
            std::fprintf(stderr, "line %d status %d\n", __LINE__, rc);                                 \
            std::exit(1);                                                                              \
        }                                                                                              \
    } while (0)
struct Weight {
    _Float16 d;
    int8_t q[32];
};
struct Vec {
    _Float16 d, sum;
    int8_t q[32];
};
static_assert(sizeof(Weight) == 34 && sizeof(Vec) == 36);
int main() {
    CUcontext ctx{};
    CHECK(cuInit(0));
    CHECK(cuCtxCreate_v2(&ctx, 0, 0));
    CUmodule mod{};
    CHECK(cuModuleLoadData(&mod, "; AMDA_Q4_GEMV_MODULE"));
    CUfunction kernels[2]{};
    CHECK(cuModuleGetFunction(kernels, mod, "amda_ggml_mmvq_w64_q8_0"));
    CHECK(cuModuleGetFunction(kernels + 1, mod, "amda_ggml_mmvq_w256_q8_0"));
    std::mt19937 rng(9700);
    std::puts("k,rows,checks,w64_us,w256_us,speedup");
    // Include nearby and wider projections as controls for the width selector.
    constexpr std::pair<int, int> shapes[] = {
        {1024, 1024}, {2048, 1024}, {2560, 1024}, {3072, 1024}, {1024, 2048}, {2048, 2048},
        {2560, 2048}, {3072, 2048}, {2560, 4096}, {4096, 2560}, {2560, 9728}, {9728, 2560},
    };
    for (auto [k, rows] : shapes) {
        int nb = k / 32;
        std::vector<Weight> x(nb * rows);
        std::vector<Vec> y(nb);
        std::vector<float> expect(rows), out(rows);
        CUdeviceptr dx{}, dy{}, dz{}, nullp{};
        CHECK(cuMemAlloc_v2(&dx, sizeof(Weight) * x.size()));
        CHECK(cuMemAlloc_v2(&dy, sizeof(Vec) * y.size()));
        CHECK(cuMemAlloc_v2(&dz, 4 * rows));
        uint32_t zero = 0, one = 1, all = ~0u;
        void *args[] = {&dx,   &dy,   &dz,    &nullp, &nullp, &nullp, &k,    &rows, &nb,   &nb,
                        &rows, &one,  &zero,  &zero,  &zero,  &one,   &zero, &zero, &zero, &zero,
                        &zero, &zero, &nullp, &nullp, &nullp, &nullp, &one,  &zero, &all,  &zero};
        auto launch = [&](int i) {
            CHECK(cuLaunchKernel(kernels[i], i ? rows / 4 : rows, 1, 1, i ? 128 : 64, 1, 1, 0, nullptr,
                                 args, nullptr));
        };
        for (int seed = 0; seed < 3; seed++) {
            for (auto &v : x) {
                v.d = static_cast<_Float16>((rng() % 2 + 1) / 64.f);
                for (auto &q : v.q)
                    q = int(rng() % 64) - 32;
            }
            for (auto &v : y) {
                v.d = static_cast<_Float16>((rng() % 2 + 1) / 32.f);
                int sum = 0;
                for (auto &q : v.q) {
                    q = int(rng() % 64) - 32;
                    sum += q;
                }
                v.sum = static_cast<_Float16>(sum * float(v.d));
            }
            for (int row = 0; row < rows; row++) {
                float total = 0;
                for (int bi = 0; bi < nb; bi++) {
                    const auto &w = x[row * nb + bi];
                    int dot = 0;
                    for (int j = 0; j < 32; j++)
                        dot += w.q[j] * y[bi].q[j];
                    total += dot * float(w.d) * float(y[bi].d);
                }
                expect[row] = total;
            }
            CHECK(cuMemcpyHtoD_v2(dx, x.data(), sizeof(Weight) * x.size()));
            CHECK(cuMemcpyHtoD_v2(dy, y.data(), sizeof(Vec) * y.size()));
            for (int i : {0, 1}) {
                std::fill(out.begin(), out.end(), 100000.f);
                CHECK(cuMemcpyHtoD_v2(dz, out.data(), 4 * rows));
                launch(i);
                CHECK(cuCtxSynchronize());
                CHECK(cuMemcpyDtoH_v2(out.data(), dz, 4 * rows));
                if (out != expect) {
                    auto ix = std::mismatch(out.begin(), out.end(), expect.begin()).first - out.begin();
                    std::fprintf(stderr, "k=%d rows=%d mode=%d row=%td actual=%g ref=%g\n", k, rows, i,
                                 ix, out[ix], expect[ix]);
                    return 2;
                }
            }
        }
        double samples[2][11]{};
        using Clock = std::chrono::steady_clock;
        for (int rep = 0; rep < 11; rep++)
            for (int j : {0, 1}) {
                int i = (rep + j) % 2;
                auto start = Clock::now();
                for (int iter = 0; iter < 128; iter++)
                    launch(i);
                CHECK(cuCtxSynchronize());
                samples[i][rep] =
                    std::chrono::duration<double, std::micro>(Clock::now() - start).count() / 128;
            }
        for (auto &r : samples)
            std::sort(r, r + 11);
        std::printf("%d,%d,%d,%.4f,%.4f,%.4f\n", k, rows, rows * 6, samples[0][5], samples[1][5],
                    samples[0][5] / samples[1][5]);
        CHECK(cuMemFree_v2(dx));
        CHECK(cuMemFree_v2(dy));
        CHECK(cuMemFree_v2(dz));
    }
    CHECK(cuModuleUnload(mod));
    CHECK(cuCtxDestroy_v2(ctx));
}
