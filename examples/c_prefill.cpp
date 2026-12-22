// Linux hardware probe. Compile with g++ -std=c++17 -O3 -Wall -Wextra -Werror
// -rdynamic -Icrates/amda-cuda/include examples/c_prefill.cpp -Ltarget/release
// -lamda_cuda -ldl -o prefill. Put AMDA shims and ggml libraries on LD_LIBRARY_PATH.
// Run ./prefill /path/to/libggml-cuda.so (llama.cpp b13146, no model needed).
#include "amda_cuda.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <random>
#include <vector>

using half = _Float16;
using u32 = unsigned;
struct Div {
    u32 mul, shift, divisor;
};
static const void *query, *key, *attn;

// Observe public runtime registrations, and pass them on to AMDA unmodified.
extern "C" void __cudaRegisterFunction(void **h, const char *p, char *z, const char *name, int t,
                                       void *u, void *v, void *w, void *x, int *y) {
    if (name) {
        if (!strcmp(name, "_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_"
                          "S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb"))
            query = p;
        if (!strcmp(name, "_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_"
                          "lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb"))
            key = p;
        if (!strcmp(name, "_Z18flash_attn_ext_f16ILi128ELi128ELi32ELi2ELb0ELb0ELb0EL9ggml_type1ELS0_"
                          "1EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_"
                          "ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed"))
            attn = p;
    }
    auto forward =
        reinterpret_cast<decltype(&__cudaRegisterFunction)>(dlsym(RTLD_NEXT, "__cudaRegisterFunction"));
    if (!forward)
        std::abort();
    forward(h, p, z, name, t, u, v, w, x, y);
}

#define CHECK(call)                                                                                    \
    do {                                                                                               \
        int rc = (call);                                                                               \
        if (rc) {                                                                                      \
            fprintf(stderr, "line %d status %d\n", __LINE__, rc);                                      \
            std::exit(1);                                                                              \
        }                                                                                              \
    } while (0)
template <class T> struct Buffer {
    std::vector<T> host;
    void *gpu = nullptr;
    explicit Buffer(size_t n) : host(n) { CHECK(cudaMalloc(&gpu, n * sizeof(T))); }
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
    void upload() {
        CHECK(cudaMemcpy(gpu, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    void read() {
        CHECK(cudaMemcpy(host.data(), gpu, host.size() * sizeof(T), cudaMemcpyDeviceToHost));
    }
    ~Buffer() { CHECK(cudaFree(gpu)); }
};
static double measure(const void *func, dim3 grid, dim3 block, void **params, size_t lds) {
    using Clock = std::chrono::steady_clock;
    double us[9];
    for (int i = -1; i < 9; ++i) {
        auto t = Clock::now();
        CHECK(cudaLaunchKernel(func, grid, block, params, lds, nullptr));
        CHECK(cudaDeviceSynchronize());
        if (i >= 0)
            us[i] = std::chrono::duration<double, std::micro>(Clock::now() - t).count();
    }
    std::sort(us, us + 9);
    return us[4];
}
static std::mt19937 rng(9700);
static float value() { return (int(rng() % 129) - 64) / 128.f; }
static void check(float got, float ref, float &err) {
    if (!std::isfinite(got))
        std::exit(3);
    err = std::max(err, std::abs(got - ref));
}
template <class Out> static void rope(unsigned heads, bool scatter) {
    constexpr int n = 512, d = 128;
    int one = 1;
    long width = d, span = d * heads, total = span * n;
    Buffer<float> src(total), weights(d);
    Buffer<Out> dst(total);
    Buffer<int> pos(n);
    Buffer<long> rows(n);
    for (auto &v : src.host)
        v = value();
    for (auto &v : weights.host)
        v = 1 + value();
    for (int i = 0; i < n; i++) {
        pos.host[i] = 256 + i;
        rows.host[i] = n - 1 - i;
    }
    src.upload();
    weights.upload();
    pos.upload();
    rows.upload();
    void *zero = nullptr, *table = scatter ? rows.gpu : nullptr;
    int stride = scatter ? span : 0, sections[4] = {}, cols = d, count = n;
    float eps = 1e-6f, scale = 1, ext = 0, corr[2] = {24, 41}, theta = std::pow(1e6f, -2.f / d);
    Div dc{1, 7, d}, unit{1, 0, 1};
    bool yes = true, no = false;
    void *args[] = {&src.gpu, &dst.gpu,  &cols,  &count,       &one,   &width, &span,  &total, &width,
                    &span,    &total,    &eps,   &weights.gpu, &width, &width, &width, &dc,    &unit,
                    &unit,    &unit,     &cols,  &pos.gpu,     &scale, &ext,   &scale, &corr,  &theta,
                    &zero,    &sections, &table, &stride,      &yes,   &no,    &no};
    double us = measure(scatter ? key : query, {heads, n, 1}, {64, 1, 1}, args, 128);
    dst.read();
    float err = 0;
    for (int t = 0; t < n; t++)
        for (unsigned h = 0; h < heads; h++) {
            auto x = &src.host[t * span + h * d];
            auto out = &dst.host[(scatter ? rows.host[t] : t) * span + h * d];
            double sum = 0;
            for (int j = 0; j < d; j++)
                sum += x[j] * x[j];
            float norm = 1 / std::sqrt(sum / d + eps);
            for (int j = 0; j < d / 2; j++) {
                double a = pos.host[t] * std::pow(double(theta), j);
                float l = x[j] * norm * weights.host[j], r = x[j + 64] * norm * weights.host[j + 64];
                check(out[j], l * std::cos(a) - r * std::sin(a), err);
                check(out[j + 64], l * std::sin(a) + r * std::cos(a), err);
            }
        }
    printf("%s,%d,%ld,%.3f,%.8g\n", scatter ? "K" : "Q", n, total, us, err);
    if (err > (scatter ? 0.003f : 0.001f))
        std::exit(4);
}
static void attention(int kv) {
    constexpr int n = 512, d = 128, h = 16, hk = 8;
    Buffer<float> q(n * h * d), out(n * h * d);
    Buffer<half> k(kv * hk * d), v(kv * hk * d), mask(n * kv);
    for (auto &x : q.host)
        x = value();
    for (auto &x : k.host)
        x = static_cast<half>(value());
    for (auto &x : v.host)
        x = static_cast<half>(value());
    for (int i = 0; i < n; i++)
        for (int j = 0; j < kv; j++)
            mask.host[i * kv + j] = static_cast<half>(j <= kv - n + i && j % 17 != 3 ? 0 : -INFINITY);
    q.upload();
    k.upload();
    v.upload();
    mask.upload();
    int one = 1, dims = d, heads = h, groups = hk, seq = n, qs = h * d / 2, hs = d / 2, ks = hk * d / 2,
        qt = qs * n;
    long kt = ks * kv, mt = n * kv, bias[5] = {};
    Div div{1, 9, n};
    float scale = 1 / std::sqrt(float(d)), zero = 0, unit = 1;
    void *null = nullptr;
    void *args[] = {&q.gpu, &k.gpu, &v.gpu, &mask.gpu, &null,   &null, &null, &out.gpu, &null, &scale,
                    &zero,  &unit,  &unit,  &heads,    &zero,   &dims, &div,  &heads,   &one,  &qs,
                    &hs,    &qt,    &dims,  &kv,       &groups, &one,  &ks,   &hs,      &kt,   &ks,
                    &hs,    &kt,    &seq,   &one,      &one,    &kv,   &mt,   &mt,      &bias};
    double us = measure(attn, {64, 1, 1}, {32, 4, 1}, args, 37376);
    out.read();
    float err = 0;
    int checks = 0;
    // Sample boundary and interior rows across all heads. FP64 dot products and softmax.
    for (int i : {0, 1, 15, 16, 31, 32, 127, 255, 256, 510, 511})
        for (int a = 0; a < h; a++) {
            double den = 0, acc[d] = {};
            for (int j = 0; j < kv; j++) {
                if (mask.host[i * kv + j] != 0)
                    continue;
                double dot = 0;
                for (int z = 0; z < d; z++)
                    dot += double(q.host[(i * h + a) * d + z]) * k.host[(j * hk + a / 2) * d + z];
                double p = std::exp(dot * scale);
                den += p;
                for (int z = 0; z < d; z++)
                    acc[z] += p * v.host[(j * hk + a / 2) * d + z];
            }
            for (int z = 0; z < d; z++) {
                check(out.host[(i * h + a) * d + z], acc[z] / den, err);
                ++checks;
            }
        }
    printf("FA,%d,%d,%.3f,%.8g\n", kv, checks, us, err);
    if (err > 0.002f)
        std::exit(5);
}
int main(int argc, char **argv) {
    if (argc != 2 || !dlopen(argv[1], RTLD_NOW | RTLD_LOCAL) || !query || !key || !attn) {
        fprintf(stderr, "Expected the b13146 plugin with Q, K, FA registrations (%p %p %p)\n", query,
                key, attn);
        if (auto e = dlerror())
            fprintf(stderr, "%s\n", e);
        return 2;
    }
    setvbuf(stdout, nullptr, _IONBF, 0);
    puts("kernel,context,checked,median_us,max_abs");
    rope<float>(16, false);
    rope<half>(8, true);
    for (int kv : {512, 1024, 1536, 2048})
        attention(kv);
}
