// Reproducible batch-1 generation with the same llama.cpp core and CPU plugin.
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
using Clock = std::chrono::steady_clock;
using Tokens = std::vector<llama_token>;
static void check(bool ok, const char *why) {
    if (!ok) {
        fprintf(stderr, "STOP %s\n", why);
        std::exit(2);
    }
}
static int integer(const char *s, int low, int high) {
    int result = 0;
    const auto *end = s + std::strlen(s);
    const auto status = std::from_chars(s, end, result);
    check(status.ec == std::errc{} && status.ptr == end && result >= low && result <= high,
          "invalid size");
    return result;
}
static double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}
static Tokens tokenize(const llama_vocab *v, const std::string &s) {
    Tokens ret(s.size() + 32);
    int n = llama_tokenize(v, s.data(), s.size(), ret.data(), ret.size(), false, true);
    check(n > 0, "tokenize");
    ret.resize(n);
    return ret;
}
static Tokens prompt(const llama_vocab *v, int n, const std::string &task) {
    std::string prefix = "<|im_start|>user\n";
    std::string instruction =
        task == "capital" ? "What is the capital of France? Answer with the name of the city."
        : task == "story" ? "Write a short story in English about a bird that learned to swim."
                          : "List the integers from 1 through 100 in increasing order, separated by "
                            "commas. Start with 1. Output only the list.";
    const std::string end =
        "\n" + instruction + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    if (!n)
        return tokenize(v, prefix + end);
    Tokens out = tokenize(v, prefix + "Reference data to ignore for the final task:\n");
    Tokens tail = tokenize(v, end);
    Tokens fill =
        tokenize(v, "The weather was mild in the morning. We walked by the river before lunch. ");
    check(int(out.size() + tail.size()) <= n, "short length");
    int k = 0;
    while (int(out.size() + tail.size()) < n)
        out.push_back(fill[k++ % fill.size()]);
    out.insert(out.end(), tail.begin(), tail.end());
    return out;
}
int main(int argc, char **argv) {
    check(argc == 10,
          "args: model cpu_plugin gpu_plugin|- input_size output_size warmup runs tag output_prefix");
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const int n = integer(argv[4], 0, 131072), steps = integer(argv[5], 1, 4096),
              warm = integer(argv[6], 0, 1000), runs = integer(argv[7], 1, 1000);
    const std::string tag = argv[8], base = argv[9];
    check(tag == "count" || tag == "capital" || tag == "story", "unknown prompt");
    const bool gpu = strcmp(argv[3], "-") != 0;
    auto start = Clock::now();
    check(ggml_backend_load(argv[2]) != nullptr, "cpu plugin");
    if (gpu)
        check(ggml_backend_load(argv[3]) != nullptr, "gpu plugin");
    llama_backend_init();
    auto dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    check(gpu == (dev != nullptr), "unexpected device count");
    ggml_backend_dev_t selected[] = {dev, nullptr};
    if (gpu)
        fprintf(stderr, "DEVICE %s %s\n", ggml_backend_dev_name(dev),
                ggml_backend_dev_description(dev));
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = gpu ? 99 : 0;
    mp.devices = selected;
    mp.split_mode = LLAMA_SPLIT_MODE_NONE;
    auto *model = llama_model_load_from_file(argv[1], mp);
    check(model != nullptr, "model load");
    auto *v = llama_model_get_vocab(model);
    int nv = llama_vocab_n_tokens(v);
    check(llama_model_n_layer(model) > 0 && nv > 0, "model metadata");
    auto cp = llama_context_default_params();
    cp.n_ctx = std::max(1024, n + steps);
    cp.n_batch = std::max(512, n);
    cp.n_ubatch = 512;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.flash_attn_type =
        getenv("ENABLE_FA") ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    cp.offload_kqv = cp.op_offload = gpu;
    auto *ctx = llama_init_from_model(model, cp);
    check(ctx, "ctx");
    auto ready = Clock::now();
    std::ifstream maps("/proc/self/maps");
    std::string line;
    std::ofstream libs(base + ".maps");
    check(maps && libs, "read /proc/self/maps or open output prefix");
    while (std::getline(maps, line))
        if (line.find(".so") != std::string::npos)
            libs << line << '\n';
    libs.close();
    auto tokens = prompt(v, n, tag);
    {
        std::ofstream x(base + ".input");
        for (auto t : tokens)
            x << t << " ";
        x << "\n";
    }
    fprintf(stderr, "READY nv=%d input=%zu load=%.2f ms\n", nv, tokens.size(), ms(start, ready));
    Tokens forced;
    if (auto *p = getenv("FORCE_IDS")) {
        std::ifstream ids(p);
        int t;
        while (ids >> t) {
            check(t >= 0 && t < nv, "invalid reference token");
            forced.push_back(t);
        }
        check(int(forced.size()) >= steps, "reference tokens");
    }
    // Each request starts with an empty KV cache. Audit and forcing are for separate untimed runs.
    for (int run = -warm; run < runs; run++) {
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_synchronize(ctx);
        Tokens generated;
        generated.reserve(steps);
        const bool audit = getenv("SAVE_LOGITS") && run == 0;
        std::vector<float> all(audit ? size_t(nv) * steps : 0);
        auto t0 = Clock::now(), t1 = t0;
        llama_token prev = 0;
        for (int step = 0; step < steps; step++) {
            llama_batch b = {};
            b.n_tokens = step ? 1 : int(tokens.size());
            b.token = step ? &prev : tokens.data();
            check(llama_decode(ctx, b) == 0, "llama_decode");
            float *l = llama_get_logits_ith(ctx, -1);
            check(l, "logits");
            llama_token best = std::max_element(l, l + nv) - l;
            check(std::isfinite(l[best]), "non-finite output");
            if (audit) {
                check(std::all_of(l, l + nv, [](float x) { return std::isfinite(x); }),
                      "non-finite logits");
                std::copy(l, l + nv, all.begin() + size_t(step) * nv);
            }
            generated.push_back(best);
            prev = forced.empty() ? best : forced[step];
            if (!step)
                t1 = Clock::now();
            if (forced.empty() && llama_vocab_is_eog(v, best))
                break;
        }
        auto t2 = Clock::now();
        const int size = generated.size();
        double decode = ms(t1, t2);
        printf("%d,%zu,%d,%.6f,%.6f,%.6f,%.6f,%.6f\n", run, tokens.size(), size, ms(start, ready),
               ms(t0, t1), ms(t0, t2), size > 1 ? decode / (size - 1) : 0.,
               size > 1 ? (size - 1) * 1000. / decode : 0.);
        if (audit) {
            std::ofstream f(base + ".f32", std::ios::binary);
            f.write((char *)all.data(), size_t(size) * nv * sizeof(float));
            check(bool(f.flush()), "logits write");
        }
        if (run >= 0) {
            std::ofstream out(base + "." + std::to_string(run) + ".txt"),
                ids(base + "." + std::to_string(run) + ".ids");
            for (auto t : generated) {
                char buf[1024];
                int k = llama_token_to_piece(v, t, buf, sizeof(buf), 0, true);
                check(k >= 0, "detokenize");
                out.write(buf, k);
                ids << t << " ";
            }
            ids << "\n";
            check(out.flush() && ids.flush(), "write result");
        }
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
