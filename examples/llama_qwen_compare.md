# Paired single-GPU llama.cpp requests

This optional Linux example uses one llama.cpp build, one CPU plugin, one GGUF, and a single visible GPU. Select either an unmodified GGML CUDA plugin under the AMDA shims or a native GGML HIP plugin. The runner loads the chosen plugin explicitly. It has no build-time dependency on either GPU SDK. Use matching versions of llama.cpp and its plugins. The tested configuration uses b13146, shared libraries, dynamic backends and a Qwen3 Q8_0 model.

## Build and run

Set LLAMA to the llama.cpp checkout, LIB to its build/bin directory, GGUF to the model, CUDA_PLUGIN to the matching libggml-cuda.so, and SHIMS to the absolute path of AMDA's installed drop-in libraries. Run from the AMDA checkout. Select one physical device beforehand. Ensure that both runtimes resolve to that device. Keep the shims out of the HIP library search path.

```bash
set -euo pipefail
g++ -std=c++17 -O3 -I"$LLAMA/include" -I"$LLAMA/ggml/include" \
    examples/llama_qwen_compare.cpp -L"$LIB" -Wl,-rpath,"$LIB" \
    -lllama -lggml -lggml-base -o /tmp/qwen-compare
out=$(mktemp -d)
export LD_LIBRARY_PATH="$LIB:${LD_LIBRARY_PATH:-}"
unset FORCE_IDS SAVE_LOGITS GGML_CUDA_DISABLE_GRAPHS
export ENABLE_FA=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
n=2048
args=("$GGUF" "$LIB/libggml-cpu.so")
/tmp/qwen-compare "${args[@]}" - "$n" 64 0 1 count "$out/cpu" >"$out/cpu.csv" 2>"$out/cpu.err"
for r in 1 2 3 4 5; do
    order=(amda hip)
    if ((r % 2 == 0)); then order=(hip amda); fi
    for role in "${order[@]}"; do
        prefix="$out/$role-$r"
        plugin="$LIB/libggml-hip.so"
        path="$LD_LIBRARY_PATH"
        if [[ $role == amda ]]; then
            plugin="$CUDA_PLUGIN"
            path="$SHIMS:$path"
        fi
        LD_LIBRARY_PATH="$path" AMDA_BACKEND=kfd /tmp/qwen-compare "${args[@]}" \
            "$plugin" "$n" 64 1 3 count "$prefix" >"$prefix.csv" 2>"$prefix.err"
    done
done
python3 examples/llama_qwen_compare.py --amda "$out"/amda-{1..5} \
    --hip "$out"/hip-{1..5} --reference "$out/cpu.0.ids"
```

Repeat with ENABLE_FA unset for the FA-disabled case. In each .err file check the selected device, full layer offload, and the actual graph configuration. Inspect .maps for the expected backend and runtime. The snapshot is taken after context creation. The CPU reference may take minutes on larger models.

## Measurement contract

Each request clears KV memory and synchronizes before timing. Batch size is one sequence, the microbatch is 512, K and V are FP16, and sampling takes the greedy maximum on the host. Prompt tokenization and output rendering are outside the timer. The CSV columns are iteration, input length, actual output length, load time, time to first token, total request time, time per subsequent token (all in ms), and subsequent tokens per second. Negative iterations are warm-ups. The Python tool checks identical prompts and greedy outputs, equal repetition counts and consistent timings. It reports medians per process and then across processes. Speedup is the ratio of HIP to AMDA median request time. Wins count the paired processes in which AMDA finished sooner.

Use a new output prefix for every invocation. Input length zero uses the unpadded prompt. The other tasks are story and capital. A natural continuation may legitimately diverge. For numerical checks run once per backend with SAVE_LOGITS=1 to save the first measured request's float32 logits in token-major order. Set FORCE_IDS to a reference .ids file to replay its history while recording the current backend's predictions. Choose an output length no larger than the reference. Keep these diagnostic runs separate from timing runs.
