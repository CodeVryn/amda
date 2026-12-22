# AMDA benchmark report

This file collects reproducible microbenchmarks from `amda-cli bench` (`crates/amda-cli/src/main.rs`) on RDNA3 (`gfx1100`, Wave32) and CDNA3 (`gfx942`, Wave64), followed by chronological MI300X and MI325X kernel and `llama.cpp` runs compared against Stock ROCm 10.2.

## Test environments

### Environment A: AMD Instinct MI325X (`gfx942`, live `/dev/kfd`)
- GPU: `1× AMD Instinct MI325X` (`gfx942`, `gfx_target_version = 90402`, 256 GiB HBM3E, 304 CUs, 8 XCCs, Wave64, `PCI 0000:83:00.0`)
- Host OS and kernel: Ubuntu 24.04 LTS, Linux `6.8.0-147-generic` (`x86_64`), `amdgpu-dkms 7.1.3`
- Toolchains: `rustc 1.100.1` (`--release`), LLVM `18` (`/usr/lib/llvm-18/bin/{opt,llc,ld.lld,llvm-objdump}`)
- Backend: Linux `/dev/kfd` (`KfdBackend`, direct 64-byte HSA AQL user-mode ring, 8 KiB SOC15 doorbell, `AMDKFD_IOC_WAIT_EVENTS` interrupts, zero `/opt/rocm` userspace libraries)

### Environment B: Virtual GPU (`MockBackend`, macOS host)
- Host OS: macOS `15.7.9` (`x86_64`), `Intel(R) Core(TM) i5-8500 CPU @ 3.00GHz`
- Rust toolchain: `rustc 1.94.0 (4a4ef493e 2026-03-02)` (`--release`)
- Backend: Virtual AMDA GPU (`MockBackend` software interpreter)

## Running locally

### Virtual GPU (`MockBackend`, macOS or Linux)

```bash
RUSTFLAGS="-D warnings" cargo run --release -q -p amda-cli -- bench --iters 50 --target gfx1100
RUSTFLAGS="-D warnings" cargo run --release -q -p amda-cli -- bench --iters 50 --target gfx942
```

### Physical AMD GPU on Linux (`/dev/kfd`)

On an `x86_64` Linux machine with `/dev/kfd` permissions, AMD LLVM tools (`llc` and `ld.lld` in `PATH`) for Tier 1 ELF builds, and a supported AMD GPU (`gfx908`, `gfx90a`, `gfx942`, `gfx11xx`, or `gfx12xx`), `KfdBackend` submits directly to hardware AQL rings with `AMDKFD_IOC_WAIT_EVENTS` completion and 100 MHz `HsaSignalStruct` timestamps (`signal_timestamps_ns`):

```bash
RUSTFLAGS="-D warnings" cargo run --release -p amda-cli -- info
RUSTFLAGS="-D warnings" cargo run --release -p amda-cli -- bench --iters 50
```

Set `AMDA_TRACE=1` to log Tier 0 to Tier 1 code-object swaps, fusion passes, and dispatch packets. Set `AMDA_DISABLE_FUSION=1` to run unfused graph replay for an A/B check.

### Tensor-parallel decode graph fusion

On two gfx1201 GPUs the default graph policy keeps the FP16 and BF16
GEMV → one-shot AllReduce → residual add → RMSNorm chain separate for
`(M, local K) = (4096, 512)` and `(8192, 1024)`. The matching three-node
suffix also stays separate. Standalone AllReduce chains, other shapes
and other devices retain the existing fusion rules.

To compare the paths in a fresh process, leave `AMDA_DISABLE_TP_FUSION` unset
for automatic selection, set it to `0` to enable eligible fusions or set it to
`1` to disable both TP fusions. Use `AMDA_TRACE=1` in a separate diagnostic
run to inspect graph construction. Disable tracing for latency measurements.

## Measured results (`--iters 50`)

### 1. Physical AMD Instinct MI325X (`gfx942`, Wave64, live `/dev/kfd`)

```text
AMDA Reproducible Benchmark Suite
=================================
Backend: kfd
Target ISA: gfx942 (wave 64), Iterations: 50

[1] Tiered JIT Compile Latency (Cold Tier 0 vs Warm Cache Hit vs Cold Tier 1)
KERNEL           COLD_T0_US  WARM_HIT_US   COLD_T1_US      T1/T0
vector_add             78.8         13.3      29096.7    369.12x
saxpy                  54.1         11.9      25358.3    468.49x
row_softmax           101.2         15.5      25433.2    251.27x
q4_0_matvec           133.8         20.3      35619.1    266.14x

[2] Launch & Dispatch Overhead (saxpy, N=2048, 50 launches)
  Eager launch_kernel : 592.53 us/launch | Pre-baked AQL Graph : 4.77 us/launch | Speedup : 124.19x

[3] Cross-Kernel IR Fusion (vector_add -> relu_scale, N=2048)
  Unfused : steps=2, dispatches=100, global_io=20 B/elem, 9.68 us/iter
  Fused   : steps=1, dispatches=50, global_io=12 B/elem (-40% HBM traffic), 4.91 us/iter, max_abs_err=0.0e0

[4] AI Library & Quantized Inference Micro-Benchmarks
  cuBLAS SGEMM (32x32x32 steady)    : 0.039 ms/gemm
  GGML Q4_0 x Q8_1 (16x128 cold+run): 53.503 ms
```

### 2. Virtual RDNA3 (`gfx1100`, wave 32, `MockBackend`)

```text
AMDA Reproducible Benchmark Suite
=================================
Backend: mock-virtual-gpu
Target ISA: gfx1100 (wave 32), Iterations: 50

[1] Tiered JIT Compile Latency (Cold Tier 0 vs Warm Cache Hit vs Cold Tier 1)
KERNEL           COLD_T0_US  WARM_HIT_US   COLD_T1_US      T1/T0
vector_add           3397.7         26.4       1208.8      0.36x
saxpy                 187.4         21.8        944.6      5.04x
row_softmax           152.5         25.9       1599.3     10.48x
q4_0_matvec           314.2         34.1       1701.8      5.42x

[2] Launch & Dispatch Overhead (saxpy, N=2048, 50 launches)
  Eager launch_kernel : 1173.57 us/launch | Pre-baked AQL Graph : 891.16 us/launch | Speedup : 1.32x

[3] Cross-Kernel IR Fusion (vector_add -> relu_scale, N=2048)
  Unfused : steps=2, dispatches=100, global_io=20 B/elem, 1800.83 us/iter
  Fused   : steps=1, dispatches=50, global_io=12 B/elem (-40% HBM traffic), 1851.74 us/iter, max_abs_err=0.0e0

[4] AI Library & Quantized Inference Micro-Benchmarks
  cuBLAS SGEMM (32x32x32 steady)    : 12.723 ms/gemm
  GGML Q4_0 x Q8_1 (16x128 cold+run): 0.914 ms
```

### 3. Virtual CDNA3 (`gfx942`, wave 64, `MockBackend`)

```text
AMDA Reproducible Benchmark Suite
=================================
Backend: mock-virtual-gpu
Target ISA: gfx942 (wave 64), Iterations: 50

[1] Tiered JIT Compile Latency (Cold Tier 0 vs Warm Cache Hit vs Cold Tier 1)
KERNEL           COLD_T0_US  WARM_HIT_US   COLD_T1_US      T1/T0
vector_add            268.7         24.3       1033.4      3.85x
saxpy                  95.4         20.5        878.5      9.21x
row_softmax           140.4         24.8       1083.2      7.72x
q4_0_matvec           505.8         32.6       1237.2      2.45x

[2] Launch & Dispatch Overhead (saxpy, N=2048, 50 launches)
  Eager launch_kernel : 964.03 us/launch | Pre-baked AQL Graph : 745.02 us/launch | Speedup : 1.29x

[3] Cross-Kernel IR Fusion (vector_add -> relu_scale, N=2048)
  Unfused : steps=2, dispatches=100, global_io=20 B/elem, 1561.09 us/iter
  Fused   : steps=1, dispatches=50, global_io=12 B/elem (-40% HBM traffic), 1598.60 us/iter, max_abs_err=0.0e0

[4] AI Library & Quantized Inference Micro-Benchmarks
  cuBLAS SGEMM (32x32x32 steady)    : 12.239 ms/gemm
  GGML Q4_0 x Q8_1 (16x128 cold+run): 1.878 ms
```

### 4. Upstream `llama.cpp` GGUF inference and hardware SDMA on live MI325X (`gfx942`)

Unmodified upstream `llama.cpp` (`08cd108`, built with `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="61-virtual" -DGGML_CUDA_FORCE_CUBLAS=ON`) ran against AMDA's drop-in shims (`LD_LIBRARY_PATH=dist/lib`, exporting versioned `@@libcudart.so.12`, `@@libcublas.so.12`, `@@libcublasLt.so.12` and unversioned `libcuda.so.1` symbols over `/dev/kfd` with no `/opt/rocm` libraries):

- Fatbin and PTX coverage: All `152 / 152` `libggml-cuda.so` fatbin containers (Zstd, Zlib/DEFLATE, LZ4) unpacked and lowered to `gfx942` IR. Lazy per-kernel JIT (`LoadedModule::load_shared`) compiles only the template specializations actually launched (`~1.5–2.5 s` cold first run; `<50 ms` warm with `AMDA_CACHE_DIR`).
- Greedy output parity against CPU (`-ngl 0`, `--temp 0 -s 42`):
  - `Qwen2.5-7B-Instruct Q4_0` (`"2 + 2 = 4, 3 + 3 = 6, 4 + 4 ="`): GPU (`-ngl 99`) and CPU (`-ngl 0`) both output `" 8, 5 + 5 = 10, 6 + 6 = "` (`20/20` identical tokens across `dequantize_block_q4_0` + `cublasGemmEx` prefill and CUDA-graph `mul_mat_vec_q` / `flash_attn_tile` decode).
  - `Qwen2.5-7B-Instruct Q4_0` (`"The capital of France is"`): `" Paris. It is located in the northern central part of the country, on the Seine River..."` (`110.77 tok/s` warm CUDA-graph decode vs. `49.22 tok/s` on a 20-core AVX-512 CPU, `2.25×` faster).
  - `Qwen2.5-0.5B-Instruct Q4_0` (`"The capital of France is"`): `186.61 tok/s` with AMDA CUDA Graphs (`USE_GRAPHS = 1`) vs. `61.74 tok/s` under `GGML_CUDA_DISABLE_GRAPHS=1` (`3.02×` decode speedup from graph capture and replay).

```text
ggml_cuda_init: found 1 CUDA devices (Total VRAM: 261824 MiB):
  Device 0: AMD GPU (gfx942), compute capability 8.0, VMM: yes, VRAM: 261824 MiB
| model                          |       size |     params | backend    | ngl |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | --------------: | -------------------: |
| qwen2 1B Q4_0 (Qwen2.5-0.5B)   | 403.20 MiB |   630.17 M | CUDA       |  99 |           pp128 |     1186.75 ± 126.78 |
| qwen2 1B Q4_0 (Qwen2.5-0.5B)   | 403.20 MiB |   630.17 M | CUDA       |  99 |            tg64 |       180.16 ± 49.19 |
| qwen2 7B Q4_0 (Qwen2.5-7B)     |   4.13 GiB |     7.62 B | CUDA       |  99 |           pp128 |         88.48 ± 0.07 |
| qwen2 7B Q4_0 (Qwen2.5-7B)     |   4.13 GiB |     7.62 B | CUDA       |  99 |            tg64 |       106.37 ± 33.36 |
```

- Hardware SDMA copy engine (`KFD_IOC_QUEUE_TYPE_SDMA`, 256 MiB transfers on MI325X):
  - `cudaMemcpyHostToDevice` (`4 MiB` pinned GTT staging -> SDMA linear copy): `21.95 GB/s`
  - `cudaMemcpyDeviceToHost` (SDMA linear copy -> `4 MiB` pinned GTT staging): `15.55 GB/s`
  - `cudaMemcpyDeviceToDevice` (zero-CPU-bounce single SDMA queue): `57.60 GB/s` (replaced in M3a by the `1.79 TB/s` compute copy in section 5).

### 5. M3a Sprint A on live MI325X (`gfx942`): MFMA GEMM, async dispatch, compute DtoD

Measured with [`examples/c_m3a_bench.c`](../examples/c_m3a_bench.c) and upstream `llama.cpp` (`59b7165`, same `61-virtual` + `GGML_CUDA_FORCE_CUBLAS=ON` build) on a fresh `gpu-mi325x1-256gb` droplet. The baseline column is the same binary with `AMDA_CUBLAS_NAIVE=1 AMDA_SYNC_LAUNCH=1 AMDA_DISABLE_COMPUTE_DTOD=1` (the M2 code paths). All GEMM outputs were checked against a CPU dot product (`max_rel_err = 0`).

| Metric | M2 baseline | M3a SIMT tiles | M3a MFMA | Speedup |
| --- | ---: | ---: | ---: | ---: |
| Eager launch, end-to-end (2,000 launches) | 33.5 µs | n/a | 15.98 µs | 2.1× |
| `cudaMemcpy` DtoD 256 MiB | 57.8 GB/s | n/a | 1,790 GB/s (3.58 TB/s r+w) | 31× |
| GEMM f16→f32 `T,N` 3584×1×3584 (GEMV) | 0.06 TFLOP/s | 0.60 | n/a | 10× |
| GEMM f16→f32 `T,N` 3584×5×3584 (GEMV) | 0.26 TFLOP/s | 1.62 | n/a | 6.2× |
| GEMM f16→f32 `T,N` 3584×128×3584 | 0.91 TFLOP/s | 2.69 | 7.65 | 8.4× |
| GEMM f16→f32 `T,N` 18944×128×3584 | 1.14 TFLOP/s | 3.02 | 19.26 | 16.9× |
| GEMM f16→f32 `T,N` 2048³ | n/a | 3.40 | 25.57 | 7.5× vs SIMT |
| GEMM f16→f32 `T,N` 4096³ | n/a | 3.30 | 34.87 | 10.6× vs SIMT |

```text
| model                          |       size |     params | backend    | ngl |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | --------------: | -------------------: |
| qwen2 1B Q4_0 (Qwen2.5-0.5B)   | 403.20 MiB |   630.17 M | CUDA       |  99 |           pp128 |     3306.76 ± 603.89 |
| qwen2 1B Q4_0 (Qwen2.5-0.5B)   | 403.20 MiB |   630.17 M | CUDA       |  99 |            tg64 |        222.47 ± 0.94 |
| qwen2 7B Q4_0 (Qwen2.5-7B)     |   4.13 GiB |     7.62 B | CUDA       |  99 |           pp128 |       847.38 ± 43.02 |
| qwen2 7B Q4_0 (Qwen2.5-7B)     |   4.13 GiB |     7.62 B | CUDA       |  99 |           pp512 |      1743.45 ± 11.75 |
| qwen2 7B Q4_0 (Qwen2.5-7B)     |   4.13 GiB |     7.62 B | CUDA       |  99 |            tg64 |       110.75 ± 23.79 |
```

- Prefill: `Qwen2.5-7B` `pp128` climbed from `88.5` to `847.4 tok/s` (`9.6×`); `Qwen2.5-0.5B` `pp128` went from `1,187` to `3,307 tok/s` (`2.8×`).
- Decode stayed at `tg64` ≈ `110.8 tok/s` on 7B because it already ran from replayed CUDA graphs of `mul_mat_vec_q` kernels that M3a Sprint A left untouched.
- Greedy 7B completion of `"The capital of France is"` matched byte-for-byte between AMDA (`-ngl 99`) and CPU (`-ngl 0`), and `AMDA_BACKEND=kfd cargo test --release --workspace` passed with no `amdgpu` faults in `dmesg`.

### 6. M3a on live MI300X (`gfx942`, 192 GiB HBM3): double-buffered MFMA, FP8 `cublasLt`, hardware `dp4a`, and ROCm 7.2 comparison

Measured on `1× AMD Instinct MI300X` (`gfx942`, 192 GiB HBM3, 304 CUs, 8 XCCs, Ubuntu 24.04 LTS, Linux `6.8.0-106-generic`, `amdgpu-dkms 1:6.16.13`, `rustc 1.100.1`, LLVM `18.1.3`; see [`docs/hardware_reports/gfx942-20261206-a943fcd.md`](hardware_reports/gfx942-20261206-a943fcd.md)), running AMDA and stock ROCm 7.2 (`GGML_HIP`) back-to-back on the same GPU and GGUF files (`llama.cpp 527b671`).

#### 6.1 M3a microbenchmarks ([`examples/c_m3a_bench.c`](../examples/c_m3a_bench.c), `iters=20`)

| Kernel / Operation | M3a SIMT (`NO_MFMA=1`) | M3a CDNA3 MFMA (Double-Buffered) | Speedup vs. SIMT | Max Rel Err |
| --- | ---: | ---: | ---: | ---: |
| Async eager launch (2,000 launches) | 20.94 µs | 22.51 µs (`4.95 µs` AQL graph) | n/a | n/a |
| `cudaMemcpy` DtoD 256 MiB | 1,703.9 GB/s | 1,683.2 GB/s (3.37 TB/s r+w) | 29× vs. 1-queue SDMA | exact |
| GEMM f16→f32 `T,N` 3584×1×3584 (GEMV) | 0.60 TFLOP/s | 0.71 TFLOP/s (`0.036 ms`) | 1.2× (11.8× vs. M2) | `0.00e+00` |
| GEMM f16→f32 `T,N` 3584×5×3584 (GEMV) | 1.45 TFLOP/s | 1.38 TFLOP/s (`0.093 ms`) | 1.0× (5.3× vs. M2) | `0.00e+00` |
| GEMM f16→f32 `T,N` 3584×128×3584 | 2.67 TFLOP/s | 9.34 TFLOP/s (`0.352 ms`) | 3.5× (+22% vs. 1-buf) | `0.00e+00` |
| GEMM f16→f32 `T,N` 18944×128×3584 | 3.04 TFLOP/s | 27.80 TFLOP/s (`0.625 ms`) | 9.1× (+44% vs. 1-buf) | `0.00e+00` |
| GEMM f16→f32 `T,N` 2048³ | 3.26 TFLOP/s | 28.62 TFLOP/s (`0.600 ms`) | 8.8× | `0.00e+00` |
| GEMM f16→f32 `T,N` 4096³ | 3.30 TFLOP/s | 35.72 TFLOP/s (`3.848 ms`) | 10.8× | `0.00e+00` |
| `cublasLt` FP8 `E4M3→F16` + scales + `GELU_BIAS` 18944×128×3584 | 1.94 TFLOP/s | 31.38 TFLOP/s (`0.554 ms`) | 16.2× | `0.00e+00` |
| `cublasLt` FP8 `E4M3→F16` + scales + `GELU_BIAS` 4096³ | 2.05 TFLOP/s | 36.18 TFLOP/s (`3.799 ms`) | 17.6× | `0.00e+00` |

#### 6.2 Upstream `llama.cpp` (`527b671`): AMDA vs. Stock ROCm 7.2 on MI300X

- AMDA build: `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="61-virtual" -DGGML_CUDA_FORCE_CUBLAS=ON` (`ldd libggml-cuda.so` resolves only `/root/amda/dist/lib/{libcudart.so.12, libcublas.so.12}`; no `/opt/rocm` userspace libraries).
- Stock ROCm 7.2 builds: `-DGGML_HIP=ON -DAMDGPU_TARGETS="gfx942"`, tested both with `-DGGML_CUDA_FORCE_CUBLAS=ON` (matched Q4 dequantize + FP16 `hipBLAS` GEMM) and with default fused `MMQ`.
- Greedy 20-token parity (`Qwen2.5-7B Q4_0`, `"The capital of France is"`): byte-for-byte match between AMDA GPU (`-ngl 99`) and CPU (`-ngl 0`), zero `dmesg` GPU faults.

| Model (`Q4_0`, `-ngl 99`) | Test | AMDA M2 | AMDA M3a | Stock ROCm (`FORCE_CUBLAS`) | Stock ROCm (`MMQ` default) | AMDA M3a vs. M2 | AMDA % of ROCm (`FORCE_CUBLAS`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen2.5-0.5B` | `pp128` | 1,186.8 | 4,016.7 | 7,247.2 | 14,655.7 | 3.38× | 55.4% |
| `Qwen2.5-0.5B` | `pp512` | n/a | 8,755.7 | 25,677.1 | 56,857.8 | n/a | 34.1% |
| `Qwen2.5-0.5B` | `tg128` | 180.2 *(tg64)* | 231.7 | 691.4 | 682.0 | 1.29× | 33.5% |
| `Qwen2.5-7B` | `pp128` | 88.5 | 986.6 | 1,991.0 | 6,934.3 | 11.15× | 49.6% |
| `Qwen2.5-7B` | `pp512` | n/a | 1,786.6 | 6,359.8 | 11,676.3 | n/a | 28.1% |
| `Qwen2.5-7B` | `tg64` | 106.4 | 144.1 | 291.6 | 292.7 | 1.35× | 49.4% |
| `Qwen2.5-7B` | `tg128` | n/a | 146.2 | 291.7 | 292.7 | 1.37× | 50.1% |

- Hardware `dp4a` (`v_dot4c_i32_i8`) and decode gain: On `Qwen2.5-7B Q4_0`, decode moved from `106.4 tok/s` (M2) and `110.8 tok/s` (M3a Sprint A) to `144.1–146.2 tok/s` (`+35–37%`); setting `AMDA_DISABLE_HW_DOT4=1` dropped `tg64` back to `137.7 tok/s`.
- Bottlenecks addressed in M3b and M5:
  1. Decode (`146.2` vs. `291.7 tok/s`, `50.1%`): `ggml-cuda` emits PTX `mul_mat_vec_q` for 32-lane warps (`shfl.sync.bfly.b32` width 32), so Wave32-on-Wave64 legalization leaves the upper 32 lanes of each 64-lane CDNA3 wavefront masked off (50% SIMD occupancy), whereas `GGML_HIP` runs native 64-lane reductions.
  2. Prefill (`987` vs. `1,991 hipBLAS` and `6,934 MMQ` on `7B pp128`): Under `FORCE_CUBLAS`, the single-wave double-buffered MFMA kernel reached `49.6–55.4%` of `hipBLAS` at `pp128` and `28–34%` at `pp512`, pointing to multi-wave `128×128` MFMA tiles and native INT8 `MMQ`.

### 7. M3b on live MI300X (`gfx942`, 192 GiB HBM3): `128×128` MFMA (`196.9 TFLOP/s`), Wave64 GEMV (`3.12 TB/s`), GQA FlashAttention-2, and batched AQL graphs

Measured on `1× AMD Instinct MI300X` (`gfx942`, 192 GiB HBM3, 304 CUs, 8 XCCs, Ubuntu 24.04 LTS, Linux `6.8.0-106-generic`, `amdgpu-dkms 1:6.16.13`, `rustc 1.100.1`, LLVM `18.1.3`; see [`docs/hardware_reports/gfx942-20261206-77ef3e2.md`](hardware_reports/gfx942-20261206-77ef3e2.md)) with [`examples/c_m3a_bench.c`](../examples/c_m3a_bench.c), [`examples/c_m3b_bench.c`](../examples/c_m3b_bench.c), and upstream `llama.cpp` (`845648f`) over `/dev/kfd`.

#### 7.1 M3b microbenchmarks ([`examples/c_m3b_bench.c`](../examples/c_m3b_bench.c) and [`examples/c_m3a_bench.c`](../examples/c_m3a_bench.c), `iters=20`)

| Kernel / Operation | M3a (`gfx942`) | M3b (`gfx942`) | Speedup vs. M3a | Effective HBM / Latency | Max Err |
| --- | ---: | ---: | ---: | ---: | ---: |
| Async eager launch (2,000 launches) | 22.51 µs | 18.75 µs | 1.20× | `0.003 ms` steady `32³` SGEMM | n/a |
| Batched CUDA Graph (100 nodes incl. GPU `DtoD`) | 4.95 µs/node *(1-node)* | 2.69 µs/node (`269.3 µs`/100) | 1.84× | Single PCIe doorbell (`submit_aql_packets`) | exact |
| `cudaMemcpy` DtoD 256 MiB | 1,683.2 GB/s | 1,729.4 GB/s | 1.03× | 3.46 TB/s read+write (`0.155 ms`) | exact |
| Wave64 GEMV f16→f32 `T,N` 3584×1×3584 | 0.71 TFLOP/s | 3.11 TFLOP/s | 4.38× (51.8× vs. M2) | 3,116.5 GB/s (`0.008 ms`) | `0.00e+00` |
| Wave64 GEMV f16→f32 `T,N` 3584×5×3584 | 1.38 TFLOP/s | 9.50 TFLOP/s | 6.88× (36.5× vs. M2) | 1,908.4 GB/s (`0.014 ms`) | `0.00e+00` |
| MFMA GEMM f16→f32 `T,N` 3584×128×3584 | 9.34 TFLOP/s | 35.98 TFLOP/s | 3.85× | `0.091 ms` (`311.2 GB/s`) | `0.00e+00` |
| MFMA GEMM f16→f32 `T,N` 18944×128×3584 | 27.80 TFLOP/s | 100.76 TFLOP/s | 3.62× | `0.173 ms` (`64×64` vectorized) | `0.00e+00` |
| MFMA GEMM f16→f32 `T,N` 18944×512×3584 | n/a | 153.08 TFLOP/s | n/a | `0.454 ms` (`128×128` vectorized) | `0.00e+00` |
| MFMA GEMM f16→f32 `T,N` 2048³ | 28.62 TFLOP/s | 141.08 TFLOP/s | 4.93× | `0.122 ms` (`128×128` vectorized) | `0.00e+00` |
| MFMA GEMM f16→f32 `T,N` 4096³ | 35.72 TFLOP/s | 196.92 TFLOP/s | 5.51× (59.7× vs. SIMT) | `0.698 ms` (`128×128`, zero spilling) | `0.00e+00` |
| `cublasLt` FP8 `E4M3→F16` + `GELU_BIAS` 18944×128×3584 | 31.38 TFLOP/s | 77.67 TFLOP/s | 2.48× | `0.224 ms` (`global_load_dwordx2`) | `0.00e+00` |
| `cublasLt` FP8 `E4M3→F16` + `GELU_BIAS` 4096³ | 36.18 TFLOP/s | 87.09 TFLOP/s | 2.41× | `1.578 ms` (`128×128` FP8 Lt) | `0.00e+00` |
| `amdaFlashAttentionF16` GQA 28/4 `d=128` (`sq=512`, causal) | n/a | 30.97 TFLOP/s | new | `0.061 ms` (`BR=32, BC=16` MFMA) | `6.15e-06` |
| `amdaFlashAttentionF16` GQA 28/4 `d=128` (`sq=2048`, causal) | n/a | 90.98 TFLOP/s | new | `0.331 ms` (`BR=32, BC=16` MFMA) | `4.69e-07` |
| `amdaFlashAttentionF16` GQA 28/4 `d=128` (`sq=1, skv=2048` decode) | n/a | 0.46 TFLOP/s | new | `0.064 ms` (`16`-way split-KV Wave64) | `1.86e-07` |
| Automatic Graph Fusion (`2048³ cublasHgemm + PTX Bias+ReLU`) | n/a | 120.61 TFLOP/s | new | `0.142 ms` (`1` fused Lt dispatch, `0` temp HBM) | `0.00e+00` |

#### 7.2 Upstream `llama.cpp`: AMDA M3b vs. M3a and Stock ROCm 7.2 on MI300X

- Greedy CPU vs. AMDA GPU parity (`Qwen2.5-7B-Instruct Q4_0`, `"The capital of France is"`): `PARITY_CHECK=EXACT_MATCH` (`ldd libggml-cuda.so` resolves only `/root/amda/dist/lib/{libcudart.so.12, libcublas.so.12}`). Both `-DGGML_CUDA_FORCE_CUBLAS=ON` and default `-DGGML_CUDA=ON` (`build-amda-mmq`) builds compiled and ran without modification.

| Model (`Q4_0`, `-ngl 99`) | Test | AMDA M2 | AMDA M3a | AMDA M3b | Stock ROCm 7.2 (`FORCE_CUBLAS`) | Stock ROCm 7.2 (`MMQ` default) | M3b vs. M3a | AMDA M3b % of ROCm (`FORCE_CUBLAS`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen2.5-0.5B` | `pp128` | 1,186.8 | 4,016.7 | 7,426.8 | 7,247.2 | 14,655.7 | 1.85× | 102.5% (beats `hipBLAS`) |
| `Qwen2.5-0.5B` | `pp512` | n/a | 8,755.7 | 12,058.4 | 25,677.1 | 56,857.8 | 1.38× | 47.0% |
| `Qwen2.5-0.5B` | `tg128` | 180.2 *(tg64)* | 231.7 | 241.7 | 691.4 | 682.0 | 1.04× | 35.0% |
| `Qwen2.5-7B` | `pp128` | 88.5 | 986.6 | 2,392.2 | 1,991.0 | 6,934.3 | 2.42× (27.0× vs. M2) | 120.2% (beats `hipBLAS` +20%) |
| `Qwen2.5-7B` | `pp512` | n/a | 1,786.6 | 4,389.4 | 6,359.8 | 11,676.3 | 2.46× | 69.0% |
| `Qwen2.5-7B` | `tg64` | 106.4 | 144.1 | 137.9 | 291.6 | 292.7 | 0.96× | 47.3% |
| `Qwen2.5-7B` | `tg128` | n/a | 146.2 | 147.7 | 291.7 | 292.7 | 1.01× | 50.6% |

- Notes on M3b numbers:
  1. `pp128` prefill moved ahead of Stock ROCm 7.2 `hipBLAS` (`102.5%` on `0.5B`, `120.2%` on `7B`): 16-byte `<8 x half>` `global_load_dwordx4` bursts, `128×128×32` 4-wave MFMA tiles (`196.92 TFLOP/s`, zero spilling), and `/dev/kfd` AQL batching lifted `Qwen2.5-7B` `pp128` `2.42×` (`986.6 -> 2,392.2 tok/s`, vs. `1,991.0` on `hipBLAS`) and `pp512` `2.46×` (`1,786.6 -> 4,389.4 tok/s`, `69.0%` of `hipBLAS`).
  2. FP16/BF16 cuBLAS GEMV (`n <= 8`) reached `3,116.5 GB/s` HBM3 (`0.71 -> 3.11 TFLOP/s` at `n=1`, `1.38 -> 9.50 TFLOP/s` at `n=5`). On `Q4_0` GGUF decode (`tg128`), `llama.cpp` skips cuBLAS and calls its own 32-thread PTX `mul_mat_vec_q` kernel, so hardware `v_perm_b32`, `v_bfe`, and DPP/`ds_swizzle_b32` intrinsics nudged `0.5B` to `241.7 tok/s` and `7B` to `147.7 tok/s` (`50.6%` of ROCm), leaving the 2× Wave64 occupancy gain for M5/M6.

### 8. M4 on live MI300X (`gfx942`, 192 GiB HBM3): `5.79 MiB` Core Runtime, zero-copy `USERPTR` (`70.7 GB/s`), multi-SKU AOT bundles, and zero-LLVM `llama.cpp`

Measured on `1× AMD Instinct MI300X` (`gfx942`, 192 GiB HBM3, 304 CUs, 8 XCCs, Ubuntu 24.04 LTS, Linux `6.8.0-106-generic`, `amdgpu-dkms 1:6.16.13`, `rustc 1.100.1`; see [`docs/hardware_reports/gfx942-20261207-m4.md`](hardware_reports/gfx942-20261207-m4.md)) under `env -i HOME=$HOME PATH=/usr/bin:/bin AMDA_DISABLE_EXTERNAL_LLVM=1 LD_LIBRARY_PATH=/tmp/amda-core-only/lib` (no `/opt/rocm` libraries, no external LLVM tools, no `HSA_OVERRIDE_GFX_VERSION`).

#### 8.1 Two-layer release package sizes ([`scripts/package_release.sh`](../scripts/package_release.sh))

| Package / Bundle | Unpacked Size | Compressed Size | Contents |
| --- | ---: | ---: | --- |
| `amda-core-linux-x86_64.tar.gz` (Layer 1 Core) | `10,408 KiB` (`10.16 MiB`) | `5.79 MiB` (`6,074,810 B`) | Stripped `libcuda.so.1`, `libcudart.so.12`, `libcublas.so.12`, `libcublasLt.so.12`, `libnvidia-ml.so.1`, `amda` CLI, C headers, Tier 0 native JIT, & embedded `core_builtin.amda-aot` (`3.4×` under `<20 MiB` gate; `ldd` depends only on `libc`, `libm`, `libgcc_s`) |
| Embedded `core_builtin.amda-aot` | `7,905.8 KiB` raw | `2.21 MiB` (`2,264.1 KiB` LZ4, `3.49×`) | 24 HSACO modules / 288 AMDGPU kernels (`18` `WMMA`/`MFMA` Tile/FP8/GEMV + `2` FlashAttention-2 + `28` portable PTX GEMM kernels × `gfx942,gfx1100,gfx1103,gfx1151,gfx1200,gfx1201`) |
| `ggml-qwen.amda-aot` (`amda bundle --from-cache`) | `3,528.6 KiB` raw | `1.84 MiB` (`1,889.3 KiB` LZ4) | All `36` `ggml-cuda` HSACO kernels used by `Qwen2.5-0.5B` & `Qwen2.5-7B` (`FORCE_CUBLAS` & `MMQ`) |
| `amda-llvm-sidecar-linux-x86_64.tar.gz` (Layer 2 Optional) | n/a | `97.69 MiB` | Relocatable `sidecar/bin/{opt,llc,ld.lld}` + shared libraries auto-discovered via `/proc/self/maps` |

#### 8.2 Zero-copy unified memory (`USERPTR` and `cudaMallocManaged`) and Core AOT microbenchmarks ([`examples/c_m4_unified_bench.c`](../examples/c_m4_unified_bench.c), `AMDA_DISABLE_EXTERNAL_LLVM=1`)

| Benchmark (`AMDA_DISABLE_EXTERNAL_LLVM=1`, Core-Only `5.79 MiB`) | Latency | Effective Bandwidth / Throughput | Speedup / Verification |
| --- | ---: | ---: | --- |
| 48 MiB Host-Resident Triad, Staged (`HtoD + Kernel + DtoH`) | `4.285 ms` | `11.74 GB/s` | Baseline PCIe staged copies |
| 48 MiB Host-Resident Triad, Zero-Copy `USERPTR` (`0 memcpy`) | `0.712 ms` | `70.72 GB/s` | `6.02×` faster (`cudaHostAllocMapped` + `cudaHostRegister`) |
| `cudaMallocManaged` `256×256` `cublasHgemm` (`0 memcpy`) | n/a | n/a | PASS (CPU write → GPU Matrix-Core GEMM → CPU read, exact `16.00`) |
| Core AOT `4096³` FP16 Matrix-Core `cublasHgemm` | `0.615 ms` | `223.59 TFLOP/s` | Served from `core_builtin.amda-aot` (+13.5% over M3b, zero `llc`) |
| Core AOT GQA FlashAttention-2 (`28Q/4KV, seq=2048, d=128`, causal) | `0.300 ms` | `100.08 TFLOP/s` | Served from `core_builtin.amda-aot` (+10.0% over M3b, zero `llc`) |
| `examples/c_llama_mvp.c` (`cublasSgemm` + Tier 0 `row_softmax`) | `19.649 ms` *(total)* | n/a | `gemm_max_err = 0.00e+00`, `softmax_max_err = 7.45e-09` (zero `llc`) |

#### 8.3 Zero-LLVM Core-Only upstream `llama.cpp` (`56354d9`, `AMDA_DISABLE_EXTERNAL_LLVM=1`, `5.79 MiB` Core + `1.84 MiB` `ggml-qwen.amda-aot`)

| Model (`Q4_0`, `-ngl 99`) | Test | AMDA M3b (JIT + LLVM) | AMDA M4 Core-Only (`FORCE_CUBLAS`, 0 LLVM) | AMDA M4 Core-Only (`MMQ` default, 0 LLVM) | Stock ROCm 7.2 (`FORCE_CUBLAS`) | AMDA M4 % of ROCm (`FORCE_CUBLAS`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `Qwen2.5-0.5B` | `pp128` | 7,426.8 | 8,093.1 | 8,081.8 | 7,247.2 | `111.7%` (beats `hipBLAS` +11.7%) |
| `Qwen2.5-0.5B` | `pp512` | 12,058.4 | 12,032.9 | 12,037.4 | 25,677.1 | 46.9% |
| `Qwen2.5-0.5B` | `tg128` | 241.7 | 262.2 | 258.6 | 691.4 | 37.9% (+8.5% vs. M3b) |
| `Qwen2.5-7B` | `pp128` | 2,392.2 | 2,414.2 | 2,614.5 | 1,991.0 | `131.3%` (beats `hipBLAS` +31.3%) |
| `Qwen2.5-7B` | `pp512` | 4,389.4 | 4,464.4 | 4,462.5 | 6,359.8 | 70.2% |
| `Qwen2.5-7B` | `tg64` | 137.9 | 145.3 | 145.9 | 291.6 | 50.0% |
| `Qwen2.5-7B` | `tg128` | 147.7 | 152.7 | 149.9 | 291.7 | 52.3% |

- Greedy 20-token CPU parity (`Qwen2.5-7B-Instruct Q4_0`, `"The capital of France is"`): 100% match across CPU (`--device none`), M4 Core-Only `FORCE_CUBLAS`, and M4 Core-Only default `MMQ`, with zero `dmesg` GPU VM faults and no `/opt/rocm` or external LLVM dependencies (`7.63 MiB` combined runtime + AOT vs. `10–25 GB` ROCm container images).

### 9. M5 on live MI300X (`gfx942`, 192 GiB HBM3) and `8× MI300X` (`1.536 TiB`) topology: zero-`nvcc` Clang `.cu`, Wave64 warp-packing, native `Q4_0` GEMV (`1,220.5 GB/s`), xGMI `amda-nccl`, and 100 MHz KFD profiler

Measured on live `AMD Instinct MI300X` (`gfx942`, 191.7 GiB HBM3, 304 CUs, 8 XCCs, Linux `6.8.0-106-generic`, no `nvcc` installed, no `/opt/rocm` runtime dependencies) plus an 8-GPU `1.536 TiB` (`56` xGMI4 links, `448 GB/s/link`) node.

#### 9.1 Wave64 `2×32 → 64` PTX warp-packing and native Wave64 `Q4_0 × F32` GEMV (`4096 × 4096`, [`examples/c_m5_nccl_bench.c`](../examples/c_m5_nccl_bench.c))

| Execution Mode (`4096 × 4096` `Q4_0 × F32 -> F32` GEMV on Live MI300X `gfx942`) | Latency | Effective Bandwidth | Speedup vs. Unpacked PTX | Numerical Error (`max_rel_err`) |
| --- | ---: | ---: | ---: | ---: |
| Mode A: Unpacked 1-Warp PTX (`block = [32, 1, 1]`, 50% Wave64 lane occupancy) | `24.61 µs` | `384.9 GB/s` | `1.00×` (baseline) | `8.43e-07` |
| Mode B: Automatic Wave64 `2×32 → 64` Warp-Packed PTX (`@__amda_wp64`, `block = [64, 1, 1]`) | `20.19 µs` | `468.9 GB/s` | `1.22×` faster | `8.43e-07` |
| Mode C: Native Wave64 `amda_q4_gemv_f32` (`<4 x float>` + `ds_swizzle_b32`, async pipelined) | `7.76 µs` | `1,220.5 GB/s` | `3.17×` faster | `5.62e-07` |
| Mode C True GPU Hardware Duration (`amda profile` 100 MHz KFD CP `start_ts`/`end_ts`) | `6.90 µs` *(GPU)* | `1,372.6 GB/s` *(GPU)* | `101 / 101` HW-timestamped | `5.62e-07` |

#### 9.2 Zero-`nvcc` Clang C++17 `.cu`, `libnccl.so.2`, 100 MHz KFD profiler, and `<20 MiB` M5 Core package

| M5 Deliverable / Verification Gate | Measured Result on Live MI300X (`gfx942`) & 8× GPU Cluster |
| --- | --- |
| `amda-core-linux-x86_64.tar.gz` (All 4 cdylibs + `amda` + `amda-nvcc`) | `6.12 MiB` (`6,416,753 B`, `3.2×` under `<20 MiB` gate); includes `libcuda.so.1`, `libcudart.so.12`, `libcublas.so.12`, `libcublasLt.so.12`, `libnccl.so.2` (`390 KiB`), `libnvidia-ml.so.1`; `ldd` has zero `/opt/rocm` dependencies |
| Zero-`nvcc` Direct AMDGPU `.cu` (`amda cc --mode=amdgpu --arch=gfx942`) | PASS on live MI300X (`AMDA_DISABLE_EXTERNAL_LLVM=1` at runtime, 100% PTX-free; `silu_max_err = 1.43e-06`, `dp4a_mismatches = 0`, `32 B` zero-implicit-kernarg ABI) |
| Zero-`nvcc` Hybrid `.cu` (`amda-nvcc` + Sidecar `AMDA_DISABLE_SYSTEM_LLVM=1`) | PASS on live MI300X (`silu_max_err = 1.43e-06`, `dp4a_mismatches = 0`; zero host `nvcc`, zero system LLVM) |
| `libnccl.so.2` (`amda-nccl` 2.21.5 ABI, `1..=8` GPUs) | `0.049 ms` `1 MiB` FP32 `ncclAllReduce` on live MI300X (`max_err = 0.00e+00`); PASS across `8× MI300X` (`1,536 GiB`, `56` xGMI4 links) `AllReduce` (`Sum`/`Avg`), `AllGather`, `ReduceScatter` (`Max`), ring `Send`/`Recv`, & multi-thread `ncclCommInitRank` |
| `amda profile --json` (100 MHz KFD Signal Timestamps) | `122 / 122` (`100%`) GPU kernel dispatches hardware-timestamped (`101/101 amda_q4_gemv_f32` @ `6.90 µs`, `21/21 amda_dtod_v4_u32` @ `8.40 µs`) via `AMD_QUEUE_PROPERTIES_IS_PTR64 \| ENABLE_PROFILING` (`0xA`) + Chrome Trace JSON export |
| `amda doctor` Readiness Diagnostics | HEALTHY across both Core-Only (`AMDA_DISABLE_EXTERNAL_LLVM=1`) and Sidecar (`AMDA_DISABLE_SYSTEM_LLVM=1`) Linux `/dev/kfd` & `8× MI300X` topologies; zero `dmesg` GPU faults |

### 10. M6 on live MI325X (`gfx942`, 256 GiB HBM3E): whole-layer decode fusion vs. Stock ROCm 10.2

Measured on `AMD Instinct MI325X` (`gfx942`, 256 GiB HBM3E, 304 CUs, 8 XCCs, DigitalOcean `amddeveloperclou-rocm102`, `rustc 1.100.1`, Ubuntu `clang/llvm 18.1.3`; see [`docs/hardware_reports/gfx942-20261213-m6.md`](hardware_reports/gfx942-20261213-m6.md)). AMDA ran an unmodified upstream `llama.cpp` CUDA binary (`build-cuda61`, `-ngl 99`) via `LD_LIBRARY_PATH=/root/amda-full/lib` with no `/opt/rocm` runtime libraries loaded, tested against Stock ROCm 10.2 (`build-hip`) on the same VM.

#### 10.1 Upstream `llama-bench` (`-p 128,512 -n 64,128 -r 5 -ngl 99`) vs. Stock ROCm 10.2

| Model (`Q4_0`, `-ngl 99`) | Test | AMDA M6 (`v11`, `build-cuda61`, 0 ROCm) | Stock ROCm 10.2 (`build-hip`) | AMDA M6 vs. Stock ROCm 10.2 |
| --- | --- | ---: | ---: | ---: |
| `Qwen2.5-0.5B-Instruct` | `pp128` | `7,237.86 ± 2718.79` | `16,088.94 ± 6209.25` | `0.45×` *(M7 INT8 `MMQ` target)* |
| `Qwen2.5-0.5B-Instruct` | `pp512` | `13,932.04 ± 4162.37` | `60,249.83 ± 3784.19` | `0.23×` *(M7 INT8 `MMQ` target)* |
| `Qwen2.5-0.5B-Instruct` | `tg64` | `957.14 ± 43.51 tok/s` | `683.27 ± 30.58 tok/s` | `+40.1%` faster (`1.40×`) |
| `Qwen2.5-0.5B-Instruct` | `tg128` | `967.21 ± 23.52 tok/s` | `712.12 ± 2.74 tok/s` | `+35.8%` faster (`1.36×`, clears `>= 800`) |
| `Qwen2.5-7B-Instruct` | `pp128` | `2,162.10 ± 693.84` | `8,551.55 ± 2670.06` | `0.25×` *(M7 INT8 `MMQ` target)* |
| `Qwen2.5-7B-Instruct` | `pp512` | `4,570.62 ± 920.39` | `14,122.13 ± 429.40` | `0.32×` *(M7 INT8 `MMQ` target)* |
| `Qwen2.5-7B-Instruct` | `tg64` | `367.06 ± 11.23 tok/s` | `331.50 ± 1.39 tok/s` | `+10.7%` faster (`1.11×`) |
| `Qwen2.5-7B-Instruct` | `tg128` | `364.52 ± 5.79 tok/s` | `330.99 ± 0.69 tok/s` | `+10.1%` faster (`1.10×`, clears `>= 360`) |

#### 10.2 Greedy token parity (`--no-conversation --temp 0 -s 42 -n 32`)

- `Qwen2.5-0.5B-Instruct Q4_0` (`"The capital of France is"`): AMDA M6 (`v11`, `-ngl 99`) matches CPU (`-ngl 0`) byte-for-byte across all 32 tokens using the FP64 binary-exponentiation + Cody-Waite `amda_ggml_rope_qk_set_rows_v` kernel (Stock ROCm 10.2 diverges from CPU at token 15).
- `Qwen2.5-7B-Instruct Q4_0`: AMDA M6 (`v11`, `-ngl 99`) matches both CPU (`-ngl 0`) and Stock ROCm 10.2 (`-ngl 99`) byte-for-byte across `"1, 2, 3, 4, 5,"`, `"def fibonacci(n):"`, and `"The chemical formula for water is"` (`-n 32`), and matches the first 19 tokens on `"The capital of France is"` before near-tied logits branch on FP16 KV-cache summation order.

#### 10.3 M6 packaging, `ldd` audit, `amda-nvcc`, and stability

| M6 Gate / Artifact | Verified Live MI325X Result |
| --- | --- |
| `amda-core-linux-x86_64.tar.gz` (Layer 1 Core Runtime) | `7.72 MiB` (`8,091,592 B` compressed; `13,772 KiB` unpacked; `2.59×` under `< 20 MiB` gate); embeds `30` multi-SKU LZ4 AOT HSACOs (`3,067.2 KiB` LZ4 from `9,679.9 KiB` raw across `gfx942,gfx1100,gfx1103,gfx1151,gfx1200,gfx1201`) |
| `amda-llvm-sidecar-linux-x86_64.tar.gz` (Layer 2 Optional) | `2.93 MiB` (`opt`/`llc`/`ld.lld`/`clang++` wrappers + libs); used by unmodified `llama.cpp` external PTX fatbins (while bundled AOT + Tier 0 pure-Rust native JIT run Core-Only) |
| **Clean-Room `ldd` Audit (`lib*.so`) | PASS: links only `linux-vdso`, `libc`, `libm`, `libgcc_s`, `ld-linux`; zero** `/opt/rocm`, `libamdhip64`, `librocblas`, or `libhsa-runtime64` |
| Core-Only `amda doctor` | HEALTHY under `AMDA_DISABLE_EXTERNAL_LLVM=1 AMDA_CACHE_DIR=0` (Tier 0 native ready, `30` embedded AOT HSACOs = `3,067.2 KiB`) |
| `amda-nvcc` Live GPU Smoke Test (`/tmp/vecadd_smoke.cu`) | PASS (`AMDA_NVCC_SMOKE_PASS`) compiled on Ubuntu Clang `18.1.3` with zero `nvcc` and executed over `LD_LIBRARY_PATH=/root/amda-full/lib` |
| Hardware Report & `dmesg` Stability | `amda bench`: PASS (`4.40 µs/launch` pre-baked AQL graph, `122.21×` dispatch speedup, `-40%` fused HBM traffic); zero `v11` `amdgpu` VM/page faults or resets ([`gfx942-20261213-m6.md`](hardware_reports/gfx942-20261213-m6.md)) |

### 11. M7 on live MI325X (`gfx942`, 256 GiB HBM3E): native INT8-MFMA `MMQ` and wavefront scheduling vs. Stock ROCm 10.2

Measured on `AMD Instinct MI325X` (`gfx942`, 256 GiB HBM3E, 304 CUs, 8 XCCs, `llama.cpp` `1e98336`, Ubuntu `24.04` / `amdgpu-dkms 7.1.3`; see [`docs/hardware_reports/gfx942-20261214-m7.md`](hardware_reports/gfx942-20261214-m7.md)). AMDA ran an unmodified upstream `llama.cpp` CUDA binary (`build-cuda61`, `-ngl 99`) from the unpacked `8.69 MiB` Core Runtime (`LD_LIBRARY_PATH=/tmp/amda-clean/lib:/usr/lib/x86_64-linux-gnu`, zero `/opt/rocm` libraries) against Stock ROCm 10.2 (`build-hip`).

#### 11.1 Upstream `llama-bench` (`-p 128,512 -n 64,128 -r 5 -ngl 99`) vs. Stock ROCm 10.2

| Model (`Q4_0`, `-ngl 99`) | Test | AMDA M7 (`v5` `MMQ`, `build-cuda61`, 0 ROCm) | Stock ROCm 10.2 (`build-hip`) | AMDA M7 vs. Stock ROCm 10.2 |
| --- | --- | ---: | ---: | ---: |
| `Qwen2.5-0.5B-Instruct` | `pp128` | `13,597.32 ± 2661.13` | `13,719.53` | `0.99×` (`~parity`, +87.9% vs. M6) |
| `Qwen2.5-0.5B-Instruct` | `pp512` | `42,343.84 ± 7777.79` | `56,479.01` | `0.75×` (+203.9% vs. M6) |
| `Qwen2.5-0.5B-Instruct` | `tg64` | `970.37 ± 41.56 tok/s` | `169.72` | `5.72×` faster |
| `Qwen2.5-0.5B-Instruct` | `tg128` | `979.59 ± 23.74 tok/s` | `702.19 ± 1.70 tok/s` | `+39.5%` faster (`1.40×`, clears `>= 800`) |
| `Qwen2.5-7B-Instruct` | `pp128` | `6,498.76 ± 1022.65 tok/s` | `5,737.92 ± 3265.14 tok/s` | `+13.3%` faster (`1.13×`, clears `>= 1.12×`) |
| `Qwen2.5-7B-Instruct` | `pp512` | `13,958.73 ± 1566.44 tok/s` | `12,168.72 ± 794.55 tok/s` | `+14.7%` faster (`1.15×`, clears `>= 1.12×`) |
| `Qwen2.5-7B-Instruct` | `tg64` | `369.51 ± 9.89 tok/s` | `332.06 ± 0.77 tok/s` | `+11.3%` faster (`1.11×`) |
| `Qwen2.5-7B-Instruct` | `tg128` | `373.28 ± 5.06 tok/s` | `330.20 ± 0.40 tok/s` | `+13.0%` faster (`1.13×`, clears `>= 360`) |

#### 11.2 M7 verification, `ldd` audit, and stability

| M7 Gate / Artifact | Verified Live MI325X Result |
| --- | --- |
| `amda-core-linux-x86_64.tar.gz` (Layer 1 Core Runtime) | `8.69 MiB` (`9,110,886 B` compressed; `15,480 KiB` unpacked; `2.30×` under `< 20 MiB` gate); embeds `36` multi-SKU LZ4 AOT HSACOs (`3,526.7 KiB` LZ4 across `gfx942,gfx1201,gfx1151,gfx1103,gfx1100,gfx1200` built with LLVM 22.1.8) + `39.20 MiB` optional Layer 2 Sidecar |
| Live Kernel Accuracy (`m7_live_verify`) | PASS (`15/15` MMQ + Split-K + `amda_ggml_fattn_mfma_f16` `D=64/128` + `6/6` `mma.sync`), `max_abs` `8.9e-8` to `3.9e-3`; `20/20` MMQ kernels zero-spill & zero-`flat_load` (`gfx942`/`gfx1100`/`gfx1200`) |
| Graph Fusion & Wavefront Scheduling (`7B`, `AMDA_PROFILE_GRAPH=1`) | `fused_pairs = 168` (`27/27` `GluT64x64`, `56/56` elided `quantize_mmq_q8_1`), `whole_batch gpu_us < sum_net_us` (`18,843.6 < 18,911.0 us` at `-p 512`), `8 MiB` `copy_htod_on_stream` compute-blit bypassing SR-IOV SDMA stalls |
| Greedy Parity (`--temp 0 --seed 42 -n 32 -st`) | PASS: `0.5B` and `7B` (`-ngl 99`) both match Stock ROCm 10.2 and CPU (`-ngl 0`) identically (`"The capital of France is Paris."`) |
| Clean-Room `ldd`, `amda doctor`, `amda-nvcc`, & `dmesg` | `ldd`: `0` `/opt/rocm` deps; `AMDA_DISABLE_EXTERNAL_LLVM=1 amda doctor`: HEALTHY (`36 HSACOs`); `amda-nvcc` smoke: PASS; `amda bench`: PASS (`217.8–372.2 µs` Cold Tier 0, `6.77 µs` AQL graph, `4.39 µs` fused); zero new `amdgpu` VM/page faults ([`gfx942-20261214-m7.md`](hardware_reports/gfx942-20261214-m7.md)) |

### 12. M8 on live MI325X (`gfx942`, 256 GiB HBM3E): 8-wave `tile256` FP16/BF16/FP8 (`1,056.9 TFLOP/s`), Stream-K, and `251.9 TFLOP/s` FA2 vs. Stock ROCm 10.2

Measured with [`examples/c_m8_bench.c`](../examples/c_m8_bench.c) and unmodified upstream `llama.cpp` (`1e9833634`, `build-cuda61-cublas`, `-ngl 99`, no env overrides) from the `9.23 MiB` Core Runtime (`/tmp/amda-clean`, `BAD_LDD=0`, zero `/opt/rocm` dependencies) on `AMD Instinct MI325X` (`gfx942`, 256 GiB HBM3E, 304 CUs); see [`docs/hardware_reports/gfx942-20261214-m8.md`](hardware_reports/gfx942-20261214-m8.md).

#### 12.1 M8 microbenchmarks ([`examples/c_m8_bench.c`](../examples/c_m8_bench.c))

| Kernel / Operation | Shape / Config | Latency | Throughput / Speedup | Accuracy / Status |
| --- | --- | ---: | ---: | --- |
| `tile256` FP16 GEMM (`cublasGemmEx`) | `4096 × 4096 × 4096` | `0.213 ms` | `644.14 TFLOP/s` (target `>= 600`) | `err = 0.00000` (PASS) |
| `tile256` BF16 GEMM (`cublasGemmEx`) | `4096 × 4096 × 4096` | `0.216 ms` | `637.72 TFLOP/s` | `err = 0.00000` (PASS) |
| `tile256` Native OCP FP8 `E4M3×E4M3` | `4096 × 4096 × 4096` | `0.130 ms` | `1,056.91 TFLOP/s` (target `>= 1,050`) | `err = 0.00037` (PASS) |
| `tile256` Native OCP FP8 `E4M3×E5M2` | `4096 × 4096 × 4096` | `0.131 ms` | `1,047.12 TFLOP/s` | `err = 0.00049` (PASS) |
| FP8 `-0.0` / Subnormal Edge Check | `128³` | n/a | n/a | `max_abs_err = 0.000000` (PASS) |
| Persistent Stream-K FP16 vs. DP | `3584 × 512 × 3584` | `0.079 ms` vs `0.155 ms` | `165.93` vs `84.77 TFLOP/s` (`1.96×`) | `err = 0.00000` (PASS) |
| Persistent Stream-K FP16 vs. DP | `18944 × 512 × 3584` | `0.153 ms` vs `0.177 ms` | `454.96` vs `391.93 TFLOP/s` (`1.16×`) | `err = 0.00000` (PASS) |
| Persistent Stream-K FP16 vs. DP | `4096 × 256 × 4096` | `0.063 ms` vs `0.172 ms` | `136.00` vs `50.02 TFLOP/s` (`2.72×`) | `err = 0.00000` (PASS) |
| GQA FlashAttention-2 `F16` (`Br=64`) | `28Q/4KV, S=2048, D=128` | `0.119 ms` | `251.87 TFLOP/s` (target `>= 250`) | `err = 0.00000` (PASS) |
| GQA FlashAttention-2 `F16` (`Br=128`) | `28Q/4KV, S=2048, D=128` | `0.121 ms` | `247.93 TFLOP/s` | `err = 0.00000` (PASS) |
| GQA FlashAttention-2 `BF16` (`Br=128`) | `28Q/4KV, S=2048, D=128` | `0.126 ms` | `238.38 TFLOP/s` | `err = 0.00002` (PASS) |
| PagedAttention `FP16 KV` / `FP8 E4M3 KV` | `B=2, 8Q/2KV, bs=16` | n/a | n/a | `max_abs_err = 0.00004` / `0.00000` (PASS) |

#### 12.2 Upstream `llama-bench` (`-p 128,512 -n 64,128 -r 5 -ngl 99`) vs. Stock ROCm 10.2

| Model (`Q4_0`, `-ngl 99`) | Test | AMDA M8 (`build-cuda61-cublas`, 0 ROCm) | Stock ROCm 10.2 | M8 Gate / Speedup |
| --- | --- | ---: | ---: | --- |
| `Qwen2.5-0.5B-Instruct` | `pp128` | `17,648.53 ± 2,510.05 tok/s` | n/a | PASS (`>= 15,964`) |
| `Qwen2.5-0.5B-Instruct` | `pp512` | `52,352.42 ± 3,983.71 tok/s` | `46,943.24 tok/s` | `1.12×` Stock ROCm 10.2 (`>= 51,638`) |
| `Qwen2.5-0.5B-Instruct` | `tg64` | `981.30 ± 10.13 tok/s` | n/a | PASS |
| `Qwen2.5-0.5B-Instruct` | `tg128` | `985.96 ± 5.05 tok/s` | n/a | PASS (`>= 800`) |
| `Qwen2.5-7B-Instruct` | `pp128` | `7,002.30 ± 606.19 tok/s` | n/a | PASS (`>= 4,905`) |
| `Qwen2.5-7B-Instruct` | `pp512` | `17,709.92 ± 616.48 tok/s` | `15,324.94 tok/s` | `1.16×` Stock ROCm 10.2 (`>= 16,857`) |
| `Qwen2.5-7B-Instruct` | `tg64` | `374.51 ± 1.37 tok/s` | n/a | PASS |
| `Qwen2.5-7B-Instruct` | `tg128` | `367.45 ± 6.13 tok/s` | n/a | PASS (`>= 360`) |

- Packaging and stability: `amda-core-linux-x86_64.tar.gz` = `9.23 MiB` (`<20 MiB` PASS, `36` embedded HSACOs = `3,729.7 KiB`), `BAD_LDD=0`, `amda doctor` HEALTHY, greedy parity `"The capital of France is Paris."` on both `0.5B` and `7B`, `DMESG_BEFORE=1433` / `DMESG_AFTER=1433` (`0` new GPU/VM faults).

### 13. M8.5 single-GPU comparison vs. Stock ROCm 10.2 (`MI325X`, `gfx942`)

Measured on a `MI325X` (`gfx942`, `255.69 GiB` HBM3E, 304 CUs) DigitalOcean droplet running Stock ROCm 10.2.0 (`HIP 7.17.26434`, `hipBLASLt`) and AMDA's `9.51 MiB` Core Runtime (`42` embedded HSACOs, `BAD_LDD=0`, `amda doctor` HEALTHY, `DMESG_BEFORE=0` / `DMESG_AFTER=0`); see [`docs/hardware_reports/gfx942-20261214-m85.md`](hardware_reports/gfx942-20261214-m85.md).

#### 13.1 Dense math and attention (`c_m8_bench` vs. Stock ROCm 10.2 `hipBLASLt`)

| Operation | Shape | AMDA Clean-Room | Stock ROCm 10.2 (`hipBLASLt`) | AMDA / ROCm 10.2 |
| --- | --- | ---: | ---: | ---: |
| FP16 GEMM (`tile256`) | `4096×4096×4096` | `663.26 TFLOP/s` (`0.207 ms`) | `828.52 TFLOP/s` (`0.1659 ms`) | `0.80×` (`err=0.00000`) |
| BF16 GEMM (`tile256`) | `4096×4096×4096` | `637.67 TFLOP/s` (`0.216 ms`) | `830.35 TFLOP/s` (`0.1655 ms`) | `0.77×` (`err=0.00000`) |
| FP8 `E4M3×E4M3` (`tile256`) | `4096×4096×4096` | `1,090.70 TFLOP/s` (`0.126 ms`) | `1,512.05 TFLOP/s` (`0.0909 ms`) | `0.72×` (`err=0.00037`) |
| FP8 `E4M3×E5M2` (`tile256`) | `4096×4096×4096` | `1,039.02 TFLOP/s` (`0.132 ms`) | `1,506.62 TFLOP/s` (`0.0912 ms`) | `0.69×` (`err=0.00049`) |
| Non-Square FP16 (`Stream-K`) | `3584×512×3584` | `168.49 TFLOP/s` (`1.99×` DP) | `513.67 TFLOP/s` (`0.0256 ms`) | `0.33×` |
| Non-Square FP16 (`Stream-K`) | `18944×512×3584` | `468.80 TFLOP/s` (`1.17×` DP) | `816.13 TFLOP/s` (`0.0852 ms`) | `0.57×` |
| Non-Square FP16 (`Stream-K`) | `4096×256×4096` | `137.72 TFLOP/s` (`2.75×` DP) | `403.31 TFLOP/s` (`0.0213 ms`) | `0.34×` |
| GQA FA2 (`F16` / `BF16`) | `28Q/4KV S=2048 D=128` | `259.75` (`Br=64`) / `237.70 TFLOP/s` | `N/A` (`torch` absent) | `err=0.00000` / `0.00002` |

#### 13.2 Matched-commit upstream `llama-bench` (`e1d0e16`, `-p 128,512 -n 64,128 -r 5 -ngl 99`)

| Model (`Q4_0`, `-ngl 99`) | Test | AMDA Clean-Room | Stock ROCm 10.2 (`build-hip`) | AMDA / ROCm 10.2 |
| --- | --- | ---: | ---: | ---: |
| `Qwen2.5-0.5B-Instruct` | `pp128` | `17,321.75 ± 3,061.23` | `16,074.21 ± 6,293.96` | `1.08×` |
| `Qwen2.5-0.5B-Instruct` | `pp512` | `52,392.00 ± 3,208.77` | `63,773.36 ± 5,798.62` | `0.82×` |
| `Qwen2.5-0.5B-Instruct` | `tg64` | `303.98 ± 0.93` | `786.07 ± 5.80` | `0.39×` (PTX fallback on `e1d0e16`) |
| `Qwen2.5-0.5B-Instruct` | `tg128` | `304.36 ± 0.63` | `778.32 ± 2.77` | `0.39×` (PTX fallback on `e1d0e16`) |
| `Qwen2.5-7B-Instruct` | `pp128` | `6,736.09 ± 657.72` | `7,535.87 ± 3,051.68` | `0.89×` |
| `Qwen2.5-7B-Instruct` | `pp512` | `17,472.92 ± 520.24` | `14,472.48 ± 450.56` | `1.21×` |
| `Qwen2.5-7B-Instruct` | `tg64` | `160.38 ± 0.31` | `347.28 ± 1.13` | `0.46×` (PTX fallback on `e1d0e16`) |
| `Qwen2.5-7B-Instruct` | `tg128` | `160.38 ± 0.23` | `348.12 ± 0.66` | `0.46×` (PTX fallback on `e1d0e16`) |

- What M8.5 exposed: On dense GEMMs (`4096³` FP16/BF16/FP8 and non-square `N=256..512`), Stock ROCm 10.2 `hipBLASLt` still led by `1.25×` to `3.05×`. On `llama.cpp` `e1d0e16` (matching greedy `"The capital of France is Paris."` on both stacks), AMDA led `7B pp512` (`1.21×`) and `0.5B pp128` (`1.08×`), but `e1d0e16` decode fell back to generic `sm_61` PTX (`304.36` / `160.38 tok/s`) because `ggml-cuda` changed `mul_mat_vec_q` and `rms_norm_f32` template signatures relative to the `1e9833634` matcher in [`q4_gemv.rs`](../crates/amda-compiler/src/q4_gemv.rs). That regression motivated M8.6's structural IR fingerprinter.

### 14. M8.6 single-GPU comparison vs. Stock ROCm 10.2 (`MI325X`, `gfx942`)

Measured on `MI325X` (`gfx942`, `255.69 GiB` HBM3E, 304 CUs) running Stock ROCm 10.2.0 (`HIP 7.17.26434`, `hipBLASLt`, `ggml-hip`) and AMDA's `9.84 MiB` Core Runtime (`42` embedded HSACOs, `4,076.2 KiB` LZ4 with LLVM `22.1.8` zero-spill `gfx942` bundle, `BAD_LDD=0`, `amda doctor` HEALTHY, zero new `dmesg` faults); see [`docs/hardware_reports/gfx942-20261214-m86.md`](hardware_reports/gfx942-20261214-m86.md).

#### 14.1 Dense math and attention (`c_m8_bench` vs. Stock ROCm 10.2 `hipBLASLt`)

| Operation | Shape | AMDA M8.6 Default | AMDA M8.6 Best Mode | Stock ROCm 10.2 (`hipBLASLt`) | M8.6 / ROCm 10.2 |
| --- | --- | ---: | ---: | ---: | ---: |
| FP16 GEMM (`tile256`) | `4096×4096×4096` | `658.79 TFLOP/s` (`0.209 ms`) | `662.18 TFLOP/s` (`0.208 ms`) | `823.02 TFLOP/s` (`0.1670 ms`) | `0.80×` (`err=0.00000`) |
| BF16 GEMM (`tile256`) | `4096×4096×4096` | `650.69 TFLOP/s` (`0.211 ms`) | `655.92 TFLOP/s` (`autotune`) | `828.83 TFLOP/s` (`0.1658 ms`) | `0.79×` (`err=0.00000`) |
| FP8 `E4M3×E4M3` (`tile256`) | `4096×4096×4096` | `953.24 TFLOP/s` (`0.144 ms`) | `953.24 TFLOP/s` | `1,491.41 TFLOP/s` (`0.0922 ms`) | `0.64×` (`err=0.00037`) |
| FP8 `E4M3×E5M2` (`tile256`) | `4096×4096×4096` | `940.65 TFLOP/s` (`0.146 ms`) | `960.80 TFLOP/s` (`FNUZ_FAST=1`) | `1,499.10 TFLOP/s` (`0.0917 ms`) | `0.64×` (`err=0.00049`) |
| Non-Square FP16 (`Stream-K`) | `3584×512×3584` | `145.90 TFLOP/s` (`1.72×` DP) | `166.88 TFLOP/s` (`autotune`) | `513.36 TFLOP/s` (`0.0256 ms`) | `0.33×` (`err=0.00000`) |
| Non-Square FP16 (`Stream-K`) | `18944×512×3584` | `413.83 TFLOP/s` (`0.99×` DP) | `456.09 TFLOP/s` (`0.152 ms`) | `820.79 TFLOP/s` (`0.0847 ms`) | `0.56×` (`err=0.00000`) |
| Non-Square FP16 (`Stream-K`) | `4096×256×4096` | `127.23 TFLOP/s` (`2.51×` DP) | `176.20 TFLOP/s` (`autotune`) | `402.29 TFLOP/s` (`0.0214 ms`) | `0.44×` (`err=0.00000`) |
| GQA FA2 (`F16` / `BF16`) | `28Q/4KV S=2048 D=128` | `273.47` (`Br=64`) / `244.59` (`Br=128`) | `273.47` / `240.64` (`BF16`) | `N/A` (`torch` absent) | `err=0.00000` / `0.00002` |

#### 14.2 Matched-commit upstream `llama-bench` (`e1d0e16f7`, `-p 128,512 -n 64,128 -r 5 -ngl 99`)

| Model (`Q4_0`, `-ngl 99`) | Test | AMDA M8.6 (`build-cuda61-cublas`) | Stock ROCm 10.2 (`build-hip`) | M8.6 / ROCm 10.2 |
| --- | --- | ---: | ---: | ---: |
| `Qwen2.5-0.5B-Instruct` | `pp128` | `17,578.47 ± 2,455.09 tok/s` | `13,066.42 ± 5,831.42 tok/s` | `1.35×` |
| `Qwen2.5-0.5B-Instruct` | `pp512` | `52,867.70 ± 3,291.16 tok/s` | `57,702.09 ± 15,120.41 tok/s` | `0.92×` |
| `Qwen2.5-0.5B-Instruct` | `tg64` | `987.18 ± 8.14 tok/s` | `660.14 ± 284.77 tok/s` | `1.50×` |
| `Qwen2.5-0.5B-Instruct` | `tg128` | `991.72 ± 4.29 tok/s` | `783.77 ± 2.83 tok/s` | `1.27×` |
| `Qwen2.5-7B-Instruct` | `pp128` | `7,231.53 ± 567.01 tok/s` | `7,295.08 ± 3,328.28 tok/s` | `0.99×` (parity) |
| `Qwen2.5-7B-Instruct` | `pp512` | `18,090.84 ± 532.19 tok/s` | `13,722.56 ± 1,755.23 tok/s` | `1.32×` |
| `Qwen2.5-7B-Instruct` | `tg64` | `366.90 ± 0.80 tok/s` | `346.42 ± 1.00 tok/s` | `1.06×` |
| `Qwen2.5-7B-Instruct` | `tg128` | `368.16 ± 0.65 tok/s` | `346.05 ± 0.51 tok/s` | `1.06×` |

- M8.6 notes: Structural `V3Master` and `NativeRmsNormQ8_1Direct` matching (`arg[26]` `block_q8_1` decode and barrier tracking), double-buffered `mmq.rs` + `T64x64`, `Skinny128x64` / `PersistSk128x64` 32×32 MFMA, packed BF16 epilogues, and `s_setprio` FA2 put AMDA back ahead of Stock ROCm 10.2 on `0.5B pp128` (`1.35×`), `0.5B tg64/128` (`1.50×`/`1.27×`), `7B pp512` (`1.32×`), and `7B tg64/128` (`1.06×`) with greedy parity, and raised `GQA FA2` to `273.47 TFLOP/s`. Stock ROCm 10.2 `hipBLASLt` still led dense `c_m8_bench` GEMMs (`823` FP16 / `1,491` FP8 TFLOP/s), addressed next in M8.7.

### 15. M8.7 CDNA3 `.s` microkernels vs. Stock ROCm 10.2 (`MI325X`, `gfx942`)

Measured on `MI325X` (`gfx942`, `255.69 GiB` HBM3E, 304 CUs) running Stock ROCm 10.2.0 (`HIP 7.17.26434`, `hipBLASLt`, `ggml-hip`) and AMDA's `10.01 MiB` Core Runtime (`42` embedded HSACOs, `4,158.9 KiB` LZ4 with LLVM `22.1.8` zero-spill `gfx942` bundle, `BAD_LDD=0`, `amda doctor` HEALTHY, zero new `dmesg` GPU faults); see [`docs/hardware_reports/gfx942-20261215-m87.md`](hardware_reports/gfx942-20261215-m87.md).

#### 15.1 Dense math, steady-state GEMMs, and attention (`c_m8_bench` + `amda_ext_bench` vs. Stock ROCm 10.2 `hipBLASLt`)

| Operation | Shape | AMDA M8.7 (`c_m8_bench` best) | AMDA M8.7 (`amda_ext_bench` 100-iter) | Stock ROCm 10.2 (`hipBLASLt`) | M8.7 Best / ROCm 10.2 |
| --- | --- | ---: | ---: | ---: | ---: |
| FP16 GEMM (`Asm256x224`) | `4096×4096×4096` | `721.69 TFLOP/s` (`0.190 ms`) | `817.95 TFLOP/s` (`0.1680 ms`) | `823.02 TFLOP/s` (`0.1670 ms`) | `0.99×` (`err=0.00000`) |
| BF16 GEMM (`Asm256x224`) | `4096×4096×4096` | `706.93 TFLOP/s` (`0.194 ms`) | `834.11 TFLOP/s` (`0.1648 ms`) | `828.83 TFLOP/s` (`0.1658 ms`) | `1.01×` |
| FP8 `E4M3×E4M3` | `4096×4096×4096` | `1217.28 TFLOP/s` (`FNUZ_FAST=1`) | `1356.60 TFLOP/s` (`FNUZ_FAST=1`, `0.1013 ms`) | `1491.41 TFLOP/s` (`0.0922 ms`) | `0.91×` (`err=0.00073`) |
| FP8 `E4M3×E5M2` | `4096×4096×4096` | `1197.78 TFLOP/s` (`FNUZ_FAST=1`) | `1488.50 TFLOP/s` (`FNUZ_FAST=1`, `0.0923 ms`) | `1499.10 TFLOP/s` (`0.0917 ms`) | `0.99×` (`err=0.00183`) |
| Non-Square FP16 (`Stream-K` / Skinny) | `3584×512×3584` | `300.33 TFLOP/s` (`autotune`) | `363.53 TFLOP/s` (`0.0362 ms`) | `513.36 TFLOP/s` (`0.0256 ms`) | `0.71×` (`err=0.00000`) |
| Non-Square FP16 (`Stream-K` / Skinny) | `18944×512×3584` | `614.25 TFLOP/s` (`autotune`, `1.07×` DP) | `602.68 TFLOP/s` (`0.1154 ms`) | `820.79 TFLOP/s` (`0.0847 ms`) | `0.75×` (`err=0.00000`) |
| Non-Square FP16 (`Stream-K` / Skinny) | `4096×256×4096` | `243.88 TFLOP/s` (`autotune`) | `277.33 TFLOP/s` (`0.0310 ms`) | `402.29 TFLOP/s` (`0.0214 ms`) | `0.69×` (`err=0.00000`) |
| GQA FA2 (`F16` / `BF16`) | `28Q/4KV S=2048 D=128` | `264.87` (`Br=64`) / `255.13` (`BF16 Br=128`) | n/a | `N/A` (`torch` absent) | `err=0.00000` / `0.00002` |

#### 15.2 Matched-commit upstream `llama-bench` (`e1d0e16f7`, `-p 128,512 -n 64,128 -r 5 -ngl 99`)

| Model (`Q4_0`, `-ngl 99`) | Test | AMDA M8.7 (`build-cuda61-cublas`) | Stock ROCm 10.2 (`build-hip`) | M8.7 / ROCm 10.2 |
| --- | --- | ---: | ---: | ---: |
| `Qwen2.5-0.5B-Instruct` | `pp128` | `17,800.89 ± 2,343.66 tok/s` | `13,066.42 ± 5,831.42 tok/s` | `1.36×` |
| `Qwen2.5-0.5B-Instruct` | `pp512` | `46,164.91 ± 11,709.28 tok/s` | `57,702.09 ± 15,120.41 tok/s` | `0.80×` |
| `Qwen2.5-0.5B-Instruct` | `tg64` | `990.63 ± 9.47 tok/s` | `660.14 ± 284.77 tok/s` | `1.50×` |
| `Qwen2.5-0.5B-Instruct` | `tg128` | `992.77 ± 3.68 tok/s` | `783.77 ± 2.83 tok/s` | `1.27×` |
| `Qwen2.5-7B-Instruct` | `pp128` | `7,052.42 ± 598.24 tok/s` | `7,295.08 ± 3,328.28 tok/s` | `0.97×` |
| `Qwen2.5-7B-Instruct` | `pp512` | `17,593.99 ± 528.65 tok/s` | `13,722.56 ± 1,755.23 tok/s` | `1.28×` |
| `Qwen2.5-7B-Instruct` | `tg64` | `362.23 ± 4.22 tok/s` | `346.42 ± 1.00 tok/s` | `1.05×` |
| `Qwen2.5-7B-Instruct` | `tg128` | `356.51 ± 4.61 tok/s` | `346.05 ± 0.51 tok/s` | `1.03×` |

- M8.7 notes: Rewriting AMDA's `gfx942` `.s` GEMM microkernels around 8-wave `16×16` split-pair-1 `SIA3` + `s_setprio` loops, padded `256×224` (`65,536 B`) LDS tiles, and coalesced LDS epilogues pushed steady-state `4096³` throughput to `834.11 TFLOP/s` BF16 (`1.01×` Stock ROCm 10.2), `817.95 TFLOP/s` FP16 (`0.99×`), and `1,488.50 TFLOP/s` FP8 `E4M3×E5M2` (`0.99×`), with `0` accuracy failures and `BAD_LDD=0`.

### 16. M8.8 DevCloud MI300X (`gfx942`): 6-shape `.s` GEMMs, KFD queue isolation, and stress validation vs. Stock ROCm

Measured on AMD Developer Cloud `gpu-mi300x1-192gb-devcloud` (`gfx942`, PCI DID `0x74b5`, `191.69 GiB` HBM3, 304 CUs, `Linux 6.8.0-151-generic`, `amdgpu 3.65.0`) running Stock ROCm `HIP 7.17.26434` (`hipBLASLt`, `ggml-hip`) and AMDA's `10.04 MiB` Core Runtime (`42` embedded HSACOs = `4,179.8 KiB` LZ4 with LLVM `22.1.8`, `BAD_LDD=0`, `amda doctor` HEALTHY, `STRESS_PASS=5/5`, `DMESG_BEFORE=1004 DMESG_AFTER=1004`, `0` new `amdgpu`/`kfd` faults); see [`docs/hardware_reports/gfx942-20261215-m88.md`](hardware_reports/gfx942-20261215-m88.md).

#### 16.1 Steady-state GEMMs (`m88_ext_bench`, `AMDA_DISABLE_EXTERNAL_LLVM=1`) vs. Stock ROCm `hipBLASLt`

| Operation | Shape | AMDA M8.8 Default | AMDA Best (`FP8_FNUZ_FAST=1` / `AUTOTUNE=1`) | Stock ROCm (`hipBLASLt`) | M8.8 Best / ROCm |
| --- | --- | ---: | ---: | ---: | ---: |
| FP16 GEMM (`Asm64x64`) | `1024×1024×1024` | `231.75 TFLOP/s` | `248.18 TFLOP/s` (`autotune`) | `243.59 TFLOP/s` (`0.0088 ms`) | `1.02×` |
| FP16 GEMM (`Asm128x64`) | `2048×2048×2048` | `369.64 TFLOP/s` | `367.19 TFLOP/s` | `528.03 TFLOP/s` (`0.0325 ms`) | `0.70×` (`err=0.00000`) |
| FP16 GEMM (`Asm256x224`) | `4096×4096×4096` | `747.46 TFLOP/s` | `747.49 TFLOP/s` (`autotune`) | `762.35 TFLOP/s` (`0.1803 ms`) | `0.98×` (`err=0.00000`) |
| BF16 GEMM (`Asm256x224`) | `4096×4096×4096` | `742.72 TFLOP/s` | `716.08 TFLOP/s` (`autotune`) | `754.29 TFLOP/s` (`0.1822 ms`) | `0.98×` (`err=0.00000`) |
| FP8 `E4M3×E4M3` | `4096×4096×4096` | `1227.46 TFLOP/s` | `1339.31 TFLOP/s` (`FNUZ_FAST=1`) | `1391.14 TFLOP/s` (`0.0988 ms`) | `0.96×` (`err=0.00073`) |
| FP8 `E4M3×E5M2` | `4096×4096×4096` | `1245.05 TFLOP/s` | `1365.62 TFLOP/s` (`FNUZ_FAST=1`) | `1397.32 TFLOP/s` (`0.0984 ms`) | `0.98×` (`err=0.00183`) |
| FP16 GEMM (`Asm256x224`) | `8192×8192×4096` | `773.69 TFLOP/s` | `780.88 TFLOP/s` (`FNUZ_FAST=1`) | n/a *(ROCm ran `8192³`)* | `err=0.00000` |
| FP16 GEMM (`Asm256x224`) | `8192×8192×8192` | `751.26 TFLOP/s` | `748.93 TFLOP/s` (`FNUZ_FAST=1`) | `825.27 TFLOP/s` (`1.3323 ms`) | `0.91×` (`err=0.00000`) |
| FP16 GEMM (`Asm256x256`) | `4096×14336×4096` | `798.63 TFLOP/s` | `793.84 TFLOP/s` (`FNUZ_FAST=1`) | `849.45 TFLOP/s` (`0.5663 ms`) | `0.94×` (`err=0.00000`) |
| Skinny FP16 (`Asm256x128`) | `18944×512×3584` | `647.32 TFLOP/s` | `648.50 TFLOP/s` (`FNUZ_FAST=1`) | `714.71 TFLOP/s` (`0.0973 ms`) | `0.91×` (`err=0.00000`) |
| Skinny FP16 (`Asm128x64 SK=1`) | `3584×512×3584` | `346.61 TFLOP/s` | `344.82 TFLOP/s` (`FNUZ_FAST=1`) | `472.67 TFLOP/s` (`0.0278 ms`) | `0.73×` (`err=0.00000`) |
| Skinny FP16 (`Asm128x64 SK=2`) | `4096×256×4096` | `313.65 TFLOP/s` | `315.21 TFLOP/s` (`FNUZ_FAST=1`) | `380.79 TFLOP/s` (`0.0226 ms`) | `0.83×` (`err=0.00000`) |
| GQA FA2 (`F16` / `BF16`, `c_m8_bench`) | `28Q/4KV S=2048 D=128` | `254.35` (`Br=64`) / `243.12` | `254.54` (`autotune`) / `243.94` (`BF16`) | `N/A` (`torch` absent) | `Accuracy failures : 0` |

#### 16.2 Matched-commit upstream `llama-bench` (`e1d0e16f7`, `-p 128,512 -n 64,128 -r 5 -ngl 99`)

| Model (`Q4_0`, `-ngl 99`) | Test | AMDA M8.8 (`build-cuda61-cublas`) | Stock ROCm (`build-hip`) | M8.8 / ROCm |
| --- | --- | ---: | ---: | ---: |
| `Qwen2.5-0.5B-Instruct` | `pp128` | `20,214.45 ± 4,246.30 tok/s` | `16,111.40 ± 5,383.38 tok/s` | `1.25×` |
| `Qwen2.5-0.5B-Instruct` | `pp512` | `54,708.38 ± 7,309.14 tok/s` | `57,232.32 ± 6,235.75 tok/s` | `0.96×` |
| `Qwen2.5-0.5B-Instruct` | `tg64` | `999.84 ± 16.34 tok/s` | `789.32 ± 5.57 tok/s` | `1.27×` |
| `Qwen2.5-0.5B-Instruct` | `tg128` | `1,007.30 ± 7.07 tok/s` | `788.25 ± 2.53 tok/s` | `1.28×` |
| `Qwen2.5-7B-Instruct` | `pp128` | `6,841.96 ± 904.99 tok/s` | `7,545.25 ± 1,710.90 tok/s` | `0.91×` |
| `Qwen2.5-7B-Instruct` | `pp512` | `14,970.49 ± 542.58 tok/s` | `12,586.00 ± 238.29 tok/s` | `1.19×` |
| `Qwen2.5-7B-Instruct` | `tg64` | `337.33 ± 1.06 tok/s` | `302.31 ± 0.63 tok/s` | `1.12×` |
| `Qwen2.5-7B-Instruct` | `tg128` | `335.37 ± 1.25 tok/s` | `302.13 ± 0.31 tok/s` | `1.11×` |

- M8.8 notes: Expanding `cdna3_asm_gemm.rs` to 6 `SIA3` tile shapes (`24` kernels including `Tile256x256`, 4-op branchless OCP→FNUZ SWAR, and single-pass `sc0 sc1` Split-K) and isolating `amd_queue_t` `ptrs_alloc` in dedicated `2 MiB` GPUVM PDEs with shared KFD scratch and `Context` queue pooling (`5/5` stress runs, `0` `dmesg` faults) brought MI300X `1024³` to `248.18 TFLOP/s` (`1.02×` ROCm), `4096³` to `0.98×` ROCm across FP16/BF16/FP8, and `0.5B` / `7B` `llama.cpp` decode to `1,007.30` / `337.33 tok/s` (`1.28×` / `1.12×` ROCm).

### 17. M9 bare-metal `8× MI300X OAM` validation (Hot Aisle: xGMI4 collectives, TP fusion, and 8× LLM runs)

Measured on Hot Aisle bare metal (`ENC1-CLS01-SVR14`, `8× AMD Instinct MI300X OAM` `gfx942`, `1.536 TiB` HBM3, 56 directed xGMI links, zero `/opt/rocm`) against Stock ROCm 10.2 (`RCCL`, `hipBLASLt`, `ggml-hip`) on the same node; see [`docs/hardware_reports/gfx942-20261216-m9-hotaisle.md`](hardware_reports/gfx942-20261216-m9-hotaisle.md).

| Benchmark / Gate (`8× MI300X OAM`) | AMDA Verified (`0` ROCm) | Stock ROCm 10.2 (`RCCL` / `ggml-hip`) | Ratio / Result |
| --- | ---: | ---: | --- |
| `AllReduce` `4 KiB` / `256 KiB` (`f16`, `graph-pipe`) | `18.97 µs` / `26.11 µs` | `180.14 µs` / `184.64 µs` (`hip-graph`) | `9.50×` / `7.07×` faster (`err = 0.00e+00`) |
| `AllReduce` `128 MiB` (`f32`, `graph-pipe`) | `275.95 GB/s` (`851.18 µs`) | `264.68` – `269.19 GB/s` | `1.03× – 1.04×` xGMI parity (`err = 0.00e+00`) |
| Fused TP Decode (`4096×512` `f16` / `bf16`, `fused-pipe`) | `32.64 µs` / `32.48 µs` | `196.20 µs` / `200.60 µs` (`hip-graph`) | `6.01×` / `6.18×` faster (`failures = 0`) |
| 8× Node FP8 GEMM (`bench_8gpu_gemm_amda_200`) | `10.133 PFLOP/s` wall (`10.203–10.306` sum) | n/a | `1.24–1.31 PF/s` per GPU |
| `Qwen3.8-27B Q4_0` 1-GPU (`GPU 6`, `tg64`) | `91.51 tok/s` (`cublas`) / `90.22` (`mmq`) | `91.48 tok/s` | `98.6% – 100.0%`, `BIT_EXACT_MATCH` |
| `Qwen3.8-27B Q4_0` 8× DP (NUMA-pinned) | `19,809.1 tok/s` `pp1024`, `724.6–729.5 tok/s` `tg64/256` | `23,309.2 tok/s` `pp1024`, `728.4 tok/s` `tg64` | `99.5%` 8× decode (`0` failures) |
| `Qwen4-35B-A3B Q8_0` 8× DP (`444.2B` params) | `31,338.6 tok/s` `pp1024`, `770.9 tok/s` `tg64` | `129.5 tok/s` (1-GPU) | `0` failures (`95.8` 1-GPU `tg64`, `0.74×`) |
| `amda-nvcc` (`strace`) & 25-Round Soak | `0` `/usr/bin/nvcc` execs, `25/25` rounds (`0` failures) | n/a | `12.25 MiB` tarball, `7.02 MiB` `.deb`, `BAD_LDD=0`, `dmesg` `188 -> 188` |

### 18. Post-M9 DevCloud MI300X (`gfx942`): Wave64 MoE, K-quant, and hybrid attention

Measured on AMD Developer Cloud MI300X VF (`gfx942`, `196,288 MiB` HBM3, 304 CUs, `Linux 6.8.0-149-generic`, ROCm `7.17.26434`) running upstream `llama.cpp` (`677fdb7`, `-p 512 -n 128 -r 5 -ngl 99`) with AMDA's embedded AOT bundle (`42` HSACOs = `5,984.6 KiB` LZ4, `13.07 MiB` core tarball, `BAD_LDD=0`, `amda doctor` HEALTHY, KFD workspace tests `100%` pass / `0` skipped, `DMESG_BEFORE=21 DMESG_AFTER=21 DMESG_DELTA=0`).

| Model (`-ngl 99`) | Test | AMDA (`build-cuda61`, 0 ROCm) | Stock ROCm 10.2 (`build-hip`) | Ratio | Greedy Parity (`64` tok) |
| --- | --- | ---: | ---: | ---: | --- |
| `Qwen3.8-27B Q4_0` | `pp512` | `3,092.01 ± 146.17 tok/s` | `3,017.44 ± 17.14 tok/s` | `1.02×` | `BIT_EXACT_MATCH` |
| `Qwen3.8-27B Q4_0` | `tg128` | `99.95 ± 0.30 tok/s` | `91.65 ± 0.12 tok/s` | `1.09×` | `BIT_EXACT_MATCH` |
| `Qwen3.8-27B UD-Q4_K_M` | `pp512` | `2,861.49 ± 61.50 tok/s` | `2,852.63 ± 89.10 tok/s` | `1.00×` | `BIT_EXACT_MATCH` |
| `Qwen3.8-27B UD-Q4_K_M` | `tg128` | `86.73 ± 0.19 tok/s` | `93.19 ± 0.08 tok/s` | `0.93×` | `BIT_EXACT_MATCH` |
| `Qwen4-35B-A3B Q8_0` | `pp512` | `5,163.13 ± 107.17 tok/s` | `6,352.18 ± 104.80 tok/s` | `0.81×` | `BIT_EXACT_MATCH` (`AMDA_CUBLAS_NO_MFMA=1`) |
| `Qwen4-35B-A3B Q8_0` | `tg128` | `98.95 ± 6.29 tok/s` | `116.12 ± 0.05 tok/s` | `0.85×` | `BIT_EXACT_MATCH` (`AMDA_CUBLAS_NO_MFMA=1`) |

- Wave64 kernels added (`amda-compiler`, `amda-runtime`):
  - Hybrid attention and conversions (`hybrid_ops.rs`): `amda_ggml_gdn_f32_d128` (`64`-thread `4`-col/WG grid `[H, n_seqs, 32]`), `amda_ggml_bf16_gemv_w64`, `amda_ggml_topk_moe_w64`, coalesced `amda_ggml_concat_non_cont_u32` (power-of-2 bitshift lane mapping + aligned `u32`/`vec4` copy), `amda_ggml_unary_gated_q8_1`, `16`-block/`256`-thread `amda_ggml_dequant_{q4_k,q5_k,iq4_xs}_f16`, and `4`-vec4/thread `amda_ggml_cvt_{f32_to_f16,f16_to_f32}_v4`.
  - K-quant and MoE MMVQ (`q4_gemv.rs`): `16` lanes/super-block `4`-superblock/Wave64 `<4 x i32>` `sdot4` loops for `Q4_K`, `Q5_K`, and `IQ4_XS` (`v_perm` LUT), plus `W256` (`4`-row/WG) Wave64 routed+shared MoE kernels (`nrows_dst >= 512`), multi-row `rms_norm_q8_1`, and `d=256` FlashAttention-2 (`attention.rs`).

### 19. M10 `1× MI300X` (`gfx942`): Unmodified PyTorch 2.16, Triton 3.9.0, & vLLM 0.35.0 V1

Measured on AMD Developer Cloud `1× MI300X` (`gfx942`, `196,288 MiB` HBM3, `304` CUs, `/dev/kfd`) running unmodified upstream CUDA wheels (`torch-2.16.0.dev20261102+cu130`, `triton-3.9.0+gitb7ddcf86`, `torchvision-0.30.0.dev20261103+cu130`, `vllm-0.35.0`, `pynvml-13.0.1`) overlaid with `amda python-setup` (`overlaid=26, triton_ptxas=2`, `535` fatbins / `477` PTX entries ready in `torch/lib/libtorch_cuda.so`); see [`docs/hardware_reports/gfx942-20261217-m10-1x.md`](hardware_reports/gfx942-20261217-m10-1x.md). (`8× MI300X` `TP=8` `vLLM` benchmarks deferred pending `8×` availability.)

| Workload / Check | Observed Result on `1× MI300X` |
| --- | --- |
| Package & cleanroom audit | `13.86 MiB` (`14,537,174` B) tarball, `7.21 MiB` (`7,561,108` B) `.deb`, `42` AOT HSACOs (`5,984.6 KiB`), `BAD_LDD=0`, `BAD_MAPS=0` (PyTorch & `vLLM`), `DMESG_DELTA=0` (`67 -> 67`) |
| KFD workspace tests & diagnostics | `0` failed across all workspace crates (`amda-cublas` 15, `amda-cuda` 6 + 17 integration, `amda-runtime` 39, `amda-compiler` 48, `amda-hal` 16, etc.); `amda doctor`: `HEALTHY` (`AMDA_WATCHDOG_MS=30000`) |
| `torch.cuda` / `pynvml` / VMM / IPC / Graphs / `libnvrtc` | `capability=(8, 9)` (`AMDA_CUDA_ARCH=80\|90` verified), `191 GiB` / `42C` / `155.0W`, VMM `expandable_segments`, cross-process `cudaIpc*` bit-exact, `CUDAGraph` replay bit-exact, `libnvrtc.so.13` `v12.8` (`4369B`), warm cache load `533.77–589.35 µs` |
| ATen & Triton `3.9.0` kernels | FP32/FP16/BF16/FP64 matmul, `_scaled_mm` FP8, SDPA, SiLU/softmax, `curand`, Triton `vector_add`/RMSNorm/FP8 `tl.dot` GEMM/causal FA2 bit-exact (`torch.topk` `rows=256/512` & `1024 f32` exact; `1024 bf16` `4/5`) |
| `vLLM 0.35.0` V1 (`TRITON_ATTN`, `Qwen/Qwen2.5-0.5B-Instruct`, `bf16`) | `attention \| 24 \| TRITON_ATTN`, `torch.compile` `14.84 s`, `56.6 GiB` KV cache (`77,248` blocks), `51` piecewise + `51` full CUDA graphs (`22 s`, `0.03 GiB`), init `99.07 s`, generation in `2.02 s` (`BAD_MAPS=0`) |

### 20. First live CDNA4 run: `1× MI355X` (`gfx950`) against Stock ROCm 10.2

Measured on a Dell PowerEdge XE9785L (8× AMD Instinct MI355X OAM, `gfx950`, `294,896 MiB` HBM3E, `256` CUs, `160 KiB` LDS/CU; GPU 0 only, default clocks, `1400 W` cap) with `Linux 6.8.0-151-generic`, `amdgpu-dkms 7.2.3`, AMDA `735b3ad`, `rustc 1.100.1`, and an LLVM `22.1.8` Tier 1 sidecar. The embedded AOT bundle has no `gfx950` HSACOs, so every kernel was compiled by Tier 0 JIT or the sidecar. The baseline is Stock ROCm 10.2.0 (HIP `7.17.26434`, hipBLASLt heuristic top-1) on the same GPU, back-to-back, with the same shapes, layouts, and warmup/timed counts as `c_m8_bench`. Values are medians of 5 process runs. Full data and the ROCm-side sources are in [`gfx950-20261219-735b3ad.md`](hardware_reports/gfx950-20261219-735b3ad.md).

| Workload | AMDA | Stock ROCm 10.2 | Ratio |
| --- | ---: | ---: | ---: |
| FP16 / BF16 GEMM `4096³` | `485.2` / `484.9 TF/s` | `1,744.8` / `1,733.6 TF/s` | `0.28×` / `0.28×` |
| FP8 E4M3×E4M3 / E4M3×E5M2 → F16 `4096³` | `916.5` / `916.7 TF/s` | `2,885.6` / `2,875.1 TF/s` | `0.32×` / `0.32×` |
| FP16 `3584×512×3584` / `18944×512×3584` / `4096×256×4096` | `192.7` / `513.8` / `167.5 TF/s` | `445.5` / `1,129.6` / `349.1 TF/s` | `0.43×` / `0.45×` / `0.48×` |
| Eager launch async / launch+sync | `1.85` / `12.2 µs` | `4.80` / `9.0 µs` | `2.6×` faster / `0.74×` |
| DtoD `256 MiB` | `2,163 GB/s` | `2,699 GB/s` | `0.80×` |
| 100-node graph replay | `168.2 µs` | `144.2 µs` | `0.86×` |
| GQA FA2 `28Q/4KV S=2048 D=128` causal (F16 Br=64 / BF16 Br=128) | `302.6` / `271.7 TF/s` | n/a | `0` accuracy failures |

- `hardware_report.sh` passes (`cargo test --workspace` `186` passed / `0` failed, live `amda bench` PASS, `amda doctor` `HEALTHY`). Every accuracy gate in `c_m3a_bench`, `c_m3b_bench`, and `c_m8_bench` passes, including the OCP FP8 `-0.0`/subnormal test and FP8 PagedAttention.
- The GEMM gap comes from `gfx950` reusing the CDNA3 MFMA instructions (`16x16x16`/`32x32x8` f16/bf16, FP8 `16x16x32`/`32x32x16`). The CDNA4 double-rate `16x16x32`/`32x32x16` f16/bf16 and `f8f6f4` instructions are not used, and LDS is modeled at `64 KiB` instead of `160 KiB`.

### 21. `1× Radeon AI PRO R9700` (`gfx1201`) against Stock ROCm 10.1

Measured on 1× AMD Radeon AI PRO R9700 (`gfx1201`, `32,624 MiB`, `64` CUs, `300 W` cap, default clocks) on a Dell PowerEdge R770, bare metal, with `Linux 7.0.0-44-generic`, `amdgpu-dkms 7.1.9`, AMDA `9780160`, `rustc 1.100.1`, and an LLVM `22.1.8` sidecar. AMDA values are medians of 5 runs. The baseline is Stock ROCm 10.1.0 (HIP `7.16.26385`, hipBLASLt heuristic top-1; ROCm 10.2 was not installed on this host) on the same card, back-to-back, medians of 2 runs. Full data is in [`gfx1201-20261221-9780160.md`](hardware_reports/gfx1201-20261221-9780160.md).

| Workload | AMDA | Stock ROCm 10.1 | Ratio |
| --- | ---: | ---: | ---: |
| FP16 / BF16 GEMM `4096³` | `92.3` / `90.2 TF/s` | `151.7` / `150.0 TF/s` | `0.61×` / `0.60×` |
| FP8 E4M3×E4M3 / E4M3×E5M2 → F16 `4096³` | `143.6` / `143.2 TF/s` | `317.1` / `316.6 TF/s` | `0.45×` / `0.45×` |
| FP16 `3584×512×3584` / `18944×512×3584` / `4096×256×4096` | `66.3` / `40.3` / `51.1 TF/s` | `121.1` / `119.0` / `119.7 TF/s` | `0.55×` / `0.34×` / `0.43×` |
| Eager launch async / launch+sync | `2.73` / `20.9 µs` | `6.25` / `25.8 µs` | `2.3×` / `1.2×` faster |
| DtoD `256 MiB` | `259 GB/s` | `290 GB/s` | `0.89×` |
| 100-node graph replay | `221.5 µs` | `223.1 µs` | `1.01×` |
| GQA FA2 `28Q/4KV S=2048 D=128` causal (F16 Br=64) | `24.8 TF/s` | n/a | — |

- `hardware_report.sh` passes (`cargo test --workspace` `220` passed / `0` failed, live `amda bench` PASS), and so does every `c_m3a_bench` / `c_m3b_bench` check.
- `c_m8_bench` reports PagedAttention FP16/FP8 KV accuracy failures (`0.03125` / `0.0625`), and BF16 FA2 (Br=128) takes about `6.6 s` per call; both are tracked in #67.

## Notes on the `amda bench` sections

### [1] Tiered JIT compile latency
- Cold Tier 0 skips external LLVM tools and lowers PTX through `amda-compiler`'s SSA IR, divergence-aware register allocator, and native AMDGPU machine-code encoder. On the EPYC + MI325X host, cold Tier 0 takes `54.1–133.8 µs` compared to `25,358.3–35,619.1 µs` for cold Tier 1 (`opt -O2` + `llc` + `ld.lld`), which is `251.27×–468.49×` faster.
- Warm cache hits read pre-built HSACO files from the SHA-256 disk cache without re-parsing PTX (`11.9–20.3 µs` on MI325X), and hot kernels swap from Tier 0 to Tier 1 code objects at runtime once they cross `AMDA_PROMOTE_THRESHOLD`.

### [2] Eager dispatch vs. pre-baked AQL graphs
- On live MI325X `/dev/kfd` hardware, pre-baking an `ExecutionGraph` drops per-launch dispatch overhead from `592.53 µs/launch` to `4.77 µs/launch` (`124.19×` faster) by copying pre-built 64-byte HSA AQL packets into the user-mode ring and writing the SOC15 doorbell once.
- On `MockBackend`, pre-baking also trims host argument setup (`1173.57 µs` -> `891.16 µs` on `gfx1100`, `964.03 µs` -> `745.02 µs` on `gfx942`).

### [3] Cross-kernel elementwise IR fusion (`vector_add -> relu_scale`)
- `amda-compiler::fusion` merges the producer/consumer pair into one AMDA IR kernel inside `ExecutionGraph::instantiate_with_compiler` / `Context::instantiate_graph`:
  - Dispatches drop in half: `2` kernel steps (`100` dispatches over 50 iterations) collapse to `1` fused step (`50` dispatches).
  - Global memory traffic drops by 40%: skipping the intermediate write (`4 B`) and reload (`4 B`) cuts I/O from `20 B/elem` (`A + B + tmp_write + tmp_read + out_write`) to `12 B/elem`.
  - On live MI325X, runtime drops from `9.68 µs/iter` unfused to `4.91 µs/iter` fused (`1.97×` faster, `max_abs_err = 0.0e0`).

### [4] BLAS and quantized microbenchmarks
- `cuBLAS SGEMM (32x32x32 steady)`: `0.039 ms/gemm` (`39 µs`) on live MI325X `/dev/kfd` (`12.723 ms` / `12.239 ms` on CPU-interpreted `MockBackend`).
- `GGML Q4_0 x Q8_1 (16x128 cold+run)`: `53.503 ms` on live MI325X, mostly spent in the one-time `~35.6 ms` cold Tier 1 `opt+llc+ld.lld` compile of the `dp4a`/`prmt`/warp-shuffle kernel before sub-100 µs GPU execution.
