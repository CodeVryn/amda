# AMDA

A CUDA-compatible, AMD-native GPU computing stack built from scratch in pure Rust (`std`-only, zero external crate dependencies).

AMDA bridges CUDA C++ `.cu` sources, `nvcc` fatbins, and cuBLAS/cuBLASLt/NCCL/NVML workloads onto AMD RDNA (`gfx1030`, `gfx1100`–`1103`, `gfx1150`/`1151` Strix Point & **128 GB Strix Halo**, `gfx1200`/`1201` RDNA4) and CDNA (`gfx908`/`90a`/`942`/`950`) GPUs via an **`8.69 MiB` zero-ROCm / zero-LLVM Core Runtime**, a zero-`nvcc` upstream Clang `.cu` / Tile frontend (`amda cc` / `amda-nvcc`), a direct Linux `/dev/kfd` + HSA AQL + xGMI P2P HAL, drop-in `libnccl.so.2` (`amda-nccl`), an in-process Multi-GPU Virtual AMD GPU (`MockBackend`), and a **tiered JIT + multi-SKU AOT + whole-layer cross-kernel fusion & INT8-MFMA MMQ pipeline** designed to beat **Stock ROCm 10.2** on same-GPU prefill/decode/launch/footprint and **NVIDIA CUDA 13.5** on TCO & `$/token`:
- **Tier 0 (Zero-LLVM Native Fast Path) & Zero-`nvcc` Upstream Clang `.cu` / Tile Frontend**: Pure-Rust divergence analysis + linear-scan register allocation + direct AMDGPU binary ISA emission (`GFX9/10/11/12`) in `~54–220 µs` cold (`100x–468x` faster than LLVM), paired with `amda cc` / `scripts/amda-nvcc` (Clang 18–22 compatible, CUDA `13.5` / PTX `8.5–9.x` ABI) compiling C++17/20 `.cu` `<<<grid, block>>>` kernels directly to AMDGPU ELF64 HSACOs (`--mode=amdgpu`, **100% PTX-free**) or multi-SKU hybrid fatbins (`--mode=hybrid`) with **zero `nvcc`** and **zero proprietary NVIDIA headers**.
- **Native INT8-MFMA / WMMA `MMQ`, Wavefront Graph Scheduling, & Whole-Layer Fusion (`M7`), Multi-SKU AOT (`8.69 MiB` Core)**: Ships an **`8.69 MiB` Layer 1 Core Runtime** (`amda-core-linux-x86_64.tar.gz`, embedding `36` pre-compiled multi-SKU LZ4 AOT HSACO modules = `3,526.7 KiB` across `gfx942,gfx1100,gfx1103,gfx1151,gfx1200,gfx1201` + `libcuda.so.1`, `libcudart.so.12`/`13`, `libcublas.so.12`/`13`, `libcublasLt.so.12`/`13`, `libnccl.so.2`, `libnvidia-ml.so.1`, **zero `/opt/rocm`**, **zero `llc`**). Delivers 20 native zero-spill `MMQ` kernels (`v_mfma_i32_16x16x32_i8` / `v_wmma_i32_16x16x16_iu8` + branchless vector loads + Split-K + 27-layer `GluT64x64` & 56 elided `quantize_mmq_q8_1`), native `amda_ggml_fattn_mfma_f16` (`D=64/128`), subgroup-repacked `mma.sync`, Hazard-Verified Wavefront List Scheduler + AQL barrier elision, 8 MiB compute-blit `copy_htod_on_stream`, whole-layer decode fusion (`qkv3`, `fattn_combine_q8_1`, `mmvq_glu_q8_1_q4_0`, `rope_qk_set_rows_v`), Wave64 `2×32 → 64` warp-packing (**`1.22×` faster**), `amdaGemvQ4_0F32` (**`1,220.5 GB/s`**), `USERPTR` (**`70.72 GB/s`**), `223.6 TFLOP/s` FP16 GEMM, `100.1 TFLOP/s` FA2, multi-GPU xGMI P2P & `amda-nccl`, and 100 MHz KFD profiler + `amda doctor`. On live **AMD Instinct MI325X (`gfx942`)** `/dev/kfd`, unmodified upstream `llama.cpp` CUDA binaries (`build-cuda61`) beat **Stock ROCm 10.2 (`build-hip`)** across both prefill and decode (**`6,498.76 tok/s` `pp128`** [**+13.3%** vs. `5,737.92`], **`13,958.73 tok/s` `pp512`** [**+14.7%** vs. `12,168.72`], **`373.28 tok/s` `tg128`** [**+13.0%** vs. `330.20`] on `Qwen2.5-7B Q4_0`, and **`979.59 tok/s` `tg128`** [**+39.5%** vs. `702.19`] on `Qwen2.5-0.5B Q4_0`) with zero `/opt/rocm` userspace dependencies.

## Documentation

- [docs/ROADMAP.md](docs/ROADMAP.md) — Focused TCO, zero-ROCm execution, & full-spectrum ROCm 10.2 / CUDA 13.5 performance supremacy roadmap (Milestones M0–M9, non-goals, and quantitative exit gates).
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — 5-layer stack architecture, Tiered JIT, Cross-Kernel Fusion, and crate graph.
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md) — Reproducible Tier 0 vs Tier 1 JIT, AQL Graph, Fusion, cuBLAS, and GGML Q4_0 benchmark methodology and numbers.
- [docs/COMPARISON.md](docs/COMPARISON.md) — Competitive analysis vs. ROCm/HIP, ZLUDA, SCALE, and BarraCUDA/Booth.
- [docs/OPEN_CORE.md](docs/OPEN_CORE.md) — Apache-2.0 Open-Core vs. Commercial Enterprise product boundary, clean-room EULA posture, and OEM packaging architecture.
- [docs/HARDWARE_TESTING.md](docs/HARDWARE_TESTING.md) — AMD GPU buying/rental guide and local LLM capability matrix.

## Workspace Layout

- [`crates/amda-elf`](crates/amda-elf) — AMDGPU HSACO ELF64 parser/builder, 64-byte `AmdhsaKernelDescriptor` (`.rodata`), and MessagePack `PT_NOTE` (`amdhsa.kernels`) codec.
- [`crates/amda-compiler`](crates/amda-compiler) — Fatbin unpacker (uncompressed & pure-Rust LZ4, RFC 1951/1950/1952 DEFLATE/Zlib/Gzip, and RFC 8878 Zstd), PTX lexer/parser (`sm_61`–`sm_90`, PTX `8.5`–`9.x`, `bf16`, `f16x2`, `.v2`/`.v4`, `.func` inlining, `.local`/`.const`/`.shared`, aggregate `byref` params, warp `shfl.sync`/`vote.sync`, subgroup-repacked `mma.sync`, `dp4a`, `prmt`, 32/64-bit `bfe`/`bfi`, `atom`), native INT8-MFMA / WMMA `MMQ` ([mmq.rs](crates/amda-compiler/src/mmq.rs)), AMDA IR lowering & cross-kernel IR fusion pass (`fusion.rs`), Tier 0 native AMDGPU ISA backend + binary verifier, Tier 1 LLVM IR emitter, and fast-hydrating SHA-256 HSACO artifact cache.
- [`crates/amda-hal`](crates/amda-hal) — `DeviceBackend` trait (with hardware/backend `signal_timestamps_ns` and non-blocking `submit_dma_copy`), 64-byte HSA AQL packet codecs & lock-free ring buffer, hardware `KFD_IOC_QUEUE_TYPE_SDMA` packet encoder & staging DMA rings, full Linux `/dev/kfd` + DRM render node backend (hardware scratch backing `AMDKFD_IOC_SET_SCRATCH_BACKING_VA`, multi-GPU coherent signals, and interrupt-driven `AMDKFD_IOC_WAIT_EVENTS`), and the Virtual AMD GPU (`MockBackend`) supporting Wave32 & Wave64 targets.
- [`crates/amda-runtime`](crates/amda-runtime) — Slab VRAM allocator, VMM reservation & mapping registry, async memory pools & static graph activation lifetime aliasing, Hazard-Verified Wavefront List Scheduler + AQL barrier elision, 8 MiB `copy_htod_on_stream` compute-blit HtoD staging, on-demand single-kernel JIT for multi-template PTX fatbins, streams, stream capture & graph exec updates, module symbol globals, live Tier 0 -> Tier 1 code-object hot-swap, `AMDA_TRACE=1` structured tracer, automatic graph-level fusion, and Dual-Backend Differential Oracle (`diff.rs`).
- [`crates/amda-cuda`](crates/amda-cuda) — Drop-in CUDA 12/13.5 Driver (`cu*`, `cuGetProcAddress_v2`, VMM `cuMemAddressReserve`/`cuMemMap`) and Runtime (`cuda*`, GNU `.symver` `@@libcudart.so.12`/`@@libcudart.so.13`, `1032`-byte LP64 `cudaDeviceProp`, `__cudaRegisterFatBinary` / `__cudaRegisterVar`, stream capture, `cudaGraphInstantiate` / `cudaGraphGetNodes` / `cudaGraphExecUpdate`, `cudaMallocAsync`/`cudaFreeAsync`, `cudaMemcpy2D`, symbol globals, pinned host memory, events, occupancy) `cdylib` + `rlib` with [amda_cuda.h](crates/amda-cuda/include/amda_cuda.h).
- [`crates/amda-cublas`](crates/amda-cublas) — Drop-in cuBLAS & cuBLASLt C ABI (`@@libcublas.so.12`/`@@libcublas.so.13` / `@@libcublasLt.so.12`/`@@libcublasLt.so.13`, `cublasCreate_v2`, `cublasSgemm_v2`, `cublasHgemm`, `cublasGemmEx`, strided & pointer-array batched GEMMs, `cublasStrsmBatched`, `cublasLtMatmul`, `amdaFlashAttentionF16`, and `amdaGemvQ4_0F32`) backed by CDNA MFMA / RDNA WMMA / Wave64 GEMV / native Wave64 `Q4_0` GEMV / FlashAttention-2 & portable GPU PTX kernels + [amda_cublas.h](crates/amda-cublas/include/amda_cublas.h).
- [`crates/amda-nccl`](crates/amda-nccl) — Drop-in NCCL 2.x C ABI (`@@libnccl.so.2`, `ncclCommInitRank`, `ncclCommInitAll`, `ncclGroupStart`/`End`, `ncclAllReduce`, `ncclBroadcast`, `ncclReduce`, `ncclAllGather`, `ncclReduceScatter`, `ncclSend`/`Recv`) backed by real GPU reduction/scaling kernels & multi-GPU xGMI/PCIe P2P (`cudaMemcpyPeer`) + [amda_nccl.h](crates/amda-nccl/include/amda_nccl.h).
- [`crates/amda-nvml`](crates/amda-nvml) — Drop-in NVML telemetry C ABI (`nvmlInit_v2`, `nvmlDeviceGetName`, `nvmlDeviceGetMemoryInfo`, `nvmlDeviceGetUUID`, `nvmlDeviceGetTemperature`, `nvmlDeviceGetUtilizationRates`, `nvmlDeviceGetPciInfo_v2` / `nvmlDeviceGetPciInfo_v3`) matching KFD `drm_render_minor` topology and real sysfs `PCI_SLOT_NAME` BDFs + [amda_nvml.h](crates/amda-nvml/include/amda_nvml.h).
- [`crates/amda-cli`](crates/amda-cli) — CLI utility (`info`, `doctor`, `cc`, `profile`, `compile`, `bundle`, `demo`, `diff`, `bench`).
- [`scripts/package_release.sh`](scripts/package_release.sh), [`scripts/install_dropin_shims.sh`](scripts/install_dropin_shims.sh), & [`scripts/amda-nvcc`](scripts/amda-nvcc) — Builds the two-layer release distribution (`dist/amda-core-<os>-<arch>.tar.gz` `<20 MiB` Core Runtime + optional `dist/amda-llvm-sidecar-<os>-<arch>.tar.gz` LLVM/Clang Sidecar), drop-in `libcuda.so.1`, `libcudart.so.12`/`.13`, `libcublas.so.12`/`.13`, `libcublasLt.so.12`/`.13`, `libnccl.so.2`, `libnvidia-ml.so.1` shims, and `CMAKE_CUDA_COMPILER=amda-nvcc` wrapper.
- [`examples/c_vector_add.c`](examples/c_vector_add.c), [`examples/c_nvcc_abi.c`](examples/c_nvcc_abi.c), [`examples/c_llama_mvp.c`](examples/c_llama_mvp.c), [`examples/c_m3a_bench.c`](examples/c_m3a_bench.c), [`examples/c_m3b_bench.c`](examples/c_m3b_bench.c), [`examples/c_m4_unified_bench.c`](examples/c_m4_unified_bench.c), [`examples/c_m5_clang_kernel.cu`](examples/c_m5_clang_kernel.cu), [`examples/c_m5_nccl_bench.c`](examples/c_m5_nccl_bench.c) — Standalone C & CUDA C++17 `.cu` examples verifying zero-`nvcc` Clang `<<<grid, block>>>` kernels, multi-GPU `libnccl.so.2` collectives, xGMI P2P, and quantized `Q4_0` GEMV.

## Quickstart

Run the full workspace test suite, Clippy lints, and Linux cross-compile check (zero external crates, zero warnings):

```bash
RUSTFLAGS="-D warnings" cargo test --workspace
RUSTFLAGS="-D warnings" cargo check --workspace --target x86_64-unknown-linux-gnu
cargo clippy --workspace --all-targets -- -D warnings
```

Explore CLI commands (with optional `AMDA_TRACE=1` or `AMDA_MOCK_ARCH=gfx942`):

```bash
cargo run -p amda-cli -- doctor
cargo run -p amda-cli -- cc examples/c_m5_clang_kernel.cu -o /tmp/c_m5_clang_kernel && /tmp/c_m5_clang_kernel
AMDA_MOCK_DEVICES=8 AMDA_MOCK_ARCH=gfx942 cargo run -p amda-cli -- doctor
cargo run -p amda-cli -- profile --json /tmp/amda_trace.json -- /tmp/c_m5_clang_kernel
cargo run -p amda-cli -- diff --lhs gfx1100 --rhs gfx942
cargo run --release -p amda-cli -- bench --iters 50 --target gfx1100
```

Build drop-in C shared libraries and run the Mini-LLM C99 example (`cudaMallocHost` + `cublasSgemm_v2` + nvcc PTX `row_softmax` + `nvml`):

```bash
cargo build -p amda-cuda -p amda-cublas -p amda-nvml
./scripts/install_dropin_shims.sh target/debug dist/lib
clang -std=c99 -Wall -Wextra -Werror \
  -Icrates/amda-cuda/include -Icrates/amda-cublas/include -Icrates/amda-nvml/include \
  examples/c_llama_mvp.c -Ldist/lib -lamda_cuda -lamda_cublas -lamda_nvml -lm \
  -Wl,-rpath,$(pwd)/dist/lib -o /tmp/amda_c_llama_mvp && /tmp/amda_c_llama_mvp
```

## License & Contributing

AMDA's open-core crates are licensed under the [Apache License, Version 2.0](LICENSE) (see also [NOTICE](NOTICE)). Please review [CONTRIBUTING.md](CONTRIBUTING.md) for our clean-room policy, contributor certification / CLA notice, and pre-PR verification checks.

### Trademarks & Non-Affiliation

AMDA is an independent open-source project and is not affiliated with, sponsored by, or endorsed by NVIDIA Corporation or Advanced Micro Devices, Inc. `CUDA`, `cuBLAS`, `NVML`, and `nvcc` are trademarks or registered trademarks of NVIDIA Corporation; `AMD`, `Radeon`, `Instinct`, and `ROCm` are trademarks or registered trademarks of Advanced Micro Devices, Inc. All product names and trademarks remain the property of their respective owners and are used solely to describe runtime compatibility and hardware targets.
