# AMDA roadmap and milestones

AMDA's engineering goal is concrete: beat NVIDIA CUDA 13.5 on tokens per dollar for memory-capacity and bandwidth-bound AI inference, and beat Stock AMD ROCm 10.2 on same-GPU decode `tokens/sec`, cold-start overhead, dispatch latency, and SKU coverage through a `std`-only Rust `/dev/kfd` + HSA AQL runtime.

## 1. Where we focus (and what we skip)

A small team isn't going to out-ship NVIDIA across every closed library (`cuDNN`, `cuFFT`, `cuSPARSE`, `TensorRT-LLM`, arbitrary SASS `cubin` wheels, or multi-node InfiniBand training). We don't try. AMDA concentrates on the two places where AMD hardware already has an economic advantage over CUDA 13.5 and where Stock ROCm 10.2 leaves latency and container startup time on the table:

1. Memory capacity and bandwidth per dollar vs. CUDA 13.5:
   - A single 192 GB MI300X (`gfx942`, 5.3 TB/s HBM3, ~$1.99–$2.59/hr) fits 70B BF16, 70B high-batch or long-context FP8, and 100B–235B quantized MoE models on one GPU instead of splitting across two to four 80 GB H100s and paying tensor-parallel sync tax. Along the same lines, `8× MI300X` (1.536 TB HBM3) fits 405B–671B FP8 models on a single node.
   - High-VRAM consumer and workstation RDNA cards (`RX 7900 XTX`, `RX 9060/9070 XT`) and unified-memory APUs (`Radeon 780M`, 128 GB Strix Halo) can hold large local models where stock ROCm restricts SKUs or requires overrides.
2. Same-GPU decode speed and cold-start footprint vs. Stock ROCm 10.2:
   - Direct `/dev/kfd` submission and pre-baked 64-byte AQL graph dispatch (`<2–5 µs` host launch overhead) cut out the `HIP -> CLR -> ROCr` launch tax across the 300 to 600 kernels fired per decoded token.
   - Cross-boundary GEMV, epilogue, RMSNorm, RoPE, and SwiGLU fusion ([fusion.rs](../crates/amda-compiler/src/fusion.rs)) plus runtime JIT specialization cover quantized (`Q4`/`Q8`/`FP8`), MoE small-`M` (`M = 1..16`), and odd tensor shapes that miss static `Tensile` tuning tables.
   - A `<20 MB` pure-Rust drop-in bundle (`dist/lib` shims, no `/opt/rocm` userspace dependency, no GPU allowlists) avoids pulling 10 to 25 GB ROCm container images during autoscaling bursts. (On large-batch dense BF16/FP8 prefill `M >= 1024`, AMD's hand-scheduled `AITER` and `hipBLASLt` assembly is tough to beat; reaching 80–90% of peak prefill FLOPs there is fine when we win on small-batch decode, collectives, and cold start.)

### What we explicitly skip for v1.0
- Full `cuDNN`, `cuFFT`, or `cuSPARSE` clones before single-node LLM inference is solid.
- Raw NVIDIA SASS (`cubin`) binary translation. We intercept high-level math ABIs, compile PTX, and build `.cu` or Tile IR directly.
- Multi-node InfiniBand or RoCE RDMA training parity before single-node inference (`M1`–`M10`) proves its hardware and cost numbers.

## 2. Milestone overview

```text
M0 (Done) ──► M1 (Done: Live MI325X) ──► M2 (Done: Live llama.cpp 7B GGUF + SDMA) ──► M3a (Done: MFMA + FP8 + sm_80 + ROCm Baseline)
                                                                                             │
M5 (Done: Zero-nvcc Clang .cu + 1.22 TB/s Wave64 Q4 + xGMI NCCL) ◄── M4 (Done: All-SKU AOT + USERPTR) ◄── M3b (Done: 197 TF MFMA + 3.1 TB/s GEMV + FA2 + Graph Fusion)
 │
 ▼  Phase II: Beat Stock ROCm 10.2 & CUDA 13.5 (TCO / Performance Regime)
M6 (Done: 967/365 tok/s decode) ──► M7 (Done: +13%–39% vs ROCm 10.2) ──► M8–M8.8 (Done: 834 TF BF16 / 1,489 TF FP8 / 1,007 tok/s 0.5B) ──► M9 + Post-M9 (Done: 8× MI300X 18.97 µs AR / 10.13 PF/s / MoE & Hybrid / APT)
                                                                                                                                                 │
                                                             ┌───────────────────────────────────────────────────────────────────────────────────┴──────────────────┐
                                                             ▼                                                                                                      ▼
                                             M9.5 (Community-Driven: Live RDNA2/3/3.5/4 HW PRs #3/#4/#13/#14)                             M10 (1× Done: PyTorch 2.16 + Triton 3.9 + vLLM V1; 8× Pending)
```

## 3. Completed milestones (`M0`–`M5`)

### M0: Foundation and Stage 0 toolchain validation (complete)
M0 stood up the zero-dependency Rust workspace, Tier 0/1 compiler, clean-room CUDA/cuBLAS/NVML ABI shims, and LLVM 22 static verification.

- Built the `std`-only 8-crate workspace ([Cargo.toml](../Cargo.toml), [Cargo.lock](../Cargo.lock)): `amda-elf`, `amda-compiler`, `amda-hal`, `amda-runtime`, `amda-cuda`, `amda-cublas`, `amda-nvml`, and `amda-cli`.
- Implemented the Tier 0 native AMDGPU ISA backend (`GFX9/10/11/12`, `s[0:1]` dispatch and `s[2:3]` kernarg ABI, CDNA2/3 VGPR granularity 8 + `rsrc3`) and Tier 1 SSA LLVM IR verified through `opt -O2`, `llc`, `ld.lld`, and `llvm-objdump`.
- Added cross-kernel elementwise IR fusion ([fusion.rs](../crates/amda-compiler/src/fusion.rs)) in `ExecutionGraph`, pure-Rust LZ4 fatbin unpacking and `nvcc` registration ([fatbin.rs](../crates/amda-compiler/src/fatbin.rs)), drop-in shim installer ([install_dropin_shims.sh](../scripts/install_dropin_shims.sh)), and Apache-2.0 licensing ([LICENSE](../LICENSE), [CONTRIBUTING.md](../CONTRIBUTING.md)).
- Verified the workspace test suite under both `MockBackend` and LLVM 22 Stage 0 (`RUSTFLAGS="-D warnings"`), `x86_64-unknown-linux-gnu` cross-check, and `clippy --all-targets -- -D warnings`.

### M1: Stage 1 physical silicon bringup on live MI325X `gfx942` (complete)
M1 proved end-to-end execution on physical AMD Instinct CDNA3 (`gfx942`) silicon through AMDA's userspace `/dev/kfd` and AQL stack so software emulation was no longer our only ground truth.

- Verified on live AMD Instinct MI325X (`gfx942`, 256 GiB HBM3E, 304 CUs, 8 XCCs): multi-XCC CWSR and control-stack sizing (`compute_kfd_queue_sizes_from_props` matching `kfd_queue.c`), separate `nodes/<N>/gpu_id` and `mem_banks` 256 GiB HBM3E discovery, `KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE` (`PTE.X = 1`) on AQL rings for CDNA3 `CPF`/`UTCL2` packet fetch, process-singleton `SharedKfdBackend`, and sysfs-decoupled NVML (`discover_kfd_topology_devices`).
- Ran [mi300x_stage1.sh](../scripts/mi300x_stage1.sh) (`c_vector_add` Tier 1 and Tier 0, `c_nvcc_abi`, `c_llama_mvp` with `gemm_max_err = 0.00e+00` and `softmax_max_err = 1.49e-08`, and `amda demo` CUDA Graph replay + hot promotion) plus all 26 `AMDA_BACKEND=kfd` Rust integration tests with zero `amdgpu` VM page faults in `dmesg`.
- Logged live `/dev/kfd` MI325X baselines in [BENCHMARKS.md](BENCHMARKS.md): `54–134 µs` cold Tier 0 JIT (`251×–468×` faster than Tier 1), `4.77 µs` pre-baked AQL graph launch (`124×` faster than eager), and `1.97×` fused elementwise GPU speedup.

### M2: Binary drop-in parity and hardware SDMA engine for `llama.cpp` (complete)
M2 got unmodified `llama.cpp` (built with `-DCMAKE_CUDA_ARCHITECTURES="61-virtual" -DGGML_CUDA_FORCE_CUBLAS=ON`) running on MI300X/MI325X via `LD_LIBRARY_PATH=dist/lib` and hardware DMA copies, deferring `sm_80` Tensor-Core lowering and multi-XCC compute `DtoD` to M3a.

- Sprint A (CUDA 12 ABI and `llama.cpp` surface): Matched [CudaDeviceProp](../crates/amda-cuda/src/types.rs) and [amda_cuda.h](../crates/amda-cuda/include/amda_cuda.h) to the exact 1032-byte LP64 CUDA 12 struct layout. Added stream capture and graph updates (`cudaStreamBeginCapture`/`EndCapture`/`IsCapturing`, 3-arg `cudaGraphInstantiate`, `cudaGraphExecUpdate`), multi-TU `__cudaRegisterFatBinary` and `__cudaRegisterVar`, `cudaMemcpy2D`/`2DAsync`, async pools (`cudaMallocAsync`/`cudaFreeAsync`), `cudaFuncSetAttribute`/`GetAttributes`, symbol globals, Driver VMM (`cuMemAddressReserve`/`cuMemMap`), batched GEMMs (`cublasSgemmBatched`, `cublasHgemmBatched`, `cublasGemmBatchedEx`, `cublasStrsmBatched`), and `cublasLtMatmul`.
- Sprint B (Hardware SDMA, aliasing, and 152/152 `ggml-cuda` fatbins on MI325X): Implemented `KFD_IOC_QUEUE_TYPE_SDMA` user-mode DMA rings (`COPY_LINEAR`, `POLL_REGMEM`, `FENCE`, `TRAP`, `4 MiB` pinned GTT staging, zero-CPU-bounce `DtoD`) and KFD queue scratch backing (`AMDKFD_IOC_SET_SCRATCH_BACKING_VA`, `compute_tmpring_size`, `SQ_BUF_RSRC`) in [kfd.rs](../crates/amda-hal/src/kfd.rs) and [sdma.rs](../crates/amda-hal/src/sdma.rs). Added stream-captured `cudaMallocAsync`/`cudaFreeAsync` interval aliasing and lazy per-kernel PTX compilation ([graph.rs](../crates/amda-runtime/src/graph.rs), [memory.rs](../crates/amda-runtime/src/memory.rs), [module.rs](../crates/amda-runtime/src/module.rs)), plus pure-Rust DEFLATE/Zlib/Gzip and Zstd fatbin decompression ([deflate.rs](../crates/amda-compiler/src/deflate.rs), [zstd_dec.rs](../crates/amda-compiler/src/zstd_dec.rs)) covering all 152 `libggml-cuda.so` fatbins with GNU `.symver` exports.
- Live MI325X results ([BENCHMARKS.md](BENCHMARKS.md)): Unmodified `llama.cpp` ran `Qwen2.5-0.5B-Instruct Q4_0` at `1,186.8 tok/s` `pp128` and `186.6 tok/s` CUDA-graph decode (`3.02×` faster than non-graph), and `Qwen2.5-7B-Instruct Q4_0` at `88.5 tok/s` `pp128` and `110.8 tok/s` decode (`2.25×` faster than 20-core AVX-512 CPU), with 100% greedy token parity and zero `dmesg` faults. SDMA reached `21.95 GB/s` H2D, `15.55 GB/s` D2H, and `57.60 GB/s` single-queue D2D.

### M3a: Matrix-core GEMM, FP8 `cublasLt`, `sm_80` legalization, and ROCm 7.2 baseline (complete)
M3a added CDNA `MFMA` FP16/BF16/FP8 GEMMs, fused `cublasLt` epilogues, async eager dispatch, multi-XCD compute `DtoD`, `sm_80` PTX legalization, hardware `dp4a`, 3+ stage graph fusion, and our first same-GPU baseline against stock ROCm 7.2.

- Sprint A (MI325X): Shipped 64×64 CDNA MFMA Tile GEMM (`v_mfma_f32_16x16x16f16` / `bf16_1k` in [tile.rs](../crates/amda-compiler/src/tile.rs)), portable LDS-tiled SIMT GEMM and warp-per-row GEMV ([fast_kernels.rs](../crates/amda-cublas/src/fast_kernels.rs), `6–10×` faster on decode calls), non-blocking `Context::launch_kernel` backed by an 8-segment 4 MiB VRAM `KernargRing` (`15.98 µs` eager launch in [launch.rs](../crates/amda-runtime/src/launch.rs)), and vectorized compute `DtoD` (`1.68–1.79 TB/s` copy, `29–31×` single-queue SDMA).
- Sprint B (MI300X vs. Stock ROCm 7.2, [gfx942-20261206-a943fcd.md](hardware_reports/gfx942-20261206-a943fcd.md)): Upgraded MFMA tiles to double-buffered `[2][64][36]` LDS slabs (`+22%` to `+44%` on rectangular prefill shapes, `35.72 TFLOP/s` at `4096³`) and added 6 FP8 `cublasLt` kernels (`CUDA_R_8F_E4M3`/`E5M2` with scales and fused `BIAS`/`RELU`/`GELU` epilogues at `31.38–36.18 TFLOP/s`, `max_rel_err = 0.00e+00`). Legalized `sm_80` `cp.async`, `ldmatrix`, and `mma.sync` ([legalize_sm80.rs](../crates/amda-compiler/src/ptx/legalize_sm80.rs)), lowered `dp4a` to `@llvm.amdgcn.{sdot4,udot4,sudot4}`, and added 8-stage greedy elementwise chain fusion in `ExecutionGraph`.
- MI300X baseline (`llama.cpp 527b671`): `Qwen2.5-7B Q4_0` reached `986.6 tok/s` `pp128` (`11.15×` over M2; `49.6%` of stock ROCm `FORCE_CUBLAS`), `1,786.6 tok/s` `pp512`, and `146.2 tok/s` `tg128` (`50.1%` of ROCm `291.7 tok/s`). Two bottlenecks stood out for M3b/M5: 32-lane PTX `mul_mat_vec_q` warps left half of each 64-lane CDNA3 wavefront idle, and default `GGML_HIP` used native `MMQ` plus multi-wave `hipBLASLt` tiles.

### M3b: `128×128` MFMA, Wave64 GEMV, GQA FlashAttention-2, and batched AQL graphs (complete)
M3b focused on beating stock ROCm `hipBLAS` on `pp128` prefill, saturating MI300X HBM3 on native Wave64 GEMV, and adding tiled GQA FlashAttention-2, single-doorbell batched AQL graphs, and GEMM+epilogue graph fusion.

- Landed 4-wave `128×128×32` and vectorized `64×64×32` MFMA GEMM/FP8 `cublasLt` tiles ([tile.rs](../crates/amda-compiler/src/tile.rs)) with `global_load_dwordx4`/`dwordx2` bursts and zero spilling (`196.92 TFLOP/s` FP16 at `4096³`, `5.51×` over M3a; `87.09 TFLOP/s` FP8+`GELU_BIAS`).
- Added native CDNA Wave64 `amda_tile_gemv_tn_{f16,bf16}` (`3,116.5 GB/s` sustained HBM3 at `n=1`, `4.4×–6.9×` over M3a) plus hardware `v_perm_b32`, `v_bfe`, DPP, and `ds_swizzle_b32` intrinsics ([ir.rs](../crates/amda-compiler/src/ir.rs)).
- Shipped `amdaFlashAttentionF16` ([attention.rs](../crates/amda-compiler/src/attention.rs)) with MFMA prefill (`90.98 TFLOP/s` at `sq=2048`, `max_err = 4.69e-7`) and 16-way split-KV Wave64 decode (`0.064 ms` at `sq=1, skv=2048`).
- Expanded AQL rings to `4096` packets with single-doorbell `submit_aql_packets` (`2.69 µs/node`), in-graph GPU `DtoD`/`Memset`, and automatic `cublasHgemm`/`GemmEx` + PTX `Bias`/`ReLU` fusion (`120.61 TFLOP/s`).
- Live MI300X vs. Stock ROCm 7.2 (`llama.cpp 845648f`, [gfx942-20261206-77ef3e2.md](hardware_reports/gfx942-20261206-77ef3e2.md)): Beat `hipBLAS` on `pp128` prefill (`2,392.2 tok/s` = `120.2%` of ROCm on `Qwen2.5-7B Q4_0`; `7,426.8 tok/s` = `102.5%` on `0.5B`). `Q4_0` PTX decode stayed at `147.7 tok/s` (`50.6%` of ROCm) because `ggml-cuda` hardcoded 32-thread warps, setting up M5's warp-packing and native Wave64 `Q4_0` kernels.

### M4: Multi-SKU distribution (`RDNA3/4` and 128 GB Strix Halo) and `USERPTR` zero-copy (complete)
M4 packaged a compact two-layer runtime covering datacenter CDNA, consumer RDNA3/4, and unified-memory APUs without ROCm's multi-gigabyte images or SKU allowlists.

- Added ELF64 `EF_AMDGPU_MACH`, KFD `decode_gfx_target_version`, and Tier 0 ISA support ([elf64.rs](../crates/amda-elf/src/elf64.rs), [kfd.rs](../crates/amda-hal/src/kfd.rs), [amdgpu_isa.rs](../crates/amda-compiler/src/backend/amdgpu_isa.rs)) across CDNA1–4 (`gfx908`, `gfx90a`, `gfx942`, `gfx950`), RDNA2 (`gfx1030`), RDNA3 dGPUs (`gfx1100`–`1102`), RDNA3/3.5 APUs (`gfx1103`, `gfx1150`, and `gfx1151` 128 GB Strix Halo GTT discovery), and RDNA4 (`gfx1200`, `gfx1201` 96-bit `VFLAT`).
- Extended all 18 `amda_tile*` GEMM/FP8/GEMV kernels and both FlashAttention-2 kernels to emit Wave32 `v_wmma_f32_16x16x16_{f16,bf16}` on GFX11/11.5/12 and MFMA on `gfx950` with zero scratch spilling (`private_segment_fixed_size = 0`).
- Wired `KFD_IOC_ALLOC_MEM_FLAGS_USERPTR` 1:1 SVM mappings into `cudaHostAlloc`, `cudaHostRegister`, and `cudaMallocManaged` (`70.72 GB/s`, `6.02×` faster than staged copies on MI300X).
- Built the two-layer release ([aot.rs](../crates/amda-compiler/src/aot.rs), [package_release.sh](../scripts/package_release.sh)): Layer 1 `amda-core-linux-x86_64.tar.gz` at `5.79 MiB` (`24` embedded LZ4 HSACOs = `288` kernels across 6 SKUs, zero `/opt/rocm`, zero `llc`) plus an optional `97.69 MiB` Layer 2 LLVM sidecar discovered via `/proc/self/maps`.
- Verified on live MI300X (`AMDA_DISABLE_EXTERNAL_LLVM=1`, [gfx942-20261207-m4.md](hardware_reports/gfx942-20261207-m4.md)): `223.59 TFLOP/s` Core AOT `4096³` `Hgemm`, `100.08 TFLOP/s` FA2, and upstream `llama.cpp` (`56354d9`) at `2,614.5 tok/s` `pp128` (`131.3%` of ROCm `hipBLAS`) on `Qwen2.5-7B Q4_0` with zero `dmesg` faults.

### M5: Upstream Clang `.cu` frontend, Wave64 warp-packing, xGMI `amda-nccl`, and open-core boundary (complete)
M5 added `.cu` compilation without `nvcc`, reclaimed Wave64 lane occupancy on quantized decode, brought up multi-GPU intra-node xGMI collectives and 100 MHz KFD hardware profiling, and wrote down the open-core licensing boundary.

- Upstream Clang `.cu` and Tile IR frontend ([clang.rs](../crates/amda-compiler/src/clang.rs), [amda_cuda_device.h](../crates/amda-cuda/include/amda_cuda_device.h), [amda-nvcc](../scripts/amda-nvcc)): Compiles C++17/20 `.cu` sources via upstream `clang++` (`-nocudainc -nocudalib` / `-nogpuinc -nogpulib`) with zero `nvcc`, zero NVIDIA headers, and exact 32-byte kernarg parity (`__builtin_amdgcn_dispatch_ptr()`), supporting PTX-free `--mode=amdgpu`, multi-SKU `--mode=hybrid` (`0x414D`), and `TileSpec` lowering.
- Wave64 `2×32 → 64` PTX warp-packing and native `Q4_0` GEMV ([ir.rs](../crates/amda-compiler/src/ir.rs), [q4_gemv.rs](../crates/amda-compiler/src/q4_gemv.rs)): Folds `[2G, Y, Z] × [32, 1, 1]` 1-warp PTX launches into `[G, Y, Z] × [64, 1, 1]` `@<name>__amda_wp64` kernels (`1.22×` faster on MI300X), alongside native Wave64 `amdaGemvQ4_0F32` (`7.76 µs`, `1,220.5 GB/s`, `3.17×` faster than unpacked PTX on `4096×4096`).
- Intra-node xGMI P2P and `crates/amda-nccl` ([kfd.rs](../crates/amda-hal/src/kfd.rs), [lib.rs](../crates/amda-nccl/src/lib.rs)): KFD `io_links` xGMI/PCIe topology discovery, `AMDKFD_IOC_MAP_MEMORY_TO_GPU` peer mappings, CUDA `*Peer*` APIs, and drop-in `libnccl.so.2` (`@@libnccl.so.2`) across all 10 NCCL data types and 5 reduction ops.
- Hardware profiler and packaging ([trace.rs](../crates/amda-runtime/src/trace.rs), [main.rs](../crates/amda-cli/src/main.rs), [OPEN_CORE.md](OPEN_CORE.md)): Enabled `AMD_QUEUE_PROPERTIES_ENABLE_PROFILING` (`122/122` hardware-timed dispatches in `amda profile --json`), added `amda doctor`, shipped all 4 cdylibs + CLI in `6.12 MiB`, and documented the Apache-2.0 open-core boundary.

## 4. Phase II: beating Stock ROCm 10.2 and CUDA 13.5 TCO (`M6`–`M10`)

Across `M6` through `M9` and Post-M9 (`770d2c3`, `5de8056`), AMDA moved ahead of Stock ROCm 10.2 on quantized GGUF decode (`1,007.30 tok/s` `+28%` on `0.5B`, `337.33 tok/s` `+12%` on `7B`, `99.95 tok/s` `+9%` on `Qwen3.8-27B` on MI300X; `+36%–50%` on MI325X), `pp512` and `0.5B pp128` prefill (`1.19×–1.36×`), `4096³` BF16 (`834.11 TFLOP/s`, `1.01×` MI325X), `1024³` FP16 (`248.18 TFLOP/s`, `1.02×` MI300X), `8× MI300X` small AllReduce (`18.97 µs`, `7.1×–9.5×`), fused TP decode (`32.64 µs`, `6.0×`), and runtime size (`12.25–13.86 MiB` tarball / `7.02–7.21 MiB` `.deb` vs. `10–25 GB`). M9.5 tracks community RDNA/APU verification off `main`, while M10 has verified unmodified `PyTorch 2.16 (cu130)`, `Triton 3.9.0`, and `vLLM 0.35.0` V1 serving on `1× MI300X` (with `8× MI300X` `TP=8` benchmarks pending `8×` cloud availability; see [M10_PLAN.md](M10_PLAN.md)).

### Drop-in binaries first, `amda-nvcc` second
1. Zero-recompile `LD_LIBRARY_PATH` drop-in comes first. Most users install prebuilt binaries, wheels, or containers (`llama.cpp`, `vLLM`, `PyTorch`); asking them to recompile from source throws away our biggest practical advantage over `hipcc`. Every `M6`–`M10` optimization therefore targets PTX-to-Wave64 lowering, ABI-verified symbol and PTX fingerprinting in `LoadedModule`, and cross-boundary `ExecutionGraph` fusion (which `HIP -> ROCr` cannot do across precompiled HSACO blobs), backed by dual CUDA 12 and 13.5 ABI exports.
2. Source builds with `CMAKE_CUDA_COMPILER=amda-nvcc` (Clang 18–22, zero `nvcc`) share the same Wave64 kernel library and `ExecutionGraph` fusion passes, and can also compile native `__AMDGCN_WAVEFRONT_SIZE__ == 64` code under `--mode=amdgpu`.

### M6: LLM token decode and whole-layer graph fusion (complete on live MI325X vs. Stock ROCm 10.2)
M6 targeted quantized GGUF decode (`>= 360 tok/s` on `Qwen2.5-7B Q4_0` vs. Stock ROCm 10.2's `330.99`; `>= 800 tok/s` on `0.5B Q4_0` vs. ROCm's `712.12`) running an unmodified `llama.cpp` CUDA binary.

- Added `sdot4`/`sudot4` Wave64 and Wave32 `amda_ggml_mmvq_*`, 2-way/3-way `qkv3`, `rms_norm_q8_1`, `fattn_combine_q8_1`, 512-thread single-pass FFN `amda_ggml_mmvq_glu_q8_1_q4_0`, and FP64 Cody-Waite `amda_ggml_rope_qk_set_rows_v` ([q4_gemv.rs](../crates/amda-compiler/src/q4_gemv.rs)) in a 6-SKU embedded bundle (`30` AOT HSACOs, `3,067.2 KiB` LZ4).
- Upgraded `ExecutionGraph` ([graph.rs](../crates/amda-runtime/src/graph.rs)) with byte-interval liveness tracking, `uint3` `k_set_rows` decoding, and `alt_q_scratch` de-aliasing so `mmvq_glu` and `rope_qk_set_rows_v` fuse across all 24 `0.5B` layers and all 28 `7B` layers.
- Added persistent `1 MiB` `USERPTR` compute-blit `copy_dtoh_on_stream` (avoiding `6.64 ms` MI325X SR-IOV SDMA stalls), 20 ms bounded active-spin in KFD waits, and Clang 18–22 `amda-nvcc` header compatibility.
- Live MI325X exit gates ([gfx942-20261213-m6.md](hardware_reports/gfx942-20261213-m6.md)): `967.21 tok/s` `tg128` on `0.5B Q4_0` (`+35.8%` vs. ROCm `712.12`, byte-for-byte CPU greedy parity) and `364.52 tok/s` `tg128` on `7B Q4_0` (`+10.1%` vs. ROCm `330.99`), packaged in `7.72 MiB` with zero `/opt/rocm` links and zero `dmesg` faults.

### M7: INT8-MFMA / WMMA `MMQ`, subgroup-repacked `mma.sync`, and CUDA 13.5 parity (complete on live MI325X)
In M6, decode beat ROCm 10.2 while quantized prefill still lagged `GGML_HIP`'s native INT8 `MMQ`. M7 closed that gap (`>= 1.12×` over Stock ROCm 10.2's `5,737.92 tok/s` `pp128` and `12,168.72 tok/s` `pp512` on `Qwen2.5-7B Q4_0`) and added PTX `8.5–9.x` plus CUDA 13.5 exports.

- Shipped 20 zero-spill, zero-`flat_load` INT8 `MMQ v5` kernels ([mmq.rs](../crates/amda-compiler/src/mmq.rs)) across CDNA3 (`v_mfma_i32_16x16x32_i8`) and RDNA3/4 (`v_wmma_i32_16x16x16_iu8`), including `amda_ggml_mmq_glu_t64x64_*` (`27/27` `7B` layers), `56/56` elided `quantize_mmq_q8_1`, Split-K, and `amda_ggml_fattn_mfma_f16`. Lowered `mma.sync.aligned.m16n8k16`/`m16n8k32` directly to hardware `MFMA`/`WMMA` ([legalize_sm80.rs](../crates/amda-compiler/src/ptx/legalize_sm80.rs)).
- Added the hazard-verified wavefront list scheduler with AQL barrier elision ([graph.rs](../crates/amda-runtime/src/graph.rs)), 8 MiB `USERPTR` compute-blit `copy_htod_on_stream`, and `libcudart.so.13`/`libcublas.so.13`/`libcublasLt.so.13` symbol versions inside an `8.69 MiB` Core Runtime (`36` HSACOs = `3,526.7 KiB` LZ4).
- Live MI325X vs. Stock ROCm 10.2 (`llama.cpp 1e98336`, [gfx942-20261214-m7.md](hardware_reports/gfx942-20261214-m7.md)): `Qwen2.5-7B Q4_0` reached `6,498.76 tok/s` `pp128` (`+13.3%`), `13,958.73 tok/s` `pp512` (`+14.7%`), `369.51 tok/s` `tg64` (`+11.3%`), and `373.28 tok/s` `tg128` (`+13.0%`); `0.5B Q4_0` hit `979.59 tok/s` `tg128` (`+39.5%`), with greedy CPU parity and zero `dmesg` faults.

### M8: 8-wave `tile256` FP16/BF16/FP8 GEMM, Stream-K, and `250+ TFLOP/s` FlashAttention-2 (complete on MI325X)
M8 pushed dense FP16/BF16/FP8 GEMM and GQA FlashAttention-2 past `600`, `1,050`, and `250 TFLOP/s` while moving `pp512` LLM prefill ahead of Stock ROCm 10.2.

- Added 8-wave ping-pong `amda_tile256_gemm_{f16,bf16}` (`644.14` and `637.72 TFLOP/s` at `4096³`), OCP FP8 `E4M3×E4M3` (`1,056.91 TFLOP/s`, `0.000000` subnormal error) and `E4M3×E5M2` (`1,047.12 TFLOP/s`), persistent Stream-K GEMM (`1.16×–2.72×` over data-parallel), and `amda_q4_0_tile256_mfma_gemm` ([tile_m8.rs](../crates/amda-compiler/src/tile_m8.rs)).
- Added `Br=64/128` GQA FlashAttention-2 (`251.87 TFLOP/s` F16, `238.38 TFLOP/s` BF16) and PagedAttention FP16/FP8 KV ([attention.rs](../crates/amda-compiler/src/attention.rs)), plus `KvWriteHint` concurrent `rope(K) || set_rows(V)`, `64K–1M` KFD slab pre-warming, and `ro_cache` graph instantiation fast paths in a `9.23 MiB` Core Runtime.
- Live MI325X exit gates ([gfx942-20261214-m8.md](hardware_reports/gfx942-20261214-m8.md)): `Qwen2.5-0.5B Q4_0` hit `52,352.42 tok/s` `pp512` (`1.12×` ROCm) and `985.96 tok/s` `tg128`; `7B Q4_0` hit `17,709.92 tok/s` `pp512` (`1.16×` ROCm) and `367.45 tok/s` `tg128`, with zero accuracy or `dmesg` failures.

### M8.5–M8.8: 6-shape `.s` CDNA3 GEMMs, structural GGML matcher, and KFD queue isolation (complete on MI325X and MI300X)
These point sprints closed the remaining dense `4096³` `hipBLASLt` gap, replaced fragile `llama.cpp` symbol matching with structural IR fingerprinting, and fixed transient `/dev/kfd` queue page faults under churn.

- Built the 6-shape (`24`-kernel) 8-wave `SIA3` `.s` GEMM engine ([cdna3_asm_gemm.rs](../crates/amda-compiler/src/cdna3_asm_gemm.rs)) covering `256×256` down to `64×64` tiles with XCD L2 remap, 4-op branchless OCP→FNUZ FP8 SWAR, and single-pass `sc0 sc1` Split-K epilogues.
- Added structural `ArgBindingMap` GGML IR fingerprinting ([ggml_fingerprint.rs](../crates/amda-compiler/src/ggml_fingerprint.rs)) so upstream `llama.cpp` template renames (`e1d0e16`) still match native Wave64 kernels.
- Isolated each queue's `amd_queue_t` `ptrs_alloc` in a dedicated `2 MiB` GPUVM L0 PDE with shared per-device KFD scratch and `Context::free_queues` pooling ([kfd.rs](../crates/amda-hal/src/kfd.rs)), passing `5/5` stress runs with `0` `dmesg` faults.
- Live results ([gfx942-20261215-m87.md](hardware_reports/gfx942-20261215-m87.md), [gfx942-20261215-m88.md](hardware_reports/gfx942-20261215-m88.md)): MI325X reached `834.11 TFLOP/s` `4096³` BF16 (`1.01×` ROCm), `817.95 TFLOP/s` FP16 (`0.99×`), `1,488.50 TFLOP/s` FP8 (`0.99×`), and `264.87 TFLOP/s` GQA FA2. DevCloud MI300X (`10.04 MiB` Core Runtime) hit `248.18 TFLOP/s` `1024³` FP16 (`1.02×`), `747.49`/`742.72`/`1,365.62 TFLOP/s` `4096³` (`0.98×`), `798.63 TFLOP/s` `4096×14336×4096`, `1,007.30 tok/s` `0.5B tg128` (`1.28×`), and `337.33 tok/s` `7B tg64` (`1.12×`).

### M9: Direct xGMI4 `amda-nccl`, fused TP collectives, and 8× MI300X OAM validation (complete on bare metal)
M9 brought AMDA onto an 8-GPU bare-metal MI300X OAM node to test direct xGMI4 collectives against `RCCL`, fuse tensor-parallel decode layers, and run full-node 8-GPU LLM workloads under burn-in stress.

- Shipped 21 zero-spill xGMI4 collectives ([nccl_xgmi.rs](../crates/amda-compiler/src/nccl_xgmi.rs), [lib.rs](../crates/amda-nccl/src/lib.rs)): One-Shot (`<= 2 MiB`), Two-Shot (`> 2 MiB`), `AllGather`, `ReduceScatter`, and fused `GEMV + AllReduce + ResidualAdd + RMSNorm` using 8-rank `global_load_dwordx4` burst peer loads, a 3-level reduction tree, coherent `AMDKFD_IOC_MAP_MEMORY_TO_GPU` mappings, and CWSR / SQC L1I VA-reuse fixes in `kfd.rs`.
- Added native `Q5_K` and `IQ4_XS` (`v_perm_b32`) MMVQ kernels, vectorized `<4 x i32>` K-quant scale loads, `amda_gemm_tiled_f32_splitk` (`26.7×` faster GDN F32 prefill matmul), `ncols <= 8192` VGPR-cached `rms_norm_q8_1`, sub-64-bit `MulWide` IR fix (`IQ3_S` parity), zero-alloc `Arc<KernelFunction>` + 512-byte stack kernarg packing, and `v14` `core_builtin.amda-aot` (`42` HSACOs = `5,507.9 KiB` LZ4).
- Bare-metal `8× MI300X OAM` results ([gfx942-20261216-m9-hotaisle.md](hardware_reports/gfx942-20261216-m9-hotaisle.md)): `18.97 µs` `4 KiB` and `26.11 µs` `256 KiB` `AllReduce` (`7.1×–9.5×` faster than RCCL), `32.48–32.64 µs` fused TP decode (`6.0×–6.2×` faster than RCCL HIP Graph), `275.95 GB/s` `128 MiB` `f32` busbw (`1.03×`), `10.133 PFLOP/s` 8-GPU FP8 GEMM, `724.60–729.51 tok/s` 8× DP NUMA-pinned `Qwen3.8-27B Q4_0` (`99.5%` ROCm, `BIT_EXACT_MATCH`), `770.93–785.82 tok/s` 8× DP `Qwen4-35B-A3B Q8_0`, 32K context (`pp32768`), 25-round (`28m46s`) 8-GPU burn-in soak (`0` failures, `dmesg` `188 -> 188`), `161/161` live KFD workspace tests, and `12.25 MiB` tarball / `7.02 MiB` `.deb`.

### Post-M9: MoE / K-quant / hybrid attention and APT packaging (complete on DevCloud MI300X and CI)
- Wave64 hybrid-attention, MoE, and K-quant kernels (`770d2c3`, [hybrid_ops.rs](../crates/amda-compiler/src/hybrid_ops.rs), [q4_gemv.rs](../crates/amda-compiler/src/q4_gemv.rs)): Added `amda_ggml_gdn_f32_d128`, `amda_ggml_bf16_gemv_w64`, `amda_ggml_topk_moe_w64`, coalesced `concat_non_cont`, `unary_gated_q8_1`, vectorized `dequant_{q4_k,q5_k,iq4_xs}` / `cvt`, multi-row `rms_norm_q8_1`, and `d=256` FlashAttention-2 (`42` HSACOs = `5,984.6 KiB` LZ4, `13.07 MiB` tarball). On DevCloud MI300X (`delta=0` `dmesg`), `Qwen3.8-27B Q4_0` hit `3,092.01 tok/s` `pp512` (`1.02×` ROCm 10.2) and `99.95 tok/s` `tg128` (`1.09×`), `UD-Q4_K_M` hit `2,861.49 tok/s` `pp512` (`1.00×`), and `Qwen4-35B-A3B Q8_0` ran fault-free at `0.81×–0.85×` (remaining MoE gap scheduled for M10c).
- Release, CI, and signed APT repository (`c317e67`, `5de8056`): Published CalVer release `261216.42`, enabled GitHub Actions CI (`Test (Linux)` and `Clippy`) with branch rulesets on `main`, and automated the signed GitHub Pages APT repository ([APT_REPOSITORY.md](APT_REPOSITORY.md)).

### M9.5: Consumer and workstation multi-SKU verification (community-driven)
Non-`gfx942` targets (`gfx1030` RDNA2, `gfx1102`/`gfx1103` RDNA3/APU, `gfx1151` Strix Halo, `gfx1200`/`gfx1201` RDNA4) are being verified and debugged on live `/dev/kfd` machines through community hardware reports. Draft PRs stay off `main` until confirmed passing on physical hardware:
- Issue `#1` / Draft PR `#3` (`fix/issue-1-gfx1151`): `llvm-objdump --mattr=+real-true16` retry and `110_501` (`gfx1151`) CWSR fallback.
- Issue `#2` / Draft PR `#4` (`fix/issue-2-gfx1102-gfx1103`): `50 ms` APU VM acquire settle, `MADV_DONTFORK`, `--mattr=+real-true16` retry, and FP8 tail `!llvm.loop !0`.
- Issues `#6` & `#11` / Draft PR `#13` (`fix/issue-6-gfx1201-scratch-decode`): Per-SE `COMPUTE_TMPRING_SIZE.WAVES` on GFX11/12, `120000`/`120001` target decode, and `isa_verify` fixes.
- Issue `#12` / Draft PR `#14` (`fix/issue-12-gfx1030-cuda13`): `gfx1030` Tier 0 ISA encoder, per-target disassembly round-trip test, and versioned 1008-byte CUDA 13 `CudaDeviceProp13`.
- Issue `#7`: Prebuilt CUDA 12.8/13.5 `llama.cpp` parity and 64 KiB LDS debug on `gfx1201`.

### M10: Unmodified PyTorch, Triton, and vLLM serving (`1× MI300X` verified; `8×` pending hardware)
M10 brings upstream CUDA `PyTorch`, `Triton`, and `vLLM` V1 wheels onto `/dev/kfd` with zero `/opt/rocm` dependencies inside a `< 25 MiB` runtime tarball (`< 15 MiB` `.deb`). Single-GPU (`1× MI300X`) M10a + M10b validation is complete ([gfx942-20261217-m10-1x.md](hardware_reports/gfx942-20261217-m10-1x.md)); `8× MI300X` `TP=8` serving checks (`M10c` / `M10d`) are code-complete and pending `8×` cloud hardware availability.

- M10a (`1× MI300X` **done**): `amda python-setup` (`overlaid=26, triton_ptxas=2`, auditing `535` fatbins / `477` PTX entries in `torch/lib/libtorch_cuda.so`), default `8.9` (`sm_89` Ada) capability profile + `AMDA_CUDA_ARCH=80|89|90`, `amda-nvml` `pynvml` parity (`191 GiB`, `42C`, `155.0W`), CUDA 13 `cublasLt` attribute alignment (`_scaled_mm` FP8), UVA pinned host `cuPointerGetAttribute` (`DEVICE_POINTER`), lazy VMM `expandable_segments`, cross-process DMA-BUF `cudaIpc*` bit-exact roundtrip, and `libnvrtc.so.13` (`4369B` compiled output).
- M10b (`1× MI300X` **done**): Unmodified `torch-2.16.0.dev20261102+cu130`, `triton-3.9.0+gitb7ddcf86`, `torchvision-0.30.0.dev20261103+cu130`, and `vllm-0.35.0` V1 (`TRITON_ATTN`) running end-to-end with `BAD_LDD=0`, `BAD_MAPS=0`, `DMESG_DELTA=0`, `amda doctor` `HEALTHY` (`AMDA_WATCHDOG_MS=30000`), `13.86 MiB` tarball / `7.21 MiB` `.deb`, and zero failed KFD workspace tests. Fixed PTX `.param .ptr .align 1` ABI alignment, `.relaxed`/`.acquire`/`.release` vector volatile lowering, and workgroup release/acquire barrier fences in [ir.rs](../crates/amda-compiler/src/ir.rs). Verified ATen FP32/FP16/BF16/FP64/`_scaled_mm` FP8/SDPA/`curand`, `CUDAGraph` replay, Triton `vector_add`/`RMSNorm`/FP8 GEMM/causal FA2, and `vLLM 0.35.0` V1 (`Qwen/Qwen2.5-0.5B-Instruct` `bfloat16`, `56.6 GiB` KV cache, `51` piecewise + `51` full CUDA graphs, `2.02 s` generation).
- M10c (`8× MI300X` **code-complete, pending `8×` hardware**): Cross-process `amda-nccl` (`crates/amda-nccl/src/mp.rs`) Unix/TCP rendezvous and KFD DMA-BUF peer VRAM mapping for `torchrun` and `vLLM` `TP=8` workers (`<= 25 µs` 4 KiB AllReduce, `>= 265 GB/s` 128 MiB busbw), multi-rank soak, and closing `Qwen4-35B-A3B` / `UD-Q4_K_M` `llama.cpp` gaps.
- M10d (`8× MI300X` **pending `8×` hardware**): Head-to-head `vLLM` V1 `TP=8` ITL and high-batch throughput runs against Stock ROCm 10.2 and 25-round multi-process zero-fault soak on `8× MI300X`.

## 5. Technical constraints and how we handle them

| Constraint | Why naive CUDA clones stall | How AMDA handles it |
| :--- | :--- | :--- |
| Closed SASS-only `cubin`s | PTX translators cannot run precompiled `cubin` math libraries | M2/M3/M5: Intercept `cublas`/`cublasLt`/NVML ABIs and compile source via upstream Clang `.cu` / Tile IR |
| Wave32 (NVIDIA) vs. Wave64 (CDNA) | Wave32 ballot/shuffle emulation wastes half the SIMD lanes | M3a/M5: Native MFMA/Tile IR and Wave64 library kernels plus automatic `2×32→64` warp-packing |
| Hopper `WGMMA + TMA` vs. `MFMA + LDS` | 1:1 PTX `mma` lowering stalls without TMA; LLVM scheduler stalls dense MFMA chains | M3a/M3b/M8.5/M10b: Double-buffered LDS, 8-wave `.s` `SIA3` microkernels, and `sm_89` Ada profile (`AMDA_CUDA_ARCH` override) for FP8 `mma.sync` without `wgmma` |
| `/dev/kfd` hangs, CWSR, and multi-process IPC | Missing CWSR traps, cache-domain bugs, or broken DMA-BUF sharing wedge workers | M1/M2/M8.8/M10a/M10c: Multi-XCC CWSR/EOP sizing, `2 MiB` PDE isolation, shared scratch, `AMDKFD_IOC_WAIT_EVENTS`, and mainline `AMDKFD_IOC_{EXPORT,IMPORT}_DMABUF` IPC |
| PyTorch `.so` closure, preload, and `NVRTC` | `_preload_cuda_deps()` ignores `LD_LIBRARY_PATH`, and `dlopen` fails on missing companion `.so`s | M10a/M10b: `amda python-setup` symlink overlay, `pynvml` parity, `libnvrtc.so.{12,13}`, Philox `libcurand.so.10`, SDPA `libcudnn.so.9`, and link-safe ELF stubs (`< 25 MiB`) |
| NVIDIA CUDA EULA translation clause | Restricts translating `nvcc` output onto non-NVIDIA hardware | M0/M5/M10: Clean-room Apache-2.0 stack with upstream Clang `.cu`, Tile IR, and NVRTC frontends that never call `nvcc` |
