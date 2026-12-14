# AMDA Engineering Roadmap & Milestones

> **Refined Mission**: **Beat NVIDIA CUDA 13.5 on TCO & tokens-per-dollar** on memory-capacity and bandwidth-bound AI inference, and **beat Stock AMD ROCm 10.2 on same-GPU decode `tokens/sec` (`$/token`), cloud cold-start TCO, UX, launch latency, and SKU coverage** via a zero-ROCm pure-Rust `/dev/kfd` + HSA AQL runtime.

---

## 1. Strategic Wedge & Non-Goals

Broadly beating the full NVIDIA CUDA ecosystem across every closed library (`cuDNN`, `cuFFT`, `cuSPARSE`, `TensorRT-LLM`, arbitrary `cubin`/SASS wheels, multi-node InfiniBand/RDMA training) with a small team is not achievable. AMDA wins by focusing ruthlessly on where AMD hardware already beats NVIDIA CUDA 13.5 on economics and where Stock ROCm 10.2 leaves real performance and TCO on the table:

1. **Memory-Capacity & Bandwidth Arbitrage vs. CUDA 13.5 (TCO / `$/tok` Edge)**:
   - A single **192 GB MI300X** (`gfx942`, 5.3 TB/s HBM3, ~$1.99–$2.59/hr) fits 70B BF16, 70B high-batch/long-context FP8, and 100B–235B quantized MoE models on **1 GPU** instead of forcing 2×–4× 80 GB H100s plus multi-GPU tensor-parallel sync overhead. Similarly, **8× MI300X** (1.536 TB HBM3) fits 405B–671B FP8 models on **1 node**.
   - High-VRAM consumer/workstation RDNA (`RX 7900 XTX`, `RX 9060/9070 XT`) and unified-memory APUs (`Radeon 780M`, **128 GB Strix Halo**) run large local models where ROCm breaks or restricts SKUs.
2. **ROCm Displacement & Same-GPU `$/token` Edge (Decode TPS, Fusion, & Cold-Start TCO)**:
   - Direct `/dev/kfd` + pre-baked 64-byte AQL graph dispatch (`<2–5 µs` host launch overhead), eliminating `HIP -> CLR -> ROCr` launch tax across 300–600 per-token decode kernels.
   - Cross-boundary GEMV/epilogue/RMSNorm/RoPE/SwiGLU fusion ([fusion.rs](../crates/amda-compiler/src/fusion.rs)) and runtime JIT specialization for quantized (`Q4`/`Q8`/`FP8`), MoE small-`M` (`M = 1..16`), and untuned shapes that miss static `Tensile` lookup tables.
   - Single `<20 MB` pure-Rust drop-in bundle (`dist/lib` shims, zero `/opt/rocm` userspace dependency, zero GPU allowlists), cutting 10–25 GB ROCm container pull and cold-start billing waste during autoscale bursts. *(Scope realism: on large-batch dense BF16/FP8 prefill `M >= 1024`, target **80–90%** of AMD's hand-scheduled `AITER` / `hipBLASLt` assembly rather than competing on prefill peak FLOPs.)*

### Explicit Non-Goals (MVP → v1.0)
- **No `cuDNN`, `cuFFT`, or `cuSPARSE` re-implementations** before single-node LLM inference wins.
- **No raw NVIDIA SASS (`cubin`) binary translation**—target PTX, high-level BLAS/math ABI interception, and later a direct `.cu` / Tile IR frontend.
- **No multi-node InfiniBand/RDMA training cluster parity** before single-node inference (`M1`–`M4`) proves real hardware speedup and $/token advantage.

---

## 2. Milestone Progression Overview

```text
M0 (Done) ──► M1 (Done: Live MI325X) ──► M2 (Done: Live llama.cpp 7B GGUF + SDMA) ──► M3a (Done: MFMA + FP8 + sm_80 + ROCm Baseline)
                                                                                             │
M5 (Done: Zero-nvcc Clang .cu + 1.22 TB/s Wave64 Q4 + xGMI NCCL) ◄── M4 (Done: 5.8 MiB All-SKU AOT + USERPTR) ◄── M3b (Done: 197 TF MFMA + 3.1 TB/s GEMV + FA2 + Graph Fusion)
 │
 ▼  Phase II: Beat Stock ROCm 10.2 & CUDA 13.5 (TCO / Performance Regime)
M6 (Done: 967/365 tok/s decode vs. ROCm 10.2) ──► M7 (Done: +13.3%/+14.7% 7B Prefill & +13.0%/+39.5% Decode vs. ROCm 10.2) ──► M8 (Done: 644 TF FP16 / 1,057 TF FP8 / 252 TF FA2 / 1.12x–1.16x pp512) ──► M9 (Next: <=10 µs 1-Shot xGMI4 AllReduce)
```

---

## 3. Milestones & Quantitative Exit Gates

### M0 — Foundation & Stage 0 Toolchain Validation *(Complete)*
**Goal**: Establish the zero-dependency Rust stack, Tier 0/1 compiler, clean-room CUDA/cuBLAS/NVML ABI shims, and real LLVM 22 static verification.

- **Deliverables (Complete)**:
  - Pure-Rust `std`-only 8-crate workspace ([Cargo.toml](../Cargo.toml), [Cargo.lock](../Cargo.lock)): `amda-elf`, `amda-compiler`, `amda-hal`, `amda-runtime`, `amda-cuda`, `amda-cublas`, `amda-nvml`, `amda-cli`.
  - Tier 0 native AMDGPU ISA backend (`GFX9/10/11/12`, `s[0:1]` dispatch / `s[2:3]` kernarg ABI, CDNA2/3 VGPR gran 8 + `rsrc3`) and Tier 1 SSA LLVM IR + `opt -O2` + `llc` + `ld.lld` + `llvm-objdump` Stage 0 validation.
  - Cross-kernel elementwise IR fusion ([fusion.rs](../crates/amda-compiler/src/fusion.rs)) in `ExecutionGraph`, pure-Rust LZ4 fatbin + `nvcc` registration ABI ([fatbin.rs](../crates/amda-compiler/src/fatbin.rs)), drop-in shims ([install_dropin_shims.sh](../scripts/install_dropin_shims.sh)), Apache-2.0 licensing ([LICENSE](../LICENSE), [CONTRIBUTING.md](../CONTRIBUTING.md)).
- **Verified Status**:
  - Full workspace test suite passes under both `MockBackend` and real LLVM 22 Stage 0 (`RUSTFLAGS="-D warnings"`), `x86_64-unknown-linux-gnu` cross-check and `clippy --all-targets -- -D warnings` pass cleanly.

---

### M1 — Stage 1 Physical Silicon Bringup (`MI300X / MI325X gfx942` Live `/dev/kfd`) *(Complete)*
**Goal**: Prove end-to-end execution on real AMD Instinct CDNA3 (`gfx942`) hardware through AMDA's userspace `/dev/kfd` + AQL stack and eliminate software emulation as the sole truth source.

- **Verified on Live AMD Instinct MI325X (`gfx942`, 256 GiB HBM3E, 304 CUs, 8 XCCs)**:
  - Exact multi-XCC CWSR/control-stack sizing (`compute_kfd_queue_sizes_from_props` matching `kfd_queue.c`), separate `nodes/<N>/gpu_id` + `mem_banks` 256 GiB HBM3E discovery, `KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE` (`PTE.X = 1`) on AQL rings for CDNA3 `CPF`/`UTCL2` packet fetch, process-singleton `SharedKfdBackend`, and sysfs-decoupled NVML (`discover_kfd_topology_devices`).
  - Full [mi300x_stage1.sh](../scripts/mi300x_stage1.sh) suite (`c_vector_add` Tier 1 & Tier 0 zero-LLVM native ISA, `c_nvcc_abi`, `c_llama_mvp` with `gemm_max_err = 0.00e+00` and `softmax_max_err = 1.49e-08`, and `amda demo` CUDA Graph replay + hot promotion) plus all 26 `AMDA_BACKEND=kfd` Rust integration tests (`amda-cuda`, `amda-cublas`, `amda-nvml`) passed with **zero** `amdgpu` VM page faults in `dmesg`.
  - Recorded live `/dev/kfd` MI325X benchmarks in [BENCHMARKS.md](BENCHMARKS.md): **54–134 µs** cold Tier 0 JIT (**251x–468x** faster than Tier 1), **4.77 µs** pre-baked AQL graph launch (**124x** faster than eager), and **1.97x** fused elementwise GPU speedup.

---

### M2 — Binary Drop-In Parity & Hardware SDMA Engine (`llama.cpp` via PTX) *(Complete)*
**Goal**: Run unmodified `llama.cpp` source built with PTX embedded (`-DCMAKE_CUDA_ARCHITECTURES="61-virtual" -DGGML_CUDA_FORCE_CUBLAS=ON`) on MI300X/MI325X via `LD_LIBRARY_PATH=dist/lib` with hardware DMA memory copies. *(Defers `sm_80` Tensor-Core `mma.sync` / `cp.async` / `mmq` lowering and multi-XCC >1 TB/s D2D striping to M3a.)*

- **Completed in M2 Sprint A**:
  - **Exact CUDA 12 ABI Struct Parity *(Complete)***: Expanded [CudaDeviceProp](../crates/amda-cuda/src/types.rs) and [amda_cuda.h](../crates/amda-cuda/include/amda_cuda.h) to exact **1032-byte LP64** NVIDIA CUDA 12 binary struct offsets/sizes (`cudaGetDeviceProperties` / `cudaGetDeviceProperties_v2`).
  - **Expanded C ABI Surface for `llama.cpp` *(Complete)***: Implemented stream capture & graph updates (`cudaStreamBeginCapture` / `EndCapture` / `IsCapturing`, `cudaGraphInstantiate` CUDA 12 3-arg ABI, `cudaGraphExecUpdate` / `cuGraphExecUpdate_v2`), multi-TU `__cudaRegisterFatBinary` & `__cudaRegisterVar`, `cudaMemcpy2D` / `cudaMemcpy2DAsync`, async memory pools (`cudaMallocAsync` / `cudaFreeAsync`), `cudaFuncSetAttribute` / `cudaFuncGetAttributes`, symbol globals (`cudaGetSymbolAddress`, `cudaMemcpyToSymbol` / `FromSymbol`), Driver VMM (`cuMemAddressReserve` / `cuMemMap`), pointer-array batched GEMMs (`cublasSgemmBatched`, `cublasHgemmBatched`, `cublasGemmBatchedEx`, `cublasStrsmBatched`), and `cublasLt` (`cublasLtMatmul` + descriptors/layouts/preferences/heuristics).
- **Completed in M2 Sprint B (Verified Live on AMD Instinct MI325X `gfx942`)**:
  - **Hardware SDMA Copy Engine & KFD Scratch Backing ([kfd.rs](../crates/amda-hal/src/kfd.rs), [sdma.rs](../crates/amda-hal/src/sdma.rs))**: Implemented `KFD_IOC_QUEUE_TYPE_SDMA` user-mode DMA rings (`COPY_LINEAR`, `POLL_REGMEM`, `FENCE`, `TRAP`, `4 MiB` pinned GTT staging, zero-CPU-bounce `DtoD`, non-blocking `submit_dma_copy`) plus full KFD private/scratch queue backing (`AMDKFD_IOC_SET_SCRATCH_BACKING_VA`, `amd_queue_t` `compute_tmpring_size`, `scratch_backing_memory_location`, and `SQ_BUF_RSRC` descriptor) for spilling and `.local`-array kernels such as `flash_attn_tile`.
  - **Static Activation Lifetime Aliasing & On-Demand Per-Kernel JIT ([graph.rs](../crates/amda-runtime/src/graph.rs), [memory.rs](../crates/amda-runtime/src/memory.rs), [module.rs](../crates/amda-runtime/src/module.rs))**: Added stream-captured `cudaMallocAsync`/`cudaFreeAsync` interval packing onto shared physical HBM allocations and lazy single-kernel compilation for large multi-template PTX modules (`>8` `.entry` kernels).
  - **Pure-Rust DEFLATE/Zlib/Gzip & Zstd Fatbins + 100% `ggml-cuda` `sm_61` PTX Completeness ([deflate.rs](../crates/amda-compiler/src/deflate.rs), [zstd_dec.rs](../crates/amda-compiler/src/zstd_dec.rs), [ir.rs](../crates/amda-compiler/src/ir.rs))**: Unpacked, parsed, and lowered **152 / 152** upstream `libggml-cuda.so` fatbins with `byref([N x i8])` aggregate kernarg ABI, scoped bare-ident registers, indirect param loads, `shfl.sync` bounds predicates, and poison-free 32/64-bit `bfi`/`bfe`/shifts, plus GNU ELF `.symver` (`@@libcudart.so.12`, `@@libcublas.so.12`, `@@libcublasLt.so.12`).
- **Verified Live Results on MI325X ([BENCHMARKS.md](BENCHMARKS.md))**:
  - Unmodified upstream **`llama.cpp` (`llama-completion` & `llama-bench` `-ngl 99`)** ran **`Qwen2.5-0.5B-Instruct Q4_0`** (`1,186.8 tok/s` `pp128`, **`186.6 tok/s`** CUDA-graph decode — **3.02×** faster than non-graph decode) and **`Qwen2.5-7B-Instruct Q4_0`** (`88.5 tok/s` `pp128`, **`110.8 tok/s`** CUDA-graph decode — **2.25×** faster than 20-core AVX-512 CPU) with 100% greedy math/factual token parity and zero `dmesg` GPU faults.
  - Hardware SDMA achieved **`21.95 GB/s` PCIe H2D**, **`15.55 GB/s` PCIe D2H**, and **`57.60 GB/s` zero-CPU-bounce single-queue D2D** *(multi-engine >1 TB/s HBM D2D striping advances to M3a alongside MFMA/Tile IR GEMMs)*.

---

### M3a — Matrix-Core GEMM, FP8 `cublasLt`, `sm_80` Legalization, & Stock ROCm Baseline *(Complete)*
**Goal**: Ship CDNA Matrix-Core (`MFMA`) FP16/BF16/FP8 GEMMs, fused `cublasLt` epilogues, asynchronous eager dispatch, multi-XCD >1.6 TB/s compute `DtoD`, `sm_80` PTX legalization, hardware `dp4a`, 3+ stage graph fusion, and an apples-to-apples benchmark baseline against stock ROCm 7.2 on identical Instinct silicon.

- **Completed in M3a Sprint A (Verified Live on AMD Instinct MI325X `gfx942`, see [BENCHMARKS.md](BENCHMARKS.md))**:
  - **CDNA Matrix-Core Tile GEMM ([tile.rs](../crates/amda-compiler/src/tile.rs))**: Pure-Rust emitter for 64x64 workgroup tiles driving `v_mfma_f32_16x16x16f16` / `v_mfma_f32_16x16x16bf16_1k` (`gfx908`/`90a`/`942`), requested by cuBLAS via `; AMDA_TILE_GEMM_MODULE`.
  - **LDS-Tiled SIMT GEMM + Warp-Per-Row GEMV ([fast_kernels.rs](../crates/amda-cublas/src/fast_kernels.rs))**: Generated `64x64x16` 4x4-register-blocked GEMM (all transpose modes, f32/f16/bf16, portable to RDNA) and coalesced `OP_T x OP_N` GEMV for `n <= 8` (**6–10×** faster on decode-shaped calls).
  - **Asynchronous Eager Dispatch ([launch.rs](../crates/amda-runtime/src/launch.rs), [context.rs](../crates/amda-runtime/src/context.rs))**: Non-blocking `Context::launch_kernel` (`completion_signal = 0`) backed by an 8-segment barrier-fenced 4 MiB VRAM `KernargRing` and pre-warmed KFD signal/event pool (**15.98 µs** eager launch on MI325X; **0.002 ms** steady 32×32 SGEMM).
  - **Vectorized Compute DtoD Copy**: `>= 1 MiB` aligned device copies stream `ld/st.global.v4.u32` across all CUs/XCDs (**1.68–1.79 TB/s** copy, **3.37–3.58 TB/s** HBM read+write — **29–31×** single-queue SDMA).
- **Completed in M3a Sprint B (Verified Live on AMD Instinct MI300X `gfx942` vs. Stock ROCm 7.2, see [BENCHMARKS.md](BENCHMARKS.md) & [gfx942-20261206-a943fcd.md](hardware_reports/gfx942-20261206-a943fcd.md))**:
  - **Double-Buffered `K=32` LDS Prefetch & CDNA Matrix-Core FP8 `cublasLt` ([tile.rs](../crates/amda-compiler/src/tile.rs), [lib.rs](../crates/amda-cublas/src/lib.rs))**: Upgraded MFMA tiles to ping-pong `[2][64][36]` LDS slabs (**+22% to +44%** on rectangular `llama.cpp` prefill shapes, reaching **27.80 TFLOP/s** at `18944×128×3584` and **35.72 TFLOP/s** at `4096³`) and added 6 Matrix-Core `cublasLt` kernels (`amda_tile_gemm_lt_*`) with branchless bit-exact OCP `CUDA_R_8F_E4M3` / `CUDA_R_8F_E5M2` → `half` decode, `A_SCALE_POINTER` / `B_SCALE_POINTER`, and fused `BIAS` / `RELU` / `RELU_BIAS` / `GELU` / `GELU_BIAS` epilogues (**31.38–36.18 TFLOP/s**, **16.2–17.6×** over SIMT, `max_rel_err = 0.00e+00`).
  - **`sm_80` PTX Legalization & Hardware `dp4a` ([legalize_sm80.rs](../crates/amda-compiler/src/ptx/legalize_sm80.rs), [ir.rs](../crates/amda-compiler/src/ir.rs))**: Legalized `cp.async.{ca,cg,commit_group,wait_group,wait_all}` (including `src-size` zero-fill), `ldmatrix.sync.aligned.m8n8.{x1,x2,x4}{.trans}`, and `mma.sync.aligned.{m16n8k16,m16n8k8}` across Wave32 & Wave64, and lowered `dp4a` to hardware `@llvm.amdgcn.{sdot4,udot4,sudot4}` (`v_dot4c_i32_i8` / `v_dot4_u32_u8` / `v_dot4_i32_iu8`).
  - **3+ Stage Elementwise Chain Fusion ([graph.rs](../crates/amda-runtime/src/graph.rs))**: Greedy multi-stage producer-consumer chain fusion (`up to 8 stages -> 1 kernel + 1 AQL packet`) in `ExecutionGraph`.
- **Measured M3a vs. Stock ROCm 7.2 Baseline on Same MI300X (`llama.cpp 527b671`, zero `/opt/rocm` on AMDA)**:
  - `Qwen2.5-7B-Instruct Q4_0`: **`986.6 tok/s` `pp128`** (**11.15×** over M2; **49.6% of stock ROCm `FORCE_CUBLAS` `1,991.0 tok/s`**), **`1,786.6 tok/s` `pp512`**, and **`144.1 / 146.2 tok/s` `tg64` / `tg128`** (**+35–37%** over M2; **50.1% of stock ROCm `291.7 tok/s`**) with exact greedy CPU parity.
  - `Qwen2.5-0.5B-Instruct Q4_0`: **`4,016.7 tok/s` `pp128`** (**55.4% of stock ROCm `FORCE_CUBLAS` `7,247.2 tok/s`**) and **`8,755.7 tok/s` `pp512`**.
  - **Identified Remaining Bottlenecks (Scoped into M3b)**: PTX `mul_mat_vec_q` runs at 50% CDNA3 SIMD lane occupancy due to 32-lane PTX warp shuffles (`146.2` vs `291.7 tok/s`), and default `GGML_HIP` uses native `MMQ` (`Q4_0 × Q8_1` directly on MFMA) + multi-wave `hipBLASLt` tiles.

---

### M3b — Multi-Wave `128×128` MFMA, Wave64 GEMV, Tiled GQA FlashAttention-2, Batched AQL Graphs, & GEMM+Epilogue Fusion *(Complete)*
**Goal**: Beat stock ROCm `hipBLAS` on dense/dequantized prefill, saturate MI300X HBM3 on native Wave64 GEMV, ship tiled GQA FlashAttention-2, single-doorbell batched AQL graphs, and automatic GEMM+epilogue graph fusion.

- **Completed in M3b (Verified Live on AMD Instinct MI300X `gfx942`, see [BENCHMARKS.md](BENCHMARKS.md) & [gfx942-20261206-77ef3e2.md](hardware_reports/gfx942-20261206-77ef3e2.md))**:
  - **Vectorized `128×128×32` 4-Wave MFMA GEMM & FP8 `cublasLt` ([tile.rs](../crates/amda-compiler/src/tile.rs), [lib.rs](../crates/amda-cublas/src/lib.rs))**: Added 4-wave `128×128×32` (`36,864 B` LDS, `32` MFMAs/wave/slab) and vectorized `64×64×32` tiles issuing 16-byte `<8 x half>` / `<8 x i16>` (`global_load_dwordx4`) and 8-byte `<8 x i8>` (`global_load_dwordx2`) K-contiguous prefetch bursts with zero-VMEM final-slab fast-exit and zero scratch spilling (**196.92 TFLOP/s** FP16 at `4096³` — **5.51×** over M3a; **153.08 TFLOP/s** at `18944×512×3584`; **87.09 TFLOP/s** FP8 `E4M3→F16 + GELU_BIAS`).
  - **Native CDNA Wave64 Vectorized GEMV & Hardware PTX Byte/Shuffle Intrinsics ([tile.rs](../crates/amda-compiler/src/tile.rs), [ir.rs](../crates/amda-compiler/src/ir.rs))**: Added `amda_tile_gemv_tn_{f16,bf16}` (`4` rows/block, `1 KiB` coalesced HBM bursts + `ds_swizzle_b32` + LDS cross-half-wave reduction, reaching **`3,116.5 GB/s`** sustained HBM3 / **3.11 TFLOP/s** at `n=1` and **9.50 TFLOP/s** at `n=5` — **4.4×–6.9×** over M3a), plus hardware `@llvm.amdgcn.perm` (`v_perm_b32`), `v_bfe_{i32,u32}`/`v_bfi_b32`, DPP (`quad_perm` + `row_ror:8`) & `ds_swizzle_b32` warp reductions, and `.maxntid`-aware `"amdgpu-flat-work-group-size"` occupancy attributes.
  - **Tiled GQA FlashAttention-2 ([attention.rs](../crates/amda-compiler/src/attention.rs), [amda_cublas.h](../crates/amda-cublas/include/amda_cublas.h))**: Shipped `amdaFlashAttentionF16` with CDNA Matrix-Core prefill (`amda_flash_attn_mfma_f16`, `BR=32, BC=16, D<=128`, `S^T = K @ Q^T` landing directly in `P @ V` MFMA A-operand lane layout, **90.98 TFLOP/s** at `sq=2048` with `max_err = 4.69e-7`), 16-way split-KV Wave64 GQA decode (`0.064 ms` at `sq=1, skv=2048`, `max_err = 1.86e-7`), and portable RDNA/`MockBackend` PTX fallback.
  - **Batched Single-Doorbell AQL Rings, In-Graph GPU Memops, & Automatic GEMM+Epilogue Fusion ([kfd.rs](../crates/amda-hal/src/kfd.rs), [graph.rs](../crates/amda-runtime/src/graph.rs), [fusion.rs](../crates/amda-compiler/src/fusion.rs))**: Expanded AQL rings to `4096` packets (`256 KiB`) with single-doorbell `submit_aql_packets` (**`2.69 µs/node`** across 100-node graphs), baked in-graph `MemcpyDtoD` / `MemsetD8` / `MemsetD32` GPU kernels, and automatically fused `cublasHgemm`/`cublasGemmEx` + PTX `Bias`/`ReLU` consumer nodes into single-dispatch `cublasLt` Matrix-Core kernels (**120.61 TFLOP/s**, zero intermediate HBM traffic).
- **Measured Live MI300X Results vs. Stock ROCm 7.2 (`llama.cpp 845648f`, zero `/opt/rocm` on AMDA)**:
  - **Beats Stock ROCm 7.2 `hipBLAS` on `pp128` Prefill**: `Qwen2.5-7B Q4_0` reached **`2,392.2 tok/s` `pp128`** (**2.42×** M3a, **27.0×** M2, and **`120.2%` of stock ROCm `FORCE_CUBLAS` `1,991.0 tok/s`**) and **`4,389.4 tok/s` `pp512`** (**2.46×** M3a, **`69.0%`** of `hipBLAS`); `Qwen2.5-0.5B Q4_0` reached **`7,426.8 tok/s` `pp128`** (**`102.5%` of stock ROCm `hipBLAS` `7,247.2 tok/s`**) and **`12,058.4 tok/s` `pp512`**.
  - **Remaining Quantized PTX Decode Item (Carried into M4/M5)**: While FP16/BF16 cuBLAS GEMV hit `3.12 TB/s` HBM3 (**+338%**), `ggml-cuda`'s embedded `Q4_0` `mul_mat_vec_q` PTX launches 32-thread logical warps (`147.7 tok/s` on 7B = `50.6%` of ROCm `291.7 tok/s`); reclaiming the remaining 2× on `Q4_0` PTX requires 2×32→64 workgroup warp-packing or Clang `.cu`/Tile Wave64 compilation (M5).

---

### M4 — Zero-Allowlist Multi-SKU Distribution (`RDNA3/4` & `128 GB Strix Halo`) *(Complete)*
**Goal**: Ship a compact two-layer portable runtime that works uniformly across datacenter CDNA, consumer RDNA3/4, and unified-memory APUs—eliminating ROCm's 10–25 GB containers and SKU allowlists.

- **Completed in M4 (Verified Multi-SKU via LLVM 22 + `MockBackend` & Live on AMD Instinct MI300X `gfx942` `/dev/kfd`, see [BENCHMARKS.md](BENCHMARKS.md) & [gfx942-20261207-m4.md](hardware_reports/gfx942-20261207-m4.md))**:
  - **Zero-Allowlist Multi-SKU ISA Coverage Across All 4+ AMD GPU Families ([elf64.rs](../crates/amda-elf/src/elf64.rs), [kfd.rs](../crates/amda-hal/src/kfd.rs), [amdgpu_isa.rs](../crates/amda-compiler/src/backend/amdgpu_isa.rs))**: Added first-class ELF64 `EF_AMDGPU_MACH` & KFD `decode_gfx_target_version` support across CDNA1–4 (`gfx908`, `gfx90a`, `gfx942`, `gfx950`), RDNA2 (`gfx1030`), RDNA3 dGPUs (`gfx1100`, `gfx1101` `0x046`, `gfx1102` `0x047`), RDNA3/3.5 APUs (`gfx1103` Radeon 780M, `gfx1150` Strix Point, **`gfx1151` 128 GB Strix Halo** with unified `mem_banks` `heap_type 0` + `mem_info_gtt_total` sizing), and RDNA4 (`gfx1200`, `gfx1201`), plus GFX12 96-bit `VFLAT` / `SMEM` / `s_wait_*` / `s_barrier_*` and CDNA/RDNA transcendental hazard barriers in Tier 0 native codegen.
  - **RDNA3 / RDNA3.5 (`gfx1151`) & RDNA4 (`gfx12xx`) Wave32 `WMMA` Matrix-Core GEMM & FlashAttention-2 ([tile.rs](../crates/amda-compiler/src/tile.rs), [attention.rs](../crates/amda-compiler/src/attention.rs))**: Extended all 18 `amda_tile{,128}_gemm_*` / FP8 `cublasLt` / vectorized `gemv_tn` kernels and both `amda_flash_attn_{mfma,decode}_f16` kernels to emit Wave32 `v_wmma_f32_16x16x16_{f16,bf16}` for GFX11/11.5 (`<16 x half>`) and GFX12 (`<8 x half>`) plus CDNA4 `gfx950` MFMA—verified with **zero scratch spilling (`private_segment_fixed_size = 0`)** across all matrix-core targets.
  - **True Zero-Copy Unified-Memory (`USERPTR` / `GTT | COHERENT`) Pointer Aliasing ([kfd.rs](../crates/amda-hal/src/kfd.rs), [runtime.rs](../crates/amda-cuda/src/runtime.rs), [driver.rs](../crates/amda-cuda/src/driver.rs))**: Wired `KFD_IOC_ALLOC_MEM_FLAGS_USERPTR` 1:1 SVM GPUVM mappings into `cudaHostAlloc` / `cudaMallocHost` / `cudaHostRegister` / `cudaHostGetDevicePointer` / `cudaMallocManaged` (and Driver `cuMemHost*` / `cuMemAllocManaged`) with automatic `HtoD`/`DtoH` alias elision—delivering **`70.72 GB/s` (`0.712 ms`, `6.02×` faster than staged `4.285 ms`)** on live MI300X host-resident triad and zero-`cudaMemcpy` CPU↔GPU `cublasHgemm`.
  - **Two-Layer Distribution (`5.79 MiB` Core Runtime + Optional Tier 1 LLVM Sidecar, [aot.rs](../crates/amda-compiler/src/aot.rs), [package_release.sh](../scripts/package_release.sh))**:
    - **Layer 1 (`5.79 MiB` `amda-core-linux-x86_64.tar.gz`, `10.16 MiB` unpacked — `3.4×` under `<20 MiB` gate)**: Stripped CUDA/cuBLAS/cuBLASLt/NVML shims + `amda` CLI + embedded LZ4 `core_builtin.amda-aot` (`2,264.1 KiB` LZ4 from `7,905.8 KiB` raw = **24 HSACO modules / 288 pre-compiled AMDGPU kernels** across `gfx942,gfx1100,gfx1103,gfx1151,gfx1200,gfx1201`) + external `.amda-aot` pack loader (`<prefix>/share/amda/aot/*.amda-aot` & `AMDA_AOT_BUNDLE`) + `amda bundle` (`--builtin`, `--from-binary`, `--from-cache`, `--inspect`) + pure-Rust Tier 0 native JIT (**zero `/opt/rocm`**, **zero `llc`/`ld.lld`**).
    - **Layer 2 (`97.69 MiB` `amda-llvm-sidecar-linux-x86_64.tar.gz`)**: Optional relocatable `opt`/`llc`/`ld.lld` sidecar auto-discovered via `/proc/self/maps` (`<prefix>/sidecar/bin`) with zero host env vars.
- **Verified Live Exit Gate on MI300X `/dev/kfd` (`AMDA_DISABLE_EXTERNAL_LLVM=1`, `env -i`, zero `/opt/rocm`, zero `HSA_OVERRIDE_GFX_VERSION`)**:
  - Passed `c_vector_add`, `c_nvcc_abi`, `c_llama_mvp` (`gemm_max_err = 0.00e+00`, `softmax_max_err = 7.45e-09`), and [c_m4_unified_bench.c](../examples/c_m4_unified_bench.c) (**`223.59 TFLOP/s`** Core AOT `4096³` FP16 `Hgemm`, **`100.08 TFLOP/s`** Core AOT GQA FlashAttention-2, **`70.72 GB/s` / `6.02×`** zero-copy `USERPTR`).
  - Unmodified upstream **`llama.cpp` (`56354d9`)** ran on the `5.79 MiB` Core Runtime + `1.84 MiB` `ggml-qwen.amda-aot` (`7.63 MiB` total, **zero LLVM**, **zero `/opt/rocm`**) with 100% greedy CPU token parity and new all-time peak throughputs: **`8,093.1 tok/s` `pp128`**, **`12,037.4 tok/s` `pp512`**, & **`262.2 tok/s` `tg128`** on `Qwen2.5-0.5B Q4_0`, and **`2,614.5 tok/s` `pp128` (`131.3%` of stock ROCm `hipBLAS`)**, **`4,464.4 tok/s` `pp512`**, & **`152.7 tok/s` `tg128`** on `Qwen2.5-7B Q4_0`, with zero `dmesg` GPU VM faults.

---

### M5 — Upstream Clang `.cu` / Tile Frontend, Wave64 Quantized Warp-Packing, Multi-GPU xGMI `amda-nccl`, & Open-Core Boundary *(Complete)*
**Goal**: Permanently eliminate `nvcc` EULA & closed-SASS walls, reclaim full Wave64 SIMD utilization on quantized inference, enable multi-GPU intra-node xGMI collectives (`8× MI300X = 1.536 TiB`), ship 100 MHz KFD hardware profiling & diagnostics, and codify AMDA's open-core commercial boundary.

- **Completed in M5 (Verified Across 8× MI300X `1.536 TiB` Multi-GPU Cluster Topology & Live on AMD Instinct MI300X `gfx942` `/dev/kfd`, see [BENCHMARKS.md](BENCHMARKS.md) & [OPEN_CORE.md](OPEN_CORE.md))**:
  - **Clean-Room Upstream Clang `.cu` & Declarative Tile IR Frontend ([clang.rs](../crates/amda-compiler/src/clang.rs), [tile.rs](../crates/amda-compiler/src/tile.rs), [amda_cuda_device.h](../crates/amda-cuda/include/amda_cuda_device.h), [amda-nvcc](../scripts/amda-nvcc))**: Compiles C++17/20 `.cu` sources (`<<<grid, block, shmem, stream>>>`, `__shared__`, `__shfl_*_sync`, `__ballot_sync`, `__dp4a`, FP16, atomics) directly via upstream `clang++` (`-nocudainc -nocudalib` / `-nogpuinc -nogpulib`) with **zero `nvcc`**, **zero proprietary NVIDIA headers/libraries**, and **zero hidden implicit kernarg overhead** (`32 B` exact kernarg parity via `__builtin_amdgcn_dispatch_ptr()`). Supports 100% PTX-free direct AMDGPU ELF64 codegen (`--mode=amdgpu`), multi-SKU hybrid fatbins (`FATBIN_KIND_AMDGPU_ELF = 0x414D`, `--mode=hybrid`), and declarative `TileSpec` lowering directly to CDNA `MFMA` and RDNA3/3.5/4 `WMMA` without PTX round-tripping.
  - **Wave64 `2×32 → 64` PTX Warp-Packing & Native Wave64 `Q4_0 × F32` GEMV ([ir.rs](../crates/amda-compiler/src/ir.rs), [q4_gemv.rs](../crates/amda-compiler/src/q4_gemv.rs), [context.rs](../crates/amda-runtime/src/context.rs), [amda_cublas.h](../crates/amda-cublas/include/amda_cublas.h))**: Automatically emits `@<name>__amda_wp64` (`"amdgpu-flat-work-group-size"="64,64"`) companion kernels for barrier-free 1-warp (`block = [32, 1, 1]`) PTX kernels on Wave64 GPUs (`gfx908`/`90a`/`942`/`950`) and folds launch geometry `[2G, Y, Z] × [32, 1, 1] -> [G, Y, Z] × [64, 1, 1]` (**`1.22×` faster** on live MI300X: `24.61 µs -> 20.19 µs`), alongside native Wave64 `<4 x float>` + `ds_swizzle_b32` `amdaGemvQ4_0F32` reaching **`7.76 µs` (`1,220.5 GB/s` effective BW, `3.17×` faster than unpacked PTX, `max_rel_err = 5.62e-7`)** on `4096×4096` `Q4_0` GEMV.
  - **Multi-GPU Intra-Node xGMI P2P & Drop-In `libnccl.so.2` (`crates/amda-nccl`, [kfd.rs](../crates/amda-hal/src/kfd.rs), [lib.rs](../crates/amda-nccl/src/lib.rs))**: Added KFD sysfs `io_links` xGMI (`type 11`) / PCIe (`type 2`) discovery, cross-GPU peer BO mapping (`AMDKFD_IOC_MAP_MEMORY_TO_GPU`), CUDA Driver/Runtime `*Peer*` C ABIs (`cudaDeviceCanAccessPeer`, `cudaDeviceEnablePeerAccess`, `cudaMemcpyPeer`, `cuCtxEnablePeerAccess`, `cuMemcpyPeer`), and 9th `std`-only crate `crates/amda-nccl` (`@@libnccl.so.2` GNU `.symver`, `ncclCommInitRank`, `ncclCommInitAll`, `ncclGroupStart`/`End`, `ncclAllReduce`, `ncclBroadcast`, `ncclReduce`, `ncclAllGather`, `ncclReduceScatter`, `ncclSend`/`Recv` executing real GPU reduction/scaling kernels across all 10 NCCL data types and `Sum`/`Prod`/`Max`/`Min`/`Avg`).
  - **100 MHz KFD Signal Hardware Profiler, `amda doctor`, `<20 MiB` Packaging, & Open-Core Specification ([trace.rs](../crates/amda-runtime/src/trace.rs), [main.rs](../crates/amda-cli/src/main.rs), [OPEN_CORE.md](OPEN_CORE.md))**: Fixed AMDHSA `queue_properties` (`AMD_QUEUE_PROPERTIES_IS_PTR64 | AMD_QUEUE_PROPERTIES_ENABLE_PROFILING = 0xA`) to capture **100% (`122/122`)** hardware CP 100 MHz `start_ts`/`end_ts` kernel durations in `amda profile [--json trace.json] -- <cmd>`, shipped `amda doctor` cluster readiness diagnostics, packaged all 4 drop-in cdylibs (`libcuda.so.1`, `libcudart.so.12`, `libcublas.so.12`, `libcublasLt.so.12`, `libnccl.so.2`, `libnvidia-ml.so.1`) + `amda` + `amda-nvcc` into **`6.12 MiB`** (`amda-core-linux-x86_64.tar.gz`, **`3.2×` under `<20 MiB` gate**, zero `/opt/rocm` deps), and published [OPEN_CORE.md](OPEN_CORE.md).

---

## 4. Phase II — Beat Stock ROCm 10.2 & NVIDIA CUDA 13.5 (`M6`–`M9`)

With `M0`–`M6` complete, AMDA already beats **Stock ROCm 10.2** on quantized GGUF decode (`+35.8%` on `0.5B` and `+10.1%` on `7B`), short-prompt `hipBLAS` prefill, cold-start footprint (`7.72 MiB` vs. `10–25 GB`), cold JIT speed (`250×+`), host AQL dispatch latency (`2.69–4.40 µs/node`), and consumer/APU SKU coverage. **Phase II (`M7`–`M9`)** closes prefill, dense Matrix-Core FLOPs, and multi-GPU collectives to beat **Stock ROCm 10.2** (`GGML_HIP`, `hipBLASLt`/`Tensile`, `Composable Kernel`, `RCCL`) by `1.10×–1.45×` and beat **NVIDIA CUDA 13.5** on TCO & `$/token` while preserving `< 10 MiB` zero-ROCm packaging.

### Unified Drop-In-First + `amda-nvcc` Strategy
- **Priority #1 — Zero-Recompile Binary Drop-In (`LD_LIBRARY_PATH` on unmodified `nvcc` builds)**: Prebuilt wheels/containers (`llama.cpp`, `vLLM`, `PyTorch`) are AMDA's primary adoption wedge—requiring users to recompile from source forfeits our UX advantage over `hipcc`. Every `M6`–`M9` optimization therefore lands first in (a) **universal PTX-to-Wave64 lowering**, (b) **ABI-verified symbol/PTX kernel interception** in `LoadedModule`, and (c) **cross-boundary `ExecutionGraph` fusion** (an optimization `HIP → ROCr` fundamentally cannot perform on opaque HSACO blobs), alongside CUDA 12/13.5 ABI parity.
- **Priority #2 — Clean-Room `CMAKE_CUDA_COMPILER=amda-nvcc` Parity**: Source builds via `amda-nvcc` (`zero nvcc` EULA path, verified on Clang 18–22) reuse the exact same native Wave64 kernel library and `ExecutionGraph` fusion passes, plus optional native `__AMDGCN_WAVEFRONT_SIZE__ == 64` compilation in `--mode=amdgpu`.

---

### M6 — LLM Token Decode & Whole-Layer Graph Fusion Dominance *(Complete on Live MI325X `gfx942` vs. Stock ROCm 10.2)*
**Goal**: Beat **Stock ROCm 10.2** (`GGML_HIP`) on quantized GGUF token decode (`tg64`/`tg128`) on unmodified `llama.cpp` CUDA binaries (`>= 360 tok/s` on `Qwen2.5-7B Q4_0` vs. Stock ROCm 10.2 `330.99 tok/s`; `>= 800 tok/s` on `Qwen2.5-0.5B Q4_0` vs. Stock ROCm 10.2 `712.12 tok/s`).

- **Completed in M6 (Verified Live on AMD Instinct MI325X `gfx942` 256 GiB HBM3E, see [BENCHMARKS.md](BENCHMARKS.md) & [gfx942-20261213-m6.md](hardware_reports/gfx942-20261213-m6.md))**:
  - **Native Wave64/Wave32 Quantized `mmvq` + Horizontal `Q+K+V` (`qkv3`) & Fused Epilogue Kernels ([q4_gemv.rs](../crates/amda-compiler/src/q4_gemv.rs))**: Added hardware `sdot4`/`sudot4` Wave64 & Wave32 `amda_ggml_mmvq_{w64,w256}_{q4_0,q4_1,q8_0,q4_k,q6_k}`, 2-way/3-way `amda_ggml_mmvq_qkv3_*`, `amda_ggml_rms_norm_q8_1`, `amda_ggml_fattn_combine_q8_1`, **512-thread single-pass FFN `amda_ggml_mmvq_glu_q8_1_q4_0`** (`8` waves × `4` rows), and **FP64 binary-exponentiation + Cody-Waite `amda_ggml_rope_qk_set_rows_v`** across a canonical 6-SKU embedded bundle (`30` AOT HSACO artifacts, `3,067.2 KiB` LZ4).
  - **Whole-Layer Decode CUDA Graph Fusion & Aliasing Analysis ([graph.rs](../crates/amda-runtime/src/graph.rs))**: Upgraded `is_vy_dead_after` with byte-interval liveness tracking + `decode_ggml_fattn_tile_node` (unlocking `amda_ggml_mmvq_glu_q8_1_q4_0` on **24/24** `0.5B` layers and **28/28** `7B` layers), `k_set_rows` `uint3` `ne00`/`ne01` decoding + pooled-KV disjointness in `build_rope_qk_set_rows_v_step` (unlocking `amda_ggml_rope_qk_set_rows_v` on **24/24** `0.5B` layers and **28/28** `7B` layers), and `Q+K+V` de-aliasing via `alt_q_scratch`.
  - **Compute-Blit `DtoH` Staging & KFD Active-Spin ([context.rs](../crates/amda-runtime/src/context.rs), [driver.rs](../crates/amda-cuda/src/driver.rs), [kfd.rs](../crates/amda-hal/src/kfd.rs))**: Added persistent `1 MiB` coherent `USERPTR` `DtohStagingBuf` + `amda_dtod_v4_u32` compute blit for `>= 64 KiB` DtoH transfers (`Context::copy_dtoh_on_stream`, eliminating MI325X SR-IOV SDMA `6.64 ms` stalls) plus 20 ms bounded active-spin (`AMDA_KFD_ACTIVE_SPIN_MS`) in `wait_sdma_internal_fence` and `signal_wait`.
  - **Clang 18–22 `amda-nvcc` Compatibility ([amda_cuda.h](../crates/amda-cuda/include/amda_cuda.h), [clang.rs](../crates/amda-compiler/src/clang.rs))**: Added `-target-sdk-version=12.3`, device-pass `cudaConfigureCall` Sema declaration, and C++ `template<typename T>` `cudaMalloc*` overloads.
- **Verified Exit Gates (Live MI325X `gfx942`, Unmodified `llama.cpp` `build-cuda61`, Zero `/opt/rocm`)**:
  - **`Qwen2.5-0.5B-Instruct Q4_0`**: **`967.21 ± 23.52 tok/s` `tg128`** (**+35.8%** vs. Stock ROCm 10.2 `712.12 ± 2.74`; clears `>= 800`), `957.14 tok/s` `tg64`, **100% byte-for-byte greedy parity vs. CPU (`-ngl 0`)**.
  - **`Qwen2.5-7B-Instruct Q4_0`**: **`364.52 ± 5.79 tok/s` `tg128`** (**+10.1%** vs. Stock ROCm 10.2 `330.99 ± 0.69`; clears `>= 360`), `367.06 tok/s` `tg64`, **100% greedy parity** across deterministic prompts (`"1, 2, 3, 4, 5,"`, `"def fibonacci(n):"`, `"The chemical formula for water is"`).
  - **`7.72 MiB` Core Runtime (`< 20 MiB` PASS)** + `2.93 MiB` optional LLVM Sidecar, clean-room `ldd` audit PASS (zero `/opt/rocm`), Core-Only `amda doctor` HEALTHY, `amda-nvcc` live GPU smoke test **PASS (`AMDA_NVCC_SMOKE_PASS`)**, and zero `v11` `dmesg` GPU faults.

---

### M7 — Hardware INT8-MFMA / WMMA `MMQ`, Subgroup-Repacked `mma.sync`, & CUDA 13.5 / PTX 9.x Parity *(Complete on Live MI325X `gfx942` vs. Stock ROCm 10.2)*
**Goal**: Beat **Stock ROCm 10.2** native `MMQ` quantized prefill (`5,737.92 tok/s` `pp128`, `12,168.72 tok/s` `pp512` on MI325X `llama.cpp 1e98336` `Qwen2.5-7B Q4_0`) by **`>= 1.12×`** while holding all decode leads (`tg128 >= 360` / `>= 800`) and expanding PTX `8.x`/`9.x` & **CUDA 13.5** compatibility.

- **Completed in M7 (Verified Live on AMD Instinct MI325X `gfx942` 256 GiB HBM3E, see [BENCHMARKS.md](BENCHMARKS.md) & [gfx942-20261214-m7.md](hardware_reports/gfx942-20261214-m7.md))**:
  - **Zero-Spill Native INT8-MFMA / WMMA `MMQ v5` Engine ([mmq.rs](../crates/amda-compiler/src/mmq.rs))**: Emits 20 zero-spill, zero-`flat_load` quantized matrix-core kernels across CDNA3 (`v_mfma_i32_16x16x32_i8`) and RDNA3/4 (`v_wmma_i32_16x16x16_iu8`), single-buffered LDS (`15–30 KiB`) with branchless `select`-clamped vector loads + entry zero-tile guard, `(GluT64x64, Q6K)` register-pressure gating, `amda_ggml_mmq_glu_t64x64_*` (`27/27` `7B` layers), `quantize_mmq_q8_1` (`56/56` elided intermediates), Split-K (`cu_count * 2`, `n_chunks >= 64`), and native `amda_ggml_fattn_mfma_f16` (`D=64, 128`); verified **`15/15`** MMQ + Split-K + `ggml_fattn` + **`6/6`** `mma.sync` live hardware accuracy (`max_abs <= 3.9e-3`) on MI325X.
  - **Subgroup-Repacked `mma.sync` → Hardware `MFMA` / `WMMA` ([legalize_sm80.rs](../crates/amda-compiler/src/ptx/legalize_sm80.rs), [ir.rs](../crates/amda-compiler/src/ir.rs))**: Maps `mma.sync.aligned.m16n8k16.{f16,bf16,s8}` / `m16n8k32.s8` directly onto `@llvm.amdgcn.mfma` and `@llvm.amdgcn.wmma` with zero scratch spill (`m7_ptx_mma_sync_lowers_to_hardware_mfma_and_wmma`).
  - **Hazard-Verified Wavefront List Scheduler, AQL Barrier Elision, & 8 MiB Compute-Blit HtoD ([graph.rs](../crates/amda-runtime/src/graph.rs), [context.rs](../crates/amda-runtime/src/context.rs))**: Added `DecodedBinBcastF32` (22–26 arg variadic), `DecodedRmsNormF32MultiRow`, 10/11-arg `quantize_mmq_q8_1`, `ne01_z >= 1` `DecodedFattnTile`, `wavefront_schedule_aql_batch` with `batch_reorder_guards` verified across in-place graph updates, and 8 MiB coherent `USERPTR` compute-blit `copy_htod_on_stream` bypassing SR-IOV SDMA stalls.
  - **CUDA 13.5 ABI & PTX `8.5`–`9.x` Parity ([amda_cuda.h](../crates/amda-cuda/include/amda_cuda.h), [driver.rs](../crates/amda-cuda/src/driver.rs), [lexer.rs](../crates/amda-compiler/src/ptx/lexer.rs))**: Ships `libcudart.so.13`/`libcublas.so.13`/`libcublasLt.so.13` symbol versions, CUDA 13.5 driver/runtime version negotiation, expanded PTX `8.5`–`9.x` parsing, and `6`-SKU `core_builtin.amda-aot` (`36` HSACOs = `3,526.7 KiB` LZ4 built with LLVM 22.1.8) inside **`8.69 MiB` Core Runtime (`< 20 MiB` PASS)**.
  - **Live MI325X vs. Stock ROCm 10.2 (`llama.cpp 1e98336`, `-p 128,512 -n 64,128 -r 5 -ngl 99`)**:
    - **`Qwen2.5-7B-Instruct Q4_0`**: **`6,498.76 ± 1022.65 tok/s` `pp128`** (**+13.3%** vs. `5,737.92`), **`13,958.73 ± 1566.44 tok/s` `pp512`** (**+14.7%** vs. `12,168.72`), **`369.51 ± 9.89 tok/s` `tg64`** (**+11.3%** vs. `332.06`), **`373.28 ± 5.06 tok/s` `tg128`** (**+13.0%** vs. `330.20`).
    - **`Qwen2.5-0.5B-Instruct Q4_0`**: **`979.59 ± 23.74 tok/s` `tg128`** (**+39.5%** vs. `702.19`) and `970.37 tok/s` `tg64`.
    - Greedy parity (`--temp 0 --seed 42 -n 32 -st`) matched CPU (`-ngl 0`) & Stock ROCm 10.2 on both models (`"The capital of France is Paris."`); clean-room `ldd` 0 ROCm deps, Core-Only `amda doctor` HEALTHY, `amda-nvcc` live smoke PASS, 0 new `dmesg` GPU/VM faults.

---

### M8 — 8-Wave Ping-Pong FP16/BF16/FP8 GEMM, Stream-K, & `250+ TFLOP/s` FlashAttention-2 *(Complete on Live MI325X `gfx942` vs. Stock ROCm 10.2)*
**Goal**: Surpass **Stock ROCm 10.2** `hipBLASLt` / `Tensile` on LLM prefill GEMM shapes (`pp512+`) and ROCm Composable Kernel / AOTriton on GQA FlashAttention-2 while closing CUDA 13.5 FP8/BF16 throughput-per-dollar.

- **Completed in M8 (Verified Live on AMD Instinct MI325X `gfx942` 256 GiB HBM3E, see [BENCHMARKS.md](BENCHMARKS.md) & [gfx942-20261214-m8.md](hardware_reports/gfx942-20261214-m8.md))**:
  - **8-Wave `tile256` FP16/BF16/FP8 Matrix Cores & Persistent Stream-K ([tile_m8.rs](../crates/amda-compiler/src/tile_m8.rs), [tile.rs](../crates/amda-compiler/src/tile.rs), [lib.rs](../crates/amda-cublas/src/lib.rs))**: Added `amda_tile256_gemm_{f16,bf16}` (`644.14 TFLOP/s` FP16, `637.72 TFLOP/s` BF16 at `4096³`), native OCP FP8 `amda_tile256_gemm_lt_{e4m3_e4m3,e4m3_e5m2}` (**`1,056.91 TFLOP/s`** `E4M3×E4M3` & **`1,047.12 TFLOP/s`** `E4M3×E5M2`, `0.000000` `-0.0`/subnormal max error), persistent **Stream-K** GEMM (`1.96×`, `1.16×`, `2.72×` speedups over data-parallel on non-square shapes), and `256×128×64` `amda_q4_0_tile256_mfma_gemm` + Split-K mode-2 reduction (`amda_q4_0_splitk_reduce`).
  - **Br=64/128 GQA FlashAttention-2, BF16 FA2, & PagedAttention ([attention.rs](../crates/amda-compiler/src/attention.rs))**: Added `amda_flash_attn_mfma_f16_br64` (**`251.87 TFLOP/s`** on `28Q/4KV, S=2048, D=128`), `amda_flash_attn_mfma_bf16` (`238.38 TFLOP/s`), `amda_flash_attn_paged_f16` (FP16 & FP8 E4M3 KV cache, `max_abs_err <= 4e-5`), and upgraded `amda_ggml_fattn_mfma_f16` to `Br=64, Bc=64, 256` threads, `32 KiB` LDS.
  - **Zero-Stall Graph Scheduling & Instantiation ([context.rs](../crates/amda-runtime/src/context.rs), [graph.rs](../crates/amda-runtime/src/graph.rs), [memory.rs](../crates/amda-runtime/src/memory.rs), [ir.rs](../crates/amda-compiler/src/ir.rs))**: Added `KvWriteHint` disjointness for concurrent `rope(K) || set_rows(V)`, `decode_amda_q4_0_access` concurrent `Q||K||V`/`Gate||Up`, lazy queue flush before promotion, `64K–1M` KFD slab pre-warming, `not_linear_chain` O(1) span fast paths, hoisted `GraphFusionFlags`, `ro_cache` memoization, and `u64` bitmask `detect_readonly_global_ptr_params` inside a **`9.23 MiB`** Layer 1 Core Runtime (`36` embedded HSACOs = `3,729.7 KiB`).
- **Verified Exit Gates (Live MI325X `gfx942`, zero override env vars, zero `/opt/rocm`)**:
  - `c_m8_bench`: **`644.14 TFLOP/s`** `4096³` FP16 (`>= 600`), **`1,056.91 TFLOP/s`** `4096³` FP8 (`>= 1,050`), **`251.87 TFLOP/s`** GQA FA2 (`>= 250`), Stream-K `1.16×–2.72×`, `Accuracy failures: 0`.
  - Unmodified `llama.cpp` (`build-cuda61-cublas`, `-p 128,512 -n 64,128 -r 5 -ngl 99`): **`Qwen2.5-0.5B Q4_0`** hits **`52,352.42 tok/s` `pp512`** (**`1.12×`** ROCm 10.2 `46,943.24`), `17,648.53 tok/s` `pp128`, **`985.96 tok/s` `tg128`**; **`Qwen2.5-7B Q4_0`** hits **`17,709.92 tok/s` `pp512`** (**`1.16×`** ROCm 10.2 `15,324.94`), `7,002.30 tok/s` `pp128`, **`367.45 tok/s` `tg128`**; greedy parity PASS; `0` new `dmesg` faults.

---

### M9 — Direct xGMI4 One-Shot / Two-Shot `amda-nccl` & Fused TP Collectives *(Planned)*
**Goal**: Beat **Stock ROCm 10.2** `RCCL` and match/beat **NVIDIA CUDA 13.5 `NCCL`** single-node NVLink/xGMI scaling on `8× MI300X/MI325X` tensor-parallel LLM inference latency (`<= 10 µs` small/medium `AllReduce`) and bus bandwidth (`>= 360 GB/s` large `AllReduce`).

- **Deliverables**:
  - **Coherent SVM One-Shot (`<= 2 MiB`) & Two-Shot Multimem (`> 2 MiB`) xGMI4 Kernels ([kernels.rs](../crates/amda-nccl/src/kernels.rs), [lib.rs](../crates/amda-nccl/src/lib.rs))**: Single-kernel concurrent 7-peer `global_load_dwordx4` over mapped `AMDKFD_IOC_MAP_MEMORY_TO_GPU` xGMI4 VAs with VRAM hardware atomic epoch barriers (`0` host round-trips, `1–2` xGMI hops vs. `14` ring steps).
  - **In-Graph Fused `GEMM/GEMV + AllReduce + ResidualAdd + RMSNorm` ([graph.rs](../crates/amda-runtime/src/graph.rs))**: Fuse stream-captured TP=2/4/8 projection + `ncclAllReduce` + residual norm sequences into a single dispatch per GPU.
- **Exit Gate (`8× MI300X` `1.536 TiB` xGMI4)**:
  - `256 KiB` 8-GPU `ncclAllReduce` **`<= 10 µs`** (`~2×` faster than `RCCL`) and `128 MiB` `ncclAllReduce` **`>= 360 GB/s` busbw**.

---

## 5. Constraint & Risk Mitigation Summary

| Structural Constraint | Why Naive Clones Fail | AMDA Mitigation Milestone |
| :--- | :--- | :--- |
| **Closed SASS-only `cubin`s** | PTX translators cannot run precompiled `cubin` math kernels | **M2/M3/M5**: Intercept `cublas`/`cublasLt`/NVML ABI + upstream Clang `.cu` / Tile frontend |
| **Wave32 (`NVIDIA`) vs. Wave64 (`CDNA`)** | Wave-32 ballot/shuffle emulation wastes 50% lanes or adds shifts | **M3a**: Native MFMA/Tile IR & native Wave64 library kernels for heavy math (keep Wave32 legalization for compatibility) |
| **Hopper `WGMMA + TMA` vs. `MFMA + LDS`** | 1:1 PTX `mma` lowering stalls without hardware TMA; LLVM scheduler stalls MFMA chains | **M3a/M3b**: Explicit double-buffered LDS + AGPR in M3a, then warp-pipelining / `sched_group_barrier` or optional `hipBLASLt` prefill delegate in M3b |
| **`/dev/kfd` Hangs & CWSR Complexity** | Missing CWSR traps, uncached/coherent domain bugs, ring overwrites, or CPU copies hang/starve silicon | **M1/M2**: Multi-XCC CWSR/EOP sizing, `GTT \| COHERENT \| UNCACHED` control rings, `read_dispatch_id` backpressure, `WAIT_EVENTS`, hardware SDMA engine |
| **NVIDIA CUDA EULA Clause** | Prohibits translating `nvcc` output to non-NVIDIA platforms | **M0/M5**: Strict clean-room open-core stack today + upstream Clang `.cu` / Tile frontend so enterprise workloads bypass `nvcc` |
