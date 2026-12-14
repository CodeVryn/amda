# AMDA Architecture Specification

AMDA is a CUDA-compatible, AMD-native GPU computing stack built from scratch in pure Rust (`std`-only, zero external crate dependencies). Its goal is twofold: deliver zero-ROCm UX (`7.72 MiB` Core), sub-millisecond dispatch, and zero-allowlist AMD SKU coverage today, while beating **Stock ROCm 10.2** on same-GPU throughput/latency and **NVIDIA CUDA 13.5** in TCO / tokens-per-dollar on high-VRAM and high-bandwidth AMD silicon (see [ROADMAP.md](ROADMAP.md)).

---

## 1. The 5-Layer Stack

```text
┌────────────────────────────────────────────────────────────────────────────┐
│ Layer 5: CUDA / cuBLAS / cuBLASLt / NCCL / NVML Shims (7.72 MiB Core Dist) │
│  • libamda_cuda (crates/amda-cuda): 1032B LP64 cudaDeviceProp, zero-copy   │
│    USERPTR/Managed, compute-blit DtoH staging, xGMI P2P, capture & graphs  │
│  • libamda_cublas (crates/amda-cublas): 128x128 MFMA/WMMA GEMM (224 TF/s), │
│    Wave64 GEMV (3.1 TB/s), Native Q4_0 GEMV (1.22 TB/s) & FlashAttention-2 │
│  • libamda_nccl (crates/amda-nccl): Drop-in libnccl.so.2 xGMI collectives  │
│  • libamda_nvml (crates/amda-nvml): KFD drm_render_minor & PCI BDF NVML    │
├────────────────────────────────────────────────────────────────────────────┤
│ Layer 4: Clang .cu/Tile Frontend, Tiered JIT & AOT (crates/amda-compiler)  │
│  • Zero-nvcc upstream Clang 18–22 C++17/20 .cu -> direct AMDGPU ELF/hybrid │
│  • Declarative TileSpec -> MFMA/WMMA & Wave64 2x32->64 PTX warp-packing    │
│  • Native Wave64 mmvq / qkv3 / mmvq_glu_q8_1 / FP64 rope_qk_set_rows_v     │
│  • Embedded (30 AOT / 3,067.2 KiB LZ4) + external .amda-aot bundles        │
│  • Cross-Kernel & Whole-Layer Decode IR Fusion (fusion.rs) + Tier 0/1      │
├────────────────────────────────────────────────────────────────────────────┤
│ Layer 3: AMDGPU HSACO Binary & Metadata Layer (crates/amda-elf)            │
│  • ELF64 ET_DYN / EM_AMDGPU (224) builder & parser (.text, .rodata, .note) │
│  • 64-byte amdhsa_kernel_descriptor_t + MsgPack amdhsa.kernels codec       │
│  • Embedded .amda.ir section for portable JIT & virtual execution          │
├────────────────────────────────────────────────────────────────────────────┤
│ Layer 2: AMD-Native Core Execution Runtime (crates/amda-runtime)           │
│  • Slab VRAM allocator, VMM address/mapping registry, async memory pools   │
│  • Interval vy liveness tracking, pooled-KV disjointness & de-aliasing     │
│  • Batched single-doorbell AQL graphs (2.69 us/node) & in-graph GPU memops │
│  • Compute-blit 1 MiB USERPTR DtoH staging + Tier 0->1 live hot-swap       │
│  • Auto-fusing ExecutionGraph (elementwise, GEMM+Epilogue, whole-layer LLM)│
├────────────────────────────────────────────────────────────────────────────┤
│ Layer 1: Direct Hardware Abstraction Layer (crates/amda-hal)               │
│  • 4096-pkt 64B HSA AQL rings (submit_aql_packets) & hardware SDMA rings   │
│  • Lock-free user-space AQL ring, KFD scratch backing & KfdGpuVaAllocator  │
│  • Live Linux /dev/kfd + DRM renderD*: 1:1 SVM USERPTR zero-copy, signals, │
│    20ms bounded active-spin + AMDKFD_IOC_WAIT_EVENTS & 100MHz timestamps   │
│  • Cross-platform Virtual AMD GPU (MockBackend) for RDNA2/3/3.5/4 & CDNA1–4│
└────────────────────────────────────────────────────────────────────────────┘
                                     │
                                     ▼
               AMD GPUs (RDNA2/3/3.5/4 Wave32 & CDNA1/2/3/4 Wave64)
```

---

## 2. Core Differentiators & Design Pillars

1. **Cross-Boundary IR Fusion (`amda-compiler/src/fusion.rs` + `ExecutionGraph`)**
   - Flows forward register provenance through elementwise PTX kernels, pairs producer stores and consumer loads sharing an intermediate global buffer (`find_fusible_buffer_params`), merges parameter layouts (`pack_fused_kernargs`), bridges the value in an SSA register (`v_bridge`) guarded by `v_prod_wrote`, and compiles a single AQL dispatch packet — eliminating intermediate VRAM/HBM round-trips automatically inside `ExecutionGraph::instantiate_with_compiler` (including graphs captured via `cudaStreamBeginCapture` / `EndCapture`).
2. **Tiered JIT Compilation, Live Code-Object Hot-Swap, & Fast HSACO Cache Hydration**
   - **Tier 0 (`Tier0Fast`)**: Pure-Rust fixed-point divergence analysis (`Uniform` -> SGPR, `Divergent` -> VGPR), linear-scan register allocation, and direct AMDGPU binary ISA emission (`GFX9/10/11/12` `.text` + `.rodata` descriptor) without invoking LLVM.
   - **Tier 1 (`Tier1Optimizing`)**: Escalates hot kernels (`AMDA_PROMOTE_THRESHOLD`), large kernels, CDNA Wave64 warp-emulation kernels, and fused graph pipelines to SSA AMDGPU LLVM IR (`amdgcn-amd-amdhsa`), optionally invoking external `llc`/`ld.lld` when present on host (`AMDA_DISABLE_EXTERNAL_LLVM=1` overrides).
   - **Live Tier 0 -> Tier 1 Hot-Swap & Fast Cache Hydration**: Warm SHA-256 disk cache hits hydrate pre-built HSACO artifacts directly without re-parsing or re-lowering PTX, and hot kernels promoted at runtime seamlessly swap their loaded backend `CodeObjectId` / `KernelHandle` onto live streams while keeping prior dispatches safe.
3. **Hermetic Linux `/dev/kfd` + Interrupt-Driven AQL Execution (`amda-hal/src/kfd.rs`)**
   - Bypasses the multi-layer ROCm stack by opening `/dev/kfd` + `/dev/dri/renderD*` directly, allocating unified SVM GPUVM apertures (`KfdGpuVaAllocator`), patching `amdhsa_kernel_descriptor_t` entry offsets for loaded HSACOs, and ringing hardware AQL queue doorbells.
   - Maps coherent 64-byte `HsaSignalStruct` buffers and a lazy 32 KiB `KFD_SIGNAL_EVENT_LIMIT` event page across all GPUs (`AMDKFD_IOC_MAP_MEMORY_TO_GPU`), pairs a short user-space atomic spin with interrupt-driven `AMDKFD_IOC_WAIT_EVENTS` (48-byte Linux UAPI `KfdEventData` slices bounded by `AMDA_WATCHDOG_MS`), and reads 100 MHz GPU `start_ts`/`end_ts` realtime counters via `signal_timestamps_ns`.
4. **Built-In Correctness & Differential Oracle (`amda-runtime/src/diff.rs` + `amda diff`)**
   - Runs identical PTX modules & host fixtures across Wave32 RDNA (`gfx1100`), APU (`gfx1103`), and Wave64 CDNA (`gfx942`) virtual GPUs (or live hardware vs. `MockBackend`) and validates against CPU reference tolerances down to FP rounding noise.

---

## 3. Crate Dependency Graph

```text
amda-cublas & amda-nccl (standalone C ABIs; resolve host CUDA via dlsym / DispatchTable)
     ▲
     │
amda-cli ──► amda-cuda ──► amda-runtime ──► amda-hal ──► amda-compiler ──► amda-elf
                                                ▲                            ▲
                                                └────── amda-nvml ───────────┘
```

- **`amda-elf`**: ELF64 `EM_AMDGPU` HSACO reader/writer, 64-byte `AmdhsaKernelDescriptor` (`.rodata`), MsgPack `.note` codec.
- **`amda-compiler`**: Zero-`nvcc` upstream Clang C++17/20 `.cu` frontend (`clang.rs`, direct AMDGPU HSACO + hybrid `FATBIN_KIND_AMDGPU_ELF` fatbins), declarative `TileSpec` -> `MFMA`/`WMMA` emitter (`tile.rs`), Wave64 `2×32 → 64` PTX warp-packer (`ir.rs`), native Wave64 `Q4_0` GEMV emitter (`q4_gemv.rs`), LZ4/DEFLATE/Zstd fatbin unpacker, cross-kernel IR fusion pass, LZ4 `.amda-aot` bundle codec (`aot.rs`), Tier 0 native `GFX9/10/11/12` ISA emitter, and Tier 1 LLVM IR emitter + Sidecar auto-discovery.
- **`amda-hal`**: `DeviceBackend` trait (`register_userptr`, `can_access_peer`, `enable_peer_access`, `copy_peer`, `signal_timestamps_ns`), 64-byte AQL packet codecs/ring, complete Linux `/dev/kfd` backend (sysfs `io_links` xGMI/PCIe topology discovery, cross-GPU `AMDKFD_IOC_MAP_MEMORY_TO_GPU` peer BO mapping, 1:1 SVM `USERPTR`, 100 MHz `ENABLE_PROFILING` CP timestamps, and interrupt-driven `AMDKFD_IOC_WAIT_EVENTS`), and multi-GPU `MockBackend` (`AMDA_MOCK_DEVICES=N`).
- **`amda-runtime`**: Caching slab allocator, zero-copy `USERPTR` registry, multi-device P2P `copy_peer`, Wave64 `[32, 1, 1] -> [64, 1, 1]` dynamic warp-pack dispatch, VMM reservation & mapping registry, async memory pools, streams, stream capture & graph exec updates, auto-fusing `ExecutionGraph`, differential oracle, and real-time 100 MHz KFD signal profiler + Chrome Trace exporter (`trace.rs`).
- **`amda-cuda`**: `libamda_cuda` Driver + Runtime + `nvcc`/Clang fatbin registration C ABI (`1032`-byte LP64 `cudaDeviceProp`, `*Peer*` multi-GPU P2P APIs, zero-copy `USERPTR`/`Managed`, stream capture, VMM, async pools, clean-room device header [amda_cuda_device.h](../crates/amda-cuda/include/amda_cuda_device.h)).
- **`amda-cublas`**: `libamda_cublas` / `libcublasLt` BLAS C ABI (`cublasSgemm`, `cublasHgemm`, `cublasGemmEx`, batched GEMMs, `cublasLtMatmul`, `amdaFlashAttentionF16`, and `amdaGemvQ4_0F32`) backed by CDNA MFMA, RDNA3/3.5/4 WMMA, native Wave64 `Q4_0` GEMV, and portable PTX kernels.
- **`amda-nccl`**: `libamda_nccl` (`@@libnccl.so.2` GNU `.symver`, NCCL 2.21.5 C ABI) multi-GPU intra-node xGMI/PCIe collective & P2P library (`ncclCommInitRank`, `ncclCommInitAll`, `ncclGroupStart`/`End`, `ncclAllReduce`, `ncclBroadcast`, `ncclReduce`, `ncclAllGather`, `ncclReduceScatter`, `ncclSend`/`Recv`) executing GPU reduction/scaling kernels over `dlsym` / `NcclCudaDispatchTable`.
- **`amda-nvml`**: `libamda_nvml` NVML telemetry C ABI using pure sysfs KFD `drm_render_minor` topology (`discover_kfd_topology_devices`, never acquiring a `/dev/kfd` DRM VM) and real `PCI_SLOT_NAME` BDF resolution.
- **`amda-cli`**: CLI tool (`info`, `doctor`, `cc`, `profile`, `compile`, `bundle`, `demo`, `diff`, `bench`).

---

## 4. Milestone Status & Roadmap

- **M0 — Foundation & Stage 0 Toolchain Validation (Complete)**: Pure-Rust 8-crate stack, HSACO ELF64/MsgPack codec, LZ4 fatbin codec, Tier 0 native AMDGPU ISA + verifier, Tier 1 SSA LLVM IR + Stage 0 `opt`/`llc`/`ld.lld` verification, cross-kernel IR fusion (`fusion.rs`) + auto-fusing `ExecutionGraph`, `amda diff` & `amda bench`, and C99 Mini-LLM MVP (`examples/c_llama_mvp.c`).
- **M1 — Stage 1 Physical Silicon Bringup (Complete on Live MI325X `gfx942`)**: Exact multi-XCC CWSR/debugger/control-stack sizing (`compute_kfd_queue_sizes_from_props`), `nodes/<N>/gpu_id` + `mem_banks` 256 GiB HBM3E discovery, `KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE` AQL rings for CDNA3 `CPF`/`UTCL2` packet fetch, process-singleton `SharedKfdBackend`, interrupt-driven `AMDKFD_IOC_WAIT_EVENTS`, sysfs-decoupled NVML, and full Stage 1 + 26/26 live `/dev/kfd` integration verification (`4.77 µs` pre-baked AQL graph launch, `1.97x` fused elementwise GPU speedup, zero `amdgpu` page faults).
- **M2 — Binary Drop-In Parity, Hardware SDMA Engine, & `llama.cpp` GGUF Bringup (Complete on Live MI325X `gfx942`)**: Exact `1032`-byte LP64 `cudaDeviceProp`, GNU ELF `.symver` (`@@libcudart.so.12`, `@@libcublas.so.12`, `@@libcublasLt.so.12`), stream capture & CUDA 12 `cudaGraphInstantiate` / `cudaGraphExecUpdate`, static activation lifetime aliasing, Driver VMM (`cuMemAddressReserve`/`cuMemMap`), `cublasStrsmBatched` + `cublasLtMatmul`, hardware `KFD_IOC_QUEUE_TYPE_SDMA` DMA rings (`21.95 GB/s` H2D, `57.60 GB/s` zero-CPU-bounce D2D), KFD queue scratch backing (`AMDKFD_IOC_SET_SCRATCH_BACKING_VA`), pure-Rust LZ4/DEFLATE/Zlib/Gzip/Zstd fatbin unpacking, and **152/152** `ggml-cuda` fatbins verified running unmodified upstream `llama.cpp` (`Qwen2.5-7B-Instruct Q4_0` at **110.8 tok/s** and `Qwen2.5-0.5B-Instruct Q4_0` at **186.6 tok/s** with 100% greedy CPU parity).
- **M3a — Matrix-Core GEMM, FP8 `cublasLt`, `sm_80` Legalization, & Stock ROCm Baseline (Complete on Live MI300X/MI325X `gfx942`)**: Double-buffered CDNA MFMA Tile GEMM & FP8 (`E4M3`/`E5M2`) `cublasLt` module with scales and fused `BIAS`/`RELU`/`GELU` epilogues (**35.7 TFLOP/s** FP16, **36.2 TFLOP/s** FP8+`GELU_BIAS` in [tile.rs](../crates/amda-compiler/src/tile.rs)), LDS-tiled SIMT GEMM + warp-per-row GEMV ([fast_kernels.rs](../crates/amda-cublas/src/fast_kernels.rs)), `sm_80` `cp.async`/`ldmatrix`/`mma.sync` legalization ([legalize_sm80.rs](../crates/amda-compiler/src/ptx/legalize_sm80.rs)), hardware `dp4a` (`v_dot4c_i32_i8` / `v_dot4_u32_u8` / `v_dot4_i32_iu8`), 3+ stage elementwise chain fusion, asynchronous eager dispatch ([launch.rs](../crates/amda-runtime/src/launch.rs)), **1.68–1.79 TB/s** multi-XCD compute `DtoD`, and head-to-head `llama.cpp` benchmarking on MI300X (`Qwen2.5-7B Q4_0` at **987 tok/s** `pp128` / **1,787 tok/s** `pp512` / **146.2 tok/s** `tg128` — **50%** of stock ROCm `hipBLAS` with zero `/opt/rocm`).
- **M3b — `128×128` Vectorized MFMA, Wave64 GEMV, GQA FlashAttention-2, Batched AQL Graphs, & GEMM+Epilogue Fusion (Complete on Live MI300X `gfx942`)**: Vectorized `128×128×32` 4-wave & `64×64×32` MFMA tiles (**196.9 TFLOP/s** FP16, **87.1 TFLOP/s** FP8+`GELU_BIAS`), native Wave64 FP16/BF16 GEMV (**3.12 TB/s** HBM3), `amdaFlashAttentionF16` (**91.0 TFLOP/s** GQA prefill + `64 µs` split-KV decode in [attention.rs](../crates/amda-compiler/src/attention.rs)), single-doorbell `4096`-packet AQL graph dispatch (**`2.69 µs/node`** + in-graph GPU `DtoD`/`Memset`), automatic GEMM+`Bias`/`ReLU` CUDA Graph fusion (**120.6 TFLOP/s**), hardware `v_perm_b32`/`v_bfe`/DPP/`ds_swizzle_b32`, and `llama.cpp` `pp128` prefill **beating stock ROCm 7.2 `hipBLAS`** (**120.2%** on `Qwen2.5-7B Q4_0` at **2,392 tok/s**, **102.5%** on `0.5B` at **7,427 tok/s**) over bare `/dev/kfd`.
- **M4 — Zero-Allowlist Multi-SKU Distribution (`RDNA3/4` & `128 GB Strix Halo`) (Complete)**: Full multi-SKU ISA coverage across CDNA1–4 (`gfx908`/`90a`/`942`/`950`), RDNA2 (`gfx1030`), RDNA3/3.5 (`gfx1100`–`1103`, `gfx1150`, **`gfx1151` 128 GB Strix Halo**), and RDNA4 (`gfx1200`/`1201` including GFX12 96-bit `VFLAT`); RDNA3/3.5/4 Wave32 `WMMA` Matrix-Core Tile GEMM, FP8 `cublasLt`, & GQA FlashAttention-2 with zero spilling; true zero-copy `KFD_IOC_ALLOC_MEM_FLAGS_USERPTR` (`cudaHostAlloc`/`cudaHostRegister`/`cudaMallocManaged`, **`70.72 GB/s` / `6.02×` speedup**); and two-layer packaging ([package_release.sh](../scripts/package_release.sh)) delivering a **`5.79 MiB` Core Runtime** (`24` embedded multi-SKU LZ4 AOT HSACO modules = `288` kernels + `amda bundle`, **zero `/opt/rocm`**, **zero `llc`**) verified running `c_m4_unified_bench` (**223.6 TFLOP/s** `4096³` `Hgemm`, **100.1 TFLOP/s** FA2) and unmodified upstream `llama.cpp` (`56354d9`, **2,614.5 tok/s** `pp128` / **4,464.4 tok/s** `pp512` / **152.7 tok/s** `tg128` on `Qwen2.5-7B Q4_0`) with `AMDA_DISABLE_EXTERNAL_LLVM=1`.
- **M5 — Upstream Clang `.cu`/Tile Frontend, Wave64 Quantized Warp-Packing, Multi-GPU xGMI `amda-nccl`, & Open-Core Boundary (Complete on Live MI300X `gfx942` & `8× MI300X` Cluster Topology)**: Zero-`nvcc` upstream Clang C++17/20 `.cu` frontend (`amda cc` / `scripts/amda-nvcc`, 100% PTX-free `--mode=amdgpu` & multi-SKU `--mode=hybrid` fatbins with zero implicit kernarg overhead), declarative `TileSpec` -> `MFMA`/`WMMA` lowering, automatic Wave64 `2×32 → 64` PTX warp-packing (**`1.22×` faster** on live MI300X) + native Wave64 `amdaGemvQ4_0F32` (**`7.76 µs` / `1,220.5 GB/s`, `3.17×` faster**), KFD `io_links` xGMI P2P + 9th crate `amda-nccl` (`libnccl.so.2`), 100 MHz KFD CP signal-timestamped `amda profile` + Chrome Trace JSON (**`122/122` HW-timed**), `amda doctor`, **`6.12 MiB`** all-4-cdylib Core Runtime package, and [OPEN_CORE.md](OPEN_CORE.md).
- **M6 — LLM Token Decode & Whole-Layer Graph Fusion Dominance (Complete on Live MI325X `gfx942` vs. Stock ROCm 10.2)**: Native Wave64/Wave32 quantized `mmvq`, horizontal `Q+K+V` (`qkv3`), `amda_ggml_fattn_combine_q8_1`, 512-thread `amda_ggml_mmvq_glu_q8_1_q4_0`, FP64 Cody-Waite `amda_ggml_rope_qk_set_rows_v`, compute-blit `USERPTR` DtoH staging, Clang 18–22 `amda-nvcc`, **`7.72 MiB` Core Runtime**, beating **Stock ROCm 10.2** on decode (`967.21 tok/s` `0.5B` [**+35.8%**], `364.52 tok/s` `7B` [**+10.1%**]).
- **M7 — Native INT8-MFMA / WMMA `MMQ`, Wavefront Scheduling, & CUDA 13.5 / PTX 9.x Parity (Complete on Live MI325X `gfx942` vs. Stock ROCm 10.2)**: 20 zero-spill native INT8 `MMQ v5` kernels ([mmq.rs](../crates/amda-compiler/src/mmq.rs)) with branchless vector loads, Split-K, `amda_ggml_mmq_glu_t64x64_*` (`27/27` `7B` layers), `56/56` elided `quantize_mmq_q8_1`, native `amda_ggml_fattn_mfma_f16`, subgroup-repacked `mma.sync`, Hazard-Verified Wavefront List Scheduler + AQL barrier elision ([graph.rs](../crates/amda-runtime/src/graph.rs)), 8 MiB `copy_htod_on_stream` compute-blit, CUDA 13.5 (`libcudart.so.13`/`libcublas.so.13`) + PTX `8.5–9.x`, **`8.69 MiB` Core Runtime** (`36` AOT HSACOs = `3,526.7 KiB` LZ4), and unmodified upstream `llama.cpp` (`1e98336`) **beating Stock ROCm 10.2 (`build-hip`)** on both `Qwen2.5-7B Q4_0` prefill and decode (**`6,498.76 tok/s` `pp128`** [**+13.3%**], **`13,958.73 tok/s` `pp512`** [**+14.7%**], **`373.28 tok/s` `tg128`** [**+13.0%**], and **`979.59 tok/s` `tg128`** [**+39.5%**] on `0.5B Q4_0`).
- **M8 — 8-Wave `tile256` FP16/BF16/FP8 GEMM, Persistent Stream-K, & `251+ TFLOP/s` FlashAttention-2 (Complete on Live MI325X `gfx942` vs. Stock ROCm 10.2)**: Added `tile256` 8-wave ping-pong FP16 (**`644.14 TFLOP/s`**), BF16 (**`637.72 TFLOP/s`**), and native OCP FP8 `E4M3×E4M3` (**`1,056.91 TFLOP/s`**, `0.000000` subnormal error) / `E4M3×E5M2` (`1,047.12 TFLOP/s`), persistent Stream-K GEMM (`1.16×–2.72×` over data-parallel) & `256×128×64` `amda_q4_0_tile256_mfma_gemm` ([tile_m8.rs](../crates/amda-compiler/src/tile_m8.rs), [amda-cublas](../crates/amda-cublas/src/lib.rs)), `Br=64/128` GQA FlashAttention-2 (**`251.87 TFLOP/s`** F16, `238.38 TFLOP/s` BF16, `Br=64` `amda_ggml_fattn_mfma_f16`, PagedAttention FP16/FP8 KV in [attention.rs](../crates/amda-compiler/src/attention.rs)), lazy promotion flush & `64K–1M` KFD slab pre-warming ([context.rs](../crates/amda-runtime/src/context.rs)), `KvWriteHint` `rope(K) || set_rows(V)`, native `Q4_0` wavefront scheduling, `not_linear_chain` O(1) fast paths, `GraphFusionFlags` & `ro_cache` ([graph.rs](../crates/amda-runtime/src/graph.rs)), and `u64` bitmask `detect_readonly_global_ptr_params` ([ir.rs](../crates/amda-compiler/src/ir.rs)) inside a **`9.23 MiB` Core Runtime** (`36` AOT HSACOs = `3,729.7 KiB`). On live MI325X, unmodified `llama.cpp` beats Stock ROCm 10.2 on **both** `0.5B` (**`52,352.42 tok/s` `pp512`** [**`1.12×`**], **`985.96 tok/s` `tg128`**) and `7B` (**`17,709.92 tok/s` `pp512`** [**`1.16×`**], **`367.45 tok/s` `tg128`**). Phase II (`M9`) now targets `<= 10 µs` xGMI4 collectives. See [ROADMAP.md](ROADMAP.md) and [BENCHMARKS.md](BENCHMARKS.md).
