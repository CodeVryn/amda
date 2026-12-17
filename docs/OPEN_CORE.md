# Open-core licensing boundary

Everything needed to compile, run, debug, profile, and deploy unmodified CUDA, cuBLAS, cuBLASLt, NCCL, and NVML workloads on single-GPU and single-node multi-GPU AMD hardware lives in this repository under Apache-2.0. Out-of-tree commercial extensions cover multi-rack datacenter orchestration and inter-node RDMA.

## 1. What ships under Apache-2.0 (this repository)

All crates in this workspace are free and open source under Apache-2.0, written in `std`-only Rust with no proprietary dependencies and no `/opt/rocm` userspace requirement:

| Subsystem | Crates and tools | Included in Apache-2.0 core |
|---|---|---|
| AMDGPU ELF64 & MsgPack codec | [`crates/amda-elf`](../crates/amda-elf) | Pure-Rust Code Object v5 HSACO builder and parser for CDNA (`gfx908`, `gfx90a`, `gfx942`, `gfx950`) and RDNA (`gfx1030`, `gfx1100`–`gfx1151`, `gfx1200`–`gfx1201`). |
| Tiered PTX, Tile IR, `.s` GEMM, & Clang `.cu` compiler | [`crates/amda-compiler`](../crates/amda-compiler), `amda cc`, [`scripts/amda-nvcc`](../scripts/amda-nvcc) | Fatbin unpacking (LZ4/Zstd/Zlib/Gzip and hybrid `FATBIN_KIND_AMDGPU_ELF`), PTX 7.x–9.x parser, Tier 0 zero-LLVM native AMDGPU ISA backend, Tier 1 LLVM IR, `MFMA`/`WMMA` Tile IR, `tile256`/Stream-K, 6-shape 8-wave `.s` CDNA3 GEMM/FP8/Split-K, and FlashAttention-2. Also includes zero-spill INT8-MFMA/WMMA `MMQ`, Wave64 quantized `mmvq` / MoE / K-quant / GDN hybrid-attention, whole-layer decode fusion, structural GGML IR matching, xGMI4 One-Shot/Two-Shot/TP-fused collectives, the embedded `42`-HSACO LZ4 `.amda-aot` bundle (`5,984.6 KiB`), and zero-`nvcc` upstream Clang 18–22 C++17/20 `.cu` / M10 `NVRTC` compilation. |
| Direct `/dev/kfd` HAL & virtual AMD GPU | [`crates/amda-hal`](../crates/amda-hal) | Linux `/dev/kfd` and `/dev/dri/renderD*` ioctls, 64-byte HSA AQL user-mode queues and doorbells, `2 MiB` PDE-isolated queue `ptrs_alloc` with shared per-device KFD scratch, SDMA DMA copy rings, `USERPTR` zero-copy SVM, intra-node Infinity Fabric xGMI (`type 11`) and PCIe (`type 2`) coherent peer VRAM mapping, and deterministic 1–64 GPU `MockBackend`. |
| Core runtime, VMM, graphs, & profiler | [`crates/amda-runtime`](../crates/amda-runtime) | Caching VRAM slab allocator, CUDA VMM (`cuMemCreate`/`cuMemMap`), queue pooling (`free_queues`), hazard-verified wavefront list scheduler, AQL-batched CUDA Graph capture/instantiation/update with activation aliasing and TP collective fusion, signal watchdog quarantine, and 100 MHz KFD hardware-timestamped profiler (`amda profile` Chrome Trace JSON). |
| Drop-in CUDA / cuBLAS / NCCL / NVML shims | [`crates/amda-cuda`](../crates/amda-cuda), [`crates/amda-cublas`](../crates/amda-cublas), [`crates/amda-nccl`](../crates/amda-nccl), [`crates/amda-nvml`](../crates/amda-nvml) | Binary-compatible `libcuda.so.1`, `libcudart.so.12`/`.13`, `libcublas.so.12`/`.13`, `libcublasLt.so.12`/`.13`, `libnccl.so.2` (intra-node 1–8+ GPU xGMI4 One-Shot/Two-Shot collectives and P2P), `libnvidia-ml.so.1` (`hwmon` telemetry), and planned M10 single-node PyTorch/Triton/vLLM shims (`libnvrtc`, Philox `libcurand`, SDPA `libcudnn`), packaged in a `12.25–13.07 MiB` tarball or `7.02 MiB` `.deb`. |
| Diagnostics & CLI | [`crates/amda-cli`](../crates/amda-cli) | `amda info`, `amda doctor`, `amda profile`, `amda cc`, `amda compile`, `amda bundle`, `amda demo`, `amda diff`, and `amda bench`. |

### Open-core commitments

Single-node performance is never throttled or paywalled. Every single-GPU and single-node multi-GPU (`1..=8+` GPUs over xGMI or PCIe) kernel in AMDA (`MFMA`/`WMMA` Tile GEMM, `.s` GEMMs, FP8 `e4m3`/`e5m2` `cublasLt`, FlashAttention-2, Wave64 `Q4_0` GEMV, `USERPTR` zero-copy, intra-node `amda-nccl`) ships under Apache-2.0.

The codebase contains zero NVIDIA CUDA Toolkit headers or libraries, makes zero `nvcc` calls, and links zero `/opt/rocm` userspace libraries, avoiding both `nvcc` EULA output clauses and multi-gigabyte ROCm container images. Extension points use stable traits and C ABIs (`DeviceBackend` in `crates/amda-hal/src/backend.rs`, `NcclCudaDispatchTable` in `crates/amda-nccl/src/lib.rs`, and `.amda-aot` pack discovery via `AMDA_AOT_BUNDLE`) so external modules don't have to fork `amda-core`.

## 2. Out-of-tree fleet extensions

Organizations running multi-rack AMD Instinct clusters (`16..=4,096+` GPUs) plug commercial fleet modules into `amda-core` across those boundaries:

| Fleet capability | How it hooks into Apache-2.0 core |
|---|---|
| Inter-node RDMA collectives (RoCEv2 / InfiniBand) | Extends `libamda_nccl` (`ncclCommInitRank` across multi-host `ncclUniqueId`s) with GPUDirect RDMA `dmabuf` registration over Broadcom Thor-2 / Pollara 400GbE RoCEv2 and ConnectX NICs, composing with open-core xGMI intra-node rings through hierarchical PXN/rail trees. |
| Kubernetes device plugin, DRA, & multi-tenant partitioning | Exposes MI300X/MI325X/MI350X compute and memory partition profiles (`SPX`/`CPX`, `NPS1`/`NPS4`), CWSR QoS quotas, and pod-level `amda-core` volume mounts without installing ROCm on the host. |
| Fleet telemetry, RAS, & XCC quarantine | Feeds `amda-nvml`, `amda doctor` ECC/xGMI/thermal counters, and KFD watchdog hang events into Prometheus and OpenTelemetry, and cordons degraded GPU nodes before distributed training jobs stall. |
| Signed `.amda-aot` packs & FIPS builds | Ships cryptographically signed, SKU-pinned `.amda-aot` kernel bundles (`AMDA_AOT_BUNDLE`) for air-gapped clusters where runtime JIT compilers (`AMDA_DISABLE_EXTERNAL_LLVM=1`) are disallowed by policy. |
