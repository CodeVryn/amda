# AMDA Open-Core Architecture & Boundary

AMDA follows a transparent **Open-Core** model designed for maximum developer adoption on single-node AMD workstations, APUs, and 8-GPU Instinct servers while providing a clean extension boundary for multi-node datacenter fleet operations.

---

## 1. Apache-2.0 Open Core (This Repository — 100% Free & Open Source)

Everything required to compile, run, debug, profile, and deploy unmodified CUDA, cuBLAS, cuBLASLt, NCCL, and NVML workloads on single-GPU and single-node multi-GPU AMD hardware lives in this repository under the permissive **Apache-2.0** license (`std`-only Rust, zero proprietary dependencies, zero `/opt/rocm` userspace requirement):

| Subsystem | Crates & Artifacts | Scope in Apache-2.0 Open Core |
|---|---|---|
| **AMDGPU ELF64 & MsgPack Codec** | [`crates/amda-elf`](../crates/amda-elf) | Pure-Rust Code Object v5 HSACO builder/parser across CDNA (`gfx908`, `gfx90a`, `gfx942`, `gfx950`) and RDNA (`gfx1030`, `gfx1100`–`gfx1151`, `gfx1200`–`gfx1201`). |
| **Tiered PTX, Tile IR, `.s` GEMM, & Clang `.cu` Compiler** | [`crates/amda-compiler`](../crates/amda-compiler), `amda cc`, [`scripts/amda-nvcc`](../scripts/amda-nvcc) | Fatbin unpacking (LZ4/Zstd/Zlib/Gzip + hybrid `FATBIN_KIND_AMDGPU_ELF`), PTX 7.x–9.x parser, Tier 0 zero-LLVM native AMDGPU ISA backend, Tier 1 LLVM IR + Matrix-Core `MFMA`/`WMMA` Tile IR + `tile256`/Stream-K + 6-shape 8-wave `.s` CDNA3 GEMM/FP8/Split-K + FlashAttention-2, zero-spill INT8-MFMA/WMMA `MMQ`, native Wave64 quantized `mmvq` / whole-layer decode fusion + structural GGML IR matcher, direct xGMI4 One-Shot/Two-Shot/TP-fused collectives, embedded `42`-HSACO LZ4 `.amda-aot` bundle (`4,286.7 KiB`), and zero-`nvcc` upstream Clang 18–22 C++17/20 `.cu` compilation. |
| **Direct `/dev/kfd` HAL & Virtual AMD GPU** | [`crates/amda-hal`](../crates/amda-hal) | Direct Linux `/dev/kfd` + `/dev/dri/renderD*` ioctls, 64-byte HSA AQL user-mode queues & doorbells, `2 MiB` PDE-isolated queue `ptrs_alloc` + shared per-device KFD scratch, SDMA DMA copy rings, `USERPTR` zero-copy SVM, intra-node Infinity Fabric xGMI (`type 11`) & PCIe (`type 2`) coherent peer VRAM mapping, and deterministic 1–64 GPU `MockBackend`. |
| **Core Runtime, VMM, Graphs & Profiler** | [`crates/amda-runtime`](../crates/amda-runtime) | Caching VRAM slab allocator, CUDA VMM (`cuMemCreate`/`cuMemMap`), queue pooling (`free_queues`), Hazard-Verified Wavefront List Scheduler, AQL-batched CUDA Graph capture/instantiation/update + activation-aliasing planner + TP collective fusion, signal watchdog quarantine, and 100 MHz KFD hardware-timestamped profiler (`amda profile` Chrome Trace JSON). |
| **Drop-In CUDA / cuBLAS / NCCL / NVML Shims** | [`crates/amda-cuda`](../crates/amda-cuda), [`crates/amda-cublas`](../crates/amda-cublas), [`crates/amda-nccl`](../crates/amda-nccl), [`crates/amda-nvml`](../crates/amda-nvml) | Binary-compatible `libcuda.so.1`, `libcudart.so.12`/`.13`, `libcublas.so.12`/`.13`, `libcublasLt.so.12`/`.13`, `libnccl.so.2` (intra-node 1–8+ GPU xGMI4 One-Shot/Two-Shot collectives & P2P), and `libnvidia-ml.so.1` (`hwmon` telemetry), packaged in **`10.04 MiB` (`amda-core`, `<20 MiB` gate)** targeting full **ROCm 10.2** & **CUDA 13.5** workload displacement. |
| **Diagnostics & CLI** | [`crates/amda-cli`](../crates/amda-cli) | `amda info`, `amda doctor`, `amda profile`, `amda cc`, `amda compile`, `amda bundle`, `amda demo`, `amda diff`, and `amda bench`. |

### Open-Core Guarantees
1. **No crippled single-node performance**: All single-GPU and single-node multi-GPU (`1..=8+` GPUs over xGMI/PCIe) compute kernels (`MFMA`/`WMMA` Tile GEMM, FP8 `e4m3`/`e5m2` `cublasLt`, FlashAttention-2, Wave64 `Q4_0` GEMV, `USERPTR` zero-copy, intra-node `amda-nccl`) are permanently Apache-2.0.
2. **Clean-room IP provenance**: Zero NVIDIA CUDA Toolkit headers/libraries, zero `nvcc` compiler invocations, and zero `/opt/rocm` userspace libraries — eliminating both NVIDIA `nvcc` EULA output restrictions and multi-gigabyte ROCm container bloat.
3. **Stable plugin seams**: `DeviceBackend` (`crates/amda-hal/src/backend.rs`), `NcclCudaDispatchTable` (`crates/amda-nccl/src/lib.rs`), and `.amda-aot` external pack discovery (`AMDA_AOT_BUNDLE`) form clean trait/C-ABI boundaries so external modules never require forking `amda-core`.

---

## 2. Enterprise / Fleet Layer Boundary (Out-of-Tree Commercial Extensions)

Organizations operating multi-rack AMD Instinct clusters (`16..=4,096+` GPUs) layer commercial fleet capabilities cleanly on top of `amda-core` without altering single-node developer workflows:

| Enterprise Capability | Integration Seam over Apache-2.0 Core |
|---|---|
| **Inter-Node RDMA Collectives (RoCEv2 / InfiniBand)** | Extends `libamda_nccl` (`ncclCommInitRank` across multi-host `ncclUniqueId`s) with GPUDirect RDMA `dmabuf` registration over Broadcom Thor-2 / Pollara 400GbE RoCEv2 and ConnectX NICs, composing with Open-Core xGMI intra-node rings via hierarchical PXN/rail trees. |
| **Kubernetes Device Plugin, DRA & Multi-Tenant Partitioning** | Exposes MI300X/MI325X/MI350X compute/memory partition profiles (`SPX`/`CPX`, `NPS1`/`NPS4`), CWSR QoS quotas, and automatic pod-level `amda-core` volume injection without host ROCm installation. |
| **Fleet Telemetry, RAS & Automated XCC Quarantine** | Streams `amda-nvml` + `amda doctor` ECC/XGMI/thermal counters and KFD watchdog hang telemetry to Prometheus / OpenTelemetry, cordoning degraded GPU nodes automatically before distributed training jobs stall. |
| **Signed Pre-Compiled Enterprise `.amda-aot` Packs & FIPS Compliance** | Distributes cryptographically signed, SKU-pinned `.amda-aot` kernel packs (`AMDA_AOT_BUNDLE`) for air-gapped environments where runtime JIT compilers (`AMDA_DISABLE_EXTERNAL_LLVM=1`) are prohibited by security policy. |
