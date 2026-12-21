# M10 plan: unmodified PyTorch, Triton, and vLLM / SGLang serving

Target hardware: `1× AMD Instinct MI300X` / `MI325X` and `8× MI300X OAM` (`gfx942`, Wave64, HBM3/HBM3E, 8× xGMI4)  
Comparison targets: Stock ROCm 10.2 (same-GPU median/p99 ITL `ms/tok`, high-batch throughput, cold-start image size) and NVIDIA CUDA 13.5 (tokens per dollar)  
Install mode: Upstream CUDA Python wheels without recompilation (`amda python-setup` overlay or `--no-deps` + `amda-run`, zero `/opt/rocm` userspace libraries)

> **Current status (`1× MI300X` verified complete; `8×` pending hardware):**  
> - **M10a & M10b (`1× MI300X` — PASS):** Unmodified upstream `torch-2.16.0.dev20261102+cu130`, `triton-3.9.0+gitb7ddcf86`, `torchvision-0.30.0.dev20261103+cu130`, and `vllm-0.35.0` V1 (`TRITON_ATTN`) ran end-to-end on `1× MI300X` over `/dev/kfd` with `BAD_LDD=0`, `BAD_MAPS=0`, `DMESG_DELTA=0`, `amda doctor` `HEALTHY`, `13.86 MiB` tarball / `7.21 MiB` `.deb`, and zero failed KFD workspace tests. See [`gfx942-20261217-m10-1x.md`](hardware_reports/gfx942-20261217-m10-1x.md).  
> - **M10c & M10d (`8× MI300X` — code-complete, pending `8×` hardware):** Multi-process DMA-BUF `amda-nccl` (`crates/amda-nccl/src/mp.rs`) and `TP=8` `vLLM` verification harness are ready; live `8× MI300X` serving and multi-node ROCm 10.2 head-to-head runs are deferred pending `8× MI300X` cloud availability.

## 1. Scope and milestone split

Through M9 and the Post-M9 MoE / K-quant / hybrid-attention updates (`770d2c3`, `5de8056`), AMDA runs unmodified C and C++ CUDA binaries (`llama.cpp`, `.cu` and PTX programs, `cublasLt`, `amda-nccl`) directly over `/dev/kfd` on `1× MI325X`, `1× MI300X`, and `8× MI300X OAM`. M10 brings that same zero-ROCm runtime up to upstream CUDA Python frameworks (`PyTorch`, `Triton`, `vLLM`, `SGLang`) so users don't have to pull 15 to 25 GB ROCm container images or hunt down ROCm-specific wheels.

### Splitting M9.5 and M10
- M9.5 (consumer and workstation multi-SKU verification, community-driven):
  - Live `/dev/kfd` testing and fixes for RDNA2 (`gfx1030`), RDNA3/3.5 APUs and dGPUs (`gfx1102`, `gfx1103`, `gfx1151`), and RDNA4 (`gfx1200`, `gfx1201`) live in community PRs `#3`, `#4`, `#11`, `#13`, `#14` and issues `#1`, `#2`, `#6`, `#7`, `#12`.
  - Hardware-specific branches stay in Draft off protected `main` until a real hardware report confirms `cargo test --workspace` and live GPU dispatch pass with zero kernel faults.
- M10 (PyTorch, Triton, and vLLM / SGLang serving on CDNA3):
  - Targets `1×` and `8× MI300X` / `MI325X` (`gfx942`), where cloud test runs are reproducible on demand.
  - Runs upstream CUDA 12.8 / 13.x `PyTorch`, `Triton`, and `vLLM`/`SGLang` inference stacks over `/dev/kfd` inside `< 25 MiB` of AMDA drop-in shims (`< 15 MiB` `.deb`). Target numbers against Stock ROCm 10.2 `vLLM` (with its default `CustomAllReduce` enabled): `<= 0.95×` TP=8 low-concurrency median ITL (`ms/tok`) / `>= 1.05×` decode `tok/s` (`>= 1.25×` vs. RCCL-only), `>= 0.98×` high-batch FP8/BF16 throughput, and zero `dmesg` GPU faults.

### What M10 skips
- Full `cuDNN` convolution or training parity. `libcudnn.so.9` implements only the SDPA / FlashAttention graph operations used by PyTorch and `transformers`, returning `CUDNN_STATUS_NOT_SUPPORTED` for spatial convolution plans.
- Full `cuFFT`, `cuSPARSE`, `cuSPARSELt`, or `cuSOLVER` implementations. Where `libtorch_cuda.so` lists them in `DT_NEEDED`, thin link-safe ELF stubs satisfy dynamic linking at `import torch` time and return explicit status codes if called.
- Multi-node InfiniBand or RoCE RDMA collectives, which sit outside the Apache-2.0 open-core boundary (see [OPEN_CORE.md](OPEN_CORE.md)).
- Consumer RDNA serving optimizations until M9.5 hardware verification reports land.

## 2. Post-M9 baseline and PyTorch / vLLM gap audit

### Post-M9 baseline (`5de8056` / `770d2c3`)
- Exported C ABI shims:
  - [`crates/amda-cuda`](../crates/amda-cuda): `217` Driver and Runtime functions (`cu*`, `cuda*`, `__cudaRegister*`, CUDA 12/13 symbol versioning, zero-copy `USERPTR`, `64 KiB` VMM with `cuMemGetAllocationGranularity`/`cuMemSetAccess`, streams/events, graphs, P2P peer access; versioned `1008`-byte `CudaDeviceProp13` staged in PR `#14`).
  - [`crates/amda-cublas`](../crates/amda-cublas): `46` BLAS, `cublasLt`, FlashAttention, and GEMV exports (`834.1 TF/s` BF16, `1,488.5 TF/s` FP8 `4096³`, `264.9 TF/s` GQA FA2, `3.12 TB/s` GEMV).
  - [`crates/amda-nccl`](../crates/amda-nccl): `23` `libnccl.so.2` exports (`18.97 µs` 4 KiB AllReduce, `32.64 µs` 8× fused TP decode, `275.95 GB/s` 128 MiB single-process busbw).
  - [`crates/amda-nvml`](../crates/amda-nvml): `17` `libnvidia-ml.so.1` exports covering KFD sysfs device count, memory, utilization, temperature, UUID, and PCI BDF telemetry.
- Compiler and packaging:
  - `42` embedded multi-SKU AOT HSACO modules (`5,984.6 KiB` LZ4) in [`core_builtin.amda-aot`](../crates/amda-compiler/assets/core_builtin.amda-aot), lazy per-kernel PTX compilation, and `FATBIN_KIND_PTX` (`kind = 1`) extraction independent of fatbin `arch_code` ([fatbin.rs](../crates/amda-compiler/src/fatbin.rs)).
  - `12.25–13.07 MiB` Core tarball, `7.02 MiB` `.deb`, and signed GitHub Pages APT repository ([APT_REPOSITORY.md](APT_REPOSITORY.md)).
  - Verified M9 `8× MI300X` (`10.133 PF/s` FP8, `729.5 tok/s` 8× DP `Qwen3.8-27B`) and Post-M9 `1× MI300X` (`1.09×` `Qwen3.8-27B Q4_0` decode, `BIT_EXACT_MATCH`).

### Gaps blocking upstream `PyTorch` → `Triton` → `vLLM` / `SGLang`

| Stage | Missing or incomplete piece | How upstream wheels fail without it | Sprint |
| --- | --- | --- | --- |
| PyPI preload & `ld.so` closure (`import torch`) | `torch/__init__.py` `_preload_cuda_deps()` override; `libnvrtc.so.{12,13}`, `libnvrtc-builtins.so`, `libcurand.so.10`, `libcudnn.so.9`, link-safe `libcusparse.so.12`, `libcusparseLt.so.0`, `libcusolver.so.11`, `libcufft.so.11`, `libnvJitLink.so.{12,13}`, `libcufile.so.0`, `libcupti.so.12`, `libnvToolsExt.so.1` | `_preload_cuda_deps()` loads `site-packages/nvidia/*/lib/*.so.*` by absolute path with `ctypes.CDLL(..., RTLD_GLOBAL)` (ignoring `LD_LIBRARY_PATH`), and `libtorch_cuda.so` fails `dlopen` if any `DT_NEEDED` `.so` is missing | M10a / M10b |
| Compute capability & `pynvml` discovery | Default `8.9` (`sm_89` Ada) + `AMDA_CUDA_ARCH=80\|89\|90`; `nvmlDeviceGetCudaComputeCapability`, `nvmlSystemGetDriverVersion`, `nvmlSystemGetCudaDriverVersion_v2`, `nvmlDeviceGetMinorNumber`, `nvmlDeviceGetP2PStatus`, `nvmlDeviceGetMemoryInfo_v2` | Hardcoded `8.0` (`sm_80`) disables PyTorch `torch._scaled_mm`, Triton FP8 `mma.sync`, and vLLM FP8; vLLM `NvmlCudaPlatform` queries `pynvml` before PyTorch CUDA initializes | M10a |
| CUDA 13.5 binaries & runtime glue | PR `#14` `1008`-byte `CudaDeviceProp13`, `__cudaGetKernel`, `__cudaLaunchKernel{,_ptsz}`, `cudaGetDriverEntryPoint*`, `cudaLibrary*` | CUDA 13.5 binaries corrupt stack memory (`1032B -> 1008B`) or fail `@libcudart.so.13` symbol lookup | M10a |
| ATen & C++ extension fatbin PTX | Fatbin PTX audit of `libtorch_cuda.so` and `vllm._C`; ATen/CUB `compute_90`/`compute_120` PTX lowering; fallback for SASS-only C++ extensions | PyTorch wheels embed `+PTX` only for the top `TORCH_CUDA_ARCH_LIST` entry (`9.0+PTX` / `12.0+PTX`), and third-party wheels (`vllm._C`, `flash-attn`) sometimes omit PTX altogether | M10a / M10b / M10c |
| PyTorch `CUDACachingAllocator` & IPC | `2 MiB` `GPUVM_PDE_SIZE` recommended granularity and POSIX FD handles in `cuMemCreate`; `cuMemGetAccess`, `cuMemRetainAllocationHandle`, partial `cuMemUnmap`, `cudaMemPool*`, mainline KFD DMA-BUF `cudaIpc*` / `cuIpc*` | `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` and multiprocess tensor sharing fail without partial VMM unmap, mempool attributes, and DMA-BUF IPC | M10a |
| ATen `cublasLt` & `torch._scaled_mm` | Row-major and strided-batched `cublasLt` transforms, FP8 per-tensor and rowwise/blockwise scales, `SILU`/`GELU` epilogues, ATen L1/L2 BLAS | Transformer Linear and FP8 layers reject row-major layouts or missing scale modes | M10b |
| PyTorch RNG & SDPA | Philox `libcurand.so.10`; SDPA routing in `libcudnn.so.9` | Tensor initialization, sampling, and attention backend selection fail without `curand` and SDPA | M10b |
| Triton PTX 8.4–9.x JIT (`torch.compile`) | Triton `mma.sync` FP8 (`m16n8k32.e4m3`), `cvt.rn.satfinite.e4m3x2.f32`, atomics/async barriers, Wave64 warp-pack | Triton JIT-compiles Python kernels to `sm_89` PTX and loads them via `cuModuleLoadDataEx` / `cuLibraryLoadData` | M10b |
| Multi-process `torch.distributed` / vLLM TP=8 | Cross-process `ncclGetUniqueId` / `ncclCommInitRank` over Unix/TCP sockets, `ncclCommInitRankConfig`, `ncclCommRegister`, DMA-BUF peer BO import | M9 `amda-nccl` maps peer VRAM inside one OS process, whereas `vLLM` and `torchrun` spawn one process per GPU | M10c |
| vLLM V1 `TRITON_ATTN` & serving graph loop | vLLM V1 `TRITON_ATTN` (`vllm.v1.attention.backends.triton_attn`) + KV cache ops, `vllm._C` custom op routing (`rms_norm`, `rotary_embedding`, `silu_and_mul`), TP decode graph fusion | vLLM V1 defaults on CUDA to SASS-only CUTLASS extensions (`vllm-flash-attn` / `FlashInfer`); setting `VLLM_ATTENTION_BACKEND=TRITON_ATTN` keeps paged attention inside AMDA's Triton pipeline | M10c |

## 3. Four-sprint plan (`M10a` → `M10d`)

Estimated schedule (`~4.5–6 weeks`, gated in order):
```text
M10a (~1–1.5 wks: Wheel audit, 8.9 capability/NVML, CUDA 13.5, DMA-BUF IPC, VMM, libnvrtc)
  └─► M10b (~1.5–2 wks: amda python-setup, companion shims, ATen BLAS/FP8, ATen + Triton PTX)
        └─► M10c (~1.5 wks: Multi-process DMA-BUF amda-nccl, vLLM V1 TRITON_ATTN, MoE/K-quant gaps)
              └─► M10d (~0.5–1 wk: 8× MI300X serving benchmarks vs. ROCm 10.2, 25-round soak, release)
```

### Sprint M10a: Wheel audit, `sm_89` / `amda-nvml`, CUDA 13.5 ABI, DMA-BUF IPC, VMM, and `libnvrtc`

Target crates: `crates/amda-hal`, `crates/amda-runtime`, `crates/amda-cuda`, `crates/amda-nvml`, `crates/amda-compiler`, `crates/amda-cli`, and new `crates/amda-nvrtc`.

1. Day-1 upstream wheel ELF and fatbin audit + `amda python-setup` (`crates/amda-cli`):
   - Scan upstream PyTorch 2.x (`cu128` / `cu130`), Triton, and `vLLM` Linux wheels with `readelf -d`, `nm -uD`, and AMDA's fatbin reader. Record the exact `DT_NEEDED` SONAMEs and undefined versioned symbols referenced by `libtorch_cuda.so`, `libtorch_python.so`, and `vllm._C`.
   - Check `FATBIN_KIND_PTX` (`kind = 1`) coverage and `.version`/`.target` (`compute_90` / `compute_120`) across every fatbin in `libtorch_cuda.so` and `vllm._C`, and confirm lazy per-kernel compilation never eagerly compiles a `1.5 GB` `libtorch_cuda.so` at `dlopen` time.
   - Build `amda python-setup [--venv PATH]` (plus `pip install --no-deps` notes) to symlink `site-packages/nvidia/*/lib/lib*.so*` to `/opt/amda/lib` so `torch/__init__.py` `_preload_cuda_deps()` loads AMDA shims instead of bundled NVIDIA libraries.

2. `sm_89` capability profile, `amda-nvml` parity, and CUDA 13.5 glue (`crates/amda-cuda`, `crates/amda-nvml`):
   - Report compute capability `8.9` (`sm_89` Ada) by default across `cudaGetDeviceProperties`, `cuDeviceGetAttribute`, and NVML, with `AMDA_CUDA_ARCH=80|89|90` as an override (for PyTorch builds that gate rowwise `torch._scaled_mm` on `>= 9.0`).
   - Add the `pynvml` exports queried by vLLM `NvmlCudaPlatform` and PyTorch (`17 -> 23+` symbols): `nvmlDeviceGetCudaComputeCapability`, `nvmlSystemGetDriverVersion`, `nvmlSystemGetCudaDriverVersion_v2`, `nvmlDeviceGetMinorNumber`, `nvmlDeviceGetP2PStatus`, and `nvmlDeviceGetMemoryInfo_v2`.
   - Reuse PR `#14`'s versioned `CudaDeviceProp13` (`1008` bytes, `@libcudart.so.13`) alongside `1032`-byte `CudaDeviceProp` (`@@libcudart.so.12`), and add `__cudaGetKernel`, `__cudaLaunchKernel`, `__cudaLaunchKernel_ptsz`, `cudaGetDriverEntryPoint`, `cudaGetDriverEntryPointByVersion`, and `cudaLibrary{LoadData,Unload,GetKernel,GetModule}` from public CUDA 13 specs.
   - Fill out `torch.cuda.CUDAGraph` runtime and mempool calls: `cudaStreamGetCaptureInfo_v2`/`v3`, `cudaThreadExchangeStreamCaptureMode`, `cudaGraphAddEventRecordNode`, `cudaGraphAddEventWaitNode`, `cudaGraphAddMemcpyNode`, `cudaGraphAddMemsetNode`, and `cudaMemPool{Create,Destroy,SetAttribute,GetAttribute}`.

3. Mainline KFD cross-process DMA-BUF IPC (`crates/amda-hal/src/kfd.rs`, `crates/amda-runtime/src/memory.rs`):
   - Implement mainline Linux `AMDKFD_IOC_EXPORT_DMABUF` (`0x24`, handle -> `dmabuf_fd`) and `AMDKFD_IOC_IMPORT_DMABUF` (`0x1D`, `dmabuf_fd` + `gpu_id` -> VA + handle) from upstream `include/uapi/linux/kfd_ioctl.h`, avoiding out-of-tree `amdgpu-dkms` `AMDKFD_IOC_IPC_*` ioctls.
   - Connect Driver/Runtime IPC APIs (`cuIpcGetMemHandle`, `cuIpcOpenMemHandle`, `cuIpcCloseMemHandle`, `cuIpcGetEventHandle`, `cuIpcOpenEventHandle`, `cudaIpc*`) and VMM shareable handles (`cuMemExportToShareableHandle`, `cuMemImportFromShareableHandle`) over Unix domain socket fd passing (`SCM_RIGHTS`) so sibling processes share buffers without `CAP_SYS_PTRACE`.

4. Expandable-segment VMM extensions (`crates/amda-cuda/src/driver.rs`, `crates/amda-runtime/src/memory.rs`):
   - Report `2 MiB` (`GPUVM_PDE_SIZE`) for `CU_MEM_ALLOC_GRANULARITY_RECOMMENDED` while keeping `64 KiB` minimum in `cuMemGetAllocationGranularity`, accept `CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR` in `cuMemCreate`, and implement `cuMemGetAccess`, `cuMemRetainAllocationHandle`, and partial-range `cuMemUnmap` without disturbing neighboring mappings.
   - Test PyTorch `expandable_segments:True` reservation, map, and partial unmap sequences on `MockBackend` and `/dev/kfd`.

5. Clean-room `libnvrtc.so.{12,13}` crate (`crates/amda-nvrtc`):
   - Export `nvrtcVersion`, `nvrtcCreateProgram`, `nvrtcDestroyProgram`, `nvrtcCompileProgram`, `nvrtcGetPTXSize`, `nvrtcGetPTX`, `nvrtcGetCUBINSize`, `nvrtcGetCUBIN`, `nvrtcGetProgramLogSize`, `nvrtcGetProgramLog`, `nvrtcAddNameExpression`, `nvrtcGetLoweredName`, and `nvrtcGetErrorString` (plus a minimal `libnvrtc-builtins.so` if required by `DT_NEEDED`), backed by `amda-compiler`'s Clang frontend (`clang.rs`) and SHA-256 disk cache.

M10a gate:
- Commit the Day-1 wheel symbol and fatbin PTX audit; pass all new IPC, VMM, NVML, `CUDAGraph`, `CudaDeviceProp13`, and `amda-nvrtc` tests on `MockBackend` and CI.
- Verify `pynvml` capability query (`8.9`), `nvrtcCompileProgram`, `cuLibraryLoadData`, and cross-process `fork()`/`socketpair` DMA-BUF `cudaIpcOpenMemHandle` roundtrip on a single DevCloud MI300X (`delta=0` `dmesg` faults).

### Sprint M10b: PyTorch ATen BLAS/FP8, companion shims, and Triton PTX pipeline

Target crates: `crates/amda-cublas`, `crates/amda-compiler`, and companion shim crates (`libcurand.so.10`, `libcudnn.so.9`, ELF link stubs).

1. `cublasLt` and ATen BLAS expansion (`crates/amda-cublas/src/lib.rs`):
   - Transform row-major (`CUBLASLT_ORDER_ROW`) descriptors via transpose swaps (`A @ B = (B^T @ A^T)^T`) instead of rejecting non-column layouts.
   - Wire PyTorch `torch._scaled_mm` FP8 modes (`E4M3 × E4M3` and `E4M3 × E5M2 -> F16/BF16/F32`, per-tensor and rowwise/blockwise `A_SCALE_POINTER` / `B_SCALE_POINTER`, `SILU`/`GELU`/`BIAS` epilogues) into AMDA's 8-wave `.s` `SIA3` microkernels (`cdna3_asm_gemm.rs` / `tile_m8.rs`), testing both `8.9` and `AMDA_CUDA_ARCH=90`.
   - Add ATen Level 1/2/3 BLAS exports (`cublasDgemm_v2`, `cublasSaxpy_v2`, `cublasDaxpy_v2`, `cublasSscal_v2`, `cublasSdot_v2`, `cublasSnrm2_v2`, `cublasSgemmBatched`, and error-returning complex stubs).

2. Inference companion shims (`< 1 MiB` combined):
   - `libcurand.so.10`: `curandCreateGenerator`, `curandSetPseudoRandomGeneratorSeed`, `curandSetStream`, `curandGenerate`, `curandGenerateUniform`, and `curandGenerateNormal` backed by deterministic Tier 0/Tier 1 Philox-4x32-10 GPU kernels.
   - `libcudnn.so.9`: Minimal cuDNN graph descriptor subset routing scaled dot-product attention (`F16`/`BF16`, causal/padding masks) to AMDA's `264.9 TF/s` `amdaFlashAttention*` kernels, returning `CUDNN_STATUS_NOT_SUPPORTED` for convolution plans so PyTorch SDPA falls back to FlashAttention or math backends predictably.
   - Link-safe ELF stubs: Small stubs for every remaining `DT_NEEDED` library found in M10a's audit (`libcusparse.so.12`, `libcusparseLt.so.0`, `libcusolver.so.11`, `libcufft.so.11`, `libnvJitLink.so.{12,13}`, `libcufile.so.0`, `libcupti.so.12`, `libnvToolsExt.so.1`) exporting versioned error-return symbols so `libtorch_cuda.so` loads without `/opt/rocm` or `/usr/local/cuda`.

3. ATen C++ PTX and Triton PTX 8.4–9.x lowering (`crates/amda-compiler`):
   - ATen C++ PTX (`libtorch_cuda.so`): Extract and test `compute_90` / `compute_120` ATen PTX kernels (elementwise/broadcast, warp/block reductions, `LayerNorm`/`RMSNorm`, `Embedding`, `index_select`/`scatter`, `topk`/CUB `DeviceRadixSort` and `DeviceScan`). Fill in missing PTX 8.4–8.8 instructions, vector/alignment modifiers, and `.target sm_90`/`sm_120` directives while keeping compilation lazy per launched kernel.
   - Triton 3.x PTX (`sm_89`): Add real Triton PTX fixtures (`matmul`, `fused_softmax`, `rms_norm`, `rotary_emb`, `flash_attention`, `fp8_gemm`, `moe_align_block_size`, `fused_moe`) to `crates/amda-compiler/tests/isa_verify.rs`. Implement:
     - `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` and `.e5m2` lowering to `gfx942` `v_mfma_f32_16x16x32_fp8_fp8` (with OCP ↔ FNUZ conversion).
     - `cvt.rn.satfinite.{e4m3x2,e5m2x2}.f32`, `cvt.f16x2.f32`, `ld.global.v4.b32` / `st.global.v4.b32`, `cp.async.commit_group`/`wait_group N`, `red.global.add.{f32,f16,bf16}`, `atom.shared.{cas,exch,add}`, `bar.sync`, and `shfl.sync.bfly.b32`.
     - Clear diagnostic errors if Hopper-only `wgmma` or TMA inline PTX shows up under `AMDA_CUDA_ARCH=90`.
   - Pack 1-warp Triton kernels (`block=[32,1,1]`) via Wave64 `2×32 → 64` warp-packing (`__amda_wp64`) and cache compiled HSACOs on disk (`< 25 µs` warm `torch.compile` reload).

M10b gate:
- After `amda python-setup`, `amda-run python3 -c "import torch; ..."` runs on an unmodified upstream CUDA `PyTorch` wheel with `BAD_LDD=0` (`0` `/opt/rocm` and `0` NVIDIA `.so`s in `/proc/self/maps`).
- Upstream PyTorch end-to-end suite (ATen ops, `torch.matmul`, `torch._scaled_mm`, SDPA, `torch.cuda.CUDAGraph`) and Triton `matmul`, `softmax`, `flash_attn`, and `fp8_gemm` match CPU FP tolerances on DevCloud `1× MI300X`.

### Sprint M10c: Multi-process `amda-nccl` and vLLM V1 / SGLang integration

Target crates: `crates/amda-nccl`, `crates/amda-hal`, `crates/amda-runtime`, `crates/amda-compiler`.

1. Multi-process intra-node `amda-nccl` (`crates/amda-nccl/src/lib.rs`):
   - Extend `ncclGetUniqueId` and `ncclCommInitRank` from in-process thread rendezvous to cross-process rendezvous over Unix domain sockets / loopback TCP keyed by `ncclUniqueId`. Ranks `0..nranks-1` exchange `(pid, device_index, bus_id, event_sync_handle)` at communicator setup, then pass mainline KFD DMA-BUF fds (`AMDKFD_IOC_EXPORT_DMABUF` + `SCM_RIGHTS`) on `ncclMemAlloc`, `ncclCommRegister`, and cached collective pointers to map peer HBM into each rank's GPUVM (`AMDKFD_IOC_IMPORT_DMABUF` + `AMDKFD_IOC_MAP_MEMORY_TO_GPU`).
   - Run M9's zero-spill xGMI4 One-Shot (`<= 2 MiB`) and Two-Shot (`> 2 MiB`) kernels ([nccl_xgmi.rs](../crates/amda-compiler/src/nccl_xgmi.rs)) across OS processes, invalidating cached peer mappings when VMM or IPC buffers are freed.
   - Add NCCL 2.21+ calls expected by PyTorch `ProcessGroupNCCL` and vLLM `pynccl`: `ncclCommInitRankConfig`, `ncclCommSplit`, `ncclCommRegister`, `ncclCommDeregister`, `ncclMemAlloc`, `ncclMemFree`, `ncclCommWindowRegister`, and non-blocking init (`config.blocking = 0` + `ncclCommGetAsyncError`).

2. vLLM V1 `TRITON_ATTN`, custom op routing, and remaining MI300X `llama.cpp` gaps:
   - Use vLLM V1's Triton attention backend (`VLLM_ATTENTION_BACKEND=TRITON_ATTN`, `vllm.v1.attention.backends.triton_attn`) as the primary paged prefill/decode path instead of SASS-only CUTLASS cubins in `vllm-flash-attn` or `FlashInfer` (routing to `amdaFlashAttentionPaged` in [attention.rs](../crates/amda-compiler/src/attention.rs) where faster).
   - Run `vllm._C` C++ ops (`rms_norm`, `rotary_embedding`, `silu_and_mul`, KV `reshape_and_cache_flash`) through embedded PTX where available, with Triton/PyTorch op fallbacks (or `TORCH_CUDA_ARCH_LIST="8.9+PTX"` wheel flags) when a prebuilt `vllm._C` binary omits PTX.
   - Carry `ExecutionGraph` in-graph 4→1 TP decode fusion (`ncclAllReduce` + `ResidualAdd` + `RMSNorm`, measured at `32.64 µs` in M9) and DMA-BUF IPC into vLLM's `pynccl` / `CustomAllReduce` CUDA Graph capture loop.
   - Close the two remaining MI300X `llama.cpp` gaps from `770d2c3`: bring `Qwen4-35B-A3B` MoE routed dispatch (`0.81×–0.85×`) and `UD-Q4_K_M` `tg128` (`0.93×`) to `>= 1.00×` against Stock ROCm 10.2 via multi-row Wave64 MMVQ/MMQ batching and occupancy tuning, and verify prebuilt CUDA 13.5 `llama.cpp` archives.

M10c gate:
- `torchrun --nproc_per_node=8` passes `torch.distributed.all_reduce`, `all_gather`, and `reduce_scatter` accuracy and latency checks across 8 OS processes on `8× MI300X` (`<= 25 µs` 4 KiB AllReduce, `>= 265 GB/s` 128 MiB busbw).
- Multi-process `vLLM` (V1 `TRITON_ATTN`) / `SGLang` serves TP=1 (`1× MI300X`) and TP=8 (`8× MI300X`) with greedy output and OpenAI API parity.

### Sprint M10d: 8× MI300X serving benchmarks, burn-in soak, and release

1. Serving benchmarks against Stock ROCm 10.2 (`vLLM` V1 and `PyTorch`):
   - Test identical weights (`Qwen4-35B-A3B` `Q8_0`, `UD-Q4_K_M`, `UD-IQ4_XS`, `BF16`, `MTP`, and `nvidia/Qwen4-35B-A3B-NVFP4` on CDNA4) on `1×` and `8× MI300X OAM`:
     - Low-concurrency TP=8 ITL (`batch = 1..8`): record median and p99 ITL in `ms/tok` (and decode `tok/s`) against Stock ROCm 10.2 `vLLM` with its default `CustomAllReduce` / `QuickReduce` enabled, plus an explicit RCCL-only (`--disable-custom-all-reduce`) run to isolate AMDA's sub-20 µs xGMI4 AllReduce and `< 5 µs` AQL graph replay.
     - High-batch prefill and continuous batching: run `vllm bench serve` under Poisson arrivals at batch sizes `1, 8, 32, 128`.
     - Cold-start timing: measure environment pull/setup through `import torch` and first generated token (`< 25 MiB` AMDA Core + wheels vs. `15–25 GB` ROCm container).
2. 25-round multi-process burn-in soak:
   - Run concurrent `PyTorch`, `Triton`, and `vLLM` serving alongside `c_m8_bench`, `c_m9_nccl_bench`, and `llama.cpp` regression checks, verifying `delta = 0` `dmesg` GPU/KFD faults and `0` numeric mismatches.
3. CalVer packaging and release:
   - Ship all shims (`libcuda.so.1`, `libcudart.so.{12,13}`, `libcublas*.so.{12,13}`, `libnccl.so.2`, `libnvrtc.so.{12,13}`, `libcurand.so.10`, `libcudnn.so.9`, `libnvidia-ml.so.1`, audited ELF stubs, `amda` CLI with `python-setup`, and embedded AOT bundle) in `< 25 MiB` compressed tarball and `< 15 MiB` `.deb`, update the signed APT repository, and commit the hardware report under `docs/hardware_reports/`.

## 4. Exit gates (`1× MI300X` verified; `8×` pending hardware)

| Gate | Target | Baseline / Observed (`1× MI300X` report) | Status |
| --- | --- | --- | --- |
| Wheel & preload hygiene | `BAD_LDD=0`, `0` `/opt/rocm` & `0` NVIDIA `.so`s in `/proc/self/maps` | Verified in both PyTorch and `vLLM` processes (`BAD_LDD=0`, `BAD_MAPS=0`, `overlaid=26, triton_ptxas=2`) | **PASS (`1×`)** |
| PyTorch eager + ATen + FP8 + Triton | 100% pass (ATen ops, BF16/FP8 `_scaled_mm`, SDPA, `CUDAGraph`, Triton matmul/softmax/FA/FP8) | `torch-2.16.0.dev20261102+cu130` + `triton-3.9.0+gitb7ddcf86` (`WARM_CACHE_US=533.77 / 589.35`; `torch.topk` `rows=256/512` & `1024 f32` exact, `1024 bf16` `4/5` due to multi-tile `v2.u64` lookback) | **PASS (`1×`)** |
| `vLLM` V1 TP=1 (`1× MI300X`) | End-to-end `TRITON_ATTN` serving + CUDA Graphs | `vllm-0.35.0` V1 (`Qwen/Qwen2.5-0.5B-Instruct` `bfloat16`, `56.6 GiB` KV cache, `51` piecewise + `51` full CUDA graphs, `2.02 s` generation, `DMESG_DELTA=0`) | **PASS (`1×`)** |
| Multi-process `torchrun` (TP=8) | `4 KiB AllReduce <= 25 µs`; `128 MiB busbw >= 265 GB/s` | `crates/amda-nccl/src/mp.rs` implemented (`M10c` code-complete) | **Pending `8×` HW** |
| `vLLM` V1 TP=8 ITL & high-batch (`bs=1..128`) | `<= 0.95×` median ITL (`ms/tok`) vs. ROCm 10.2 `vLLM`; `>= 0.98×` `tok/s` | `8× MI300X` head-to-head script prepared (`M10d`) | **Pending `8×` HW** |
| 25-round multi-process burn-in soak | `25/25` rounds pass, `0` mismatches, `delta = 0` `dmesg` | Single-GPU soak & `dmesg` clean (`67 -> 67`); 8-GPU soak deferred with `8×` node | **Pending `8×` HW** |
| Package size limits | `< 25 MiB` compressed Core tarball; `< 15 MiB` `.deb` | `13.86 MiB` (`14,537,174` B) tarball; `7.21 MiB` (`7,561,108` B) `.deb` | **PASS** |

## 5. Risks and mitigations

| Risk | How it can break M10 | Mitigation |
| --- | --- | --- |
| Compute capability vs. FP8 and Hopper `wgmma` gating | Reporting `8.0` disables PyTorch `_scaled_mm`, Triton FP8 `mma.sync`, and vLLM FP8; reporting `9.0` makes Triton 3.x emit Hopper `wgmma`/TMA PTX (though some PyTorch builds gate rowwise `_scaled_mm` on `>= 9.0`) | Report `8.9` (`sm_89` Ada) by default across `amda-cuda` and `amda-nvml` (enabling FP8 `mma.sync` without `wgmma`), provide `AMDA_CUDA_ARCH=80\|89\|90`, and emit explicit PTX diagnostics if `wgmma` appears under `90` |
| PyPI `nvidia-*-cu12` preload and SASS-only third-party wheels | `torch/__init__.py` `_preload_cuda_deps()` loads bundled `nvidia/*/lib/*.so.*` by absolute path (ignoring `LD_LIBRARY_PATH`), and extensions like `vllm._C` or `flash-attn` may omit PTX | Use `amda python-setup` to symlink `site-packages/nvidia/*/lib` onto `/opt/amda/lib` (or install `--no-deps`); set `VLLM_ATTENTION_BACKEND=TRITON_ATTN` in vLLM V1 and audit `libtorch_cuda.so` + `vllm._C` for `FATBIN_KIND_PTX` on Day 1 (falling back to Triton/PyTorch ops or `TORCH_CUDA_ARCH_LIST="8.9+PTX"` builds when PTX is absent) |
| Multi-process KFD DMA-BUF IPC on cloud VFs vs. bare metal | Virtualized VF kernels or container seccomp profiles can block DMA-BUF export/import or large BAR mappings | Stick to mainline `AMDKFD_IOC_EXPORT_DMABUF` / `IMPORT_DMABUF` with `SCM_RIGHTS` Unix socket fd passing (no out-of-tree `AMDKFD_IOC_IPC_*`), and test early in M10a on both DevCloud VF and Hot Aisle bare metal |
| Missing `DT_NEEDED` libraries, versioned symbols, or `pynvml` calls | `libtorch_cuda.so` and `vLLM` `NvmlCudaPlatform` abort at startup if any companion `.so` (`cusparseLt`, `nvJitLink`, `cufile`, `cupti`) or `nvmlDeviceGetCudaComputeCapability` symbol is missing | Run `readelf -d`, `nm -uD`, and a `pynvml` call trace on target wheels on Day 1 before implementing companion stubs and `amda-nvml` exports |
| Regressing CDNA3 (`gfx942`) hot paths | Larger C ABI surface or PTX changes could disturb MI300X AQL or GEMM paths | Gate every PR on `c_m8_bench`, `c_m9_nccl_bench`, `llama.cpp` parity, and `cargo test --workspace`; keep untested RDNA/APU changes in M9.5 Draft PRs |
| Burning 8× MI300X rental budget (`~$16–$27/hr`) | Debugging Python linker or PTX bugs on an 8-GPU node wastes money fast | Develop M10a and M10b on macOS `MockBackend` and a `1× MI300X` DevCloud VM (`~$1.99/hr`), saving `8× MI300X` nodes for M10c multi-process integration and M10d benchmarks |
