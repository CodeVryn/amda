# M10a upstream wheel ELF and fatbin PTX audit

Date: 2026-12-17  
Branch: `feat/m10-pytorch-vllm-serving`  
Scope: ELF `DT_NEEDED`, `DT_RPATH`, GNU symbol version (`SHT_GNU_verneed`), and `0xBA55ED50` fatbin `FATBIN_KIND_PTX` (`kind = 1`) / ELF cubin (`kind = 2`) audit across official PyPI PyTorch (`cu124`, `cu126`, `cu128`, `cu130`, `nightly/cu130`), Triton, and vLLM Linux `x86_64` wheels.

## 1. Stable vs. nightly PyTorch PTX coverage

AMDA runs portable PTX (`kind = 1`) and native AMDGPU HSACOs (`0x414D`), not closed NVIDIA SASS cubins (`kind = 2`). Scanning official PyTorch `cp312-cp312-manylinux`/`linux_x86_64` wheels turned up a sharp split between stable releases and `nightly/cu130`:

| Wheel | File (`libtorch_cuda.so`) | Fatbins (`0xBA55ED50`) | PTX (`kind = 1`) | ELF SASS (`kind = 2`) | Compression / arch |
| --- | --- | ---: | ---: | ---: | --- |
| `torch==2.6.0+cu124` (first 252 MiB) | `860.8 MiB` | `78` | `0` | `547` | SASS `[50, 60, 70, 75, 80, 86, 90]` |
| `torch==2.7.1+cu126` | full | n/a | `0` | `2,651` | SASS only |
| `torch==2.11.0+cu128` | `870.45 MiB` | `444` | `0` | `2,729` | SASS `[75, 80, 86, 89, 90, 100, 120]` |
| `torch==2.14.1+cu130` | `479.5 MiB` | `475` | `0` | `2,975` | SASS `[75..121]` (`code=sm_*`, no `+PTX`) |
| `torch==2.16.0.dev20261102+cu130` (`nightly/cu130`) | `581.2 MiB` | `535` | `477` | `3,045` | `-gencode arch=compute_120,code=compute_120`, `flags=0x8011` (`ZSTD`, magic `28 b5 2f fd`) |

### Upstream `vllm` wheel fatbin audit

| Extension `.so` | Size | Fatbins | PTX (`kind = 1`) | PTX archs | ELF archs |
| --- | ---: | ---: | ---: | --- | --- |
| `_C_stable_libtorch.abi3.so` | `88.43 MiB` | `118` | `21` | `[80, 89, 90]` | `[75..120]` |
| `_moe_C_stable_libtorch.abi3.so` | `31.66 MiB` | `34` | `11` | `[80]` | `[75..120]` |
| `_vllm_fa2_C.abi3.so` | `41.83 MiB` | `76` | `76` | `[80]` | `[80]` |
| `_vllm_fa3_C.abi3.so` | `53.48 MiB` | `192` | `0` | `[]` | `[90]` |
| `_deepselect_C` / `_flashkda_C` / `_flashmla_C` | `0.21–4.69 MiB` | `1–78` | `0` | `[]` | `[90, 100, 120]` |

### Implications for M10

1. Primary unmodified PyTorch wheel: `nightly/cu130` (`torch-2.16.0.dev20261102+cu130` + `triton==3.9.0`) ships ZSTD-compressed `compute_120` PTX in `477/535` fatbins across ATen CUDA kernels, while `vllm` V1 with `VLLM_ATTENTION_BACKEND=TRITON_ATTN` bypasses the SASS-only FA3 and FlashInfer cubins.
2. Dual CUDA 12 and CUDA 13 ABI: Exporting both `@...so.12` and `@...so.13` symbol versions across `amda-cuda`, `amda-cublas`, `amda-nvrtc`, and `amda-compat` lets `cu128` C++ extensions (`_C_stable_libtorch`, `_vllm_fa2_C`) and `cu130` PyTorch/vLLM wheels load in the same process.
3. Fast warning on SASS-only wheels: `amda python-setup` stream-scans `torch/lib/libtorch_cuda.so` for `kind=1` PTX and warns up front if a wheel has none, and `amda-cuda` returns `CUDA_ERROR_NO_BINARY_FOR_GPU` (`209`) pointing users to `nightly/cu130` or `TORCH_CUDA_ARCH_LIST="8.9+PTX"`.

## 2. ELF `DT_NEEDED`, `RPATH`, and `VERNEED` closure

### `torch==2.11.0+cu128` and `torch==2.16.0.dev20261102+cu130`
- `DT_RPATH` in `libtorch_cuda.so`, `libtorch_python.so`, `libc10_cuda.so`, and `libtorch_global_deps.so` points to `$ORIGIN/../../nvidia/*/lib`, and `torch/__init__.py` `_preload_cuda_deps()` calls `ctypes.CDLL(abs_path, RTLD_GLOBAL)` directly on `nvidia/*/lib/lib*.so*` files inside the wheel (ignoring `LD_LIBRARY_PATH`).
  - `amda python-setup [--venv PATH]` replaces `site-packages/{nvidia,cuda*,nvshmem}/**/lib/lib*.so*` with symlinks to `/opt/amda/lib`.
- Required SONAMEs and GNU symbol versions:
  - `libamda_cuda.so`: `libcuda.so.1` (unversioned), `libcudart.so.12`, `libcudart.so.13`
  - `libamda_cublas.so`: `libcublas.so.12`, `libcublas.so.13`, `libcublasLt.so.12`, `libcublasLt.so.13` (`160` `libcublas.so.13` + `libcublasLt.so.13` undefined symbols in `libtorch_cuda.so` and `libtorch_cuda_linalg.so`)
  - `libamda_nccl.so`: `libnccl.so.2` (`38`–`59` unversioned `nccl*` symbols)
  - `libamda_nvml.so`: `libnvidia-ml.so.1` (`pynvml` / `vllm` platform discovery)
  - `libamda_nvrtc.so`: `libnvrtc.so.12`, `libnvrtc.so.13`, `libnvrtc-builtins.so` (`13` versioned `nvrtc*` symbols)
  - `libamda_compat.so`: `libcurand.so.10`, `libcudnn.so.9`, `libcusparse.so.12` (`98` symbols), `libcusparseLt.so.0` (`16` unversioned symbols), `libcusolver.so.11`, `libcusolver.so.12`, `libcufft.so.11`, `libcufft.so.12`, `libnvJitLink.so.12`, `libnvJitLink.so.13`, `libcufile.so.0`, `libcupti.so.12`, `libcupti.so.13`, `libnvToolsExt.so.1`, `libnvshmem_host.so.3` (`21` `NVSHMEM`-versioned symbols including `nvshmemx_cumodule_init`, needed by `libtorch_nvshmem.so`)

### Upstream KFD DMA-BUF IPC UAPI (`include/uapi/linux/kfd_ioctl.h`)
- Checked struct layouts and ioctl numbers against mainline Linux headers (no out-of-tree `amdgpu-dkms` `AMDKFD_IOC_IPC_*` dependency):
  - `AMDKFD_IOC_IMPORT_DMABUF = _IOWR('K', 0x1D, 24B)` (`va_addr: u64, handle: u64, gpu_id: u32, dmabuf_fd: u32`)
  - `AMDKFD_IOC_EXPORT_DMABUF = _IOWR('K', 0x24, 16B)` (`handle: u64, flags: u32, dmabuf_fd: u32`, `O_RDWR | O_CLOEXEC`)
- Passed between OS processes over Unix domain sockets via `SCM_RIGHTS` (`amda_runtime::ipc`).
