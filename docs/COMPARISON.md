# How AMDA compares to ROCm, ZLUDA, SCALE, and BarraCUDA

If you want to run CUDA workloads on AMD GPUs today, you have a few existing options: Stock ROCm / HIP, PTX translators like ZLUDA, source compilers like SCALE, DSL stacks like Triton or Tinygrad, and zero-LLVM compilers like BarraCUDA (and its successor Booth). Each makes a different bet on where to sit in the stack.

## 1. Existing approaches and where they hit limits

| Approach | How it works | Where it runs into trouble |
| :--- | :--- | :--- |
| Stock ROCm 10.2 / HIP | `HIP -> CLR -> ROCr -> Thunk -> /dev/kfd` plus pre-tuned static kernel libraries (`Tensile` and `Composable Kernel`) | Four userspace layers add launch latency on small kernels, and installs pull 10 to 25 GB of packages with SKU allowlists that drop consumer RDNA cards. Pre-tuned tables also degrade when tensor shapes miss the tuning grid. On the same silicon, AMDA runs token decode faster (`1,007.30` vs. `788.25 tok/s`, `1.28×` on MI300X `0.5B`; `99.95` vs. `91.65 tok/s`, `1.09×` on `Qwen3.8-27B Q4_0`), cuts 8-GPU small `AllReduce` (`18.97` vs. `180.1 µs` at `4 KiB`, `9.5×`) and fused TP decode (`32.64` vs. `196.2 µs`, `6.0×`), and keeps pace with `hipBLASLt` on dense GEMMs (`834.11 TFLOP/s` `4096³` BF16 `1.01×` on MI325X; `248.18 TFLOP/s` `1024³` `1.02×` on MI300X; `10.133 PFLOP/s` 8× FP8). |
| ZLUDA | Drop-in `libcuda.so` with 1:1 PTX JIT translation | Translating pre-lowered 32-lane PTX instruction-for-instruction leaves 20 to 50% of AMD hardware throughput unused, and cannot fuse across closed NVIDIA SASS libraries (`cuBLASLt`, `cuDNN`, FlashAttention-3). |
| SCALE | Source-level `.cu` compiler targeting AMDGPU | Generates better single-kernel code than pure PTX translation, but still requires source builds and leans on ROCm's userspace runtime and library stack underneath. |
| Triton / Mojo / Tinygrad | Higher-level Python DSLs and custom compilers | Good fit for greenfield kernels, but they do not run existing prebuilt C++ CUDA extensions (`llama.cpp`, `bitsandbytes`, `vLLM` C++ ops, or custom physics and rendering binaries) as drop-in replacements. |

## 2. AMDA and BarraCUDA / Booth

BarraCUDA (started by Zane Hambly and expanded into Booth) is a compact C99 compiler that compiles CUDA (and in Booth, HIP and Triton) directly to AMDGPU binaries (`GFX11`, `GFX942`) without linking LLVM.

| Area | BarraCUDA / Booth | AMDA |
| :--- | :--- | :--- |
| Scope | Compiler only (`.cu` / HIP / Triton source to `.hsaco` machine code). Relies on external HSA or driver loaders at runtime. | Full runtime and compiler stack: `libamda_cuda` (`cu*` / `cuda*` + `cuGetProcAddress_v2`), slab allocator, streams/events, pre-baked AQL execution graphs, direct `/dev/kfd` HAL, library shims, and tiered compiler. |
| Language | C99 (~15K LOC core). | `std`-only Rust core (driver tables, AQL rings, VMM, IR, Tier 0 ISA encoder) with process/C boundaries only where optional external Clang or LLVM tools are invoked. |
| Input formats | Custom C/CUDA source parser subset. Does not load prebuilt CUDA binaries, PTX fatbins, or Python wheels directly. | Both: PTX and fatbin JIT (`crates/amda-compiler`) for unmodified CUDA binaries, Triton, and NVRTC, plus an upstream Clang 18–22 `.cu` frontend (`amda cc` / `amda-nvcc`) for C++17/20 templates. |
| Codegen | Zero LLVM: custom SSA IR (`BIR`), divergence-aware VGPR/SGPR register allocation, direct GFX11/GFX942 machine encoding. | Tiered JIT + AOT + `.s` assembly: Tier 0 zero-LLVM native AMDGPU backend (`GFX9/10/11/12`), `12.25–13.07 MiB` zero-ROCm Core (`7.02 MiB` `.deb` with `42` embedded LZ4 AOT HSACOs = `5,984.6 KiB`), 6-shape 8-wave `.s` CDNA3 GEMM/FP8 microkernels, and Tier 1 Tile/LLVM IR (optional LLVM sidecar). |
| Cross-kernel fusion | Compiles one module ahead of time; has no view into live CUDA streams or library calls. | Co-designed runtime and compiler: `ExecutionGraph` and the BLAS/NCCL shims see consecutive PTX, GEMM, and xGMI collective calls and fuse them into single AMDGPU dispatches (`+9%` to `+28%` over Stock ROCm 10.2 on MI300X `llama.cpp`, `+36%–50%` on MI325X, `6.0×` on 8× TP decode). |

### What BarraCUDA gets right

BarraCUDA proves you don't need a multi-gigabyte LLVM build to get a GPU kernel onto hardware. Skipping LLVM keeps the binary tiny and brings cold compile times well under a millisecond. Writing a custom instruction encoder also gives direct control over GFX11 and GFX942 scalar (`SGPR`) versus vector (`VGPR`) register placement, and Booth stretches a single small SSA IR across AMD, NVIDIA, Tenstorrent, and CPU targets.

### Why AMDA owns the runtime too

Production CUDA codebases (`PyTorch` ATen, `CUTLASS`/`CuTe`, `vLLM`, `llama.cpp`) lean hard on C++17/20 templates, SFINAE, macros, and pre-compiled PTX fatbins that a small hand-rolled C99 parser cannot swallow without rewriting upstream source. Across RDNA2/3/4 and CDNA1/2/3/4, low-level instruction hazards (`s_waitcnt` / `s_wait_alu`, dual-issue `VOPD` pairing, MFMA/WMMA pipeline latencies, AGPR occupancy) also multiply fast; letting LLVM's AMDGPU backend schedule Tier 1 kernels frees us to spend engineering time on `.s` GEMM microkernels, Tile IR, and whole-layer graph fusion.

Owning the 64-byte AQL ring buffer, `/dev/kfd` doorbells, slab allocator, and `ExecutionGraph` in Rust pays off in two other ways: graph launches drop to a few microseconds with cross-library fusion, and multi-threaded handle tables, VMM mappings, and lock-free rings stay free of use-after-free and data-race bugs.

## 3. Combining both ideas with tiered JIT

Instead of picking either instant zero-LLVM compilation or heavy optimizing codegen, [crates/amda-compiler](../crates/amda-compiler) runs both tiers:

1. Tier 0 (`CompileTier::Tier0Fast`, zero-LLVM native backend):
   [regalloc.rs](../crates/amda-compiler/src/backend/regalloc.rs) runs fixed-point divergence analysis (`Uniform` values go to scalar `SGPR`s, `Divergent` values to vector `VGPR`s) and linear-scan allocation. [amdgpu_isa.rs](../crates/amda-compiler/src/backend/amdgpu_isa.rs) then writes GFX9/10/11/12 binary instructions (SOPP, SOP1, SOP2, SMEM, VOP1, VOP2, VOP3, VOPC, GLOBAL, DS) and 64-byte `amdhsa_kernel_descriptor_t` `.rodata` records directly in `54–134 µs` without touching LLVM.

2. Tier 1 (`CompileTier::Tier1Optimizing`, hot promotion and fusion):
   [amda-runtime](../crates/amda-runtime/src/context.rs) counts per-kernel launches and promotes hot kernels (`AMDA_PROMOTE_THRESHOLD`, default `16`), large kernels (`>256` IR instructions), Wave64 warp-emulation kernels, and fusible `ExecutionGraph` chains to Tier 1 Tile/LLVM IR. Tier 0 and Tier 1 binaries live under separate keys in the SHA-256 `ArtifactCache` ([cache.rs](../crates/amda-compiler/src/cache.rs)).
