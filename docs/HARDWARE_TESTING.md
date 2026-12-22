# AMD GPU testing and local LLM hardware guide

AMDA supports two AMD GPU families in [elf64.rs](../crates/amda-elf/src/elf64.rs): RDNA3/4 (Wave32 + WMMA) and CDNA (Wave64 + MFMA). Consumer Radeon cloud instances come and go, so our regular workflow keeps daily development on macOS or Linux using `MockBackend` and LLVM Stage 0 checks, and rents a single-GPU AMD Instinct MI300X (192 GB HBM3) or MI325X (256 GB HBM3E) VM (`gfx942`, roughly `$1.99–$3.80 / GPU-hr` on AMD Developer Cloud) for Stage 1+ `/dev/kfd` silicon verification.

macOS hosts don't have `/dev/kfd`, so local runs there exercise AMDA's in-process `MockBackend` alongside `llc`, `ld.lld`, and `llvm-objdump` HSACO verification. Real hardware queues require Linux with `/dev/kfd` and `/dev/dri/renderD*`.

## 1. Local AMD GPUs for `/dev/kfd` and RDNA testing

| GPU | ISA target | VRAM | Bus / bandwidth | Approx. price | Features | Notes |
| :--- | :--- | :---: | :--- | :---: | :--- | :--- |
| Radeon RX 7600 | `gfx1102` (RDNA3) | 8 GB | 128-bit / ~288 GB/s | ~$260–$300 (less used) | Wave32, WMMA, BF16 | Lowest-cost entry card. Covers GFX11 ISA and Linux `/dev/kfd` for driver, AQL, and Tier 0 bringup. Check recent kernel `gfx1102` support. |
| Radeon RX 9060 XT (16 GB) | `gfx1200` (RDNA4) | 16 GB | 128-bit / ~322 GB/s | ~$450–$500 | Wave32, WMMA, BF16, FP8 | Good new-card sweet spot with mainline RDNA4 KFD support, hardware FP8, and 16 GB VRAM. |
| Radeon RX 7800 XT (used) | `gfx1101` (RDNA3) | 16 GB | 256-bit / ~624 GB/s | ~$400–$450 | Wave32, WMMA, BF16 | Roughly twice the memory bandwidth of the RX 9060 XT at a similar price, which helps memory-bound LLM decode. |
| Radeon RX 9070 XT | `gfx1201` (RDNA4) | 16 GB | 256-bit / ~640–645 GB/s | ~$700–$950+ | Wave32, WMMA, BF16, FP8 | High-bandwidth RDNA4 + FP8; more card than you need if you only want basic KFD queue tests. |
| Radeon RX 7900 XT / XTX (used) | `gfx1100` (RDNA3) | 20–24 GB | 320–384-bit / 800–960 GB/s | ~$550–$750 | Wave32, WMMA, BF16 | Strong choice if you want to run 27B–32B local LLMs on the same box you use for `gfx1100` kernel work. |
| Radeon 780M / 890M APU (Phoenix / Strix Point) | `gfx1103` / `gfx1150` | ~16–48 GB (shared) | LPDDR5X / ~102–136 GB/s | Mini-PC | Wave32, WMMA, BF16, unified memory | Quiet SSH test box for `unified_memory = true` paths without needing `HSA_OVERRIDE_GFX_VERSION`. |
| Ryzen AI Max+ 395 (Strix Halo) | `gfx1151` (RDNA3.5 APU) | Up to 96–112 GB (of 128 GB) | 256-bit LPDDR5X / ~256 GB/s | ~$1,800–$2,300 | 40 CUs, Wave32, WMMA, BF16, zero-copy unified memory | Single-box host for 70B+ and large MoE models. AMDA reads unified GTT size (`mem_info_gtt_total` / `mem_banks` `heap_type 0`) and maps `cudaMallocHost`/`cudaMallocManaged` zero-copy via `USERPTR`. |

### M9 single-process multi-GPU benchmark

Build for 2, 4 or 8 ranks. Omitting `-DNRANKS` selects eight. Choose idle devices
with `CUDA_VISIBLE_DEVICES` in the desired rank order before running the example.

```bash
cargo build --release --workspace
bash scripts/install_dropin_shims.sh target/release dist/lib
cc -std=c11 -O2 -DNRANKS=2 -Icrates/amda-cuda/include -Icrates/amda-cublas/include \
  -Icrates/amda-nccl/include examples/c_m9_nccl_bench.c -Ltarget/release \
  -lamda_nccl -lamda_cublas -lamda_cuda -lm -o target/release/c_m9_nccl_bench
AMDA_BACKEND=kfd LD_LIBRARY_PATH="$PWD/dist/lib:${LD_LIBRARY_PATH:-}" \
  target/release/c_m9_nccl_bench
```

Use `--allreduce-only` or `--tp-only` to isolate a sweep. Check the exit status
and `SUMMARY: failures=0`. Accuracy checks run before timing and sample collective
outputs on every rank. For TP, the mode column reports the requested fusion
policy. Pipelined rows synchronize after the entire batch of launches.
In-place AllReduce checks a nonzero input once, then uses zeros during
timing to avoid overflow from repeatedly reducing the previous sum.

Both the two-rank and four-rank sweeps completed on PCIe Radeon AI PRO
R9700 GPUs (gfx1201, KFD). The default eight-rank configuration was
compile-tested only. This example uses one process with `ncclCommInitAll`.
Cross-process IPC needs a separate `ncclCommInitRank` test.

## 2. Cloud testing on MI300X and MI325X (`gfx942`)

For datacenter CDNA3 runs, spin up an MI300X (`gpu-mi300x1-192gb-devcloud` or `gpu-mi300x8-1536gb-devcloud`, `$1.99` / `$15.92/hr` on `api.devcloud.amd.com`) or MI325X (`gpu-mi325x1-256gb`, 256 GB HBM3E) Droplet (`gfx942`, Wave64, MFMA, FP8, 304 CUs, 8 XCCs). That lets you test AMDA back-to-back against Stock ROCm 10.2 on the exact same machine.

On live MI325X (`M8.7`) and DevCloud MI300X (`M8.8`, `5/5` stress runs, `0` `dmesg` faults) over direct `/dev/kfd` with no `/opt/rocm` libraries loaded, AMDA reaches `834.11 TFLOP/s` (`1.01×` ROCm) on MI325X `4096³` BF16, `747.49 TFLOP/s` (`0.98×`) on MI300X `4096³` FP16, `1,488.50` / `1,365.62 TFLOP/s` (`0.98–0.99×`) on FP8 `E4M3×E5M2`, and `248.18 TFLOP/s` (`1.02×`) on `1024³`. On `llama.cpp`, it beats Stock ROCm across `Qwen2.5-0.5B` (`1,007.30 tok/s` `tg128` `1.28×`, `20,214 tok/s` `pp128` `1.25×`) and `Qwen2.5-7B` (`14,970–17,594 tok/s` `pp512` `1.19–1.28×`, `337.33 tok/s` `tg64` `1.12×`); see [BENCHMARKS.md](BENCHMARKS.md), [gfx942-20261215-m88.md](hardware_reports/gfx942-20261215-m88.md), and [gfx942-20261215-m87.md](hardware_reports/gfx942-20261215-m87.md).

Once you SSH into the VM:

```bash
# Make sure your user is in render/video for /dev/kfd and /dev/dri/renderD* (re-login if changed)
groups | grep -qE '\b(render|video)\b' || sudo usermod -aG render,video "$USER"

# Run Stage 1 MI300X hardware bringup
./scripts/mi300x_stage1.sh
```

[mi300x_stage1.sh](../scripts/mi300x_stage1.sh) checks `/dev/kfd`, `/dev/dri/renderD*`, `num_xcc`, and `mem_banks`, then locates `opt`, `llc`, `ld.lld`, and `llvm-objdump` (from system paths, `/opt/rocm/llvm/bin`, or Rust's bundled `ld.lld`). From there it runs `cargo test --workspace`, builds the release CUDA/cuBLAS/cuBLASLt/NVML shims into `dist/lib`, inspects the GPU with `amda info`, and runs `c_vector_add` (at both `AMDA_TIER=1` and `AMDA_TIER=0`), `c_nvcc_abi`, `c_llama_mvp`, and `amda demo` (`AMDKFD_IOC_WAIT_EVENTS` interrupts and live Tier 0 -> Tier 1 code-object hot-swap) against `AMDA_BACKEND=kfd`.

Other providers with on-demand MI300X instances:

| Cloud provider | Approx. MI300X rate | Notes |
| :--- | :---: | :--- |
| AMD Developer Cloud | ~$1.99–$2.59 / GPU-hr | Default pick for 1× MI300X and MI325X Droplets. |
| Vultr (Spot) | ~$1.85 / GPU-hr (~$3.99 on-demand) | Cheapest burst rate if preemptible VMs are fine. |
| RunPod | ~$2.39 / GPU-hr | Self-serve on-demand instances (availability varies). |
| Hot Aisle | ~$2.99 / GPU-hr | Minute-billed bare-metal and VM nodes (`8× MI300X OAM` tested in M9). |

## 3. Hardware to skip for bringup

- Radeon RX 6000 (`gfx1030`, RDNA2) uses older GFX10 instruction encodings (`s_endpgm = 0xBF810000` vs. `0xBFB00000` on GFX11+) and has no WMMA, BF16, or FP8 hardware.
- Instinct MI50 and Radeon VII (`gfx906`) predate MFMA matrix instructions (introduced in `gfx908`) and were dropped from recent ROCm driver branches.
- macOS and eGPU setups cannot open Linux `/dev/kfd` or map user-mode AQL rings.

## 4. Running local LLMs on consumer cards and APUs

Consumer Radeon GPUs and Ryzen APUs handle 7B to 32B quantized (`Q4` / `FP8`) local LLMs well, subject to VRAM capacity and memory bandwidth. Single-stream token decode is mostly memory-bandwidth bound:

$$\text{tok/s} \approx 0.75 \times \frac{\text{Memory Bandwidth (GB/s)}}{\text{Active Model Weights (GB)}}$$

| GPU | VRAM | Bandwidth | Practical Q4 models | Typical decode speed (Q4) |
| :--- | :---: | :---: | :--- | :--- |
| RX 7600 | 8 GB | 288 GB/s | 7B–8B (short/medium context) | ~40–45 tok/s (8B) |
| RX 9060 XT 16 GB | 16 GB | ~322 GB/s | 8B–14B with headroom, 20B–24B tight | ~45 tok/s (8B) / ~25 tok/s (14B) |
| RX 7800 XT (used) | 16 GB | 624 GB/s | 8B–14B with headroom, 20B–24B tight | ~85 tok/s (8B) / ~50 tok/s (14B) |
| RX 9070 XT | 16 GB | ~640 GB/s | 8B–14B + FP8 models | ~90 tok/s (8B) / ~55 tok/s (14B) |
| RX 7900 XT / XTX (used) | 20–24 GB | 800–960 GB/s | 27B–32B dense & 30B MoE (long context) | ~35–45 tok/s (32B dense) / 100+ tok/s (30B-A3B MoE) |
| Ryzen AI Max+ 395 (`gfx1151`, 128 GB Strix Halo) | 96–112 GB GTT | ~256 GB/s | 70B Q4/Q8 dense & 100B–235B MoE | ~12–16 tok/s (70B Q4) / 40–65 tok/s (MoE) |

### Trade-offs by VRAM tier

8 GB cards (`RX 7600`) fit 7B–8B models and are plenty for testing AMDA's `llama.cpp` or `vLLM` kernels, though long-context KV caches fill 8 GB quickly. At 16 GB, both the `RX 9060 XT` and a used `RX 7800 XT` hold 14B Q4 models with comfortable KV cache headroom: pick the 9060 XT if you want RDNA4 and native FP8 testing, or the 7800 XT if you want roughly double the `tok/s` from its 256-bit bus.

Moving up to 20–24 GB (`RX 7900 XT/XTX`) fits 27B–32B dense models and fast 30B MoE models in VRAM. Dense 70B+ models (~40+ GB at Q4) won't fit on a single 24 GB card; you either need multiple discrete GPUs or a high-RAM unified-memory box like a 128 GB Strix Halo APU, trading decode bandwidth (~256 GB/s) for memory capacity.

### RDNA3 mini-PCs (`gfx1103`, Radeon 780M)

If you don't have a Linux desktop with a free PCIe x16 slot, a Ryzen 7 Phoenix or Hawk Point mini-PC (`gfx1103`, 12 CUs, e.g. a 24 GB unit) gives you real GFX11 ISA execution (`s_endpgm = 0xBFB00000`, Wave32, WMMA, BF16), mainline Linux `/dev/kfd` queues, and coherent `unified_memory = true` testing in a quiet box over SSH. Stock ROCm has historically needed `HSA_OVERRIDE_GFX_VERSION=11.0.0` on `gfx1103`; AMDA targets `gfx1103` directly without overrides.

By default, upstream `amdgpu`/TTM caps iGPU GTT allocations at half of system RAM (~12 GB on a 24 GB box). Raising the `ttm.pages_limit` and `amdgpu.gttsize` kernel parameters opens up ~16–20 GB of unified GPU memory on 24 GB of soldered LPDDR5. Dual-channel LPDDR5 bandwidth (~102–120 GB/s) and 12 CUs keep decode around `14–18 tok/s` on 7B–8B Q4 models and `8–10 tok/s` on 14B Q4 models; if you plan to run 30B MoE models on an APU, get 32 GB+ of RAM so weights, KV cache, and the OS do not swap.
