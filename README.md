# AMDA

Run unmodified NVIDIA CUDA binaries on AMD GPUs without ROCm, `nvcc`, or external Rust crates.

## What it is

AMDA is a clean-room GPU runtime and compiler written in `std`-only Rust. Point `LD_LIBRARY_PATH` at it (or wrap a command with `amda-run`) and unmodified CUDA, cuBLAS, cuBLASLt, NCCL, and NVML binaries talk straight to the Linux kernel through `/dev/kfd`, 64-byte HSA AQL queues, and xGMI or PCIe peer mappings.

You don't need a 10 to 25 GB `/opt/rocm` install. The standalone core runtime is roughly `13.4 MiB` as a tarball (`amda-core-linux-x86_64.tar.gz`) or `7.1 MiB` as a Debian/Ubuntu `.deb`, with `42` pre-compiled multi-SKU AMDGPU HSACO modules (`7.0 MiB` LZ4) embedded inside. Existing `sm_61` through `sm_90` CUDA binaries and upstream wheels (`PyTorch 2.16` `cu130`, `Triton 3.9`, `vLLM 0.35` V1, `llama.cpp`, and custom `.cu`/PTX apps) run without recompilation against drop-in `libcuda.so.1`, `libcudart.so.12`/`.13`, `libcublas.so.12`/`.13`, `libcublasLt.so.12`/`.13`, `libnccl.so.2`, `libnvrtc.so.12`/`.13`, `libcurand.so.10`, `libcudnn.so.9`, and `libnvidia-ml.so.1` shims. When you do want to build `.cu` files from source, `amda cc` and [`scripts/amda-nvcc`](scripts/amda-nvcc) compile directly to AMDGPU ELF64 with upstream Clang instead of `nvcc`.

Cold kernel compilation goes through a pure-Rust Tier 0 native ISA JIT in `54–134 µs`, and pre-baked single-doorbell AQL graphs dispatch in roughly `4.8 µs`. Heavy math paths use hand-scheduled CDNA3 `.s` (`SIA3`) GEMMs, INT8-MFMA `MMQ` kernels, whole-layer LLM graph fusion, and direct 8-rank xGMI4 collectives.

## Performance summary

Numbers below come from back-to-back runs on the same hardware against Stock ROCm 10.2 (`ggml-hip`, `hipBLASLt`, and `RCCL`). In every row, AMDA is running an unmodified CUDA binary (`sm_61`, or `llama.cpp` `b13146` / `b13603` `sm_89`) with no `/opt/rocm` userspace libraries loaded. New LLM benchmarks standardize on `Qwen4-35B-A3B` variants via [`scripts/bench_qwen4.sh`](scripts/bench_qwen4.sh); older `Qwen2.5`/`Qwen3.8` models and prior progression runs live in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

| Workload | Hardware | AMDA | Stock ROCm 10.2 | Speedup / parity | Report |
| --- | --- | ---: | ---: | ---: | --- |
| 8× `AllReduce` `4 KiB` / `256 KiB` (`f16`) | 8× MI300X OAM | `18.97` / `26.11 µs` | `180.1` / `184.6 µs` | `7.1×–9.5×` faster | [`m9`](docs/hardware_reports/gfx942-20261216-m9-hotaisle.md) |
| 8× Fused TP Decode (`4096×512` `f16`) | 8× MI300X OAM | `32.64 µs` (`fused-pipe`) | `196.20 µs` (`hip-graph`) | `6.0×` faster | [`m9`](docs/hardware_reports/gfx942-20261216-m9-hotaisle.md) |
| 8× `AllReduce` `128 MiB` (`f32`) | 8× MI300X OAM | `275.95 GB/s` | `269.19 GB/s` | `1.03×` xGMI parity | [`m9`](docs/hardware_reports/gfx942-20261216-m9-hotaisle.md) |
| `Qwen4-35B-A3B Q8_0` 1-GPU (`pp512` / `tg128`, `b13603` / `b13146`) | MI300X (DO) | **`7,641.4`** / **`138.7`** (`b13603`); **`7,846.8`** / **`137.4`** (`b13146`) | `6,860.8` / `136.2`; `6,666.3` / `137.4` (`ggml-hip`) | **`+11.4%` / `+1.9%`**; **`+17.7%` / `100.0%`**, `0` faults | [`v36`](https://github.com/cleett/amda/pull/138) |
| `Qwen4-35B-A3B UD-Q4_K_M` 1-GPU (`pp512` / `tg128`, `b13603` / `b13146`) | MI300X (DO) | **`7,539.0`** / **`133.8`** (`b13603`); **`7,782.9`** / **`133.3`** (`b13146`) | `6,902.0` / `132.4`; `6,732.5` / `131.9` (`ggml-hip`) | **`+9.2%` / `+1.1%`**; **`+15.6%` / `+1.0%`**, `0` faults | [`v36`](https://github.com/cleett/amda/pull/138) |
| `Qwen4-35B-A3B Q8_0` 8× DP (`444.2B` params) | 8× MI300X OAM | `770.9 tok/s` (`31,339` pp) | n/a (`129.5` 1-GPU) | `0` failures (`25/25` soak) | [`m9`](docs/hardware_reports/gfx942-20261216-m9-hotaisle.md) |
| `4096³` BF16 / FP8 GEMM | MI325X | `834.1` / `1,488.5 TF/s` | `828.8` / `1,499.1 TF/s` | `1.01×` / `0.99×` | [`m87`](docs/hardware_reports/gfx942-20261215-m87.md) |
| 8× Node FP8 GEMM (`200` iters) | 8× MI300X OAM | `10.133 PFLOP/s` | n/a | `1.27–1.31 PF/s` per GPU | [`m9`](docs/hardware_reports/gfx942-20261216-m9-hotaisle.md) |
| `4096³` FP16 / FP8 GEMM (`gfx950` asm DB-LDS) | MI355X | `1,435.9` / `2,769.6 TF/s` | `1,750.6` / `2,898.1 TF/s` | `0.82×` / `0.96×` (`+21%` / `+53%` vs `#42`) | [`#46`](https://github.com/cleett/amda/pull/46) |
| GQA FlashAttention-2 (`28Q/4KV`) | MI325X / MI300X | `264.9` / `260.7 TF/s` | n/a | `0` accuracy failures | [`BENCHMARKS.md`](docs/BENCHMARKS.md) |

## Tested hardware

AMDA has no GPU allowlists and generates code for datacenter CDNA, consumer RDNA, and unified-memory APUs. Here is what has actually run on silicon: CDNA3 (`gfx942`: MI300X and MI325X) is verified by us on live `/dev/kfd` hardware, and community testers have verified CDNA4 (`gfx950`), RDNA2 (`gfx1030`, `gfx1032`), RDNA3/3.5 (`gfx1102`, `gfx1103`, `gfx1151`), and RDNA4 (`gfx1201`) on their own machines.

| GPU family | Targets | Verification status | Results |
| --- | --- | --- | --- |
| 8× AMD Instinct MI300X OAM (`gfx942`, `1.536 TiB` HBM3, `56` xGMI links) | `gfx942` | Live `/dev/kfd` bare metal ([Hot Aisle](https://hotaisle.xyz)) | `10.13 PF/s` FP8, `18.97 µs` 4 KiB AllReduce, `724.6 tok/s` 8× 27B Q4_0 (`delta=0` `dmesg` faults) |
| 1× AMD Instinct MI300X VF (`gfx942`, `192 GiB` HBM3) | `gfx942` | Live `/dev/kfd` cloud VM (AMD DevCloud) | `1.28×` ROCm on 0.5B decode, `1.19×` on 7B prefill, `248.2 TF/s` `1024³` FP16; unmodified `PyTorch 2.16` + `Triton 3.9` + `vLLM 0.35` V1 ([`m10-1x`](docs/hardware_reports/gfx942-20261217-m10-1x.md)) |
| 1× AMD Instinct MI325X (`gfx942`, `256 GiB` HBM3E) | `gfx942` | Live `/dev/kfd` cloud VM (AMD DevCloud) | `834.1 TF/s` `4096³` BF16 (`1.01×` ROCm), `1,488.5 TF/s` FP8, `264.9 TF/s` GQA FA2 |
| 1× AMD Instinct MI355X OAM (`gfx950`, `288 GiB` HBM3E, Dell PowerEdge XE9785L) | `gfx950` | Community-verified on live `/dev/kfd` bare metal | `hardware_report.sh` PASS, all `c_m3a`/`c_m3b`/`c_m8` accuracy gates pass (FP8 `err` `0.00037`/`0.00049`); `4096³` FP16 **`1,435.9 TF/s`** (`0.82×` ROCm 10.2), BF16 **`1,413.3 TF/s`** (`0.82×`), FP8 **`2,769.6 TF/s`** (`0.96×`), GQA FA2 `302.7 TF/s` ([`#46`](https://github.com/cleett/amda/pull/46), [`#42`](https://github.com/cleett/amda/pull/42), [`gfx950`](docs/hardware_reports/gfx950-20261219-735b3ad.md)) |
| Ryzen AI Max "Strix Halo" APU (`gfx1151`) | `gfx1151` | Community-verified on live `/dev/kfd` ([#1](https://github.com/cleett/amda/issues/1)) | `cargo test --workspace` 164 passed / 0 failed, `amda demo` 3/3, no kernel faults |
| RDNA3 dGPU and APU (`gfx1102`, `gfx1103`) | `gfx1102`, `gfx1103` | Community-verified on live `/dev/kfd` ([#2](https://github.com/cleett/amda/issues/2)) | Workspace tests and `amda bench` pass with no kernel faults on both |
| RDNA4 (`gfx1201`: RX 9070 XT, Radeon AI PRO R9700) | `gfx1200`, `gfx1201` | Community-verified on live `/dev/kfd` ([#13](https://github.com/cleett/amda/pull/13), [#27](https://github.com/cleett/amda/pull/27), [#104](https://github.com/cleett/amda/pull/104), [#105](https://github.com/cleett/amda/pull/105), [#126](https://github.com/cleett/amda/pull/126)) | RX 9070 XT passes `llama-b13146` CUDA 12.8 & 13.5 (`124/124`, closed [#7](https://github.com/cleett/amda/issues/7)); R9700 on a Dell PowerEdge R770 ([`gfx1201`](docs/hardware_reports/gfx1201-20261221-9780160.md)): `hardware_report.sh` PASS, `92.3 TF/s` `4096³` FP16 (`0.61×` ROCm 10.1), BF16 FA2 and PagedAttention fixes landed ([#71](https://github.com/cleett/amda/pull/71), [#104](https://github.com/cleett/amda/pull/104), [#107](https://github.com/cleett/amda/pull/107), closed [#67](https://github.com/cleett/amda/issues/67)) |
| RDNA2 (`gfx1030`, `gfx1032`: RX 6800 XT, RX 6600, PRO V620) | `gfx1030` | Community-verified on live `/dev/kfd` ([#29](https://github.com/cleett/amda/pull/29), [#59](https://github.com/cleett/amda/pull/59), [#61](https://github.com/cleett/amda/pull/61), [report](docs/hardware_reports/gfx1030-20261221-cbd0f2e.md)) | `Q6_K` alignment, `-unaligned-access-mode`, TF32 MMA emulation, and partial-warp `shfl.down` clamps verified on RX 6600 / RX 6000; PRO V620 `sm_89` LDS limit tracked in [#44](https://github.com/cleett/amda/issues/44) |
| CDNA1/2 and other RDNA3/3.5 (`MI100`, `MI250X`, `RX 7900 XTX`, `Radeon 890M`) | `gfx908`, `gfx90a`, `gfx1100`, `gfx1101`, `gfx1150` | Not verified on live hardware (offline only: embedded AOT, `MockBackend`, `isa_verify`) | Offline compilation and `0`-spill `v_wmma` / `v_mfma` ISA checks pass, but live `/dev/kfd` execution is untested (see [hardware guide](docs/HARDWARE_TESTING.md)) |

> If you have a CDNA1/2/4 card, an RDNA2/3/3.5/4 GPU, or a Ryzen APU, hardware test reports and fixes are very welcome. PRO V620 (`gfx1030`) owners can help right now with [#44](https://github.com/cleett/amda/issues/44). Run `./scripts/hardware_report.sh` and open an issue or pull request with what worked or broke. See the [hardware guide](docs/HARDWARE_TESTING.md) and [CONTRIBUTING.md](CONTRIBUTING.md).

## What runs end to end

- Unmodified upstream CUDA Python stacks (`torch-2.16.0.dev20261102+cu130`, `triton-3.9.0`, `vllm-0.35.0` V1 `TRITON_ATTN`) run on `1× MI300X` after `amda python-setup`, passing ATen BF16/FP8 `_scaled_mm`, SDPA, `curand`, cross-process `cudaIpc*`, `expandable_segments`, Triton FP8 GEMM & causal FlashAttention-2, and `Qwen2.5-0.5B-Instruct` serving with `51` piecewise + `51` full CUDA graphs (`BAD_MAPS=0`, `DMESG_DELTA=0`; `8× MI300X` `TP=8` benchmarks pending multi-GPU availability).
- Unmodified `llama.cpp` (`sm_61`, `b13146`, and `b13603` `sm_89` CUDA builds) runs `Qwen4-35B-A3B` (`Q8_0` and `UD-Q4_K_M`, full 40-layer coherent GPU generation), historical `Qwen2.5`/`Qwen3.8` checkpoints (`BIT_EXACT_MATCH` on dense 27B), and 8-GPU layer-split `DeepSeek-V4.1-Flash-1214`, up to 32K context (`pp32768`) without OOMs.
- `c_m9_nccl_bench` passes 8-GPU `AllReduce`, `AllGather`, `ReduceScatter`, and fused tensor-parallel decode layer sweeps across `f16`, `bf16`, and `f32` (`SUMMARY: failures=0`).
- `amda-nvcc` compiles multi-kernel C++17 `.cu` builds with relocatable object linking while making zero `/usr/bin/nvcc` calls under `strace`.
- `c_m9_stress` runs 15 rounds of thread churn and 5,000 concurrent 8-GPU collective and graph replays alongside full-node 8× data-parallel LLM benchmarks with zero failures and zero new kernel or KFD faults in `dmesg`.

## How to run it

### Option 1: Install a Linux package

Download a release from [GitHub Releases](https://github.com/cleett/amda/releases) or install from the APT repository.

For Ubuntu 22.04+ and Debian 12+, the APT repository handles future upgrades:

```bash
curl -fsSL https://cleett.github.io/amda/apt/amda.gpg | sudo tee /usr/share/keyrings/amda-archive-keyring.gpg >/dev/null
cat <<'EOF' | sudo tee /etc/apt/sources.list.d/amda.sources >/dev/null
Types: deb
URIs: https://cleett.github.io/amda/apt
Suites: stable
Components: main
Architectures: amd64
Signed-By: /usr/share/keyrings/amda-archive-keyring.gpg
EOF
sudo apt-get update && sudo apt-get install -y amda
```

You can also install a standalone `.deb`, run the installer script on any `x86_64` distro (checks SHA-256), or unpack the tarball manually:

```bash
# Direct .deb on Debian / Ubuntu
curl -LO https://github.com/cleett/amda/releases/download/261222.157/amda_261222.157_amd64.deb
sudo apt install ./amda_261222.157_amd64.deb

# Generic Linux x86_64 installer
curl -fsSL https://raw.githubusercontent.com/cleett/amda/main/scripts/install.sh | bash

# Manual tarball unpack
tar -xzf amda-core-linux-x86_64.tar.gz -C /opt/amda
```

Check your GPUs with `amda doctor`, then run any unmodified CUDA binary through `amda-run` (which sets `LD_LIBRARY_PATH=/opt/amda/lib` and `AMDA_BACKEND=kfd` for that process without altering system library paths):

```bash
# Check GPU topology, xGMI peer links, and embedded AOT status
amda doctor

# Run an unmodified CUDA binary (e.g., llama.cpp built for sm_61 / CUDA 12 / 13.5)
amda-run ./llama-bench -m Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf -p 512 -n 128 -ngl 99

# Overlay a PyTorch / Triton / vLLM virtualenv onto AMDA shims (zero /opt/rocm or NVIDIA libs loaded)
amda python-setup --venv /path/to/venv
VLLM_ATTENTION_BACKEND=TRITON_ATTN amda-run /path/to/venv/bin/python -c "import torch, vllm; print(torch.cuda.get_device_name(0))"
```

On dual-socket servers (`2× Xeon` or `2× EPYC`), pin multi-GPU processes to each GPU's local NUMA socket (`numactl --cpunodebind=$NUMA --membind=$NUMA`) to avoid cross-socket launch jitter (`724.6–729.5 tok/s` aggregate across 8× MI300X).

### Option 2: Compile `.cu` files without `nvcc`

You need upstream Clang (`clang++` 18–22) installed:

```bash
# Single binary targeting PTX-free AMDGPU ELF64
amda cc examples/c_m5_clang_kernel.cu -o /tmp/c_m5_clang_kernel
amda-run /tmp/c_m5_clang_kernel

# Or pass amda-nvcc to CMake
cmake -B build -DCMAKE_CUDA_COMPILER="$(which amda-nvcc)"
```

### Option 3: Build and test from source

Source builds run on Linux (against real `/dev/kfd` or `MockBackend`) and on macOS (against the `MockBackend` virtual GPU):

```bash
# Workspace tests, Linux cross-check, and Clippy (0 external crates, 0 warnings)
RUSTFLAGS="-D warnings" cargo test --workspace
RUSTFLAGS="-D warnings" cargo check --workspace --target x86_64-unknown-linux-gnu
cargo clippy --workspace --all-targets -- -D warnings

# Inspect hardware or run MockBackend benchmarks without an AMD GPU
cargo run -p amda-cli -- doctor
AMDA_MOCK_DEVICES=8 AMDA_MOCK_ARCH=gfx942 cargo run -p amda-cli -- doctor
cargo run --release -p amda-cli -- bench --iters 50 --target gfx1100

# Build release libraries and install drop-in symlinks (libcuda.so.1, libcudart.so.12/13, libcublas*, libnccl.so.2, libnvidia-ml.so.1)
cargo build --release --workspace
./scripts/install_dropin_shims.sh target/release dist/lib
```

## Workspace and documentation

The workspace is split across 11 `std`-only crates: [`amda-elf`](crates/amda-elf), [`amda-compiler`](crates/amda-compiler), [`amda-hal`](crates/amda-hal), [`amda-runtime`](crates/amda-runtime), [`amda-cuda`](crates/amda-cuda), [`amda-cublas`](crates/amda-cublas), [`amda-nccl`](crates/amda-nccl), [`amda-nvml`](crates/amda-nvml), [`amda-nvrtc`](crates/amda-nvrtc), [`amda-compat`](crates/amda-compat), and [`amda-cli`](crates/amda-cli).

- [Architecture](docs/ARCHITECTURE.md): 5-layer stack, Tier 0/1 JIT, cross-kernel IR fusion, and KFD AQL rings
- [Roadmap](docs/ROADMAP.md): completed milestones `M0–M9` and Post-M9, `M10` `1× MI300X` verification (`8×` pending), and community `M9.5` bringup
- [M10 plan](docs/M10_PLAN.md): unmodified PyTorch, Triton, and vLLM serving (`1× MI300X` verified; `8×` pending hardware)
- [Benchmarks](docs/BENCHMARKS.md): reproducible Tier 0/1, AQL graph, `cublasLt`, `MMQ`, `llama.cpp`, and PyTorch/vLLM measurements
- [M10 1× MI300X report](docs/hardware_reports/gfx942-20261217-m10-1x.md): unmodified PyTorch 2.16, Triton 3.9, and vLLM 0.35.0 V1 verification data
- [M9 8× MI300X report](docs/hardware_reports/gfx942-20261216-m9-hotaisle.md): bare-metal 8-GPU xGMI4 and LLM verification data
- [Comparison](docs/COMPARISON.md) · [Open core](docs/OPEN_CORE.md) · [Hardware guide](docs/HARDWARE_TESTING.md) · [APT repository](docs/APT_REPOSITORY.md)

## Acknowledgments

<a href="https://hotaisle.xyz">
  <img src="https://console.hotaisle.app/favicon.svg" alt="Hot Aisle" width="56" />
</a>

Thanks to [Hot Aisle](https://hotaisle.xyz) ([hotaisle.xyz](https://hotaisle.xyz)) for providing bare-metal 8× AMD Instinct MI300X OAM (`ENC1-CLS01-SVR14`) compute credits to test and benchmark AMDA's xGMI4 collectives, fused tensor-parallel decode graphs, and 8-GPU LLM workloads.

## License and trademarks

Open-core crates are licensed under [Apache-2.0](LICENSE) (see [NOTICE](NOTICE) and [CONTRIBUTING.md](CONTRIBUTING.md)).

AMDA is an independent open-source project and is not affiliated with, sponsored by, or endorsed by NVIDIA Corporation or Advanced Micro Devices, Inc. `CUDA`, `cuBLAS`, `NVML`, and `nvcc` are trademarks or registered trademarks of NVIDIA Corporation; `AMD`, `Radeon`, `Instinct`, and `ROCm` are trademarks or registered trademarks of Advanced Micro Devices, Inc.
