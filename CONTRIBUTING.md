# Contributing to AMDA

## Clean-room policy

AMDA is built under clean-room engineering practices (without claiming formal third-party legal certification) to keep users and contributors on solid ground. Contributors must not copy, decompile, or derive code from proprietary NVIDIA CUDA, cuBLAS, cuBLASLt, NVML, or other closed-source vendor headers, binaries, or internal docs.

Write interfaces, lowering passes, kernel descriptors, and runtime shims from scratch using public specifications: the PTX ISA manual, ELF64 and AMDHSA specs, Linux `/dev/kfd` UAPI headers, public open-source compiler ABI conventions (such as LLVM and Clang), and AMDA's own C headers under `crates/*/include/`.

## Licensing and contributor rights

AMDA's open-core workspace crates use the Apache License, Version 2.0 (see [LICENSE](LICENSE) and [NOTICE](NOTICE)).

When you open a pull request, you confirm that:
1. The work is original (or properly attributed under compatible open-source terms that respect our clean-room policy) and you have the legal right to submit it under Apache-2.0.
2. Commercial or enterprise licensing of AMDA may require a Contributor License Agreement (CLA) before merging external changes.

## Pre-PR checks

Make sure workspace tests, the Linux cross-check, and Clippy pass with zero warnings before opening a pull request:

```bash
RUSTFLAGS="-D warnings" cargo test --workspace
RUSTFLAGS="-D warnings" cargo check --workspace --target x86_64-unknown-linux-gnu
cargo clippy --workspace --all-targets -- -D warnings
```

## Hardware test reports

If your change touches the compiler, HAL, runtime, or any crate in the GPU execution path, attach a hardware report from real AMD silicon (or `MockBackend` if you don't have an AMD GPU handy):

```bash
./scripts/hardware_report.sh [--iters 50] [--target gfxXXXX]
```

The script detects your GPU from `/dev/kfd`, runs `cargo test --workspace` and `amda bench`, and writes `docs/hardware_reports/<gpu>-<date>-<sha>.md`. Commit that file with your branch:

```bash
git add docs/hardware_reports/gfx1100-20260101-abc1234.md
git commit -m "hardware: add gfx1100 test report"
```

We especially need reports from GPUs not yet represented in `docs/hardware_reports/`. Check [docs/hardware_reports/README.md](docs/hardware_reports/README.md) for the list of untested targets and [docs/HARDWARE_TESTING.md](docs/HARDWARE_TESTING.md) for local hardware notes and cloud rental options (around $2/hr for an MI300X VM on AMD Developer Cloud).
