# Hardware test reports

This directory holds hardware test reports recorded across AMD GPU targets.

Each report logs:
- GPU ISA target, VRAM size, and SIMD/XCC counts
- Active backend (`kfd` or `mock`) and git commit hash
- Host OS, kernel version, Rust toolchain, and LLVM binaries
- `cargo test --workspace` pass/fail status
- `amda bench` timings and `amda info` output

## Submitting a report

If you have an AMD GPU that isn't covered here yet, run:

```bash
./scripts/hardware_report.sh [--iters 50] [--target gfxXXXX]
```

The script checks `/dev/kfd` on Linux (or falls back to `MockBackend` on macOS), runs `cargo test --workspace` and `amda bench`, and writes a Markdown report to `docs/hardware_reports/<gpu>-<date>-<sha>.md`. Commit the generated file in your PR:

```bash
git add docs/hardware_reports/gfx1100-20260101-abc1234.md
git commit -m "hardware: add gfx1100 test report on RX 7900 XTX"
```

## File naming

Report filenames use `<gfx_target>-<YYYYMMDD>-<short_sha>.md`, for example:
- `gfx1100-20260310-a1b2c3d.md` (RDNA3, RX 7900 series)
- `gfx942-20260310-a1b2c3d.md` (CDNA3, MI300X / MI325X)
- `gfx1200-20260310-a1b2c3d.md` (RDNA4, RX 9000 series)

## GPUs we need tested

Right now live `/dev/kfd` coverage is heavily concentrated on `gfx942`. Reports from any of the targets below help close that gap:
- RDNA3 and RDNA3.5: `gfx1100`, `gfx1101`, `gfx1102`, `gfx1103`, `gfx1150`, `gfx1151` (RX 7000 cards, Radeon 780M/890M, 128 GB Strix Halo Radeon 8060S)
- RDNA4: `gfx1200`, `gfx1201` (RX 9060 XT, RX 9070 XT)
- CDNA1, CDNA2, and CDNA4: `gfx908`, `gfx90a`, `gfx950` (Instinct MI100, MI210/MI250X, MI350X)

See [HARDWARE_TESTING.md](../HARDWARE_TESTING.md) for local card notes and cloud options.
