# Proposal for target-specific native kernels in the AMDA AOT bundle

**Status** — Proposed for discussion. This document describes a packaging and
dispatch policy. It makes no change to the runtime or the shipped bundle.

## Decision requested

Ship the native GGML rotary and masked attention kernels for `gfx1201` through
[`core_builtin.amda-aot`](../crates/amda-compiler/assets/core_builtin.amda-aot)
using the existing ahead-of-time (AOT) key scheme and loader. Keep the source
and build recipe in the repository. The generated AMD GPU code objects
(HSACOs) would ship only inside the bundle.

Keeping individual HSACOs beside the runtime makes each binary diff small,
but gives the release process a second set of objects to track. A single
bundle keeps the existing distribution and verification path. Its main cost
is that concurrent kernel changes can conflict in the binary asset. The
regeneration procedure below lets a maintainer replay a change against the
latest bundle.

## Share implementations and select code for the active device

Separate the choice of source implementation, compiled target and launch
policy. The [tile compiler](../crates/amda-compiler/src/tile.rs) already
shares matrix operations by family. A rotary kernel can share wave operations
without requiring matrix instructions.

| Implementation examples | Example compilation targets | What can vary at launch |
| --- | --- | --- |
| CDNA, Wave64 MFMA | `gfx942`, `gfx950` | Tile size and split count |
| RDNA3 / 3.5, Wave32 WMMA | `gfx1100`, `gfx1101`, `gfx1151` | Tile size and workgroup count |
| RDNA4, Wave32 WMMA | `gfx1200`, `gfx1201` | Tile size and workgroup count |

Each specialization declares its own supported targets. Generate one code
object per module and supported [`IsaTarget`](../crates/amda-elf/src/elf64.rs).
A module may export several kernels. Cards with the same target can share
the object. Use
[`HardwareFeatures`](../crates/amda-hal/src/device.rs), CU count and problem
shape to tune dispatch when measurements justify it. Keep board names out of
the artifact key.

```text
Offline build                          Runtime
                                       CUDA application
  CDNA       RDNA3/3.5       RDNA4            |
  MFMA       WMMA            WMMA       AMDA runtime
    |          |               |              |
    +----------+---------------+       Active ISA and features
               |                              |
    Compile for selected targets       Eligible launch? ---- no ----+
               |                              | yes                 |
               v                              v                     |
       Unified AOT bundle ------------> Valid object? ------ no ----+
                                              | yes                 |
                                              v                     v
                                        Native launch        Normal PTX path
```

## Build and update the bundle

1. Keep the kernel sources, toolchain version, flags and regeneration recipe
   in the repository. Compile offline into a temporary directory. Ordinary
   Cargo builds and application startup should not need a new compiler.
2. Have the generator and runtime share a versioned module tag and
   [`ArtifactCache::compute_aot_key`](../crates/amda-compiler/src/cache.rs).
   Use the actual target and `Tier1Optimizing`. Bump the affected tag when
   code generation or the kernel ABI changes. Keep the GGML keys distinct
   from the existing general FlashAttention module.
3. Validate each generated object's ISA, exports and argument metadata.
   Stage it as `<hex-key>.hsaco` in a clean directory. The proposed release
   script would run `amda bundle --builtin --from-cache "$staged" -o "$candidate"`
   for a full rebuild. Running `--builtin` alone today omits these modules.
   For an incremental update, start with the latest upstream bundle and use
   the existing [bundle command](../crates/amda-cli/src/main.rs).

   ```sh
   amda bundle --merge-aot "$base" --from-cache "$staged" \
       --targets gfx1201 -o "$candidate"
   amda bundle --inspect "$candidate"
   ```

4. Use `AotIndex` to check the expected keys and decompressed bytes before
   replacing the asset. The summary from `--inspect` alone cannot verify this.
   The CLI imports existing keys, so a tag bump leaves the old key in place.
   Use a clean rebuild or explicitly retire superseded keys when changing
   versions. Commit the sources and updated bundle. Keep staging files local.

## Dispatch and fallback

Check the backend, exact target, required features, registered signature,
argument layout, dimensions, strides and stream or capture constraints before
substitution. A family match alone cannot authorize an ISA-specific launch.

Use [`lookup_aot_hsaco`](../crates/amda-compiler/src/aot.rs) so external packs
retain precedence over the embedded bundle. Validate the returned ELF target,
symbol, wave size and kernel argument ABI. Load once per device context and
module key, reuse the handles, and release the object with its context. Each
device in a multi-GPU process makes its own selection.

If AOT or the specialization is disabled, an entry is absent, or validation
fails, use normal resolution before submitting any work. Preserve ordinary
errors if that path is unavailable. Once work has been submitted, propagate
errors without replaying the launch through PTX.

## First implementation and acceptance checks

1. [#131](https://github.com/cleett/amda/pull/131) would introduce the shared
   build and lookup path with one `gfx1201` rotary module exporting Q and K.
2. [#132](https://github.com/cleett/amda/pull/132) would add a second
   `gfx1201` module for masked GQA using the same mechanism.
3. [#133](https://github.com/cleett/amda/pull/133) would reuse that module for
   eligible registered launches and defer PTX compilation. Keep the ordinary
   path available for unsupported launches of the same registered function.

For each step, verify reproducible generation with the pinned toolchain,
unchanged unrelated entries, lookup without external LLVM, and a miss for
unqualified targets such as `gfx1200`. Test wrong metadata, shape and capture
fallbacks, `AMDA_DISABLE_AOT=1` and the per-kernel opt-outs
(`AMDA_DISABLE_NATIVE_ROTARY=1` and `AMDA_DISABLE_NATIVE_FATTN=1`).

On real hardware, compare [registered kernels](../examples/c_prefill.cpp)
against CPU references and check [model outputs](../examples/llama_qwen_compare.md).
Report empty-cache startup, warm-cache process restart and steady-state timing
separately. Add further targets independently after numerical and performance
validation on those devices.
