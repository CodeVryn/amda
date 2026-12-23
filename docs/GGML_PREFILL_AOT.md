# Rebuilding GGML prefill kernels

The [native kernel policy](NATIVE_KERNEL_AOT.md) uses one entry per module
and qualified ISA. Both Q and K share one rotary module. Normal builds use
the embedded bundle and need no offline AMD toolchain.

## Release checklist

Use Rust with the repository lockfile and put AMD clang and ld.lld on PATH.
For byte-for-byte checks use the ROCm 10.1 LLVM build (clang 24.0.0git,
revision `d6f6cb691863e9258034ab48c1dfce21689d5606`). A full rebuild also
needs the usual AMDA builtin compiler tools. From the repository root run
one of the following workflows.

```bash
script=crates/amda-runtime/kernels/build.sh
# Verify the checked-in pack by rebuilding the native sources.
bash "$script" --check

# Add or refresh native entries while retaining other keys.
bash "$script" --update updated.amda-aot

# Regenerate builtins plus native entries into a fresh file.
bash "$script" --full release.amda-aot
bash "$script" --check release.amda-aot
```

**Plain `amda bundle --builtin` omits these modules.** The wrapper stages
only freshly compiled objects in a temporary cache, passes it to the CLI
with `--from-cache` and compares the decompressed entries with those objects
before writing the candidate. Review the other entries and replace
`crates/amda-compiler/assets/core_builtin.amda-aot` with the chosen candidate.
Run `cargo test --locked -p amda-compiler embedded_prefill_entries_survive_full_rebuilds`
to verify the embedded entries without external packs or clang. Commit the
sources and bundle together. Keep intermediate HSACOs out of Git.

## Keys to preserve

The [shared manifest](../crates/amda-compiler/src/ggml_prefill.rs) derives keys
with `ArtifactCache::compute_aot_key`, `gfx1201`, `Tier1Optimizing` and the
tag bytes below. These examples apply to `amda-compiler-v0.9.0-m9`.

| Tag | Required from | Key |
| --- | --- | --- |
| `ggml-rotary-v1` | #131 | `e80f6308410e163b460bf751d0ee0e5068b825c110bbfa0a9f447c2bbeeb30c4` |
| `ggml-masked-attention-v1` | #132 | `e6b1f178a504970d487f5b30ac2edcfad3a07256151274123b95544421248542` |

Both keys are required. Masked attention uses a separate Wave32 module.
Bump the tag on code or launch ABI changes. Recompute keys after a compiler
epoch change. Use a clean rebuild to retire stale keys since a merge keeps
them. An external pack with a matching key takes precedence. The runtime
checks the target, symbols and launch metadata before loading a module per
device context. Missing or invalid entries leave the original path available.
Set `AMDA_DISABLE_AOT=1` to disable AOT or `AMDA_DISABLE_NATIVE_ROTARY=1`
to bypass rotary. Use `AMDA_DISABLE_NATIVE_FATTN=1` to bypass native attention.
