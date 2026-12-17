//! M8 CDNA3/CDNA4 High-Throughput `32x32` AGPR Matrix-Core Kernels:
//! * `amda_tile256_gemm_{f16,bf16}` & `_lt_*`: `256x224` (`BK=64` FP16/BF16, `BK=128` FP8),
//!   512 threads (8 Wave64s, `8x1` wave grid, `waves-per-eu="2,2"`), `60 KiB` XOR-swizzled LDS
//!   (`32 KiB` A + `28 KiB` B), `7` `<16 x float>` AGPR accumulators (`112` AGPRs), `ds_read_b128`
//!   + `global_load_dwordx4` overlapped across 56 `v_mfma_f32_32x32` instructions per K-tile.
//! * `amda_tile_streamk_gemm_{f16,bf16}` & `_lt_*`: `128x128` 2-Pass Zero-Fence Split-K (`256` threads =
//!   4 Wave64s, `waves-per-eu="2,2"`, `32 KiB` XOR-swizzled LDS = `2 WGs/CU`), direct-epilogue fast path
//!   when `split_k <= 1`, and zero-atomic/zero-fence coalesced `ws_partials` write when `split_k > 1`.
//! * `amda_tile_splitk_reduce` & `amda_tile_splitk_reduce_lt`: Pass-2 reduction kernel (`0 B` LDS,
//!   `#0`) that sums coalesced `ws_partials` across `0..split_k` and writes `C` with fast/slow epilogue.

use crate::tile::{
    tile_bf16_mfma_supported, Bf16OperandAbi, GlobalElem, MfmaKind, LT_TILE_PAIRS, TILE_LT_BF16,
};
use amda_elf::{IsaTarget, KernelArgMetadata, KernelMetadata, ValueKind};
use std::fmt::Write as _;

/// 256x256 4x2-wave double-buffered AGPR FP16 GEMM kernel name.
pub const TILE256_GEMM_F16: &str = "amda_tile256_gemm_f16";
/// 256x256 4x2-wave double-buffered AGPR BF16 GEMM kernel name.
pub const TILE256_GEMM_BF16: &str = "amda_tile256_gemm_bf16";
/// Skinny-N 128x64 double-buffered AGPR FP16 GEMM kernel name.
pub const TILE_SKINNY_128X64_F16: &str = "amda_tile_skinny_128x64_f16";
/// Skinny-N 128x64 double-buffered AGPR BF16 GEMM kernel name.
pub const TILE_SKINNY_128X64_BF16: &str = "amda_tile_skinny_128x64_bf16";
/// Skinny-N 64x64 double-buffered AGPR FP16 GEMM kernel name.
pub const TILE_SKINNY_64X64_F16: &str = "amda_tile_skinny_64x64_f16";
/// Skinny-N 64x64 double-buffered AGPR BF16 GEMM kernel name.
pub const TILE_SKINNY_64X64_BF16: &str = "amda_tile_skinny_64x64_bf16";
/// Single-pass persistent Stream-K 128x64 FP16 GEMM kernel name.
pub const TILE_PERSIST_SK_128X64_F16: &str = "amda_tile_persist_sk_128x64_f16";
/// Single-pass persistent Stream-K 128x64 BF16 GEMM kernel name.
pub const TILE_PERSIST_SK_128X64_BF16: &str = "amda_tile_persist_sk_128x64_bf16";
/// Split-K 128x128 FP16 GEMM kernel name.
pub const TILE_STREAMK_GEMM_F16: &str = "amda_tile_streamk_gemm_f16";
/// Split-K 128x128 BF16 GEMM kernel name.
pub const TILE_STREAMK_GEMM_BF16: &str = "amda_tile_streamk_gemm_bf16";
/// Pass-2 Split-K reduction kernel name (`cublasGemmEx` / `Hgemm`).
pub const TILE_SPLITK_REDUCE: &str = "amda_tile_splitk_reduce";
/// Pass-2 Split-K reduction kernel name (`cublasLtMatmul` bias/relu/gelu).
pub const TILE_SPLITK_REDUCE_LT: &str = "amda_tile_splitk_reduce_lt";
/// Flat Pass-2 Split-K reduction kernel name (`amda_asm_gemm_*` `[split_k, N, M]` FP32 partials).
pub const TILE_SPLITK_REDUCE_FLAT: &str = "amda_tile_splitk_reduce_flat";
/// Kernarg bytes for 10-arg flat Pass-2 Split-K reduce kernel (`56 B`).
pub const TILE_SPLITK_REDUCE_FLAT_KERNARG_BYTES: u32 = 56;
/// Fused `64x64x64` direct `Q4_0 x F32/F16 -> F32/F16` MFMA GEMM kernel name.
pub const TILE_Q4_0_F32_MFMA_GEMM: &str = "amda_q4_0_f32_mfma_gemm";
/// Fused `128x128x64` direct `Q4_0 x F32/F16 -> F32/F16` MFMA GEMM kernel name.
pub const TILE_Q4_0_128_MFMA_GEMM: &str = "amda_q4_0_tile128_mfma_gemm";
/// Fused `256x128x64` (`512` threads, `2` B chunks/thread, `#5`) direct `Q4_0 x F32/F16 -> F32/F16` MFMA GEMM kernel name.
pub const TILE_Q4_0_256_MFMA_GEMM: &str = "amda_q4_0_tile256_mfma_gemm";
/// Zero-fence Pass-2 reduction kernel name for Q4_0 Split-K (`64x64` and `128x128`).
pub const TILE_Q4_0_SPLITK_REDUCE: &str = "amda_q4_0_splitk_reduce";

/// LDS stride in `i64` words per K-row (`16 * 8 = 128 B` = `64` FP16/BF16 or `128` FP8 elements).
const M8_LDS_STRIDE_I64: u32 = 16;
/// `i64` words per K-row for `64 B` double-buffered `16x16` tiles (`8 * 8 = 64 B`).
const M86_LDS_STRIDE_64B_I64: u32 = 8;
/// `i64` words for double-buffered A or B in `128x64` (`2 * 128 * 8 = 2048` -> `16 KiB`).
const SKINNY_128X64_LDS_A_WORDS: u32 = 2 * 128 * M86_LDS_STRIDE_64B_I64;
/// `i64` words for double-buffered B in `128x64` (`2 * 64 * 8 = 1024` -> `8 KiB`).
const SKINNY_128X64_LDS_B_WORDS: u32 = 2 * 64 * M86_LDS_STRIDE_64B_I64;
/// `i64` words for double-buffered A or B in `64x64` (`2 * 64 * 16 = 2048` -> `16 KiB`).
const SKINNY_64X64_LDS_WORDS: u32 = 2 * 64 * M8_LDS_STRIDE_I64;
/// `i64` words for A or B in `128x128` Split-K (`128 * 16 = 2048` -> `16 KiB`).
const SK_LDS_BUF_WORDS: u32 = 128 * M8_LDS_STRIDE_I64;
/// `i64` words for A or B in double-buffered `64x64` Q4_0 MFMA (`2 * 64 * 16 = 2048` -> `16 KiB`).
const Q4_LDS_BUF_WORDS: u32 = 2 * 64 * M8_LDS_STRIDE_I64;
/// `i64` words for A or B in `128x128` Q4_0 MFMA (`128 * 16 = 2048` -> `16 KiB`).
const Q4_128_LDS_BUF_WORDS: u32 = 128 * M8_LDS_STRIDE_I64;
/// `i64` words for A in `256x128` Q4_0 MFMA (`256 * 16 = 4096` -> `32 KiB`).
const Q4_256_LDS_A_WORDS: u32 = 256 * M8_LDS_STRIDE_I64;
/// `i64` words for B in `256x128` Q4_0 MFMA (`128 * 16 = 2048` -> `16 KiB`).
const Q4_256_LDS_B_WORDS: u32 = 128 * M8_LDS_STRIDE_I64;

/// Fixed LDS bytes per `tile256` (`256x224`) workgroup: `(4096 + 3584) * 8 = 61440 B` (`60 KiB`).
pub const TILE256_GEMM_LDS_BYTES: u32 = (256 * M8_LDS_STRIDE_I64 + 224 * M8_LDS_STRIDE_I64) * 8;
/// Fixed LDS bytes per `skinny_128x64` / `persist_sk_128x64` WG: `24576 B` (`24 KiB`, `2 WGs/CU`).
pub const TILE_SKINNY_128X64_LDS_BYTES: u32 =
    (SKINNY_128X64_LDS_A_WORDS + SKINNY_128X64_LDS_B_WORDS) * 8;
/// Fixed LDS bytes per `skinny_64x64` workgroup: `32768 B` (`32 KiB`, `2 WGs/CU`).
pub const TILE_SKINNY_64X64_LDS_BYTES: u32 = (SKINNY_64X64_LDS_WORDS + SKINNY_64X64_LDS_WORDS) * 8;
/// Fixed LDS bytes per `128x128` Split-K workgroup: `(2048 + 2048) * 8 = 32768 B` (`32 KiB`, `2 WGs/CU`).
pub const TILE_STREAMK_GEMM_LDS_BYTES: u32 = (SK_LDS_BUF_WORDS + SK_LDS_BUF_WORDS) * 8;
/// Fixed LDS bytes per double-buffered `64x64` Q4_0 MFMA workgroup: `(2048 + 2048) * 8 = 32768 B` (`32 KiB`).
pub const TILE_Q4_0_MFMA_LDS_BYTES: u32 = (Q4_LDS_BUF_WORDS + Q4_LDS_BUF_WORDS) * 8;
/// Fixed LDS bytes per `128x128` Q4_0 MFMA workgroup: `(2048 + 2048) * 8 = 32768 B` (`32 KiB`, `2 WGs/CU`).
pub const TILE_Q4_0_128_MFMA_LDS_BYTES: u32 = (Q4_128_LDS_BUF_WORDS + Q4_128_LDS_BUF_WORDS) * 8;
/// Fixed LDS bytes per `256x128` Q4_0 MFMA workgroup: `(4096 + 2048) * 8 = 49152 B` (`48 KiB`).
pub const TILE_Q4_0_256_MFMA_LDS_BYTES: u32 = (Q4_256_LDS_A_WORDS + Q4_256_LDS_B_WORDS) * 8;
/// Kernarg bytes for 20-arg Split-K GEMM kernels (17 std + 3 workspace args = 116 -> 120).
pub const TILE_STREAMK_KERNARG_BYTES: u32 = 120;
/// Kernarg bytes for 24-arg Split-K `cublasLt` GEMM kernels (21 lt + 3 workspace args = 148 -> 152).
pub const TILE_STREAMK_LT_KERNARG_BYTES: u32 = 152;
/// Kernarg bytes for 11-arg Pass-2 Split-K reduce kernel (`56 B`).
pub const TILE_SPLITK_REDUCE_KERNARG_BYTES: u32 = 56;
/// Kernarg bytes for 14-arg Pass-2 Split-K `cublasLt` reduce kernel (`80 B`).
pub const TILE_SPLITK_REDUCE_LT_KERNARG_BYTES: u32 = 80;
/// Kernarg bytes for 15-arg fused Q4_0 MFMA GEMM kernels (`80 B`).
pub const TILE_Q4_0_MFMA_KERNARG_BYTES: u32 = 80;
/// FP32 elements in one `128x128` Split-K partial workspace slot (`64 KiB`).
pub const TILE_STREAMK_PARTIAL_ELEMS: u32 = 128 * 128;

/// Returns `true` if `target` has native `v_mfma_f32_*` FP8 matrix cores.
pub const fn tile_fp8_mfma_supported(target: IsaTarget) -> bool {
    matches!(target, IsaTarget::Gfx942 | IsaTarget::Gfx950)
}

/// Returns `true` if `target` has native `v_wmma_f32_16x16x16` FP8 matrix cores (RDNA4).
pub const fn tile_fp8_wmma_supported(target: IsaTarget) -> bool {
    target.is_gfx12_family()
}

/// Returns `true` if `target` supports native hardware FP8 Matrix-Core ops (`MFMA` or `WMMA`).
pub const fn tile_fp8_native_supported(target: IsaTarget) -> bool {
    tile_fp8_mfma_supported(target) || tile_fp8_wmma_supported(target)
}

/// Returns `true` if `target` supports M8 `tile256` & `streamk` CDNA kernels.
pub const fn tile_pingpong_supported(target: IsaTarget) -> bool {
    matches!(target, IsaTarget::Gfx942 | IsaTarget::Gfx950)
}

/// Returns the `256x256` `amda_tile256_gemm_lt_{a}_{b}` symbol name.
pub fn tile256_lt_kernel_name(a_suffix: &str, b_suffix: &str) -> String {
    format!("amda_tile256_gemm_lt_{a_suffix}_{b_suffix}")
}

/// Returns the Skinny-N `128x64` `amda_tile_skinny_128x64_gemm_lt_{a}_{b}` symbol name.
pub fn tile_skinny_128x64_lt_kernel_name(a_suffix: &str, b_suffix: &str) -> String {
    format!("amda_tile_skinny_128x64_gemm_lt_{a_suffix}_{b_suffix}")
}

/// Returns the Skinny-N `64x64` `amda_tile_skinny_64x64_gemm_lt_{a}_{b}` symbol name.
pub fn tile_skinny_64x64_lt_kernel_name(a_suffix: &str, b_suffix: &str) -> String {
    format!("amda_tile_skinny_64x64_gemm_lt_{a_suffix}_{b_suffix}")
}

/// Returns the single-pass persistent Stream-K `amda_tile_persist_sk_128x64_gemm_lt_{a}_{b}` symbol name.
pub fn tile_persist_sk_128x64_lt_kernel_name(a_suffix: &str, b_suffix: &str) -> String {
    format!("amda_tile_persist_sk_128x64_gemm_lt_{a_suffix}_{b_suffix}")
}

/// Returns the Split-K `amda_tile_streamk_gemm_lt_{a}_{b}` symbol name.
pub fn tile_streamk_lt_kernel_name(a_suffix: &str, b_suffix: &str) -> String {
    format!("amda_tile_streamk_gemm_lt_{a_suffix}_{b_suffix}")
}

fn byval_arg(name: &str, offset: u32, size: u32) -> KernelArgMetadata {
    KernelArgMetadata {
        name: name.to_owned(),
        offset,
        size,
        value_kind: ValueKind::ByValue,
    }
}

fn buf_arg(name: &str, offset: u32) -> KernelArgMetadata {
    KernelArgMetadata {
        name: name.to_owned(),
        offset,
        size: 8,
        value_kind: ValueKind::GlobalBuffer,
    }
}

/// Kernel argument layout for 20-arg Split-K GEMM kernels (`num_wgs` carries `split_k`).
pub fn tile_streamk_gemm_kernel_args() -> Vec<KernelArgMetadata> {
    let mut args = crate::tile::tile_gemm_kernel_args();
    args.push(buf_arg("ws_partials", 96));
    args.push(buf_arg("ws_flags", 104));
    args.push(byval_arg("num_wgs", 112, 4));
    args
}

/// Kernel argument layout for 24-arg Split-K `cublasLt` GEMM kernels (`num_wgs` carries `split_k`).
pub fn tile_streamk_lt_gemm_kernel_args() -> Vec<KernelArgMetadata> {
    let mut args = crate::tile::tile_lt_gemm_kernel_args();
    args.push(buf_arg("ws_partials", 128));
    args.push(buf_arg("ws_flags", 136));
    args.push(byval_arg("num_wgs", 144, 4));
    args
}

/// Kernel argument layout for 11-arg Pass-2 Split-K reduction kernel.
pub fn tile_splitk_reduce_kernel_args() -> Vec<KernelArgMetadata> {
    vec![
        buf_arg("ws_partials", 0),
        buf_arg("C", 8),
        byval_arg("m", 16, 4),
        byval_arg("n", 20, 4),
        byval_arg("ldc", 24, 4),
        byval_arg("split_k", 28, 4),
        byval_arg("sc", 32, 8),
        byval_arg("alpha", 40, 4),
        byval_arg("beta", 44, 4),
        byval_arg("out_f32", 48, 4),
        byval_arg("out_is_bf16", 52, 4),
    ]
}

/// Kernel argument layout for 14-arg Pass-2 Split-K `cublasLt` reduction kernel.
pub fn tile_splitk_reduce_lt_kernel_args() -> Vec<KernelArgMetadata> {
    vec![
        buf_arg("ws_partials", 0),
        buf_arg("C", 8),
        buf_arg("bias_ptr", 16),
        buf_arg("a_scale_ptr", 24),
        buf_arg("b_scale_ptr", 32),
        byval_arg("sc", 40, 8),
        byval_arg("m", 48, 4),
        byval_arg("n", 52, 4),
        byval_arg("ldc", 56, 4),
        byval_arg("split_k", 60, 4),
        byval_arg("alpha_in", 64, 4),
        byval_arg("beta", 68, 4),
        byval_arg("out_kind", 72, 4),
        byval_arg("flags", 76, 4),
    ]
}

/// Kernel argument layout for 10-arg flat Pass-2 Split-K reduction kernel (`56 B`).
pub fn tile_splitk_reduce_flat_kernel_args() -> Vec<KernelArgMetadata> {
    vec![
        buf_arg("ws_partials", 0),
        buf_arg("C", 8),
        buf_arg("a_scale_ptr", 16),
        buf_arg("b_scale_ptr", 24),
        byval_arg("m", 32, 4),
        byval_arg("n", 36, 4),
        byval_arg("ldc", 40, 4),
        byval_arg("split_k", 44, 4),
        byval_arg("alpha", 48, 4),
        byval_arg("out_kind", 52, 4),
    ]
}

/// Kernel argument layout for 15-arg fused Q4_0 MFMA GEMM kernels (`80 B`).
pub fn tile_q4_0_mfma_kernel_args() -> Vec<KernelArgMetadata> {
    vec![
        buf_arg("A_q4", 0),
        buf_arg("B_ptr", 8),
        buf_arg("C_ptr", 16),
        byval_arg("m", 24, 4),
        byval_arg("n", 28, 4),
        byval_arg("k", 32, 4),
        byval_arg("ldb", 36, 4),
        byval_arg("ldc", 40, 4),
        byval_arg("alpha", 44, 4),
        byval_arg("beta", 48, 4),
        byval_arg("b_is_f32", 52, 4),
        byval_arg("out_f32", 56, 4),
        byval_arg("split_k", 60, 4),
        buf_arg("ws_partial", 64),
        buf_arg("ws_flags", 72),
    ]
}

fn make_m8_meta(
    name: &str,
    kernarg_bytes: u32,
    lds_bytes: u32,
    threads: u32,
    args: Vec<KernelArgMetadata>,
) -> KernelMetadata {
    KernelMetadata {
        name: name.to_owned(),
        symbol: format!("{name}.kd"),
        kernarg_segment_size: kernarg_bytes,
        group_segment_fixed_size: lds_bytes,
        private_segment_fixed_size: 0,
        wavefront_size: 64,
        max_flat_workgroup_size: threads,
        args,
    }
}

#[allow(clippy::too_many_arguments)]
fn append_cdna_family_meta(
    out: &mut Vec<KernelMetadata>,
    has_bf16: bool,
    f16_name: &str,
    bf16_name: &str,
    lt_name_fn: fn(&str, &str) -> String,
    lds_bytes: u32,
    threads: u32,
    is_streamk_args: bool,
) {
    let (std_bytes, std_args) = if is_streamk_args {
        (TILE_STREAMK_KERNARG_BYTES, tile_streamk_gemm_kernel_args())
    } else {
        (crate::tile::TILE_GEMM_KERNARG_BYTES, crate::tile::tile_gemm_kernel_args())
    };
    let (lt_bytes, lt_args) = if is_streamk_args {
        (TILE_STREAMK_LT_KERNARG_BYTES, tile_streamk_lt_gemm_kernel_args())
    } else {
        (crate::tile::TILE_LT_GEMM_KERNARG_BYTES, crate::tile::tile_lt_gemm_kernel_args())
    };
    out.push(make_m8_meta(f16_name, std_bytes, lds_bytes, threads, std_args.clone()));
    if has_bf16 {
        out.push(make_m8_meta(bf16_name, std_bytes, lds_bytes, threads, std_args));
    }
    for &(_, _, a_elem, b_elem) in &LT_TILE_PAIRS {
        let name = lt_name_fn(a_elem.suffix(), b_elem.suffix());
        out.push(make_m8_meta(&name, lt_bytes, lds_bytes, threads, lt_args.clone()));
    }
    if has_bf16 {
        let name = lt_name_fn("bf16", "bf16");
        out.push(make_m8_meta(&name, lt_bytes, lds_bytes, threads, lt_args));
    }
}

/// Appends metadata entries for M8/M8.6 `tile256`, `skinny`, `persist_sk`, `streamk`, and Pass-2 kernels.
pub fn append_m8_tile_kernel_metadata(
    out: &mut Vec<KernelMetadata>,
    target: IsaTarget,
    bf16: Option<Bf16OperandAbi>,
) {
    if !tile_pingpong_supported(target) {
        return;
    }
    let has_bf16 = bf16.is_some() && tile_bf16_mfma_supported(target);
    append_cdna_family_meta(
        out,
        has_bf16,
        TILE256_GEMM_F16,
        TILE256_GEMM_BF16,
        tile256_lt_kernel_name,
        TILE256_GEMM_LDS_BYTES,
        512,
        false,
    );
    append_cdna_family_meta(
        out,
        has_bf16,
        TILE_SKINNY_128X64_F16,
        TILE_SKINNY_128X64_BF16,
        tile_skinny_128x64_lt_kernel_name,
        TILE_SKINNY_128X64_LDS_BYTES,
        256,
        false,
    );
    append_cdna_family_meta(
        out,
        has_bf16,
        TILE_SKINNY_64X64_F16,
        TILE_SKINNY_64X64_BF16,
        tile_skinny_64x64_lt_kernel_name,
        TILE_SKINNY_64X64_LDS_BYTES,
        256,
        false,
    );
    append_cdna_family_meta(
        out,
        has_bf16,
        TILE_PERSIST_SK_128X64_F16,
        TILE_PERSIST_SK_128X64_BF16,
        tile_persist_sk_128x64_lt_kernel_name,
        TILE_SKINNY_128X64_LDS_BYTES,
        256,
        true,
    );
    // Split-K Pass-1 128x128 kernels (4 Wave64s = 256 threads, 32 KiB LDS = 2 WGs/CU)
    append_cdna_family_meta(
        out,
        has_bf16,
        TILE_STREAMK_GEMM_F16,
        TILE_STREAMK_GEMM_BF16,
        tile_streamk_lt_kernel_name,
        TILE_STREAMK_GEMM_LDS_BYTES,
        256,
        true,
    );

    // Split-K Pass-2 reduction kernels (0 B LDS, 256 threads)
    out.push(make_m8_meta(
        TILE_SPLITK_REDUCE,
        TILE_SPLITK_REDUCE_KERNARG_BYTES,
        0,
        256,
        tile_splitk_reduce_kernel_args(),
    ));
    out.push(make_m8_meta(
        TILE_SPLITK_REDUCE_LT,
        TILE_SPLITK_REDUCE_LT_KERNARG_BYTES,
        0,
        256,
        tile_splitk_reduce_lt_kernel_args(),
    ));
    out.push(make_m8_meta(
        TILE_SPLITK_REDUCE_FLAT,
        TILE_SPLITK_REDUCE_FLAT_KERNARG_BYTES,
        0,
        256,
        tile_splitk_reduce_flat_kernel_args(),
    ));
    out.push(make_m8_meta(
        TILE_Q4_0_F32_MFMA_GEMM,
        TILE_Q4_0_MFMA_KERNARG_BYTES,
        TILE_Q4_0_MFMA_LDS_BYTES,
        256,
        tile_q4_0_mfma_kernel_args(),
    ));
    out.push(make_m8_meta(
        TILE_Q4_0_128_MFMA_GEMM,
        TILE_Q4_0_MFMA_KERNARG_BYTES,
        TILE_Q4_0_128_MFMA_LDS_BYTES,
        256,
        tile_q4_0_mfma_kernel_args(),
    ));
    out.push(make_m8_meta(
        TILE_Q4_0_256_MFMA_GEMM,
        TILE_Q4_0_MFMA_KERNARG_BYTES,
        TILE_Q4_0_256_MFMA_LDS_BYTES,
        512,
        tile_q4_0_mfma_kernel_args(),
    ));
    out.push(make_m8_meta(
        TILE_Q4_0_SPLITK_REDUCE,
        TILE_Q4_0_MFMA_KERNARG_BYTES,
        0,
        256,
        tile_q4_0_mfma_kernel_args(),
    ));
    let _ = TILE_LT_BF16;
}

/// Emits all M8 `tile256`, `skinny`, `persist_sk`, `streamk`, and Pass-2 `splitk_reduce` kernels for `target`.
fn emit_cdna_32x32_family(
    out: &mut String,
    target: IsaTarget,
    bf16: Option<Bf16OperandAbi>,
    kind: M8Tile32Kind,
    f16_name: &str,
    bf16_name: &str,
    lt_name_fn: fn(&str, &str) -> String,
) {
    emit_cdna_m8_kernel(out, target, kind, f16_name, GlobalElem::F16, GlobalElem::F16, MfmaKind::F16, false);
    if let Some(abi) = bf16 {
        emit_cdna_m8_kernel(out, target, kind, bf16_name, GlobalElem::Bf16, GlobalElem::Bf16, MfmaKind::Bf16(abi), false);
    }
    for &(_, _, a_elem, b_elem) in &LT_TILE_PAIRS {
        let name = lt_name_fn(a_elem.suffix(), b_elem.suffix());
        emit_cdna_m8_kernel(out, target, kind, &name, a_elem, b_elem, MfmaKind::F16, true);
    }
    if let Some(abi) = bf16 {
        let name = lt_name_fn("bf16", "bf16");
        emit_cdna_m8_kernel(out, target, kind, &name, GlobalElem::Bf16, GlobalElem::Bf16, MfmaKind::Bf16(abi), true);
    }
}

fn emit_cdna_skinny64_family(out: &mut String, target: IsaTarget, bf16: Option<Bf16OperandAbi>) {
    emit_cdna_skinny64_db_kernel(out, target, TILE_SKINNY_64X64_F16, GlobalElem::F16, GlobalElem::F16, MfmaKind::F16, false);
    if let Some(abi) = bf16 {
        emit_cdna_skinny64_db_kernel(out, target, TILE_SKINNY_64X64_BF16, GlobalElem::Bf16, GlobalElem::Bf16, MfmaKind::Bf16(abi), false);
    }
    for &(_, _, a_elem, b_elem) in &LT_TILE_PAIRS {
        let name = tile_skinny_64x64_lt_kernel_name(a_elem.suffix(), b_elem.suffix());
        emit_cdna_skinny64_db_kernel(out, target, &name, a_elem, b_elem, MfmaKind::F16, true);
    }
    if let Some(abi) = bf16 {
        let name = tile_skinny_64x64_lt_kernel_name("bf16", "bf16");
        emit_cdna_skinny64_db_kernel(out, target, &name, GlobalElem::Bf16, GlobalElem::Bf16, MfmaKind::Bf16(abi), true);
    }
}

pub fn emit_m8_cdna_kernels(
    out: &mut String,
    target: IsaTarget,
    bf16: Option<Bf16OperandAbi>,
) {
    if !tile_pingpong_supported(target) {
        return;
    }
    let bf16 = bf16.filter(|_| tile_bf16_mfma_supported(target));
    emit_cdna_32x32_family(out, target, bf16, M8Tile32Kind::Tile256x224, TILE256_GEMM_F16, TILE256_GEMM_BF16, tile256_lt_kernel_name);
    emit_cdna_32x32_family(out, target, bf16, M8Tile32Kind::Skinny128x64, TILE_SKINNY_128X64_F16, TILE_SKINNY_128X64_BF16, tile_skinny_128x64_lt_kernel_name);
    emit_cdna_skinny64_family(out, target, bf16);
    emit_cdna_32x32_family(out, target, bf16, M8Tile32Kind::PersistSk128x64, TILE_PERSIST_SK_128X64_F16, TILE_PERSIST_SK_128X64_BF16, tile_persist_sk_128x64_lt_kernel_name);
    emit_cdna_32x32_family(out, target, bf16, M8Tile32Kind::StreamK128x128, TILE_STREAMK_GEMM_F16, TILE_STREAMK_GEMM_BF16, tile_streamk_lt_kernel_name);

    emit_splitk_reduce_kernel(out, TILE_SPLITK_REDUCE, false);
    emit_splitk_reduce_kernel(out, TILE_SPLITK_REDUCE_LT, true);
    emit_splitk_reduce_flat_kernel(out, TILE_SPLITK_REDUCE_FLAT);
    emit_q4_0_f32_mfma_kernel(out, TILE_Q4_0_F32_MFMA_GEMM);
    emit_q4_0_wide_mfma_kernel(out, TILE_Q4_0_128_MFMA_GEMM, false);
    emit_q4_0_wide_mfma_kernel(out, TILE_Q4_0_256_MFMA_GEMM, true);
    emit_q4_0_splitk_reduce_kernel(out, TILE_Q4_0_SPLITK_REDUCE);
}

pub(crate) fn fp8_intr_fmt(elem: GlobalElem) -> &'static str {
    match elem {
        GlobalElem::E4m3 => "fp8",
        GlobalElem::E5m2 => "bf8",
        GlobalElem::F16 | GlobalElem::Bf16 => "fp8",
    }
}

#[derive(Clone, Copy)]
struct M8KernelCfg<'a> {
    name: &'a str,
    a_elem: GlobalElem,
    b_elem: GlobalElem,
    mfma: MfmaKind,
    is_fp8: bool,
    sanitize_fnuz: bool,
    bm: u32,
    bn: u32,
    a_chunks: u32,
    b_chunks: u32,
    step_rows: u32,
    m_subtiles: u32,
    n_subtiles: u32,
    acc_slots: u32,
    lds_stride_i64: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum M8Tile32Kind {
    Tile256x224,
    Skinny128x64,
    PersistSk128x64,
    StreamK128x128,
}

#[allow(clippy::too_many_arguments)]
fn emit_cdna_skinny64_db_kernel(
    out: &mut String,
    target: IsaTarget,
    name: &str,
    a_elem: GlobalElem,
    b_elem: GlobalElem,
    mfma: MfmaKind,
    is_lt: bool,
) {
    let is_fp8 = a_elem.is_fp8() && b_elem.is_fp8();
    let sanitize_fnuz = is_fp8 && target == IsaTarget::Gfx942;
    let (bm, bn, threads, lds_stride_i64, lds_stride_shift, chunks_per_row_shift, swz_row_shift, swz_mask, m_subtiles, n_subtiles) =
        (64u32, 64u32, 256u32, M8_LDS_STRIDE_I64, 4u32, 3u32, 0u32, 7u32, 2u32, 2u32);
    let chunks_per_row = 1u32 << chunks_per_row_shift;
    let k_pairs = chunks_per_row / 4;
    let step_rows = threads / chunks_per_row;
    let a_chunks = bm / step_rows;
    let b_chunks = bn / step_rows;
    let acc_slots = m_subtiles * n_subtiles;
    let lds_a_stage_words = bm * lds_stride_i64;
    let lds_b_stage_words = bn * lds_stride_i64;
    let lds_a_words = 2 * lds_a_stage_words;
    let lds_b_words = 2 * lds_b_stage_words;

    let cfg = M8KernelCfg {
        name,
        a_elem,
        b_elem,
        mfma,
        is_fp8,
        sanitize_fnuz,
        bm,
        bn,
        a_chunks,
        b_chunks,
        step_rows,
        m_subtiles,
        n_subtiles,
        acc_slots,
        lds_stride_i64,
    };

    let (bk, bk_shift) = if is_fp8 { (128u32, 7u32) } else { (64u32, 6u32) };
    let elems_per_16b: u32 = if is_fp8 { 16 } else { 8 };
    let elems_shift: u32 = if is_fp8 { 4 } else { 3 };
    let gt = a_elem.global_ty();
    let ga = a_elem.global_align();
    let b_gt = b_elem.global_ty();
    let b_ga = b_elem.global_align();
    let fn_attr = "#6";

    let _ = writeln!(
        out,
        "@{name}.lds_a = internal addrspace(3) global [{lds_a_words} x i64] undef, align 16\n\
         @{name}.lds_b = internal addrspace(3) global [{lds_b_words} x i64] undef, align 16\n"
    );

    if is_lt {
        let _ = writeln!(
            out,
            "define amdgpu_kernel void @{name}(ptr addrspace(1) %A, ptr addrspace(1) %B, ptr addrspace(1) %C, \
             i32 %m, i32 %n, i32 %k, i32 %lda, i32 %ldb, i32 %ldc, i64 %sa, i64 %sb, i64 %sc, \
             i32 %ta, i32 %tb, float %alpha_in, float %beta, i32 %out_kind, ptr addrspace(1) %bias_ptr, \
             ptr addrspace(1) %a_scale_ptr, ptr addrspace(1) %b_scale_ptr, i32 %flags) {fn_attr} {{"
        );
    } else {
        let _ = writeln!(
            out,
            "define amdgpu_kernel void @{name}(ptr addrspace(1) %A, ptr addrspace(1) %B, ptr addrspace(1) %C, \
             i32 %m, i32 %n, i32 %k, i32 %lda, i32 %ldb, i32 %ldc, i64 %sa, i64 %sb, i64 %sc, \
             i32 %ta, i32 %tb, float %alpha_in, float %beta, i32 %out_f32) {fn_attr} {{"
        );
    }

    let vec_align_mask = 15u64;
    let vec_elem_mask = elems_per_16b - 1;
    let _ = write!(
        out,
        "entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %bx_raw = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %by_raw = call i32 @llvm.amdgcn.workgroup.id.y()\n\
         \x20 %bz = call i32 @llvm.amdgcn.workgroup.id.z()\n\
         \x20 %m_z = icmp eq i32 %m, 0\n\
         \x20 %n_z = icmp eq i32 %n, 0\n\
         \x20 %mn_z = or i1 %m_z, %n_z\n\
         \x20 br i1 %mn_z, label %exit_early, label %init_mn\n\
         exit_early:\n  ret void\n\
         init_mn:\n\
         \x20 %bz64 = zext i32 %bz to i64\n\
         \x20 %a_off = mul i64 %bz64, %sa\n\
         \x20 %b_off = mul i64 %bz64, %sb\n\
         \x20 %c_off = mul i64 %bz64, %sc\n\
         \x20 %ta_nz = icmp ne i32 %ta, 0\n\
         \x20 %tb_z = icmp eq i32 %tb, 0\n\
         \x20 %lda64 = zext i32 %lda to i64\n\
         \x20 %ldb64 = zext i32 %ldb to i64\n\
         \x20 %ldc64 = zext i32 %ldc to i64\n\
         \x20 %wave = lshr i32 %tid, 6\n\
         \x20 %lane = and i32 %tid, 63\n\
         \x20 %l16 = and i32 %lane, 15\n\
         \x20 %lg = lshr i32 %lane, 4\n\
         \x20 %lg4 = shl i32 %lg, 2\n\
         \x20 %a_r0 = lshr i32 %tid, {chunks_per_row_shift}\n\
         \x20 %a_c16 = and i32 %tid, {}\n\
         \x20 %st_ar0 = shl i32 %a_r0, {lds_stride_shift}\n",
        chunks_per_row - 1
    );
    if swz_row_shift > 0 {
        let _ = writeln!(out, "  %st_r_s = lshr i32 %a_r0, {swz_row_shift}");
        let _ = writeln!(out, "  %st_a_swz = and i32 %st_r_s, {swz_mask}");
    } else {
        let _ = writeln!(out, "  %st_a_swz = and i32 %a_r0, {swz_mask}");
    }
    let _ = write!(
        out,
        "  %st_c16_swz = xor i32 %a_c16, %st_a_swz\n\
         \x20 %st_c8_swz = shl i32 %st_c16_swz, 1\n\
         \x20 %st_b0_base = add i32 %st_ar0, %st_c8_swz\n\
         \x20 %a_pi = ptrtoint ptr addrspace(1) %A to i64\n\
         \x20 %b_pi = ptrtoint ptr addrspace(1) %B to i64\n\
         \x20 %a_pm = and i64 %a_pi, {vec_align_mask}\n\
         \x20 %b_pm = and i64 %b_pi, {vec_align_mask}\n\
         \x20 %a_pok = icmp eq i64 %a_pm, 0\n\
         \x20 %b_pok = icmp eq i64 %b_pm, 0\n\
         \x20 %a_ldm = and i32 %lda, {vec_elem_mask}\n\
         \x20 %b_ldm = and i32 %ldb, {vec_elem_mask}\n\
         \x20 %a_ldok = icmp eq i32 %a_ldm, 0\n\
         \x20 %b_ldok = icmp eq i32 %b_ldm, 0\n\
         \x20 %a_ofm = and i64 %a_off, {vec_elem_mask}\n\
         \x20 %b_ofm = and i64 %b_off, {vec_elem_mask}\n\
         \x20 %a_ofok = icmp eq i64 %a_ofm, 0\n\
         \x20 %b_ofok = icmp eq i64 %b_ofm, 0\n\
         \x20 %av0 = and i1 %ta_nz, %a_pok\n\
         \x20 %av1 = and i1 %a_ldok, %a_ofok\n\
         \x20 %a_vec_cfg = and i1 %av0, %av1\n\
         \x20 %bv0 = and i1 %tb_z, %b_pok\n\
         \x20 %bv1 = and i1 %b_ldok, %b_ofok\n\
         \x20 %b_vec_cfg = and i1 %bv0, %bv1\n\
         \x20 %ab_vec_cfg = and i1 %a_vec_cfg, %b_vec_cfg\n\
         \x20 %kq_vec = shl i32 %a_c16, {elems_shift}\n\
         \x20 %kq_vec64 = zext i32 %kq_vec to i64\n\
         \x20 %k_ge_bk = icmp uge i32 %k, {bk}\n"
    );

    if is_lt {
        emit_lt_scale_load(out, "init_mn");
    } else {
        out.push_str("  %alpha0 = fadd float %alpha_in, 0.0\n");
    }
    if sanitize_fnuz {
        out.push_str("  %alpha = fmul float %alpha0, 4.0\n");
    } else {
        out.push_str("  %alpha = fadd float %alpha0, 0.0\n");
    }
    let _ = write!(
        out,
        "  %beta_nz = fcmp une float %beta, 0.0\n\
         \x20 %c_pi = ptrtoint ptr addrspace(1) %C to i64\n\
         \x20 %c_pm = and i64 %c_pi, 7\n\
         \x20 %c_ofm = and i64 %c_off, 3\n\
         \x20 %c_ldm = and i32 %ldc, 3\n\
         \x20 %c_pok = icmp eq i64 %c_pm, 0\n\
         \x20 %c_ofok = icmp eq i64 %c_ofm, 0\n\
         \x20 %c_ldok = icmp eq i32 %c_ldm, 0\n\
         \x20 %c_v0 = and i1 %c_pok, %c_ofok\n\
         \x20 %c_vec_ok = and i1 %c_v0, %c_ldok\n"
    );
    emit_epilogue_flags(out, is_lt, matches!(mfma, MfmaKind::Bf16(_)));

    out.push_str("  br label %mn_setup\nmn_setup:\n");
    out.push_str(
        "  %wa = and i32 %wave, 1\n\
         \x20 %ws = lshr i32 %wave, 1\n\
         \x20 %wm = shl i32 %wa, 5\n\
         \x20 %wn = shl i32 %ws, 5\n",
    );
    let _ = write!(
        out,
        "  %ar_0_r0 = add i32 %wm, %l16\n\
         \x20 %br_0_r0 = add i32 %wn, %l16\n\
         \x20 %ar_base = shl i32 %ar_0_r0, {lds_stride_shift}\n\
         \x20 %br_base = shl i32 %br_0_r0, {lds_stride_shift}\n"
    );
    if swz_row_shift > 0 {
        let _ = writeln!(out, "  %l16_swz_s = lshr i32 %l16, {swz_row_shift}");
        let _ = writeln!(out, "  %l16_swz = and i32 %l16_swz_s, {swz_mask}");
    } else {
        let _ = writeln!(out, "  %l16_swz = and i32 %l16, {swz_mask}");
    }
    for pair in 0..k_pairs {
        let p4 = pair * 4;
        let c16_sym = if p4 == 0 {
            "%lg".to_owned()
        } else {
            let _ = writeln!(out, "  %c16_p{pair} = add i32 %lg, {p4}");
            format!("%c16_p{pair}")
        };
        let _ = write!(
            out,
            "  %rd_c16_p{pair} = xor i32 {c16_sym}, %l16_swz\n\
             \x20 %rd_w_p{pair} = shl i32 %rd_c16_p{pair}, 1\n\
             \x20 %ar_p{pair} = add i32 %ar_base, %rd_w_p{pair}\n\
             \x20 %br_p{pair} = add i32 %br_base, %rd_w_p{pair}\n"
        );
    }

    let _ = write!(
        out,
        "  %tiles_m_0 = add i32 %m, {}\n\
         \x20 %tiles_m = lshr i32 %tiles_m_0, 6\n\
         \x20 %tiles_n_0 = add i32 %n, {}\n\
         \x20 %tiles_n = lshr i32 %tiles_n_0, 6\n\
         \x20 %n_tiles_all = mul i32 %tiles_m, %tiles_n\n\
         \x20 %k_zero = icmp eq i32 %k, 0\n\
         \x20 %k_m1 = add i32 %k, {}\n\
         \x20 %k_iters_raw = lshr i32 %k_m1, {bk_shift}\n\
         \x20 %k_iters = select i1 %k_zero, i32 1, i32 %k_iters_raw\n",
        bm - 1,
        bn - 1,
        bk - 1
    );

    out.push_str(
        "  %wg0_0 = mul i32 %by_raw, %tiles_m\n\
         \x20 %wg0 = add i32 %wg0_0, %bx_raw\n",
    );
    emit_xcd_swizzle(out, "%wg0");
    emit_wgm8_tile_coords(out, bm, bn);
    out.push_str(
        "  br i1 %k_zero, label %epi_entry, label %k_chk_fast\n\
         k_chk_fast:\n\
         \x20 %is_fast_entry = and i1 %ab_vec_cfg, %k_ge_bk\n\
         \x20 %k0_start = add i32 0, 0\n\
         \x20 %k0_limit = add i32 %k, 0\n\
         \x20 br label %k_dispatch\n",
    );

    let fp8_branch_nosan = is_lt && sanitize_fnuz;
    if fp8_branch_nosan {
        out.push_str(
            "k_dispatch:\n\
             \x20 br i1 %is_fast_entry, label %k_fnuz_chk, label %k_tail_pre\n\
             k_fnuz_chk:\n\
             \x20 %fnuz_fast_fl = and i32 %flags, 256\n\
             \x20 %fnuz_fast = icmp ne i32 %fnuz_fast_fl, 0\n\
             \x20 br i1 %fnuz_fast, label %k_pro_fns, label %k_pro_f\n",
        );
    } else {
        out.push_str(
            "k_dispatch:\n\
             \x20 br i1 %is_fast_entry, label %k_pro_f, label %k_tail_pre\n",
        );
    }

    let emit_fast_loop = |out: &mut String, sfx: &str, do_san: bool| {
        let _ = write!(
            out,
            "k_pro_{sfx}:\n\
             \x20 %{sfx}_m_m1 = sub i32 %m, 1\n\
             \x20 %{sfx}_n_m1 = sub i32 %n, 1\n\
             \x20 %{sfx}_ag_0 = add i32 %row_base, %a_r0\n\
             \x20 %{sfx}_bg_0 = add i32 %col_base, %a_r0\n\
             \x20 %{sfx}_a_base_off = add i64 %a_off, %kq_vec64\n\
             \x20 %{sfx}_a_base_ptr = getelementptr inbounds {gt}, ptr addrspace(1) %A, i64 %{sfx}_a_base_off\n\
             \x20 %{sfx}_b_base_off = add i64 %b_off, %kq_vec64\n\
             \x20 %{sfx}_b_base_ptr = getelementptr inbounds {b_gt}, ptr addrspace(1) %B, i64 %{sfx}_b_base_off\n"
        );
        for c in 0..a_chunks {
            let roff = c * step_rows;
            let raw_sym = if roff == 0 {
                format!("%{sfx}_ag_0")
            } else {
                let _ = writeln!(out, "  %{sfx}_ag_r_{c} = add i32 %{sfx}_ag_0, {roff}");
                format!("%{sfx}_ag_r_{c}")
            };
            let _ = write!(
                out,
                "  %{sfx}_ag_c_{c} = call i32 @llvm.umin.i32(i32 {raw_sym}, i32 %{sfx}_m_m1)\n\
                 \x20 %{sfx}_ag64_{c} = zext i32 %{sfx}_ag_c_{c} to i64\n\
                 \x20 %{sfx}_a_row_off_{c} = mul i64 %{sfx}_ag64_{c}, %lda64\n\
                 \x20 %{sfx}_ap_row_{c} = getelementptr inbounds {gt}, ptr addrspace(1) %{sfx}_a_base_ptr, i64 %{sfx}_a_row_off_{c}\n"
            );
        }
        for c in 0..b_chunks {
            let roff = c * step_rows;
            let raw_sym = if roff == 0 {
                format!("%{sfx}_bg_0")
            } else {
                let _ = writeln!(out, "  %{sfx}_bg_r_{c} = add i32 %{sfx}_bg_0, {roff}");
                format!("%{sfx}_bg_r_{c}")
            };
            let _ = write!(
                out,
                "  %{sfx}_bg_c_{c} = call i32 @llvm.umin.i32(i32 {raw_sym}, i32 %{sfx}_n_m1)\n\
                 \x20 %{sfx}_bg64_{c} = zext i32 %{sfx}_bg_c_{c} to i64\n\
                 \x20 %{sfx}_b_row_off_{c} = mul i64 %{sfx}_bg64_{c}, %ldb64\n\
                 \x20 %{sfx}_bp_row_{c} = getelementptr inbounds {b_gt}, ptr addrspace(1) %{sfx}_b_base_ptr, i64 %{sfx}_b_row_off_{c}\n"
            );
        }
        let gl_pfx = format!("fp_{sfx}");
        let st_pfx = format!("fp_st_{sfx}");
        emit_fast_global_loads_rows(out, &gl_pfx, &format!("%{sfx}_ap_row_"), &format!("%{sfx}_bp_row_"), gt, b_gt, "%k0_start", true, 0..a_chunks, 0..b_chunks);
        emit_lds_stores_const_stage(out, &cfg, &gl_pfx, &st_pfx, 0..a_chunks, 0..b_chunks, do_san, None, None);
        out.push_str(BARRIER_WG);
        let _ = write!(
            out,
            "  br label %k_pro_done_{sfx}\n\
             k_pro_done_{sfx}:\n\
             \x20 br label %k_fast_hdr_{sfx}\n\
             k_fast_hdr_{sfx}:\n\
             \x20 %kf_cur_{sfx} = phi i32 [ %k0_start, %k_pro_done_{sfx} ], [ %kf_next_{sfx}, %k_fast_latch_{sfx} ]\n\
             \x20 %stg_{sfx} = phi i32 [ 0, %k_pro_done_{sfx} ], [ %nstg_{sfx}, %k_fast_latch_{sfx} ]\n"
        );
        for slot in 0..acc_slots {
            let _ = writeln!(
                out,
                "  %af_{sfx}_{slot} = phi <4 x float> [ zeroinitializer, %k_pro_done_{sfx} ], [ %hb_out_{sfx}_{slot}, %k_fast_latch_{sfx} ]"
            );
        }
        let _ = write!(
            out,
            "  %kf_next_{sfx} = add i32 %kf_cur_{sfx}, {bk}\n\
             \x20 %kf_next_end_{sfx} = add i32 %kf_cur_{sfx}, {}\n\
             \x20 %has_next_tile_{sfx} = icmp ule i32 %kf_next_end_{sfx}, %k0_limit\n\
             \x20 br i1 %has_next_tile_{sfx}, label %k_fast_body_{sfx}, label %k_fast_last_{sfx}\n\
             k_fast_body_{sfx}:\n\
             \x20 %cur_a_off_{sfx} = mul i32 %stg_{sfx}, {lds_a_stage_words}\n\
             \x20 %cur_b_off_{sfx} = mul i32 %stg_{sfx}, {lds_b_stage_words}\n\
             \x20 %nstg_{sfx} = xor i32 %stg_{sfx}, 1\n\
             \x20 %nxt_a_off_{sfx} = mul i32 %nstg_{sfx}, {lds_a_stage_words}\n\
             \x20 %nxt_b_off_{sfx} = mul i32 %nstg_{sfx}, {lds_b_stage_words}\n",
            2 * bk
        );
        emit_cdna_16x16_mfma_iter(
            out,
            &cfg,
            k_pairs,
            &format!("hb_{sfx}"),
            &format!("af_{sfx}_"),
            &format!("hb_out_{sfx}_"),
            &format!("%cur_a_off_{sfx}"),
            &format!("%cur_b_off_{sfx}"),
            Some(Cdna16Prefetch {
                gl_pfx: &format!("gn_{sfx}"),
                ap_row_pfx: &format!("%{sfx}_ap_row_"),
                bp_row_pfx: &format!("%{sfx}_bp_row_"),
                a_gt: gt,
                b_gt,
                kbase: &format!("%kf_next_{sfx}"),
                nxt_a_off: &format!("%nxt_a_off_{sfx}"),
                nxt_b_off: &format!("%nxt_b_off_{sfx}"),
                do_san,
            }),
            true,
        );
        let _ = write!(
            out,
            "  br label %k_fast_latch_{sfx}\n\
             k_fast_latch_{sfx}:\n\
             \x20 br label %k_fast_hdr_{sfx}, !llvm.loop !0\n\
             k_fast_last_{sfx}:\n\
             \x20 %last_a_off_{sfx} = mul i32 %stg_{sfx}, {lds_a_stage_words}\n\
             \x20 %last_b_off_{sfx} = mul i32 %stg_{sfx}, {lds_b_stage_words}\n"
        );
        emit_cdna_16x16_mfma_iter(
            out,
            &cfg,
            k_pairs,
            &format!("hl_{sfx}"),
            &format!("af_{sfx}_"),
            &format!("hl_out_{sfx}_"),
            &format!("%last_a_off_{sfx}"),
            &format!("%last_b_off_{sfx}"),
            None,
            false,
        );
        out.push_str(BARRIER_WG);
        out.push_str("  br label %k_tail_chk\n");
    };

    emit_fast_loop(out, "f", sanitize_fnuz && is_fp8);
    if fp8_branch_nosan {
        emit_fast_loop(out, "fns", false);
    }

    if fp8_branch_nosan {
        out.push_str(
            "k_tail_pre:\n  br label %k_tail_chk\nk_tail_chk:\n\
             \x20 %kt0 = phi i32 [ %k0_start, %k_tail_pre ], [ %kf_next_f, %k_fast_last_f ], [ %kf_next_fns, %k_fast_last_fns ], [ %kt_next, %k_tail_latch ]\n",
        );
        for slot in 0..acc_slots {
            let _ = writeln!(
                out,
                "  %at_{slot} = phi <4 x float> [ zeroinitializer, %k_tail_pre ], [ %hl_out_f_{slot}, %k_fast_last_f ], [ %hl_out_fns_{slot}, %k_fast_last_fns ], [ %atn_{slot}, %k_tail_latch ]"
            );
        }
    } else {
        out.push_str(
            "k_tail_pre:\n  br label %k_tail_chk\nk_tail_chk:\n\
             \x20 %kt0 = phi i32 [ %k0_start, %k_tail_pre ], [ %kf_next_f, %k_fast_last_f ], [ %kt_next, %k_tail_latch ]\n",
        );
        for slot in 0..acc_slots {
            let _ = writeln!(
                out,
                "  %at_{slot} = phi <4 x float> [ zeroinitializer, %k_tail_pre ], [ %hl_out_f_{slot}, %k_fast_last_f ], [ %atn_{slot}, %k_tail_latch ]"
            );
        }
    }

    out.push_str("  %kt_more = icmp ult i32 %kt0, %k0_limit\n  br i1 %kt_more, label %k_tail_body, label %k_done_acc\nk_tail_body:\n");
    emit_slow_global_to_lds(&cfg, out, gt, ga, b_gt, b_ga, elems_per_16b, elems_shift, bk_shift, "%kt0");
    out.push_str(BARRIER_WG);
    emit_cdna_16x16_mfma_iter(out, &cfg, k_pairs, "tm", "at_", "atn_", "0", "0", None, false);
    out.push_str(BARRIER_WG);
    let _ = writeln!(out, "  %kt_next = add i32 %kt0, {bk}");
    out.push_str("  br label %k_tail_latch\nk_tail_latch:\n  br label %k_tail_chk\n\nk_done_acc:\n");

    out.push_str("  br label %epi_entry\n");
    emit_epilogue_sub(out, &cfg, bm, is_lt, "epi_exit", &[("%mn_setup", "0"), ("%k_done_acc", "%at_")], 16);
    out.push_str("epi_exit:\n  ret void\n}\n\n");
}

#[derive(Clone, Copy)]
struct Cdna16Prefetch<'a> {
    gl_pfx: &'a str,
    ap_row_pfx: &'a str,
    bp_row_pfx: &'a str,
    a_gt: &'a str,
    b_gt: &'a str,
    kbase: &'a str,
    nxt_a_off: &'a str,
    nxt_b_off: &'a str,
    do_san: bool,
}

#[allow(clippy::too_many_arguments)]
fn emit_cdna_16x16_mfma_iter(
    out: &mut String,
    cfg: &M8KernelCfg<'_>,
    k_pairs: u32,
    tag: &str,
    acc_in: &str,
    acc_out: &str,
    a_stage_off: &str,
    b_stage_off: &str,
    prefetch: Option<Cdna16Prefetch<'_>>,
    emit_prio: bool,
) {
    let kname = cfg.name;
    let mi_row_stride = 16 * cfg.lds_stride_i64;
    let (intr, opty, needs_bitcast) = if cfg.is_fp8 {
        (
            format!(
                "llvm.amdgcn.mfma.f32.16x16x32.{}.{}",
                fp8_intr_fmt(cfg.a_elem),
                fp8_intr_fmt(cfg.b_elem)
            ),
            "i64",
            false,
        )
    } else {
        match cfg.mfma {
            MfmaKind::F16 => ("llvm.amdgcn.mfma.f32.16x16x16f16".to_owned(), "<4 x half>", true),
            MfmaKind::Bf16(Bf16OperandAbi::I16) => {
                ("llvm.amdgcn.mfma.f32.16x16x16bf16.1k".to_owned(), "<4 x i16>", true)
            }
            MfmaKind::Bf16(Bf16OperandAbi::Bfloat) => {
                ("llvm.amdgcn.mfma.f32.16x16x16bf16.1k".to_owned(), "<4 x bfloat>", true)
            }
        }
    };

    for pair in 0..k_pairs {
        let ks0 = pair * 2;
        let ks1 = ks0 + 1;
        for mi in 0..cfg.m_subtiles {
            let off = mi * mi_row_stride;
            let base_add = if a_stage_off == "0" {
                format!("  %{tag}_ap0_{pair}_{mi} = add i32 %ar_p{pair}, {off}\n")
            } else {
                format!(
                    "  %{tag}_ap00_{pair}_{mi} = add i32 {a_stage_off}, {off}\n\
                     \x20 %{tag}_ap0_{pair}_{mi} = add i32 %ar_p{pair}, %{tag}_ap00_{pair}_{mi}\n"
                )
            };
            let _ = write!(
                out,
                "{base_add}\
                 \x20 %{tag}_ap_{pair}_{mi} = getelementptr inbounds i64, ptr addrspace(3) @{kname}.lds_a, i32 %{tag}_ap0_{pair}_{mi}\n\
                 \x20 %{tag}_a128_{pair}_{mi} = load <2 x i64>, ptr addrspace(3) %{tag}_ap_{pair}_{mi}, align 16\n\
                 \x20 %{tag}_a64_{ks0}_{mi} = extractelement <2 x i64> %{tag}_a128_{pair}_{mi}, i32 0\n\
                 \x20 %{tag}_a64_{ks1}_{mi} = extractelement <2 x i64> %{tag}_a128_{pair}_{mi}, i32 1\n"
            );
            for ks in [ks0, ks1] {
                if needs_bitcast {
                    let _ = writeln!(out, "  %{tag}_af_{ks}_{mi} = bitcast i64 %{tag}_a64_{ks}_{mi} to {opty}");
                } else {
                    let _ = writeln!(out, "  %{tag}_af_{ks}_{mi} = add i64 %{tag}_a64_{ks}_{mi}, 0");
                }
            }
        }
        for ni in 0..cfg.n_subtiles {
            let off = ni * mi_row_stride;
            let base_add = if b_stage_off == "0" {
                format!("  %{tag}_bp0_{pair}_{ni} = add i32 %br_p{pair}, {off}\n")
            } else {
                format!(
                    "  %{tag}_bp00_{pair}_{ni} = add i32 {b_stage_off}, {off}\n\
                     \x20 %{tag}_bp0_{pair}_{ni} = add i32 %br_p{pair}, %{tag}_bp00_{pair}_{ni}\n"
                )
            };
            let _ = write!(
                out,
                "{base_add}\
                 \x20 %{tag}_bp_{pair}_{ni} = getelementptr inbounds i64, ptr addrspace(3) @{kname}.lds_b, i32 %{tag}_bp0_{pair}_{ni}\n\
                 \x20 %{tag}_b128_{pair}_{ni} = load <2 x i64>, ptr addrspace(3) %{tag}_bp_{pair}_{ni}, align 16\n\
                 \x20 %{tag}_b64_{ks0}_{ni} = extractelement <2 x i64> %{tag}_b128_{pair}_{ni}, i32 0\n\
                 \x20 %{tag}_b64_{ks1}_{ni} = extractelement <2 x i64> %{tag}_b128_{pair}_{ni}, i32 1\n"
            );
            for ks in [ks0, ks1] {
                if needs_bitcast {
                    let _ = writeln!(out, "  %{tag}_bf_{ks}_{ni} = bitcast i64 %{tag}_b64_{ks}_{ni} to {opty}");
                } else {
                    let _ = writeln!(out, "  %{tag}_bf_{ks}_{ni} = add i64 %{tag}_b64_{ks}_{ni}, 0");
                }
            }
        }
    }
    if let Some(pf) = prefetch {
        emit_fast_global_loads_rows(out, pf.gl_pfx, pf.ap_row_pfx, pf.bp_row_pfx, pf.a_gt, pf.b_gt, pf.kbase, true, 0..cfg.a_chunks, 0..cfg.b_chunks);
    }
    out.push_str("  call void @llvm.amdgcn.sched.barrier(i32 0)\n");
    if emit_prio {
        out.push_str("  call void @llvm.amdgcn.s.setprio(i16 1)\n");
    }
    let total_ks = k_pairs * 2;
    for ks in 0..total_ks {
        let in_pfx = if ks == 0 { acc_in.to_owned() } else { format!("{tag}_s{}_", ks - 1) };
        let out_pfx = if ks + 1 == total_ks { acc_out.to_owned() } else { format!("{tag}_s{ks}_") };
        for mi in 0..cfg.m_subtiles {
            for ni in 0..cfg.n_subtiles {
                let slot = mi * cfg.n_subtiles + ni;
                let _ = writeln!(
                    out,
                    "  %{out_pfx}{slot} = call <4 x float> @{intr}({opty} %{tag}_af_{ks}_{mi}, {opty} %{tag}_bf_{ks}_{ni}, <4 x float> %{in_pfx}{slot}, i32 0, i32 0, i32 0)"
                );
            }
        }
    }
    if emit_prio {
        out.push_str("  call void @llvm.amdgcn.s.setprio(i16 0)\n");
    }
    out.push_str("  call void @llvm.amdgcn.sched.barrier(i32 0)\n");
    if let Some(pf) = prefetch {
        emit_lds_stores_const_stage(
            out,
            cfg,
            pf.gl_pfx,
            &format!("{tag}_st"),
            0..cfg.a_chunks,
            0..cfg.b_chunks,
            pf.do_san,
            Some(pf.nxt_a_off),
            Some(pf.nxt_b_off),
        );
        out.push_str(BARRIER_WG);
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_cdna_m8_kernel(
    out: &mut String,
    target: IsaTarget,
    kind: M8Tile32Kind,
    name: &str,
    a_elem: GlobalElem,
    b_elem: GlobalElem,
    mfma: MfmaKind,
    is_lt: bool,
) {
    let is_fp8 = a_elem.is_fp8() && b_elem.is_fp8();
    let sanitize_fnuz = is_fp8 && target == IsaTarget::Gfx942;
    let is_persist_sk = kind == M8Tile32Kind::PersistSk128x64;
    let is_streamk = kind == M8Tile32Kind::StreamK128x128;
    let has_ws = is_persist_sk || is_streamk;

    let (bm, bn, a_chunks, b_chunks, step_rows, m_subtiles, n_subtiles, lds_a_words, lds_b_words, fn_attr) =
        match kind {
            M8Tile32Kind::Tile256x224 => (
                256u32,
                224u32,
                4u32,
                4u32,
                64u32,
                1u32,
                7u32,
                256 * M8_LDS_STRIDE_I64,
                224 * M8_LDS_STRIDE_I64,
                "#5",
            ),
            M8Tile32Kind::Skinny128x64 | M8Tile32Kind::PersistSk128x64 => (
                128u32,
                64u32,
                4u32,
                2u32,
                32u32,
                2u32,
                1u32,
                128 * M8_LDS_STRIDE_I64,
                64 * M8_LDS_STRIDE_I64,
                "#6",
            ),
            M8Tile32Kind::StreamK128x128 => (
                128u32,
                128u32,
                4u32,
                4u32,
                32u32,
                2u32,
                2u32,
                SK_LDS_BUF_WORDS,
                SK_LDS_BUF_WORDS,
                "#6",
            ),
        };
    let acc_slots = m_subtiles * n_subtiles;

    let cfg = M8KernelCfg {
        name,
        a_elem,
        b_elem,
        mfma,
        is_fp8,
        sanitize_fnuz,
        bm,
        bn,
        a_chunks,
        b_chunks,
        step_rows,
        m_subtiles,
        n_subtiles,
        acc_slots,
        lds_stride_i64: M8_LDS_STRIDE_I64,
    };

    let bk: u32 = if is_fp8 { 128 } else { 64 };
    let bk_shift: u32 = if is_fp8 { 7 } else { 6 };
    let elems_per_16b: u32 = if is_fp8 { 16 } else { 8 };
    let elems_shift: u32 = if is_fp8 { 4 } else { 3 };
    let gt = a_elem.global_ty();
    let ga = a_elem.global_align();
    let b_gt = b_elem.global_ty();
    let b_ga = b_elem.global_align();

    let _ = writeln!(
        out,
        "@{name}.lds_a = internal addrspace(3) global [{lds_a_words} x i64] undef, align 16\n\
         @{name}.lds_b = internal addrspace(3) global [{lds_b_words} x i64] undef, align 16\n"
    );

    if is_lt {
        if has_ws {
            let _ = writeln!(
                out,
                "define amdgpu_kernel void @{name}(ptr addrspace(1) %A, ptr addrspace(1) %B, ptr addrspace(1) %C, \
                 i32 %m, i32 %n, i32 %k, i32 %lda, i32 %ldb, i32 %ldc, i64 %sa, i64 %sb, i64 %sc, \
                 i32 %ta, i32 %tb, float %alpha_in, float %beta, i32 %out_kind, ptr addrspace(1) %bias_ptr, \
                 ptr addrspace(1) %a_scale_ptr, ptr addrspace(1) %b_scale_ptr, i32 %flags, \
                 ptr addrspace(1) %ws_partials, ptr addrspace(1) %ws_flags, i32 %num_wgs) {fn_attr} {{"
            );
        } else {
            let _ = writeln!(
                out,
                "define amdgpu_kernel void @{name}(ptr addrspace(1) %A, ptr addrspace(1) %B, ptr addrspace(1) %C, \
                 i32 %m, i32 %n, i32 %k, i32 %lda, i32 %ldb, i32 %ldc, i64 %sa, i64 %sb, i64 %sc, \
                 i32 %ta, i32 %tb, float %alpha_in, float %beta, i32 %out_kind, ptr addrspace(1) %bias_ptr, \
                 ptr addrspace(1) %a_scale_ptr, ptr addrspace(1) %b_scale_ptr, i32 %flags) {fn_attr} {{"
            );
        }
    } else if has_ws {
        let _ = writeln!(
            out,
            "define amdgpu_kernel void @{name}(ptr addrspace(1) %A, ptr addrspace(1) %B, ptr addrspace(1) %C, \
             i32 %m, i32 %n, i32 %k, i32 %lda, i32 %ldb, i32 %ldc, i64 %sa, i64 %sb, i64 %sc, \
             i32 %ta, i32 %tb, float %alpha_in, float %beta, i32 %out_f32, \
             ptr addrspace(1) %ws_partials, ptr addrspace(1) %ws_flags, i32 %num_wgs) {fn_attr} {{"
        );
    } else {
        let _ = writeln!(
            out,
            "define amdgpu_kernel void @{name}(ptr addrspace(1) %A, ptr addrspace(1) %B, ptr addrspace(1) %C, \
             i32 %m, i32 %n, i32 %k, i32 %lda, i32 %ldb, i32 %ldc, i64 %sa, i64 %sb, i64 %sc, \
             i32 %ta, i32 %tb, float %alpha_in, float %beta, i32 %out_f32) {fn_attr} {{"
        );
    }

    let vec_align_mask = 15u64;
    let vec_elem_mask = elems_per_16b - 1;
    let _ = write!(
        out,
        "entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %bx_raw = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %by_raw = call i32 @llvm.amdgcn.workgroup.id.y()\n\
         \x20 %bz = call i32 @llvm.amdgcn.workgroup.id.z()\n\
         \x20 %m_z = icmp eq i32 %m, 0\n\
         \x20 %n_z = icmp eq i32 %n, 0\n\
         \x20 %mn_z = or i1 %m_z, %n_z\n\
         \x20 br i1 %mn_z, label %exit_early, label %init_mn\n\
         exit_early:\n  ret void\n\
         init_mn:\n\
         \x20 %bz64 = zext i32 %bz to i64\n\
         \x20 %a_off = mul i64 %bz64, %sa\n\
         \x20 %b_off = mul i64 %bz64, %sb\n\
         \x20 %c_off = mul i64 %bz64, %sc\n\
         \x20 %ta_nz = icmp ne i32 %ta, 0\n\
         \x20 %tb_nz = icmp ne i32 %tb, 0\n\
         \x20 %tb_z = icmp eq i32 %tb, 0\n\
         \x20 %lda64 = zext i32 %lda to i64\n\
         \x20 %ldb64 = zext i32 %ldb to i64\n\
         \x20 %ldc64 = zext i32 %ldc to i64\n\
         \x20 %wave = lshr i32 %tid, 6\n\
         \x20 %lane = and i32 %tid, 63\n\
         \x20 %l32 = and i32 %lane, 31\n\
         \x20 %lg = lshr i32 %lane, 5\n\
         \x20 %lg4 = shl i32 %lg, 2\n\
         \x20 %a_r0 = lshr i32 %tid, 3\n\
         \x20 %a_c16 = and i32 %tid, 7\n\
         \x20 %st_ar0 = shl i32 %a_r0, 4\n\
         \x20 %st_a_swz = and i32 %a_r0, 7\n\
         \x20 %st_c16_swz = xor i32 %a_c16, %st_a_swz\n\
         \x20 %st_c8_swz = shl i32 %st_c16_swz, 1\n\
         \x20 %st_b0_base = add i32 %st_ar0, %st_c8_swz\n"
    );
    let _ = write!(
        out,
        "  %a_pi = ptrtoint ptr addrspace(1) %A to i64\n\
         \x20 %b_pi = ptrtoint ptr addrspace(1) %B to i64\n\
         \x20 %a_pm = and i64 %a_pi, {vec_align_mask}\n\
         \x20 %b_pm = and i64 %b_pi, {vec_align_mask}\n\
         \x20 %a_pok = icmp eq i64 %a_pm, 0\n\
         \x20 %b_pok = icmp eq i64 %b_pm, 0\n\
         \x20 %a_ldm = and i32 %lda, {vec_elem_mask}\n\
         \x20 %b_ldm = and i32 %ldb, {vec_elem_mask}\n\
         \x20 %a_ldok = icmp eq i32 %a_ldm, 0\n\
         \x20 %b_ldok = icmp eq i32 %b_ldm, 0\n\
         \x20 %a_ofm = and i64 %a_off, {vec_elem_mask}\n\
         \x20 %b_ofm = and i64 %b_off, {vec_elem_mask}\n\
         \x20 %a_ofok = icmp eq i64 %a_ofm, 0\n\
         \x20 %b_ofok = icmp eq i64 %b_ofm, 0\n\
         \x20 %av0 = and i1 %ta_nz, %a_pok\n\
         \x20 %av1 = and i1 %a_ldok, %a_ofok\n\
         \x20 %a_vec_cfg = and i1 %av0, %av1\n\
         \x20 %bv0 = and i1 %tb_z, %b_pok\n\
         \x20 %bv1 = and i1 %b_ldok, %b_ofok\n\
         \x20 %b_vec_cfg = and i1 %bv0, %bv1\n\
         \x20 %ab_vec_cfg = and i1 %a_vec_cfg, %b_vec_cfg\n\
         \x20 %kq_vec = shl i32 %a_c16, {elems_shift}\n\
         \x20 %kq_vec64 = zext i32 %kq_vec to i64\n\
         \x20 %k_ge_bk = icmp uge i32 %k, {bk}\n"
    );

    if is_lt {
        emit_lt_scale_load(out, "init_mn");
    } else {
        out.push_str("  %alpha0 = fadd float %alpha_in, 0.0\n");
    }
    if sanitize_fnuz {
        out.push_str("  %alpha = fmul float %alpha0, 4.0\n");
    } else {
        out.push_str("  %alpha = fadd float %alpha0, 0.0\n");
    }

    let _ = write!(
        out,
        "  %beta_nz = fcmp une float %beta, 0.0\n\
         \x20 %c_pi = ptrtoint ptr addrspace(1) %C to i64\n\
         \x20 %c_pm = and i64 %c_pi, 7\n\
         \x20 %c_ofm = and i64 %c_off, 3\n\
         \x20 %c_ldm = and i32 %ldc, 3\n\
         \x20 %c_pok = icmp eq i64 %c_pm, 0\n\
         \x20 %c_ofok = icmp eq i64 %c_ofm, 0\n\
         \x20 %c_ldok = icmp eq i32 %c_ldm, 0\n\
         \x20 %c_v0 = and i1 %c_pok, %c_ofok\n\
         \x20 %c_vec_ok = and i1 %c_v0, %c_ldok\n"
    );
    emit_epilogue_flags(out, is_lt, matches!(mfma, MfmaKind::Bf16(_)));

    out.push_str("  br label %mn_setup\nmn_setup:\n");
    match kind {
        M8Tile32Kind::Tile256x224 => {
            out.push_str(
                "  %wm = shl i32 %wave, 5\n\
                 \x20 %wn = add i32 0, 0\n",
            );
        }
        M8Tile32Kind::Skinny128x64 | M8Tile32Kind::PersistSk128x64 => {
            out.push_str(
                "  %wa = and i32 %wave, 1\n\
                 \x20 %ws = lshr i32 %wave, 1\n\
                 \x20 %wm = shl i32 %wa, 6\n\
                 \x20 %wn = shl i32 %ws, 5\n",
            );
        }
        M8Tile32Kind::StreamK128x128 => {
            out.push_str(
                "  %wa = and i32 %wave, 1\n\
                 \x20 %ws = lshr i32 %wave, 1\n\
                 \x20 %wm = shl i32 %wa, 6\n\
                 \x20 %wn = shl i32 %ws, 6\n",
            );
        }
    }
    out.push_str(
        "  %ar_0_r0 = add i32 %wm, %l32\n\
         \x20 %br_0_r0 = add i32 %wn, %l32\n\
         \x20 %ar_base = shl i32 %ar_0_r0, 4\n\
         \x20 %br_base = shl i32 %br_0_r0, 4\n\
         \x20 %l32_swz = and i32 %l32, 7\n",
    );
    for pair in 0..4u32 {
        let p2 = pair * 2;
        let _ = write!(
            out,
            "  %c16_p{pair} = add i32 %lg, {p2}\n\
             \x20 %rd_c16_p{pair} = xor i32 %c16_p{pair}, %l32_swz\n\
             \x20 %rd_w_p{pair} = shl i32 %rd_c16_p{pair}, 1\n\
             \x20 %ar_p{pair} = add i32 %ar_base, %rd_w_p{pair}\n\
             \x20 %br_p{pair} = add i32 %br_base, %rd_w_p{pair}\n"
        );
    }

    let n_calc = match kind {
        M8Tile32Kind::Tile256x224 => format!("  %tiles_n = udiv i32 %tiles_n_0, {bn}\n"),
        M8Tile32Kind::Skinny128x64 | M8Tile32Kind::PersistSk128x64 => {
            "  %tiles_n = lshr i32 %tiles_n_0, 6\n".to_owned()
        }
        M8Tile32Kind::StreamK128x128 => "  %tiles_n = lshr i32 %tiles_n_0, 7\n".to_owned(),
    };
    let m_shift = if matches!(kind, M8Tile32Kind::Tile256x224) {
        8u32
    } else {
        7u32
    };
    let _ = write!(
        out,
        "  %tiles_m_0 = add i32 %m, {}\n\
         \x20 %tiles_m = lshr i32 %tiles_m_0, {m_shift}\n\
         \x20 %tiles_n_0 = add i32 %n, {}\n\
         {n_calc}\
         \x20 %n_tiles_all = mul i32 %tiles_m, %tiles_n\n\
         \x20 %k_zero = icmp eq i32 %k, 0\n\
         \x20 %k_m1 = add i32 %k, {}\n\
         \x20 %k_iters_raw = lshr i32 %k_m1, {bk_shift}\n\
         \x20 %k_iters = select i1 %k_zero, i32 1, i32 %k_iters_raw\n",
        bm - 1,
        bn - 1,
        bk - 1
    );

    if is_persist_sk {
        out.push_str(
            "  %n_tiles64 = zext i32 %n_tiles_all to i64\n\
             \x20 %k_iters64 = zext i32 %k_iters to i64\n\
             \x20 %total_units = mul i64 %n_tiles64, %k_iters64\n\
             \x20 %nw_pos = icmp ugt i32 %num_wgs, 0\n\
             \x20 %nw_clamped = select i1 %nw_pos, i32 %num_wgs, i32 1\n\
             \x20 %nw64 = zext i32 %nw_clamped to i64\n\
             \x20 %w_lt = icmp ult i64 %nw64, %total_units\n\
             \x20 %w_act64 = select i1 %w_lt, i64 %nw64, i64 %total_units\n\
             \x20 %p64 = zext i32 %bx_raw to i64\n\
             \x20 %p_active = icmp ult i64 %p64, %w_act64\n\
             \x20 br i1 %p_active, label %ps_init, label %ps_exit\n\
             ps_init:\n\
             \x20 %q_u = udiv i64 %total_units, %w_act64\n\
             \x20 %r_u = urem i64 %total_units, %w_act64\n\
             \x20 %p_lt_r = icmp ult i64 %p64, %r_u\n\
             \x20 %p_min_r = select i1 %p_lt_r, i64 %p64, i64 %r_u\n\
             \x20 %u_s0 = mul i64 %p64, %q_u\n\
             \x20 %u_start = add i64 %u_s0, %p_min_r\n\
             \x20 %p1 = add i64 %p64, 1\n\
             \x20 %p1_lt_r = icmp ult i64 %p1, %r_u\n\
             \x20 %p1_min_r = select i1 %p1_lt_r, i64 %p1, i64 %r_u\n\
             \x20 %u_e0 = mul i64 %p1, %q_u\n\
             \x20 %u_end = add i64 %u_e0, %p1_min_r\n\
             \x20 %qu_p1 = add i64 %q_u, 1\n\
             \x20 %r_bnd = mul i64 %r_u, %qu_p1\n\
             \x20 br label %ps_tile_hdr\n\
             ps_tile_hdr:\n\
             \x20 %u_cur = phi i64 [ %u_start, %ps_init ], [ %u_tile_end, %ps_tile_latch ]\n\
             \x20 %ps_more = icmp ult i64 %u_cur, %u_end\n\
             \x20 br i1 %ps_more, label %ps_tile_body, label %ps_exit\n\
             ps_tile_body:\n\
             \x20 %tile_idx64 = udiv i64 %u_cur, %k_iters64\n\
             \x20 %tid_lin = trunc i64 %tile_idx64 to i32\n\
             \x20 %tile_u0 = mul i64 %tile_idx64, %k_iters64\n\
             \x20 %tile_u1 = add i64 %tile_u0, %k_iters64\n\
             \x20 %ks_start64 = sub i64 %u_cur, %tile_u0\n\
             \x20 %u_end_lt_u1 = icmp ult i64 %u_end, %tile_u1\n\
             \x20 %u_tile_end = select i1 %u_end_lt_u1, i64 %u_end, i64 %tile_u1\n\
             \x20 %ks_end64 = sub i64 %u_tile_end, %tile_u0\n\
             \x20 %ks_start = trunc i64 %ks_start64 to i32\n\
             \x20 %ks_end = trunc i64 %ks_end64 to i32\n",
        );
        emit_wgm8_tile_coords(out, bm, bn);
        let _ = write!(
            out,
            "  %k0_start_raw = shl i32 %ks_start, {bk_shift}\n\
             \x20 %k0_start = select i1 %k_zero, i32 0, i32 %k0_start_raw\n\
             \x20 %k0_limit_raw = shl i32 %ks_end, {bk_shift}\n\
             \x20 %k0_limit = call i32 @llvm.umin.i32(i32 %k0_limit_raw, i32 %k)\n\
             \x20 %k_span = sub i32 %k0_limit, %k0_start\n\
             \x20 %k_span_ge_bk = icmp uge i32 %k_span, {bk}\n\
             \x20 %is_fast_entry = and i1 %ab_vec_cfg, %k_span_ge_bk\n\
             \x20 %ps_is_head = icmp eq i32 %ks_start, 0\n\
             \x20 %ps_is_tail = icmp eq i32 %ks_end, %k_iters\n\
             \x20 br label %k_dispatch\n"
        );
    } else if is_streamk {
        out.push_str(
            "  %sk_ok1 = icmp ugt i32 %num_wgs, 1\n\
             \x20 %split_k = select i1 %sk_ok1, i32 %num_wgs, i32 1\n\
             \x20 %kb_it = udiv i32 %k_iters, %split_k\n\
             \x20 %kr_it = urem i32 %k_iters, %split_k\n\
             \x20 %s_min = call i32 @llvm.umin.i32(i32 %by_raw, i32 %kr_it)\n\
             \x20 %s_b0 = mul i32 %by_raw, %kb_it\n\
             \x20 %ks_start = add i32 %s_b0, %s_min\n\
             \x20 %sp1 = add i32 %by_raw, 1\n\
             \x20 %sp1_min = call i32 @llvm.umin.i32(i32 %sp1, i32 %kr_it)\n\
             \x20 %sp1_b0 = mul i32 %sp1, %kb_it\n\
             \x20 %ks_end = add i32 %sp1_b0, %sp1_min\n\
             \x20 %has_work = icmp ult i32 %ks_start, %ks_end\n\
             \x20 %tile_ok = icmp ult i32 %bx_raw, %n_tiles_all\n\
             \x20 %do_work = and i1 %has_work, %tile_ok\n\
             \x20 br i1 %do_work, label %sk_setup, label %sk_exit\n\
             sk_setup:\n",
        );
        emit_xcd_swizzle(out, "%bx_raw");
        emit_wgm8_tile_coords(out, bm, bn);
        let _ = write!(
            out,
            "  %k0_start_raw = shl i32 %ks_start, {bk_shift}\n\
             \x20 %k0_start = select i1 %k_zero, i32 0, i32 %k0_start_raw\n\
             \x20 %k0_limit_raw = shl i32 %ks_end, {bk_shift}\n\
             \x20 %k0_limit = call i32 @llvm.umin.i32(i32 %k0_limit_raw, i32 %k)\n\
             \x20 %k_span = sub i32 %k0_limit, %k0_start\n\
             \x20 %k_span_ge_bk = icmp uge i32 %k_span, {bk}\n\
             \x20 %is_fast_entry = and i1 %ab_vec_cfg, %k_span_ge_bk\n\
             \x20 br label %k_dispatch\n"
        );
    } else {
        out.push_str(
            "  %wg0_0 = mul i32 %by_raw, %tiles_m\n\
             \x20 %wg0 = add i32 %wg0_0, %bx_raw\n",
        );
        emit_xcd_swizzle(out, "%wg0");
        emit_wgm8_tile_coords(out, bm, bn);
        out.push_str(
            "  br i1 %k_zero, label %epi_entry, label %k_chk_fast\n\
             k_chk_fast:\n\
             \x20 %is_fast_entry = and i1 %ab_vec_cfg, %k_ge_bk\n\
             \x20 %k0_start = add i32 0, 0\n\
             \x20 %k0_limit = add i32 %k, 0\n\
             \x20 br label %k_dispatch\n",
        );
    }

    let fp8_branch_nosan = is_lt && sanitize_fnuz;
    if fp8_branch_nosan {
        out.push_str(
            "k_dispatch:\n\
             \x20 br i1 %is_fast_entry, label %k_fnuz_chk, label %k_tail_pre\n\
             k_fnuz_chk:\n\
             \x20 %fnuz_fast_fl = and i32 %flags, 256\n\
             \x20 %fnuz_fast = icmp ne i32 %fnuz_fast_fl, 0\n\
             \x20 br i1 %fnuz_fast, label %k_pro_fns, label %k_pro_f\n",
        );
    } else {
        out.push_str(
            "k_dispatch:\n\
             \x20 br i1 %is_fast_entry, label %k_pro_f, label %k_tail_pre\n",
        );
    }

    let emit_fast_loop = |out: &mut String, sfx: &str, do_san: bool| {
        let _ = write!(
            out,
            "k_pro_{sfx}:\n\
             \x20 %{sfx}_m_m1 = sub i32 %m, 1\n\
             \x20 %{sfx}_n_m1 = sub i32 %n, 1\n\
             \x20 %{sfx}_ag_0 = add i32 %row_base, %a_r0\n\
             \x20 %{sfx}_bg_0 = add i32 %col_base, %a_r0\n\
             \x20 %{sfx}_a_base_off = add i64 %a_off, %kq_vec64\n\
             \x20 %{sfx}_a_base_ptr = getelementptr inbounds {gt}, ptr addrspace(1) %A, i64 %{sfx}_a_base_off\n\
             \x20 %{sfx}_b_base_off = add i64 %b_off, %kq_vec64\n\
             \x20 %{sfx}_b_base_ptr = getelementptr inbounds {b_gt}, ptr addrspace(1) %B, i64 %{sfx}_b_base_off\n"
        );
        for c in 0..a_chunks {
            let roff = c * step_rows;
            let raw_sym = if roff == 0 {
                format!("%{sfx}_ag_0")
            } else {
                let _ = writeln!(out, "  %{sfx}_ag_r_{c} = add i32 %{sfx}_ag_0, {roff}");
                format!("%{sfx}_ag_r_{c}")
            };
            let _ = write!(
                out,
                "  %{sfx}_ag_c_{c} = call i32 @llvm.umin.i32(i32 {raw_sym}, i32 %{sfx}_m_m1)\n\
                 \x20 %{sfx}_ag64_{c} = zext i32 %{sfx}_ag_c_{c} to i64\n\
                 \x20 %{sfx}_a_row_off_{c} = mul i64 %{sfx}_ag64_{c}, %lda64\n\
                 \x20 %{sfx}_ap_row_{c} = getelementptr inbounds {gt}, ptr addrspace(1) %{sfx}_a_base_ptr, i64 %{sfx}_a_row_off_{c}\n"
            );
        }
        for c in 0..b_chunks {
            let roff = c * step_rows;
            let raw_sym = if roff == 0 {
                format!("%{sfx}_bg_0")
            } else {
                let _ = writeln!(out, "  %{sfx}_bg_r_{c} = add i32 %{sfx}_bg_0, {roff}");
                format!("%{sfx}_bg_r_{c}")
            };
            let _ = write!(
                out,
                "  %{sfx}_bg_c_{c} = call i32 @llvm.umin.i32(i32 {raw_sym}, i32 %{sfx}_n_m1)\n\
                 \x20 %{sfx}_bg64_{c} = zext i32 %{sfx}_bg_c_{c} to i64\n\
                 \x20 %{sfx}_b_row_off_{c} = mul i64 %{sfx}_bg64_{c}, %ldb64\n\
                 \x20 %{sfx}_bp_row_{c} = getelementptr inbounds {b_gt}, ptr addrspace(1) %{sfx}_b_base_ptr, i64 %{sfx}_b_row_off_{c}\n"
            );
        }
        let ap_row_pfx = format!("%{sfx}_ap_row_");
        let bp_row_pfx = format!("%{sfx}_bp_row_");
        let gl_pfx = format!("fp_{sfx}");
        let st_pfx = format!("fp_st_{sfx}");
        emit_fast_global_loads_rows(out, &gl_pfx, &ap_row_pfx, &bp_row_pfx, gt, b_gt, "%k0_start", true, 0..a_chunks, 0..b_chunks);
        emit_lds_stores_const(out, &cfg, &gl_pfx, &st_pfx, 0..a_chunks, 0..b_chunks, do_san);
        out.push_str(BARRIER_WG);
        let _ = write!(
            out,
            "  br label %k_pro_done_{sfx}\n\
             k_pro_done_{sfx}:\n\
             \x20 br label %k_fast_hdr_{sfx}\n\
             k_fast_hdr_{sfx}:\n\
             \x20 %kf_cur_{sfx} = phi i32 [ %k0_start, %k_pro_done_{sfx} ], [ %kf_next_{sfx}, %k_fast_latch_{sfx} ]\n"
        );
        for slot in 0..acc_slots {
            let _ = writeln!(
                out,
                "  %af_{sfx}_{slot} = phi <16 x float> [ zeroinitializer, %k_pro_done_{sfx} ], [ %hb_out_{sfx}_{slot}, %k_fast_latch_{sfx} ]"
            );
        }
        let _ = write!(
            out,
            "  %kf_next_{sfx} = add i32 %kf_cur_{sfx}, {bk}\n\
             \x20 %kf_next_end_{sfx} = add i32 %kf_cur_{sfx}, {}\n\
             \x20 %has_next_tile_{sfx} = icmp ule i32 %kf_next_end_{sfx}, %k0_limit\n\
             \x20 br i1 %has_next_tile_{sfx}, label %k_fast_body_{sfx}, label %k_fast_last_{sfx}\n\
             k_fast_body_{sfx}:\n",
            2 * bk
        );
        emit_cdna_mfma_32x32_scheduled(
            out,
            &cfg,
            &format!("hb_{sfx}"),
            &format!("af_{sfx}_"),
            &format!("hb_out_{sfx}_"),
            Some(Cdna32Prefetch {
                gl_pfx: &format!("gn_{sfx}"),
                ap_row_pfx: &ap_row_pfx,
                bp_row_pfx: &bp_row_pfx,
                a_gt: gt,
                b_gt,
                kbase: &format!("%kf_next_{sfx}"),
            }),
            matches!(
                kind,
                M8Tile32Kind::Skinny128x64 | M8Tile32Kind::PersistSk128x64
            ),
        );
        out.push_str(BARRIER_WG);
        emit_lds_stores_const(out, &cfg, &format!("gn_{sfx}"), &format!("hb_st_{sfx}"), 0..a_chunks, 0..b_chunks, do_san);
        out.push_str(BARRIER_WG);
        let _ = write!(
            out,
            "  br label %k_fast_latch_{sfx}\n\
             k_fast_latch_{sfx}:\n\
             \x20 br label %k_fast_hdr_{sfx}, !llvm.loop !0\n\
             k_fast_last_{sfx}:\n"
        );
        emit_cdna_mfma_32x32_scheduled(
            out,
            &cfg,
            &format!("hl_{sfx}"),
            &format!("af_{sfx}_"),
            &format!("hl_out_{sfx}_"),
            None,
            false,
        );
        out.push_str(BARRIER_WG);
        out.push_str("  br label %k_tail_chk\n");
    };

    emit_fast_loop(out, "f", sanitize_fnuz && is_fp8);
    if fp8_branch_nosan {
        emit_fast_loop(out, "fns", false);
    }

    if fp8_branch_nosan {
        out.push_str(
            "k_tail_pre:\n  br label %k_tail_chk\nk_tail_chk:\n\
             \x20 %kt0 = phi i32 [ %k0_start, %k_tail_pre ], [ %kf_next_f, %k_fast_last_f ], [ %kf_next_fns, %k_fast_last_fns ], [ %kt_next, %k_tail_latch ]\n",
        );
        for slot in 0..acc_slots {
            let _ = writeln!(
                out,
                "  %at_{slot} = phi <16 x float> [ zeroinitializer, %k_tail_pre ], [ %hl_out_f_{slot}, %k_fast_last_f ], [ %hl_out_fns_{slot}, %k_fast_last_fns ], [ %atn_{slot}, %k_tail_latch ]"
            );
        }
    } else {
        out.push_str(
            "k_tail_pre:\n  br label %k_tail_chk\nk_tail_chk:\n\
             \x20 %kt0 = phi i32 [ %k0_start, %k_tail_pre ], [ %kf_next_f, %k_fast_last_f ], [ %kt_next, %k_tail_latch ]\n",
        );
        for slot in 0..acc_slots {
            let _ = writeln!(
                out,
                "  %at_{slot} = phi <16 x float> [ zeroinitializer, %k_tail_pre ], [ %hl_out_f_{slot}, %k_fast_last_f ], [ %atn_{slot}, %k_tail_latch ]"
            );
        }
    }
    out.push_str("  %kt_more = icmp ult i32 %kt0, %k0_limit\n  br i1 %kt_more, label %k_tail_body, label %k_done_acc\nk_tail_body:\n");
    emit_slow_global_to_lds(&cfg, out, gt, ga, b_gt, b_ga, elems_per_16b, elems_shift, bk_shift, "%kt0");
    out.push_str(BARRIER_WG);
    emit_cdna_mfma_32x32_scheduled(out, &cfg, "tm", "at_", "atn_", None, false);
    out.push_str(BARRIER_WG);
    let _ = writeln!(out, "  %kt_next = add i32 %kt0, {bk}");
    out.push_str("  br label %k_tail_latch\nk_tail_latch:\n  br label %k_tail_chk\n\nk_done_acc:\n");

    if is_persist_sk {
        let partial_elems = TILE_STREAMK_PARTIAL_ELEMS;
        out.push_str(
            "  br i1 %ps_is_head, label %ps_chk_head_tail, label %ps_store_peer\n\
             ps_chk_head_tail:\n\
             \x20 br i1 %ps_is_tail, label %epi_entry, label %ps_wait_peers\n\
             ps_store_peer:\n\
             \x20 %ps_slot64 = zext i32 %bx_raw to i64\n",
        );
        let _ = write!(
            out,
            "  %ps_pbase = mul i64 %ps_slot64, {partial_elems}\n\
             \x20 %ps_t4 = shl i32 %tid, 2\n\
             \x20 %ps_t4_64 = zext i32 %ps_t4 to i64\n\
             \x20 %ps_p_tid = add i64 %ps_pbase, %ps_t4_64\n"
        );
        for slot in 0..acc_slots {
            for b in 0..4u32 {
                let v = slot * 4 + b;
                let b0 = b * 4;
                let v_off = v * 1024;
                let _ = write!(
                    out,
                    "  %ps_v4_{v} = shufflevector <16 x float> %at_{slot}, <16 x float> poison, <4 x i32> <i32 {b0}, i32 {}, i32 {}, i32 {}>\n\
                     \x20 %ps_gi_{v} = add i64 %ps_p_tid, {v_off}\n\
                     \x20 %ps_ptr_{v} = getelementptr inbounds float, ptr addrspace(1) %ws_partials, i64 %ps_gi_{v}\n\
                     \x20 store <4 x float> %ps_v4_{v}, ptr addrspace(1) %ps_ptr_{v}, align 16\n",
                    b0 + 1,
                    b0 + 2,
                    b0 + 3
                );
            }
        }
        out.push_str(BARRIER_WG);
        out.push_str(
            "  %ps_st_t0 = icmp eq i32 %tid, 0\n\
             \x20 br i1 %ps_st_t0, label %ps_sig_peer, label %ps_tile_latch\n\
             ps_sig_peer:\n\
             \x20 fence syncscope(\"agent\") release\n\
             \x20 %ps_sig_p = getelementptr inbounds i32, ptr addrspace(1) %ws_flags, i32 %tid_lin\n\
             \x20 %ps_sig_old = atomicrmw add ptr addrspace(1) %ps_sig_p, i32 1 syncscope(\"agent\") release, align 4\n\
             \x20 br label %ps_tile_latch\n\
             ps_wait_peers:\n\
             \x20 %u_last = sub i64 %tile_u1, 1\n\
             \x20 %u_lt_rbnd = icmp ult i64 %u_last, %r_bnd\n\
             \x20 %u_sub_r = sub i64 %u_last, %r_bnd\n\
             \x20 %ql_fast = udiv i64 %u_last, %qu_p1\n\
             \x20 %ql_slow0 = udiv i64 %u_sub_r, %q_u\n\
             \x20 %ql_slow = add i64 %r_u, %ql_slow0\n\
             \x20 %q_last64 = select i1 %u_lt_rbnd, i64 %ql_fast, i64 %ql_slow\n\
             \x20 %q_last = trunc i64 %q_last64 to i32\n\
             \x20 %n_peers = sub i32 %q_last, %bx_raw\n\
             \x20 %ps_wf_p = getelementptr inbounds i32, ptr addrspace(1) %ws_flags, i32 %tid_lin\n\
             \x20 %ps_wt_t0 = icmp eq i32 %tid, 0\n\
             \x20 br i1 %ps_wt_t0, label %ps_spin_hdr, label %ps_wait_join\n\
             ps_spin_hdr:\n\
             \x20 %ps_fl = load atomic i32, ptr addrspace(1) %ps_wf_p syncscope(\"agent\") acquire, align 4\n\
             \x20 %ps_ready = icmp uge i32 %ps_fl, %n_peers\n\
             \x20 br i1 %ps_ready, label %ps_spin_done, label %ps_spin_hdr\n\
             ps_spin_done:\n\
             \x20 store atomic i32 0, ptr addrspace(1) %ps_wf_p syncscope(\"agent\") release, align 4\n\
             \x20 br label %ps_wait_join\n\
             ps_wait_join:\n",
        );
        out.push_str(BARRIER_WG);
        out.push_str(
            "  fence syncscope(\"agent\") acquire\n\
             \x20 %ps_rd_t4 = shl i32 %tid, 2\n\
             \x20 %ps_rd_t4_64 = zext i32 %ps_rd_t4 to i64\n\
             \x20 br label %ps_red_hdr\n\
             ps_red_hdr:\n\
             \x20 %peer = phi i32 [ 1, %ps_wait_join ], [ %peer_next, %ps_red_latch ]\n",
        );
        for slot in 0..acc_slots {
            let _ = writeln!(
                out,
                "  %ps_acc_{slot} = phi <16 x float> [ %at_{slot}, %ps_wait_join ], [ %ps_sum_{slot}, %ps_red_latch ]"
            );
        }
        out.push_str(
            "  %ps_red_more = icmp ule i32 %peer, %n_peers\n\
             \x20 br i1 %ps_red_more, label %ps_red_body, label %epi_entry\n\
             ps_red_body:\n\
             \x20 %ps_pwg = add i32 %bx_raw, %peer\n\
             \x20 %ps_pwg64 = zext i32 %ps_pwg to i64\n",
        );
        let _ = writeln!(out, "  %ps_rbase = mul i64 %ps_pwg64, {partial_elems}");
        out.push_str("  %ps_r_tid = add i64 %ps_rbase, %ps_rd_t4_64\n");
        for slot in 0..acc_slots {
            for b in 0..4u32 {
                let v = slot * 4 + b;
                let v_off = v * 1024;
                let _ = write!(
                    out,
                    "  %ps_rgi_{v} = add i64 %ps_r_tid, {v_off}\n\
                     \x20 %ps_rptr_{v} = getelementptr inbounds float, ptr addrspace(1) %ws_partials, i64 %ps_rgi_{v}\n\
                     \x20 %ps_pval_{v} = load <4 x float>, ptr addrspace(1) %ps_rptr_{v}, align 16\n"
                );
            }
            let s0 = slot * 4;
            let _ = write!(
                out,
                "  %ps_p8a_{slot} = shufflevector <4 x float> %ps_pval_{s0}, <4 x float> %ps_pval_{}, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>\n\
                 \x20 %ps_p8b_{slot} = shufflevector <4 x float> %ps_pval_{}, <4 x float> %ps_pval_{}, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>\n\
                 \x20 %ps_p16_{slot} = shufflevector <8 x float> %ps_p8a_{slot}, <8 x float> %ps_p8b_{slot}, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>\n\
                 \x20 %ps_sum_{slot} = fadd <16 x float> %ps_acc_{slot}, %ps_p16_{slot}\n",
                s0 + 1,
                s0 + 2,
                s0 + 3
            );
        }
        out.push_str(
            "  %peer_next = add i32 %peer, 1\n\
             \x20 br label %ps_red_latch\n\
             ps_red_latch:\n\
             \x20 br label %ps_red_hdr\n",
        );
        emit_epilogue_sub(out, &cfg, bm, is_lt, "ps_tile_latch", &[("%ps_chk_head_tail", "%at_"), ("%ps_red_hdr", "%ps_acc_")], 32);
        out.push_str("ps_tile_latch:\n");
        out.push_str(BARRIER_WG);
        out.push_str("  br label %ps_tile_hdr\nps_exit:\n  ret void\n}\n\n");
    } else if is_streamk {
        emit_splitk_store_partials(out, &cfg);
        emit_epilogue_sub(out, &cfg, bm, is_lt, "sk_exit", &[("%k_done_acc", "%at_")], 32);
        out.push_str("sk_exit:\n  ret void\n}\n\n");
    } else {
        out.push_str("  br label %epi_entry\n");
        emit_epilogue_sub(out, &cfg, bm, is_lt, "epi_exit", &[("%mn_setup", "0"), ("%k_done_acc", "%at_")], 32);
        out.push_str("epi_exit:\n  ret void\n}\n\n");
    }
}

const BARRIER_WG: &str =
    "  fence syncscope(\"workgroup\") release\n  call void @llvm.amdgcn.s.barrier()\n  fence syncscope(\"workgroup\") acquire\n";

fn emit_lt_scale_load(out: &mut String, entry_lbl: &str) {
    let _ = write!(
        out,
        "  %as_i = ptrtoint ptr addrspace(1) %a_scale_ptr to i64\n\
         \x20 %as_nz = icmp ne i64 %as_i, 0\n\
         \x20 br i1 %as_nz, label %as_ld, label %bs_chk\n\
         as_ld:\n\
         \x20 %as_v = load float, ptr addrspace(1) %a_scale_ptr, align 4\n\
         \x20 %al_a = fmul float %alpha_in, %as_v\n\
         \x20 br label %bs_chk\n\
         bs_chk:\n\
         \x20 %al1 = phi float [ %alpha_in, %{entry_lbl} ], [ %al_a, %as_ld ]\n\
         \x20 %bs_i = ptrtoint ptr addrspace(1) %b_scale_ptr to i64\n\
         \x20 %bs_nz = icmp ne i64 %bs_i, 0\n\
         \x20 br i1 %bs_nz, label %bs_ld, label %al_done\n\
         bs_ld:\n\
         \x20 %bs_v = load float, ptr addrspace(1) %b_scale_ptr, align 4\n\
         \x20 %al_b = fmul float %al1, %bs_v\n\
         \x20 br label %al_done\n\
         al_done:\n\
         \x20 %alpha0 = phi float [ %al1, %bs_chk ], [ %al_b, %bs_ld ]\n"
    );
}

fn emit_epilogue_flags(out: &mut String, is_lt: bool, is_bf16_out: bool) {
    if is_lt {
        out.push_str(
            "  %of32 = icmp eq i32 %out_kind, 1\n\
             \x20 %obf16 = icmp eq i32 %out_kind, 2\n\
             \x20 %fl_bi = and i32 %flags, 16\n\
             \x20 %bp_i = ptrtoint ptr addrspace(1) %bias_ptr to i64\n\
             \x20 %bp_nz = icmp ne i64 %bp_i, 0\n\
             \x20 %fl_bi_nz = icmp ne i32 %fl_bi, 0\n\
             \x20 %has_bias = and i1 %fl_bi_nz, %bp_nz\n\
             \x20 %bty_s = lshr i32 %flags, 5\n\
             \x20 %bty = and i32 %bty_s, 3\n\
             \x20 %bi_16 = icmp ne i32 %bty, 0\n\
             \x20 %bi_bf16 = icmp eq i32 %bty, 2\n\
             \x20 %fl_bc = and i32 %flags, 128\n\
             \x20 %bi_col = icmp ne i32 %fl_bc, 0\n\
             \x20 %act = and i32 %flags, 15\n\
             \x20 %is_relu = icmp eq i32 %act, 1\n\
             \x20 %is_gelu = icmp eq i32 %act, 2\n\
             \x20 %any_act = or i1 %is_relu, %is_gelu\n\
             \x20 %any_lt = or i1 %has_bias, %any_act\n\
             \x20 %epi_slow_cfg = or i1 %beta_nz, %any_lt\n",
        );
    } else {
        let _ = writeln!(
            out,
            "  %of32 = icmp ne i32 %out_f32, 0\n\
             \x20 %obf16 = icmp eq i32 %out_f32, {}\n\
             \x20 %has_bias = icmp eq i1 true, false\n\
             \x20 %bi_16 = icmp eq i1 true, false\n\
             \x20 %bi_bf16 = icmp eq i1 true, false\n\
             \x20 %bi_col = icmp eq i1 true, false\n\
             \x20 %is_relu = icmp eq i1 true, false\n\
             \x20 %is_gelu = icmp eq i1 true, false\n\
             \x20 %epi_slow_cfg = or i1 %beta_nz, false",
            if is_bf16_out { "0" } else { "2" }
        );
    }
}

fn emit_xcd_swizzle(out: &mut String, wg0_sym: &str) {
    let _ = write!(
        out,
        "  %swz_ok = icmp uge i32 %n_tiles_all, 64\n\
         \x20 %xcd = and i32 {wg0_sym}, 7\n\
         \x20 %xcd_loc = lshr i32 {wg0_sym}, 3\n\
         \x20 %q8 = lshr i32 %n_tiles_all, 3\n\
         \x20 %r8 = and i32 %n_tiles_all, 7\n\
         \x20 %ex8 = call i32 @llvm.umin.i32(i32 %xcd, i32 %r8)\n\
         \x20 %xb0 = mul i32 %xcd, %q8\n\
         \x20 %xb1 = add i32 %xb0, %ex8\n\
         \x20 %swz_lin = add i32 %xb1, %xcd_loc\n\
         \x20 %tid_lin = select i1 %swz_ok, i32 %swz_lin, i32 {wg0_sym}\n"
    );
}

fn emit_wgm8_tile_coords(out: &mut String, bm: u32, bn: u32) {
    let _ = write!(
        out,
        "  %grp_size_nom = shl i32 %tiles_m, 3\n\
         \x20 %gid = udiv i32 %tid_lin, %grp_size_nom\n\
         \x20 %first_col = shl i32 %gid, 3\n\
         \x20 %rem_n = sub i32 %tiles_n, %first_col\n\
         \x20 %grp_w = call i32 @llvm.umin.i32(i32 %rem_n, i32 8)\n\
         \x20 %within = urem i32 %tid_lin, %grp_size_nom\n\
         \x20 %bx_sw = udiv i32 %within, %grp_w\n\
         \x20 %by_in = urem i32 %within, %grp_w\n\
         \x20 %by_sw = add i32 %first_col, %by_in\n\
         \x20 %row_base = mul i32 %bx_sw, {bm}\n\
         \x20 %col_base = mul i32 %by_sw, {bn}\n"
    );
}

#[allow(clippy::too_many_arguments)]
fn emit_fast_global_loads_rows(
    out: &mut String,
    pfx: &str,
    ap_row_pfx: &str,
    bp_row_pfx: &str,
    a_gt: &str,
    b_gt: &str,
    kbase: &str,
    emit_kb64: bool,
    a_range: std::ops::Range<u32>,
    b_range: std::ops::Range<u32>,
) {
    if emit_kb64 {
        let _ = writeln!(out, "  %{pfx}_kb64 = zext i32 {kbase} to i64");
    }
    for c in a_range {
        let _ = write!(
            out,
            "  %{pfx}_ap_{c} = getelementptr inbounds {a_gt}, ptr addrspace(1) {ap_row_pfx}{c}, i64 %{pfx}_kb64\n\
             \x20 %{pfx}_a_{c} = load <4 x i32>, ptr addrspace(1) %{pfx}_ap_{c}, align 16\n"
        );
    }
    for c in b_range {
        let _ = write!(
            out,
            "  %{pfx}_bp_{c} = getelementptr inbounds {b_gt}, ptr addrspace(1) {bp_row_pfx}{c}, i64 %{pfx}_kb64\n\
             \x20 %{pfx}_b_{c} = load <4 x i32>, ptr addrspace(1) %{pfx}_bp_{c}, align 16\n"
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_lds_stores_const_stage(
    out: &mut String,
    cfg: &M8KernelCfg<'_>,
    src_pfx: &str,
    ssa_tag: &str,
    a_range: std::ops::Range<u32>,
    b_range: std::ops::Range<u32>,
    sanitize: bool,
    stage_a_off: Option<&str>,
    stage_b_off: Option<&str>,
) {
    let kname = cfg.name;
    let has_both = sanitize && !a_range.is_empty() && !b_range.is_empty();
    let emit_chunk = |out: &mut String, op: &str, c: u32, lds_sym: &str, tile_dim: u32, stage_off: Option<&str>| {
        let row_base = c * cfg.step_rows;
        let needs_guard = row_base + cfg.step_rows > tile_dim;
        let valid_rows = tile_dim.saturating_sub(row_base);
        if needs_guard {
            let _ = write!(
                out,
                "  %{ssa_tag}_{op}g_{c} = icmp ult i32 %a_r0, {valid_rows}\n\
                 \x20 br i1 %{ssa_tag}_{op}g_{c}, label %{ssa_tag}_{op}do_{c}, label %{ssa_tag}_{op}sk_{c}\n\
                 {ssa_tag}_{op}do_{c}:\n"
            );
        }
        let val_sym = if sanitize {
            let _ = writeln!(
                out,
                "  %{ssa_tag}_{op}san_{c} = call <4 x i32> @__amda_fp8_sanitize_negzero_v4i32(<4 x i32> %{src_pfx}_{op}_{c})"
            );
            format!("%{ssa_tag}_{op}san_{c}")
        } else {
            format!("%{src_pfx}_{op}_{c}")
        };
        let off = row_base * cfg.lds_stride_i64;
        let mut idx_sym = if off == 0 {
            "%st_b0_base".to_owned()
        } else {
            let _ = writeln!(out, "  %{ssa_tag}_{op}idx_{c} = add i32 %st_b0_base, {off}");
            format!("%{ssa_tag}_{op}idx_{c}")
        };
        if let Some(st_off) = stage_off {
            let _ = writeln!(out, "  %{ssa_tag}_{op}sidx_{c} = add i32 {idx_sym}, {st_off}");
            idx_sym = format!("%{ssa_tag}_{op}sidx_{c}");
        }
        let _ = write!(
            out,
            "  %{ssa_tag}_{op}v64_{c} = bitcast <4 x i32> {val_sym} to <2 x i64>\n\
             \x20 %{ssa_tag}_{op}sp_{c} = getelementptr inbounds i64, ptr addrspace(3) @{kname}.{lds_sym}, i32 {idx_sym}\n\
             \x20 store <2 x i64> %{ssa_tag}_{op}v64_{c}, ptr addrspace(3) %{ssa_tag}_{op}sp_{c}, align 16\n"
        );
        if needs_guard {
            let _ = write!(
                out,
                "  br label %{ssa_tag}_{op}sk_{c}\n\
                 {ssa_tag}_{op}sk_{c}:\n"
            );
        }
    };
    for c in a_range {
        emit_chunk(out, "a", c, "lds_a", cfg.bm, stage_a_off);
    }
    if has_both {
        out.push_str("  call void @llvm.amdgcn.sched.barrier(i32 0)\n");
    }
    for c in b_range {
        emit_chunk(out, "b", c, "lds_b", cfg.bn, stage_b_off);
    }
}

fn emit_lds_stores_const(
    out: &mut String,
    cfg: &M8KernelCfg<'_>,
    src_pfx: &str,
    ssa_tag: &str,
    a_range: std::ops::Range<u32>,
    b_range: std::ops::Range<u32>,
    sanitize: bool,
) {
    emit_lds_stores_const_stage(out, cfg, src_pfx, ssa_tag, a_range, b_range, sanitize, None, None);
}

#[allow(clippy::too_many_arguments)]
fn emit_slow_global_to_lds(
    cfg: &M8KernelCfg<'_>,
    out: &mut String,
    a_gt: &str,
    a_ga: u32,
    b_gt: &str,
    b_ga: u32,
    elems_per_16b: u32,
    elems_shift: u32,
    bk_shift: u32,
    kbase: &str,
) {
    let kname = cfg.name;
    let elem_ty = if cfg.is_fp8 { "i8" } else { "i16" };
    for (op, pre_lbl, n_chunks, gt, ga, base_ptr, lds_sym, m_lim, ld64, slice_off, tr_cond, contig_when_tr, tile_dim) in [
        ("a", "k_tail_body".to_owned(), cfg.a_chunks, a_gt, a_ga, "%A", "lds_a", "%m", "%lda64", "%a_off", "%ta_nz", "%row_base", cfg.bm),
        ("b", format!("sl_a_done_{kname}"), cfg.b_chunks, b_gt, b_ga, "%B", "lds_b", "%n", "%ldb64", "%b_off", "%tb_z", "%col_base", cfg.bn),
    ] {
        let _ = write!(
            out,
            "  br label %sl_{op}_c_{kname}\n\
             sl_{op}_c_{kname}:\n\
             \x20 %sc_{op} = phi i32 [ 0, %{pre_lbl} ], [ %sc_{op}_next, %sl_{op}_c_end_{kname} ]\n\
             \x20 %sc_{op}_done = icmp uge i32 %sc_{op}, {n_chunks}\n\
             \x20 br i1 %sc_{op}_done, label %sl_{op}_done_{kname}, label %sl_{op}_c_body_{kname}\n\
             sl_{op}_c_body_{kname}:\n\
             \x20 %slr_{op}_0 = mul i32 %sc_{op}, {}\n\
             \x20 %slr_{op} = add i32 %a_r0, %slr_{op}_0\n\
             \x20 %slr_ok_{op} = icmp ult i32 %slr_{op}, {tile_dim}\n\
             \x20 br i1 %slr_ok_{op}, label %sl_{op}_c_go_{kname}, label %sl_{op}_c_end_{kname}\n\
             sl_{op}_c_go_{kname}:\n\
             \x20 %sgr_{op} = add i32 {contig_when_tr}, %slr_{op}\n\
             \x20 %srok_{op} = icmp ult i32 %sgr_{op}, {m_lim}\n\
             \x20 %sgr64_{op} = zext i32 %sgr_{op} to i64\n\
             \x20 %srld_{op} = mul i64 %sgr64_{op}, {ld64}\n\
             \x20 %sv_{op}_rs = shl i32 %slr_{op}, {bk_shift}\n\
             \x20 %sv_{op}_cbase = shl i32 %st_c16_swz, {elems_shift}\n\
             \x20 %sv_{op}_ebase = add i32 %sv_{op}_rs, %sv_{op}_cbase\n\
             \x20 br label %sl_{op}_e_{kname}\n\
             sl_{op}_e_{kname}:\n\
             \x20 %se_{op} = phi i32 [ 0, %sl_{op}_c_go_{kname} ], [ %se_{op}_next, %sl_{op}_e_latch_{kname} ]\n\
             \x20 %se_{op}_done = icmp uge i32 %se_{op}, {elems_per_16b}\n\
             \x20 br i1 %se_{op}_done, label %sl_{op}_c_end_{kname}, label %sl_{op}_e_body_{kname}\n\
             sl_{op}_e_body_{kname}:\n\
             \x20 %skl_{op} = add i32 %kq_vec, %se_{op}\n\
             \x20 %skg_{op} = add i32 {kbase}, %skl_{op}\n\
             \x20 %skok_{op} = icmp ult i32 %skg_{op}, %k0_limit\n\
             \x20 %sok_{op} = and i1 %srok_{op}, %skok_{op}\n\
             \x20 %sk64_{op} = zext i32 %skg_{op} to i64\n\
             \x20 %sic_{op} = add i64 %srld_{op}, %sk64_{op}\n\
             \x20 %sks_{op} = mul i64 %sk64_{op}, {ld64}\n\
             \x20 %sis_{op} = add i64 %sks_{op}, %sgr64_{op}\n\
             \x20 %si0_{op} = select i1 {tr_cond}, i64 %sic_{op}, i64 %sis_{op}\n\
             \x20 %si1_{op} = add i64 %si0_{op}, {slice_off}\n\
             \x20 %si_{op} = select i1 %sok_{op}, i64 %si1_{op}, i64 {slice_off}\n\
             \x20 %sp_{op} = getelementptr inbounds {gt}, ptr addrspace(1) {base_ptr}, i64 %si_{op}\n\
             \x20 %sld_{op} = load {gt}, ptr addrspace(1) %sp_{op}, align {ga}\n\
             \x20 %sb_{op} = bitcast {gt} %sld_{op} to {elem_ty}\n\
             \x20 %sval_{op} = select i1 %sok_{op}, {elem_ty} %sb_{op}, {elem_ty} 0\n",
            cfg.step_rows
        );
        let stored_reg = if cfg.sanitize_fnuz && cfg.is_fp8 {
            let _ = write!(
                out,
                "  %snz_{op} = icmp eq i8 %sval_{op}, -128\n\
                 \x20 %sval_s_{op} = select i1 %snz_{op}, i8 0, i8 %sval_{op}\n"
            );
            format!("%sval_s_{op}")
        } else {
            format!("%sval_{op}")
        };
        let _ = write!(
            out,
            "  %seidx_{op} = add i32 %sv_{op}_ebase, %se_{op}\n\
             \x20 %selt_p_{op} = getelementptr inbounds {elem_ty}, ptr addrspace(3) @{kname}.{lds_sym}, i32 %seidx_{op}\n\
             \x20 store {elem_ty} {stored_reg}, ptr addrspace(3) %selt_p_{op}, align {ga}\n\
             \x20 %se_{op}_next = add i32 %se_{op}, 1\n\
             \x20 br label %sl_{op}_e_latch_{kname}\n\
             sl_{op}_e_latch_{kname}:\n\
             \x20 br label %sl_{op}_e_{kname}, !llvm.loop !0\n\
             sl_{op}_c_end_{kname}:\n\
             \x20 %sc_{op}_next = add i32 %sc_{op}, 1\n\
             \x20 br label %sl_{op}_c_{kname}, !llvm.loop !0\n\
             sl_{op}_done_{kname}:\n"
        );
    }
}

#[derive(Clone, Copy)]
struct Cdna32Prefetch<'a> {
    gl_pfx: &'a str,
    ap_row_pfx: &'a str,
    bp_row_pfx: &'a str,
    a_gt: &'a str,
    b_gt: &'a str,
    kbase: &'a str,
}

/// Statically scheduled `32x32` MFMA loop body (`pair = 0..3`, i.e., `ks = 0..7` = `BK=64/128`):
/// - `pair == 0`: prefetch next LDS pair + ALL next-tile `A` chunks
/// - `pair == 1`: prefetch next LDS pair + ALL next-tile `B` chunks
/// - `pair == 2`: prefetch next LDS pair
///
/// Uses `sched.group.barrier(8, ...)` ordered BEFORE `sched.group.barrier(256, 1, 0)`.
fn emit_cdna_mfma_32x32_scheduled(
    out: &mut String,
    cfg: &M8KernelCfg<'_>,
    tag: &str,
    acc_in: &str,
    acc_out: &str,
    prefetch: Option<Cdna32Prefetch<'_>>,
    emit_prio: bool,
) {
    let kname = cfg.name;
    let mi_row_stride = 32 * M8_LDS_STRIDE_I64; // 512 i64 words
    let (intr, opty, needs_bitcast) = if cfg.is_fp8 {
        (
            format!(
                "llvm.amdgcn.mfma.f32.32x32x16.{}.{}",
                fp8_intr_fmt(cfg.a_elem),
                fp8_intr_fmt(cfg.b_elem)
            ),
            "i64",
            false,
        )
    } else {
        match cfg.mfma {
            MfmaKind::F16 => ("llvm.amdgcn.mfma.f32.32x32x8f16".to_owned(), "<4 x half>", true),
            MfmaKind::Bf16(Bf16OperandAbi::I16) => {
                ("llvm.amdgcn.mfma.f32.32x32x8bf16.1k".to_owned(), "<4 x i16>", true)
            }
            MfmaKind::Bf16(Bf16OperandAbi::Bfloat) => {
                ("llvm.amdgcn.mfma.f32.32x32x8bf16.1k".to_owned(), "<4 x bfloat>", true)
            }
        }
    };

    let emit_lds_read_pair = |out: &mut String, pair: u32| {
        let a_base = format!("%ar_p{pair}");
        let b_base = format!("%br_p{pair}");
        let ks0 = pair * 2;
        let ks1 = ks0 + 1;
        for mi in 0..cfg.m_subtiles {
            let word_off = mi * mi_row_stride;
            let _ = write!(
                out,
                "  %{tag}_ai_{pair}_{mi} = add i32 {a_base}, {word_off}\n\
                 \x20 %{tag}_ap_{pair}_{mi} = getelementptr inbounds i64, ptr addrspace(3) @{kname}.lds_a, i32 %{tag}_ai_{pair}_{mi}\n\
                 \x20 %{tag}_a128_{pair}_{mi} = load <2 x i64>, ptr addrspace(3) %{tag}_ap_{pair}_{mi}, align 16\n\
                 \x20 %{tag}_a64_{ks0}_{mi} = extractelement <2 x i64> %{tag}_a128_{pair}_{mi}, i32 0\n\
                 \x20 %{tag}_a64_{ks1}_{mi} = extractelement <2 x i64> %{tag}_a128_{pair}_{mi}, i32 1\n"
            );
            for ks in [ks0, ks1] {
                if needs_bitcast {
                    let _ = writeln!(out, "  %{tag}_af_{ks}_{mi} = bitcast i64 %{tag}_a64_{ks}_{mi} to {opty}");
                } else {
                    let _ = writeln!(out, "  %{tag}_af_{ks}_{mi} = add i64 %{tag}_a64_{ks}_{mi}, 0");
                }
            }
        }
        for ni in 0..cfg.n_subtiles {
            let word_off = ni * mi_row_stride;
            let _ = write!(
                out,
                "  %{tag}_bi_{pair}_{ni} = add i32 {b_base}, {word_off}\n\
                 \x20 %{tag}_bp_{pair}_{ni} = getelementptr inbounds i64, ptr addrspace(3) @{kname}.lds_b, i32 %{tag}_bi_{pair}_{ni}\n\
                 \x20 %{tag}_b128_{pair}_{ni} = load <2 x i64>, ptr addrspace(3) %{tag}_bp_{pair}_{ni}, align 16\n\
                 \x20 %{tag}_b64_{ks0}_{ni} = extractelement <2 x i64> %{tag}_b128_{pair}_{ni}, i32 0\n\
                 \x20 %{tag}_b64_{ks1}_{ni} = extractelement <2 x i64> %{tag}_b128_{pair}_{ni}, i32 1\n"
            );
            for ks in [ks0, ks1] {
                if needs_bitcast {
                    let _ = writeln!(out, "  %{tag}_bf_{ks}_{ni} = bitcast i64 %{tag}_b64_{ks}_{ni} to {opty}");
                } else {
                    let _ = writeln!(out, "  %{tag}_bf_{ks}_{ni} = add i64 %{tag}_b64_{ks}_{ni}, 0");
                }
            }
        }
    };

    let emit_subtile_mfmas = |out: &mut String, ks: u32, cur_pfx: &str, nxt_pfx: &str| {
        for mi in 0..cfg.m_subtiles {
            for ni in 0..cfg.n_subtiles {
                let slot = mi * cfg.n_subtiles + ni;
                let _ = writeln!(
                    out,
                    "  %{nxt_pfx}{slot} = call <16 x float> @{intr}({opty} %{tag}_af_{ks}_{mi}, {opty} %{tag}_bf_{ks}_{ni}, <16 x float> %{cur_pfx}{slot}, i32 0, i32 0, i32 0)"
                );
            }
        }
    };

    let ds_per_pair = cfg.m_subtiles + cfg.n_subtiles;
    let mfma_per_pair = cfg.acc_slots * 2;

    emit_lds_read_pair(out, 0);
    out.push_str("  call void @llvm.amdgcn.sched.barrier(i32 0)\n");
    if emit_prio {
        out.push_str("  call void @llvm.amdgcn.s.setprio(i16 1)\n");
    }

    for pair in 0..4u32 {
        let ks0 = pair * 2;
        let ks1 = ks0 + 1;
        let in_pfx = if pair == 0 {
            acc_in.to_owned()
        } else {
            format!("{tag}_s{}_", ks0 - 1)
        };
        let mid_pfx = format!("{tag}_s{ks0}_");
        let out_pfx = if pair == 3 {
            acc_out.to_owned()
        } else {
            format!("{tag}_s{ks1}_")
        };

        if pair < 3 {
            emit_lds_read_pair(out, pair + 1);
        }
        if let Some(pf) = prefetch {
            if pair == 0 {
                emit_fast_global_loads_rows(out, pf.gl_pfx, pf.ap_row_pfx, pf.bp_row_pfx, pf.a_gt, pf.b_gt, pf.kbase, true, 0..cfg.a_chunks, 0..0);
            } else if pair == 1 {
                emit_fast_global_loads_rows(out, pf.gl_pfx, pf.ap_row_pfx, pf.bp_row_pfx, pf.a_gt, pf.b_gt, pf.kbase, false, 0..0, 0..cfg.b_chunks);
            }
        }

        emit_subtile_mfmas(out, ks0, &in_pfx, &mid_pfx);
        emit_subtile_mfmas(out, ks1, &mid_pfx, &out_pfx);
        if pair < 3 {
            let base_m = mfma_per_pair / ds_per_pair;
            let extra_m = mfma_per_pair % ds_per_pair;
            for g in 0..ds_per_pair {
                let m_cnt = base_m + u32::from(g < extra_m);
                if m_cnt > 0 {
                    let _ = writeln!(
                        out,
                        "  call void @llvm.amdgcn.sched.group.barrier(i32 8, i32 {m_cnt}, i32 0)"
                    );
                }
                out.push_str("  call void @llvm.amdgcn.sched.group.barrier(i32 256, i32 1, i32 0)\n");
            }
        }
        out.push_str("  call void @llvm.amdgcn.sched.barrier(i32 0)\n");
    }
    if emit_prio {
        out.push_str("  call void @llvm.amdgcn.s.setprio(i16 0)\n");
        out.push_str("  call void @llvm.amdgcn.sched.barrier(i32 0)\n");
    }
}

/// Pass-1 Split-K output:
/// - `split_k <= 1`: zero-overhead direct epilogue to `C`
/// - `split_k > 1`: applies `4.0` FNUZ scale if needed, stores coalesced `<4 x float>`s to `ws_partials`
///   in `[slot][v][tid][e]` layout (`1024`-float stride per `v in 0..15`), and exits with 0 fences/atomics!
fn emit_splitk_store_partials(out: &mut String, cfg: &M8KernelCfg<'_>) {
    let partial_elems = 128 * 128; // 16384 floats
    let _ = write!(
        out,
        "  %sk_sp1 = icmp ule i32 %split_k, 1\n\
         \x20 br i1 %sk_sp1, label %sk_direct_epi, label %sk_store_partials\n\
         sk_direct_epi:\n\
         \x20 br label %epi_entry\n\
         sk_store_partials:\n\
         \x20 %sk_slot0 = mul i32 %bx_raw, %split_k\n\
         \x20 %sk_slot = add i32 %sk_slot0, %by_raw\n\
         \x20 %sk_slot64 = zext i32 %sk_slot to i64\n\
         \x20 %sk_pbase = mul i64 %sk_slot64, {partial_elems}\n\
         \x20 %sk_t4 = shl i32 %tid, 2\n\
         \x20 %sk_t4_64 = zext i32 %sk_t4 to i64\n\
         \x20 %sk_p_tid = add i64 %sk_pbase, %sk_t4_64\n"
    );
    for slot in 0..cfg.acc_slots {
        let src_acc = if cfg.sanitize_fnuz && cfg.is_fp8 {
            let _ = writeln!(
                out,
                "  %sk_f4_{slot} = fmul <16 x float> %at_{slot}, <float 4.0, float 4.0, float 4.0, float 4.0, \
                 float 4.0, float 4.0, float 4.0, float 4.0, float 4.0, float 4.0, float 4.0, float 4.0, \
                 float 4.0, float 4.0, float 4.0, float 4.0>"
            );
            format!("%sk_f4_{slot}")
        } else {
            format!("%at_{slot}")
        };
        for b in 0..4u32 {
            let v = slot * 4 + b;
            let b0 = b * 4;
            let v_off = v * 1024;
            let _ = write!(
                out,
                "  %sk_v4_{v} = shufflevector <16 x float> {src_acc}, <16 x float> poison, <4 x i32> <i32 {b0}, i32 {}, i32 {}, i32 {}>\n\
                 \x20 %sk_gi_{v} = add i64 %sk_p_tid, {v_off}\n\
                 \x20 %sk_ptr_{v} = getelementptr inbounds float, ptr addrspace(1) %ws_partials, i64 %sk_gi_{v}\n\
                 \x20 store <4 x float> %sk_v4_{v}, ptr addrspace(1) %sk_ptr_{v}, align 16\n",
                b0 + 1,
                b0 + 2,
                b0 + 3
            );
        }
    }
    out.push_str("  br label %sk_exit\n");
}

fn emit_epilogue_sub(
    out: &mut String,
    cfg: &M8KernelCfg<'_>,
    bm: u32,
    is_lt: bool,
    exit_lbl: &str,
    incoming: &[(&str, &str)],
    sub_dim: u32,
) {
    let kname = cfg.name;
    let is_16 = sub_dim == 16;
    let acc_ty = if is_16 { "<4 x float>" } else { "<16 x float>" };
    let floats_per_slot = if is_16 { 4u32 } else { 16u32 };
    let t_shift = if is_16 { 2u32 } else { 4u32 };
    let sub_shift = if is_16 { 4u32 } else { 5u32 };
    let col_lane = if is_16 { "%l16" } else { "%l32" };

    out.push_str("epi_entry:\n");
    for slot in 0..cfg.acc_slots {
        if incoming.len() == 1 {
            let src = incoming[0].1;
            let _ = writeln!(out, "  %f_res_{slot} = bitcast {acc_ty} {src}{slot} to {acc_ty}");
        } else {
            let parts: Vec<String> = incoming
                .iter()
                .map(|&(lbl, pfx)| {
                    if pfx == "0" {
                        format!("[ zeroinitializer, {lbl} ]")
                    } else {
                        format!("[ {pfx}{slot}, {lbl} ]")
                    }
                })
                .collect();
            let _ = writeln!(out, "  %f_res_{slot} = phi {acc_ty} {}", parts.join(", "));
        }
    }
    let _ = write!(
        out,
        "  %row_w = add i32 %row_base, %wm\n\
         \x20 %col_w = add i32 %col_base, %wn\n\
         \x20 %epi_m_lim = add i32 %row_base, {bm}\n\
         \x20 %em_ok = icmp ule i32 %epi_m_lim, %m\n\
         \x20 %ec_ok = and i1 %em_ok, %c_vec_ok\n\
         \x20 %no_slow = xor i1 %epi_slow_cfg, true\n\
         \x20 %use_fast_epi = and i1 %ec_ok, %no_slow\n\
         \x20 br i1 %use_fast_epi, label %epi_fast_{kname}, label %epi_slow_{kname}\n\
         epi_fast_{kname}:\n\
         \x20 %ef_av0 = insertelement <4 x float> poison, float %alpha, i32 0\n\
         \x20 %ef_avec = shufflevector <4 x float> %ef_av0, <4 x float> poison, <4 x i32> zeroinitializer\n\
         \x20 br i1 %of32, label %ef_f32_{kname}, label %ef_chk16_{kname}\n\
         ef_chk16_{kname}:\n\
         \x20 br i1 %obf16, label %ef_bf16_{kname}, label %ef_f16_{kname}\n"
    );
    emit_fast_epi_branches_sub(out, kname, exit_lbl, cfg.m_subtiles, cfg.n_subtiles, false, sub_dim);

    let slots = cfg.acc_slots;
    out.push_str(&format!("epi_slow_{kname}:\n"));
    out.push_str(BARRIER_WG);
    let _ = write!(
        out,
        "  %es_tbase = shl i32 %tid, {t_shift}\n\
         \x20 br label %es_sl_hdr_{kname}\n\
         es_sl_hdr_{kname}:\n\
         \x20 %es_sl = phi i32 [ 0, %epi_slow_{kname} ], [ %es_sl_next, %es_sl_latch_{kname} ]\n\
         \x20 %es_sl_done = icmp uge i32 %es_sl, {slots}\n\
         \x20 br i1 %es_sl_done, label %{exit_lbl}, label %es_sl_body_{kname}\n\
         es_sl_body_{kname}:\n\
         \x20 switch i32 %es_sl, label %es_st_0_{kname} ["
    );
    for sl in 0..slots {
        let _ = write!(out, " i32 {sl}, label %es_st_{sl}_{kname}");
    }
    out.push_str(" ]\n");
    for sl in 0..slots {
        let _ = writeln!(out, "es_st_{sl}_{kname}:");
        if is_16 {
            let _ = write!(
                out,
                "  %es_st_{sl}_p = getelementptr inbounds float, ptr addrspace(3) @{kname}.lds_a, i32 %es_tbase\n\
                 \x20 store <4 x float> %f_res_{sl}, ptr addrspace(3) %es_st_{sl}_p, align 16\n"
            );
        } else {
            for b in 0..4u32 {
                let b0 = b * 4;
                let idx_sym = if b == 0 {
                    "%es_tbase".to_owned()
                } else {
                    let _ = writeln!(out, "  %es_st_{sl}_{b}_off = add i32 %es_tbase, {b0}");
                    format!("%es_st_{sl}_{b}_off")
                };
                let _ = write!(
                    out,
                    "  %es_v4_{sl}_{b} = shufflevector <16 x float> %f_res_{sl}, <16 x float> poison, \
                     <4 x i32> <i32 {b0}, i32 {}, i32 {}, i32 {}>\n\
                     \x20 %es_st_{sl}_{b}_p = getelementptr inbounds float, ptr addrspace(3) @{kname}.lds_a, i32 {idx_sym}\n\
                     \x20 store <4 x float> %es_v4_{sl}_{b}, ptr addrspace(3) %es_st_{sl}_{b}_p, align 16\n",
                    b0 + 1,
                    b0 + 2,
                    b0 + 3
                );
            }
        }
        let _ = writeln!(out, "  br label %es_j_pre_{kname}");
    }
    let mi_ni_calc = if cfg.m_subtiles == 1 {
        "  %es_mi32 = add i32 0, 0\n  %es_ni = add i32 %es_sl, 0\n".to_owned()
    } else {
        format!(
            "  %es_mi = udiv i32 %es_sl, {}\n\
             \x20 %es_ni = urem i32 %es_sl, {}\n\
             \x20 %es_mi32 = shl i32 %es_mi, {sub_shift}\n",
            cfg.n_subtiles, cfg.n_subtiles
        )
    };
    let _ = write!(
        out,
        "es_j_pre_{kname}:\n\
         {mi_ni_calc}\
         \x20 %es_ni32 = shl i32 %es_ni, {sub_shift}\n\
         \x20 %es_r0 = add i32 %row_w, %es_mi32\n\
         \x20 %es_r_lg = add i32 %es_r0, %lg4\n\
         \x20 %es_c0 = add i32 %col_w, %es_ni32\n\
         \x20 %es_c = add i32 %es_c0, {col_lane}\n\
         \x20 %es_cok = icmp ult i32 %es_c, %n\n\
         \x20 br label %es_j_hdr_{kname}\n\
         es_j_hdr_{kname}:\n\
         \x20 %es_j = phi i32 [ 0, %es_j_pre_{kname} ], [ %es_j_next, %es_j_latch_{kname} ]\n\
         \x20 %es_j_done = icmp uge i32 %es_j, {floats_per_slot}\n\
         \x20 br i1 %es_j_done, label %es_sl_latch_{kname}, label %es_j_body_{kname}\n\
         es_j_body_{kname}:\n\
         \x20 %es_b = lshr i32 %es_j, 2\n\
         \x20 %es_e = and i32 %es_j, 3\n\
         \x20 %es_b8 = shl i32 %es_b, 3\n\
         \x20 %es_r_b = add i32 %es_r_lg, %es_b8\n\
         \x20 %es_r = add i32 %es_r_b, %es_e\n\
         \x20 %es_rok = icmp ult i32 %es_r, %m\n\
         \x20 %es_ok = and i1 %es_rok, %es_cok\n\
         \x20 br i1 %es_ok, label %es_store_{kname}, label %es_j_latch_{kname}\n\
         es_store_{kname}:\n\
         \x20 %es_ld_idx = add i32 %es_tbase, %es_j\n\
         \x20 %es_ld_p = getelementptr inbounds float, ptr addrspace(3) @{kname}.lds_a, i32 %es_ld_idx\n\
         \x20 %es_raw = load float, ptr addrspace(3) %es_ld_p, align 4\n"
    );
    emit_scalar_epilogue_store(out, kname, "%es_raw", "%es_r", "%es_c", "es", is_lt, "es_j_latch");
    let _ = write!(
        out,
        "es_j_latch_{kname}:\n\
         \x20 %es_j_next = add i32 %es_j, 1\n\
         \x20 br label %es_j_hdr_{kname}\n\
         es_sl_latch_{kname}:\n\
         \x20 %es_sl_next = add i32 %es_sl, 1\n\
         \x20 br label %es_sl_hdr_{kname}\n"
    );
}

/// Emits fast `<4 x float>` / `<4 x half>` / `<4 x i16>` epilogue branches with packed RNE BF16 conversion.
fn emit_fast_epi_branches_sub(
    out: &mut String,
    kname: &str,
    exit_lbl: &str,
    m_subtiles: u32,
    n_subtiles: u32,
    from_v4: bool,
    sub_dim: u32,
) {
    let is_16 = sub_dim == 16;
    let b_count = if is_16 { 1u32 } else { 4u32 };
    let col_lane = if is_16 { "%l16" } else { "%l32" };
    for (lbl, kind) in [("ef_f32", "f32"), ("ef_bf16", "bf16"), ("ef_f16", "f16")] {
        let _ = writeln!(out, "{lbl}_{kname}:");
        for ni in 0..n_subtiles {
            let cn = ni * sub_dim;
            let _ = write!(
                out,
                "  %ef_{kind}_ca_{ni} = add i32 %col_w, {cn}\n\
                 \x20 %ef_{kind}_c_{ni} = add i32 %ef_{kind}_ca_{ni}, {col_lane}\n\
                 \x20 %ef_{kind}_cok_{ni} = icmp ult i32 %ef_{kind}_c_{ni}, %n\n\
                 \x20 br i1 %ef_{kind}_cok_{ni}, label %ef_{kind}_do_{ni}_{kname}, label %ef_{kind}_sk_{ni}_{kname}\n\
                 ef_{kind}_do_{ni}_{kname}:\n\
                 \x20 %ef_{kind}_c64_{ni} = zext i32 %ef_{kind}_c_{ni} to i64\n\
                 \x20 %ef_{kind}_cl0_{ni} = mul i64 %ef_{kind}_c64_{ni}, %ldc64\n\
                 \x20 %ef_{kind}_cl_{ni} = add i64 %ef_{kind}_cl0_{ni}, %c_off\n"
            );
            for mi in 0..m_subtiles {
                let slot = mi * n_subtiles + ni;
                for b in 0..b_count {
                    let v = slot * b_count + b;
                    let rm = mi * sub_dim + b * 8;
                    let b0 = b * 4;
                    if from_v4 {
                        let _ = writeln!(
                            out,
                            "  %ef_{kind}_v_{v} = fmul <4 x float> %r_v4_{v}, %ef_avec"
                        );
                    } else if is_16 {
                        let _ = writeln!(
                            out,
                            "  %ef_{kind}_v_{v} = fmul <4 x float> %f_res_{slot}, %ef_avec"
                        );
                    } else {
                        let _ = write!(
                            out,
                            "  %ef_{kind}_ex_{v} = shufflevector <16 x float> %f_res_{slot}, <16 x float> poison, \
                             <4 x i32> <i32 {b0}, i32 {}, i32 {}, i32 {}>\n\
                             \x20 %ef_{kind}_v_{v} = fmul <4 x float> %ef_{kind}_ex_{v}, %ef_avec\n",
                            b0 + 1,
                            b0 + 2,
                            b0 + 3
                        );
                    }
                    let _ = write!(
                        out,
                        "  %ef_{kind}_r_{v}a = add i32 %row_w, {rm}\n\
                         \x20 %ef_{kind}_r_{v} = add i32 %ef_{kind}_r_{v}a, %lg4\n\
                         \x20 %ef_{kind}_r64_{v} = zext i32 %ef_{kind}_r_{v} to i64\n\
                         \x20 %ef_{kind}_ci_{v} = add i64 %ef_{kind}_cl_{ni}, %ef_{kind}_r64_{v}\n"
                    );
                    match kind {
                        "f32" => {
                            let _ = write!(
                                out,
                                "  %ef_{kind}_p_{v} = getelementptr inbounds float, ptr addrspace(1) %C, i64 %ef_{kind}_ci_{v}\n\
                                 \x20 store <4 x float> %ef_{kind}_v_{v}, ptr addrspace(1) %ef_{kind}_p_{v}, align 16\n"
                            );
                        }
                        "f16" => {
                            let _ = write!(
                                out,
                                "  %ef_h4_{v} = fptrunc <4 x float> %ef_{kind}_v_{v} to <4 x half>\n\
                                 \x20 %ef_p_{v} = getelementptr inbounds half, ptr addrspace(1) %C, i64 %ef_f16_ci_{v}\n\
                                 \x20 store <4 x half> %ef_h4_{v}, ptr addrspace(1) %ef_p_{v}, align 8\n"
                            );
                        }
                        "bf16" => {
                            let _ = write!(
                                out,
                                "  %ef_bf_i_{v} = bitcast <4 x float> %ef_{kind}_v_{v} to <4 x i32>\n\
                                 \x20 %ef_bf_la_{v} = lshr <4 x i32> %ef_bf_i_{v}, <i32 16, i32 16, i32 16, i32 16>\n\
                                 \x20 %ef_bf_lsb_{v} = and <4 x i32> %ef_bf_la_{v}, <i32 1, i32 1, i32 1, i32 1>\n\
                                 \x20 %ef_bf_ra_{v} = add <4 x i32> %ef_bf_i_{v}, <i32 32767, i32 32767, i32 32767, i32 32767>\n\
                                 \x20 %ef_bf_r_{v} = add <4 x i32> %ef_bf_ra_{v}, %ef_bf_lsb_{v}\n\
                                 \x20 %ef_bf_nan_{v} = fcmp uno <4 x float> %ef_{kind}_v_{v}, zeroinitializer\n\
                                 \x20 %ef_bf_q_{v} = select <4 x i1> %ef_bf_nan_{v}, <4 x i32> <i32 2143289344, i32 2143289344, i32 2143289344, i32 2143289344>, <4 x i32> %ef_bf_r_{v}\n\
                                 \x20 %ef_bf_s_{v} = lshr <4 x i32> %ef_bf_q_{v}, <i32 16, i32 16, i32 16, i32 16>\n\
                                 \x20 %ef_bf4_{v} = trunc <4 x i32> %ef_bf_s_{v} to <4 x i16>\n\
                                 \x20 %ef_bfp_{v} = getelementptr inbounds i16, ptr addrspace(1) %C, i64 %ef_bf16_ci_{v}\n\
                                 \x20 store <4 x i16> %ef_bf4_{v}, ptr addrspace(1) %ef_bfp_{v}, align 8\n"
                            );
                        }
                        _ => unreachable!(),
                    }
                }
            }
            let _ = write!(
                out,
                "  br label %ef_{kind}_sk_{ni}_{kname}\n\
                 ef_{kind}_sk_{ni}_{kname}:\n"
            );
        }
        let _ = writeln!(out, "  br label %{exit_lbl}");
    }
}

fn emit_fast_epi_branches(
    out: &mut String,
    kname: &str,
    exit_lbl: &str,
    m_subtiles: u32,
    n_subtiles: u32,
    from_v4: bool,
) {
    emit_fast_epi_branches_sub(out, kname, exit_lbl, m_subtiles, n_subtiles, from_v4, 32);
}

#[allow(clippy::too_many_arguments)]
fn emit_scalar_epilogue_store(
    out: &mut String,
    kname: &str,
    raw_val: &str,
    row_ssa: &str,
    col_ssa: &str,
    pfx: &str,
    is_lt: bool,
    latch_lbl: &str,
) {
    let _ = write!(
        out,
        "  %{pfx}_v0 = fmul float {raw_val}, %alpha\n\
         \x20 %{pfx}_r64 = zext i32 {row_ssa} to i64\n\
         \x20 %{pfx}_c64 = zext i32 {col_ssa} to i64\n\
         \x20 %{pfx}_cl = mul i64 %{pfx}_c64, %ldc64\n\
         \x20 %{pfx}_ci0 = add i64 %{pfx}_cl, %{pfx}_r64\n\
         \x20 %{pfx}_ci = add i64 %{pfx}_ci0, %c_off\n\
         \x20 br i1 %beta_nz, label %{pfx}_bl_{kname}, label %{pfx}_ba_{kname}\n\
         {pfx}_bl_{kname}:\n\
         \x20 br i1 %of32, label %{pfx}_blf_{kname}, label %{pfx}_bl16_{kname}\n\
         {pfx}_blf_{kname}:\n\
         \x20 %{pfx}_pbf = getelementptr inbounds float, ptr addrspace(1) %C, i64 %{pfx}_ci\n\
         \x20 %{pfx}_obf = load float, ptr addrspace(1) %{pfx}_pbf, align 4\n\
         \x20 br label %{pfx}_bm_{kname}\n\
         {pfx}_bl16_{kname}:\n\
         \x20 %{pfx}_pb16 = getelementptr inbounds i16, ptr addrspace(1) %C, i64 %{pfx}_ci\n\
         \x20 %{pfx}_ob16 = load i16, ptr addrspace(1) %{pfx}_pb16, align 2\n\
         \x20 %{pfx}_obh = bitcast i16 %{pfx}_ob16 to half\n\
         \x20 %{pfx}_obhf = fpext half %{pfx}_obh to float\n\
         \x20 %{pfx}_obbf = call float @__amda_bf16_to_f32(i16 %{pfx}_ob16)\n\
         \x20 %{pfx}_ob16f = select i1 %obf16, float %{pfx}_obbf, float %{pfx}_obhf\n\
         \x20 br label %{pfx}_bm_{kname}\n\
         {pfx}_bm_{kname}:\n\
         \x20 %{pfx}_oldc = phi float [ %{pfx}_obf, %{pfx}_blf_{kname} ], [ %{pfx}_ob16f, %{pfx}_bl16_{kname} ]\n\
         \x20 %{pfx}_vb = call float @llvm.fma.f32(float %beta, float %{pfx}_oldc, float %{pfx}_v0)\n\
         \x20 br label %{pfx}_ba_{kname}\n\
         {pfx}_ba_{kname}:\n\
         \x20 %{pfx}_v1 = phi float [ %{pfx}_v0, %{pfx}_store_{kname} ], [ %{pfx}_vb, %{pfx}_bm_{kname} ]\n"
    );
    if is_lt {
        let _ = write!(
            out,
            "  br i1 %has_bias, label %{pfx}_bi_{kname}, label %{pfx}_ac_{kname}\n\
             {pfx}_bi_{kname}:\n\
             \x20 %{pfx}_bix = select i1 %bi_col, i32 {col_ssa}, i32 {row_ssa}\n\
             \x20 %{pfx}_bix64 = zext i32 %{pfx}_bix to i64\n\
             \x20 br i1 %bi_16, label %{pfx}_bi16_{kname}, label %{pfx}_bif_{kname}\n\
             {pfx}_bi16_{kname}:\n\
             \x20 %{pfx}_bp16 = getelementptr inbounds i16, ptr addrspace(1) %bias_ptr, i64 %{pfx}_bix64\n\
             \x20 %{pfx}_bv16 = load i16, ptr addrspace(1) %{pfx}_bp16, align 2\n\
             \x20 %{pfx}_bvh = bitcast i16 %{pfx}_bv16 to half\n\
             \x20 %{pfx}_bvhf = fpext half %{pfx}_bvh to float\n\
             \x20 %{pfx}_bvbf = call float @__amda_bf16_to_f32(i16 %{pfx}_bv16)\n\
             \x20 %{pfx}_bv16f = select i1 %bi_bf16, float %{pfx}_bvbf, float %{pfx}_bvhf\n\
             \x20 br label %{pfx}_bim_{kname}\n\
             {pfx}_bif_{kname}:\n\
             \x20 %{pfx}_bpf = getelementptr inbounds float, ptr addrspace(1) %bias_ptr, i64 %{pfx}_bix64\n\
             \x20 %{pfx}_bvf = load float, ptr addrspace(1) %{pfx}_bpf, align 4\n\
             \x20 br label %{pfx}_bim_{kname}\n\
             {pfx}_bim_{kname}:\n\
             \x20 %{pfx}_bval = phi float [ %{pfx}_bv16f, %{pfx}_bi16_{kname} ], [ %{pfx}_bvf, %{pfx}_bif_{kname} ]\n\
             \x20 %{pfx}_vbi = fadd float %{pfx}_v1, %{pfx}_bval\n\
             \x20 br label %{pfx}_ac_{kname}\n\
             {pfx}_ac_{kname}:\n\
             \x20 %{pfx}_v2 = phi float [ %{pfx}_v1, %{pfx}_ba_{kname} ], [ %{pfx}_vbi, %{pfx}_bim_{kname} ]\n\
             \x20 %{pfx}_vr = call float @llvm.maxnum.f32(float %{pfx}_v2, float 0.0)\n\
             \x20 %{pfx}_v3 = select i1 %is_relu, float %{pfx}_vr, float %{pfx}_v2\n\
             \x20 br i1 %is_gelu, label %{pfx}_ge_{kname}, label %{pfx}_wr_{kname}\n\
             {pfx}_ge_{kname}:\n\
             \x20 %{pfx}_vg = call float @__amda_gelu_tanh(float %{pfx}_v3)\n\
             \x20 br label %{pfx}_wr_{kname}\n\
             {pfx}_wr_{kname}:\n\
             \x20 %{pfx}_vf = phi float [ %{pfx}_v3, %{pfx}_ac_{kname} ], [ %{pfx}_vg, %{pfx}_ge_{kname} ]\n"
        );
    } else {
        out.push_str(&format!("  %{pfx}_vf = fadd float %{pfx}_v1, 0.0\n"));
    }
    let _ = write!(
        out,
        "  br i1 %of32, label %{pfx}_sf_{kname}, label %{pfx}_s16_{kname}\n\
         {pfx}_sf_{kname}:\n\
         \x20 %{pfx}_pf = getelementptr inbounds float, ptr addrspace(1) %C, i64 %{pfx}_ci\n\
         \x20 store float %{pfx}_vf, ptr addrspace(1) %{pfx}_pf, align 4\n\
         \x20 br label %{latch_lbl}_{kname}\n\
         {pfx}_s16_{kname}:\n\
         \x20 %{pfx}_p16 = getelementptr inbounds i16, ptr addrspace(1) %C, i64 %{pfx}_ci\n\
         \x20 %{pfx}_hh = fptrunc float %{pfx}_vf to half\n\
         \x20 %{pfx}_hhi = bitcast half %{pfx}_hh to i16\n\
         \x20 %{pfx}_hbi = call i16 @__amda_f32_to_bf16(float %{pfx}_vf)\n\
         \x20 %{pfx}_o16 = select i1 %obf16, i16 %{pfx}_hbi, i16 %{pfx}_hhi\n\
         \x20 store i16 %{pfx}_o16, ptr addrspace(1) %{pfx}_p16, align 2\n\
         \x20 br label %{latch_lbl}_{kname}\n"
    );
}

/// Pass-2 Split-K reduction kernel (`0 B` LDS, `#0`):
/// Grid: `(tiles_m * tiles_n, 1, batch)`. Each WG of 256 threads sums coalesced `ws_partials`
/// `[bx_raw * split_k + s][v * 1024 + tid * 4]` for `s in 0..split_k` (`v in 0..15`) and stores
/// the resulting `128x128` tile to `C` (fast aligned `<4 x T>` stores or zero-LDS slow epilogue).
fn emit_splitk_reduce_kernel(out: &mut String, name: &str, is_lt: bool) {
    if is_lt {
        let _ = writeln!(
            out,
            "define amdgpu_kernel void @{name}(ptr addrspace(1) %ws_partials, ptr addrspace(1) %C, \
             ptr addrspace(1) %bias_ptr, ptr addrspace(1) %a_scale_ptr, ptr addrspace(1) %b_scale_ptr, \
             i64 %sc, i32 %m, i32 %n, i32 %ldc, i32 %split_k, float %alpha_in, float %beta, \
             i32 %out_kind, i32 %flags) #0 {{"
        );
    } else {
        let _ = writeln!(
            out,
            "define amdgpu_kernel void @{name}(ptr addrspace(1) %ws_partials, ptr addrspace(1) %C, \
             i32 %m, i32 %n, i32 %ldc, i32 %split_k, i64 %sc, float %alpha_in, float %beta, \
             i32 %out_f32, i32 %out_is_bf16) #0 {{"
        );
    }

    let _ = write!(
        out,
        "entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %bx_raw = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %bz = call i32 @llvm.amdgcn.workgroup.id.z()\n\
         \x20 %m_z = icmp eq i32 %m, 0\n\
         \x20 %n_z = icmp eq i32 %n, 0\n\
         \x20 %mn_z = or i1 %m_z, %n_z\n\
         \x20 br i1 %mn_z, label %exit_early, label %init_mn\n\
         exit_early:\n  ret void\n\
         init_mn:\n\
         \x20 %bz64 = zext i32 %bz to i64\n\
         \x20 %c_off = mul i64 %bz64, %sc\n\
         \x20 %ldc64 = zext i32 %ldc to i64\n\
         \x20 %wave = lshr i32 %tid, 6\n\
         \x20 %lane = and i32 %tid, 63\n\
         \x20 %l32 = and i32 %lane, 31\n\
         \x20 %lg = lshr i32 %lane, 5\n\
         \x20 %lg4 = shl i32 %lg, 2\n\
         \x20 %wa = and i32 %wave, 1\n\
         \x20 %ws = lshr i32 %wave, 1\n\
         \x20 %wm = shl i32 %wa, 6\n\
         \x20 %wn = shl i32 %ws, 6\n\
         \x20 %tiles_m_0 = add i32 %m, 127\n\
         \x20 %tiles_m = lshr i32 %tiles_m_0, 7\n\
         \x20 %tiles_n_0 = add i32 %n, 127\n\
         \x20 %tiles_n = lshr i32 %tiles_n_0, 7\n\
         \x20 %n_tiles_all = mul i32 %tiles_m, %tiles_n\n\
         \x20 %tile_ok = icmp ult i32 %bx_raw, %n_tiles_all\n\
         \x20 br i1 %tile_ok, label %tile_setup, label %exit_early\n\
         tile_setup:\n"
    );
    emit_xcd_swizzle(out, "%bx_raw");
    emit_wgm8_tile_coords(out, 128, 128);
    if is_lt {
        emit_lt_scale_load(out, "tile_setup");
        out.push_str("  %alpha = fadd float %alpha0, 0.0\n");
    } else {
        out.push_str("  %alpha = fadd float %alpha_in, 0.0\n");
    }
    let _ = write!(
        out,
        "  %beta_nz = fcmp une float %beta, 0.0\n\
         \x20 %c_pi = ptrtoint ptr addrspace(1) %C to i64\n\
         \x20 %c_pm = and i64 %c_pi, 7\n\
         \x20 %c_ofm = and i64 %c_off, 3\n\
         \x20 %c_ldm = and i32 %ldc, 3\n\
         \x20 %c_pok = icmp eq i64 %c_pm, 0\n\
         \x20 %c_ofok = icmp eq i64 %c_ofm, 0\n\
         \x20 %c_ldok = icmp eq i32 %c_ldm, 0\n\
         \x20 %c_v0 = and i1 %c_pok, %c_ofok\n\
         \x20 %c_vec_ok = and i1 %c_v0, %c_ldok\n"
    );
    if is_lt {
        emit_epilogue_flags(out, true, false);
    } else {
        out.push_str(
            "  %of32 = icmp ne i32 %out_f32, 0\n\
             \x20 %obf16 = icmp ne i32 %out_is_bf16, 0\n\
             \x20 %has_bias = icmp eq i1 true, false\n\
             \x20 %bi_16 = icmp eq i1 true, false\n\
             \x20 %bi_bf16 = icmp eq i1 true, false\n\
             \x20 %bi_col = icmp eq i1 true, false\n\
             \x20 %is_relu = icmp eq i1 true, false\n\
             \x20 %is_gelu = icmp eq i1 true, false\n\
             \x20 %epi_slow_cfg = or i1 %beta_nz, false\n",
        );
    }

    let red_entry = if is_lt { "al_done" } else { "tile_setup" };
    let partial_elems = 128 * 128;
    let _ = write!(
        out,
        "  %sk_slot_base = mul i32 %bx_raw, %split_k\n\
         \x20 %tid4 = shl i32 %tid, 2\n\
         \x20 %tid4_64 = zext i32 %tid4 to i64\n\
         \x20 br label %red_hdr\n\
         red_hdr:\n\
         \x20 %s = phi i32 [ 0, %{red_entry} ], [ %s_next, %red_latch ]\n"
    );
    for v in 0..16u32 {
        let _ = writeln!(
            out,
            "  %r_acc_{v} = phi <4 x float> [ zeroinitializer, %{red_entry} ], [ %r_sum_{v}, %red_latch ]"
        );
    }
    out.push_str(
        "  %s_more = icmp ult i32 %s, %split_k\n\
         \x20 br i1 %s_more, label %red_body, label %red_done\n\
         red_body:\n\
         \x20 %pslot = add i32 %sk_slot_base, %s\n\
         \x20 %pslot64 = zext i32 %pslot to i64\n\
         \x20 %pbase = mul i64 %pslot64, ",
    );
    let _ = writeln!(out, "{partial_elems}");
    out.push_str("  %p_tid = add i64 %pbase, %tid4_64\n");
    for v in 0..16u32 {
        let v_off = v * 1024;
        let _ = write!(
            out,
            "  %gi_{v} = add i64 %p_tid, {v_off}\n\
             \x20 %gp_{v} = getelementptr inbounds float, ptr addrspace(1) %ws_partials, i64 %gi_{v}\n\
             \x20 %gv_{v} = load <4 x float>, ptr addrspace(1) %gp_{v}, align 16\n\
             \x20 %r_sum_{v} = fadd <4 x float> %r_acc_{v}, %gv_{v}\n"
        );
    }
    out.push_str(
        "  %s_next = add i32 %s, 1\n\
         \x20 br label %red_latch\n\
         red_latch:\n\
         \x20 br label %red_hdr\n\
         red_done:\n",
    );
    for v in 0..16u32 {
        let _ = writeln!(out, "  %r_v4_{v} = bitcast <4 x float> %r_acc_{v} to <4 x float>");
    }

    let _ = write!(
        out,
        "  %row_w = add i32 %row_base, %wm\n\
         \x20 %col_w = add i32 %col_base, %wn\n\
         \x20 %epi_m_lim = add i32 %row_base, 128\n\
         \x20 %epi_n_lim = add i32 %col_base, 128\n\
         \x20 %em_ok = icmp ule i32 %epi_m_lim, %m\n\
         \x20 %en_ok = icmp ule i32 %epi_n_lim, %n\n\
         \x20 %emn_ok = and i1 %em_ok, %en_ok\n\
         \x20 %ec_ok = and i1 %emn_ok, %c_vec_ok\n\
         \x20 %no_slow = xor i1 %epi_slow_cfg, true\n\
         \x20 %use_fast_epi = and i1 %ec_ok, %no_slow\n\
         \x20 br i1 %use_fast_epi, label %epi_fast_{name}, label %epi_slow_{name}\n\
         epi_fast_{name}:\n\
         \x20 %ef_av0 = insertelement <4 x float> poison, float %alpha, i32 0\n\
         \x20 %ef_avec = shufflevector <4 x float> %ef_av0, <4 x float> poison, <4 x i32> zeroinitializer\n\
         \x20 br i1 %of32, label %ef_f32_{name}, label %ef_chk16_{name}\n\
         ef_chk16_{name}:\n\
         \x20 br i1 %obf16, label %ef_bf16_{name}, label %ef_f16_{name}\n"
    );
    emit_fast_epi_branches(out, name, "epi_exit", 2, 2, true);

    // Zero-LDS boundary/slow epilogue: directly unrolls `v = 0..15`, `e = 0..3` with constant extractelement!
    out.push_str(&format!("epi_slow_{name}:\n  br label %rk_s_0\n"));
    for mi in 0..2u32 {
        for ni in 0..2u32 {
            let slot = mi * 2 + ni;
            let cn = ni * 32;
            for b in 0..4u32 {
                let v = slot * 4 + b;
                let rm = mi * 32 + b * 8;
                let next_lbl = if v == 15 {
                    "epi_exit".to_owned()
                } else {
                    format!("rk_s_{}", v + 1)
                };
                let _ = write!(
                    out,
                    "rk_s_{v}:\n\
                     \x20 %rs_r0_{v} = add i32 %row_w, {rm}\n\
                     \x20 %rs_rbase_{v} = add i32 %rs_r0_{v}, %lg4\n\
                     \x20 %rs_c0_{v} = add i32 %col_w, {cn}\n\
                     \x20 %rs_c_{v} = add i32 %rs_c0_{v}, %l32\n\
                     \x20 %rs_cok_{v} = icmp ult i32 %rs_c_{v}, %n\n\
                     \x20 br i1 %rs_cok_{v}, label %rk_c_{v}_e0, label %{next_lbl}\n"
                );
                for e in 0..4u32 {
                    let e_next = if e == 3 {
                        next_lbl.clone()
                    } else {
                        format!("rk_c_{v}_e{}", e + 1)
                    };
                    let tag = format!("rs_{v}_{e}");
                    let _ = write!(
                        out,
                        "rk_c_{v}_e{e}:\n\
                         \x20 %{tag}_r = add i32 %rs_rbase_{v}, {e}\n\
                         \x20 %{tag}_rok = icmp ult i32 %{tag}_r, %m\n\
                         \x20 br i1 %{tag}_rok, label %{tag}_store_{name}, label %{e_next}\n\
                         {tag}_store_{name}:\n\
                         \x20 %{tag}_raw = extractelement <4 x float> %r_v4_{v}, i32 {e}\n"
                    );
                    emit_scalar_epilogue_store(
                        out,
                        name,
                        &format!("%{tag}_raw"),
                        &format!("%{tag}_r"),
                        &format!("%rs_c_{v}"),
                        &tag,
                        is_lt,
                        &format!("rk_latch_{v}_{e}"),
                    );
                    let _ = writeln!(out, "rk_latch_{v}_{e}_{name}:\n  br label %{e_next}");
                }
            }
        }
    }

    out.push_str("epi_exit:\n  ret void\n}\n\n");
}

/// Flat Pass-2 Split-K reduction kernel (`0 B` LDS, `256` threads/WG):
/// Reduces `[split_k, n, m]` FP32 partials from `ws_partials` into coalesced `<4 x T>` stores to `C`.
fn emit_splitk_reduce_flat_kernel(out: &mut String, name: &str) {
    let _ = write!(
        out,
        "define amdgpu_kernel void @{name}(ptr addrspace(1) noalias readonly %ws_partials, \
         ptr addrspace(1) noalias writeonly %C, ptr addrspace(1) readonly %a_scale_ptr, \
         ptr addrspace(1) readonly %b_scale_ptr, i32 %m, i32 %n, i32 %ldc, i32 %split_k, \
         float %alpha_in, i32 %out_kind) #0 {{\n\
         entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %bx = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %m4 = lshr i32 %m, 2\n\
         \x20 %tot_q = mul i32 %m4, %n\n\
         \x20 %bx256 = shl i32 %bx, 8\n\
         \x20 %gid = add i32 %bx256, %tid\n\
         \x20 %in_bnd = icmp ult i32 %gid, %tot_q\n\
         \x20 %sk_ok = icmp ugt i32 %split_k, 0\n\
         \x20 %ok = and i1 %in_bnd, %sk_ok\n\
         \x20 br i1 %ok, label %work, label %exit\n\
         work:\n\
         \x20 %has_as = icmp ne ptr addrspace(1) %a_scale_ptr, null\n\
         \x20 br i1 %has_as, label %ld_as, label %chk_bs\n\
         ld_as:\n\
         \x20 %as_v = load volatile float, ptr addrspace(1) %a_scale_ptr, align 4\n\
         \x20 %a1 = fmul float %alpha_in, %as_v\n\
         \x20 br label %chk_bs\n\
         chk_bs:\n\
         \x20 %alpha_a = phi float [ %alpha_in, %work ], [ %a1, %ld_as ]\n\
         \x20 %has_bs = icmp ne ptr addrspace(1) %b_scale_ptr, null\n\
         \x20 br i1 %has_bs, label %ld_bs, label %sc_done\n\
         ld_bs:\n\
         \x20 %bs_v = load volatile float, ptr addrspace(1) %b_scale_ptr, align 4\n\
         \x20 %a2 = fmul float %alpha_a, %bs_v\n\
         \x20 br label %sc_done\n\
         sc_done:\n\
         \x20 %alpha = phi float [ %alpha_a, %chk_bs ], [ %a2, %ld_bs ]\n\
         \x20 %col = udiv i32 %gid, %m4\n\
         \x20 %row4 = urem i32 %gid, %m4\n\
         \x20 %row = shl i32 %row4, 2\n\
         \x20 %m64 = zext i32 %m to i64\n\
         \x20 %n64 = zext i32 %n to i64\n\
         \x20 %col64 = zext i32 %col to i64\n\
         \x20 %row64 = zext i32 %row to i64\n\
         \x20 %ldc64 = zext i32 %ldc to i64\n\
         \x20 %mn64 = mul i64 %m64, %n64\n\
         \x20 %cm64 = mul i64 %col64, %m64\n\
         \x20 %base_ws = add i64 %cm64, %row64\n\
         \x20 br label %loop\n\
         loop:\n\
         \x20 %s = phi i32 [ 0, %sc_done ], [ %sn, %loop ]\n\
         \x20 %acc = phi <4 x float> [ zeroinitializer, %sc_done ], [ %acc_n, %loop ]\n\
         \x20 %s64 = zext i32 %s to i64\n\
         \x20 %soff = mul i64 %s64, %mn64\n\
         \x20 %widx = add i64 %soff, %base_ws\n\
         \x20 %wp = getelementptr inbounds float, ptr addrspace(1) %ws_partials, i64 %widx\n\
         \x20 %v = load <4 x float>, ptr addrspace(1) %wp, align 16\n\
         \x20 %acc_n = fadd <4 x float> %acc, %v\n\
         \x20 %sn = add i32 %s, 1\n\
         \x20 %more = icmp ult i32 %sn, %split_k\n\
         \x20 br i1 %more, label %loop, label %store\n\
         store:\n\
         \x20 %av0 = insertelement <4 x float> poison, float %alpha, i32 0\n\
         \x20 %avec = shufflevector <4 x float> %av0, <4 x float> poison, <4 x i32> zeroinitializer\n\
         \x20 %scaled = fmul <4 x float> %acc_n, %avec\n\
         \x20 %cldc = mul i64 %col64, %ldc64\n\
         \x20 %cidx = add i64 %cldc, %row64\n\
         \x20 %is_f32 = icmp eq i32 %out_kind, 1\n\
         \x20 br i1 %is_f32, label %st_f32, label %chk16\n\
         st_f32:\n\
         \x20 %pf = getelementptr inbounds float, ptr addrspace(1) %C, i64 %cidx\n\
         \x20 store <4 x float> %scaled, ptr addrspace(1) %pf, align 8\n\
         \x20 br label %exit\n\
         chk16:\n\
         \x20 %is_bf16 = icmp eq i32 %out_kind, 2\n\
         \x20 br i1 %is_bf16, label %st_bf16, label %st_f16\n\
         st_f16:\n\
         \x20 %h4 = fptrunc <4 x float> %scaled to <4 x half>\n\
         \x20 %ph = getelementptr inbounds half, ptr addrspace(1) %C, i64 %cidx\n\
         \x20 store <4 x half> %h4, ptr addrspace(1) %ph, align 8\n\
         \x20 br label %exit\n\
         st_bf16:\n\
         \x20 %bi = bitcast <4 x float> %scaled to <4 x i32>\n\
         \x20 %la = lshr <4 x i32> %bi, <i32 16, i32 16, i32 16, i32 16>\n\
         \x20 %lsb = and <4 x i32> %la, <i32 1, i32 1, i32 1, i32 1>\n\
         \x20 %ra = add <4 x i32> %bi, <i32 32767, i32 32767, i32 32767, i32 32767>\n\
         \x20 %r = add <4 x i32> %ra, %lsb\n\
         \x20 %nan = fcmp uno <4 x float> %scaled, zeroinitializer\n\
         \x20 %q = select <4 x i1> %nan, <4 x i32> <i32 2143289344, i32 2143289344, i32 2143289344, i32 2143289344>, <4 x i32> %r\n\
         \x20 %s16 = lshr <4 x i32> %q, <i32 16, i32 16, i32 16, i32 16>\n\
         \x20 %b4 = trunc <4 x i32> %s16 to <4 x i16>\n\
         \x20 %pb = getelementptr inbounds i16, ptr addrspace(1) %C, i64 %cidx\n\
         \x20 store <4 x i16> %b4, ptr addrspace(1) %pb, align 8\n\
         \x20 br label %exit\n\
         exit:\n\
         \x20 ret void\n\
         }}\n\n"
    );
}

/// Emits branchless IEEE-754 packed FP16 (`0x6400_6400 | nibble` + `-1032.0`) unpack for 4 `Q4_0` bytes
/// (`q_sym: i32`), returning `(lo_i64_sym, hi_i64_sym)` containing 4 `half` weights each.
fn emit_q4_unpack_dword_packed(
    out: &mut String,
    tag: &str,
    d_h2: &str,
    q_sym: &str,
) -> (String, String) {
    // 0x6400_6400 = 1677747200 (<2 x half> +1024.0), 0xE408 = -1032.0, 0x000F_0000 = 983040.
    let _ = write!(
        out,
        "  %{tag}_l0a = and i32 {q_sym}, 15\n\
         \x20 %{tag}_l0s = shl i32 {q_sym}, 8\n\
         \x20 %{tag}_l0b = and i32 %{tag}_l0s, 983040\n\
         \x20 %{tag}_l0c = or i32 %{tag}_l0a, %{tag}_l0b\n\
         \x20 %{tag}_l0p = or i32 %{tag}_l0c, 1677747200\n\
         \x20 %{tag}_l0v = bitcast i32 %{tag}_l0p to <2 x half>\n\
         \x20 %{tag}_l0d = fadd <2 x half> %{tag}_l0v, <half 0xHE408, half 0xHE408>\n\
         \x20 %{tag}_l0w = fmul <2 x half> %{tag}_l0d, {d_h2}\n\
         \x20 %{tag}_l0i = bitcast <2 x half> %{tag}_l0w to i32\n\
         \x20 %{tag}_l1s0 = lshr i32 {q_sym}, 16\n\
         \x20 %{tag}_l1a = and i32 %{tag}_l1s0, 15\n\
         \x20 %{tag}_l1s1 = lshr i32 {q_sym}, 8\n\
         \x20 %{tag}_l1b = and i32 %{tag}_l1s1, 983040\n\
         \x20 %{tag}_l1c = or i32 %{tag}_l1a, %{tag}_l1b\n\
         \x20 %{tag}_l1p = or i32 %{tag}_l1c, 1677747200\n\
         \x20 %{tag}_l1v = bitcast i32 %{tag}_l1p to <2 x half>\n\
         \x20 %{tag}_l1d = fadd <2 x half> %{tag}_l1v, <half 0xHE408, half 0xHE408>\n\
         \x20 %{tag}_l1w = fmul <2 x half> %{tag}_l1d, {d_h2}\n\
         \x20 %{tag}_l1i = bitcast <2 x half> %{tag}_l1w to i32\n\
         \x20 %{tag}_lp0 = insertelement <2 x i32> poison, i32 %{tag}_l0i, i32 0\n\
         \x20 %{tag}_lp1 = insertelement <2 x i32> %{tag}_lp0, i32 %{tag}_l1i, i32 1\n\
         \x20 %{tag}_lo_i64 = bitcast <2 x i32> %{tag}_lp1 to i64\n\
         \x20 %{tag}_h0s0 = lshr i32 {q_sym}, 4\n\
         \x20 %{tag}_h0a = and i32 %{tag}_h0s0, 15\n\
         \x20 %{tag}_h0s1 = shl i32 {q_sym}, 4\n\
         \x20 %{tag}_h0b = and i32 %{tag}_h0s1, 983040\n\
         \x20 %{tag}_h0c = or i32 %{tag}_h0a, %{tag}_h0b\n\
         \x20 %{tag}_h0p = or i32 %{tag}_h0c, 1677747200\n\
         \x20 %{tag}_h0v = bitcast i32 %{tag}_h0p to <2 x half>\n\
         \x20 %{tag}_h0d = fadd <2 x half> %{tag}_h0v, <half 0xHE408, half 0xHE408>\n\
         \x20 %{tag}_h0w = fmul <2 x half> %{tag}_h0d, {d_h2}\n\
         \x20 %{tag}_h0i = bitcast <2 x half> %{tag}_h0w to i32\n\
         \x20 %{tag}_h1s0 = lshr i32 {q_sym}, 20\n\
         \x20 %{tag}_h1a = and i32 %{tag}_h1s0, 15\n\
         \x20 %{tag}_h1s1 = lshr i32 {q_sym}, 12\n\
         \x20 %{tag}_h1b = and i32 %{tag}_h1s1, 983040\n\
         \x20 %{tag}_h1c = or i32 %{tag}_h1a, %{tag}_h1b\n\
         \x20 %{tag}_h1p = or i32 %{tag}_h1c, 1677747200\n\
         \x20 %{tag}_h1v = bitcast i32 %{tag}_h1p to <2 x half>\n\
         \x20 %{tag}_h1d = fadd <2 x half> %{tag}_h1v, <half 0xHE408, half 0xHE408>\n\
         \x20 %{tag}_h1w = fmul <2 x half> %{tag}_h1d, {d_h2}\n\
         \x20 %{tag}_h1i = bitcast <2 x half> %{tag}_h1w to i32\n\
         \x20 %{tag}_hp0 = insertelement <2 x i32> poison, i32 %{tag}_h0i, i32 0\n\
         \x20 %{tag}_hp1 = insertelement <2 x i32> %{tag}_hp0, i32 %{tag}_h1i, i32 1\n\
         \x20 %{tag}_hi_i64 = bitcast <2 x i32> %{tag}_hp1 to i64\n"
    );
    (format!("%{tag}_lo_i64"), format!("%{tag}_hi_i64"))
}

/// Emits scheduled `v_mfma_f32_32x32x8f16` loop body for `Q4_0` kernels (`m_subs x n_subs`).
#[allow(clippy::too_many_arguments)]
fn emit_q4_mfma_scheduled(
    out: &mut String,
    kname: &str,
    tag: &str,
    m_subs: u32,
    n_subs: u32,
    lds_word_off: &str,
    acc_in: &[String],
    acc_out_pfx: &str,
) {
    let mi_row_stride = 32 * M8_LDS_STRIDE_I64; // 512 i64 words
    let ds_per_pair = m_subs + n_subs;
    let mfma_per_pair = m_subs * n_subs * 2;

    let emit_lds_pair = |out: &mut String, pair: u32| {
        let a_base = format!("%ar_p{pair}");
        let b_base = format!("%br_p{pair}");
        let ks0 = pair * 2;
        let ks1 = ks0 + 1;
        for mi in 0..m_subs {
            let word_off = mi * mi_row_stride;
            let _ = write!(
                out,
                "  %{tag}_ai0_{pair}_{mi} = add i32 {lds_word_off}, {a_base}\n\
                 \x20 %{tag}_ai_{pair}_{mi} = add i32 %{tag}_ai0_{pair}_{mi}, {word_off}\n\
                 \x20 %{tag}_ap_{pair}_{mi} = getelementptr inbounds i64, ptr addrspace(3) @{kname}.lds_a, i32 %{tag}_ai_{pair}_{mi}\n\
                 \x20 %{tag}_a128_{pair}_{mi} = load <2 x i64>, ptr addrspace(3) %{tag}_ap_{pair}_{mi}, align 16\n\
                 \x20 %{tag}_a64_{ks0}_{mi} = extractelement <2 x i64> %{tag}_a128_{pair}_{mi}, i32 0\n\
                 \x20 %{tag}_a64_{ks1}_{mi} = extractelement <2 x i64> %{tag}_a128_{pair}_{mi}, i32 1\n\
                 \x20 %{tag}_af_{ks0}_{mi} = bitcast i64 %{tag}_a64_{ks0}_{mi} to <4 x half>\n\
                 \x20 %{tag}_af_{ks1}_{mi} = bitcast i64 %{tag}_a64_{ks1}_{mi} to <4 x half>\n"
            );
        }
        for ni in 0..n_subs {
            let word_off = ni * mi_row_stride;
            let _ = write!(
                out,
                "  %{tag}_bi0_{pair}_{ni} = add i32 {lds_word_off}, {b_base}\n\
                 \x20 %{tag}_bi_{pair}_{ni} = add i32 %{tag}_bi0_{pair}_{ni}, {word_off}\n\
                 \x20 %{tag}_bp_{pair}_{ni} = getelementptr inbounds i64, ptr addrspace(3) @{kname}.lds_b, i32 %{tag}_bi_{pair}_{ni}\n\
                 \x20 %{tag}_b128_{pair}_{ni} = load <2 x i64>, ptr addrspace(3) %{tag}_bp_{pair}_{ni}, align 16\n\
                 \x20 %{tag}_b64_{ks0}_{ni} = extractelement <2 x i64> %{tag}_b128_{pair}_{ni}, i32 0\n\
                 \x20 %{tag}_b64_{ks1}_{ni} = extractelement <2 x i64> %{tag}_b128_{pair}_{ni}, i32 1\n\
                 \x20 %{tag}_bf_{ks0}_{ni} = bitcast i64 %{tag}_b64_{ks0}_{ni} to <4 x half>\n\
                 \x20 %{tag}_bf_{ks1}_{ni} = bitcast i64 %{tag}_b64_{ks1}_{ni} to <4 x half>\n"
            );
        }
    };

    let emit_mfma_step = |out: &mut String, ks: u32, cur_syms: &[String], nxt_pfx: &str| -> Vec<String> {
        let mut next = Vec::with_capacity((m_subs * n_subs) as usize);
        for mi in 0..m_subs {
            for ni in 0..n_subs {
                let slot = (mi * n_subs + ni) as usize;
                let dst = format!("%{nxt_pfx}{slot}");
                let _ = writeln!(
                    out,
                    "  {dst} = call <16 x float> @llvm.amdgcn.mfma.f32.32x32x8f16(<4 x half> %{tag}_af_{ks}_{mi}, <4 x half> %{tag}_bf_{ks}_{ni}, <16 x float> {}, i32 0, i32 0, i32 0)",
                    cur_syms[slot]
                );
                next.push(dst);
            }
        }
        next
    };

    emit_lds_pair(out, 0);
    out.push_str("  call void @llvm.amdgcn.sched.barrier(i32 0)\n");

    let mut cur = acc_in.to_vec();
    for pair in 0..4u32 {
        let ks0 = pair * 2;
        let ks1 = ks0 + 1;
        if pair < 3 {
            emit_lds_pair(out, pair + 1);
        }
        let mid_pfx = format!("{tag}_m{ks0}_");
        let after_pfx = if pair == 3 {
            acc_out_pfx.to_owned()
        } else {
            format!("{tag}_m{ks1}_")
        };
        let mid = emit_mfma_step(out, ks0, &cur, &mid_pfx);
        cur = emit_mfma_step(out, ks1, &mid, &after_pfx);
        if pair < 3 {
            let base_m = mfma_per_pair / ds_per_pair;
            let extra_m = mfma_per_pair % ds_per_pair;
            for g in 0..ds_per_pair {
                let m_cnt = base_m + u32::from(g < extra_m);
                if m_cnt > 0 {
                    let _ = writeln!(
                        out,
                        "  call void @llvm.amdgcn.sched.group.barrier(i32 8, i32 {m_cnt}, i32 0)"
                    );
                }
                out.push_str("  call void @llvm.amdgcn.sched.group.barrier(i32 256, i32 1, i32 0)\n");
            }
        }
        out.push_str("  call void @llvm.amdgcn.sched.barrier(i32 0)\n");
    }
}

/// Emits shared `block_q4_0` + `B` prologue, tile coords, Split-K slicing, and wave read setup.
#[allow(clippy::too_many_arguments)]
fn emit_q4_kernel_prelude(
    out: &mut String,
    kname: &str,
    bm: u32,
    bn: u32,
    m_shift: u32,
    n_shift: u32,
    lds_a_words: u32,
    lds_b_words: u32,
    fn_attr: &str,
) {
    let _ = write!(
        out,
        "@{kname}.lds_a = internal addrspace(3) global [{lds_a_words} x i64] undef, align 16\n\
         @{kname}.lds_b = internal addrspace(3) global [{lds_b_words} x i64] undef, align 16\n\n\
         define amdgpu_kernel void @{kname}(\
           ptr addrspace(1) readonly %A_q4, \
           ptr addrspace(1) readonly %B_ptr, \
           ptr addrspace(1) %C_ptr, \
           i32 %m, i32 %n, i32 %k, i32 %ldb, i32 %ldc, \
           float %alpha, float %beta, i32 %b_is_f32, i32 %out_f32, \
           i32 %split_k, ptr addrspace(1) %ws_partial, ptr addrspace(1) %ws_flags) {fn_attr} {{\n\
         entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %bx_raw = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %by_raw = call i32 @llvm.amdgcn.workgroup.id.y()\n\
         \x20 %sk = call i32 @llvm.amdgcn.workgroup.id.z()\n\
         \x20 %m_z = icmp eq i32 %m, 0\n\
         \x20 %n_z = icmp eq i32 %n, 0\n\
         \x20 %k_lt32 = icmp ult i32 %k, 32\n\
         \x20 %mn_z = or i1 %m_z, %n_z\n\
         \x20 %any_early = or i1 %mn_z, %k_lt32\n\
         \x20 br i1 %any_early, label %q4_exit, label %q4_init\n\
         q4_exit:\n  ret void\n\
         q4_init:\n\
         \x20 %use_sk = icmp ugt i32 %split_k, 1\n\
         \x20 %sk_eff = select i1 %use_sk, i32 %split_k, i32 1\n\
         \x20 %sk_ok = icmp ult i32 %sk, %sk_eff\n\
         \x20 %tiles_m_0 = add i32 %m, {}\n\
         \x20 %tiles_m = lshr i32 %tiles_m_0, {m_shift}\n\
         \x20 %tiles_n_0 = add i32 %n, {}\n\
         \x20 %tiles_n = lshr i32 %tiles_n_0, {n_shift}\n\
         \x20 %n_tiles_all = mul i32 %tiles_m, %tiles_n\n\
         \x20 %wg0_0 = mul i32 %by_raw, %tiles_m\n\
         \x20 %wg0 = add i32 %wg0_0, %bx_raw\n\
         \x20 %wg_ok = icmp ult i32 %wg0, %n_tiles_all\n\
         \x20 %launch_ok = and i1 %sk_ok, %wg_ok\n\
         \x20 br i1 %launch_ok, label %q4_setup, label %q4_exit\n\
         q4_setup:\n",
        bm - 1,
        bn - 1
    );
    emit_xcd_swizzle(out, "%wg0");
    emit_wgm8_tile_coords(out, bm, bn);
    out.push_str(
        "  %tile_id0 = mul i32 %by_sw, %tiles_m\n\
         \x20 %tile_id = add i32 %tile_id0, %bx_sw\n\
         \x20 %k_blks = lshr i32 %k, 5\n\
         \x20 %k_blks64 = zext i32 %k_blks to i64\n\
         \x20 %a_row_stride = mul i64 %k_blks64, 18\n\
         \x20 %m_m1 = sub i32 %m, 1\n\
         \x20 %n_m1 = sub i32 %n, 1\n\
         \x20 %k_blks_m1 = sub i32 %k_blks, 1\n\
         \x20 %k_m8 = sub i32 %k, 8\n\
         \x20 %ldb64 = zext i32 %ldb to i64\n\
         \x20 %ldc64 = zext i32 %ldc to i64\n\
         \x20 %b_f32_flag = icmp ne i32 %b_is_f32, 0\n\
         \x20 %of32 = icmp ne i32 %out_f32, 0\n\
         \x20 %k_chunks_p = add i32 %k, 63\n\
         \x20 %k_chunks = lshr i32 %k_chunks_p, 6\n\
         \x20 %sk_base = udiv i32 %k_chunks, %sk_eff\n\
         \x20 %sk_rem = urem i32 %k_chunks, %sk_eff\n\
         \x20 %sk_min0 = call i32 @llvm.umin.i32(i32 %sk, i32 %sk_rem)\n\
         \x20 %sk_mul0 = mul i32 %sk, %sk_base\n\
         \x20 %kc_start = add i32 %sk_mul0, %sk_min0\n\
         \x20 %sk_p1 = add i32 %sk, 1\n\
         \x20 %sk_min1 = call i32 @llvm.umin.i32(i32 %sk_p1, i32 %sk_rem)\n\
         \x20 %sk_mul1 = mul i32 %sk_p1, %sk_base\n\
         \x20 %kc_end = add i32 %sk_mul1, %sk_min1\n\
         \x20 %k_start = shl i32 %kc_start, 6\n\
         \x20 %k_end_raw = shl i32 %kc_end, 6\n\
         \x20 %k_end = call i32 @llvm.umin.i32(i32 %k_end_raw, i32 %k)\n\
         \x20 %has_k_work = icmp ult i32 %k_start, %k_end\n",
    );
}

/// Emits shared fast/slow `F32`/`F16` epilogue stores for `(m_subs x n_subs)` `32x32` accumulators.
fn emit_q4_epilogue_subtiles(
    out: &mut String,
    lbl_pfx: &str,
    exit_lbl: &str,
    m_subs: u32,
    n_subs: u32,
    fin_syms: &[String],
) {
    let n_accs = fin_syms.len();
    let _ = write!(
        out,
        "  %c_pi_{lbl_pfx} = ptrtoint ptr addrspace(1) %C_ptr to i64\n\
         \x20 %c_pm_{lbl_pfx} = and i64 %c_pi_{lbl_pfx}, 7\n\
         \x20 %c_ldm_{lbl_pfx} = and i32 %ldc, 3\n\
         \x20 %c_pok_{lbl_pfx} = icmp eq i64 %c_pm_{lbl_pfx}, 0\n\
         \x20 %c_ldok_{lbl_pfx} = icmp eq i32 %c_ldm_{lbl_pfx}, 0\n\
         \x20 %c_v0_{lbl_pfx} = and i1 %c_pok_{lbl_pfx}, %c_ldok_{lbl_pfx}\n\
         \x20 %av0_{lbl_pfx} = insertelement <4 x float> poison, float %alpha, i32 0\n\
         \x20 %avec_{lbl_pfx} = shufflevector <4 x float> %av0_{lbl_pfx}, <4 x float> poison, <4 x i32> zeroinitializer\n\
         \x20 br label %{lbl_pfx}_sub_0\n"
    );
    for mi in 0..m_subs {
        for ni in 0..n_subs {
            let s = (mi * n_subs + ni) as usize;
            let st_lbl = format!("{lbl_pfx}_sub_{s}");
            let next_sub = if s + 1 == n_accs {
                exit_lbl.to_owned()
            } else {
                format!("{lbl_pfx}_sub_{}", s + 1)
            };
            let rm_base = mi * 32;
            let cn_base = ni * 32;
            let _ = write!(
                out,
                "{st_lbl}:\n\
                 \x20 %rs_{lbl_pfx}_{s}_col0 = add i32 %col_base, %wn\n\
                 \x20 %rs_{lbl_pfx}_{s}_col1 = add i32 %rs_{lbl_pfx}_{s}_col0, {cn_base}\n\
                 \x20 %rs_{lbl_pfx}_{s}_colc = add i32 %rs_{lbl_pfx}_{s}_col1, %l32\n\
                 \x20 %rs_{lbl_pfx}_{s}_cok = icmp ult i32 %rs_{lbl_pfx}_{s}_colc, %n\n\
                 \x20 br i1 %rs_{lbl_pfx}_{s}_cok, label %{lbl_pfx}_sub_{s}_go, label %{next_sub}\n\
                 {lbl_pfx}_sub_{s}_go:\n\
                 \x20 %rs_{lbl_pfx}_{s}_col64 = zext i32 %rs_{lbl_pfx}_{s}_colc to i64\n\
                 \x20 %rs_{lbl_pfx}_{s}_coff = mul i64 %rs_{lbl_pfx}_{s}_col64, %ldc64\n\
                 \x20 %rs_{lbl_pfx}_{s}_rw0 = add i32 %row_base, %wm\n\
                 \x20 %rs_{lbl_pfx}_{s}_rw = add i32 %rs_{lbl_pfx}_{s}_rw0, {rm_base}\n\
                 \x20 %rs_{lbl_pfx}_{s}_mlim = add i32 %rs_{lbl_pfx}_{s}_rw, 32\n\
                 \x20 %rs_{lbl_pfx}_{s}_emok = icmp ule i32 %rs_{lbl_pfx}_{s}_mlim, %m\n\
                 \x20 %rs_{lbl_pfx}_{s}_fast = and i1 %rs_{lbl_pfx}_{s}_emok, %c_v0_{lbl_pfx}\n\
                 \x20 br i1 %rs_{lbl_pfx}_{s}_fast, label %{lbl_pfx}_ef_chk_{s}, label %{lbl_pfx}_es_{s}_0\n\
                 {lbl_pfx}_ef_chk_{s}:\n\
                 \x20 br i1 %of32, label %{lbl_pfx}_ef_f32_{s}, label %{lbl_pfx}_ef_f16_{s}\n\
                 {lbl_pfx}_ef_f32_{s}:\n"
            );
            for b in 0..4u32 {
                let b0 = b * 4;
                let rm = b * 8;
                let _ = write!(
                    out,
                    "  %qf32_{lbl_pfx}_{s}_ex_{b} = shufflevector <16 x float> {}, <16 x float> poison, <4 x i32> <i32 {b0}, i32 {}, i32 {}, i32 {}>\n\
                     \x20 %qf32_{lbl_pfx}_{s}_v_{b} = fmul <4 x float> %qf32_{lbl_pfx}_{s}_ex_{b}, %avec_{lbl_pfx}\n\
                     \x20 %qf32_{lbl_pfx}_{s}_ra_{b} = add i32 %rs_{lbl_pfx}_{s}_rw, {rm}\n\
                     \x20 %qf32_{lbl_pfx}_{s}_r_{b} = add i32 %qf32_{lbl_pfx}_{s}_ra_{b}, %lg4\n\
                     \x20 %qf32_{lbl_pfx}_{s}_r64_{b} = zext i32 %qf32_{lbl_pfx}_{s}_r_{b} to i64\n\
                     \x20 %qf32_{lbl_pfx}_{s}_ci_{b} = add i64 %rs_{lbl_pfx}_{s}_coff, %qf32_{lbl_pfx}_{s}_r64_{b}\n\
                     \x20 %qf32_{lbl_pfx}_{s}_p_{b} = getelementptr inbounds float, ptr addrspace(1) %C_ptr, i64 %qf32_{lbl_pfx}_{s}_ci_{b}\n\
                     \x20 store <4 x float> %qf32_{lbl_pfx}_{s}_v_{b}, ptr addrspace(1) %qf32_{lbl_pfx}_{s}_p_{b}, align 8\n",
                    fin_syms[s],
                    b0 + 1,
                    b0 + 2,
                    b0 + 3
                );
            }
            let _ = write!(out, "  br label %{next_sub}\n{lbl_pfx}_ef_f16_{s}:\n");
            for b in 0..4u32 {
                let b0 = b * 4;
                let rm = b * 8;
                let _ = write!(
                    out,
                    "  %qf16_{lbl_pfx}_{s}_ex_{b} = shufflevector <16 x float> {}, <16 x float> poison, <4 x i32> <i32 {b0}, i32 {}, i32 {}, i32 {}>\n\
                     \x20 %qf16_{lbl_pfx}_{s}_v_{b} = fmul <4 x float> %qf16_{lbl_pfx}_{s}_ex_{b}, %avec_{lbl_pfx}\n\
                     \x20 %qf16_{lbl_pfx}_{s}_h_{b} = fptrunc <4 x float> %qf16_{lbl_pfx}_{s}_v_{b} to <4 x half>\n\
                     \x20 %qf16_{lbl_pfx}_{s}_ra_{b} = add i32 %rs_{lbl_pfx}_{s}_rw, {rm}\n\
                     \x20 %qf16_{lbl_pfx}_{s}_r_{b} = add i32 %qf16_{lbl_pfx}_{s}_ra_{b}, %lg4\n\
                     \x20 %qf16_{lbl_pfx}_{s}_r64_{b} = zext i32 %qf16_{lbl_pfx}_{s}_r_{b} to i64\n\
                     \x20 %qf16_{lbl_pfx}_{s}_ci_{b} = add i64 %rs_{lbl_pfx}_{s}_coff, %qf16_{lbl_pfx}_{s}_r64_{b}\n\
                     \x20 %qf16_{lbl_pfx}_{s}_p_{b} = getelementptr inbounds half, ptr addrspace(1) %C_ptr, i64 %qf16_{lbl_pfx}_{s}_ci_{b}\n\
                     \x20 store <4 x half> %qf16_{lbl_pfx}_{s}_h_{b}, ptr addrspace(1) %qf16_{lbl_pfx}_{s}_p_{b}, align 8\n",
                    fin_syms[s],
                    b0 + 1,
                    b0 + 2,
                    b0 + 3
                );
            }
            let _ = writeln!(out, "  br label %{next_sub}");
            for idx in 0..16u32 {
                let b = idx / 4;
                let e = idx % 4;
                let rm = b * 8 + e;
                let next_e = if idx == 15 {
                    next_sub.clone()
                } else {
                    format!("{lbl_pfx}_es_{s}_{}", idx + 1)
                };
                let _ = write!(
                    out,
                    "{lbl_pfx}_es_{s}_{idx}:\n\
                     \x20 %qes_{lbl_pfx}_{s}_ra_{idx} = add i32 %rs_{lbl_pfx}_{s}_rw, {rm}\n\
                     \x20 %qes_{lbl_pfx}_{s}_r_{idx} = add i32 %qes_{lbl_pfx}_{s}_ra_{idx}, %lg4\n\
                     \x20 %qes_{lbl_pfx}_{s}_rok_{idx} = icmp ult i32 %qes_{lbl_pfx}_{s}_r_{idx}, %m\n\
                     \x20 br i1 %qes_{lbl_pfx}_{s}_rok_{idx}, label %{lbl_pfx}_es_{s}_do_{idx}, label %{next_e}\n\
                     {lbl_pfx}_es_{s}_do_{idx}:\n\
                     \x20 %qes_{lbl_pfx}_{s}_raw_{idx} = extractelement <16 x float> {}, i32 {idx}\n\
                     \x20 %qes_{lbl_pfx}_{s}_v_{idx} = fmul float %qes_{lbl_pfx}_{s}_raw_{idx}, %alpha\n\
                     \x20 %qes_{lbl_pfx}_{s}_r64_{idx} = zext i32 %qes_{lbl_pfx}_{s}_r_{idx} to i64\n\
                     \x20 %qes_{lbl_pfx}_{s}_ci_{idx} = add i64 %rs_{lbl_pfx}_{s}_coff, %qes_{lbl_pfx}_{s}_r64_{idx}\n\
                     \x20 br i1 %of32, label %{lbl_pfx}_es_{s}_f32_{idx}, label %{lbl_pfx}_es_{s}_f16_{idx}\n\
                     {lbl_pfx}_es_{s}_f32_{idx}:\n\
                     \x20 %qes_{lbl_pfx}_{s}_pf32_{idx} = getelementptr inbounds float, ptr addrspace(1) %C_ptr, i64 %qes_{lbl_pfx}_{s}_ci_{idx}\n\
                     \x20 store float %qes_{lbl_pfx}_{s}_v_{idx}, ptr addrspace(1) %qes_{lbl_pfx}_{s}_pf32_{idx}, align 4\n\
                     \x20 br label %{next_e}\n\
                     {lbl_pfx}_es_{s}_f16_{idx}:\n\
                     \x20 %qes_{lbl_pfx}_{s}_hv_{idx} = fptrunc float %qes_{lbl_pfx}_{s}_v_{idx} to half\n\
                     \x20 %qes_{lbl_pfx}_{s}_pf16_{idx} = getelementptr inbounds half, ptr addrspace(1) %C_ptr, i64 %qes_{lbl_pfx}_{s}_ci_{idx}\n\
                     \x20 store half %qes_{lbl_pfx}_{s}_hv_{idx}, ptr addrspace(1) %qes_{lbl_pfx}_{s}_pf16_{idx}, align 2\n\
                     \x20 br label %{next_e}\n",
                    fin_syms[s]
                );
            }
        }
    }
}

/// Emits zero-fence zero-atomic Pass-1 output:
/// - `split_k <= 1`: direct `C_ptr` epilogue
/// - `split_k > 1`: stores coalesced `<4 x float>` partials to `%ws_partial` and exits immediately.
fn emit_q4_splitk_and_epilogue(
    out: &mut String,
    _kname: &str,
    m_subs: u32,
    n_subs: u32,
    slot_elems: u32,
    acc_syms: &[&str],
) {
    let tid_shift = if slot_elems == 4096 { 4 } else { 6 };
    out.push_str(
        "  br i1 %use_sk, label %sk_store_partials, label %q4_epi_entry\n\
         sk_store_partials:\n\
         \x20 %sk_tid_off = shl i32 %tid, ",
    );
    let _ = write!(
        out,
        "{tid_shift}\n\
         \x20 %sk_slot0 = mul i32 %tile_id, %sk_eff\n\
         \x20 %sk_slot = add i32 %sk_slot0, %sk\n\
         \x20 %sk_slot64 = zext i32 %sk_slot to i64\n\
         \x20 %sk_slot_base = mul i64 %sk_slot64, {slot_elems}\n\
         \x20 %sk_tid64 = zext i32 %sk_tid_off to i64\n\
         \x20 %sk_w_base = add i64 %sk_slot_base, %sk_tid64\n"
    );
    for (s, asym) in acc_syms.iter().enumerate() {
        for b in 0..4u32 {
            let b0 = b * 4;
            let off = (s as u32) * 16 + b0;
            let _ = write!(
                out,
                "  %skw_v_{s}_{b} = shufflevector <16 x float> {asym}, <16 x float> poison, <4 x i32> <i32 {b0}, i32 {}, i32 {}, i32 {}>\n\
                 \x20 %skw_i_{s}_{b} = add i64 %sk_w_base, {off}\n\
                 \x20 %skw_p_{s}_{b} = getelementptr inbounds float, ptr addrspace(1) %ws_partial, i64 %skw_i_{s}_{b}\n\
                 \x20 store <4 x float> %skw_v_{s}_{b}, ptr addrspace(1) %skw_p_{s}_{b}, align 16\n",
                b0 + 1,
                b0 + 2,
                b0 + 3
            );
        }
    }
    out.push_str("  br label %q4_exit\nq4_epi_entry:\n");
    let fin_syms: Vec<String> = acc_syms.iter().map(|s| (*s).to_owned()).collect();
    emit_q4_epilogue_subtiles(out, "p1", "q4_exit", m_subs, n_subs, &fin_syms);
    out.push_str("}\n\n");
}

/// Emits wave MFMA coordinate setup (`m_subs x n_subs` grid of `32x32` subtiles) and common A/B read offsets.
fn emit_q4_wave_read_coords(
    out: &mut String,
    wa_mask: u32,
    ws_shift: u32,
    wave_tile_shift: u32,
) {
    let _ = write!(
        out,
        "  %wave = lshr i32 %tid, 6\n\
         \x20 %lane = and i32 %tid, 63\n\
         \x20 %l32 = and i32 %lane, 31\n\
         \x20 %lg = lshr i32 %lane, 5\n\
         \x20 %lg4 = shl i32 %lg, 2\n\
         \x20 %wa = and i32 %wave, {wa_mask}\n\
         \x20 %ws = lshr i32 %wave, {ws_shift}\n\
         \x20 %wm = shl i32 %wa, {wave_tile_shift}\n\
         \x20 %wn = shl i32 %ws, {wave_tile_shift}\n\
         \x20 %ar_0_r0 = add i32 %wm, %l32\n\
         \x20 %br_0_r0 = add i32 %wn, %l32\n\
         \x20 %ar_base = shl i32 %ar_0_r0, 4\n\
         \x20 %br_base = shl i32 %br_0_r0, 4\n\
         \x20 %l32_swz = and i32 %l32, 7\n"
    );
    for pair in 0..4u32 {
        let p2 = pair * 2;
        let _ = write!(
            out,
            "  %c16_p{pair} = add i32 %lg, {p2}\n\
             \x20 %rd_c16_p{pair} = xor i32 %c16_p{pair}, %l32_swz\n\
             \x20 %rd_w_p{pair} = shl i32 %rd_c16_p{pair}, 1\n\
             \x20 %ar_p{pair} = add i32 %ar_base, %rd_w_p{pair}\n\
             \x20 %br_p{pair} = add i32 %br_base, %rd_w_p{pair}\n"
        );
    }
}

/// Emits branchless global loads (`A_q4` + `B`) for double-buffered `64x64x64` Q4_0 MFMA.
fn emit_q4_64_gload(out: &mut String, pfx: &str, k_sym: &str, b_is_f32: bool) {
    let _ = write!(
        out,
        "  %{pfx}_kblk = lshr i32 {k_sym}, 5\n\
         \x20 %{pfx}_blkg = add i32 %{pfx}_kblk, %a_blk\n\
         \x20 %{pfx}_blk_ok_k = icmp ult i32 %{pfx}_blkg, %k_blks\n\
         \x20 %{pfx}_blk_ok = and i1 %a_row_ok, %{pfx}_blk_ok_k\n\
         \x20 %{pfx}_blkc = call i32 @llvm.umin.i32(i32 %{pfx}_blkg, i32 %k_blks_m1)\n\
         \x20 %{pfx}_blkc64 = zext i32 %{pfx}_blkc to i64\n\
         \x20 %{pfx}_boff0 = mul i64 %{pfx}_blkc64, 18\n\
         \x20 %{pfx}_boff = add i64 %a_row_boff, %{pfx}_boff0\n\
         \x20 %{pfx}_dp = getelementptr inbounds i8, ptr addrspace(1) %A_q4, i64 %{pfx}_boff\n\
         \x20 %{pfx}_d16 = load i16, ptr addrspace(1) %{pfx}_dp, align 2\n\
         \x20 %{pfx}_qp0_off = add i64 %{pfx}_boff, %a_qoff64\n\
         \x20 %{pfx}_qp1_off = add i64 %{pfx}_boff, %a_qoff4\n\
         \x20 %{pfx}_qp0 = getelementptr inbounds i8, ptr addrspace(1) %A_q4, i64 %{pfx}_qp0_off\n\
         \x20 %{pfx}_qp1 = getelementptr inbounds i8, ptr addrspace(1) %A_q4, i64 %{pfx}_qp1_off\n\
         \x20 %{pfx}_q0 = load i32, ptr addrspace(1) %{pfx}_qp0, align 2\n\
         \x20 %{pfx}_q1 = load i32, ptr addrspace(1) %{pfx}_qp1, align 2\n\
         \x20 %{pfx}_bkg = add i32 {k_sym}, %b_k8\n\
         \x20 %{pfx}_bk_ok = icmp ult i32 %{pfx}_bkg, %k\n\
         \x20 %{pfx}_bk_cl = call i32 @llvm.umin.i32(i32 %{pfx}_bkg, i32 %k_m8)\n\
         \x20 %{pfx}_bk64 = zext i32 %{pfx}_bk_cl to i64\n"
    );
    for c in 0..2u32 {
        let _ = write!(
            out,
            "  %{pfx}_b_ok_{c} = and i1 %b_cok_{c}, %{pfx}_bk_ok\n\
             \x20 %{pfx}_b_ei_{c} = add i64 %b_roff_{c}, %{pfx}_bk64\n"
        );
        if b_is_f32 {
            let _ = write!(
                out,
                "  %{pfx}_bfp0_{c} = getelementptr inbounds float, ptr addrspace(1) %B_ptr, i64 %{pfx}_b_ei_{c}\n\
                 \x20 %{pfx}_b_ei4_{c} = add i64 %{pfx}_b_ei_{c}, 4\n\
                 \x20 %{pfx}_bfp1_{c} = getelementptr inbounds float, ptr addrspace(1) %B_ptr, i64 %{pfx}_b_ei4_{c}\n\
                 \x20 %{pfx}_bfv0_{c} = load <4 x float>, ptr addrspace(1) %{pfx}_bfp0_{c}, align 4\n\
                 \x20 %{pfx}_bfv1_{c} = load <4 x float>, ptr addrspace(1) %{pfx}_bfp1_{c}, align 4\n"
            );
        } else {
            let _ = write!(
                out,
                "  %{pfx}_bhp_{c} = getelementptr inbounds half, ptr addrspace(1) %B_ptr, i64 %{pfx}_b_ei_{c}\n\
                 \x20 %{pfx}_bhv_{c} = load <4 x i32>, ptr addrspace(1) %{pfx}_bhp_{c}, align 4\n"
            );
        }
    }
}

/// Unpacks VGPR-loaded `64x64` `A_q4` + `B` into `@kname.lds_a` / `@kname.lds_b` at `buf_off_sym`.
fn emit_q4_64_unpack_store(
    out: &mut String,
    kname: &str,
    pfx: &str,
    buf_off_sym: &str,
    b_is_f32: bool,
) {
    let _ = write!(
        out,
        "  %{pfx}_dh = bitcast i16 %{pfx}_d16 to half\n\
         \x20 %{pfx}_dh2_0 = insertelement <2 x half> poison, half %{pfx}_dh, i32 0\n\
         \x20 %{pfx}_dh2 = insertelement <2 x half> %{pfx}_dh2_0, half %{pfx}_dh, i32 1\n"
    );
    let (lo0, hi0) = emit_q4_unpack_dword_packed(
        out,
        &format!("{pfx}_u0"),
        &format!("%{pfx}_dh2"),
        &format!("%{pfx}_q0"),
    );
    let (lo1, hi1) = emit_q4_unpack_dword_packed(
        out,
        &format!("{pfx}_u1"),
        &format!("%{pfx}_dh2"),
        &format!("%{pfx}_q1"),
    );
    let _ = write!(
        out,
        "  %{pfx}_lov0 = insertelement <2 x i64> poison, i64 {lo0}, i32 0\n\
         \x20 %{pfx}_lov1 = insertelement <2 x i64> %{pfx}_lov0, i64 {lo1}, i32 1\n\
         \x20 %{pfx}_hiv0 = insertelement <2 x i64> poison, i64 {hi0}, i32 0\n\
         \x20 %{pfx}_hiv1 = insertelement <2 x i64> %{pfx}_hiv0, i64 {hi1}, i32 1\n\
         \x20 %{pfx}_lo_i64 = select i1 %{pfx}_blk_ok, <2 x i64> %{pfx}_lov1, <2 x i64> zeroinitializer\n\
         \x20 %{pfx}_hi_i64 = select i1 %{pfx}_blk_ok, <2 x i64> %{pfx}_hiv1, <2 x i64> zeroinitializer\n\
         \x20 %{pfx}_al_i = add i32 {buf_off_sym}, %a_lds_idx_lo\n\
         \x20 %{pfx}_ah_i = add i32 {buf_off_sym}, %a_lds_idx_hi\n\
         \x20 %{pfx}_alp = getelementptr inbounds i64, ptr addrspace(3) @{kname}.lds_a, i32 %{pfx}_al_i\n\
         \x20 %{pfx}_ahp = getelementptr inbounds i64, ptr addrspace(3) @{kname}.lds_a, i32 %{pfx}_ah_i\n\
         \x20 store <2 x i64> %{pfx}_lo_i64, ptr addrspace(3) %{pfx}_alp, align 16\n\
         \x20 store <2 x i64> %{pfx}_hi_i64, ptr addrspace(3) %{pfx}_ahp, align 16\n"
    );
    for c in 0..2u32 {
        if b_is_f32 {
            let _ = write!(
                out,
                "  %{pfx}_bfh0_{c} = fptrunc <4 x float> %{pfx}_bfv0_{c} to <4 x half>\n\
                 \x20 %{pfx}_bfh1_{c} = fptrunc <4 x float> %{pfx}_bfv1_{c} to <4 x half>\n\
                 \x20 %{pfx}_bfh8_{c} = shufflevector <4 x half> %{pfx}_bfh0_{c}, <4 x half> %{pfx}_bfh1_{c}, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>\n\
                 \x20 %{pfx}_braw_{c} = bitcast <8 x half> %{pfx}_bfh8_{c} to <2 x i64>\n"
            );
        } else {
            let _ = writeln!(
                out,
                "  %{pfx}_braw_{c} = bitcast <4 x i32> %{pfx}_bhv_{c} to <2 x i64>"
            );
        }
        let _ = write!(
            out,
            "  %{pfx}_bval_{c} = select i1 %{pfx}_b_ok_{c}, <2 x i64> %{pfx}_braw_{c}, <2 x i64> zeroinitializer\n\
             \x20 %{pfx}_bi_{c} = add i32 {buf_off_sym}, %b_lds_idx_{c}\n\
             \x20 %{pfx}_bp_{c} = getelementptr inbounds i64, ptr addrspace(3) @{kname}.lds_b, i32 %{pfx}_bi_{c}\n\
             \x20 store <2 x i64> %{pfx}_bval_{c}, ptr addrspace(3) %{pfx}_bp_{c}, align 16\n"
        );
    }
}

fn emit_q4_64_kloop(out: &mut String, kname: &str, b_is_f32: bool) -> String {
    let m = if b_is_f32 { "f32" } else { "f16" };
    let _ = writeln!(out, "q4_{m}_pro:");
    emit_q4_64_gload(out, &format!("p64_{m}"), "%k_start", b_is_f32);
    emit_q4_64_unpack_store(out, kname, &format!("p64_{m}"), "0", b_is_f32);
    out.push_str(BARRIER_WG);
    let _ = write!(
        out,
        "  br label %q4_{m}_hdr\n\
         q4_{m}_hdr:\n\
         \x20 %k_{m} = phi i32 [ %k_start, %q4_{m}_pro ], [ %k_{m}_next, %q4_{m}_latch ]\n\
         \x20 %buf_{m} = phi i32 [ 0, %q4_{m}_pro ], [ %nbuf_{m}, %q4_{m}_latch ]\n\
         \x20 %acc_{m} = phi <16 x float> [ zeroinitializer, %q4_{m}_pro ], [ %acc_{m}_body_0, %q4_{m}_latch ]\n\
         \x20 %k_{m}_next = add i32 %k_{m}, 64\n\
         \x20 %has_{m}_next = icmp ult i32 %k_{m}_next, %k_end\n\
         \x20 %cur_{m}_off = shl i32 %buf_{m}, 10\n\
         \x20 br i1 %has_{m}_next, label %q4_{m}_body, label %q4_{m}_last\n\
         q4_{m}_body:\n\
         \x20 %nbuf_{m} = xor i32 %buf_{m}, 1\n\
         \x20 %nxt_{m}_off = shl i32 %nbuf_{m}, 10\n"
    );
    emit_q4_64_gload(out, &format!("b64_{m}"), &format!("%k_{m}_next"), b_is_f32);
    emit_q4_mfma_scheduled(
        out,
        kname,
        &format!("mb_{m}"),
        1,
        1,
        &format!("%cur_{m}_off"),
        &[format!("%acc_{m}")],
        &format!("acc_{m}_body_"),
    );
    emit_q4_64_unpack_store(
        out,
        kname,
        &format!("b64_{m}"),
        &format!("%nxt_{m}_off"),
        b_is_f32,
    );
    out.push_str(BARRIER_WG);
    let _ = write!(
        out,
        "  br label %q4_{m}_latch\n\
         q4_{m}_latch:\n\
         \x20 br label %q4_{m}_hdr, !llvm.loop !0\n\
         q4_{m}_last:\n"
    );
    emit_q4_mfma_scheduled(
        out,
        kname,
        &format!("ml_{m}"),
        1,
        1,
        &format!("%cur_{m}_off"),
        &[format!("%acc_{m}")],
        &format!("acc_{m}_last_"),
    );
    let _ = writeln!(out, "  br label %q4_k_done");
    format!("%acc_{m}_last_0")
}

/// Fused double-buffered `64x64x64` direct `Q4_0 x F32/F16 -> F32/F16` CDNA3/CDNA4 MFMA GEMM kernel
/// with packed FP16 weight decode, VGPR global prefetch, and single-launch self-resetting Split-K.
fn emit_q4_0_f32_mfma_kernel(out: &mut String, kname: &str) {
    emit_q4_kernel_prelude(out, kname, 64, 64, 6, 6, Q4_LDS_BUF_WORDS, Q4_LDS_BUF_WORDS, "#6");
    out.push_str(
        "  %a_row = lshr i32 %tid, 2\n\
         \x20 %a_sub = and i32 %tid, 3\n\
         \x20 %a_blk = lshr i32 %a_sub, 1\n\
         \x20 %a_half = and i32 %a_sub, 1\n\
         \x20 %a_row_g = add i32 %row_base, %a_row\n\
         \x20 %a_row_ok = icmp ult i32 %a_row_g, %m\n\
         \x20 %a_row_c = call i32 @llvm.umin.i32(i32 %a_row_g, i32 %m_m1)\n\
         \x20 %a_row_c64 = zext i32 %a_row_c to i64\n\
         \x20 %a_row_boff = mul i64 %a_row_c64, %a_row_stride\n\
         \x20 %a_qoff0 = shl i32 %a_half, 3\n\
         \x20 %a_qoff = add i32 %a_qoff0, 2\n\
         \x20 %a_qoff64 = zext i32 %a_qoff to i64\n\
         \x20 %a_qoff4 = add i64 %a_qoff64, 4\n\
         \x20 %a_r_swz = and i32 %a_row, 7\n\
         \x20 %a_lds_r = shl i32 %a_row, 4\n\
         \x20 %a_blk2 = shl i32 %a_blk, 2\n\
         \x20 %a_c16_lo = or i32 %a_blk2, %a_half\n\
         \x20 %a_c16_hi = or i32 %a_c16_lo, 2\n\
         \x20 %a_lo_swz = xor i32 %a_c16_lo, %a_r_swz\n\
         \x20 %a_hi_swz = xor i32 %a_c16_hi, %a_r_swz\n\
         \x20 %a_lo_w = shl i32 %a_lo_swz, 1\n\
         \x20 %a_hi_w = shl i32 %a_hi_swz, 1\n\
         \x20 %a_lds_idx_lo = add i32 %a_lds_r, %a_lo_w\n\
         \x20 %a_lds_idx_hi = add i32 %a_lds_r, %a_hi_w\n\
         \x20 %b_r0 = lshr i32 %tid, 3\n\
         \x20 %b_c16 = and i32 %tid, 7\n\
         \x20 %b_k8 = shl i32 %b_c16, 3\n",
    );
    for c in 0..2u32 {
        let cr = c * 32;
        let _ = write!(
            out,
            "  %b_lrow_{c} = add i32 %b_r0, {cr}\n\
             \x20 %b_grow_{c} = add i32 %col_base, %b_lrow_{c}\n\
             \x20 %b_cok_{c} = icmp ult i32 %b_grow_{c}, %n\n\
             \x20 %b_crow_{c} = call i32 @llvm.umin.i32(i32 %b_grow_{c}, i32 %n_m1)\n\
             \x20 %b_crow64_{c} = zext i32 %b_crow_{c} to i64\n\
             \x20 %b_roff_{c} = mul i64 %b_crow64_{c}, %ldb64\n\
             \x20 %b_swz_{c} = and i32 %b_lrow_{c}, 7\n\
             \x20 %b_c16_s_{c} = xor i32 %b_c16, %b_swz_{c}\n\
             \x20 %b_w_{c} = shl i32 %b_c16_s_{c}, 1\n\
             \x20 %b_ldsr_{c} = shl i32 %b_lrow_{c}, 4\n\
             \x20 %b_lds_idx_{c} = add i32 %b_ldsr_{c}, %b_w_{c}\n"
        );
    }
    emit_q4_wave_read_coords(out, 1, 1, 5);
    out.push_str(
        "  br i1 %has_k_work, label %q4_k_mode_disp, label %q4_k_done\n\
         q4_k_mode_disp:\n\
         \x20 br i1 %b_f32_flag, label %q4_f32_pro, label %q4_f16_pro\n",
    );
    let acc_f32 = emit_q4_64_kloop(out, kname, true);
    let acc_f16 = emit_q4_64_kloop(out, kname, false);
    let _ = write!(
        out,
        "q4_k_done:\n\
         \x20 %acc_done = phi <16 x float> [ zeroinitializer, %q4_setup ], [ {acc_f32}, %q4_f32_last ], [ {acc_f16}, %q4_f16_last ]\n"
    );
    emit_q4_splitk_and_epilogue(out, kname, 1, 1, 4096, &["%acc_done"]);
}

/// Emits branchless global loads (`A_q4` + `B`) for pipelined `128x128x64` (`b_chunks = 4`) or
/// `256x128x64` (`b_chunks = 2`) `Q4_0` MFMA.
fn emit_q4_wide_gload(out: &mut String, pfx: &str, k_sym: &str, b_chunks: u32, b_is_f32: bool) {
    let _ = write!(
        out,
        "  %{pfx}_kblk = lshr i32 {k_sym}, 5\n\
         \x20 %{pfx}_blkg = add i32 %{pfx}_kblk, %a_blk\n\
         \x20 %{pfx}_blk_ok_k = icmp ult i32 %{pfx}_blkg, %k_blks\n\
         \x20 %{pfx}_blk_ok = and i1 %a_row_ok, %{pfx}_blk_ok_k\n\
         \x20 %{pfx}_blkc = call i32 @llvm.umin.i32(i32 %{pfx}_blkg, i32 %k_blks_m1)\n\
         \x20 %{pfx}_blkc64 = zext i32 %{pfx}_blkc to i64\n\
         \x20 %{pfx}_boff0 = mul i64 %{pfx}_blkc64, 18\n\
         \x20 %{pfx}_boff = add i64 %a_row_boff, %{pfx}_boff0\n\
         \x20 %{pfx}_dp = getelementptr inbounds i8, ptr addrspace(1) %A_q4, i64 %{pfx}_boff\n\
         \x20 %{pfx}_d16 = load i16, ptr addrspace(1) %{pfx}_dp, align 2\n"
    );
    for j in 0..4u32 {
        let off = 2 + j * 4;
        let _ = write!(
            out,
            "  %{pfx}_qoff{j} = add i64 %{pfx}_boff, {off}\n\
             \x20 %{pfx}_qp{j} = getelementptr inbounds i8, ptr addrspace(1) %A_q4, i64 %{pfx}_qoff{j}\n\
             \x20 %{pfx}_q{j} = load i32, ptr addrspace(1) %{pfx}_qp{j}, align 2\n"
        );
    }
    let _ = write!(
        out,
        "  %{pfx}_bkg = add i32 {k_sym}, %b_k8\n\
         \x20 %{pfx}_bk_ok = icmp ult i32 %{pfx}_bkg, %k\n\
         \x20 %{pfx}_bk_cl = call i32 @llvm.umin.i32(i32 %{pfx}_bkg, i32 %k_m8)\n\
         \x20 %{pfx}_bk64 = zext i32 %{pfx}_bk_cl to i64\n"
    );
    for c in 0..b_chunks {
        let _ = write!(
            out,
            "  %{pfx}_b_ok_{c} = and i1 %b_cok_{c}, %{pfx}_bk_ok\n\
             \x20 %{pfx}_b_ei_{c} = add i64 %b_roff_{c}, %{pfx}_bk64\n"
        );
        if b_is_f32 {
            let _ = write!(
                out,
                "  %{pfx}_bfp0_{c} = getelementptr inbounds float, ptr addrspace(1) %B_ptr, i64 %{pfx}_b_ei_{c}\n\
                 \x20 %{pfx}_b_ei4_{c} = add i64 %{pfx}_b_ei_{c}, 4\n\
                 \x20 %{pfx}_bfp1_{c} = getelementptr inbounds float, ptr addrspace(1) %B_ptr, i64 %{pfx}_b_ei4_{c}\n\
                 \x20 %{pfx}_bfv0_{c} = load <4 x float>, ptr addrspace(1) %{pfx}_bfp0_{c}, align 4\n\
                 \x20 %{pfx}_bfv1_{c} = load <4 x float>, ptr addrspace(1) %{pfx}_bfp1_{c}, align 4\n"
            );
        } else {
            let _ = write!(
                out,
                "  %{pfx}_bhp_{c} = getelementptr inbounds half, ptr addrspace(1) %B_ptr, i64 %{pfx}_b_ei_{c}\n\
                 \x20 %{pfx}_bhv_{c} = load <4 x i32>, ptr addrspace(1) %{pfx}_bhp_{c}, align 4\n"
            );
        }
    }
}

/// Unpacks VGPR-loaded `A_q4` (1 full `block_q4_0`/thread -> 4 LDS chunks) and `b_chunks` B stripes.
fn emit_q4_wide_unpack_store(
    out: &mut String,
    kname: &str,
    pfx: &str,
    b_chunks: u32,
    b_is_f32: bool,
) {
    let _ = write!(
        out,
        "  %{pfx}_dh = bitcast i16 %{pfx}_d16 to half\n\
         \x20 %{pfx}_dh2_0 = insertelement <2 x half> poison, half %{pfx}_dh, i32 0\n\
         \x20 %{pfx}_dh2 = insertelement <2 x half> %{pfx}_dh2_0, half %{pfx}_dh, i32 1\n"
    );
    let mut lo_words = Vec::with_capacity(4);
    let mut hi_words = Vec::with_capacity(4);
    for j in 0..4u32 {
        let (lo, hi) = emit_q4_unpack_dword_packed(
            out,
            &format!("{pfx}_u{j}"),
            &format!("%{pfx}_dh2"),
            &format!("%{pfx}_q{j}"),
        );
        lo_words.push(lo);
        hi_words.push(hi);
    }
    let pairs = [
        (&lo_words[0], &lo_words[1]),
        (&lo_words[2], &lo_words[3]),
        (&hi_words[0], &hi_words[1]),
        (&hi_words[2], &hi_words[3]),
    ];
    for (c_idx, (w0, w1)) in pairs.iter().enumerate() {
        let _ = write!(
            out,
            "  %{pfx}_c{c_idx}_0 = insertelement <2 x i64> poison, i64 {w0}, i32 0\n\
             \x20 %{pfx}_c{c_idx}_1 = insertelement <2 x i64> %{pfx}_c{c_idx}_0, i64 {w1}, i32 1\n\
             \x20 %{pfx}_c{c_idx}_v = select i1 %{pfx}_blk_ok, <2 x i64> %{pfx}_c{c_idx}_1, <2 x i64> zeroinitializer\n\
             \x20 %{pfx}_c{c_idx}_p = getelementptr inbounds i64, ptr addrspace(3) @{kname}.lds_a, i32 %a_lds_idx_{c_idx}\n\
             \x20 store <2 x i64> %{pfx}_c{c_idx}_v, ptr addrspace(3) %{pfx}_c{c_idx}_p, align 16\n"
        );
    }
    for c in 0..b_chunks {
        if b_is_f32 {
            let _ = write!(
                out,
                "  %{pfx}_bfh0_{c} = fptrunc <4 x float> %{pfx}_bfv0_{c} to <4 x half>\n\
                 \x20 %{pfx}_bfh1_{c} = fptrunc <4 x float> %{pfx}_bfv1_{c} to <4 x half>\n\
                 \x20 %{pfx}_bfh8_{c} = shufflevector <4 x half> %{pfx}_bfh0_{c}, <4 x half> %{pfx}_bfh1_{c}, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>\n\
                 \x20 %{pfx}_braw_{c} = bitcast <8 x half> %{pfx}_bfh8_{c} to <2 x i64>\n"
            );
        } else {
            let _ = writeln!(
                out,
                "  %{pfx}_braw_{c} = bitcast <4 x i32> %{pfx}_bhv_{c} to <2 x i64>"
            );
        }
        let _ = write!(
            out,
            "  %{pfx}_bval_{c} = select i1 %{pfx}_b_ok_{c}, <2 x i64> %{pfx}_braw_{c}, <2 x i64> zeroinitializer\n\
             \x20 %{pfx}_bp_{c} = getelementptr inbounds i64, ptr addrspace(3) @{kname}.lds_b, i32 %b_lds_idx_{c}\n\
             \x20 store <2 x i64> %{pfx}_bval_{c}, ptr addrspace(3) %{pfx}_bp_{c}, align 16\n"
        );
    }
}

fn emit_q4_wide_kloop(out: &mut String, kname: &str, b_chunks: u32, b_is_f32: bool) -> Vec<String> {
    let m = if b_is_f32 { "f32" } else { "f16" };
    let _ = writeln!(out, "q4_{m}_pro:");
    emit_q4_wide_gload(out, &format!("pw_{m}"), "%k_start", b_chunks, b_is_f32);
    emit_q4_wide_unpack_store(out, kname, &format!("pw_{m}"), b_chunks, b_is_f32);
    out.push_str(BARRIER_WG);
    let _ = write!(
        out,
        "  br label %q4_{m}_hdr\n\
         q4_{m}_hdr:\n\
         \x20 %k_{m} = phi i32 [ %k_start, %q4_{m}_pro ], [ %k_{m}_next, %q4_{m}_latch ]\n"
    );
    let mut acc_cur = Vec::with_capacity(4);
    for s in 0..4u32 {
        let sym = format!("%acc_{m}_{s}");
        let _ = writeln!(
            out,
            "  {sym} = phi <16 x float> [ zeroinitializer, %q4_{m}_pro ], [ %acc_{m}_body_{s}, %q4_{m}_latch ]"
        );
        acc_cur.push(sym);
    }
    let _ = write!(
        out,
        "  %k_{m}_next = add i32 %k_{m}, 64\n\
         \x20 %has_{m}_next = icmp ult i32 %k_{m}_next, %k_end\n\
         \x20 br i1 %has_{m}_next, label %q4_{m}_body, label %q4_{m}_last\n\
         q4_{m}_body:\n"
    );
    emit_q4_wide_gload(out, &format!("bw_{m}"), &format!("%k_{m}_next"), b_chunks, b_is_f32);
    emit_q4_mfma_scheduled(
        out,
        kname,
        &format!("mb_{m}"),
        2,
        2,
        "0",
        &acc_cur,
        &format!("acc_{m}_body_"),
    );
    out.push_str(BARRIER_WG);
    emit_q4_wide_unpack_store(out, kname, &format!("bw_{m}"), b_chunks, b_is_f32);
    out.push_str(BARRIER_WG);
    let _ = write!(
        out,
        "  br label %q4_{m}_latch\n\
         q4_{m}_latch:\n\
         \x20 br label %q4_{m}_hdr, !llvm.loop !0\n\
         q4_{m}_last:\n"
    );
    emit_q4_mfma_scheduled(
        out,
        kname,
        &format!("ml_{m}"),
        2,
        2,
        "0",
        &acc_cur,
        &format!("acc_{m}_last_"),
    );
    let _ = writeln!(out, "  br label %q4_k_done");
    (0..4).map(|s| format!("%acc_{m}_last_{s}")).collect()
}

/// Fused pipelined `128x128x64` (`is_256 = false`, 256 threads, `#6`) or `256x128x64` (`is_256 = true`,
/// 512 threads, `2` B chunks/thread, `#5`) direct `Q4_0 x F32/F16 -> F32/F16` CDNA3/CDNA4 MFMA GEMM.
fn emit_q4_0_wide_mfma_kernel(out: &mut String, kname: &str, is_256: bool) {
    let (bm, m_shift, lds_a_words, lds_b_words, b_chunks, fn_attr, wa_mask, ws_shift, slot_elems) =
        if is_256 {
            (256u32, 8u32, Q4_256_LDS_A_WORDS, Q4_256_LDS_B_WORDS, 2u32, "#5", 3u32, 2u32, 32768u32)
        } else {
            (128u32, 7u32, Q4_128_LDS_BUF_WORDS, Q4_128_LDS_BUF_WORDS, 4u32, "#6", 1u32, 1u32, 16384u32)
        };
    emit_q4_kernel_prelude(out, kname, bm, 128, m_shift, 7, lds_a_words, lds_b_words, fn_attr);
    out.push_str(
        "  %a_row = lshr i32 %tid, 1\n\
         \x20 %a_blk = and i32 %tid, 1\n\
         \x20 %a_row_g = add i32 %row_base, %a_row\n\
         \x20 %a_row_ok = icmp ult i32 %a_row_g, %m\n\
         \x20 %a_row_c = call i32 @llvm.umin.i32(i32 %a_row_g, i32 %m_m1)\n\
         \x20 %a_row_c64 = zext i32 %a_row_c to i64\n\
         \x20 %a_row_boff = mul i64 %a_row_c64, %a_row_stride\n\
         \x20 %a_r_swz = and i32 %a_row, 7\n\
         \x20 %a_lds_r = shl i32 %a_row, 4\n\
         \x20 %a_blk4 = shl i32 %a_blk, 2\n",
    );
    for c_idx in 0..4u32 {
        let _ = write!(
            out,
            "  %a_c16_{c_idx} = or i32 %a_blk4, {c_idx}\n\
             \x20 %a_swz_{c_idx} = xor i32 %a_c16_{c_idx}, %a_r_swz\n\
             \x20 %a_w_{c_idx} = shl i32 %a_swz_{c_idx}, 1\n\
             \x20 %a_lds_idx_{c_idx} = add i32 %a_lds_r, %a_w_{c_idx}\n"
        );
    }
    out.push_str(
        "  %b_r0 = lshr i32 %tid, 3\n\
         \x20 %b_c16 = and i32 %tid, 7\n\
         \x20 %b_k8 = shl i32 %b_c16, 3\n",
    );
    let b_row_step = 128 / b_chunks;
    for c in 0..b_chunks {
        let cr = c * b_row_step;
        let _ = write!(
            out,
            "  %b_lrow_{c} = add i32 %b_r0, {cr}\n\
             \x20 %b_grow_{c} = add i32 %col_base, %b_lrow_{c}\n\
             \x20 %b_cok_{c} = icmp ult i32 %b_grow_{c}, %n\n\
             \x20 %b_crow_{c} = call i32 @llvm.umin.i32(i32 %b_grow_{c}, i32 %n_m1)\n\
             \x20 %b_crow64_{c} = zext i32 %b_crow_{c} to i64\n\
             \x20 %b_roff_{c} = mul i64 %b_crow64_{c}, %ldb64\n\
             \x20 %b_swz_{c} = and i32 %b_lrow_{c}, 7\n\
             \x20 %b_c16_s_{c} = xor i32 %b_c16, %b_swz_{c}\n\
             \x20 %b_w_{c} = shl i32 %b_c16_s_{c}, 1\n\
             \x20 %b_ldsr_{c} = shl i32 %b_lrow_{c}, 4\n\
             \x20 %b_lds_idx_{c} = add i32 %b_ldsr_{c}, %b_w_{c}\n"
        );
    }
    emit_q4_wave_read_coords(out, wa_mask, ws_shift, 6);
    out.push_str(
        "  br i1 %has_k_work, label %q4_k_mode_disp, label %q4_k_done\n\
         q4_k_mode_disp:\n\
         \x20 br i1 %b_f32_flag, label %q4_f32_pro, label %q4_f16_pro\n",
    );
    let accs_f32 = emit_q4_wide_kloop(out, kname, b_chunks, true);
    let accs_f16 = emit_q4_wide_kloop(out, kname, b_chunks, false);
    out.push_str("q4_k_done:\n");
    let mut done_syms = Vec::with_capacity(4);
    for s in 0..4usize {
        let sym = format!("%acc_done_{s}");
        let _ = writeln!(
            out,
            "  {sym} = phi <16 x float> [ zeroinitializer, %q4_setup ], [ {}, %q4_f32_last ], [ {}, %q4_f16_last ]",
            accs_f32[s], accs_f16[s]
        );
        done_syms.push(sym);
    }
    let done_refs: Vec<&str> = done_syms.iter().map(String::as_str).collect();
    emit_q4_splitk_and_epilogue(out, kname, 2, 2, slot_elems, &done_refs);
}

/// Zero-fence Pass-2 reduction kernel (`0 B` LDS, `256` threads) for Q4_0 Split-K (`64x64`, `128x128`, or `256x128`).
/// Shares the exact 15-arg `80`-byte ABI (`%A_q4` = `ws_partial`, `%k` = mode `0:64 / 1:128 / 2:256`, `%C_ptr` at offset 16).
fn emit_q4_0_splitk_reduce_kernel(out: &mut String, kname: &str) {
    let _ = write!(
        out,
        "define amdgpu_kernel void @{kname}(\
           ptr addrspace(1) readonly %A_q4, \
           ptr addrspace(1) readonly %B_ptr, \
           ptr addrspace(1) %C_ptr, \
           i32 %m, i32 %n, i32 %k, i32 %ldb, i32 %ldc, \
           float %alpha, float %beta, i32 %b_is_f32, i32 %out_f32, \
           i32 %split_k, ptr addrspace(1) %ws_partial, ptr addrspace(1) %ws_flags) #0 {{\n\
         entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %bx_raw = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %by_raw = call i32 @llvm.amdgcn.workgroup.id.y()\n\
         \x20 %m_z = icmp eq i32 %m, 0\n\
         \x20 %n_z = icmp eq i32 %n, 0\n\
         \x20 %sk_bad = icmp ule i32 %split_k, 1\n\
         \x20 %mn_z = or i1 %m_z, %n_z\n\
         \x20 %early = or i1 %mn_z, %sk_bad\n\
         \x20 br i1 %early, label %r_exit, label %r_init\n\
         r_exit:\n  ret void\n\
         r_init:\n\
         \x20 %wave = lshr i32 %tid, 6\n\
         \x20 %lane = and i32 %tid, 63\n\
         \x20 %l32 = and i32 %lane, 31\n\
         \x20 %lg = lshr i32 %lane, 5\n\
         \x20 %lg4 = shl i32 %lg, 2\n\
         \x20 %ldc64 = zext i32 %ldc to i64\n\
         \x20 %of32 = icmp ne i32 %out_f32, 0\n\
         \x20 %is_256 = icmp eq i32 %k, 2\n\
         \x20 %is_128 = icmp eq i32 %k, 1\n\
         \x20 %is_wide = or i1 %is_256, %is_128\n\
         \x20 %m_shift_w = select i1 %is_256, i32 8, i32 7\n\
         \x20 %m_shift = select i1 %is_wide, i32 %m_shift_w, i32 6\n\
         \x20 %n_shift = select i1 %is_wide, i32 7, i32 6\n\
         \x20 %bm_m1_w = select i1 %is_256, i32 255, i32 127\n\
         \x20 %bm_m1 = select i1 %is_wide, i32 %bm_m1_w, i32 63\n\
         \x20 %bn_m1 = select i1 %is_wide, i32 127, i32 63\n\
         \x20 %bx_half = lshr i32 %bx_raw, 1\n\
         \x20 %bx_tile = select i1 %is_256, i32 %bx_half, i32 %bx_raw\n\
         \x20 %half_w = and i32 %bx_raw, 1\n\
         \x20 %wa_base = and i32 %wave, 1\n\
         \x20 %ws_base = lshr i32 %wave, 1\n\
         \x20 %wa = select i1 %is_256, i32 %wave, i32 %wa_base\n\
         \x20 %ws = select i1 %is_256, i32 %half_w, i32 %ws_base\n\
         \x20 %wshift = select i1 %is_wide, i32 6, i32 5\n\
         \x20 %tm0 = add i32 %m, %bm_m1\n\
         \x20 %tm = lshr i32 %tm0, %m_shift\n\
         \x20 %tn0 = add i32 %n, %bn_m1\n\
         \x20 %tn = lshr i32 %tn0, %n_shift\n\
         \x20 %bx_ok = icmp ult i32 %bx_tile, %tm\n\
         \x20 %by_ok = icmp ult i32 %by_raw, %tn\n\
         \x20 %tile_ok = and i1 %bx_ok, %by_ok\n\
         \x20 br i1 %tile_ok, label %r_coords, label %r_exit\n\
         r_coords:\n\
         \x20 %tid0 = mul i32 %by_raw, %tm\n\
         \x20 %tile_id = add i32 %tid0, %bx_tile\n\
         \x20 %slot0 = mul i32 %tile_id, %split_k\n\
         \x20 %row_base = shl i32 %bx_tile, %m_shift\n\
         \x20 %col_base = shl i32 %by_raw, %n_shift\n\
         \x20 %wm = shl i32 %wa, %wshift\n\
         \x20 %wn = shl i32 %ws, %wshift\n\
         \x20 %half256 = shl i32 %half_w, 8\n\
         \x20 %tid_256 = or i32 %half256, %tid\n\
         \x20 %tid_wide = select i1 %is_256, i32 %tid_256, i32 %tid\n\
         \x20 %slot_elems_wide = select i1 %is_256, i64 32768, i64 16384\n\
         \x20 br i1 %is_wide, label %rwide_pre, label %r64_pre\n"
    );
    for (mode, m_subs, n_subs, tid_src, slot_expr, tid_shift) in [
        ("r64", 1u32, 1u32, "%tid", "4096", 4u32),
        ("rwide", 2u32, 2u32, "%tid_wide", "%slot_elems_wide", 6u32),
    ] {
        let n_accs = (m_subs * n_subs) as usize;
        let _ = write!(
            out,
            "{mode}_pre:\n\
             \x20 %tid_off_{mode} = shl i32 {tid_src}, {tid_shift}\n\
             \x20 %tid64_{mode} = zext i32 %tid_off_{mode} to i64\n\
             \x20 br label %{mode}_hdr\n\
             {mode}_hdr:\n\
             \x20 %s_{mode} = phi i32 [ 0, %{mode}_pre ], [ %sn_{mode}, %{mode}_latch ]\n"
        );
        for s in 0..n_accs {
            let _ = writeln!(
                out,
                "  %acc_{mode}_{s} = phi <16 x float> [ zeroinitializer, %{mode}_pre ], [ %accn_{mode}_{s}, %{mode}_latch ]"
            );
        }
        let _ = write!(
            out,
            "  %smore_{mode} = icmp ult i32 %s_{mode}, %split_k\n\
             \x20 br i1 %smore_{mode}, label %{mode}_body, label %{mode}_done\n\
             {mode}_body:\n\
             \x20 %slot_{mode} = add i32 %slot0, %s_{mode}\n\
             \x20 %slot64_{mode} = zext i32 %slot_{mode} to i64\n\
             \x20 %sbase_{mode} = mul i64 %slot64_{mode}, {slot_expr}\n\
             \x20 %rbase_{mode} = add i64 %sbase_{mode}, %tid64_{mode}\n"
        );
        for s in 0..n_accs {
            for b in 0..4u32 {
                let off = (s as u32) * 16 + b * 4;
                let _ = write!(
                    out,
                    "  %ri_{mode}_{s}_{b} = add i64 %rbase_{mode}, {off}\n\
                     \x20 %rp_{mode}_{s}_{b} = getelementptr inbounds float, ptr addrspace(1) %A_q4, i64 %ri_{mode}_{s}_{b}\n\
                     \x20 %rv4_{mode}_{s}_{b} = load <4 x float>, ptr addrspace(1) %rp_{mode}_{s}_{b}, align 16\n"
                );
            }
            let _ = write!(
                out,
                "  %rv8lo_{mode}_{s} = shufflevector <4 x float> %rv4_{mode}_{s}_0, <4 x float> %rv4_{mode}_{s}_1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>\n\
                 \x20 %rv8hi_{mode}_{s} = shufflevector <4 x float> %rv4_{mode}_{s}_2, <4 x float> %rv4_{mode}_{s}_3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>\n\
                 \x20 %rv16_{mode}_{s} = shufflevector <8 x float> %rv8lo_{mode}_{s}, <8 x float> %rv8hi_{mode}_{s}, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>\n\
                 \x20 %accn_{mode}_{s} = fadd <16 x float> %acc_{mode}_{s}, %rv16_{mode}_{s}\n"
            );
        }
        let _ = write!(
            out,
            "  %sn_{mode} = add i32 %s_{mode}, 1\n\
             \x20 br label %{mode}_latch\n\
             {mode}_latch:\n\
             \x20 br label %{mode}_hdr\n\
             {mode}_done:\n"
        );
        let fin_syms: Vec<String> = (0..n_accs).map(|s| format!("%acc_{mode}_{s}")).collect();
        emit_q4_epilogue_subtiles(out, mode, "r_exit", m_subs, n_subs, &fin_syms);
    }
    out.push_str("}\n\n");
}

#[cfg(test)]
mod tests {
    #[test]
    fn packed_fp16_q4_0_decode_exact_for_all_nibbles() {
        // Verifies the IEEE-754 binary16 exponent-25 trick used in `emit_q4_unpack_dword_packed`:
        // (0x6400 | nibble) + (-1032.0 [0xE408]) == (nibble - 8) exact for all nibble in 0..16.
        fn f16_bits_to_f32(bits: u16) -> f32 {
            let sign = if (bits & 0x8000) != 0 { -1.0f32 } else { 1.0f32 };
            let exp = ((bits >> 10) & 0x1f) as i32;
            let mant = (bits & 0x03ff) as u32;
            assert!(exp > 0 && exp < 31);
            sign * (2.0f32).powi(exp - 15) * (1.0 + (mant as f32) / 1024.0)
        }
        let m1032 = f16_bits_to_f32(0xE408);
        assert_eq!(m1032, -1032.0);
        for nib in 0u16..16u16 {
            let f = f16_bits_to_f32(0x6400 | nib);
            assert_eq!(f + m1032, (nib as i32 - 8) as f32);
        }
    }

    #[test]
    fn slow_global_to_lds_tail_loops_disable_unrolling() {
        let cfg = super::M8KernelCfg {
            name: "test_k",
            a_elem: super::GlobalElem::F16,
            b_elem: super::GlobalElem::F16,
            mfma: super::MfmaKind::F16,
            is_fp8: false,
            sanitize_fnuz: false,
            bm: 64,
            bn: 64,
            a_chunks: 2,
            b_chunks: 2,
            step_rows: 32,
            m_subtiles: 2,
            n_subtiles: 2,
            acc_slots: 4,
            lds_stride_i64: super::M8_LDS_STRIDE_I64,
        };
        let mut ir = String::new();
        super::emit_slow_global_to_lds(&cfg, &mut ir, "i16", 2, "i16", 2, 8, 3, 5, "%kt0");
        for op in ["a", "b"] {
            assert!(
                ir.contains(&format!("br label %sl_{op}_e_test_k, !llvm.loop !0")),
                "inner tail loop backedge for {op} must attach !llvm.loop !0"
            );
            assert!(
                ir.contains(&format!("br label %sl_{op}_c_test_k, !llvm.loop !0")),
                "outer tail loop backedge for {op} must attach !llvm.loop !0"
            );
        }
    }
}
