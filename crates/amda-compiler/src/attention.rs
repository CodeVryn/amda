//! AMDA FlashAttention-2 IR: CDNA Matrix-Core (MFMA) Prefill & Wave64 Split-KV GQA Decode.
//!
//! Emits hand-scheduled LLVM AMDGPU IR for Grouped-Query Scaled Dot-Product Attention (`Q, K, V -> O`,
//! contiguous `[batch, heads, seq, head_dim]` FP16 tensors with FP32 online-softmax accumulators):
//!
//! * `amda_flash_attn_mfma_f16` — `block = (128, 1, 1)` (2 Wave64s = `BR = 32` query rows/workgroup,
//!   `BC = 16` KV rows/step, `head_dim <= 128`). Computes `S^T = K @ Q^T` via
//!   `v_mfma_f32_16x16x16f16` so `S[i = l16][j = 4*lg + e]` lands directly in the exact MFMA
//!   A-operand lane layout required by `O += P @ V`, keeping `Q` and `O` in registers across the
//!   entire KV sequence with zero `P` LDS traffic and causal tile early-exit.
//! * `amda_flash_attn_decode_f16` — `block = (256, 1, 1)` (16 parallel 16-lane KV groups splitting
//!   `seq_kv` 16-ways inside one workgroup with `<8 x half>` `global_load_dwordx4` HBM bursts,
//!   `ds_swizzle_b32` 16-lane dot-product reductions, and single-barrier LDS log-sum-exp combine)
//!   for short-query / single-token GQA decode (`seq_q <= 4`).

use amda_elf::{IsaTarget, KernelArgMetadata, KernelMetadata, ValueKind};
use std::fmt::Write as _;

/// Text sentinel passed to `cuModuleLoadData` to request the CDNA FlashAttention module.
pub const FLASH_ATTN_MODULE_SENTINEL: &str = "; AMDA_FLASH_ATTN_MODULE";
/// Versioned AOT / artifact-cache key tag for the FlashAttention module.
pub const FLASH_ATTN_AOT_TAG: &[u8] = b"; AMDA_FLASH_ATTN_MODULE v19";
/// Previous embedded AOT tag (`v18`, `gfx1201` BF16 decode).
pub const FLASH_ATTN_PREV_AOT_TAG_V18: &[u8] = b"; AMDA_FLASH_ATTN_MODULE v18";
/// Previous embedded AOT tag (`v17`, legacy `136`-byte `ggml_fattn` ABI).
pub const FLASH_ATTN_PREV_AOT_TAG_V17: &[u8] = b"; AMDA_FLASH_ATTN_MODULE v17";

/// Current AOT / artifact-cache tag for the FlashAttention module.
pub fn flash_attn_aot_tag(_target: IsaTarget) -> &'static [u8] {
    FLASH_ATTN_AOT_TAG
}

/// Ordered AOT lookup tags (current `v19` plus backward-compatible embedded fallbacks).
pub fn flash_attn_fallback_aot_tags(target: IsaTarget) -> &'static [&'static [u8]] {
    if target == IsaTarget::Gfx1201 {
        &[
            FLASH_ATTN_AOT_TAG,
            FLASH_ATTN_PREV_AOT_TAG_V18,
            FLASH_ATTN_PREV_AOT_TAG_V17,
        ]
    } else {
        &[FLASH_ATTN_AOT_TAG, FLASH_ATTN_PREV_AOT_TAG_V17]
    }
}

/// CDNA MFMA prefill FlashAttention-2 kernel name (`grid = (ceil(seq_q / Br), num_heads_q, batch)`).
pub const FLASH_ATTN_MFMA_F16: &str = "amda_flash_attn_mfma_f16";
/// CDNA3/CDNA4 4-wave `Br=64` FlashAttention-2 kernel name (higher CU occupancy on moderate `seq_q`).
pub const FLASH_ATTN_MFMA_F16_BR64: &str = "amda_flash_attn_mfma_f16_br64";
/// CDNA3/CDNA4 8-wave `Br=128` BF16 FlashAttention-2 kernel name.
pub const FLASH_ATTN_MFMA_BF16: &str = "amda_flash_attn_mfma_bf16";
/// CDNA3/CDNA4 8-wave Split-KV Pass-1 FP16 FlashAttention-2 kernel name.
pub const FLASH_ATTN_MFMA_F16_SPLITKV: &str = "amda_flash_attn_mfma_f16_splitkv";
/// CDNA3/CDNA4 8-wave Split-KV Pass-1 BF16 FlashAttention-2 kernel name.
pub const FLASH_ATTN_MFMA_BF16_SPLITKV: &str = "amda_flash_attn_mfma_bf16_splitkv";
/// CDNA3/CDNA4 Split-KV Pass-2 LSE reduction kernel name (`0 B` LDS, `256` threads/WG).
pub const FLASH_ATTN_SPLITKV_REDUCE: &str = "amda_flash_attn_splitkv_reduce";
/// CDNA3/CDNA4 4-wave `Br=64` PagedAttention kernel name (FP16 or OCP E4M3 FP8 KV cache).
pub const FLASH_ATTN_PAGED_F16: &str = "amda_flash_attn_paged_f16";
/// Native CDNA MFMA kernel intercepting `llama.cpp` `flash_attn_tile` (`F32` Q/O, `F16` K/V/mask, GQA).
pub const GGML_FATTN_MFMA_F16: &str = "amda_ggml_fattn_mfma_f16";
/// Native CDNA MFMA kernel intercepting `llama.cpp` `D=256` `flash_attn_tile` (`Br=32, Bc=32`).
pub const GGML_FATTN_MFMA_F16_D256: &str = "amda_ggml_fattn_mfma_f16_d256";
/// Cross-ISA short-query (`Br=1`, `8` KV-groups × `32` lanes) `ggml_fattn` kernel (`D=64, 128, 256`).
pub const GGML_FATTN_F16: &str = "amda_ggml_fattn_f16";
/// Native RDNA3/3.5/4 WMMA kernel intercepting `llama.cpp` `D in {64, 128}` `flash_attn_tile`/`ext_f16` (`Br=32, Bc=16`).
pub const GGML_FATTN_WMMA_F16: &str = "amda_ggml_fattn_wmma_f16";
/// Native RDNA3/3.5/4 WMMA kernel intercepting `llama.cpp` `D=256` `flash_attn_tile`/`ext_f16` (`Br=32, Bc=16`).
pub const GGML_FATTN_WMMA_F16_D256: &str = "amda_ggml_fattn_wmma_f16_d256";
/// CDNA Wave64 split-KV decode FlashAttention-2 kernel name (`grid = (seq_q, num_heads_q, batch)`).
pub const FLASH_ATTN_DECODE_F16: &str = "amda_flash_attn_decode_f16";
/// Short-query split KV kernel with BF16 inputs and output.
pub const FLASH_ATTN_DECODE_BF16: &str = "amda_flash_attn_decode_bf16";
/// Query rows processed per workgroup by RDNA and legacy CDNA2 [`FLASH_ATTN_MFMA_F16`].
pub const FLASH_ATTN_MFMA_BR: u32 = 32;
/// Query rows processed per workgroup by CDNA [`GGML_FATTN_MFMA_F16`] (`Br=64, Bc=64`).
pub const GGML_FATTN_MFMA_BR: u32 = 64;
/// Query rows processed per workgroup by CDNA [`GGML_FATTN_MFMA_F16_D256`] (`Br=32, Bc=32`).
pub const GGML_FATTN_MFMA_D256_BR: u32 = 32;
/// Query rows processed per workgroup by RDNA WMMA [`GGML_FATTN_WMMA_F16`] / [`GGML_FATTN_WMMA_F16_D256`].
pub const GGML_FATTN_WMMA_BR: u32 = 32;
/// Query rows processed per workgroup by CDNA3/4 8-wave [`FLASH_ATTN_MFMA_F16`] / [`FLASH_ATTN_MFMA_BF16`].
pub const FLASH_ATTN_MFMA_BR128: u32 = 128;
/// Query rows processed per workgroup by CDNA3/4 4-wave [`FLASH_ATTN_MFMA_F16_BR64`] / [`FLASH_ATTN_PAGED_F16`].
pub const FLASH_ATTN_MFMA_BR64: u32 = 64;
/// Threads per workgroup for RDNA and legacy CDNA2 [`FLASH_ATTN_MFMA_F16`].
pub const FLASH_ATTN_MFMA_THREADS: u32 = 128;
/// Threads per workgroup for CDNA [`GGML_FATTN_MFMA_F16`] (`4` Wave64s).
pub const GGML_FATTN_MFMA_THREADS: u32 = 256;
/// Threads per workgroup for [`GGML_FATTN_F16`] (`8` KV-groups × `32` lanes).
pub const GGML_FATTN_F16_THREADS: u32 = 256;
/// Threads per workgroup for RDNA WMMA [`GGML_FATTN_WMMA_F16`] (`4` Wave32s).
pub const GGML_FATTN_WMMA_THREADS: u32 = 128;
/// Threads per workgroup for RDNA WMMA [`GGML_FATTN_WMMA_F16_D256`] (`8` Wave32s).
pub const GGML_FATTN_WMMA_D256_THREADS: u32 = 256;
/// Threads per workgroup for M8 4-wave CDNA3/4 `Br=64` & PagedAttention kernels.
pub const FLASH_ATTN_M8_THREADS: u32 = 256;
/// Threads per workgroup for M8 8-wave CDNA3/4 `Br=128` FlashAttention-2 kernels.
pub const FLASH_ATTN_M8_BR128_THREADS: u32 = 512;
/// Threads per workgroup for [`FLASH_ATTN_DECODE_F16`].
pub const FLASH_ATTN_DECODE_THREADS: u32 = 256;
/// Kernarg bytes for 12-argument FlashAttention kernels.
pub const FLASH_ATTN_KERNARG_BYTES: u32 = 64;
/// Kernarg bytes for 14-argument Split-KV Pass-1 FlashAttention kernels.
pub const FLASH_ATTN_SPLITKV_KERNARG_BYTES: u32 = 76;
/// Kernarg bytes for 9-argument Split-KV Pass-2 LSE reduce kernel.
pub const FLASH_ATTN_SPLITKV_REDUCE_KERNARG_BYTES: u32 = 48;
/// Kernarg bytes for [`FLASH_ATTN_PAGED_F16`] (`6` ptrs = 48 B + `11` i32/f32 = 44 B -> `92` B).
pub const FLASH_ATTN_PAGED_KERNARG_BYTES: u32 = 92;
/// Legacy kernarg bytes for pre-`v19` `amda_ggml_fattn_*` AOT kernels (without `sinks_ptr`).
pub const GGML_FATTN_LEGACY_KERNARG_BYTES: u32 = 136;
/// Kernarg bytes for `amda_ggml_fattn_*` (`6` ptrs + `4` `i64`s + `16` `i32`/`f32` = `144` B).
pub const GGML_FATTN_KERNARG_BYTES: u32 = 144;
/// LDS bytes for M8 4-wave CDNA3/4 `Br=64` & PagedAttention (`16 KiB lds_k + 16 KiB lds_vt`).
pub const FLASH_ATTN_M8_LDS_BYTES: u32 = 32768;
/// LDS bytes for M8 8-wave CDNA3/4 `Br=128` double-buffered FA2 (`32 KiB lds_k[2] + 32 KiB lds_vt[2]`).
pub const FLASH_ATTN_M8_BR128_LDS_BYTES: u32 = 65536;
/// LDS bytes for CDNA `ggml_fattn` (`16 KiB lds_k + 16 KiB lds_vt`, `Br=64, Bc=64`).
pub const GGML_FATTN_MFMA_LDS_BYTES: u32 = 32768;
/// LDS bytes for CDNA `D=256` `ggml_fattn` (`16,896` B `lds_k` + `18,432` B `lds_vt` + `8,192` B `lds_s`).
pub const GGML_FATTN_MFMA_D256_LDS_BYTES: u32 = 16896 + 18432 + 8192;
/// LDS bytes for cross-ISA [`GGML_FATTN_F16`] (`32 B lds_m + 32 B lds_l + 8,192 B lds_o`).
pub const GGML_FATTN_F16_LDS_BYTES: u32 = 32 + 32 + 8192;
/// LDS bytes for RDNA WMMA [`GGML_FATTN_WMMA_F16`] (`17,792` B).
pub const GGML_FATTN_WMMA_LDS_BYTES: u32 = 8448 + 4224 + 5120;
/// LDS bytes for RDNA WMMA [`GGML_FATTN_WMMA_F16_D256`] (`35,584` B).
pub const GGML_FATTN_WMMA_D256_LDS_BYTES: u32 = 16896 + 8448 + 10240;
/// LDS bytes for legacy `Br=32` CDNA [`FLASH_ATTN_MFMA_F16`].
pub const FLASH_ATTN_MFMA_LDS_BYTES: u32 = 4224 + 5120 + 256 + 256 + 128;
/// LDS bytes for RDNA3/3.5/4 Wave32 WMMA [`FLASH_ATTN_MFMA_F16`]:
/// `lds_q` (`[4224 x half]` = 8448 B) + `lds_k` (`[2112 x half]` = 4224 B) +
/// `lds_vt` (`[2560 x half]` = 5120 B) = 17,792 B.
pub const FLASH_ATTN_WMMA_LDS_BYTES: u32 = 8448 + 4224 + 5120;
/// LDS bytes for [`FLASH_ATTN_DECODE_F16`]:
/// `lds_m` (`[16 x float]` = 64 B) + `lds_l` (`[16 x float]` = 64 B) +
/// `lds_o` (`[2048 x float]` = 8192 B) = 8,320 B.
pub const FLASH_ATTN_DECODE_LDS_BYTES: u32 = 64 + 64 + 8192;

/// Returns `true` when `data` (optionally NUL terminated) is a FlashAttention module request.
pub fn is_flash_attn_module_request(data: &[u8]) -> bool {
    let trimmed = data
        .iter()
        .position(|b| !b.is_ascii_whitespace())
        .map_or(&data[..0], |start| &data[start..]);
    trimmed.starts_with(FLASH_ATTN_MODULE_SENTINEL.as_bytes())
}

/// Shared 12-argument ABI for CDNA and PTX FlashAttention kernels.
pub fn flash_attn_kernel_args() -> Vec<KernelArgMetadata> {
    const ARGS: [(&str, u32, u32, bool); 12] = [
        ("Q_ptr", 0, 8, true),
        ("K_ptr", 8, 8, true),
        ("V_ptr", 16, 8, true),
        ("O_ptr", 24, 8, true),
        ("num_heads_q", 32, 4, false),
        ("num_heads_kv", 36, 4, false),
        ("seq_q", 40, 4, false),
        ("seq_kv", 44, 4, false),
        ("head_dim", 48, 4, false),
        ("scale", 52, 4, false),
        ("causal", 56, 4, false),
        ("q_offset", 60, 4, false),
    ];
    ARGS.iter()
        .map(|&(name, offset, size, ptr)| KernelArgMetadata {
            name: name.to_owned(),
            offset,
            size,
            value_kind: if ptr {
                ValueKind::GlobalBuffer
            } else {
                ValueKind::ByValue
            },
        })
        .collect()
}

/// Argument metadata for `amda_ggml_fattn_*` (`144` bytes total, `sinks_ptr` at `136..144`).
pub fn ggml_fattn_kernel_args() -> Vec<KernelArgMetadata> {
    const ARGS: [(&str, u32, u32, bool); 26] = [
        ("Q_ptr", 0, 8, true),
        ("K_ptr", 8, 8, true),
        ("V_ptr", 16, 8, true),
        ("mask_ptr", 24, 8, true),
        ("O_ptr", 32, 8, true),
        ("k_s3", 40, 8, false),
        ("v_s3", 48, 8, false),
        ("m_s2", 56, 8, false),
        ("m_s3", 64, 8, false),
        ("nh_q", 72, 4, false),
        ("nh_kv", 76, 4, false),
        ("seq_q", 80, 4, false),
        ("seq_kv", 84, 4, false),
        ("d", 88, 4, false),
        ("scale", 92, 4, false),
        ("q_s1", 96, 4, false),
        ("q_s2", 100, 4, false),
        ("q_s3", 104, 4, false),
        ("k_s1", 108, 4, false),
        ("k_s2", 112, 4, false),
        ("v_s1", 116, 4, false),
        ("v_s2", 120, 4, false),
        ("m_ne2", 124, 4, false),
        ("m_ne3", 128, 4, false),
        ("m_s1", 132, 4, false),
        ("sinks_ptr", 136, 8, true),
    ];
    ARGS.iter()
        .map(|&(name, offset, size, ptr)| KernelArgMetadata {
            name: name.to_owned(),
            offset,
            size,
            value_kind: if ptr {
                ValueKind::GlobalBuffer
            } else {
                ValueKind::ByValue
            },
        })
        .collect()
}

/// Parsed upstream `llama.cpp` `flash_attn_tile` template specialization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParsedGgmlFattnTileSymbol {
    /// Head dimension (`64` or `128`).
    pub dkq: u32,
    /// Value head dimension (`64` or `128`).
    pub dv: u32,
    /// Query columns per threadblock (`ncols1 * ncols2`).
    pub ncols1: u32,
    pub ncols2: u32,
}

/// Decoded native AMDA FlashAttention launch parameters extracted from `flash_attn_tile`.
#[derive(Debug, Clone)]
pub struct DecodedGgmlFattnLaunch {
    /// Grid dimensions `[ceil(seq_q / 32), nh_q, batch]`.
    pub grid_dim: [u32; 3],
    /// Workgroup block `[128, 1, 1]`.
    pub block_dim: [u32; 3],
    /// Destination pointer from `flash_attn_tile` (`KQV->data` when single-block, `VKQ_parts` when split-KV).
    pub dst_ptr: u64,
    /// Split-KV metadata pointer (`dst_meta_ptr`), used to match & finalize `flash_attn_combine_results`.
    pub dst_meta_ptr: u64,
    /// Head dimension (`64`, `128`, or `256`).
    pub head_dim: u32,
    /// Query sequence length (`>= 1`).
    pub seq_q: u32,
    /// `true` when `sinks_ptr != 0`.
    pub has_sinks: bool,
    /// Packed `144`-byte native kernarg buffer for `amda_ggml_fattn_*`.
    pub kernarg: [u8; GGML_FATTN_KERNARG_BYTES as usize],
}

fn read_le_u32(buf: &[u8], off: usize) -> Option<u32> {
    let bytes: [u8; 4] = buf.get(off..off + 4)?.try_into().ok()?;
    Some(u32::from_le_bytes(bytes))
}

fn read_le_i32(buf: &[u8], off: usize) -> Option<i32> {
    Some(read_le_u32(buf, off)? as i32)
}

fn read_le_u64(buf: &[u8], off: usize) -> Option<u64> {
    let bytes: [u8; 8] = buf.get(off..off + 8)?.try_into().ok()?;
    Some(u64::from_le_bytes(bytes))
}

fn read_le_i64(buf: &[u8], off: usize) -> Option<i64> {
    Some(read_le_u64(buf, off)? as i64)
}

/// Parses upstream `flash_attn_tile` (`F32` Q/O, `F16` K/V/mask, `DKQ=DV in {64, 128}`).
pub fn parse_ggml_fattn_tile_symbol(
    name: &str,
    meta: &KernelMetadata,
) -> Option<ParsedGgmlFattnTileSymbol> {
    crate::ggml_fingerprint::fingerprint_ggml_fattn_tile(name, meta, None)
}

/// Returns `true` for upstream `flash_attn_ext_f16` (stream-K MMA kernel sharing the 39-arg
/// `flash_attn_tile` layout).
pub fn is_ggml_fattn_stream_k_symbol(name: &str, meta: &KernelMetadata) -> bool {
    crate::ggml_fingerprint::parse_itanium_template(name)
        .is_some_and(|info| info.base_name == "flash_attn_ext_f16")
        && parse_ggml_fattn_tile_symbol(name, meta).is_some()
}

/// Returns `true` for upstream `flash_attn_stream_k_fixup_{uniform,general}`.
pub fn is_ggml_fattn_stream_k_fixup_symbol(name: &str, meta: &KernelMetadata) -> bool {
    let Some(info) = crate::ggml_fingerprint::parse_itanium_template(name) else {
        return false;
    };
    let a = &meta.args;
    match info.base_name.as_str() {
        "flash_attn_stream_k_fixup_uniform" => {
            a.len() == 11
                && a[0].size == 8
                && a[1].size == 8
                && a[2..8].iter().all(|x| x.size == 4)
                && a[8..11].iter().all(|x| x.size == 12)
        }
        "flash_attn_stream_k_fixup_general" => {
            a.len() == 10
                && a[0].size == 8
                && a[1].size == 8
                && a[2..6].iter().all(|x| x.size == 4)
                && a[6..10].iter().all(|x| x.size == 12)
        }
        _ => false,
    }
}

/// Extracts `(dst_ptr, dst_fixup_ptr)` from `flash_attn_stream_k_fixup_{uniform,general}`.
pub fn decode_ggml_fattn_stream_k_fixup_ptrs(
    meta: &KernelMetadata,
    ptx_kernargs: &[u8],
) -> Option<(u64, u64)> {
    if meta.args.len() < 2 {
        return None;
    }
    let dst = read_le_u64(ptx_kernargs, meta.args[0].offset as usize)?;
    let fixup = read_le_u64(ptx_kernargs, meta.args[1].offset as usize)?;
    Some((dst, fixup))
}

/// Returns `true` for upstream `flash_attn_combine_resultsILi{64,128,256}EE...` (`4` args).
pub fn is_ggml_fattn_combine_symbol(name: &str, meta: &KernelMetadata) -> bool {
    (name.starts_with("_Z26flash_attn_combine_resultsILi64EE")
        || name.starts_with("_Z26flash_attn_combine_resultsILi128EE")
        || name.starts_with("_Z26flash_attn_combine_resultsILi256EE"))
        && meta.args.len() == 4
        && meta.args[0].size == 8
        && meta.args[1].size == 8
        && meta.args[2].size == 8
}

/// Extracts `(vkq_parts_ptr, vkq_meta_ptr, dst_ptr)` from `flash_attn_combine_results`.
pub fn decode_ggml_fattn_combine_ptrs(
    meta: &KernelMetadata,
    ptx_kernargs: &[u8],
) -> Option<(u64, u64, u64)> {
    if meta.args.len() < 3 {
        return None;
    }
    let parts = read_le_u64(ptx_kernargs, meta.args[0].offset as usize)?;
    let meta_ptr = read_le_u64(ptx_kernargs, meta.args[1].offset as usize)?;
    let dst = read_le_u64(ptx_kernargs, meta.args[2].offset as usize)?;
    Some((parts, meta_ptr, dst))
}

/// Overwrites `O_ptr` (`offset 32..40`) inside a packed [`GGML_FATTN_KERNARG_BYTES`] buffer.
pub fn patch_ggml_fattn_dst_ptr(ka: &mut [u8; GGML_FATTN_KERNARG_BYTES as usize], dst_ptr: u64) {
    ka[32..40].copy_from_slice(&dst_ptr.to_le_bytes());
}

/// Returns `true` when an upstream 10-arg `flash_attn_ext_f16` (`arg[5]`) or
/// `flash_attn_tile` (`arg[9]`) specialization disables `fattn_bias_indexed` at compile time,
/// in which case `param_38` is never read by the kernel PTX.
fn fattn_bias_indexed_disabled_at_compile_time(name: &str) -> bool {
    let Some(info) = crate::ggml_fingerprint::parse_itanium_template(name) else {
        return false;
    };
    if info.base_name == "flash_attn_ext_f16"
        && info.template_args.len() >= 10
        && info.template_args[7].as_bool().is_some()
    {
        return info.template_args[5].as_bool() == Some(false);
    }
    if info.base_name == "flash_attn_tile" && info.template_args.len() >= 10 {
        return info.template_args[9].as_bool() == Some(false);
    }
    false
}

/// Decodes and validates an upstream `flash_attn_tile` launch into [`GGML_FATTN_MFMA_F16`].
pub fn decode_ggml_fattn_tile_launch(
    parsed: ParsedGgmlFattnTileSymbol,
    meta: &KernelMetadata,
    ptx_kernargs: &[u8],
) -> Option<DecodedGgmlFattnLaunch> {
    let a = &meta.args;
    if a.len() != 39 {
        return None;
    }
    let q_ptr = read_le_u64(ptx_kernargs, a[0].offset as usize)?;
    let k_ptr = read_le_u64(ptx_kernargs, a[1].offset as usize)?;
    let v_ptr = read_le_u64(ptx_kernargs, a[2].offset as usize)?;
    let mask_ptr = read_le_u64(ptx_kernargs, a[3].offset as usize)?;
    let sinks_ptr = read_le_u64(ptx_kernargs, a[4].offset as usize)?;
    let kv_rows_ptr = read_le_u64(ptx_kernargs, a[6].offset as usize)?;
    let dst_ptr = read_le_u64(ptx_kernargs, a[7].offset as usize)?;
    let dst_meta_ptr = read_le_u64(ptx_kernargs, a[8].offset as usize)?;

    let scale = f32::from_bits(read_le_u32(ptx_kernargs, a[9].offset as usize)?);
    let max_bias = f32::from_bits(read_le_u32(ptx_kernargs, a[10].offset as usize)?);
    let logit_softcap = f32::from_bits(read_le_u32(ptx_kernargs, a[14].offset as usize)?);

    let ne00 = read_le_i32(ptx_kernargs, a[15].offset as usize)?;
    let seq_q = read_le_u32(ptx_kernargs, a[16].offset as usize + 8)?;
    let nh_q = read_le_i32(ptx_kernargs, a[17].offset as usize)?;
    let batch = read_le_i32(ptx_kernargs, a[18].offset as usize)?;
    let q_s1_f2 = read_le_i32(ptx_kernargs, a[19].offset as usize)?;
    let q_s2_f2 = read_le_i32(ptx_kernargs, a[20].offset as usize)?;
    let q_s3_f2 = read_le_i32(ptx_kernargs, a[21].offset as usize)?;

    let ne10 = read_le_i32(ptx_kernargs, a[22].offset as usize)?;
    let seq_kv = read_le_i32(ptx_kernargs, a[23].offset as usize)?;
    let nh_kv = read_le_i32(ptx_kernargs, a[24].offset as usize)?;
    let k_s1_h2 = read_le_i32(ptx_kernargs, a[26].offset as usize)?;
    let k_s2_h2 = read_le_i32(ptx_kernargs, a[27].offset as usize)?;
    let k_s3_h2 = read_le_i64(ptx_kernargs, a[28].offset as usize)?;
    let v_s1_h2 = read_le_i32(ptx_kernargs, a[29].offset as usize)?;
    let v_s2_h2 = read_le_i32(ptx_kernargs, a[30].offset as usize)?;
    let v_s3_h2 = read_le_i64(ptx_kernargs, a[31].offset as usize)?;

    let m_ne2 = read_le_i32(ptx_kernargs, a[33].offset as usize)?;
    let m_ne3 = read_le_i32(ptx_kernargs, a[34].offset as usize)?;
    let m_s1 = read_le_i32(ptx_kernargs, a[35].offset as usize)?;
    let m_s2 = read_le_i64(ptx_kernargs, a[36].offset as usize)?;
    let m_s3 = read_le_i64(ptx_kernargs, a[37].offset as usize)?;
    let bias_ptr = if fattn_bias_indexed_disabled_at_compile_time(&meta.name) {
        0
    } else if a[38].size >= 8 {
        read_le_u64(ptx_kernargs, a[38].offset as usize)?
    } else {
        0
    };

    if q_ptr == 0
        || k_ptr == 0
        || v_ptr == 0
        || dst_ptr == 0
        || bias_ptr != 0
        || kv_rows_ptr != 0
        || max_bias != 0.0
        || logit_softcap != 0.0
        || seq_q == 0
        || seq_kv <= 0
        || nh_q <= 0
        || nh_kv <= 0
        || nh_q % nh_kv != 0
        || batch <= 0
        || ne00 != parsed.dkq as i32
        || ne10 != parsed.dkq as i32
    {
        return None;
    }

    let q_s1 = q_s1_f2.checked_mul(2)?;
    let q_s2 = q_s2_f2.checked_mul(2)?;
    let q_s3 = q_s3_f2.checked_mul(2)?;
    let k_s1 = k_s1_h2.checked_mul(2)?;
    let k_s2 = k_s2_h2.checked_mul(2)?;
    let k_s3 = k_s3_h2.checked_mul(2)?;
    let v_s1 = v_s1_h2.checked_mul(2)?;
    let v_s2 = v_s2_h2.checked_mul(2)?;
    let v_s3 = v_s3_h2.checked_mul(2)?;

    let mut ka = [0u8; GGML_FATTN_KERNARG_BYTES as usize];
    ka[0..8].copy_from_slice(&q_ptr.to_le_bytes());
    ka[8..16].copy_from_slice(&k_ptr.to_le_bytes());
    ka[16..24].copy_from_slice(&v_ptr.to_le_bytes());
    ka[24..32].copy_from_slice(&mask_ptr.to_le_bytes());
    ka[32..40].copy_from_slice(&dst_ptr.to_le_bytes());
    ka[40..48].copy_from_slice(&k_s3.to_le_bytes());
    ka[48..56].copy_from_slice(&v_s3.to_le_bytes());
    ka[56..64].copy_from_slice(&m_s2.to_le_bytes());
    ka[64..72].copy_from_slice(&m_s3.to_le_bytes());
    ka[72..76].copy_from_slice(&(nh_q as u32).to_le_bytes());
    ka[76..80].copy_from_slice(&(nh_kv as u32).to_le_bytes());
    ka[80..84].copy_from_slice(&seq_q.to_le_bytes());
    ka[84..88].copy_from_slice(&(seq_kv as u32).to_le_bytes());
    ka[88..92].copy_from_slice(&parsed.dkq.to_le_bytes());
    ka[92..96].copy_from_slice(&scale.to_bits().to_le_bytes());
    ka[96..100].copy_from_slice(&q_s1.to_le_bytes());
    ka[100..104].copy_from_slice(&q_s2.to_le_bytes());
    ka[104..108].copy_from_slice(&q_s3.to_le_bytes());
    ka[108..112].copy_from_slice(&k_s1.to_le_bytes());
    ka[112..116].copy_from_slice(&k_s2.to_le_bytes());
    ka[116..120].copy_from_slice(&v_s1.to_le_bytes());
    ka[120..124].copy_from_slice(&v_s2.to_le_bytes());
    ka[124..128].copy_from_slice(&m_ne2.to_le_bytes());
    ka[128..132].copy_from_slice(&m_ne3.to_le_bytes());
    ka[132..136].copy_from_slice(&m_s1.to_le_bytes());
    ka[136..144].copy_from_slice(&sinks_ptr.to_le_bytes());

    let br = if parsed.dkq == 256 {
        GGML_FATTN_MFMA_D256_BR
    } else {
        GGML_FATTN_MFMA_BR
    };
    Some(DecodedGgmlFattnLaunch {
        grid_dim: [seq_q.div_ceil(br), nh_q as u32, batch as u32],
        block_dim: [GGML_FATTN_MFMA_THREADS, 1, 1],
        dst_ptr,
        dst_meta_ptr,
        head_dim: parsed.dkq,
        seq_q,
        has_sinks: sinks_ptr != 0,
        kernarg: ka,
    })
}

/// 17-argument ABI (`92` bytes) for [`FLASH_ATTN_PAGED_F16`].
pub fn flash_attn_paged_kernel_args() -> Vec<KernelArgMetadata> {
    const ARGS: [(&str, u32, u32, bool); 17] = [
        ("Q_ptr", 0, 8, true),
        ("K_cache", 8, 8, true),
        ("V_cache", 16, 8, true),
        ("O_ptr", 24, 8, true),
        ("block_tables", 32, 8, true),
        ("context_lens", 40, 8, true),
        ("nh_q", 48, 4, false),
        ("nh_kv", 52, 4, false),
        ("seq_q", 56, 4, false),
        ("head_dim", 60, 4, false),
        ("block_size", 64, 4, false),
        ("max_blocks_per_seq", 68, 4, false),
        ("scale", 72, 4, false),
        ("causal", 76, 4, false),
        ("kv_is_fp8", 80, 4, false),
        ("k_scale", 84, 4, false),
        ("v_scale", 88, 4, false),
    ];
    ARGS.iter()
        .map(|&(name, offset, size, ptr)| KernelArgMetadata {
            name: name.to_owned(),
            offset,
            size,
            value_kind: if ptr {
                ValueKind::GlobalBuffer
            } else {
                ValueKind::ByValue
            },
        })
        .collect()
}

/// 14-argument ABI (`76` bytes) for Split-KV Pass-1 FlashAttention kernels.
pub fn flash_attn_splitkv_kernel_args() -> Vec<KernelArgMetadata> {
    const ARGS: [(&str, u32, u32, bool); 14] = [
        ("Q_ptr", 0, 8, true),
        ("K_ptr", 8, 8, true),
        ("V_ptr", 16, 8, true),
        ("ws_o", 24, 8, true),
        ("ws_ml", 32, 8, true),
        ("num_heads_q", 40, 4, false),
        ("num_heads_kv", 44, 4, false),
        ("seq_q", 48, 4, false),
        ("seq_kv", 52, 4, false),
        ("head_dim", 56, 4, false),
        ("scale", 60, 4, false),
        ("causal", 64, 4, false),
        ("q_offset", 68, 4, false),
        ("split_kv", 72, 4, false),
    ];
    ARGS.iter()
        .map(|&(name, offset, size, ptr)| KernelArgMetadata {
            name: name.to_owned(),
            offset,
            size,
            value_kind: if ptr {
                ValueKind::GlobalBuffer
            } else {
                ValueKind::ByValue
            },
        })
        .collect()
}

/// 9-argument ABI (`48` bytes) for [`FLASH_ATTN_SPLITKV_REDUCE`].
pub fn flash_attn_splitkv_reduce_kernel_args() -> Vec<KernelArgMetadata> {
    const ARGS: [(&str, u32, u32, bool); 9] = [
        ("ws_o", 0, 8, true),
        ("ws_ml", 8, 8, true),
        ("O_ptr", 16, 8, true),
        ("num_heads_q", 24, 4, false),
        ("seq_q", 28, 4, false),
        ("head_dim", 32, 4, false),
        ("batch_size", 36, 4, false),
        ("split_kv", 40, 4, false),
        ("is_bf16", 44, 4, false),
    ];
    ARGS.iter()
        .map(|&(name, offset, size, ptr)| KernelArgMetadata {
            name: name.to_owned(),
            offset,
            size,
            value_kind: if ptr {
                ValueKind::GlobalBuffer
            } else {
                ValueKind::ByValue
            },
        })
        .collect()
}

/// Ordered metadata list for kernels emitted by [`emit_flash_attn_module_llvm_ir`] on Wave64 CDNA.
pub fn flash_attn_module_kernel_metadata_list() -> Vec<KernelMetadata> {
    flash_attn_module_kernel_metadata_list_for_target(IsaTarget::Gfx942)
}

/// Ordered metadata list for kernels emitted by [`emit_flash_attn_module_llvm_ir`] on `target`.
pub fn flash_attn_module_kernel_metadata_list_for_target(target: IsaTarget) -> Vec<KernelMetadata> {
    let wf = target.native_wave_size();
    let is_m8 = crate::tile_m8::tile_pingpong_supported(target);
    let (prefill_lds, prefill_threads) = if crate::tile::tile_wmma_supported(target) {
        (FLASH_ATTN_WMMA_LDS_BYTES, FLASH_ATTN_MFMA_THREADS)
    } else if is_m8 {
        (FLASH_ATTN_M8_BR128_LDS_BYTES, FLASH_ATTN_M8_BR128_THREADS)
    } else {
        (FLASH_ATTN_MFMA_LDS_BYTES, FLASH_ATTN_MFMA_THREADS)
    };
    let mut out_metas = Vec::new();
    if crate::tile::tile_mfma_supported(target) || crate::tile::tile_wmma_supported(target) {
        out_metas.push(KernelMetadata {
            name: FLASH_ATTN_MFMA_F16.to_owned(),
            symbol: format!("{FLASH_ATTN_MFMA_F16}.kd"),
            kernarg_segment_size: FLASH_ATTN_KERNARG_BYTES,
            group_segment_fixed_size: prefill_lds,
            private_segment_fixed_size: 0,
            wavefront_size: wf,
            max_flat_workgroup_size: prefill_threads,
            args: flash_attn_kernel_args(),
        });
    }
    out_metas.push(KernelMetadata {
        name: FLASH_ATTN_DECODE_F16.to_owned(),
        symbol: format!("{FLASH_ATTN_DECODE_F16}.kd"),
        kernarg_segment_size: FLASH_ATTN_KERNARG_BYTES,
        group_segment_fixed_size: FLASH_ATTN_DECODE_LDS_BYTES,
        private_segment_fixed_size: 0,
        wavefront_size: wf,
        max_flat_workgroup_size: FLASH_ATTN_DECODE_THREADS,
        args: flash_attn_kernel_args(),
    });
    if crate::tile::tile_wmma_supported(target) {
        out_metas.push(KernelMetadata {
            name: FLASH_ATTN_MFMA_BF16.to_owned(),
            symbol: format!("{FLASH_ATTN_MFMA_BF16}.kd"),
            kernarg_segment_size: FLASH_ATTN_KERNARG_BYTES,
            group_segment_fixed_size: FLASH_ATTN_WMMA_LDS_BYTES,
            private_segment_fixed_size: 0,
            wavefront_size: wf,
            max_flat_workgroup_size: FLASH_ATTN_MFMA_THREADS,
            args: flash_attn_kernel_args(),
        });
    }
    if target == IsaTarget::Gfx1201 {
        out_metas.push(KernelMetadata {
            name: FLASH_ATTN_DECODE_BF16.to_owned(),
            symbol: format!("{FLASH_ATTN_DECODE_BF16}.kd"),
            kernarg_segment_size: FLASH_ATTN_KERNARG_BYTES,
            group_segment_fixed_size: FLASH_ATTN_DECODE_LDS_BYTES,
            private_segment_fixed_size: 0,
            wavefront_size: wf,
            max_flat_workgroup_size: FLASH_ATTN_DECODE_THREADS,
            args: flash_attn_kernel_args(),
        });
    }
    if crate::tile::tile_mfma_supported(target) {
        out_metas.push(KernelMetadata {
            name: GGML_FATTN_MFMA_F16.to_owned(),
            symbol: format!("{GGML_FATTN_MFMA_F16}.kd"),
            kernarg_segment_size: GGML_FATTN_KERNARG_BYTES,
            group_segment_fixed_size: GGML_FATTN_MFMA_LDS_BYTES,
            private_segment_fixed_size: 0,
            wavefront_size: wf,
            max_flat_workgroup_size: GGML_FATTN_MFMA_THREADS,
            args: ggml_fattn_kernel_args(),
        });
        out_metas.push(KernelMetadata {
            name: GGML_FATTN_MFMA_F16_D256.to_owned(),
            symbol: format!("{GGML_FATTN_MFMA_F16_D256}.kd"),
            kernarg_segment_size: GGML_FATTN_KERNARG_BYTES,
            group_segment_fixed_size: GGML_FATTN_MFMA_D256_LDS_BYTES,
            private_segment_fixed_size: 0,
            wavefront_size: wf,
            max_flat_workgroup_size: GGML_FATTN_MFMA_THREADS,
            args: ggml_fattn_kernel_args(),
        });
    }
    if is_m8 {
        out_metas.push(KernelMetadata {
            name: FLASH_ATTN_MFMA_F16_BR64.to_owned(),
            symbol: format!("{FLASH_ATTN_MFMA_F16_BR64}.kd"),
            kernarg_segment_size: FLASH_ATTN_KERNARG_BYTES,
            group_segment_fixed_size: FLASH_ATTN_M8_LDS_BYTES,
            private_segment_fixed_size: 0,
            wavefront_size: wf,
            max_flat_workgroup_size: FLASH_ATTN_M8_THREADS,
            args: flash_attn_kernel_args(),
        });
        out_metas.push(KernelMetadata {
            name: FLASH_ATTN_MFMA_BF16.to_owned(),
            symbol: format!("{FLASH_ATTN_MFMA_BF16}.kd"),
            kernarg_segment_size: FLASH_ATTN_KERNARG_BYTES,
            group_segment_fixed_size: FLASH_ATTN_M8_BR128_LDS_BYTES,
            private_segment_fixed_size: 0,
            wavefront_size: wf,
            max_flat_workgroup_size: FLASH_ATTN_M8_BR128_THREADS,
            args: flash_attn_kernel_args(),
        });
        out_metas.push(KernelMetadata {
            name: FLASH_ATTN_PAGED_F16.to_owned(),
            symbol: format!("{FLASH_ATTN_PAGED_F16}.kd"),
            kernarg_segment_size: FLASH_ATTN_PAGED_KERNARG_BYTES,
            group_segment_fixed_size: FLASH_ATTN_M8_LDS_BYTES,
            private_segment_fixed_size: 0,
            wavefront_size: wf,
            max_flat_workgroup_size: FLASH_ATTN_M8_THREADS,
            args: flash_attn_paged_kernel_args(),
        });
        for name in [FLASH_ATTN_MFMA_F16_SPLITKV, FLASH_ATTN_MFMA_BF16_SPLITKV] {
            out_metas.push(KernelMetadata {
                name: name.to_owned(),
                symbol: format!("{name}.kd"),
                kernarg_segment_size: FLASH_ATTN_SPLITKV_KERNARG_BYTES,
                group_segment_fixed_size: FLASH_ATTN_M8_BR128_LDS_BYTES,
                private_segment_fixed_size: 0,
                wavefront_size: wf,
                max_flat_workgroup_size: FLASH_ATTN_M8_BR128_THREADS,
                args: flash_attn_splitkv_kernel_args(),
            });
        }
        out_metas.push(KernelMetadata {
            name: FLASH_ATTN_SPLITKV_REDUCE.to_owned(),
            symbol: format!("{FLASH_ATTN_SPLITKV_REDUCE}.kd"),
            kernarg_segment_size: FLASH_ATTN_SPLITKV_REDUCE_KERNARG_BYTES,
            group_segment_fixed_size: 0,
            private_segment_fixed_size: 0,
            wavefront_size: wf,
            max_flat_workgroup_size: FLASH_ATTN_DECODE_THREADS,
            args: flash_attn_splitkv_reduce_kernel_args(),
        });
    }
    if crate::tile::tile_wmma_supported(target) {
        out_metas.push(KernelMetadata {
            name: GGML_FATTN_WMMA_F16.to_owned(),
            symbol: format!("{GGML_FATTN_WMMA_F16}.kd"),
            kernarg_segment_size: GGML_FATTN_KERNARG_BYTES,
            group_segment_fixed_size: GGML_FATTN_WMMA_LDS_BYTES,
            private_segment_fixed_size: 0,
            wavefront_size: wf,
            max_flat_workgroup_size: GGML_FATTN_WMMA_THREADS,
            args: ggml_fattn_kernel_args(),
        });
        out_metas.push(KernelMetadata {
            name: GGML_FATTN_WMMA_F16_D256.to_owned(),
            symbol: format!("{GGML_FATTN_WMMA_F16_D256}.kd"),
            kernarg_segment_size: GGML_FATTN_KERNARG_BYTES,
            group_segment_fixed_size: GGML_FATTN_WMMA_D256_LDS_BYTES,
            private_segment_fixed_size: 0,
            wavefront_size: wf,
            max_flat_workgroup_size: GGML_FATTN_WMMA_D256_THREADS,
            args: ggml_fattn_kernel_args(),
        });
    }
    out_metas.push(KernelMetadata {
        name: GGML_FATTN_F16.to_owned(),
        symbol: format!("{GGML_FATTN_F16}.kd"),
        kernarg_segment_size: GGML_FATTN_KERNARG_BYTES,
        group_segment_fixed_size: GGML_FATTN_F16_LDS_BYTES,
        private_segment_fixed_size: 0,
        wavefront_size: wf,
        max_flat_workgroup_size: GGML_FATTN_F16_THREADS,
        args: ggml_fattn_kernel_args(),
    });
    out_metas
}

const ATTN_DATALAYOUT: &str = "e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-p8:128:128:128:48-p9:192:256:256:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9";

/// Emits the FlashAttention-2 LLVM module (`MFMA` on CDNA, `WMMA` on RDNA3/3.5/4,
/// and cross-ISA `amda_ggml_fattn_f16` + `amda_flash_attn_decode_f16` on all supported targets
/// including `gfx1030`).
pub fn emit_flash_attn_module_llvm_ir(target: IsaTarget) -> Option<String> {
    emit_flash_attn_module_llvm_ir_for_abi(target, Some(crate::tile::Bf16OperandAbi::I16))
}

/// Emits the Matrix-Core FlashAttention-2 LLVM module with explicit `bf16` MFMA operand ABI.
pub fn emit_flash_attn_module_llvm_ir_for_abi(
    target: IsaTarget,
    bf16: Option<crate::tile::Bf16OperandAbi>,
) -> Option<String> {
    let is_cdna = crate::tile::tile_mfma_supported(target);
    let is_wmma = crate::tile::tile_wmma_supported(target);
    if !is_cdna && !is_wmma && target != IsaTarget::Gfx1030 {
        return None;
    }
    let is_m8 = crate::tile_m8::tile_pingpong_supported(target);
    let is_gfx12 = target.is_gfx12_family();
    let mut out = String::with_capacity(512 * 1024);
    let _ = writeln!(out, "; ModuleID = 'amda_flash_attn'");
    let _ = writeln!(out, "target datalayout = \"{ATTN_DATALAYOUT}\"");
    let _ = writeln!(out, "target triple = \"amdgcn-amd-amdhsa\"\n");
    out.push_str(
        "declare i32 @llvm.amdgcn.workitem.id.x() #2\n\
         declare i32 @llvm.amdgcn.workgroup.id.x() #2\n\
         declare i32 @llvm.amdgcn.workgroup.id.y() #2\n\
         declare i32 @llvm.amdgcn.workgroup.id.z() #2\n\
         declare void @llvm.amdgcn.s.barrier() #3\n\
         declare void @llvm.amdgcn.sched.barrier(i32 immarg) #3\n\
         declare i32 @llvm.amdgcn.ds.swizzle(i32, i32 immarg) #4\n\
         declare i32 @llvm.amdgcn.ds.bpermute(i32, i32) #4\n\
         declare i32 @llvm.amdgcn.perm(i32, i32, i32) #2\n\
         declare i32 @llvm.amdgcn.readfirstlane(i32) #2\n\
         declare float @llvm.fma.f32(float, float, float) #2\n\
         declare float @llvm.exp2.f32(float) #2\n\
         declare float @llvm.maxnum.f32(float, float) #2\n\
         declare i32 @llvm.umin.i32(i32, i32) #2\n",
    );
    if is_cdna {
        out.push_str(
            "declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x16f16(<4 x half>, <4 x half>, <4 x float>, i32 immarg, i32 immarg, i32 immarg) #4\n\
             declare <16 x float> @llvm.amdgcn.mfma.f32.32x32x8f16(<4 x half>, <4 x half>, <16 x float>, i32 immarg, i32 immarg, i32 immarg) #4\n\
             declare void @llvm.amdgcn.sched.group.barrier(i32 immarg, i32 immarg, i32 immarg) #3\n\
             declare <2 x half> @llvm.amdgcn.cvt.pkrtz(float, float) #2\n",
        );
        if is_m8 {
            out.push_str("declare void @llvm.amdgcn.s.setprio(i16 immarg) #3\n");
            let bf16_abi = bf16.unwrap_or(crate::tile::Bf16OperandAbi::I16);
            match bf16_abi {
                crate::tile::Bf16OperandAbi::I16 => out.push_str(
                    "declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x16bf16.1k(<4 x i16>, <4 x i16>, <4 x float>, i32 immarg, i32 immarg, i32 immarg) #4\n\
                     declare <16 x float> @llvm.amdgcn.mfma.f32.32x32x8bf16.1k(<4 x i16>, <4 x i16>, <16 x float>, i32 immarg, i32 immarg, i32 immarg) #4\n",
                ),
                crate::tile::Bf16OperandAbi::Bfloat => out.push_str(
                    "declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x16bf16.1k(<4 x bfloat>, <4 x bfloat>, <4 x float>, i32 immarg, i32 immarg, i32 immarg) #4\n\
                     declare <16 x float> @llvm.amdgcn.mfma.f32.32x32x8bf16.1k(<4 x bfloat>, <4 x bfloat>, <16 x float>, i32 immarg, i32 immarg, i32 immarg) #4\n",
                ),
            }
            emit_fa_scalar_helpers(&mut out);
            out.push('\n');
            emit_cdna_m8_flash_attn_br128_8wave(&mut out, FLASH_ATTN_MFMA_F16, false, bf16_abi, false);
            emit_cdna_m8_flash_attn_kernel(&mut out, FLASH_ATTN_MFMA_F16_BR64, FLASH_ATTN_MFMA_BR64, false, bf16_abi, false, true);
            emit_cdna_m8_flash_attn_br128_8wave(&mut out, FLASH_ATTN_MFMA_BF16, true, bf16_abi, false);
            emit_cdna_m8_flash_attn_kernel(&mut out, FLASH_ATTN_PAGED_F16, FLASH_ATTN_MFMA_BR64, false, bf16_abi, true, true);
            emit_cdna_m8_flash_attn_br128_8wave(&mut out, FLASH_ATTN_MFMA_F16_SPLITKV, false, bf16_abi, true);
            emit_cdna_m8_flash_attn_br128_8wave(&mut out, FLASH_ATTN_MFMA_BF16_SPLITKV, true, bf16_abi, true);
            emit_fa_splitkv_reduce_kernel(&mut out);
        } else {
            out.push('\n');
            emit_mfma_prefill_kernel(&mut out);
        }
        emit_ggml_fattn_mfma_kernel(&mut out);
        emit_ggml_fattn_mfma_d256_kernel(&mut out);
    } else if is_gfx12 {
        let bf16_abi = bf16.unwrap_or(crate::tile::Bf16OperandAbi::I16);
        let bf16_elem = match bf16_abi {
            crate::tile::Bf16OperandAbi::I16 => "i16",
            crate::tile::Bf16OperandAbi::Bfloat => "bfloat",
        };
        let _ = writeln!(
            out,
            "declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16(<8 x half>, <8 x half>, <8 x float>) #4\n\
             declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.bf16(<8 x {bf16_elem}>, <8 x {bf16_elem}>, <8 x float>) #4\n"
        );
        emit_fa_scalar_helpers(&mut out);
        out.push('\n');
        emit_wmma_prefill_kernel(&mut out, true, false, bf16_abi);
        emit_wmma_prefill_kernel(&mut out, true, true, bf16_abi);
        emit_ggml_fattn_wmma_kernel(&mut out, true, false);
        emit_ggml_fattn_wmma_kernel(&mut out, true, true);
    } else if is_wmma {
        let bf16_abi = bf16.unwrap_or(crate::tile::Bf16OperandAbi::I16);
        let bf16_elem = match bf16_abi {
            crate::tile::Bf16OperandAbi::I16 => "i16",
            crate::tile::Bf16OperandAbi::Bfloat => "bfloat",
        };
        let _ = writeln!(
            out,
            "declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16(<16 x half>, <16 x half>, <8 x float>) #4\n\
             declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.bf16(<16 x {bf16_elem}>, <16 x {bf16_elem}>, <8 x float>) #4\n"
        );
        emit_fa_scalar_helpers(&mut out);
        out.push('\n');
        emit_wmma_prefill_kernel(&mut out, false, false, bf16_abi);
        emit_wmma_prefill_kernel(&mut out, false, true, bf16_abi);
        emit_ggml_fattn_wmma_kernel(&mut out, false, false);
        emit_ggml_fattn_wmma_kernel(&mut out, false, true);
    } else {
        out.push('\n');
    }
    emit_ggml_fattn_f16_kernel(&mut out);
    emit_split_decode_kernel(&mut out, false);
    if target == IsaTarget::Gfx1201 {
        emit_split_decode_kernel(&mut out, true);
    }

    let wave_features = if is_cdna {
        "-wavefrontsize32,+wavefrontsize64"
    } else {
        "+wavefrontsize32,-wavefrontsize64"
    };
    let _ = writeln!(
        out,
        "attributes #0 = {{ \"amdgpu-flat-work-group-size\"=\"128,128\" \"target-cpu\"=\"{}\" \"target-features\"=\"{wave_features}\" \"uniform-work-group-size\"=\"true\" }}",
        target.as_str()
    );
    let _ = writeln!(
        out,
        "attributes #1 = {{ \"amdgpu-flat-work-group-size\"=\"256,256\" \"target-cpu\"=\"{}\" \"target-features\"=\"{wave_features}\" \"uniform-work-group-size\"=\"true\" }}",
        target.as_str()
    );
    out.push_str("attributes #2 = { nocallback nofree nosync nounwind speculatable willreturn memory(none) }\n");
    out.push_str("attributes #3 = { convergent nocallback nofree nounwind willreturn }\n");
    out.push_str("attributes #4 = { convergent nocallback nofree nosync nounwind willreturn memory(none) }\n");
    out.push_str("attributes #5 = { alwaysinline nocallback nofree nosync nounwind speculatable willreturn memory(none) }\n");
    let _ = writeln!(
        out,
        "attributes #6 = {{ \"amdgpu-flat-work-group-size\"=\"256,256\" \"amdgpu-waves-per-eu\"=\"2,2\" \"target-cpu\"=\"{}\" \"target-features\"=\"{wave_features}\" \"uniform-work-group-size\"=\"true\" }}",
        target.as_str()
    );
    let _ = writeln!(
        out,
        "attributes #7 = {{ \"amdgpu-flat-work-group-size\"=\"256,256\" \"amdgpu-waves-per-eu\"=\"1,2\" \"target-cpu\"=\"{}\" \"target-features\"=\"{wave_features}\" \"uniform-work-group-size\"=\"true\" }}",
        target.as_str()
    );
    let _ = writeln!(
        out,
        "attributes #8 = {{ \"amdgpu-flat-work-group-size\"=\"512,512\" \"amdgpu-waves-per-eu\"=\"2,2\" \"target-cpu\"=\"{}\" \"target-features\"=\"{wave_features}\" \"uniform-work-group-size\"=\"true\" }}",
        target.as_str()
    );
    out.push_str("!0 = distinct !{!0, !1}\n!1 = !{!\"llvm.loop.unroll.disable\"}\n");
    Some(out)
}

fn emit_fa_scalar_helpers(out: &mut String) {
    out.push_str(
        "define internal half @__amda_e4m3_to_f16(i8 %b) #5 {\n\
         entry:\n\
         \x20 %u = zext i8 %b to i16\n\
         \x20 %sb = and i16 %u, 128\n\
         \x20 %sign = shl i16 %sb, 8\n\
         \x20 %abs7 = and i16 %u, 127\n\
         \x20 %e4 = lshr i16 %abs7, 3\n\
         \x20 %m3 = and i16 %abs7, 7\n\
         \x20 %m64 = zext i16 %m3 to i64\n\
         \x20 %sh = shl i64 %m64, 3\n\
         \x20 %tbl = lshr i64 2531622854572480512, %sh\n\
         \x20 %thi = trunc i64 %tbl to i16\n\
         \x20 %thi8 = and i16 %thi, 255\n\
         \x20 %sub_mag = shl i16 %thi8, 8\n\
         \x20 %a7s = shl i16 %abs7, 7\n\
         \x20 %norm_mag = add i16 %a7s, 8192\n\
         \x20 %is_nan = icmp eq i16 %abs7, 127\n\
         \x20 %is_sub = icmp eq i16 %e4, 0\n\
         \x20 %m1 = select i1 %is_nan, i16 32256, i16 %norm_mag\n\
         \x20 %mag = select i1 %is_sub, i16 %sub_mag, i16 %m1\n\
         \x20 %bits = or i16 %sign, %mag\n\
         \x20 %h = bitcast i16 %bits to half\n\
         \x20 ret half %h\n\
         }\n\n\
         define internal i16 @__amda_f32_to_bf16(float %v) #5 {\n\
         entry:\n\
         \x20 %b = bitcast float %v to i32\n\
         \x20 %la = lshr i32 %b, 16\n\
         \x20 %lsb = and i32 %la, 1\n\
         \x20 %ra = add i32 %b, 32767\n\
         \x20 %r = add i32 %ra, %lsb\n\
         \x20 %nan = fcmp uno float %v, 0.0\n\
         \x20 %q = select i1 %nan, i32 2143289344, i32 %r\n\
         \x20 %s = lshr i32 %q, 16\n\
         \x20 %t = trunc i32 %s to i16\n\
         \x20 ret i16 %t\n\
         }\n\n\
         define internal float @__amda_bf16_to_f32(i16 %h) #5 {\n\
         entry:\n\
         \x20 %z = zext i16 %h to i32\n\
         \x20 %s = shl i32 %z, 16\n\
         \x20 %f = bitcast i32 %s to float\n\
         \x20 ret float %f\n\
         }\n",
    );
}

fn emit_mfma_prefill_kernel(out: &mut String) {
    let name = FLASH_ATTN_MFMA_F16;
    let barrier = "  fence syncscope(\"workgroup\") release\n  call void @llvm.amdgcn.s.barrier()\n  \
                   fence syncscope(\"workgroup\") acquire\n";
    let _ = writeln!(
        out,
        "@{name}.lds_k = internal addrspace(3) global [2112 x half] undef, align 16\n\
         @{name}.lds_vt = internal addrspace(3) global [2560 x half] undef, align 16\n\
         @{name}.lds_red_m = internal addrspace(3) global [64 x float] undef, align 16\n\
         @{name}.lds_red_l = internal addrspace(3) global [64 x float] undef, align 16\n\
         @{name}.lds_alpha = internal addrspace(3) global [32 x float] undef, align 16\n\n\
         define amdgpu_kernel void @{name}(ptr addrspace(1) %Q, ptr addrspace(1) %K, ptr addrspace(1) %V, \
         ptr addrspace(1) %O, i32 %nh_q, i32 %nh_kv, i32 %seq_q, i32 %seq_kv, i32 %d, float %scale, \
         i32 %causal, i32 %q_offset) #0 {{"
    );
    out.push_str(
        "entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %bx = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %hq = call i32 @llvm.amdgcn.workgroup.id.y()\n\
         \x20 %bz = call i32 @llvm.amdgcn.workgroup.id.z()\n\
         \x20 %sq_zero = icmp eq i32 %seq_q, 0\n\
         \x20 br i1 %sq_zero, label %exit, label %init\n\ninit:\n\
         \x20 %wave = lshr i32 %tid, 6\n\
         \x20 %lane = and i32 %tid, 63\n\
         \x20 %l16 = and i32 %lane, 15\n\
         \x20 %lg = lshr i32 %lane, 4\n\
         \x20 %lk = shl i32 %lg, 2\n\
         \x20 %qb_blk = shl i32 %bx, 5\n\
         \x20 %w16 = shl i32 %wave, 4\n\
         \x20 %qb_wave = add i32 %qb_blk, %w16\n\
         \x20 %q_pos = add i32 %qb_wave, %l16\n\
         \x20 %q_valid = icmp ult i32 %q_pos, %seq_q\n\
         \x20 %gqa_grp = udiv i32 %nh_q, %nh_kv\n\
         \x20 %hkv = udiv i32 %hq, %gqa_grp\n\
         \x20 %bz64 = zext i32 %bz to i64\n\
         \x20 %nhq64 = zext i32 %nh_q to i64\n\
         \x20 %nhkv64 = zext i32 %nh_kv to i64\n\
         \x20 %hq64 = zext i32 %hq to i64\n\
         \x20 %hkv64 = zext i32 %hkv to i64\n\
         \x20 %sq64 = zext i32 %seq_q to i64\n\
         \x20 %skv64 = zext i32 %seq_kv to i64\n\
         \x20 %d64 = zext i32 %d to i64\n\
         \x20 %q_bh0 = mul i64 %bz64, %nhq64\n\
         \x20 %q_bh1 = add i64 %q_bh0, %hq64\n\
         \x20 %q_bh2 = mul i64 %q_bh1, %sq64\n\
         \x20 %q_bh_base = mul i64 %q_bh2, %d64\n\
         \x20 %kv_bh0 = mul i64 %bz64, %nhkv64\n\
         \x20 %kv_bh1 = add i64 %kv_bh0, %hkv64\n\
         \x20 %kv_bh2 = mul i64 %kv_bh1, %skv64\n\
         \x20 %kv_bh_base = mul i64 %kv_bh2, %d64\n\
         \x20 %q_pos64 = zext i32 %q_pos to i64\n\
         \x20 %q_row_off0 = mul i64 %q_pos64, %d64\n\
         \x20 %q_row_base = add i64 %q_bh_base, %q_row_off0\n",
    );
    // Preload Q[q_pos][0..d] into 8 `<4 x half>` fragments `%qf0..%qf7`.
    for dt in 0..8u32 {
        let d_sub = dt * 16;
        for e in 0..4u32 {
            let tag = format!("ql{dt}_{e}");
            let _ = write!(
                out,
                "  %{tag}_d0 = add i32 %lk, {}\n  \
                 %{tag}_dok = icmp ult i32 %{tag}_d0, %d\n  \
                 %{tag}_ok = and i1 %q_valid, %{tag}_dok\n  \
                 %{tag}_d64 = zext i32 %{tag}_d0 to i64\n  \
                 %{tag}_i0 = add i64 %q_row_base, %{tag}_d64\n  \
                 %{tag}_i = select i1 %{tag}_ok, i64 %{tag}_i0, i64 %q_bh_base\n  \
                 %{tag}_p = getelementptr inbounds half, ptr addrspace(1) %Q, i64 %{tag}_i\n  \
                 %{tag}_ld = load half, ptr addrspace(1) %{tag}_p, align 2\n  \
                 %{tag}_v = select i1 %{tag}_ok, half %{tag}_ld, half 0xH0000\n",
                d_sub + e
            );
            if e == 0 {
                let _ = writeln!(out, "  %qfv{dt}_0 = insertelement <4 x half> poison, half %{tag}_v, i32 0");
            } else {
                let prev = e - 1;
                let dst = if e == 3 {
                    format!("%qf{dt}")
                } else {
                    format!("%qfv{dt}_{e}")
                };
                let _ = writeln!(
                    out,
                    "  {dst} = insertelement <4 x half> %qfv{dt}_{prev}, half %{tag}_v, i32 {e}"
                );
            }
        }
    }

    // Cooperative K/V loader indices (`tid` in 0..127 -> `kvr0 = tid >> 4` in 0..7, `dcol8 = (tid & 15) << 3`).
    out.push_str(
        "  %kvr0 = lshr i32 %tid, 4\n\
         \x20 %tid_m16 = and i32 %tid, 15\n\
         \x20 %dcol8 = shl i32 %tid_m16, 3\n\
         \x20 %dcol8_64 = zext i32 %dcol8 to i64\n\
         \x20 %k_pi = ptrtoint ptr addrspace(1) %K to i64\n\
         \x20 %v_pi = ptrtoint ptr addrspace(1) %V to i64\n\
         \x20 %kv_por = or i64 %k_pi, %v_pi\n\
         \x20 %kv_pm = and i64 %kv_por, 15\n\
         \x20 %kv_pok = icmp eq i64 %kv_pm, 0\n\
         \x20 %d_is128 = icmp eq i32 %d, 128\n\
         \x20 %kv_vec_cfg = and i1 %kv_pok, %d_is128\n\
         \x20 %is_causal = icmp ne i32 %causal, 0\n\
         \x20 %q_bmax_r = add i32 %qb_blk, 31\n\
         \x20 %sq_m1 = sub i32 %seq_q, 1\n\
         \x20 %q_bmax = call i32 @llvm.umin.i32(i32 %q_bmax_r, i32 %sq_m1)\n\
         \x20 %clim0 = add i32 %q_bmax, %q_offset\n\
         \x20 %clim1 = add i32 %clim0, 1\n\
         \x20 %clim = call i32 @llvm.umin.i32(i32 %seq_kv, i32 %clim1)\n\
         \x20 %kv_lim = select i1 %is_causal, i32 %clim, i32 %seq_kv\n\
         \x20 %w32 = shl i32 %wave, 5\n\
         \x20 %lg_lt2 = icmp ult i32 %lg, 2\n\
         \x20 %lg_eq0 = icmp eq i32 %lg, 0\n\
         \x20 %lg_eq2 = icmp eq i32 %lg, 2\n\
         \x20 %rm_w0 = add i32 %w32, %l16\n\
         \x20 %rm_w2 = add i32 %rm_w0, 16\n\
         \x20 %rm_oth_off = select i1 %lg_lt2, i32 16, i32 0\n\
         \x20 %rm_rd_idx = add i32 %rm_w0, %rm_oth_off\n\
         \x20 %al_wr_idx = add i32 %w16, %l16\n\
         \x20 %al_rd_idx = add i32 %w16, %lk\n\
         \x20 %q_caus_max = add i32 %q_pos, %q_offset\n\
         \x20 br label %kv_loop\n\nkv_loop:\n\
         \x20 %kv0 = phi i32 [ 0, %init ], [ %kv0n, %kv_end ]\n\
         \x20 %m_cur = phi float [ 0xC620000000000000, %init ], [ %m_new, %kv_end ]\n\
         \x20 %l_cur = phi float [ 0.0, %init ], [ %l_new, %kv_end ]\n",
    );
    for dt in 0..8u32 {
        let _ = writeln!(
            out,
            "  %oa{dt} = phi <4 x float> [ zeroinitializer, %init ], [ %on{dt}, %kv_end ]"
        );
    }
    out.push_str(
        "  %kv_done = icmp uge i32 %kv0, %kv_lim\n\
         \x20 br i1 %kv_done, label %epi, label %kv_stage\n\nkv_stage:\n",
    );

    // Stage 16 KV rows (2 chunks `c = 0, 1` of 8 rows) into `@lds_k` and transposed `@lds_vt`.
    for c in 0..2u32 {
        let roff = c * 8;
        let tag = format!("st{c}");
        let _ = write!(
            out,
            "  %{tag}_lr = add i32 %kvr0, {roff}\n  \
             %{tag}_gr = add i32 %kv0, %{tag}_lr\n  \
             %{tag}_rok = icmp ult i32 %{tag}_gr, %seq_kv\n  \
             %{tag}_gr64 = zext i32 %{tag}_gr to i64\n  \
             %{tag}_rld = mul i64 %{tag}_gr64, %d64\n  \
             %{tag}_rbase = add i64 %kv_bh_base, %{tag}_rld\n  \
             %{tag}_vok = and i1 %kv_vec_cfg, %{tag}_rok\n  \
             br i1 %{tag}_vok, label %{tag}_vec, label %{tag}_scl\n\
             {tag}_vec:\n  %{tag}_vi = add i64 %{tag}_rbase, %dcol8_64\n  \
             %{tag}_kp = getelementptr inbounds half, ptr addrspace(1) %K, i64 %{tag}_vi\n  \
             %{tag}_vp = getelementptr inbounds half, ptr addrspace(1) %V, i64 %{tag}_vi\n  \
             %{tag}_kv8 = load <8 x half>, ptr addrspace(1) %{tag}_kp, align 16\n  \
             %{tag}_vv8 = load <8 x half>, ptr addrspace(1) %{tag}_vp, align 16\n  \
             %{tag}_kvh0 = shufflevector <8 x half> %{tag}_kv8, <8 x half> poison, <4 x i32> <i32 0, i32 1, i32 2, i32 3>\n  \
             %{tag}_kvh1 = shufflevector <8 x half> %{tag}_kv8, <8 x half> poison, <4 x i32> <i32 4, i32 5, i32 6, i32 7>\n  \
             br label %{tag}_mrg\n\
             {tag}_scl:\n"
        );
        for e in 0..8u32 {
            let et = format!("{tag}_e{e}");
            let _ = write!(
                out,
                "  %{et}_d = add i32 %dcol8, {e}\n  \
                 %{et}_dok = icmp ult i32 %{et}_d, %d\n  \
                 %{et}_ok = and i1 %{tag}_rok, %{et}_dok\n  \
                 %{et}_d64 = zext i32 %{et}_d to i64\n  \
                 %{et}_i0 = add i64 %{tag}_rbase, %{et}_d64\n  \
                 %{et}_i = select i1 %{et}_ok, i64 %{et}_i0, i64 %kv_bh_base\n  \
                 %{et}_kp = getelementptr inbounds half, ptr addrspace(1) %K, i64 %{et}_i\n  \
                 %{et}_vp = getelementptr inbounds half, ptr addrspace(1) %V, i64 %{et}_i\n  \
                 %{et}_kl = load half, ptr addrspace(1) %{et}_kp, align 2\n  \
                 %{et}_vl = load half, ptr addrspace(1) %{et}_vp, align 2\n  \
                 %{et}_kv = select i1 %{et}_ok, half %{et}_kl, half 0xH0000\n  \
                 %{et}_vv = select i1 %{et}_ok, half %{et}_vl, half 0xH0000\n"
            );
        }
        for half in 0..2u32 {
            let _ = writeln!(
                out,
                "  %{tag}_sk{half}_0 = insertelement <4 x half> poison, half %{tag}_e{}_kv, i32 0",
                4 * half
            );
            for lane in 1..4u32 {
                let prev_l = lane - 1;
                let dst = if lane == 3 {
                    format!("%{tag}_ksh{half}")
                } else {
                    format!("%{tag}_sk{half}_{lane}")
                };
                let _ = writeln!(
                    out,
                    "  {dst} = insertelement <4 x half> %{tag}_sk{half}_{prev_l}, half %{tag}_e{}_kv, i32 {lane}",
                    4 * half + lane
                );
            }
        }
        out.push_str(&format!("  %{tag}_sv0 = insertelement <8 x half> poison, half %{tag}_e0_vv, i32 0\n"));
        for e in 1..8u32 {
            let prev_e = e - 1;
            let dst = if e == 7 {
                format!("%{tag}_sv8")
            } else {
                format!("%{tag}_sv{e}")
            };
            let _ = writeln!(
                out,
                "  {dst} = insertelement <8 x half> %{tag}_sv{prev_e}, half %{tag}_e{e}_vv, i32 {e}"
            );
        }
        let _ = write!(
            out,
            "  br label %{tag}_mrg\n\
             {tag}_mrg:\n  %{tag}_kh0 = phi <4 x half> [ %{tag}_kvh0, %{tag}_vec ], [ %{tag}_ksh0, %{tag}_scl ]\n  \
             %{tag}_kh1 = phi <4 x half> [ %{tag}_kvh1, %{tag}_vec ], [ %{tag}_ksh1, %{tag}_scl ]\n  \
             %{tag}_v8 = phi <8 x half> [ %{tag}_vv8, %{tag}_vec ], [ %{tag}_sv8, %{tag}_scl ]\n  \
             %{tag}_ksr = mul i32 %{tag}_lr, 132\n  \
             %{tag}_ksi0 = add i32 %{tag}_ksr, %dcol8\n  \
             %{tag}_ksi1 = add i32 %{tag}_ksi0, 4\n  \
             %{tag}_ksp0 = getelementptr inbounds half, ptr addrspace(3) @{name}.lds_k, i32 %{tag}_ksi0\n  \
             %{tag}_ksp1 = getelementptr inbounds half, ptr addrspace(3) @{name}.lds_k, i32 %{tag}_ksi1\n  \
             store <4 x half> %{tag}_kh0, ptr addrspace(3) %{tag}_ksp0, align 8\n  \
             store <4 x half> %{tag}_kh1, ptr addrspace(3) %{tag}_ksp1, align 8\n"
        );
        for e in 0..8u32 {
            let _ = write!(
                out,
                "  %{tag}_ve{e} = extractelement <8 x half> %{tag}_v8, i32 {e}\n  \
                 %{tag}_vd{e} = add i32 %dcol8, {e}\n  \
                 %{tag}_vdr{e} = mul i32 %{tag}_vd{e}, 20\n  \
                 %{tag}_vti{e} = add i32 %{tag}_vdr{e}, %{tag}_lr\n  \
                 %{tag}_vtp{e} = getelementptr inbounds half, ptr addrspace(3) @{name}.lds_vt, i32 %{tag}_vti{e}\n  \
                 store half %{tag}_ve{e}, ptr addrspace(3) %{tag}_vtp{e}, align 2\n"
            );
        }
    }
    out.push_str(barrier);

    // Step A: S^T = K @ Q^T via 8 MFMAs across head_dim <= 128.
    out.push_str("  %kr_base = mul i32 %l16, 132\n  %kr_idx0 = add i32 %kr_base, %lk\n");
    let mut st_cur = "zeroinitializer".to_owned();
    for dt in 0..8u32 {
        let d_sub = dt * 16;
        let _ = write!(
            out,
            "  %ki{dt} = add i32 %kr_idx0, {d_sub}\n  \
             %kp{dt} = getelementptr inbounds half, ptr addrspace(3) @{name}.lds_k, i32 %ki{dt}\n  \
             %kf{dt} = load <4 x half>, ptr addrspace(3) %kp{dt}, align 8\n  \
             %st{dt} = call <4 x float> @llvm.amdgcn.mfma.f32.16x16x16f16(<4 x half> %kf{dt}, <4 x half> %qf{dt}, <4 x float> {st_cur}, i32 0, i32 0, i32 0)\n"
        );
        st_cur = format!("%st{dt}");
    }

    // Step B: Scale, mask, and online softmax across the 4 `lg` lanes sharing `q_pos = qb_wave + l16`.
    for e in 0..4u32 {
        let _ = write!(
            out,
            "  %kvp{e}_0 = add i32 %kv0, %lk\n  \
             %kvp{e} = add i32 %kvp{e}_0, {e}\n  \
             %kvi{e} = icmp ult i32 %kvp{e}, %seq_kv\n  \
             %cle{e} = icmp ule i32 %kvp{e}, %q_caus_max\n  \
             %cok{e} = select i1 %is_causal, i1 %cle{e}, i1 true\n  \
             %vq{e} = and i1 %q_valid, %kvi{e}\n  \
             %val{e} = and i1 %vq{e}, %cok{e}\n  \
             %sr{e} = extractelement <4 x float> %st7, i32 {e}\n  \
             %ss{e} = fmul float %sr{e}, %scale\n  \
             %s{e} = select i1 %val{e}, float %ss{e}, float 0xC620000000000000\n"
        );
    }
    let _ = write!(
        out,
        "  %m01 = call float @llvm.maxnum.f32(float %s0, float %s1)\n  \
         %m23 = call float @llvm.maxnum.f32(float %s2, float %s3)\n  \
         %mloc = call float @llvm.maxnum.f32(float %m01, float %m23)\n  \
         %mloc_i = bitcast float %mloc to i32\n  \
         %msw_i = call i32 @llvm.amdgcn.ds.swizzle(i32 %mloc_i, i32 16415)\n  \
         %msw = bitcast i32 %msw_i to float\n  \
         %mhalf = call float @llvm.maxnum.f32(float %mloc, float %msw)\n  \
         br i1 %lg_eq0, label %mw0, label %mw_chk2\n\
         mw0:\n  %mwp0 = getelementptr inbounds float, ptr addrspace(3) @{name}.lds_red_m, i32 %rm_w0\n  \
         store float %mhalf, ptr addrspace(3) %mwp0, align 4\n  br label %mw_sync\n\
         mw_chk2:\n  br i1 %lg_eq2, label %mw2, label %mw_sync\n\
         mw2:\n  %mwp2 = getelementptr inbounds float, ptr addrspace(3) @{name}.lds_red_m, i32 %rm_w2\n  \
         store float %mhalf, ptr addrspace(3) %mwp2, align 4\n  br label %mw_sync\n\
         mw_sync:\n"
    );
    out.push_str(barrier);
    let _ = write!(
        out,
        "  %mrp = getelementptr inbounds float, ptr addrspace(3) @{name}.lds_red_m, i32 %rm_rd_idx\n  \
         %moth = load float, ptr addrspace(3) %mrp, align 4\n  \
         %mtile = call float @llvm.maxnum.f32(float %mhalf, float %moth)\n  \
         %m_new = call float @llvm.maxnum.f32(float %m_cur, float %mtile)\n  \
         %mdiff = fsub float %m_cur, %m_new\n  \
         %mdiff2 = fmul float %mdiff, 0x3FF7154760000000\n  \
         %alpha_row = call float @llvm.exp2.f32(float %mdiff2)\n"
    );
    for e in 0..4u32 {
        let _ = write!(
            out,
            "  %sd{e} = fsub float %s{e}, %m_new\n  \
             %sd2_{e} = fmul float %sd{e}, 0x3FF7154760000000\n  \
             %pe_r{e} = call float @llvm.exp2.f32(float %sd2_{e})\n  \
             %p{e} = select i1 %val{e}, float %pe_r{e}, float 0.0\n  \
             %ph{e} = fptrunc float %p{e} to half\n"
        );
        if e == 0 {
            out.push_str("  %pfv0 = insertelement <4 x half> poison, half %ph0, i32 0\n");
        } else {
            let prev = e - 1;
            let dst = if e == 3 { "%pfrag".to_owned() } else { format!("%pfv{e}") };
            let _ = writeln!(out, "  {dst} = insertelement <4 x half> %pfv{prev}, half %ph{e}, i32 {e}");
        }
    }
    let _ = write!(
        out,
        "  %l01 = fadd float %p0, %p1\n  \
         %l23 = fadd float %p2, %p3\n  \
         %lloc = fadd float %l01, %l23\n  \
         %lloc_i = bitcast float %lloc to i32\n  \
         %lsw_i = call i32 @llvm.amdgcn.ds.swizzle(i32 %lloc_i, i32 16415)\n  \
         %lsw = bitcast i32 %lsw_i to float\n  \
         %lhalf = fadd float %lloc, %lsw\n  \
         br i1 %lg_eq0, label %lw0, label %lw_chk2\n\
         lw0:\n  %lwp0 = getelementptr inbounds float, ptr addrspace(3) @{name}.lds_red_l, i32 %rm_w0\n  \
         store float %lhalf, ptr addrspace(3) %lwp0, align 4\n  \
         %awp = getelementptr inbounds float, ptr addrspace(3) @{name}.lds_alpha, i32 %al_wr_idx\n  \
         store float %alpha_row, ptr addrspace(3) %awp, align 4\n  br label %lw_sync\n\
         lw_chk2:\n  br i1 %lg_eq2, label %lw2, label %lw_sync\n\
         lw2:\n  %lwp2 = getelementptr inbounds float, ptr addrspace(3) @{name}.lds_red_l, i32 %rm_w2\n  \
         store float %lhalf, ptr addrspace(3) %lwp2, align 4\n  br label %lw_sync\n\
         lw_sync:\n"
    );
    out.push_str(barrier);
    let _ = write!(
        out,
        "  %lrp = getelementptr inbounds float, ptr addrspace(3) @{name}.lds_red_l, i32 %rm_rd_idx\n  \
         %loth = load float, ptr addrspace(3) %lrp, align 4\n  \
         %ltile = fadd float %lhalf, %loth\n  \
         %l_new = call float @llvm.fma.f32(float %l_cur, float %alpha_row, float %ltile)\n  \
         %arp = getelementptr inbounds float, ptr addrspace(3) @{name}.lds_alpha, i32 %al_rd_idx\n  \
         %avec = load <4 x float>, ptr addrspace(3) %arp, align 16\n"
    );

    // Step C: Rescale O accumulators by `%avec` (`alpha[4*lg + 0..3]`) and accumulate `P @ V`.
    for dt in 0..8u32 {
        let d_sub = dt * 16;
        let _ = write!(
            out,
            "  %os{dt} = fmul <4 x float> %oa{dt}, %avec\n  \
             %vd{dt} = add i32 %l16, {d_sub}\n  \
             %vr{dt} = mul i32 %vd{dt}, 20\n  \
             %vi{dt} = add i32 %vr{dt}, %lk\n  \
             %vp{dt} = getelementptr inbounds half, ptr addrspace(3) @{name}.lds_vt, i32 %vi{dt}\n  \
             %vf{dt} = load <4 x half>, ptr addrspace(3) %vp{dt}, align 8\n  \
             %on{dt} = call <4 x float> @llvm.amdgcn.mfma.f32.16x16x16f16(<4 x half> %pfrag, <4 x half> %vf{dt}, <4 x float> %os{dt}, i32 0, i32 0, i32 0)\n"
        );
    }
    out.push_str(barrier);
    out.push_str("  %kv0n = add i32 %kv0, 16\n  br label %kv_end\nkv_end:\n  br label %kv_loop\n\nepi:\n");
    let _ = write!(
        out,
        "  %l_pos = fcmp ogt float %l_cur, 0.0\n  \
         %inv_r = fdiv float 1.0, %l_cur\n  \
         %inv_row = select i1 %l_pos, float %inv_r, float 0.0\n  \
         %inv_i = bitcast float %inv_row to i32\n  \
         %iv_i0 = call i32 @llvm.amdgcn.ds.bpermute(i32 %al_a0, i32 %inv_i)\n  \
         %iv_i1 = call i32 @llvm.amdgcn.ds.bpermute(i32 %al_a1, i32 %inv_i)\n  \
         %iv_i2 = call i32 @llvm.amdgcn.ds.bpermute(i32 %al_a2, i32 %inv_i)\n  \
         %iv_i3 = call i32 @llvm.amdgcn.ds.bpermute(i32 %al_a3, i32 %inv_i)\n  \
         %iv_f0 = bitcast i32 %iv_i0 to float\n  \
         %iv_f1 = bitcast i32 %iv_i1 to float\n  \
         %iv_f2 = bitcast i32 %iv_i2 to float\n  \
         %iv_f3 = bitcast i32 %iv_i3 to float\n  \
         %iv_v0 = insertelement <4 x float> poison, float %iv_f0, i32 0\n  \
         %iv_v1 = insertelement <4 x float> %iv_v0, float %iv_f1, i32 1\n  \
         %iv_v2 = insertelement <4 x float> %iv_v1, float %iv_f2, i32 2\n  \
         %ivec = insertelement <4 x float> %iv_v2, float %iv_f3, i32 3\n"
    );
    for dt in 0..8u32 {
        let _ = writeln!(out, "  %ofn{dt} = fmul <4 x float> %oa{dt}, %ivec");
    }
    let mut prev_lbl = String::new();
    let mut first = true;
    for dt in 0..8u32 {
        let d_sub = dt * 16;
        for e in 0..4u32 {
            let t = format!("o{dt}_{e}");
            if !first {
                let _ = writeln!(out, "{prev_lbl}:");
            }
            first = false;
            let nxt = format!("onx{dt}_{e}");
            let _ = write!(
                out,
                "  %{t}_r0 = add i32 %qb_wave, %lk\n  \
                 %{t}_r = add i32 %{t}_r0, {e}\n  \
                 %{t}_c = add i32 %l16, {d_sub}\n  \
                 %{t}_rok = icmp ult i32 %{t}_r, %seq_q\n  \
                 %{t}_cok = icmp ult i32 %{t}_c, %d\n  \
                 %{t}_ok = and i1 %{t}_rok, %{t}_cok\n  \
                 br i1 %{t}_ok, label %ost{t}, label %{nxt}\n\
                 ost{t}:\n  %{t}_vf = extractelement <4 x float> %ofn{dt}, i32 {e}\n  \
                 %{t}_vh = fptrunc float %{t}_vf to half\n  \
                 %{t}_r64 = zext i32 %{t}_r to i64\n  \
                 %{t}_c64 = zext i32 %{t}_c to i64\n  \
                 %{t}_ro = mul i64 %{t}_r64, %d64\n  \
                 %{t}_i0 = add i64 %q_bh_base, %{t}_ro\n  \
                 %{t}_i = add i64 %{t}_i0, %{t}_c64\n  \
                 %{t}_p = getelementptr inbounds half, ptr addrspace(1) %O, i64 %{t}_i\n  \
                 store half %{t}_vh, ptr addrspace(1) %{t}_p, align 2\n  \
                 br label %{nxt}\n"
            );
            prev_lbl = nxt;
        }
    }
    let _ = writeln!(out, "{prev_lbl}:\n  br label %exit\nexit:\n  ret void\n}}\n");
}

struct CdnaM8FaCfg {
    br: u32,
    is_bf16: bool,
    bf16_abi: crate::tile::Bf16OperandAbi,
    is_paged: bool,
}

fn emit_m8_xcd_gqa_wg_remap_ir() -> String {
    "  %li_0 = mul i32 %hq_raw, %grid_q\n\
     \x20 %li = add i32 %li_0, %bx_raw\n\
     \x20 %gqa_grp = udiv i32 %nh_q, %nh_kv\n\
     \x20 %gqa_rem = urem i32 %nh_q, %nh_kv\n\
     \x20 %gqa_ex = icmp eq i32 %gqa_rem, 0\n\
     \x20 %tasks = mul i32 %grid_q, %nh_kv\n\
     \x20 %tasks_ge8 = icmp uge i32 %tasks, 8\n\
     \x20 %use_xcd = and i1 %gqa_ex, %tasks_ge8\n\
     \x20 %chunks8 = and i32 %tasks, -8\n\
     \x20 %grp8 = shl i32 %gqa_grp, 3\n\
     \x20 %w_full = mul i32 %chunks8, %gqa_grp\n\
     \x20 %in_full = icmp ult i32 %li, %w_full\n\
     \x20 %li_safe = select i1 %in_full, i32 %li, i32 0\n\
     \x20 %chunk = udiv i32 %li_safe, %grp8\n\
     \x20 %rem = urem i32 %li_safe, %grp8\n\
     \x20 %xcd_l = and i32 %rem, 7\n\
     \x20 %hq_sub_f = lshr i32 %rem, 3\n\
     \x20 %ch8 = shl i32 %chunk, 3\n\
     \x20 %tid_f = add i32 %ch8, %xcd_l\n\
     \x20 %t_off0 = sub i32 %li, %w_full\n\
     \x20 %t_off = select i1 %in_full, i32 0, i32 %t_off0\n\
     \x20 %t_tsk = udiv i32 %t_off, %gqa_grp\n\
     \x20 %hq_sub_t = urem i32 %t_off, %gqa_grp\n\
     \x20 %tid_t = add i32 %chunks8, %t_tsk\n\
     \x20 %task_id = select i1 %in_full, i32 %tid_f, i32 %tid_t\n\
     \x20 %hq_sub = select i1 %in_full, i32 %hq_sub_f, i32 %hq_sub_t\n\
     \x20 %qs_x = udiv i32 %task_id, %nh_kv\n\
     \x20 %hkv_x = urem i32 %task_id, %nh_kv\n\
     \x20 %hkv_g = mul i32 %hkv_x, %gqa_grp\n\
     \x20 %hq_x = add i32 %hkv_g, %hq_sub\n\
     \x20 %qs_s = udiv i32 %li, %nh_q\n\
     \x20 %hq_s = urem i32 %li, %nh_q\n\
     \x20 %qs = select i1 %use_xcd, i32 %qs_x, i32 %qs_s\n\
     \x20 %hq_m = select i1 %use_xcd, i32 %hq_x, i32 %hq_s\n\
     \x20 %bx_rev = sub i32 %gq_m1, %qs\n\
     \x20 %bx_m = select i1 %caus_nz, i32 %bx_rev, i32 %qs\n\
     \x20 %can_r0 = icmp ult i32 %bx_raw, %grid_q\n\
     \x20 %can_r1 = icmp ult i32 %hq_raw, %nh_q\n\
     \x20 %can_r = and i1 %can_r0, %can_r1\n\
     \x20 %bx = select i1 %can_r, i32 %bx_m, i32 %bx_raw\n\
     \x20 %hq = select i1 %can_r, i32 %hq_m, i32 %hq_raw\n".to_owned()
}

fn emit_m8_k_load_512(out: &mut String, cfg: &CdnaM8FaCfg, pfx: &str, kv_base: &str) {
    let g_ty = if cfg.is_bf16 { "i16" } else { "half" };
    let z_val = if cfg.is_bf16 { "0" } else { "0xH0000" };
    let _ = write!(
        out,
        "  %{pfx}_kend = add i32 {kv_base}, 64\n\
         \x20 %{pfx}_f0 = icmp ule i32 %{pfx}_kend, %seq_kv\n\
         \x20 %{pfx}_fast_ok = and i1 %kv_vec_cfg, %{pfx}_f0\n\
         \x20 br i1 %{pfx}_fast_ok, label %{pfx}_fast, label %{pfx}_slow\n\
         {pfx}_fast:\n"
    );
    for c in 0..2u32 {
        let roff = c * 32;
        let _ = write!(
            out,
            "  %{pfx}_fr_{c} = add i32 %r_chunk, {roff}\n\
             \x20 %{pfx}_fg_{c} = add i32 {kv_base}, %{pfx}_fr_{c}\n\
             \x20 %{pfx}_fg64_{c} = zext i32 %{pfx}_fg_{c} to i64\n\
             \x20 %{pfx}_foff_{c} = mul i64 %{pfx}_fg64_{c}, %d64\n\
             \x20 %{pfx}_fb_{c} = add i64 %k_bh_base, %{pfx}_foff_{c}\n\
             \x20 %{pfx}_fi0_{c} = add i64 %{pfx}_fb_{c}, %dcol8_64\n\
             \x20 %{pfx}_fi_{c} = select i1 %dcol_ok, i64 %{pfx}_fi0_{c}, i64 %k_bh_base\n\
             \x20 %{pfx}_fp_{c} = getelementptr inbounds {g_ty}, ptr addrspace(1) %K, i64 %{pfx}_fi_{c}\n\
             \x20 %{pfx}_fld_{c} = load <8 x {g_ty}>, ptr addrspace(1) %{pfx}_fp_{c}, align 16\n\
             \x20 %{pfx}_fv_{c} = select i1 %dcol_ok, <8 x {g_ty}> %{pfx}_fld_{c}, <8 x {g_ty}> zeroinitializer\n"
        );
    }
    let _ = writeln!(out, "  br label %{pfx}_mrg\n\n{pfx}_slow:");
    for c in 0..2u32 {
        let roff = c * 32;
        let t = format!("{pfx}_sc{c}");
        let _ = write!(
            out,
            "  %{t}_lr = add i32 %r_chunk, {roff}\n\
             \x20 %{t}_gr = add i32 {kv_base}, %{t}_lr\n\
             \x20 %{t}_rok = icmp ult i32 %{t}_gr, %seq_kv\n\
             \x20 %{t}_gr64 = zext i32 %{t}_gr to i64\n\
             \x20 %{t}_koff = mul i64 %{t}_gr64, %d64\n\
             \x20 %{t}_krbase = add i64 %k_bh_base, %{t}_koff\n\
             \x20 %{t}_need_scl = and i1 %{t}_rok, %dcol_ok\n"
        );
        for e in 0..8u32 {
            let _ = write!(
                out,
                "  %{t}_sd{e} = add i32 %dcol8, {e}\n\
                 \x20 %{t}_sd64_{e} = zext i32 %{t}_sd{e} to i64\n\
                 \x20 %{t}_si0_{e} = add i64 %{t}_krbase, %{t}_sd64_{e}\n\
                 \x20 %{t}_sdok_{e} = icmp ult i32 %{t}_sd{e}, %d\n\
                 \x20 %{t}_eok_{e} = and i1 %{t}_need_scl, %{t}_sdok_{e}\n\
                 \x20 %{t}_si_{e} = select i1 %{t}_eok_{e}, i64 %{t}_si0_{e}, i64 %k_bh_base\n\
                 \x20 %{t}_sp_{e} = getelementptr inbounds {g_ty}, ptr addrspace(1) %K, i64 %{t}_si_{e}\n\
                 \x20 %{t}_sld_{e} = load {g_ty}, ptr addrspace(1) %{t}_sp_{e}, align 2\n\
                 \x20 %{t}_sv_{e} = select i1 %{t}_eok_{e}, {g_ty} %{t}_sld_{e}, {g_ty} {z_val}\n"
            );
        }
        emit_pack_8_elems(out, g_ty, &format!("{t}_ssp"), |e| format!("%{t}_sv_{e}"), &format!("{t}_ss_v8"));
    }
    let _ = writeln!(out, "  br label %{pfx}_mrg\n\n{pfx}_mrg:");
    for c in 0..2u32 {
        let _ = writeln!(
            out,
            "  %{pfx}_v8_{c} = phi <8 x {g_ty}> [ %{pfx}_fv_{c}, %{pfx}_fast ], [ %{pfx}_sc{c}_ss_v8, %{pfx}_slow ]"
        );
    }
}

fn emit_m8_k_store_lds_512(
    out: &mut String,
    kname: &str,
    pfx: &str,
    tag: &str,
    g_ty: &str,
    stage_i64_sym: Option<&str>,
) {
    for c in 0..2u32 {
        let roff = c * 32;
        let _ = write!(
            out,
            "  %{tag}_lr_{c} = add i32 %r_chunk, {roff}\n\
             \x20 %{tag}_v64_{c} = bitcast <8 x {g_ty}> %{pfx}_v8_{c} to <2 x i64>\n\
             \x20 %{tag}_rsh_{c} = shl i32 %{tag}_lr_{c}, 5\n\
             \x20 %{tag}_wswz_{c} = xor i32 %w2, %r_chunk15\n\
             \x20 %{tag}_w2i_{c} = shl i32 %{tag}_wswz_{c}, 1\n"
        );
        if let Some(sym) = stage_i64_sym {
            let _ = write!(
                out,
                "  %{tag}_kidx0_{c} = add i32 %{tag}_rsh_{c}, %{tag}_w2i_{c}\n\
                 \x20 %{tag}_kidx_{c} = add i32 %{tag}_kidx0_{c}, {sym}\n"
            );
        } else {
            let _ = writeln!(
                out,
                "  %{tag}_kidx_{c} = add i32 %{tag}_rsh_{c}, %{tag}_w2i_{c}"
            );
        }
        let _ = write!(
            out,
            "  %{tag}_kldsp_{c} = getelementptr inbounds i64, ptr addrspace(3) @{kname}.lds_k, i32 %{tag}_kidx_{c}\n\
             \x20 store <2 x i64> %{tag}_v64_{c}, ptr addrspace(3) %{tag}_kldsp_{c}, align 16\n"
        );
    }
}

fn emit_m8_v_load_512(out: &mut String, cfg: &CdnaM8FaCfg, pfx: &str, kv_base: &str) {
    let g_ty = if cfg.is_bf16 { "i16" } else { "half" };
    let z_val = if cfg.is_bf16 { "0" } else { "0xH0000" };
    let _ = write!(
        out,
        "  %vl_{pfx}_kend = add i32 {kv_base}, 64\n\
         \x20 %vl_{pfx}_f0 = icmp ule i32 %vl_{pfx}_kend, %seq_kv\n\
         \x20 %vl_{pfx}_fast_ok = and i1 %kv_vec_cfg, %vl_{pfx}_f0\n\
         \x20 %vl_{pfx}_rbase = shl i32 %r_chunk, 1\n\
         \x20 br i1 %vl_{pfx}_fast_ok, label %vl_{pfx}_fast, label %vl_{pfx}_slow\n\
         vl_{pfx}_fast:\n"
    );
    for r in 0..2u32 {
        let _ = write!(
            out,
            "  %vl_{pfx}_fr_{r} = add i32 %vl_{pfx}_rbase, {r}\n\
             \x20 %vl_{pfx}_fg_{r} = add i32 {kv_base}, %vl_{pfx}_fr_{r}\n\
             \x20 %vl_{pfx}_fg64_{r} = zext i32 %vl_{pfx}_fg_{r} to i64\n\
             \x20 %vl_{pfx}_foff_{r} = mul i64 %vl_{pfx}_fg64_{r}, %d64\n\
             \x20 %vl_{pfx}_fb_{r} = add i64 %v_bh_base, %vl_{pfx}_foff_{r}\n\
             \x20 %vl_{pfx}_fi0_{r} = add i64 %vl_{pfx}_fb_{r}, %dcol8_64\n\
             \x20 %vl_{pfx}_fi_{r} = select i1 %dcol_ok, i64 %vl_{pfx}_fi0_{r}, i64 %v_bh_base\n\
             \x20 %vl_{pfx}_vp_{r} = getelementptr inbounds {g_ty}, ptr addrspace(1) %V, i64 %vl_{pfx}_fi_{r}\n\
             \x20 %vl_{pfx}_fld_{r} = load <8 x {g_ty}>, ptr addrspace(1) %vl_{pfx}_vp_{r}, align 16\n\
             \x20 %vl_{pfx}_fv_{r} = select i1 %dcol_ok, <8 x {g_ty}> %vl_{pfx}_fld_{r}, <8 x {g_ty}> zeroinitializer\n"
        );
    }
    let _ = writeln!(out, "  br label %vl_{pfx}_mrg\n\nvl_{pfx}_slow:");
    for r in 0..2u32 {
        let t = format!("vl_{pfx}_sr{r}");
        let _ = write!(
            out,
            "  %{t}_lr = add i32 %vl_{pfx}_rbase, {r}\n\
             \x20 %{t}_gr = add i32 {kv_base}, %{t}_lr\n\
             \x20 %{t}_rok = icmp ult i32 %{t}_gr, %seq_kv\n\
             \x20 %{t}_gr64 = zext i32 %{t}_gr to i64\n\
             \x20 %{t}_voff = mul i64 %{t}_gr64, %d64\n\
             \x20 %{t}_vrbase = add i64 %v_bh_base, %{t}_voff\n\
             \x20 %{t}_need_scl = and i1 %{t}_rok, %dcol_ok\n\
             \x20 br i1 %{t}_need_scl, label %{t}_scl, label %{t}_zpad\n\
             {t}_scl:\n"
        );
        for e in 0..8u32 {
            let _ = write!(
                out,
                "  %{t}_sd{e} = add i32 %dcol8, {e}\n\
                 \x20 %{t}_sd64_{e} = zext i32 %{t}_sd{e} to i64\n\
                 \x20 %{t}_si_{e} = add i64 %{t}_vrbase, %{t}_sd64_{e}\n\
                 \x20 %{t}_sdok_{e} = icmp ult i32 %{t}_sd{e}, %d\n\
                 \x20 %{t}_sip_{e} = select i1 %{t}_sdok_{e}, i64 %{t}_si_{e}, i64 %v_bh_base\n\
                 \x20 %{t}_sp_{e} = getelementptr inbounds {g_ty}, ptr addrspace(1) %V, i64 %{t}_sip_{e}\n\
                 \x20 %{t}_sld_{e} = load {g_ty}, ptr addrspace(1) %{t}_sp_{e}, align 2\n\
                 \x20 %{t}_sv_{e} = select i1 %{t}_sdok_{e}, {g_ty} %{t}_sld_{e}, {g_ty} {z_val}\n"
            );
        }
        emit_pack_8_elems(out, g_ty, &format!("{t}_ssp"), |e| format!("%{t}_sv_{e}"), &format!("{t}_ss_v8"));
        let _ = write!(
            out,
            "  br label %{t}_mrg\n\
             {t}_zpad:\n  br label %{t}_mrg\n\
             {t}_mrg:\n\
             \x20 %{t}_v8 = phi <8 x {g_ty}> [ %{t}_ss_v8, %{t}_scl ], [ zeroinitializer, %{t}_zpad ]\n"
        );
    }
    let _ = writeln!(out, "  br label %vl_{pfx}_mrg\n\nvl_{pfx}_mrg:");
    for r in 0..2u32 {
        let _ = writeln!(
            out,
            "  %{pfx}_v8_{r} = phi <8 x {g_ty}> [ %vl_{pfx}_fv_{r}, %vl_{pfx}_fast ], [ %vl_{pfx}_sr{r}_v8, %vl_{pfx}_sr1_mrg ]"
        );
    }
}

fn emit_m8_v_transpose_store_lds_512(
    out: &mut String,
    kname: &str,
    pfx: &str,
    tag: &str,
    g_ty: &str,
    stage_i32_sym: Option<&str>,
) {
    for r in 0..2u32 {
        let _ = writeln!(
            out,
            "  %{tag}_vw_{r} = bitcast <8 x {g_ty}> %{pfx}_v8_{r} to <4 x i32>"
        );
    }
    for pair in 0..4u32 {
        for r in 0..2u32 {
            let _ = writeln!(
                out,
                "  %{tag}_w_{pair}_{r} = extractelement <4 x i32> %{tag}_vw_{r}, i32 {pair}"
            );
        }
        let e0 = pair * 2;
        let e1 = e0 + 1;
        let _ = write!(
            out,
            "  %{tag}_w32_{e0} = call i32 @llvm.amdgcn.perm(i32 %{tag}_w_{pair}_1, i32 %{tag}_w_{pair}_0, i32 84148480)\n\
             \x20 %{tag}_w32_{e1} = call i32 @llvm.amdgcn.perm(i32 %{tag}_w_{pair}_1, i32 %{tag}_w_{pair}_0, i32 117834498)\n"
        );
        for e in [e0, e1] {
            let off_i32 = e * 32;
            let _ = write!(
                out,
                "  %{tag}_sw_{e} = xor i32 %vt_base_sw, {e}\n\
                 \x20 %{tag}_i64_{e} = add i32 %vt_d_i64_base, %{tag}_sw_{e}\n\
                 \x20 %{tag}_i32s_{e} = shl i32 %{tag}_i64_{e}, 1\n\
                 \x20 %{tag}_i32p_{e} = or i32 %{tag}_i32s_{e}, %r_pair\n\
                 \x20 %{tag}_idx0_{e} = add i32 %{tag}_i32p_{e}, {off_i32}\n"
            );
            if let Some(sym) = stage_i32_sym {
                let _ = writeln!(
                    out,
                    "  %{tag}_idx_{e} = add i32 %{tag}_idx0_{e}, {sym}"
                );
            } else {
                let _ = writeln!(
                    out,
                    "  %{tag}_idx_{e} = bitcast i32 %{tag}_idx0_{e} to i32"
                );
            }
            let _ = write!(
                out,
                "  %{tag}_lp_{e} = getelementptr inbounds i32, ptr addrspace(3) @{kname}.lds_vt, i32 %{tag}_idx_{e}\n\
                 \x20 store i32 %{tag}_w32_{e}, ptr addrspace(3) %{tag}_lp_{e}, align 4\n"
            );
        }
    }
}

/// CDNA3/CDNA4 8-wave (`512` threads, `2 waves/SIMD`) double-buffered `Br=128, Bc=64` FlashAttention-2
/// (and Split-KV Pass-1 variant when `is_splitkv == true`):
/// * `16` Q rows/wave (`qm_tiles = 1`) cuts Q/O register usage in half for `2` waves/SIMD occupancy.
/// * Double-buffered `lds_k[2]` (`32 KiB`) + `lds_vt[2]` (`32 KiB`) = `64 KiB` LDS (`1` WG/CU).
/// * Async `K[t+1]` and `V[t+1]` global loads overlap `K@Q^T + Softmax + P@V` with only **1 barrier/tile**.
#[allow(clippy::too_many_lines)]
fn emit_cdna_m8_flash_attn_br128_8wave(
    out: &mut String,
    name: &str,
    is_bf16: bool,
    bf16_abi: crate::tile::Bf16OperandAbi,
    is_splitkv: bool,
) {
    let cfg = CdnaM8FaCfg {
        br: 64, // qm_tiles = 1 per wave across 8 waves (8 * 16 = 128 Q rows/WG)
        is_bf16,
        bf16_abi,
        is_paged: false,
    };
    let q_elem_ty = if is_bf16 { "i16" } else { "half" };
    let q_elem_zero = if is_bf16 { "0" } else { "0xH0000" };
    let op_vec_ty = if is_bf16 {
        match bf16_abi {
            crate::tile::Bf16OperandAbi::I16 => "<4 x i16>",
            crate::tile::Bf16OperandAbi::Bfloat => "<4 x bfloat>",
        }
    } else {
        "<4 x half>"
    };
    let mfma_intr = if is_bf16 {
        "llvm.amdgcn.mfma.f32.16x16x16bf16.1k"
    } else {
        "llvm.amdgcn.mfma.f32.16x16x16f16"
    };
    let barrier = "  fence syncscope(\"workgroup\") release\n  call void @llvm.amdgcn.s.barrier()\n  \
                   fence syncscope(\"workgroup\") acquire\n";

    let _ = writeln!(
        out,
        "@{name}.lds_k = internal addrspace(3) global [4096 x i64] undef, align 16\n\
         @{name}.lds_vt = internal addrspace(3) global [4096 x i64] undef, align 16"
    );
    if is_splitkv {
        let _ = writeln!(
            out,
            "define amdgpu_kernel void @{name}(ptr addrspace(1) noalias readonly %Q, \
             ptr addrspace(1) noalias readonly %K, ptr addrspace(1) noalias readonly %V, \
             ptr addrspace(1) noalias writeonly %ws_o, ptr addrspace(1) noalias writeonly %ws_ml, \
             i32 %nh_q, i32 %nh_kv, i32 %seq_q, i32 %seq_kv, i32 %d, float %scale, \
             i32 %causal, i32 %q_offset, i32 %split_kv) #8 {{"
        );
    } else {
        let _ = writeln!(
            out,
            "define amdgpu_kernel void @{name}(ptr addrspace(1) noalias readonly %Q, \
             ptr addrspace(1) noalias readonly %K, ptr addrspace(1) noalias readonly %V, \
             ptr addrspace(1) noalias writeonly %O, i32 %nh_q, i32 %nh_kv, i32 %seq_q, \
             i32 %seq_kv, i32 %d, float %scale, i32 %causal, i32 %q_offset) #8 {{"
        );
    }

    let sk_zero_chk = if is_splitkv {
        "  %sk_z = icmp eq i32 %split_kv, 0\n  %z3 = or i1 %z2, %sk_z\n  %any_z = or i1 %z0, %z3\n"
    } else {
        "  %any_z = or i1 %z0, %z2\n"
    };
    let _ = write!(
        out,
        "entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %bx_raw = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %hq_raw = call i32 @llvm.amdgcn.workgroup.id.y()\n\
         \x20 %bz_raw = call i32 @llvm.amdgcn.workgroup.id.z()\n\
         \x20 %sq_z = icmp eq i32 %seq_q, 0\n\
         \x20 %d_z = icmp eq i32 %d, 0\n\
         \x20 %nhkv_z = icmp eq i32 %nh_kv, 0\n\
         \x20 %nh_bad = icmp ult i32 %nh_q, %nh_kv\n\
         \x20 %z0 = or i1 %sq_z, %d_z\n\
         \x20 %z2 = or i1 %nhkv_z, %nh_bad\n\
         {sk_zero_chk}\
         \x20 br i1 %any_z, label %exit, label %chk_bx\n\
         chk_bx:\n\
         \x20 %qm1 = add i32 %seq_q, 127\n\
         \x20 %grid_q = lshr i32 %qm1, 7\n\
         \x20 %caus_nz = icmp ne i32 %causal, 0\n\
         \x20 %gq_m1 = sub i32 %grid_q, 1\n"
    );
    out.push_str(&emit_m8_xcd_gqa_wg_remap_ir());
    out.push_str(
        "  %q_blk = shl i32 %bx, 7\n\
         \x20 %blk_oob = icmp uge i32 %q_blk, %seq_q\n\
         \x20 br i1 %blk_oob, label %exit, label %init\n\n\
         init:\n\
         \x20 %wave = lshr i32 %tid, 6\n\
         \x20 %lane = and i32 %tid, 63\n\
         \x20 %l16 = and i32 %lane, 15\n\
         \x20 %lg = lshr i32 %lane, 4\n\
         \x20 %lk = shl i32 %lg, 2\n\
         \x20 %lgx16 = xor i32 %lane, 16\n\
         \x20 %lg_a16 = shl i32 %lgx16, 2\n\
         \x20 %lgx32 = xor i32 %lane, 32\n\
         \x20 %lg_a32 = shl i32 %lgx32, 2\n\
         \x20 %al_a0 = shl i32 %lk, 2\n\
         \x20 %al_a1 = add i32 %al_a0, 4\n\
         \x20 %al_a2 = add i32 %al_a0, 8\n\
         \x20 %al_a3 = add i32 %al_a0, 12\n",
    );
    if is_splitkv {
        out.push_str(
            "  %batch_idx = udiv i32 %bz_raw, %split_kv\n\
             \x20 %split_idx = urem i32 %bz_raw, %split_kv\n\
             \x20 %bz64 = zext i32 %batch_idx to i64\n\
             \x20 %bz_raw64 = zext i32 %bz_raw to i64\n",
        );
    } else {
        out.push_str("  %bz64 = zext i32 %bz_raw to i64\n");
    }
    out.push_str(
        "  %nhq64 = zext i32 %nh_q to i64\n\
         \x20 %nhkv64 = zext i32 %nh_kv to i64\n\
         \x20 %hq64 = zext i32 %hq to i64\n\
         \x20 %sq64 = zext i32 %seq_q to i64\n\
         \x20 %d64 = zext i32 %d to i64\n\
         \x20 %hkv = udiv i32 %hq, %gqa_grp\n\
         \x20 %hkv64 = zext i32 %hkv to i64\n\
         \x20 %q_pi = ptrtoint ptr addrspace(1) %Q to i64\n\
         \x20 %q_pm = and i64 %q_pi, 7\n\
         \x20 %q_pok = icmp eq i64 %q_pm, 0\n\
         \x20 %d_m4 = and i32 %d, 3\n\
         \x20 %d_m4ok = icmp eq i32 %d_m4, 0\n\
         \x20 %q_vec_cfg = and i1 %q_pok, %d_m4ok\n\
         \x20 %scale_log2 = fmul float %scale, 0x3FF7154760000000\n\
         \x20 %skv64 = zext i32 %seq_kv to i64\n\
         \x20 %q_end0 = add i32 %q_blk, 128\n\
         \x20 %q_end = call i32 @llvm.umin.i32(i32 %q_end0, i32 %seq_q)\n\
         \x20 %q_max = sub i32 %q_end, 1\n\
         \x20 %kv_c0 = add i32 %q_max, %q_offset\n\
         \x20 %kv_c1 = add i32 %kv_c0, 1\n\
         \x20 %kv_c_clamped = call i32 @llvm.umin.i32(i32 %kv_c1, i32 %seq_kv)\n\
         \x20 %kv_limit_wg = select i1 %caus_nz, i32 %kv_c_clamped, i32 %seq_kv\n\
         \x20 %wg_q_full = icmp ule i32 %q_end0, %seq_q\n\
         \x20 %q_blk_plus_off = add i32 %q_blk, %q_offset\n\
         \x20 %not_causal = xor i1 %caus_nz, true\n\
         \x20 %qb0 = mul i64 %bz64, %nhq64\n\
         \x20 %qh0 = add i64 %qb0, %hq64\n\
         \x20 %q_seq_stride = mul i64 %sq64, %d64\n\
         \x20 %q_bh_base = mul i64 %qh0, %q_seq_stride\n\
         \x20 %kb0 = mul i64 %bz64, %nhkv64\n\
         \x20 %kh0 = add i64 %kb0, %hkv64\n\
         \x20 %kv_seq_stride = mul i64 %skv64, %d64\n\
         \x20 %k_bh_base = mul i64 %kh0, %kv_seq_stride\n\
         \x20 %v_bh_base = add i64 %k_bh_base, 0\n\
         \x20 %wave_row_off = shl i32 %wave, 4\n\
         \x20 %q_row_tile_0 = add i32 %q_blk, %wave_row_off\n\
         \x20 %q_pos_0 = add i32 %q_row_tile_0, %l16\n\
         \x20 %q_ok_0 = icmp ult i32 %q_pos_0, %seq_q\n\
         \x20 %q_caus_lim_0 = add i32 %q_pos_0, %q_offset\n\
         \x20 %q_pos64_0 = zext i32 %q_pos_0 to i64\n\
         \x20 %q_row_str_0 = mul i64 %q_pos64_0, %d64\n\
         \x20 %q_row_base_0 = add i64 %q_bh_base, %q_row_str_0\n\
         \x20 br i1 %q_vec_cfg, label %q_ld_vec, label %q_ld_scl\n\n\
         q_ld_vec:\n",
    );
    for kd in 0..8u32 {
        let d_sub = kd * 16;
        let _ = write!(
            out,
            "  %qv_0_{kd}_d0 = add i32 %lk, {d_sub}\n\
             \x20 %qv_0_{kd}_dok = icmp ult i32 %qv_0_{kd}_d0, %d\n\
             \x20 %qv_0_{kd}_ok = and i1 %q_ok_0, %qv_0_{kd}_dok\n\
             \x20 %qv_0_{kd}_d64 = zext i32 %qv_0_{kd}_d0 to i64\n\
             \x20 %qv_0_{kd}_i0 = add i64 %q_row_base_0, %qv_0_{kd}_d64\n\
             \x20 %qv_0_{kd}_i = select i1 %qv_0_{kd}_ok, i64 %qv_0_{kd}_i0, i64 %q_bh_base\n\
             \x20 %qv_0_{kd}_p = getelementptr inbounds {q_elem_ty}, ptr addrspace(1) %Q, i64 %qv_0_{kd}_i\n\
             \x20 %qv_0_{kd}_ld = load <4 x {q_elem_ty}>, ptr addrspace(1) %qv_0_{kd}_p, align 8\n"
        );
        let dst = if is_bf16 && bf16_abi == crate::tile::Bf16OperandAbi::Bfloat {
            format!("%qv_i_0_{kd}")
        } else {
            format!("%qv_0_{kd}")
        };
        let _ = writeln!(
            out,
            "  {dst} = select i1 %qv_0_{kd}_ok, <4 x {q_elem_ty}> %qv_0_{kd}_ld, <4 x {q_elem_ty}> zeroinitializer"
        );
        if is_bf16 && bf16_abi == crate::tile::Bf16OperandAbi::Bfloat {
            let _ = writeln!(out, "  %qv_0_{kd} = bitcast <4 x i16> %qv_i_0_{kd} to <4 x bfloat>");
        }
    }
    out.push_str("  br label %q_ld_mrg\n\nq_ld_scl:\n");
    for kd in 0..8u32 {
        let d_sub = kd * 16;
        for e in 0..4u32 {
            let tag = format!("ql_0_{kd}_{e}");
            let _ = write!(
                out,
                "  %{tag}_d0 = add i32 %lk, {}\n\
                 \x20 %{tag}_dok = icmp ult i32 %{tag}_d0, %d\n\
                 \x20 %{tag}_ok = and i1 %q_ok_0, %{tag}_dok\n\
                 \x20 %{tag}_d64 = zext i32 %{tag}_d0 to i64\n\
                 \x20 %{tag}_i0 = add i64 %q_row_base_0, %{tag}_d64\n\
                 \x20 %{tag}_i = select i1 %{tag}_ok, i64 %{tag}_i0, i64 %q_bh_base\n\
                 \x20 %{tag}_p = getelementptr inbounds {q_elem_ty}, ptr addrspace(1) %Q, i64 %{tag}_i\n\
                 \x20 %{tag}_ld = load {q_elem_ty}, ptr addrspace(1) %{tag}_p, align 2\n\
                 \x20 %{tag}_v = select i1 %{tag}_ok, {q_elem_ty} %{tag}_ld, {q_elem_ty} {q_elem_zero}\n",
                d_sub + e
            );
            if e == 0 {
                let _ = writeln!(
                    out,
                    "  %qfv_0_{kd}_0 = insertelement <4 x {q_elem_ty}> poison, {q_elem_ty} %{tag}_v, i32 0"
                );
            } else {
                let prev = e - 1;
                let dst = if e == 3 {
                    if is_bf16 && bf16_abi == crate::tile::Bf16OperandAbi::Bfloat {
                        format!("%qs_i_0_{kd}")
                    } else {
                        format!("%qs_0_{kd}")
                    }
                } else {
                    format!("%qfv_0_{kd}_{e}")
                };
                let _ = writeln!(
                    out,
                    "  {dst} = insertelement <4 x {q_elem_ty}> %qfv_0_{kd}_{prev}, {q_elem_ty} %{tag}_v, i32 {e}"
                );
            }
        }
        if is_bf16 && bf16_abi == crate::tile::Bf16OperandAbi::Bfloat {
            let _ = writeln!(out, "  %qs_0_{kd} = bitcast <4 x i16> %qs_i_0_{kd} to <4 x bfloat>");
        }
    }
    out.push_str("  br label %q_ld_mrg\n\nq_ld_mrg:\n");
    for kd in 0..8u32 {
        let _ = writeln!(
            out,
            "  %qd_0_{kd} = phi {op_vec_ty} [ %qv_0_{kd}, %q_ld_vec ], [ %qs_0_{kd}, %q_ld_scl ]"
        );
    }

    if is_splitkv {
        out.push_str(
            "  %ws_zh0 = mul i64 %bz_raw64, %nhq64\n\
             \x20 %ws_zh = add i64 %ws_zh0, %hq64\n\
             \x20 %ws_ml_base = mul i64 %ws_zh, %sq64\n\
             \x20 %ws_o_base = mul i64 %ws_ml_base, %d64\n\
             \x20 %nb0 = add i32 %kv_limit_wg, 63\n\
             \x20 %nb_kv = lshr i32 %nb0, 6\n\
             \x20 %bps = udiv i32 %nb_kv, %split_kv\n\
             \x20 %sk_rem = urem i32 %nb_kv, %split_kv\n\
             \x20 %sp1 = add i32 %split_idx, 1\n\
             \x20 %sm = call i32 @llvm.umin.i32(i32 %split_idx, i32 %sk_rem)\n\
             \x20 %em = call i32 @llvm.umin.i32(i32 %sp1, i32 %sk_rem)\n\
             \x20 %sb0 = mul i32 %split_idx, %bps\n\
             \x20 %sblk = add i32 %sb0, %sm\n\
             \x20 %eb0 = mul i32 %sp1, %bps\n\
             \x20 %eblk = add i32 %eb0, %em\n\
             \x20 %kvs0 = shl i32 %sblk, 6\n\
             \x20 %kv_start = call i32 @llvm.umin.i32(i32 %kvs0, i32 %kv_limit_wg)\n\
             \x20 %kve0 = shl i32 %eblk, 6\n\
             \x20 %kv_end_s = call i32 @llvm.umin.i32(i32 %kve0, i32 %kv_limit_wg)\n",
        );
    } else {
        out.push_str(
            "  %kv_start = add i32 0, 0\n\
             \x20 %kv_end_s = add i32 %kv_limit_wg, 0\n",
        );
    }

    out.push_str(
        "  %r_chunk = lshr i32 %tid, 4\n\
         \x20 %r_chunk15 = and i32 %r_chunk, 15\n\
         \x20 %r_chunk_d4 = lshr i32 %r_chunk, 1\n\
         \x20 %r_pair = and i32 %r_chunk, 1\n\
         \x20 %w2 = and i32 %tid, 15\n\
         \x20 %vt_w2_hi = lshr i32 %w2, 1\n\
         \x20 %vt_w2_b3_0 = and i32 %w2, 1\n\
         \x20 %vt_w2_b3 = shl i32 %vt_w2_b3_0, 3\n\
         \x20 %vt_base_sw0 = xor i32 %vt_w2_b3, %vt_w2_hi\n\
         \x20 %vt_base_sw = xor i32 %vt_base_sw0, %r_chunk_d4\n\
         \x20 %dcol8 = shl i32 %w2, 3\n\
         \x20 %vt_d_i64_base = shl i32 %dcol8, 4\n\
         \x20 %dcol8_64 = zext i32 %dcol8 to i64\n\
         \x20 %dcol_ok = icmp ult i32 %dcol8, %d\n\
         \x20 %d_gt64 = icmp ugt i32 %d, 64\n\
         \x20 %dm7 = and i32 %d, 7\n\
         \x20 %d_m8 = icmp eq i32 %dm7, 0\n\
         \x20 %k_pi = ptrtoint ptr addrspace(1) %K to i64\n\
         \x20 %v_pi = ptrtoint ptr addrspace(1) %V to i64\n\
         \x20 %kv_por = or i64 %k_pi, %v_pi\n\
         \x20 %kv_pm = and i64 %kv_por, 15\n\
         \x20 %kv_pok = icmp eq i64 %kv_pm, 0\n\
         \x20 %d_ge8 = icmp uge i32 %d, 8\n\
         \x20 %kv_vc0 = and i1 %kv_pok, %d_m8\n\
         \x20 %kv_vec_cfg = and i1 %kv_vc0, %d_ge8\n\
         \x20 %has_kv_any = icmp ult i32 %kv_start, %kv_end_s\n\
         \x20 br i1 %has_kv_any, label %kv_pro, label %epi_zero\n\
         epi_zero:\n  br label %epi\n\nkv_pro:\n",
    );
    emit_m8_k_load_512(out, &cfg, "k0", "%kv_start");
    emit_m8_k_store_lds_512(out, name, "k0", "k0", q_elem_ty, None);
    out.push_str(
        "  %d_is_128 = icmp eq i32 %d, 128\n\
         \x20 %fkv_0 = and i1 %wg_q_full, %kv_vec_cfg\n\
         \x20 %fkv_1 = and i1 %fkv_0, %d_is_128\n\
         \x20 %kv_fast_c = add i32 %q_blk_plus_off, 1\n\
         \x20 %kv_fast_lim = select i1 %caus_nz, i32 %kv_fast_c, i32 %seq_kv\n\
         \x20 %kv_fast_clamped = call i32 @llvm.umin.i32(i32 %kv_fast_lim, i32 %kv_end_s)\n\
         \x20 %kv_fast_end = and i32 %kv_fast_clamped, -64\n\
         \x20 %has_fast_kv = icmp ugt i32 %kv_fast_end, %kv_start\n\
         \x20 %go_fast_kv = and i1 %fkv_1, %has_fast_kv\n\
         \x20 br i1 %go_fast_kv, label %kv_pro_fast, label %kv_pro_slow\n\n\
         kv_pro_fast:\n\
         \x20 %v0_rbase = shl i32 %r_chunk, 1\n",
    );
    for r in 0..2u32 {
        let _ = write!(
            out,
            "  %v0_r_{r} = add i32 %v0_rbase, {r}\n\
             \x20 %v0_g_{r} = add i32 %kv_start, %v0_r_{r}\n\
             \x20 %v0_g64_{r} = zext i32 %v0_g_{r} to i64\n\
             \x20 %v0_off_{r} = shl i64 %v0_g64_{r}, 7\n\
             \x20 %v0_b_{r} = add i64 %v_bh_base, %v0_off_{r}\n\
             \x20 %v0_i_{r} = add i64 %v0_b_{r}, %dcol8_64\n\
             \x20 %v0_p_{r} = getelementptr inbounds {q_elem_ty}, ptr addrspace(1) %V, i64 %v0_i_{r}\n\
             \x20 %v0_v8_{r} = load <8 x {q_elem_ty}>, ptr addrspace(1) %v0_p_{r}, align 16\n"
        );
    }
    emit_m8_v_transpose_store_lds_512(out, name, "v0", "v0_st", q_elem_ty, None);
    out.push_str(barrier);
    out.push_str(
        "  br label %kv_fast_hdr\n\n\
         kv_pro_slow:\n",
    );
    out.push_str(barrier);
    out.push_str(
        "  br label %kv_loop_pre\n\n\
         kv_fast_hdr:\n\
         \x20 %kf0 = phi i32 [ %kv_start, %kv_pro_fast ], [ %kf_next, %kv_fast_cont ]\n\
         \x20 %st_i64 = phi i32 [ 0, %kv_pro_fast ], [ %nxt_i64, %kv_fast_cont ]\n\
         \x20 %mf_cur_0 = phi float [ 0xC180000000000000, %kv_pro_fast ], [ %f_m_new_0, %kv_fast_cont ]\n\
         \x20 %lf_cur_0 = phi float [ 0.0, %kv_pro_fast ], [ %f_l_new_0, %kv_fast_cont ]\n",
    );
    for dt in 0..8u32 {
        let _ = writeln!(
            out,
            "  %oaf_0_{dt} = phi <4 x float> [ zeroinitializer, %kv_pro_fast ], [ %f_on_0_{dt}, %kv_fast_cont ]"
        );
    }
    out.push_str(
        "  %nxt_i64 = xor i32 %st_i64, 2048\n\
         \x20 %nxt_i32 = shl i32 %nxt_i64, 1\n\
         \x20 %kf_next = add i32 %kf0, 64\n\
         \x20 %has_more_fast = icmp ult i32 %kf_next, %kv_fast_end\n\
         \x20 %kf_pref = select i1 %has_more_fast, i32 %kf_next, i32 %kf0\n",
    );
    // Window 1: Prefetch V[%kf_pref] (only 8 VGPRs) across K@Q^T, store to lds_vt[%nxt_i32] before Softmax
    for r in 0..2u32 {
        let _ = write!(
            out,
            "  %fv_r_{r} = add i32 %v0_rbase, {r}\n\
             \x20 %fv_g_{r} = add i32 %kf_pref, %fv_r_{r}\n\
             \x20 %fv_g64_{r} = zext i32 %fv_g_{r} to i64\n\
             \x20 %fv_off_{r} = shl i64 %fv_g64_{r}, 7\n\
             \x20 %fv_b_{r} = add i64 %v_bh_base, %fv_off_{r}\n\
             \x20 %fv_i_{r} = add i64 %fv_b_{r}, %dcol8_64\n\
             \x20 %fv_p_{r} = getelementptr inbounds {q_elem_ty}, ptr addrspace(1) %V, i64 %fv_i_{r}\n\
             \x20 %fv_v8_{r} = load <8 x {q_elem_ty}>, ptr addrspace(1) %fv_p_{r}, align 16\n"
        );
    }
    out.push_str("  call void @llvm.amdgcn.s.setprio(i16 1)\n");
    emit_m8_kq_block_fast128(
        out,
        name,
        &cfg,
        op_vec_ty,
        mfma_intr,
        "fkq",
        "fst_",
        Some("%st_i64"),
        true,
    );
    out.push_str("  call void @llvm.amdgcn.s.setprio(i16 0)\n");
    emit_m8_v_transpose_store_lds_512(out, name, "fv", "fvt", q_elem_ty, Some("%nxt_i32"));
    emit_m8_softmax_core(
        out,
        &cfg,
        "fsoft",
        "fs",
        true,
        "%mf_cur_",
        "%lf_cur_",
        "%fst_",
        "%kf0",
        Some("f_m_new_"),
        Some("f_l_new_"),
        Some("f_avec_"),
        Some("f_pfrag_"),
        None,
    );
    // Window 2: Prefetch K[%kf_pref] (only 8 VGPRs) across P@V, store to lds_k[%nxt_i64] if continuing
    for c in 0..2u32 {
        let roff = c * 32;
        let _ = write!(
            out,
            "  %fkn_r_{c} = add i32 %r_chunk, {roff}\n\
             \x20 %fkn_g_{c} = add i32 %kf_pref, %fkn_r_{c}\n\
             \x20 %fkn_g64_{c} = zext i32 %fkn_g_{c} to i64\n\
             \x20 %fkn_off_{c} = shl i64 %fkn_g64_{c}, 7\n\
             \x20 %fkn_b_{c} = add i64 %k_bh_base, %fkn_off_{c}\n\
             \x20 %fkn_i_{c} = add i64 %fkn_b_{c}, %dcol8_64\n\
             \x20 %fkn_p_{c} = getelementptr inbounds {q_elem_ty}, ptr addrspace(1) %K, i64 %fkn_i_{c}\n\
             \x20 %fkn_v8_{c} = load <8 x {q_elem_ty}>, ptr addrspace(1) %fkn_p_{c}, align 16\n"
        );
    }
    out.push_str("  call void @llvm.amdgcn.s.setprio(i16 1)\n");
    emit_m8_pv_block_fast128(
        out,
        name,
        &cfg,
        op_vec_ty,
        mfma_intr,
        "fpv",
        "%oaf_",
        "%f_avec_",
        "%f_pfrag_",
        "f_on_",
        Some("%st_i64"),
        true,
    );
    out.push_str(
        "  call void @llvm.amdgcn.s.setprio(i16 0)\n\
         \x20 br i1 %has_more_fast, label %kv_fast_cont, label %kv_fast_exit\n\
         kv_fast_cont:\n",
    );
    emit_m8_k_store_lds_512(out, name, "fkn", "fkn_st", q_elem_ty, Some("%nxt_i64"));
    out.push_str(barrier);
    out.push_str(
        "  br label %kv_fast_hdr\n\n\
         kv_fast_exit:\n\
         \x20 %need_slow_tail = icmp ult i32 %kv_fast_end, %kv_end_s\n\
         \x20 br i1 %need_slow_tail, label %kv_fast_to_slow, label %kv_fast_to_epi\n\
         kv_fast_to_epi:\n  br label %epi\n\n\
         kv_fast_to_slow:\n",
    );
    out.push_str(barrier);
    emit_m8_k_load_512(out, &cfg, "ftsk", "%kv_fast_end");
    emit_m8_k_store_lds_512(out, name, "ftsk", "ftsk_st", q_elem_ty, None);
    out.push_str(barrier);
    out.push_str(
        "  br label %kv_loop\n\n\
         kv_loop_pre:\n  br label %kv_loop\n\n\
         kv_loop:\n\
         \x20 %kv0 = phi i32 [ %kv_start, %kv_loop_pre ], [ %kv_fast_end, %ftsk_mrg ], [ %kv0n, %kv_cont ]\n\
         \x20 %m_cur_0 = phi float [ 0xC180000000000000, %kv_loop_pre ], [ %f_m_new_0, %ftsk_mrg ], [ %m_new_0, %kv_cont ]\n\
         \x20 %l_cur_0 = phi float [ 0.0, %kv_loop_pre ], [ %f_l_new_0, %ftsk_mrg ], [ %l_new_0, %kv_cont ]\n",
    );
    for dt in 0..8u32 {
        let _ = writeln!(
            out,
            "  %oa_0_{dt} = phi <4 x float> [ zeroinitializer, %kv_loop_pre ], [ %f_on_0_{dt}, %ftsk_mrg ], [ %on_0_{dt}, %kv_cont ]"
        );
    }
    emit_m8_v_load_512(out, &cfg, "vc", "%kv0");
    emit_m8_kq_block(out, name, &cfg, op_vec_ty, mfma_intr);
    emit_m8_v_transpose_store_lds_512(out, name, "vc", "vc", q_elem_ty, None);
    out.push_str(barrier);
    out.push_str(
        "  %kv_end_t = add i32 %kv0, 64\n\
         \x20 %kv_max_t = add i32 %kv0, 63\n\
         \x20 %tkv_full = icmp ule i32 %kv_end_t, %seq_kv\n\
         \x20 %t_full = and i1 %wg_q_full, %tkv_full\n\
         \x20 %caus_sf = icmp ule i32 %kv_max_t, %q_blk_plus_off\n\
         \x20 %caus_ok = or i1 %not_causal, %caus_sf\n\
         \x20 %use_fast_soft = and i1 %t_full, %caus_ok\n\
         \x20 br i1 %use_fast_soft, label %soft_fast, label %soft_masked\n\n",
    );
    emit_m8_softmax_branch(out, &cfg, true);
    emit_m8_softmax_branch(out, &cfg, false);
    out.push_str(
        "soft_done:\n\
         \x20 %m_new_0 = phi float [ %sf_m_new_0, %soft_fast ], [ %sm_m_new_0, %soft_masked ]\n\
         \x20 %l_new_0 = phi float [ %sf_l_new_0, %soft_fast ], [ %sm_l_new_0, %soft_masked ]\n\
         \x20 %avec_0 = phi <4 x float> [ %sf_avec_0, %soft_fast ], [ %sm_avec_0, %soft_masked ]\n",
    );
    for kc in 0..4u32 {
        let _ = writeln!(
            out,
            "  %pfrag_0_{kc} = phi {op_vec_ty} [ %sf_pfrag_0_{kc}, %soft_fast ], [ %sm_pfrag_0_{kc}, %soft_masked ]"
        );
    }
    out.push_str(
        "  %kv0n = add i32 %kv0, 64\n\
         \x20 %has_next_kv = icmp ult i32 %kv0n, %kv_end_s\n\
         \x20 br label %pv_pre\n\
         pv_pre:\n\
         \x20 br i1 %has_next_kv, label %knext_ld, label %pv_entry\n\
         knext_ld:\n",
    );
    emit_m8_k_load_512(out, &cfg, "kn", "%kv0n");
    out.push_str("  br label %pv_entry\n\npv_entry:\n");
    for c in 0..2u32 {
        let _ = writeln!(
            out,
            "  %knext_v8_{c} = phi <8 x {q_elem_ty}> [ %kn_v8_{c}, %kn_mrg ], [ zeroinitializer, %pv_pre ]"
        );
    }
    out.push_str("  call void @llvm.amdgcn.s.setprio(i16 1)\n");
    let (pv_lo_exit, pv_hi_exit) =
        emit_m8_pv_block(out, name, &cfg, op_vec_ty, mfma_intr, false, true);
    for dt in 4..8u32 {
        let _ = writeln!(
            out,
            "  %on_0_{dt} = phi <4 x float> [ zeroinitializer, %{pv_lo_exit} ], [ %on_hi_0_{dt}, %{pv_hi_exit} ]"
        );
    }
    out.push_str(
        "  call void @llvm.amdgcn.s.setprio(i16 0)\n\
         \x20 br i1 %has_next_kv, label %kv_cont, label %kv_fin\n\
         kv_fin:\n  br label %epi\n\n\
         kv_cont:\n",
    );
    emit_m8_k_store_lds_512(out, name, "knext", "kn_st", q_elem_ty, None);
    out.push_str(barrier);
    out.push_str("  br label %kv_loop\n\nepi:\n");
    out.push_str(
        "  %m_fin_0 = phi float [ 0xC180000000000000, %epi_zero ], [ %f_m_new_0, %kv_fast_to_epi ], [ %m_new_0, %kv_fin ]\n\
         \x20 %l_fin_0 = phi float [ 0.0, %epi_zero ], [ %f_l_new_0, %kv_fast_to_epi ], [ %l_new_0, %kv_fin ]\n",
    );
    for dt in 0..8u32 {
        let _ = writeln!(
            out,
            "  %oa_fin_0_{dt} = phi <4 x float> [ zeroinitializer, %epi_zero ], [ %f_on_0_{dt}, %kv_fast_to_epi ], [ %on_0_{dt}, %kv_fin ]"
        );
    }

    if is_splitkv {
        // Store per-row (m_fin_0, l_fin_0) once from lg == 0 lanes and raw O_part accumulators to ws_o
        out.push_str(
            "  %is_lg0 = icmp eq i32 %lg, 0\n\
             \x20 %wr_ml = and i1 %is_lg0, %q_ok_0\n\
             \x20 br i1 %wr_ml, label %store_ml, label %ml_done\n\
             store_ml:\n\
             \x20 %ml_v0 = insertelement <2 x float> poison, float %m_fin_0, i32 0\n\
             \x20 %ml_v = insertelement <2 x float> %ml_v0, float %l_fin_0, i32 1\n\
             \x20 %ml_idx = add i64 %ws_ml_base, %q_pos64_0\n\
             \x20 %ml_p = getelementptr inbounds <2 x float>, ptr addrspace(1) %ws_ml, i64 %ml_idx\n\
             \x20 store <2 x float> %ml_v, ptr addrspace(1) %ml_p, align 8\n\
             \x20 br label %ml_done\n\
             ml_done:\n\
             \x20 %o_d_128 = icmp eq i32 %d, 128\n\
             \x20 %o_use_fast = and i1 %wg_q_full, %o_d_128\n\
             \x20 br i1 %o_use_fast, label %epi_fast_128, label %epi_slow\n\
             epi_fast_128:\n\
             \x20 %ws_l16_64 = zext i32 %l16 to i64\n",
        );
        for e in 0..4u32 {
            let _ = write!(
                out,
                "  %ws_r0_{e} = add i32 %q_row_tile_0, %lk\n\
                 \x20 %ws_r_{e} = add i32 %ws_r0_{e}, {e}\n\
                 \x20 %ws_r64_{e} = zext i32 %ws_r_{e} to i64\n\
                 \x20 %ws_rd_{e} = mul i64 %ws_r64_{e}, %d64\n\
                 \x20 %ws_rb_{e} = add i64 %ws_o_base, %ws_rd_{e}\n\
                 \x20 %ws_rc_{e} = add i64 %ws_rb_{e}, %ws_l16_64\n"
            );
        }
        for dt in 0..8u32 {
            let d_sub = (dt * 16) as u64;
            for e in 0..4u32 {
                let t = format!("wsf_{dt}_{e}");
                let _ = write!(
                    out,
                    "  %{t}_idx = add i64 %ws_rc_{e}, {d_sub}\n\
                     \x20 %{t}_vf = extractelement <4 x float> %oa_fin_0_{dt}, i32 {e}\n\
                     \x20 %{t}_p = getelementptr inbounds float, ptr addrspace(1) %ws_o, i64 %{t}_idx\n\
                     \x20 store float %{t}_vf, ptr addrspace(1) %{t}_p, align 4\n"
                );
            }
        }
        out.push_str("  br label %exit\n\nepi_slow:\n");
        let mut prev_lbl = String::new();
        let mut first = true;
        for dt in 0..8u32 {
            let d_sub = dt * 16;
            for e in 0..4u32 {
                let t = format!("os_{dt}_{e}");
                if !first {
                    let _ = writeln!(out, "{prev_lbl}:");
                }
                first = false;
                let nxt = format!("osn_{dt}_{e}");
                let _ = write!(
                    out,
                    "  %{t}_r0 = add i32 %q_row_tile_0, %lk\n\
                     \x20 %{t}_r = add i32 %{t}_r0, {e}\n\
                     \x20 %{t}_c = add i32 %l16, {d_sub}\n\
                     \x20 %{t}_rok = icmp ult i32 %{t}_r, %seq_q\n\
                     \x20 %{t}_cok = icmp ult i32 %{t}_c, %d\n\
                     \x20 %{t}_ok = and i1 %{t}_rok, %{t}_cok\n\
                     \x20 br i1 %{t}_ok, label %ost_{t}, label %{nxt}\n\
                     ost_{t}:\n  %{t}_vf = extractelement <4 x float> %oa_fin_0_{dt}, i32 {e}\n\
                     \x20 %{t}_r64 = zext i32 %{t}_r to i64\n\
                     \x20 %{t}_c64 = zext i32 %{t}_c to i64\n\
                     \x20 %{t}_rd = mul i64 %{t}_r64, %d64\n\
                     \x20 %{t}_rd0 = add i64 %ws_o_base, %{t}_rd\n\
                     \x20 %{t}_i = add i64 %{t}_rd0, %{t}_c64\n\
                     \x20 %{t}_p = getelementptr inbounds float, ptr addrspace(1) %ws_o, i64 %{t}_i\n\
                     \x20 store float %{t}_vf, ptr addrspace(1) %{t}_p, align 4\n\
                     \x20 br label %{nxt}\n"
                );
                prev_lbl = nxt;
            }
        }
        let _ = writeln!(out, "{prev_lbl}:\n  br label %exit\nexit:\n  ret void\n}}\n");
        return;
    }

    out.push_str(
        "  %l_pos_0 = fcmp ogt float %l_fin_0, 0.0\n\
         \x20 %inv_r0_0 = fdiv float 1.0, %l_fin_0\n\
         \x20 %inv_row_0 = select i1 %l_pos_0, float %inv_r0_0, float 0.0\n\
         \x20 %inv_bi_0 = bitcast float %inv_row_0 to i32\n\
         \x20 %o_d_128 = icmp eq i32 %d, 128\n\
         \x20 %o_use_fast = and i1 %wg_q_full, %o_d_128\n\
         \x20 br i1 %o_use_fast, label %epi_fast_128, label %epi_slow\n\
         epi_fast_128:\n",
    );
    emit_m8_o_stores_fast(out, 1, 8, is_bf16, "of128");
    out.push_str("  br label %exit\n\nepi_slow:\n");
    let mut prev_lbl = String::new();
    let mut first = true;
    for dt in 0..8u32 {
        let d_sub = dt * 16;
        for e in 0..4u32 {
            let t = format!("o_0_{dt}_{e}");
            if !first {
                let _ = writeln!(out, "{prev_lbl}:");
            }
            first = false;
            let nxt = format!("onx_0_{dt}_{e}");
            let _ = write!(
                out,
                "  %{t}_r0 = add i32 %q_row_tile_0, %lk\n\
                 \x20 %{t}_r = add i32 %{t}_r0, {e}\n\
                 \x20 %{t}_c = add i32 %l16, {d_sub}\n\
                 \x20 %{t}_rok = icmp ult i32 %{t}_r, %seq_q\n\
                 \x20 %{t}_cok = icmp ult i32 %{t}_c, %d\n\
                 \x20 %{t}_ok = and i1 %{t}_rok, %{t}_cok\n\
                 \x20 br i1 %{t}_ok, label %ost_{t}, label %{nxt}\n\
                 ost_{t}:\n  %{t}_oa = extractelement <4 x float> %oa_fin_0_{dt}, i32 {e}\n\
                 \x20 %{t}_ivi = call i32 @llvm.amdgcn.ds.bpermute(i32 %al_a{e}, i32 %inv_bi_0)\n\
                 \x20 %{t}_ivf = bitcast i32 %{t}_ivi to float\n\
                 \x20 %{t}_vf = fmul float %{t}_oa, %{t}_ivf\n\
                 \x20 %{t}_r64 = zext i32 %{t}_r to i64\n\
                 \x20 %{t}_c64 = zext i32 %{t}_c to i64\n\
                 \x20 %{t}_rd = mul i64 %{t}_r64, %d64\n\
                 \x20 %{t}_rd0 = add i64 %q_bh_base, %{t}_rd\n\
                 \x20 %{t}_i = add i64 %{t}_rd0, %{t}_c64\n"
            );
            if is_bf16 {
                let _ = write!(
                    out,
                    "  %{t}_vb = call i16 @__amda_f32_to_bf16(float %{t}_vf)\n\
                     \x20 %{t}_p = getelementptr inbounds i16, ptr addrspace(1) %O, i64 %{t}_i\n\
                     \x20 store i16 %{t}_vb, ptr addrspace(1) %{t}_p, align 2\n"
                );
            } else {
                let _ = write!(
                    out,
                    "  %{t}_vh = fptrunc float %{t}_vf to half\n\
                     \x20 %{t}_p = getelementptr inbounds half, ptr addrspace(1) %O, i64 %{t}_i\n\
                     \x20 store half %{t}_vh, ptr addrspace(1) %{t}_p, align 2\n"
                );
            }
            let _ = writeln!(out, "  br label %{nxt}");
            prev_lbl = nxt;
        }
    }
    let _ = writeln!(out, "{prev_lbl}:\n  br label %exit\nexit:\n  ret void\n}}\n");
}

/// Split-KV Pass-2 LSE reduction (`0 B` LDS, `256` threads/WG): merges FP32 partials `ws_o` and
/// `(m, l)` metadata `ws_ml` across `split_kv` chunks into FP16 or BF16 `O`.
fn emit_fa_splitkv_reduce_kernel(out: &mut String) {
    let name = FLASH_ATTN_SPLITKV_REDUCE;
    let _ = write!(
        out,
        "define amdgpu_kernel void @{name}(ptr addrspace(1) noalias readonly %ws_o, \
         ptr addrspace(1) noalias readonly %ws_ml, ptr addrspace(1) noalias writeonly %O, \
         i32 %nh_q, i32 %seq_q, i32 %d, i32 %batch, i32 %split_kv, i32 %is_bf16) #1 {{\n\
         entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %bx = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %sk_z = icmp eq i32 %split_kv, 0\n\
         \x20 %d_z = icmp eq i32 %d, 0\n\
         \x20 %sq_z = icmp eq i32 %seq_q, 0\n\
         \x20 %nh_z = icmp eq i32 %nh_q, 0\n\
         \x20 %b_z = icmp eq i32 %batch, 0\n\
         \x20 %z0 = or i1 %sk_z, %d_z\n\
         \x20 %z1 = or i1 %sq_z, %nh_z\n\
         \x20 %z2 = or i1 %z0, %z1\n\
         \x20 %any_z = or i1 %z2, %b_z\n\
         \x20 br i1 %any_z, label %exit, label %chk\n\
         chk:\n\
         \x20 %bx256 = shl i32 %bx, 8\n\
         \x20 %gid = add i32 %bx256, %tid\n\
         \x20 %gid64 = zext i32 %gid to i64\n\
         \x20 %nhq64 = zext i32 %nh_q to i64\n\
         \x20 %sq64 = zext i32 %seq_q to i64\n\
         \x20 %d64 = zext i32 %d to i64\n\
         \x20 %b64 = zext i32 %batch to i64\n\
         \x20 %sk64 = zext i32 %split_kv to i64\n\
         \x20 %nsq64 = mul i64 %nhq64, %sq64\n\
         \x20 %tot_rows64 = mul i64 %nsq64, %b64\n\
         \x20 %split_o_str = mul i64 %nsq64, %d64\n\
         \x20 %o_pi = ptrtoint ptr addrspace(1) %O to i64\n\
         \x20 %o_p8 = and i64 %o_pi, 7\n\
         \x20 %d_m3 = and i32 %d, 3\n\
         \x20 %v4_ok0 = icmp eq i64 %o_p8, 0\n\
         \x20 %v4_ok1 = icmp eq i32 %d_m3, 0\n\
         \x20 %is_v4 = and i1 %v4_ok0, %v4_ok1\n\
         \x20 %bf_nz = icmp ne i32 %is_bf16, 0\n\
         \x20 br i1 %is_v4, label %v4_chk, label %scl_chk\n\n\
         v4_chk:\n\
         \x20 %d4 = lshr i64 %d64, 2\n\
         \x20 %tot_v4 = mul i64 %tot_rows64, %d4\n\
         \x20 %in_v4 = icmp ult i64 %gid64, %tot_v4\n\
         \x20 br i1 %in_v4, label %v4_work, label %exit\n\
         v4_work:\n\
         \x20 %row4 = udiv i64 %gid64, %d4\n\
         \x20 %c4 = urem i64 %gid64, %d4\n\
         \x20 %col4 = shl i64 %c4, 2\n\
         \x20 %b_v4 = udiv i64 %row4, %nsq64\n\
         \x20 %hqq_v4 = urem i64 %row4, %nsq64\n\
         \x20 %bsk_v4 = mul i64 %b_v4, %sk64\n\
         \x20 %bsk_nsq_v4 = mul i64 %bsk_v4, %nsq64\n\
         \x20 %ml_base_v4 = add i64 %bsk_nsq_v4, %hqq_v4\n\
         \x20 %ob_0_v4 = mul i64 %ml_base_v4, %d64\n\
         \x20 %o_base_v4 = add i64 %ob_0_v4, %col4\n\
         \x20 br label %v4_mhdr\n\
         v4_mhdr:\n\
         \x20 %sm_v4 = phi i32 [ 0, %v4_work ], [ %smn_v4, %v4_mhdr ]\n\
         \x20 %mmax_v4 = phi float [ 0xC180000000000000, %v4_work ], [ %mmax_next_v4, %v4_mhdr ]\n\
         \x20 %sm64_v4 = zext i32 %sm_v4 to i64\n\
         \x20 %smo_v4 = mul i64 %sm64_v4, %nsq64\n\
         \x20 %mli_v4 = add i64 %ml_base_v4, %smo_v4\n\
         \x20 %mlp_v4 = getelementptr inbounds <2 x float>, ptr addrspace(1) %ws_ml, i64 %mli_v4\n\
         \x20 %mlv_v4 = load <2 x float>, ptr addrspace(1) %mlp_v4, align 8\n\
         \x20 %ms_v4 = extractelement <2 x float> %mlv_v4, i32 0\n\
         \x20 %mmax_next_v4 = call fast float @llvm.maxnum.f32(float %mmax_v4, float %ms_v4)\n\
         \x20 %smn_v4 = add i32 %sm_v4, 1\n\
         \x20 %m_more_v4 = icmp ult i32 %smn_v4, %split_kv\n\
         \x20 br i1 %m_more_v4, label %v4_mhdr, label %v4_ahdr\n\
         v4_ahdr:\n\
         \x20 %sa_v4 = phi i32 [ 0, %v4_mhdr ], [ %san_v4, %v4_ahdr ]\n\
         \x20 %ltot_v4 = phi float [ 0.0, %v4_mhdr ], [ %ltot_next_v4, %v4_ahdr ]\n\
         \x20 %oacc_v4 = phi <4 x float> [ zeroinitializer, %v4_mhdr ], [ %oacc_next_v4, %v4_ahdr ]\n\
         \x20 %sa64_v4 = zext i32 %sa_v4 to i64\n\
         \x20 %sam_v4 = mul i64 %sa64_v4, %nsq64\n\
         \x20 %mlia_v4 = add i64 %ml_base_v4, %sam_v4\n\
         \x20 %mlpa_v4 = getelementptr inbounds <2 x float>, ptr addrspace(1) %ws_ml, i64 %mlia_v4\n\
         \x20 %mlva_v4 = load <2 x float>, ptr addrspace(1) %mlpa_v4, align 8\n\
         \x20 %ms_a_v4 = extractelement <2 x float> %mlva_v4, i32 0\n\
         \x20 %ls_a_v4 = extractelement <2 x float> %mlva_v4, i32 1\n\
         \x20 %md_v4 = fsub fast float %ms_a_v4, %mmax_next_v4\n\
         \x20 %w_v4 = call fast float @llvm.exp2.f32(float %md_v4)\n\
         \x20 %ltot_next_v4 = call fast float @llvm.fma.f32(float %w_v4, float %ls_a_v4, float %ltot_v4)\n\
         \x20 %sao_v4 = mul i64 %sa64_v4, %split_o_str\n\
         \x20 %oi_v4 = add i64 %o_base_v4, %sao_v4\n\
         \x20 %op_v4 = getelementptr inbounds float, ptr addrspace(1) %ws_o, i64 %oi_v4\n\
         \x20 %ov4 = load <4 x float>, ptr addrspace(1) %op_v4, align 16\n\
         \x20 %wv0 = insertelement <4 x float> poison, float %w_v4, i32 0\n\
         \x20 %wv = shufflevector <4 x float> %wv0, <4 x float> poison, <4 x i32> zeroinitializer\n\
         \x20 %scaled_o4 = fmul fast <4 x float> %ov4, %wv\n\
         \x20 %oacc_next_v4 = fadd fast <4 x float> %oacc_v4, %scaled_o4\n\
         \x20 %san_v4 = add i32 %sa_v4, 1\n\
         \x20 %a_more_v4 = icmp ult i32 %san_v4, %split_kv\n\
         \x20 br i1 %a_more_v4, label %v4_ahdr, label %v4_store\n\
         v4_store:\n\
         \x20 %lpos_v4 = fcmp ogt float %ltot_next_v4, 0.0\n\
         \x20 %invl0_v4 = fdiv float 1.0, %ltot_next_v4\n\
         \x20 %invl_v4 = select i1 %lpos_v4, float %invl0_v4, float 0.0\n\
         \x20 %iv0 = insertelement <4 x float> poison, float %invl_v4, i32 0\n\
         \x20 %ivec = shufflevector <4 x float> %iv0, <4 x float> poison, <4 x i32> zeroinitializer\n\
         \x20 %fin4 = fmul fast <4 x float> %oacc_next_v4, %ivec\n\
         \x20 %out4_idx = add i64 %gid64, 0\n\
         \x20 %oc_i = mul i64 %row4, %d64\n\
         \x20 %oc_idx = add i64 %oc_i, %col4\n\
         \x20 br i1 %bf_nz, label %v4_bf16, label %v4_f16\n\
         v4_f16:\n\
         \x20 %h4 = fptrunc <4 x float> %fin4 to <4 x half>\n\
         \x20 %ph4 = getelementptr inbounds half, ptr addrspace(1) %O, i64 %oc_idx\n\
         \x20 store <4 x half> %h4, ptr addrspace(1) %ph4, align 8\n\
         \x20 br label %exit\n\
         v4_bf16:\n\
         \x20 %bi4 = bitcast <4 x float> %fin4 to <4 x i32>\n\
         \x20 %la4 = lshr <4 x i32> %bi4, <i32 16, i32 16, i32 16, i32 16>\n\
         \x20 %lsb4 = and <4 x i32> %la4, <i32 1, i32 1, i32 1, i32 1>\n\
         \x20 %ra4 = add <4 x i32> %bi4, <i32 32767, i32 32767, i32 32767, i32 32767>\n\
         \x20 %r4 = add <4 x i32> %ra4, %lsb4\n\
         \x20 %nan4 = fcmp uno <4 x float> %fin4, zeroinitializer\n\
         \x20 %q4 = select <4 x i1> %nan4, <4 x i32> <i32 2143289344, i32 2143289344, i32 2143289344, i32 2143289344>, <4 x i32> %r4\n\
         \x20 %s4 = lshr <4 x i32> %q4, <i32 16, i32 16, i32 16, i32 16>\n\
         \x20 %b4 = trunc <4 x i32> %s4 to <4 x i16>\n\
         \x20 %pb4 = getelementptr inbounds i16, ptr addrspace(1) %O, i64 %oc_idx\n\
         \x20 store <4 x i16> %b4, ptr addrspace(1) %pb4, align 8\n\
         \x20 br label %exit\n\n\
         scl_chk:\n\
         \x20 %tot_scl = mul i64 %tot_rows64, %d64\n\
         \x20 %in_scl = icmp ult i64 %gid64, %tot_scl\n\
         \x20 br i1 %in_scl, label %scl_work, label %exit\n\
         scl_work:\n\
         \x20 %row_s = udiv i64 %gid64, %d64\n\
         \x20 %col_s = urem i64 %gid64, %d64\n\
         \x20 %b_s = udiv i64 %row_s, %nsq64\n\
         \x20 %hqq_s = urem i64 %row_s, %nsq64\n\
         \x20 %bsk_s = mul i64 %b_s, %sk64\n\
         \x20 %bsk_nsq_s = mul i64 %bsk_s, %nsq64\n\
         \x20 %ml_base_s = add i64 %bsk_nsq_s, %hqq_s\n\
         \x20 %ob0_s = mul i64 %ml_base_s, %d64\n\
         \x20 %o_base_s = add i64 %ob0_s, %col_s\n\
         \x20 br label %scl_mhdr\n\
         scl_mhdr:\n\
         \x20 %sm_s = phi i32 [ 0, %scl_work ], [ %smn_s, %scl_mhdr ]\n\
         \x20 %mmax_s = phi float [ 0xC180000000000000, %scl_work ], [ %mmax_next_s, %scl_mhdr ]\n\
         \x20 %sm64_s = zext i32 %sm_s to i64\n\
         \x20 %smo_s = mul i64 %sm64_s, %nsq64\n\
         \x20 %mli_s = add i64 %ml_base_s, %smo_s\n\
         \x20 %mlp_s = getelementptr inbounds <2 x float>, ptr addrspace(1) %ws_ml, i64 %mli_s\n\
         \x20 %mlv_s = load <2 x float>, ptr addrspace(1) %mlp_s, align 8\n\
         \x20 %ms_s = extractelement <2 x float> %mlv_s, i32 0\n\
         \x20 %mmax_next_s = call fast float @llvm.maxnum.f32(float %mmax_s, float %ms_s)\n\
         \x20 %smn_s = add i32 %sm_s, 1\n\
         \x20 %m_more_s = icmp ult i32 %smn_s, %split_kv\n\
         \x20 br i1 %m_more_s, label %scl_mhdr, label %scl_ahdr\n\
         scl_ahdr:\n\
         \x20 %sa_s = phi i32 [ 0, %scl_mhdr ], [ %san_s, %scl_ahdr ]\n\
         \x20 %ltot_s = phi float [ 0.0, %scl_mhdr ], [ %ltot_next_s, %scl_ahdr ]\n\
         \x20 %oacc_s = phi float [ 0.0, %scl_mhdr ], [ %oacc_next_s, %scl_ahdr ]\n\
         \x20 %sa64_s = zext i32 %sa_s to i64\n\
         \x20 %sam_s = mul i64 %sa64_s, %nsq64\n\
         \x20 %mlia_s = add i64 %ml_base_s, %sam_s\n\
         \x20 %mlpa_s = getelementptr inbounds <2 x float>, ptr addrspace(1) %ws_ml, i64 %mlia_s\n\
         \x20 %mlva_s = load <2 x float>, ptr addrspace(1) %mlpa_s, align 8\n\
         \x20 %ms_a_s = extractelement <2 x float> %mlva_s, i32 0\n\
         \x20 %ls_a_s = extractelement <2 x float> %mlva_s, i32 1\n\
         \x20 %md_s = fsub fast float %ms_a_s, %mmax_next_s\n\
         \x20 %w_s = call fast float @llvm.exp2.f32(float %md_s)\n\
         \x20 %ltot_next_s = call fast float @llvm.fma.f32(float %w_s, float %ls_a_s, float %ltot_s)\n\
         \x20 %sao_s = mul i64 %sa64_s, %split_o_str\n\
         \x20 %oi_s = add i64 %o_base_s, %sao_s\n\
         \x20 %op_s = getelementptr inbounds float, ptr addrspace(1) %ws_o, i64 %oi_s\n\
         \x20 %ov_s = load float, ptr addrspace(1) %op_s, align 4\n\
         \x20 %oacc_next_s = call fast float @llvm.fma.f32(float %w_s, float %ov_s, float %oacc_s)\n\
         \x20 %san_s = add i32 %sa_s, 1\n\
         \x20 %a_more_s = icmp ult i32 %san_s, %split_kv\n\
         \x20 br i1 %a_more_s, label %scl_ahdr, label %scl_store\n\
         scl_store:\n\
         \x20 %lpos_s = fcmp ogt float %ltot_next_s, 0.0\n\
         \x20 %invl0_s = fdiv float 1.0, %ltot_next_s\n\
         \x20 %invl_s = select i1 %lpos_s, float %invl0_s, float 0.0\n\
         \x20 %fin_s = fmul fast float %oacc_next_s, %invl_s\n\
         \x20 br i1 %bf_nz, label %scl_bf16, label %scl_f16\n\
         scl_f16:\n\
         \x20 %hs = fptrunc float %fin_s to half\n\
         \x20 %phs = getelementptr inbounds half, ptr addrspace(1) %O, i64 %gid64\n\
         \x20 store half %hs, ptr addrspace(1) %phs, align 2\n\
         \x20 br label %exit\n\
         scl_bf16:\n\
         \x20 %bs = call i16 @__amda_f32_to_bf16(float %fin_s)\n\
         \x20 %pbs = getelementptr inbounds i16, ptr addrspace(1) %O, i64 %gid64\n\
         \x20 store i16 %bs, ptr addrspace(1) %pbs, align 2\n\
         \x20 br label %exit\n\
         exit:\n  ret void\n}}\n\n"
    );
}

fn emit_cdna_m8_flash_attn_kernel(
    out: &mut String,
    name: &str,
    br: u32,
    is_bf16: bool,
    bf16_abi: crate::tile::Bf16OperandAbi,
    is_paged: bool,
    enable_pingpong: bool,
) {
    let cfg = CdnaM8FaCfg {
        br,
        is_bf16,
        bf16_abi,
        is_paged,
    };
    let br_shift: u32 = if br == 128 { 7 } else { 6 };
    let qm_tiles: u32 = br / 64;
    let q_elem_ty = if is_bf16 { "i16" } else { "half" };
    let q_elem_zero = if is_bf16 { "0" } else { "0xH0000" };
    let op_vec_ty = if is_bf16 {
        match bf16_abi {
            crate::tile::Bf16OperandAbi::I16 => "<4 x i16>",
            crate::tile::Bf16OperandAbi::Bfloat => "<4 x bfloat>",
        }
    } else {
        "<4 x half>"
    };
    let mfma_intr = if is_bf16 {
        "llvm.amdgcn.mfma.f32.16x16x16bf16.1k"
    } else {
        "llvm.amdgcn.mfma.f32.16x16x16f16"
    };
    let barrier = "  fence syncscope(\"workgroup\") release\n  call void @llvm.amdgcn.s.barrier()\n  \
                   fence syncscope(\"workgroup\") acquire\n";

    let _ = writeln!(
        out,
        "@{name}.lds_k = internal addrspace(3) global [2048 x i64] undef, align 16\n\
         @{name}.lds_vt = internal addrspace(3) global [2048 x i64] undef, align 16\n"
    );
    let attr_id = if qm_tiles > 1 { "#7" } else { "#6" };
    if is_paged {
        let _ = writeln!(
            out,
            "define amdgpu_kernel void @{name}(ptr addrspace(1) noalias readonly %Q, \
             ptr addrspace(1) noalias readonly %K_cache, ptr addrspace(1) noalias readonly %V_cache, \
             ptr addrspace(1) noalias writeonly %O, ptr addrspace(1) noalias readonly %block_tables, \
             ptr addrspace(1) noalias readonly %context_lens, i32 %nh_q, i32 %nh_kv, i32 %seq_q, \
             i32 %d, i32 %block_size, i32 %max_blocks_per_seq, float %scale, i32 %causal, \
             i32 %kv_is_fp8, float %k_scale, float %v_scale) {attr_id} {{"
        );
    } else {
        let _ = writeln!(
            out,
            "define amdgpu_kernel void @{name}(ptr addrspace(1) noalias readonly %Q, \
             ptr addrspace(1) noalias readonly %K, ptr addrspace(1) noalias readonly %V, \
             ptr addrspace(1) noalias writeonly %O, i32 %nh_q, i32 %nh_kv, i32 %seq_q, \
             i32 %seq_kv, i32 %d, float %scale, i32 %causal, i32 %q_offset) {attr_id} {{"
        );
    }

    let extra_z = if is_paged {
        "  %bs_z = icmp eq i32 %block_size, 0\n\
         \x20 %nhkv_z = icmp eq i32 %nh_kv, 0\n\
         \x20 %nh_bad = icmp ult i32 %nh_q, %nh_kv\n\
         \x20 %z0 = or i1 %sq_z, %d_z\n\
         \x20 %z1 = or i1 %z0, %bs_z\n\
         \x20 %z2 = or i1 %nhkv_z, %nh_bad\n\
         \x20 %any_z = or i1 %z1, %z2\n"
    } else {
        "  %nhkv_z = icmp eq i32 %nh_kv, 0\n\
         \x20 %nh_bad = icmp ult i32 %nh_q, %nh_kv\n\
         \x20 %z0 = or i1 %sq_z, %d_z\n\
         \x20 %z1 = or i1 %nhkv_z, %nh_bad\n\
         \x20 %any_z = or i1 %z0, %z1\n"
    };
    let y_bind = if is_paged { "%hq" } else { "%hq_raw" };
    let wg_remap = if is_paged {
        "  %bx_rev = sub i32 %gq_m1, %bx_raw\n\
         \x20 %can_rev = icmp ult i32 %bx_raw, %grid_q\n\
         \x20 %do_rev = and i1 %caus_nz, %can_rev\n\
         \x20 %bx = select i1 %do_rev, i32 %bx_rev, i32 %bx_raw\n".to_owned()
    } else {
        emit_m8_xcd_gqa_wg_remap_ir()
    };
    let _ = write!(
        out,
        "entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %bx_raw = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 {y_bind} = call i32 @llvm.amdgcn.workgroup.id.y()\n\
         \x20 %bz = call i32 @llvm.amdgcn.workgroup.id.z()\n\
         \x20 %sq_z = icmp eq i32 %seq_q, 0\n\
         \x20 %d_z = icmp eq i32 %d, 0\n\
         {extra_z}\
         \x20 br i1 %any_z, label %exit, label %chk_bx\n\
         chk_bx:\n\
         \x20 %qm1 = add i32 %seq_q, {}\n\
         \x20 %grid_q = lshr i32 %qm1, {br_shift}\n\
         \x20 %caus_nz = icmp ne i32 %causal, 0\n\
         \x20 %gq_m1 = sub i32 %grid_q, 1\n\
         {wg_remap}\
         \x20 %q_blk = shl i32 %bx, {br_shift}\n\
         \x20 %blk_oob = icmp uge i32 %q_blk, %seq_q\n\
         \x20 br i1 %blk_oob, label %exit, label %init\n\n\
         init:\n",
        br - 1
    );

    out.push_str(
        "  %wave = lshr i32 %tid, 6\n\
         \x20 %wave_u = call i32 @llvm.amdgcn.readfirstlane(i32 %wave)\n\
         \x20 %is_cl1 = icmp uge i32 %wave_u, 2\n\
         \x20 %lane = and i32 %tid, 63\n\
         \x20 %l16 = and i32 %lane, 15\n\
         \x20 %lg = lshr i32 %lane, 4\n\
         \x20 %lk = shl i32 %lg, 2\n\
         \x20 %lgx16 = xor i32 %lane, 16\n\
         \x20 %lg_a16 = shl i32 %lgx16, 2\n\
         \x20 %lgx32 = xor i32 %lane, 32\n\
         \x20 %lg_a32 = shl i32 %lgx32, 2\n\
         \x20 %al_a0 = shl i32 %lk, 2\n\
         \x20 %al_a1 = add i32 %al_a0, 4\n\
         \x20 %al_a2 = add i32 %al_a0, 8\n\
         \x20 %al_a3 = add i32 %al_a0, 12\n\
         \x20 %bz64 = zext i32 %bz to i64\n\
         \x20 %nhq64 = zext i32 %nh_q to i64\n\
         \x20 %nhkv64 = zext i32 %nh_kv to i64\n\
         \x20 %hq64 = zext i32 %hq to i64\n\
         \x20 %sq64 = zext i32 %seq_q to i64\n\
         \x20 %d64 = zext i32 %d to i64\n"
    );
    if is_paged {
        out.push_str("  %gqa_grp = udiv i32 %nh_q, %nh_kv\n");
    }
    out.push_str(
        "  %hkv = udiv i32 %hq, %gqa_grp\n\
         \x20 %hkv64 = zext i32 %hkv to i64\n\
         \x20 %q_pi = ptrtoint ptr addrspace(1) %Q to i64\n\
         \x20 %q_pm = and i64 %q_pi, 7\n\
         \x20 %q_pok = icmp eq i64 %q_pm, 0\n\
         \x20 %d_m4 = and i32 %d, 3\n\
         \x20 %d_m4ok = icmp eq i32 %d_m4, 0\n\
         \x20 %q_vec_cfg = and i1 %q_pok, %d_m4ok\n",
    );

    if is_paged {
        out.push_str(
            "  %cl_ptr = getelementptr inbounds i32, ptr addrspace(1) %context_lens, i64 %bz64\n\
             \x20 %seq_kv_raw = load i32, ptr addrspace(1) %cl_ptr, align 4\n\
             \x20 %skv_neg = icmp slt i32 %seq_kv_raw, 0\n\
             \x20 %seq_kv = select i1 %skv_neg, i32 0, i32 %seq_kv_raw\n\
             \x20 %sq_le_skv = icmp ule i32 %seq_q, %seq_kv\n\
             \x20 %qoff_d = sub i32 %seq_kv, %seq_q\n\
             \x20 %qoff_v = select i1 %sq_le_skv, i32 %qoff_d, i32 0\n\
             \x20 %q_offset = select i1 %caus_nz, i32 %qoff_v, i32 0\n\
             \x20 %fp8_kv = icmp ne i32 %kv_is_fp8, 0\n\
             \x20 %sc_fp8 = fmul float %scale, %k_scale\n\
             \x20 %scale_eff = select i1 %fp8_kv, float %sc_fp8, float %scale\n\
             \x20 %eff_v_scale = select i1 %fp8_kv, float %v_scale, float 1.0\n\
             \x20 %bs64 = zext i32 %block_size to i64\n\
             \x20 %mb64 = zext i32 %max_blocks_per_seq to i64\n\
             \x20 %bt_bbase = mul i64 %bz64, %mb64\n",
        );
    } else {
        out.push_str(
            "  %scale_eff = fadd float %scale, 0.0\n\
             \x20 %eff_v_scale = fadd float 1.0, 0.0\n",
        );
    }
    let _ = write!(
        out,
        "  %scale_log2 = fmul float %scale_eff, 0x3FF7154760000000\n\
         \x20 %skv64 = zext i32 %seq_kv to i64\n\
         \x20 %q_end0 = add i32 %q_blk, {br}\n\
         \x20 %q_end = call i32 @llvm.umin.i32(i32 %q_end0, i32 %seq_q)\n\
         \x20 %q_max = sub i32 %q_end, 1\n\
         \x20 %kv_c0 = add i32 %q_max, %q_offset\n\
         \x20 %kv_c1 = add i32 %kv_c0, 1\n\
         \x20 %kv_c_clamped = call i32 @llvm.umin.i32(i32 %kv_c1, i32 %seq_kv)\n\
         \x20 %kv_limit_wg = select i1 %caus_nz, i32 %kv_c_clamped, i32 %seq_kv\n\
         \x20 %wg_q_full = icmp ule i32 %q_end0, %seq_q\n\
         \x20 %q_blk_plus_off = add i32 %q_blk, %q_offset\n\
         \x20 %not_causal = xor i1 %caus_nz, true\n\
         \x20 %qb0 = mul i64 %bz64, %nhq64\n\
         \x20 %qh0 = add i64 %qb0, %hq64\n\
         \x20 %q_seq_stride = mul i64 %sq64, %d64\n\
         \x20 %q_bh_base = mul i64 %qh0, %q_seq_stride\n"
    );
    if !is_paged {
        out.push_str(
            "  %kb0 = mul i64 %bz64, %nhkv64\n\
             \x20 %kh0 = add i64 %kb0, %hkv64\n\
             \x20 %kv_seq_stride = mul i64 %skv64, %d64\n\
             \x20 %k_bh_base = mul i64 %kh0, %kv_seq_stride\n\
             \x20 %v_bh_base = add i64 %k_bh_base, 0\n",
        );
    }

    // Q coordinates & vectorized Q preload (`<4 x half>` / `<4 x i16>` fast path with scalar fallback)
    let _ = writeln!(
        out,
        "  %wave_row_off = mul i32 %wave, {}\n\
         \x20 %q_wave_base = add i32 %q_blk, %wave_row_off",
        qm_tiles * 16
    );
    for qm in 0..qm_tiles {
        let qm_off = qm * 16;
        let _ = write!(
            out,
            "  %q_row_tile_{qm} = add i32 %q_wave_base, {qm_off}\n\
             \x20 %q_pos_{qm} = add i32 %q_row_tile_{qm}, %l16\n\
             \x20 %q_ok_{qm} = icmp ult i32 %q_pos_{qm}, %seq_q\n\
             \x20 %q_caus_lim_{qm} = add i32 %q_pos_{qm}, %q_offset\n\
             \x20 %q_pos64_{qm} = zext i32 %q_pos_{qm} to i64\n\
             \x20 %q_row_str_{qm} = mul i64 %q_pos64_{qm}, %d64\n\
             \x20 %q_row_base_{qm} = add i64 %q_bh_base, %q_row_str_{qm}\n"
        );
    }
    out.push_str("  br i1 %q_vec_cfg, label %q_ld_vec, label %q_ld_scl\n\nq_ld_vec:\n");
    for qm in 0..qm_tiles {
        for kd in 0..8u32 {
            let d_sub = kd * 16;
            let _ = write!(
                out,
                "  %qv_{qm}_{kd}_d0 = add i32 %lk, {d_sub}\n\
                 \x20 %qv_{qm}_{kd}_dok = icmp ult i32 %qv_{qm}_{kd}_d0, %d\n\
                 \x20 %qv_{qm}_{kd}_ok = and i1 %q_ok_{qm}, %qv_{qm}_{kd}_dok\n\
                 \x20 %qv_{qm}_{kd}_d64 = zext i32 %qv_{qm}_{kd}_d0 to i64\n\
                 \x20 %qv_{qm}_{kd}_i0 = add i64 %q_row_base_{qm}, %qv_{qm}_{kd}_d64\n\
                 \x20 %qv_{qm}_{kd}_i = select i1 %qv_{qm}_{kd}_ok, i64 %qv_{qm}_{kd}_i0, i64 %q_bh_base\n\
                 \x20 %qv_{qm}_{kd}_p = getelementptr inbounds {q_elem_ty}, ptr addrspace(1) %Q, i64 %qv_{qm}_{kd}_i\n\
                 \x20 %qv_{qm}_{kd}_ld = load <4 x {q_elem_ty}>, ptr addrspace(1) %qv_{qm}_{kd}_p, align 8\n"
            );
            let dst = if is_bf16 && bf16_abi == crate::tile::Bf16OperandAbi::Bfloat {
                format!("%qv_i_{qm}_{kd}")
            } else {
                format!("%qv_{qm}_{kd}")
            };
            let _ = writeln!(
                out,
                "  {dst} = select i1 %qv_{qm}_{kd}_ok, <4 x {q_elem_ty}> %qv_{qm}_{kd}_ld, <4 x {q_elem_ty}> zeroinitializer"
            );
            if is_bf16 && bf16_abi == crate::tile::Bf16OperandAbi::Bfloat {
                let _ = writeln!(
                    out,
                    "  %qv_{qm}_{kd} = bitcast <4 x i16> %qv_i_{qm}_{kd} to <4 x bfloat>"
                );
            }
        }
    }
    out.push_str("  br label %q_ld_mrg\n\nq_ld_scl:\n");
    for qm in 0..qm_tiles {
        for kd in 0..8u32 {
            let d_sub = kd * 16;
            for e in 0..4u32 {
                let tag = format!("ql_{qm}_{kd}_{e}");
                let _ = write!(
                    out,
                    "  %{tag}_d0 = add i32 %lk, {}\n\
                     \x20 %{tag}_dok = icmp ult i32 %{tag}_d0, %d\n\
                     \x20 %{tag}_ok = and i1 %q_ok_{qm}, %{tag}_dok\n\
                     \x20 %{tag}_d64 = zext i32 %{tag}_d0 to i64\n\
                     \x20 %{tag}_i0 = add i64 %q_row_base_{qm}, %{tag}_d64\n\
                     \x20 %{tag}_i = select i1 %{tag}_ok, i64 %{tag}_i0, i64 %q_bh_base\n\
                     \x20 %{tag}_p = getelementptr inbounds {q_elem_ty}, ptr addrspace(1) %Q, i64 %{tag}_i\n\
                     \x20 %{tag}_ld = load {q_elem_ty}, ptr addrspace(1) %{tag}_p, align 2\n\
                     \x20 %{tag}_v = select i1 %{tag}_ok, {q_elem_ty} %{tag}_ld, {q_elem_ty} {q_elem_zero}\n",
                    d_sub + e
                );
                if e == 0 {
                    let _ = writeln!(
                        out,
                        "  %qfv_{qm}_{kd}_0 = insertelement <4 x {q_elem_ty}> poison, {q_elem_ty} %{tag}_v, i32 0"
                    );
                } else {
                    let prev = e - 1;
                    let dst = if e == 3 {
                        if is_bf16 && bf16_abi == crate::tile::Bf16OperandAbi::Bfloat {
                            format!("%qs_i_{qm}_{kd}")
                        } else {
                            format!("%qs_{qm}_{kd}")
                        }
                    } else {
                        format!("%qfv_{qm}_{kd}_{e}")
                    };
                    let _ = writeln!(
                        out,
                        "  {dst} = insertelement <4 x {q_elem_ty}> %qfv_{qm}_{kd}_{prev}, {q_elem_ty} %{tag}_v, i32 {e}"
                    );
                }
            }
            if is_bf16 && bf16_abi == crate::tile::Bf16OperandAbi::Bfloat {
                let _ = writeln!(
                    out,
                    "  %qs_{qm}_{kd} = bitcast <4 x i16> %qs_i_{qm}_{kd} to <4 x bfloat>"
                );
            }
        }
    }
    out.push_str("  br label %q_ld_mrg\n\nq_ld_mrg:\n");
    for qm in 0..qm_tiles {
        for kd in 0..8u32 {
            let _ = writeln!(
                out,
                "  %qd_{qm}_{kd} = phi {op_vec_ty} [ %qv_{qm}_{kd}, %q_ld_vec ], [ %qs_{qm}_{kd}, %q_ld_scl ]"
            );
        }
    }

    // KV staging address config
    out.push_str(
        "  %r_chunk = lshr i32 %tid, 4\n\
         \x20 %w2 = and i32 %tid, 15\n\
         \x20 %dcol8 = shl i32 %w2, 3\n\
         \x20 %dcol8_64 = zext i32 %dcol8 to i64\n\
         \x20 %dcol_ok = icmp ult i32 %dcol8, %d\n\
         \x20 %d_gt64 = icmp ugt i32 %d, 64\n\
         \x20 %dm7 = and i32 %d, 7\n\
         \x20 %d_m8 = icmp eq i32 %dm7, 0\n",
    );
    if is_paged {
        out.push_str(
            "  %k_pi = ptrtoint ptr addrspace(1) %K_cache to i64\n\
             \x20 %v_pi = ptrtoint ptr addrspace(1) %V_cache to i64\n\
             \x20 %kv_por = or i64 %k_pi, %v_pi\n\
             \x20 %kv_pm16 = and i64 %kv_por, 15\n\
             \x20 %kv_pm8 = and i64 %kv_por, 7\n\
             \x20 %kv_pok16 = icmp eq i64 %kv_pm16, 0\n\
             \x20 %kv_pok8 = icmp eq i64 %kv_pm8, 0\n\
             \x20 %kv_vc0 = and i1 %kv_pok16, %d_m8\n\
             \x20 %kv_vec16_cfg = and i1 %kv_vc0, %dcol_ok\n\
             \x20 %kv_vf0 = and i1 %kv_pok8, %d_m8\n\
             \x20 %kv_vec8_cfg = and i1 %kv_vf0, %dcol_ok\n",
        );
    } else {
        out.push_str(
            "  %k_pi = ptrtoint ptr addrspace(1) %K to i64\n\
             \x20 %v_pi = ptrtoint ptr addrspace(1) %V to i64\n\
             \x20 %kv_por = or i64 %k_pi, %v_pi\n\
             \x20 %kv_pm = and i64 %kv_por, 15\n\
             \x20 %kv_pok = icmp eq i64 %kv_pm, 0\n\
             \x20 %d_ge8 = icmp uge i32 %d, 8\n\
             \x20 %kv_vc0 = and i1 %kv_pok, %d_m8\n\
             \x20 %kv_vec_cfg = and i1 %kv_vc0, %d_ge8\n",
        );
    }

    if is_paged {
        out.push_str(
            "  br label %kv_loop\n\nkv_loop:\n  %kv0 = phi i32 [ 0, %q_ld_mrg ], [ %kv0n, %kv_end ]\n",
        );
        for qm in 0..qm_tiles {
            let _ = write!(
                out,
                "  %m_cur_{qm} = phi float [ 0xC180000000000000, %q_ld_mrg ], [ %m_new_{qm}, %kv_end ]\n\
                 \x20 %l_cur_{qm} = phi float [ 0.0, %q_ld_mrg ], [ %l_new_{qm}, %kv_end ]\n"
            );
            for dt in 0..8u32 {
                let _ = writeln!(
                    out,
                    "  %oa_{qm}_{dt} = phi <4 x float> [ zeroinitializer, %q_ld_mrg ], [ %on_{qm}_{dt}, %kv_end ]"
                );
            }
        }
        out.push_str("  %kv_done = icmp uge i32 %kv0, %kv_limit_wg\n  br i1 %kv_done, label %epi_pre, label %kv_stage\n\nkv_stage:\n");
        emit_m8_k_stage(out, name, &cfg);
        emit_m8_v_stage(out, name, &cfg);
        out.push_str(barrier);

        emit_m8_kq_block(out, name, &cfg, op_vec_ty, mfma_intr);

        out.push_str(
            "  %kv_end_t = add i32 %kv0, 64\n\
             \x20 %kv_max_t = add i32 %kv0, 63\n\
             \x20 %tkv_full = icmp ule i32 %kv_end_t, %seq_kv\n\
             \x20 %t_full = and i1 %wg_q_full, %tkv_full\n\
             \x20 %caus_sf = icmp ule i32 %kv_max_t, %q_blk_plus_off\n\
             \x20 %caus_ok = or i1 %not_causal, %caus_sf\n\
             \x20 %use_fast_soft = and i1 %t_full, %caus_ok\n\
             \x20 br i1 %use_fast_soft, label %soft_fast, label %soft_masked\n\n",
        );
        emit_m8_softmax_branch(out, &cfg, true);
        emit_m8_softmax_branch(out, &cfg, false);
        out.push_str("soft_done:\n");
        for qm in 0..qm_tiles {
            let _ = write!(
                out,
                "  %m_new_{qm} = phi float [ %sf_m_new_{qm}, %soft_fast ], [ %sm_m_new_{qm}, %soft_masked ]\n\
                 \x20 %l_new_{qm} = phi float [ %sf_l_new_{qm}, %soft_fast ], [ %sm_l_new_{qm}, %soft_masked ]\n\
                 \x20 %avec_{qm} = phi <4 x float> [ %sf_avec_{qm}, %soft_fast ], [ %sm_avec_{qm}, %soft_masked ]\n"
            );
            for kc in 0..4u32 {
                let _ = writeln!(
                    out,
                    "  %pfrag_{qm}_{kc} = phi {op_vec_ty} [ %sf_pfrag_{qm}_{kc}, %soft_fast ], [ %sm_pfrag_{qm}_{kc}, %soft_masked ]"
                );
            }
        }

        let (pv_lo_exit, pv_hi_exit) = emit_m8_pv_block(out, name, &cfg, op_vec_ty, mfma_intr, enable_pingpong, false);
        for qm in 0..qm_tiles {
            for dt in 4..8u32 {
                let _ = writeln!(
                    out,
                    "  %on_{qm}_{dt} = phi <4 x float> [ zeroinitializer, %{pv_lo_exit} ], [ %on_hi_{qm}_{dt}, %{pv_hi_exit} ]"
                );
            }
        }
        if enable_pingpong {
            out.push_str("  call void @llvm.amdgcn.s.setprio(i16 0)\n");
        }
        out.push_str(barrier);
        out.push_str("  %kv0n = add i32 %kv0, 64\n  br label %kv_loop\n\nepi_pre:\n  br label %epi\n");
    } else {
        // Non-paged pipelined path:
        // * `kv_pro` loads K[0] -> `lds_k`, barriers.
        // * When `d == 128 && wg_q_full && kv_vec_cfg && kv_fast_end >= 64`, enters branch-free
        //   unmasked `kv_fast_loop` (bare `<8 x elem>` V/K loads without select/phi stalls, `sched.barrier`
        //   between every `kd`/`kc` MFMA step), then drains any remaining tail in general `kv_loop`.
        out.push_str(
            "  %has_kv_any = icmp ugt i32 %kv_limit_wg, 0\n\
             \x20 br i1 %has_kv_any, label %kv_pro, label %epi_zero\n\
             epi_zero:\n  br label %epi\n\nkv_pro:\n",
        );
        emit_m8_k_load(out, &cfg, "k0", "0");
        emit_m8_k_store_lds(out, name, "k0", "k0", q_elem_ty);
        out.push_str(barrier);
        out.push_str(
            "  %d_is_128 = icmp eq i32 %d, 128\n\
             \x20 %fkv_0 = and i1 %wg_q_full, %kv_vec_cfg\n\
             \x20 %fkv_1 = and i1 %fkv_0, %d_is_128\n\
             \x20 %kv_fast_c = add i32 %q_blk_plus_off, 1\n\
             \x20 %kv_fast_lim = select i1 %caus_nz, i32 %kv_fast_c, i32 %seq_kv\n\
             \x20 %kv_fast_clamped = call i32 @llvm.umin.i32(i32 %kv_fast_lim, i32 %kv_limit_wg)\n\
             \x20 %kv_fast_end = and i32 %kv_fast_clamped, -64\n\
             \x20 %seq_kv_m1 = sub i32 %seq_kv, 1\n\
             \x20 %has_fast_kv = icmp uge i32 %kv_fast_end, 64\n\
             \x20 %go_fast_kv = and i1 %fkv_1, %has_fast_kv\n\
             \x20 br i1 %go_fast_kv, label %kv_fast_pre, label %kv_loop_pre\n\n\
             kv_fast_pre:\n  br label %kv_fast_hdr\n\n\
             kv_fast_hdr:\n  %kf0 = phi i32 [ 0, %kv_fast_pre ], [ %kf_next, %kv_fast_cont ]\n",
        );
        for qm in 0..qm_tiles {
            let _ = write!(
                out,
                "  %mf_cur_{qm} = phi float [ 0xC180000000000000, %kv_fast_pre ], [ %f_m_new_{qm}, %kv_fast_cont ]\n\
                 \x20 %lf_cur_{qm} = phi float [ 0.0, %kv_fast_pre ], [ %f_l_new_{qm}, %kv_fast_cont ]\n"
            );
            for dt in 0..8u32 {
                let _ = writeln!(
                    out,
                    "  %oaf_{qm}_{dt} = phi <4 x float> [ zeroinitializer, %kv_fast_pre ], [ %f_on_{qm}_{dt}, %kv_fast_cont ]"
                );
            }
        }
        // Bare unbranched V[kf0] loads (ZERO select/phi -> async latency hidden under K@Q^T MFMAs)
        out.push_str("  %fvr_base = shl i32 %r_chunk, 2\n");
        for r in 0..4u32 {
            let _ = write!(
                out,
                "  %fv_r_{r} = add i32 %fvr_base, {r}\n\
                 \x20 %fv_g_{r} = add i32 %kf0, %fv_r_{r}\n\
                 \x20 %fv_g64_{r} = zext i32 %fv_g_{r} to i64\n\
                 \x20 %fv_off_{r} = shl i64 %fv_g64_{r}, 7\n\
                 \x20 %fv_b_{r} = add i64 %v_bh_base, %fv_off_{r}\n\
                 \x20 %fv_i_{r} = add i64 %fv_b_{r}, %dcol8_64\n\
                 \x20 %fv_p_{r} = getelementptr inbounds {q_elem_ty}, ptr addrspace(1) %V, i64 %fv_i_{r}\n\
                 \x20 %fv_v8_{r} = load <8 x {q_elem_ty}>, ptr addrspace(1) %fv_p_{r}, align 16\n"
            );
        }
        out.push_str("  call void @llvm.amdgcn.s.setprio(i16 1)\n");
        emit_m8_kq_block_fast128(out, name, &cfg, op_vec_ty, mfma_intr, "fkq", "fst_", None, true);
        out.push_str("  call void @llvm.amdgcn.s.setprio(i16 0)\n");
        emit_m8_v_transpose_store_lds(out, name, "fv", "fvt", q_elem_ty, "%r_chunk");
        emit_m8_softmax_core(
            out,
            &cfg,
            "fsoft",
            "fs",
            true,
            "%mf_cur_",
            "%lf_cur_",
            "%fst_",
            "%kf0",
            Some("f_m_new_"),
            Some("f_l_new_"),
            Some("f_avec_"),
            Some("f_pfrag_"),
            None,
        );
        // Issue speculative in-bounds K[kf0+64] global loads BEFORE barrier/P@V to hide HBM latency
        out.push_str("  %kf_next = add i32 %kf0, 64\n");
        for c in 0..4u32 {
            let roff = c * 16;
            let _ = write!(
                out,
                "  %fkn_r_{c} = add i32 %r_chunk, {roff}\n\
                 \x20 %fkn_g0_{c} = add i32 %kf_next, %fkn_r_{c}\n\
                 \x20 %fkn_g_{c} = call i32 @llvm.umin.i32(i32 %fkn_g0_{c}, i32 %seq_kv_m1)\n\
                 \x20 %fkn_g64_{c} = zext i32 %fkn_g_{c} to i64\n\
                 \x20 %fkn_off_{c} = shl i64 %fkn_g64_{c}, 7\n\
                 \x20 %fkn_b_{c} = add i64 %k_bh_base, %fkn_off_{c}\n\
                 \x20 %fkn_i_{c} = add i64 %fkn_b_{c}, %dcol8_64\n\
                 \x20 %fkn_p_{c} = getelementptr inbounds {q_elem_ty}, ptr addrspace(1) %K, i64 %fkn_i_{c}\n\
                 \x20 %fkn_v8_{c} = load <8 x {q_elem_ty}>, ptr addrspace(1) %fkn_p_{c}, align 16\n"
            );
        }
        out.push_str(barrier);
        out.push_str("  call void @llvm.amdgcn.s.setprio(i16 1)\n");
        emit_m8_pv_block_fast128(out, name, &cfg, op_vec_ty, mfma_intr, "fpv", "%oaf_", "%f_avec_", "%f_pfrag_", "f_on_", None, false);
        out.push_str("  call void @llvm.amdgcn.s.setprio(i16 0)\n");
        emit_m8_k_store_lds(out, name, "fkn", "fkn_st", q_elem_ty);
        out.push_str(barrier);
        out.push_str(
            "  %has_more_fast = icmp ult i32 %kf_next, %kv_fast_end\n\
             \x20 br i1 %has_more_fast, label %kv_fast_cont, label %kv_fast_exit\n\
             kv_fast_cont:\n\
             \x20 br label %kv_fast_hdr\n\n\
             kv_fast_exit:\n\
             \x20 %need_slow_tail = icmp ult i32 %kv_fast_end, %kv_limit_wg\n\
             \x20 br i1 %need_slow_tail, label %kv_fast_to_slow, label %kv_fast_to_epi\n\
             kv_fast_to_epi:\n  br label %epi\n\n\
             kv_fast_to_slow:\n",
        );
        emit_m8_k_load(out, &cfg, "ftsk", "%kv_fast_end");
        emit_m8_k_store_lds(out, name, "ftsk", "ftsk_st", q_elem_ty);
        out.push_str(barrier);
        out.push_str(
            "  br label %kv_loop\n\n\
             kv_loop_pre:\n  br label %kv_loop\n\n\
             kv_loop:\n\
             \x20 %kv0 = phi i32 [ 0, %kv_loop_pre ], [ %kv_fast_end, %ftsk_mrg ], [ %kv0n, %kv_cont ]\n",
        );
        for qm in 0..qm_tiles {
            let _ = write!(
                out,
                "  %m_cur_{qm} = phi float [ 0xC180000000000000, %kv_loop_pre ], [ %f_m_new_{qm}, %ftsk_mrg ], [ %m_new_{qm}, %kv_cont ]\n\
                 \x20 %l_cur_{qm} = phi float [ 0.0, %kv_loop_pre ], [ %f_l_new_{qm}, %ftsk_mrg ], [ %l_new_{qm}, %kv_cont ]\n"
            );
            for dt in 0..8u32 {
                let _ = writeln!(
                    out,
                    "  %oa_{qm}_{dt} = phi <4 x float> [ zeroinitializer, %kv_loop_pre ], [ %f_on_{qm}_{dt}, %ftsk_mrg ], [ %on_{qm}_{dt}, %kv_cont ]"
                );
            }
        }
        // Issue V[kv0] global load BEFORE Q@K^T MFMAs
        emit_m8_v_load(out, &cfg, "vc", "%kv0");

        // Step A: S^T = K @ Q^T (hides V[kv0] global load latency)
        emit_m8_kq_block(out, name, &cfg, op_vec_ty, mfma_intr);

        // Transpose V[kv0] (in regs) -> lds_vt BEFORE softmax so %vc_v8 frees 16 VGPRs across softmax
        emit_m8_v_transpose_store_lds(out, name, "vc", "vc", q_elem_ty, "%r_chunk");
        out.push_str(barrier);

        // Step B: Softmax
        out.push_str(
            "  %kv_end_t = add i32 %kv0, 64\n\
             \x20 %kv_max_t = add i32 %kv0, 63\n\
             \x20 %tkv_full = icmp ule i32 %kv_end_t, %seq_kv\n\
             \x20 %t_full = and i1 %wg_q_full, %tkv_full\n\
             \x20 %caus_sf = icmp ule i32 %kv_max_t, %q_blk_plus_off\n\
             \x20 %caus_ok = or i1 %not_causal, %caus_sf\n\
             \x20 %use_fast_soft = and i1 %t_full, %caus_ok\n\
             \x20 br i1 %use_fast_soft, label %soft_fast, label %soft_masked\n\n",
        );
        emit_m8_softmax_branch(out, &cfg, true);
        emit_m8_softmax_branch(out, &cfg, false);
        out.push_str("soft_done:\n");
        for qm in 0..qm_tiles {
            let _ = write!(
                out,
                "  %m_new_{qm} = phi float [ %sf_m_new_{qm}, %soft_fast ], [ %sm_m_new_{qm}, %soft_masked ]\n\
                 \x20 %l_new_{qm} = phi float [ %sf_l_new_{qm}, %soft_fast ], [ %sm_l_new_{qm}, %soft_masked ]\n\
                 \x20 %avec_{qm} = phi <4 x float> [ %sf_avec_{qm}, %soft_fast ], [ %sm_avec_{qm}, %soft_masked ]\n"
            );
            for kc in 0..4u32 {
                let _ = writeln!(
                    out,
                    "  %pfrag_{qm}_{kc} = phi {op_vec_ty} [ %sf_pfrag_{qm}_{kc}, %soft_fast ], [ %sm_pfrag_{qm}_{kc}, %soft_masked ]"
                );
            }
        }
        out.push_str(
            "  %kv0n = add i32 %kv0, 64\n\
             \x20 %has_next_kv = icmp ult i32 %kv0n, %kv_limit_wg\n\
             \x20 br label %pv_pre\n\
             pv_pre:\n\
             \x20 br i1 %has_next_kv, label %knext_ld, label %pv_entry\n\
             knext_ld:\n",
        );
        emit_m8_k_load(out, &cfg, "kn", "%kv0n");
        out.push_str("  br label %pv_entry\n\npv_entry:\n");
        for c in 0..4u32 {
            let _ = writeln!(
                out,
                "  %knext_v8_{c} = phi <8 x {q_elem_ty}> [ %kn_v8_{c}, %kn_mrg ], [ zeroinitializer, %pv_pre ]"
            );
        }

        // Step C: O += P @ V (hides K[kv0+64] global load latency)
        let (pv_lo_exit, pv_hi_exit) = emit_m8_pv_block(out, name, &cfg, op_vec_ty, mfma_intr, enable_pingpong, false);
        for qm in 0..qm_tiles {
            for dt in 4..8u32 {
                let _ = writeln!(
                    out,
                    "  %on_{qm}_{dt} = phi <4 x float> [ zeroinitializer, %{pv_lo_exit} ], [ %on_hi_{qm}_{dt}, %{pv_hi_exit} ]"
                );
            }
        }
        if enable_pingpong {
            out.push_str("  call void @llvm.amdgcn.s.setprio(i16 0)\n");
        }
        out.push_str(
            "  br i1 %has_next_kv, label %kv_cont, label %kv_fin\n\
             kv_fin:\n  br label %epi\n\n\
             kv_cont:\n",
        );
        emit_m8_k_store_lds(out, name, "knext", "kn_st", q_elem_ty);
        out.push_str(barrier);
        out.push_str("  br label %kv_loop\n");
    }

    // Shared normalized O epilogue (fast unbranched 128/64 path + boundary fallback)
    out.push_str("\nepi:\n");
    if is_paged {
        for qm in 0..qm_tiles {
            let _ = writeln!(
                out,
                "  %l_fin_{qm} = bitcast float %l_cur_{qm} to float"
            );
            for dt in 0..8u32 {
                let _ = writeln!(
                    out,
                    "  %oa_fin_{qm}_{dt} = bitcast <4 x float> %oa_{qm}_{dt} to <4 x float>"
                );
            }
        }
    } else {
        for qm in 0..qm_tiles {
            let _ = writeln!(
                out,
                "  %l_fin_{qm} = phi float [ 0.0, %epi_zero ], [ %f_l_new_{qm}, %kv_fast_to_epi ], [ %l_new_{qm}, %kv_fin ]"
            );
            for dt in 0..8u32 {
                let _ = writeln!(
                    out,
                    "  %oa_fin_{qm}_{dt} = phi <4 x float> [ zeroinitializer, %epi_zero ], [ %f_on_{qm}_{dt}, %kv_fast_to_epi ], [ %on_{qm}_{dt}, %kv_fin ]"
                );
            }
        }
    }

    for qm in 0..qm_tiles {
        let _ = write!(
            out,
            "  %l_pos_{qm} = fcmp ogt float %l_fin_{qm}, 0.0\n\
             \x20 %inv_r0_{qm} = fdiv float %eff_v_scale, %l_fin_{qm}\n\
             \x20 %inv_row_{qm} = select i1 %l_pos_{qm}, float %inv_r0_{qm}, float 0.0\n\
             \x20 %inv_bi_{qm} = bitcast float %inv_row_{qm} to i32\n"
        );
    }

    // Fast unbranched O store for full Q workgroups with d == 128; boundary fallback otherwise
    out.push_str(
        "  %o_d_128 = icmp eq i32 %d, 128\n\
         \x20 %o_use_fast = and i1 %wg_q_full, %o_d_128\n\
         \x20 br i1 %o_use_fast, label %epi_fast_128, label %epi_slow\n\
         epi_fast_128:\n",
    );
    emit_m8_o_stores_fast(out, qm_tiles, 8, is_bf16, "of128");
    out.push_str("  br label %exit\n\nepi_slow:\n");

    let mut prev_lbl = String::new();
    let mut first = true;
    for qm in 0..qm_tiles {
        for dt in 0..8u32 {
            let d_sub = dt * 16;
            for e in 0..4u32 {
                let t = format!("o_{qm}_{dt}_{e}");
                if !first {
                    let _ = writeln!(out, "{prev_lbl}:");
                }
                first = false;
                let nxt = format!("onx_{qm}_{dt}_{e}");
                let _ = write!(
                    out,
                    "  %{t}_r0 = add i32 %q_row_tile_{qm}, %lk\n\
                     \x20 %{t}_r = add i32 %{t}_r0, {e}\n\
                     \x20 %{t}_c = add i32 %l16, {d_sub}\n\
                     \x20 %{t}_rok = icmp ult i32 %{t}_r, %seq_q\n\
                     \x20 %{t}_cok = icmp ult i32 %{t}_c, %d\n\
                     \x20 %{t}_ok = and i1 %{t}_rok, %{t}_cok\n\
                     \x20 br i1 %{t}_ok, label %ost_{t}, label %{nxt}\n\
                     ost_{t}:\n  %{t}_oa = extractelement <4 x float> %oa_fin_{qm}_{dt}, i32 {e}\n\
                     \x20 %{t}_ivi = call i32 @llvm.amdgcn.ds.bpermute(i32 %al_a{e}, i32 %inv_bi_{qm})\n\
                     \x20 %{t}_ivf = bitcast i32 %{t}_ivi to float\n\
                     \x20 %{t}_vf = fmul float %{t}_oa, %{t}_ivf\n\
                     \x20 %{t}_r64 = zext i32 %{t}_r to i64\n\
                     \x20 %{t}_c64 = zext i32 %{t}_c to i64\n\
                     \x20 %{t}_rd = mul i64 %{t}_r64, %d64\n\
                     \x20 %{t}_rd0 = add i64 %q_bh_base, %{t}_rd\n\
                     \x20 %{t}_i = add i64 %{t}_rd0, %{t}_c64\n"
                );
                if is_bf16 {
                    let _ = write!(
                        out,
                        "  %{t}_vb = call i16 @__amda_f32_to_bf16(float %{t}_vf)\n\
                         \x20 %{t}_p = getelementptr inbounds i16, ptr addrspace(1) %O, i64 %{t}_i\n\
                         \x20 store i16 %{t}_vb, ptr addrspace(1) %{t}_p, align 2\n"
                    );
                } else {
                    let _ = write!(
                        out,
                        "  %{t}_vh = fptrunc float %{t}_vf to half\n\
                         \x20 %{t}_p = getelementptr inbounds half, ptr addrspace(1) %O, i64 %{t}_i\n\
                         \x20 store half %{t}_vh, ptr addrspace(1) %{t}_p, align 2\n"
                    );
                }
                let _ = writeln!(out, "  br label %{nxt}");
                prev_lbl = nxt;
            }
        }
    }
    let _ = writeln!(out, "{prev_lbl}:\n  br label %exit\nexit:\n  ret void\n}}\n");
}

fn emit_m8_o_stores_fast(
    out: &mut String,
    qm_tiles: u32,
    n_dt: u32,
    is_bf16: bool,
    pfx: &str,
) {
    let _ = writeln!(out, "  %{pfx}_l16_64 = zext i32 %l16 to i64");
    for qm in 0..qm_tiles {
        for e in 0..4u32 {
            let _ = write!(
                out,
                "  %{pfx}_{qm}_r0_{e} = add i32 %q_row_tile_{qm}, %lk\n\
                 \x20 %{pfx}_{qm}_r_{e} = add i32 %{pfx}_{qm}_r0_{e}, {e}\n\
                 \x20 %{pfx}_{qm}_r64_{e} = zext i32 %{pfx}_{qm}_r_{e} to i64\n\
                 \x20 %{pfx}_{qm}_rd_{e} = mul i64 %{pfx}_{qm}_r64_{e}, %d64\n\
                 \x20 %{pfx}_{qm}_rbase_{e} = add i64 %q_bh_base, %{pfx}_{qm}_rd_{e}\n\
                 \x20 %{pfx}_{qm}_rc_{e} = add i64 %{pfx}_{qm}_rbase_{e}, %{pfx}_l16_64\n"
            );
        }
    }
    for qm in 0..qm_tiles {
        for e in 0..4u32 {
            let _ = write!(
                out,
                "  %{pfx}_iv_i_{qm}_{e} = call i32 @llvm.amdgcn.ds.bpermute(i32 %al_a{e}, i32 %inv_bi_{qm})\n\
                 \x20 %{pfx}_iv_f_{qm}_{e} = bitcast i32 %{pfx}_iv_i_{qm}_{e} to float\n"
            );
            if e == 0 {
                let _ = writeln!(
                    out,
                    "  %{pfx}_iv_v_{qm}_0 = insertelement <4 x float> poison, float %{pfx}_iv_f_{qm}_0, i32 0"
                );
            } else {
                let prev = e - 1;
                let dst = if e == 3 {
                    format!("%{pfx}_ivec_{qm}")
                } else {
                    format!("%{pfx}_iv_v_{qm}_{e}")
                };
                let _ = writeln!(
                    out,
                    "  {dst} = insertelement <4 x float> %{pfx}_iv_v_{qm}_{prev}, float %{pfx}_iv_f_{qm}_{e}, i32 {e}"
                );
            }
        }
        for dt in 0..n_dt {
            let d_sub = (dt * 16) as u64;
            let _ = writeln!(
                out,
                "  %{pfx}_{qm}_ofn_{dt} = fmul fast <4 x float> %oa_fin_{qm}_{dt}, %{pfx}_ivec_{qm}"
            );
            if !is_bf16 {
                let _ = writeln!(
                    out,
                    "  %{pfx}_{qm}_h4_{dt} = fptrunc <4 x float> %{pfx}_{qm}_ofn_{dt} to <4 x half>"
                );
            }
            for e in 0..4u32 {
                let t = format!("{pfx}_{qm}_{dt}_{e}");
                let _ = writeln!(out, "  %{t}_i2 = add i64 %{pfx}_{qm}_rc_{e}, {d_sub}");
                if is_bf16 {
                    let _ = write!(
                        out,
                        "  %{t}_vf = extractelement <4 x float> %{pfx}_{qm}_ofn_{dt}, i32 {e}\n\
                         \x20 %{t}_vb = call i16 @__amda_f32_to_bf16(float %{t}_vf)\n\
                         \x20 %{t}_p = getelementptr inbounds i16, ptr addrspace(1) %O, i64 %{t}_i2\n\
                         \x20 store i16 %{t}_vb, ptr addrspace(1) %{t}_p, align 2\n"
                    );
                } else {
                    let _ = write!(
                        out,
                        "  %{t}_vh = extractelement <4 x half> %{pfx}_{qm}_h4_{dt}, i32 {e}\n\
                         \x20 %{t}_p = getelementptr inbounds half, ptr addrspace(1) %O, i64 %{t}_i2\n\
                         \x20 store half %{t}_vh, ptr addrspace(1) %{t}_p, align 2\n"
                    );
                }
            }
        }
    }
}

/// Pipelined `S^T = K @ Q^T` with `sched.barrier(0)` around every `kd` step to prevent
/// LLVM from reordering `kd` across `kc` (eliminates 16-cycle RAW MFMA serialization stalls).
fn emit_m8_kq_block(
    out: &mut String,
    name: &str,
    cfg: &CdnaM8FaCfg,
    op_vec_ty: &str,
    mfma_intr: &str,
) {
    let qm_tiles = cfg.br / 64;
    let use_lookahead = true;
    let emit_k_ds_read = |out: &mut String, kd: u32, pfx: &str| {
        let w_base = kd * 4;
        for kc in 0..4u32 {
            let _ = write!(
                out,
                "  %{pfx}_kw_{kc}_{kd} = add i32 %lg, {w_base}\n\
                 \x20 %{pfx}_kw_swz_{kc}_{kd} = xor i32 %{pfx}_kw_{kc}_{kd}, %kq_sw\n\
                 \x20 %{pfx}_ki_{kc}_{kd} = add i32 %{pfx}_krs_{kc}, %{pfx}_kw_swz_{kc}_{kd}\n\
                 \x20 %{pfx}_kp_{kc}_{kd} = getelementptr inbounds i64, ptr addrspace(3) @{name}.lds_k, i32 %{pfx}_ki_{kc}_{kd}\n\
                 \x20 %{pfx}_k64_{kc}_{kd} = load i64, ptr addrspace(3) %{pfx}_kp_{kc}_{kd}, align 8\n\
                 \x20 %{pfx}_kf_{kc}_{kd} = bitcast i64 %{pfx}_k64_{kc}_{kd} to {op_vec_ty}\n"
            );
        }
    };

    out.push_str("  br label %kq_lo\n\nkq_lo:\n  %kq_sw = shl i32 %l16, 1\n");
    for kc in 0..4u32 {
        let kc_r = kc * 16;
        let _ = write!(
            out,
            "  %kql_kr_{kc} = add i32 %l16, {kc_r}\n\
             \x20 %kql_krs_{kc} = shl i32 %kql_kr_{kc}, 5\n"
        );
    }
    let mut cur_st = vec![vec!["zeroinitializer".to_owned(); 4]; qm_tiles as usize];
    if use_lookahead {
        emit_k_ds_read(out, 0, "kql");
    }
    for kd in 0..4u32 {
        out.push_str("  call void @llvm.amdgcn.sched.barrier(i32 0)\n");
        if use_lookahead {
            if kd < 3 {
                emit_k_ds_read(out, kd + 1, "kql");
            }
        } else {
            emit_k_ds_read(out, kd, "kql");
        }
        for kc in 0..4u32 {
            for qm in 0..qm_tiles {
                let dst = format!("%st_lo_{qm}_{kc}_{kd}");
                let _ = writeln!(
                    out,
                    "  {dst} = call <4 x float> @{mfma_intr}({op_vec_ty} %kql_kf_{kc}_{kd}, {op_vec_ty} %qd_{qm}_{kd}, <4 x float> {}, i32 0, i32 0, i32 0)",
                    cur_st[qm as usize][kc as usize]
                );
                cur_st[qm as usize][kc as usize] = dst;
            }
        }
        if use_lookahead && kd < 3 {
            let n_mfma = 4 * qm_tiles;
            let _ = write!(
                out,
                "  call void @llvm.amdgcn.sched.group.barrier(i32 256, i32 4, i32 0)\n\
                 \x20 call void @llvm.amdgcn.sched.group.barrier(i32 8, i32 {n_mfma}, i32 0)\n"
            );
        }
    }
    out.push_str("  call void @llvm.amdgcn.sched.barrier(i32 0)\n  br i1 %d_gt64, label %kq_hi, label %kq_done\n\nkq_hi:\n");
    for kc in 0..4u32 {
        let kc_r = kc * 16;
        let _ = write!(
            out,
            "  %kqh_kr_{kc} = add i32 %l16, {kc_r}\n\
             \x20 %kqh_krs_{kc} = shl i32 %kqh_kr_{kc}, 5\n"
        );
    }
    if use_lookahead {
        emit_k_ds_read(out, 4, "kqh");
    }
    for kd in 4..8u32 {
        out.push_str("  call void @llvm.amdgcn.sched.barrier(i32 0)\n");
        if use_lookahead {
            if kd < 7 {
                emit_k_ds_read(out, kd + 1, "kqh");
            }
        } else {
            emit_k_ds_read(out, kd, "kqh");
        }
        for kc in 0..4u32 {
            for qm in 0..qm_tiles {
                let dst = format!("%st_hi_{qm}_{kc}_{kd}");
                let _ = writeln!(
                    out,
                    "  {dst} = call <4 x float> @{mfma_intr}({op_vec_ty} %kqh_kf_{kc}_{kd}, {op_vec_ty} %qd_{qm}_{kd}, <4 x float> {}, i32 0, i32 0, i32 0)",
                    cur_st[qm as usize][kc as usize]
                );
                cur_st[qm as usize][kc as usize] = dst;
            }
        }
        if use_lookahead && kd < 7 {
            let n_mfma = 4 * qm_tiles;
            let _ = write!(
                out,
                "  call void @llvm.amdgcn.sched.group.barrier(i32 256, i32 4, i32 0)\n\
                 \x20 call void @llvm.amdgcn.sched.group.barrier(i32 8, i32 {n_mfma}, i32 0)\n"
            );
        }
    }
    out.push_str("  call void @llvm.amdgcn.sched.barrier(i32 0)\n  br label %kq_done\n\nkq_done:\n");
    for qm in 0..qm_tiles {
        for kc in 0..4u32 {
            let _ = writeln!(
                out,
                "  %st_fin_{qm}_{kc} = phi <4 x float> [ %st_lo_{qm}_{kc}_3, %kq_lo ], [ %st_hi_{qm}_{kc}_7, %kq_hi ]"
            );
        }
    }
}

/// Straight-line `D == 128` `S^T = K @ Q^T` for `kv_fast_loop` (zero branches, `sched.barrier` per `kd`).
#[allow(clippy::too_many_arguments)]
fn emit_m8_kq_block_fast128(
    out: &mut String,
    name: &str,
    cfg: &CdnaM8FaCfg,
    op_vec_ty: &str,
    mfma_intr: &str,
    pfx: &str,
    st_out_pfx: &str,
    stage_i64_sym: Option<&str>,
    pair_kd: bool,
) {
    let qm_tiles = cfg.br / 64;
    let use_lookahead = true;
    out.push_str(&format!("  %{pfx}_kq_sw = shl i32 %l16, 1\n"));
    for kc in 0..4u32 {
        let kc_r = kc * 16;
        let _ = write!(
            out,
            "  %{pfx}_kr_{kc} = add i32 %l16, {kc_r}\n\
             \x20 %{pfx}_krs0_{kc} = shl i32 %{pfx}_kr_{kc}, 5\n"
        );
        if let Some(sym) = stage_i64_sym {
            let _ = writeln!(
                out,
                "  %{pfx}_krs_{kc} = add i32 %{pfx}_krs0_{kc}, {sym}"
            );
        } else {
            let _ = writeln!(
                out,
                "  %{pfx}_krs_{kc} = bitcast i32 %{pfx}_krs0_{kc} to i32"
            );
        }
    }
    let emit_k_ds_read = |out: &mut String, kd: u32| {
        let w_base = kd * 4;
        for kc in 0..4u32 {
            let _ = write!(
                out,
                "  %{pfx}_kw_{kc}_{kd} = add i32 %lg, {w_base}\n\
                 \x20 %{pfx}_kw_swz_{kc}_{kd} = xor i32 %{pfx}_kw_{kc}_{kd}, %{pfx}_kq_sw\n\
                 \x20 %{pfx}_ki_{kc}_{kd} = add i32 %{pfx}_krs_{kc}, %{pfx}_kw_swz_{kc}_{kd}\n\
                 \x20 %{pfx}_kp_{kc}_{kd} = getelementptr inbounds i64, ptr addrspace(3) @{name}.lds_k, i32 %{pfx}_ki_{kc}_{kd}\n\
                 \x20 %{pfx}_k64_{kc}_{kd} = load i64, ptr addrspace(3) %{pfx}_kp_{kc}_{kd}, align 8\n\
                 \x20 %{pfx}_kf_{kc}_{kd} = bitcast i64 %{pfx}_k64_{kc}_{kd} to {op_vec_ty}\n"
            );
        }
    };
    let mut cur_st = vec![vec!["zeroinitializer".to_owned(); 4]; qm_tiles as usize];
    if pair_kd && qm_tiles == 1 && use_lookahead {
        // Pair two `kd` steps (`8` MFMAs = `128` cycles) per `sched.barrier` for `Br=64`.
        emit_k_ds_read(out, 0);
        emit_k_ds_read(out, 1);
        for kd_pair in 0..4u32 {
            let kd0 = kd_pair * 2;
            let kd1 = kd0 + 1;
            out.push_str("  call void @llvm.amdgcn.sched.barrier(i32 0)\n");
            if kd_pair < 3 {
                emit_k_ds_read(out, kd0 + 2);
                emit_k_ds_read(out, kd0 + 3);
            }
            for kd in [kd0, kd1] {
                for kc in 0..4u32 {
                    let dst = if kd == 7 {
                        format!("%{st_out_pfx}0_{kc}")
                    } else {
                        format!("%{pfx}_st_0_{kc}_{kd}")
                    };
                    let _ = writeln!(
                        out,
                        "  {dst} = call <4 x float> @{mfma_intr}({op_vec_ty} %{pfx}_kf_{kc}_{kd}, {op_vec_ty} %qd_0_{kd}, <4 x float> {}, i32 0, i32 0, i32 0)",
                        cur_st[0][kc as usize]
                    );
                    cur_st[0][kc as usize] = dst;
                }
            }
            if kd_pair < 3 {
                out.push_str(
                    "  call void @llvm.amdgcn.sched.group.barrier(i32 256, i32 8, i32 0)\n\
                     \x20 call void @llvm.amdgcn.sched.group.barrier(i32 8, i32 8, i32 0)\n",
                );
            }
        }
        out.push_str("  call void @llvm.amdgcn.sched.barrier(i32 0)\n");
        return;
    }
    if use_lookahead {
        emit_k_ds_read(out, 0);
    }
    for kd in 0..8u32 {
        out.push_str("  call void @llvm.amdgcn.sched.barrier(i32 0)\n");
        if use_lookahead {
            if kd < 7 {
                emit_k_ds_read(out, kd + 1);
            }
        } else {
            emit_k_ds_read(out, kd);
        }
        for kc in 0..4u32 {
            for qm in 0..qm_tiles {
                let dst = if kd == 7 {
                    format!("%{st_out_pfx}{qm}_{kc}")
                } else {
                    format!("%{pfx}_st_{qm}_{kc}_{kd}")
                };
                let _ = writeln!(
                    out,
                    "  {dst} = call <4 x float> @{mfma_intr}({op_vec_ty} %{pfx}_kf_{kc}_{kd}, {op_vec_ty} %qd_{qm}_{kd}, <4 x float> {}, i32 0, i32 0, i32 0)",
                    cur_st[qm as usize][kc as usize]
                );
                cur_st[qm as usize][kc as usize] = dst;
            }
        }
        if use_lookahead && kd < 7 {
            let n_mfma = 4 * qm_tiles;
            let _ = write!(
                out,
                "  call void @llvm.amdgcn.sched.group.barrier(i32 256, i32 4, i32 0)\n\
                 \x20 call void @llvm.amdgcn.sched.group.barrier(i32 8, i32 {n_mfma}, i32 0)\n"
            );
        }
    }
    out.push_str("  call void @llvm.amdgcn.sched.barrier(i32 0)\n");
}

/// Pipelined `O += P @ V` with `sched.barrier(0)` between every `kc` step.
fn emit_m8_pv_block(
    out: &mut String,
    name: &str,
    cfg: &CdnaM8FaCfg,
    op_vec_ty: &str,
    mfma_intr: &str,
    enable_pingpong: bool,
    lds_vt_v2: bool,
) -> (&'static str, &'static str) {
    let qm_tiles = cfg.br / 64;
    let use_lookahead = true;
    let emit_v_ds_read = |out: &mut String, kc: u32, dt_range: std::ops::Range<u32>, pfx: &str| {
        let kw_base = kc * 4;
        for dt in dt_range {
            let _ = write!(
                out,
                "  %{pfx}_vk_{dt}_{kc} = add i32 %lg, {kw_base}\n\
                 \x20 %{pfx}_vsw_{dt}_{kc} = xor i32 %{pfx}_vk_{dt}_{kc}, %{pfx}_vd_sw_{dt}\n\
                 \x20 %{pfx}_vi_{dt}_{kc} = add i32 %{pfx}_vr_{dt}, %{pfx}_vsw_{dt}_{kc}\n\
                 \x20 %{pfx}_vp_{dt}_{kc} = getelementptr inbounds i64, ptr addrspace(3) @{name}.lds_vt, i32 %{pfx}_vi_{dt}_{kc}\n\
                 \x20 %{pfx}_v64_{dt}_{kc} = load i64, ptr addrspace(3) %{pfx}_vp_{dt}_{kc}, align 8\n\
                 \x20 %{pfx}_vf_{dt}_{kc} = bitcast i64 %{pfx}_v64_{dt}_{kc} to {op_vec_ty}\n"
            );
        }
    };

    out.push_str("  br label %pv_lo\n\npv_lo:\n");
    if enable_pingpong {
        out.push_str(
            "  br i1 %is_cl1, label %pv_lo_sp0, label %pv_lo_sp1\n\
             pv_lo_sp1:\n  call void @llvm.amdgcn.s.setprio(i16 1)\n  br label %pv_lo_body\n\
             pv_lo_sp0:\n  call void @llvm.amdgcn.s.setprio(i16 0)\n  br label %pv_lo_body\n\
             pv_lo_body:\n",
        );
    }
    for dt in 0..4u32 {
        let d_sub = dt * 16;
        if lds_vt_v2 {
            let _ = write!(
                out,
                "  %pvl_vd_{dt} = add i32 %l16, {d_sub}\n\
                 \x20 %pvl_vd_sw_{dt} = xor i32 %l16, {dt}\n\
                 \x20 %pvl_vr_{dt} = shl i32 %pvl_vd_{dt}, 4\n"
            );
        } else {
            let _ = write!(
                out,
                "  %pvl_vd_{dt} = add i32 %l16, {d_sub}\n\
                 \x20 %pvl_vd_sw_{dt} = and i32 %pvl_vd_{dt}, 15\n\
                 \x20 %pvl_vr_{dt} = shl i32 %pvl_vd_{dt}, 4\n"
            );
        }
    }
    let mut o_cur = vec![vec![String::new(); 8]; qm_tiles as usize];
    for qm in 0..qm_tiles {
        for dt in 0..4u32 {
            let _ = writeln!(out, "  %os_{qm}_{dt} = fmul fast <4 x float> %oa_{qm}_{dt}, %avec_{qm}");
            o_cur[qm as usize][dt as usize] = format!("%os_{qm}_{dt}");
        }
    }
    if use_lookahead {
        emit_v_ds_read(out, 0, 0..4, "pvl");
    }
    for kc in 0..4u32 {
        out.push_str("  call void @llvm.amdgcn.sched.barrier(i32 0)\n");
        if use_lookahead {
            if kc < 3 {
                emit_v_ds_read(out, kc + 1, 0..4, "pvl");
            }
        } else {
            emit_v_ds_read(out, kc, 0..4, "pvl");
        }
        for dt in 0..4u32 {
            for qm in 0..qm_tiles {
                let dst = if kc == 3 {
                    format!("%on_{qm}_{dt}")
                } else {
                    format!("%op_{qm}_{dt}_{kc}")
                };
                let _ = writeln!(
                    out,
                    "  {dst} = call <4 x float> @{mfma_intr}({op_vec_ty} %pfrag_{qm}_{kc}, {op_vec_ty} %pvl_vf_{dt}_{kc}, <4 x float> {}, i32 0, i32 0, i32 0)",
                    o_cur[qm as usize][dt as usize]
                );
                o_cur[qm as usize][dt as usize] = dst;
            }
        }
        if use_lookahead && kc < 3 {
            let n_mfma = 4 * qm_tiles;
            let _ = write!(
                out,
                "  call void @llvm.amdgcn.sched.group.barrier(i32 256, i32 4, i32 0)\n\
                 \x20 call void @llvm.amdgcn.sched.group.barrier(i32 8, i32 {n_mfma}, i32 0)\n"
            );
        }
    }
    out.push_str("  call void @llvm.amdgcn.sched.barrier(i32 0)\n  br i1 %d_gt64, label %pv_hi, label %kv_end\n\npv_hi:\n");
    if enable_pingpong {
        out.push_str(
            "  br i1 %is_cl1, label %pv_hi_sp1, label %pv_hi_sp0\n\
             pv_hi_sp1:\n  call void @llvm.amdgcn.s.setprio(i16 1)\n  br label %pv_hi_body\n\
             pv_hi_sp0:\n  call void @llvm.amdgcn.s.setprio(i16 0)\n  br label %pv_hi_body\n\
             pv_hi_body:\n",
        );
    }
    for dt in 4..8u32 {
        let d_sub = dt * 16;
        if lds_vt_v2 {
            let _ = write!(
                out,
                "  %pvh_vd_{dt} = add i32 %l16, {d_sub}\n\
                 \x20 %pvh_vd_sw_{dt} = xor i32 %l16, {dt}\n\
                 \x20 %pvh_vr_{dt} = shl i32 %pvh_vd_{dt}, 4\n"
            );
        } else {
            let _ = write!(
                out,
                "  %pvh_vd_{dt} = add i32 %l16, {d_sub}\n\
                 \x20 %pvh_vd_sw_{dt} = and i32 %pvh_vd_{dt}, 15\n\
                 \x20 %pvh_vr_{dt} = shl i32 %pvh_vd_{dt}, 4\n"
            );
        }
    }
    for qm in 0..qm_tiles {
        for dt in 4..8u32 {
            let _ = writeln!(out, "  %os_{qm}_{dt} = fmul fast <4 x float> %oa_{qm}_{dt}, %avec_{qm}");
            o_cur[qm as usize][dt as usize] = format!("%os_{qm}_{dt}");
        }
    }
    if use_lookahead {
        emit_v_ds_read(out, 0, 4..8, "pvh");
    }
    for kc in 0..4u32 {
        out.push_str("  call void @llvm.amdgcn.sched.barrier(i32 0)\n");
        if use_lookahead {
            if kc < 3 {
                emit_v_ds_read(out, kc + 1, 4..8, "pvh");
            }
        } else {
            emit_v_ds_read(out, kc, 4..8, "pvh");
        }
        for dt in 4..8u32 {
            for qm in 0..qm_tiles {
                let dst = if kc == 3 {
                    format!("%on_hi_{qm}_{dt}")
                } else {
                    format!("%op_{qm}_{dt}_{kc}")
                };
                let _ = writeln!(
                    out,
                    "  {dst} = call <4 x float> @{mfma_intr}({op_vec_ty} %pfrag_{qm}_{kc}, {op_vec_ty} %pvh_vf_{dt}_{kc}, <4 x float> {}, i32 0, i32 0, i32 0)",
                    o_cur[qm as usize][dt as usize]
                );
                o_cur[qm as usize][dt as usize] = dst;
            }
        }
        if use_lookahead && kc < 3 {
            let n_mfma = 4 * qm_tiles;
            let _ = write!(
                out,
                "  call void @llvm.amdgcn.sched.group.barrier(i32 256, i32 4, i32 0)\n\
                 \x20 call void @llvm.amdgcn.sched.group.barrier(i32 8, i32 {n_mfma}, i32 0)\n"
            );
        }
    }
    out.push_str("  call void @llvm.amdgcn.sched.barrier(i32 0)\n  br label %kv_end\n\nkv_end:\n");
    let pv_lo_exit = if enable_pingpong { "pv_lo_body" } else { "pv_lo" };
    let pv_hi_exit = if enable_pingpong { "pv_hi_body" } else { "pv_hi" };
    (pv_lo_exit, pv_hi_exit)
}

/// Straight-line `D == 128` `O += P @ V` for `kv_fast_loop` (zero branches, `sched.barrier` per `kc`).
#[allow(clippy::too_many_arguments)]
fn emit_m8_pv_block_fast128(
    out: &mut String,
    name: &str,
    cfg: &CdnaM8FaCfg,
    op_vec_ty: &str,
    mfma_intr: &str,
    pfx: &str,
    oa_pfx: &str,
    avec_pfx: &str,
    pfrag_pfx: &str,
    on_out_pfx: &str,
    stage_i64_sym: Option<&str>,
    lds_vt_v2: bool,
) {
    let qm_tiles = cfg.br / 64;
    let use_lookahead = true;
    let emit_v_ds_read = |out: &mut String, kc: u32, dt_range: std::ops::Range<u32>, tag: &str| {
        let kw_base = kc * 4;
        for dt in dt_range {
            let _ = write!(
                out,
                "  %{tag}_vk_{dt}_{kc} = add i32 %lg, {kw_base}\n\
                 \x20 %{tag}_vsw_{dt}_{kc} = xor i32 %{tag}_vk_{dt}_{kc}, %{pfx}_vd_sw_{dt}\n\
                 \x20 %{tag}_vi_{dt}_{kc} = add i32 %{pfx}_vr_{dt}, %{tag}_vsw_{dt}_{kc}\n\
                 \x20 %{tag}_vp_{dt}_{kc} = getelementptr inbounds i64, ptr addrspace(3) @{name}.lds_vt, i32 %{tag}_vi_{dt}_{kc}\n\
                 \x20 %{tag}_v64_{dt}_{kc} = load i64, ptr addrspace(3) %{tag}_vp_{dt}_{kc}, align 8\n\
                 \x20 %{tag}_vf_{dt}_{kc} = bitcast i64 %{tag}_v64_{dt}_{kc} to {op_vec_ty}\n"
            );
        }
    };
    let mut o_cur = vec![vec![String::new(); 8]; qm_tiles as usize];
    if qm_tiles == 1 && use_lookahead {
        // Unified `dt=0..8` pipeline for `qm_tiles=1`: issue `ds_read(kc=0)` before `O` rescale so latency hides behind `fmul`.
        for dt in 0..8u32 {
            let d_sub = dt * 16;
            if lds_vt_v2 {
                let _ = write!(
                    out,
                    "  %{pfx}_vd_{dt} = add i32 %l16, {d_sub}\n\
                     \x20 %{pfx}_vd_sw_{dt} = xor i32 %l16, {dt}\n\
                     \x20 %{pfx}_vr0_{dt} = shl i32 %{pfx}_vd_{dt}, 4\n"
                );
            } else {
                let _ = write!(
                    out,
                    "  %{pfx}_vd_{dt} = add i32 %l16, {d_sub}\n\
                     \x20 %{pfx}_vd_sw_{dt} = and i32 %{pfx}_vd_{dt}, 15\n\
                     \x20 %{pfx}_vr0_{dt} = shl i32 %{pfx}_vd_{dt}, 4\n"
                );
            }
            if let Some(sym) = stage_i64_sym {
                let _ = writeln!(
                    out,
                    "  %{pfx}_vr_{dt} = add i32 %{pfx}_vr0_{dt}, {sym}"
                );
            } else {
                let _ = writeln!(
                    out,
                    "  %{pfx}_vr_{dt} = bitcast i32 %{pfx}_vr0_{dt} to i32"
                );
            }
        }
        emit_v_ds_read(out, 0, 0..8, pfx);
        for dt in 0..8u32 {
            let _ = writeln!(
                out,
                "  %{pfx}_os_0_{dt} = fmul fast <4 x float> {oa_pfx}0_{dt}, {avec_pfx}0"
            );
            o_cur[0][dt as usize] = format!("%{pfx}_os_0_{dt}");
        }
        for kc in 0..4u32 {
            out.push_str("  call void @llvm.amdgcn.sched.barrier(i32 0)\n");
            if kc < 3 {
                emit_v_ds_read(out, kc + 1, 0..8, pfx);
            }
            for dt in 0..8u32 {
                let dst = if kc == 3 {
                    format!("%{on_out_pfx}0_{dt}")
                } else {
                    format!("%{pfx}_op_0_{dt}_{kc}")
                };
                let _ = writeln!(
                    out,
                    "  {dst} = call <4 x float> @{mfma_intr}({op_vec_ty} {pfrag_pfx}0_{kc}, {op_vec_ty} %{pfx}_vf_{dt}_{kc}, <4 x float> {}, i32 0, i32 0, i32 0)",
                    o_cur[0][dt as usize]
                );
                o_cur[0][dt as usize] = dst;
            }
            if kc < 3 {
                out.push_str(
                    "  call void @llvm.amdgcn.sched.group.barrier(i32 256, i32 8, i32 0)\n\
                     \x20 call void @llvm.amdgcn.sched.group.barrier(i32 8, i32 8, i32 0)\n",
                );
            }
        }
        out.push_str("  call void @llvm.amdgcn.sched.barrier(i32 0)\n");
        return;
    }
    for (half, dt_lo, dt_hi, tag) in [(0u32, 0u32, 4u32, format!("{pfx}l")), (1u32, 4u32, 8u32, format!("{pfx}h"))] {
        let _ = half;
        for dt in dt_lo..dt_hi {
            let d_sub = dt * 16;
            if lds_vt_v2 {
                let _ = write!(
                    out,
                    "  %{pfx}_vd_{dt} = add i32 %l16, {d_sub}\n\
                     \x20 %{pfx}_vd_sw_{dt} = xor i32 %l16, {dt}\n\
                     \x20 %{pfx}_vr0_{dt} = shl i32 %{pfx}_vd_{dt}, 4\n"
                );
            } else {
                let _ = write!(
                    out,
                    "  %{pfx}_vd_{dt} = add i32 %l16, {d_sub}\n\
                     \x20 %{pfx}_vd_sw_{dt} = and i32 %{pfx}_vd_{dt}, 15\n\
                     \x20 %{pfx}_vr0_{dt} = shl i32 %{pfx}_vd_{dt}, 4\n"
                );
            }
            if let Some(sym) = stage_i64_sym {
                let _ = writeln!(
                    out,
                    "  %{pfx}_vr_{dt} = add i32 %{pfx}_vr0_{dt}, {sym}"
                );
            } else {
                let _ = writeln!(
                    out,
                    "  %{pfx}_vr_{dt} = bitcast i32 %{pfx}_vr0_{dt} to i32"
                );
            }
        }
        for qm in 0..qm_tiles {
            for dt in dt_lo..dt_hi {
                let _ = writeln!(
                    out,
                    "  %{pfx}_os_{qm}_{dt} = fmul fast <4 x float> {oa_pfx}{qm}_{dt}, {avec_pfx}{qm}"
                );
                o_cur[qm as usize][dt as usize] = format!("%{pfx}_os_{qm}_{dt}");
            }
        }
        if use_lookahead {
            emit_v_ds_read(out, 0, dt_lo..dt_hi, &tag);
        }
        for kc in 0..4u32 {
            out.push_str("  call void @llvm.amdgcn.sched.barrier(i32 0)\n");
            if use_lookahead {
                if kc < 3 {
                    emit_v_ds_read(out, kc + 1, dt_lo..dt_hi, &tag);
                }
            } else {
                emit_v_ds_read(out, kc, dt_lo..dt_hi, &tag);
            }
            for dt in dt_lo..dt_hi {
                for qm in 0..qm_tiles {
                    let dst = if kc == 3 {
                        format!("%{on_out_pfx}{qm}_{dt}")
                    } else {
                        format!("%{pfx}_op_{qm}_{dt}_{kc}")
                    };
                    let _ = writeln!(
                        out,
                        "  {dst} = call <4 x float> @{mfma_intr}({op_vec_ty} {pfrag_pfx}{qm}_{kc}, {op_vec_ty} %{tag}_vf_{dt}_{kc}, <4 x float> {}, i32 0, i32 0, i32 0)",
                        o_cur[qm as usize][dt as usize]
                    );
                    o_cur[qm as usize][dt as usize] = dst;
                }
            }
            if use_lookahead && kc < 3 {
                let n_mfma = 4 * qm_tiles;
                let _ = write!(
                    out,
                    "  call void @llvm.amdgcn.sched.group.barrier(i32 256, i32 4, i32 0)\n\
                     \x20 call void @llvm.amdgcn.sched.group.barrier(i32 8, i32 {n_mfma}, i32 0)\n"
                );
            }
        }
        out.push_str("  call void @llvm.amdgcn.sched.barrier(i32 0)\n");
    }
}

/// Branchless single-predicate full-tile K global load (`k0` or `kn`), producing `%<pfx>_v8_{0..3}`.
fn emit_m8_k_load(out: &mut String, cfg: &CdnaM8FaCfg, pfx: &str, kv_base: &str) {
    let g_ty = if cfg.is_bf16 { "i16" } else { "half" };
    let _ = write!(
        out,
        "  %{pfx}_kend = add i32 {kv_base}, 64\n\
         \x20 %{pfx}_f0 = icmp ule i32 %{pfx}_kend, %seq_kv\n\
         \x20 %{pfx}_fast_ok = and i1 %kv_vec_cfg, %{pfx}_f0\n\
         \x20 br i1 %{pfx}_fast_ok, label %{pfx}_fast, label %{pfx}_slow\n\
         {pfx}_fast:\n"
    );
    for c in 0..4u32 {
        let roff = c * 16;
        let _ = write!(
            out,
            "  %{pfx}_fr_{c} = add i32 %r_chunk, {roff}\n\
             \x20 %{pfx}_fg_{c} = add i32 {kv_base}, %{pfx}_fr_{c}\n\
             \x20 %{pfx}_fg64_{c} = zext i32 %{pfx}_fg_{c} to i64\n\
             \x20 %{pfx}_foff_{c} = mul i64 %{pfx}_fg64_{c}, %d64\n\
             \x20 %{pfx}_fb_{c} = add i64 %k_bh_base, %{pfx}_foff_{c}\n\
             \x20 %{pfx}_fi0_{c} = add i64 %{pfx}_fb_{c}, %dcol8_64\n\
             \x20 %{pfx}_fi_{c} = select i1 %dcol_ok, i64 %{pfx}_fi0_{c}, i64 %k_bh_base\n\
             \x20 %{pfx}_fp_{c} = getelementptr inbounds {g_ty}, ptr addrspace(1) %K, i64 %{pfx}_fi_{c}\n\
             \x20 %{pfx}_fld_{c} = load <8 x {g_ty}>, ptr addrspace(1) %{pfx}_fp_{c}, align 16\n\
             \x20 %{pfx}_fv_{c} = select i1 %dcol_ok, <8 x {g_ty}> %{pfx}_fld_{c}, <8 x {g_ty}> zeroinitializer\n"
        );
    }
    let _ = writeln!(out, "  br label %{pfx}_mrg\n\n{pfx}_slow:");
    for c in 0..4u32 {
        let roff = c * 16;
        let t = format!("{pfx}_sc{c}");
        let _ = write!(
            out,
            "  %{t}_lr = add i32 %r_chunk, {roff}\n\
             \x20 %{t}_gr = add i32 {kv_base}, %{t}_lr\n\
             \x20 %{t}_rok = icmp ult i32 %{t}_gr, %seq_kv\n\
             \x20 %{t}_gr64 = zext i32 %{t}_gr to i64\n\
             \x20 %{t}_koff = mul i64 %{t}_gr64, %d64\n\
             \x20 %{t}_krbase = add i64 %k_bh_base, %{t}_koff\n\
             \x20 %{t}_need_scl = and i1 %{t}_rok, %dcol_ok\n"
        );
        for e in 0..8u32 {
            let _ = write!(
                out,
                "  %{t}_sd{e} = add i32 %dcol8, {e}\n\
                 \x20 %{t}_sd64_{e} = zext i32 %{t}_sd{e} to i64\n\
                 \x20 %{t}_si0_{e} = add i64 %{t}_krbase, %{t}_sd64_{e}\n\
                 \x20 %{t}_sdok_{e} = icmp ult i32 %{t}_sd{e}, %d\n\
                 \x20 %{t}_eok_{e} = and i1 %{t}_need_scl, %{t}_sdok_{e}\n\
                 \x20 %{t}_si_{e} = select i1 %{t}_eok_{e}, i64 %{t}_si0_{e}, i64 %k_bh_base\n\
                 \x20 %{t}_sp_{e} = getelementptr inbounds {g_ty}, ptr addrspace(1) %K, i64 %{t}_si_{e}\n\
                 \x20 %{t}_sld_{e} = load {g_ty}, ptr addrspace(1) %{t}_sp_{e}, align 2\n\
                 \x20 %{t}_sv_{e} = select i1 %{t}_eok_{e}, {g_ty} %{t}_sld_{e}, {g_ty} {}\n",
                if cfg.is_bf16 { "0" } else { "0xH0000" }
            );
        }
        emit_pack_8_elems(out, g_ty, &format!("{t}_ssp"), |e| format!("%{t}_sv_{e}"), &format!("{t}_ss_v8"));
    }
    let _ = writeln!(out, "  br label %{pfx}_mrg\n\n{pfx}_mrg:");
    for c in 0..4u32 {
        let _ = writeln!(
            out,
            "  %{pfx}_v8_{c} = phi <8 x {g_ty}> [ %{pfx}_fv_{c}, %{pfx}_fast ], [ %{pfx}_sc{c}_ss_v8, %{pfx}_slow ]"
        );
    }
}

fn emit_m8_k_store_lds(out: &mut String, kname: &str, pfx: &str, tag: &str, g_ty: &str) {
    for c in 0..4u32 {
        let roff = c * 16;
        let _ = write!(
            out,
            "  %{tag}_lr_{c} = add i32 %r_chunk, {roff}\n\
             \x20 %{tag}_v64_{c} = bitcast <8 x {g_ty}> %{pfx}_v8_{c} to <2 x i64>\n\
             \x20 %{tag}_rsh_{c} = shl i32 %{tag}_lr_{c}, 5\n\
             \x20 %{tag}_wswz_{c} = xor i32 %w2, %r_chunk\n\
             \x20 %{tag}_w2i_{c} = shl i32 %{tag}_wswz_{c}, 1\n\
             \x20 %{tag}_kidx_{c} = add i32 %{tag}_rsh_{c}, %{tag}_w2i_{c}\n\
             \x20 %{tag}_kldsp_{c} = getelementptr inbounds i64, ptr addrspace(3) @{kname}.lds_k, i32 %{tag}_kidx_{c}\n\
             \x20 store <2 x i64> %{tag}_v64_{c}, ptr addrspace(3) %{tag}_kldsp_{c}, align 16\n"
        );
    }
}

/// Branchless single-predicate full-tile V global load (`vc`), producing `%<pfx>_v8_{0..3}`.
fn emit_m8_v_load(out: &mut String, cfg: &CdnaM8FaCfg, pfx: &str, kv_base: &str) {
    let g_ty = if cfg.is_bf16 { "i16" } else { "half" };
    let _ = write!(
        out,
        "  %vl_{pfx}_kend = add i32 {kv_base}, 64\n\
         \x20 %vl_{pfx}_f0 = icmp ule i32 %vl_{pfx}_kend, %seq_kv\n\
         \x20 %vl_{pfx}_fast_ok = and i1 %kv_vec_cfg, %vl_{pfx}_f0\n\
         \x20 %vl_{pfx}_rbase = shl i32 %r_chunk, 2\n\
         \x20 br i1 %vl_{pfx}_fast_ok, label %vl_{pfx}_fast, label %vl_{pfx}_slow\n\
         vl_{pfx}_fast:\n"
    );
    for r in 0..4u32 {
        let _ = write!(
            out,
            "  %vl_{pfx}_fr_{r} = add i32 %vl_{pfx}_rbase, {r}\n\
             \x20 %vl_{pfx}_fg_{r} = add i32 {kv_base}, %vl_{pfx}_fr_{r}\n\
             \x20 %vl_{pfx}_fg64_{r} = zext i32 %vl_{pfx}_fg_{r} to i64\n\
             \x20 %vl_{pfx}_foff_{r} = mul i64 %vl_{pfx}_fg64_{r}, %d64\n\
             \x20 %vl_{pfx}_fb_{r} = add i64 %v_bh_base, %vl_{pfx}_foff_{r}\n\
             \x20 %vl_{pfx}_fi0_{r} = add i64 %vl_{pfx}_fb_{r}, %dcol8_64\n\
             \x20 %vl_{pfx}_fi_{r} = select i1 %dcol_ok, i64 %vl_{pfx}_fi0_{r}, i64 %v_bh_base\n\
             \x20 %vl_{pfx}_vp_{r} = getelementptr inbounds {g_ty}, ptr addrspace(1) %V, i64 %vl_{pfx}_fi_{r}\n\
             \x20 %vl_{pfx}_fld_{r} = load <8 x {g_ty}>, ptr addrspace(1) %vl_{pfx}_vp_{r}, align 16\n\
             \x20 %vl_{pfx}_fv_{r} = select i1 %dcol_ok, <8 x {g_ty}> %vl_{pfx}_fld_{r}, <8 x {g_ty}> zeroinitializer\n"
        );
    }
    let _ = writeln!(out, "  br label %vl_{pfx}_mrg\n\nvl_{pfx}_slow:");
    for r in 0..4u32 {
        let t = format!("vl_{pfx}_sr{r}");
        let _ = write!(
            out,
            "  %{t}_lr = add i32 %vl_{pfx}_rbase, {r}\n\
             \x20 %{t}_gr = add i32 {kv_base}, %{t}_lr\n\
             \x20 %{t}_rok = icmp ult i32 %{t}_gr, %seq_kv\n\
             \x20 %{t}_gr64 = zext i32 %{t}_gr to i64\n\
             \x20 %{t}_voff = mul i64 %{t}_gr64, %d64\n\
             \x20 %{t}_vrbase = add i64 %v_bh_base, %{t}_voff\n\
             \x20 %{t}_need_scl = and i1 %{t}_rok, %dcol_ok\n"
        );
        for e in 0..8u32 {
            let _ = write!(
                out,
                "  %{t}_sd{e} = add i32 %dcol8, {e}\n\
                 \x20 %{t}_sd64_{e} = zext i32 %{t}_sd{e} to i64\n\
                 \x20 %{t}_si0_{e} = add i64 %{t}_vrbase, %{t}_sd64_{e}\n\
                 \x20 %{t}_sdok_{e} = icmp ult i32 %{t}_sd{e}, %d\n\
                 \x20 %{t}_eok_{e} = and i1 %{t}_need_scl, %{t}_sdok_{e}\n\
                 \x20 %{t}_si_{e} = select i1 %{t}_eok_{e}, i64 %{t}_si0_{e}, i64 %v_bh_base\n\
                 \x20 %{t}_sp_{e} = getelementptr inbounds {g_ty}, ptr addrspace(1) %V, i64 %{t}_si_{e}\n\
                 \x20 %{t}_sld_{e} = load {g_ty}, ptr addrspace(1) %{t}_sp_{e}, align 2\n\
                 \x20 %{t}_sv_{e} = select i1 %{t}_eok_{e}, {g_ty} %{t}_sld_{e}, {g_ty} {}\n",
                if cfg.is_bf16 { "0" } else { "0xH0000" }
            );
        }
        emit_pack_8_elems(out, g_ty, &format!("{t}_ssp"), |e| format!("%{t}_sv_{e}"), &format!("{t}_ss_v8"));
    }
    let _ = writeln!(out, "  br label %vl_{pfx}_mrg\n\nvl_{pfx}_mrg:");
    for r in 0..4u32 {
        let _ = writeln!(
            out,
            "  %{pfx}_v8_{r} = phi <8 x {g_ty}> [ %vl_{pfx}_fv_{r}, %vl_{pfx}_fast ], [ %vl_{pfx}_sr{r}_ss_v8, %vl_{pfx}_slow ]"
        );
    }
}

fn emit_m8_v_transpose_store_lds(
    out: &mut String,
    kname: &str,
    pfx: &str,
    tag: &str,
    g_ty: &str,
    rchunk_sym: &str,
) {
    // Hardware `v_perm_b32` 4x8 transpose (8 i64 stores -> XOR-swizzled `lds_vt`, hoisted base exprs)
    let _ = write!(
        out,
        "  %{tag}_vt_d8 = and i32 %dcol8, 8\n\
         \x20 %{tag}_vt_sw0 = xor i32 {rchunk_sym}, %{tag}_vt_d8\n\
         \x20 %{tag}_vt_row0 = shl i32 %dcol8, 4\n"
    );
    for r in 0..4u32 {
        let _ = writeln!(out, "  %{tag}_vw_{r} = bitcast <8 x {g_ty}> %{pfx}_v8_{r} to <4 x i32>");
    }
    for pair in 0..4u32 {
        for r in 0..4u32 {
            let _ = writeln!(
                out,
                "  %{tag}_w_{pair}_{r} = extractelement <4 x i32> %{tag}_vw_{r}, i32 {pair}"
            );
        }
        let e0 = pair * 2;
        let e1 = e0 + 1;
        let _ = write!(
            out,
            "  %{tag}_lo01_{pair} = call i32 @llvm.amdgcn.perm(i32 %{tag}_w_{pair}_1, i32 %{tag}_w_{pair}_0, i32 84148480)\n\
             \x20 %{tag}_lo23_{pair} = call i32 @llvm.amdgcn.perm(i32 %{tag}_w_{pair}_3, i32 %{tag}_w_{pair}_2, i32 84148480)\n\
             \x20 %{tag}_p0_{pair} = insertelement <2 x i32> poison, i32 %{tag}_lo01_{pair}, i32 0\n\
             \x20 %{tag}_v0_{pair} = insertelement <2 x i32> %{tag}_p0_{pair}, i32 %{tag}_lo23_{pair}, i32 1\n\
             \x20 %{tag}_vt_w64_{e0} = bitcast <2 x i32> %{tag}_v0_{pair} to i64\n\
             \x20 %{tag}_hi01_{pair} = call i32 @llvm.amdgcn.perm(i32 %{tag}_w_{pair}_1, i32 %{tag}_w_{pair}_0, i32 117834498)\n\
             \x20 %{tag}_hi23_{pair} = call i32 @llvm.amdgcn.perm(i32 %{tag}_w_{pair}_3, i32 %{tag}_w_{pair}_2, i32 117834498)\n\
             \x20 %{tag}_p1_{pair} = insertelement <2 x i32> poison, i32 %{tag}_hi01_{pair}, i32 0\n\
             \x20 %{tag}_v1_{pair} = insertelement <2 x i32> %{tag}_p1_{pair}, i32 %{tag}_hi23_{pair}, i32 1\n\
             \x20 %{tag}_vt_w64_{e1} = bitcast <2 x i32> %{tag}_v1_{pair} to i64\n"
        );
        for e in [e0, e1] {
            let e_off = e * 16;
            let _ = write!(
                out,
                "  %{tag}_vt_sw_{e} = xor i32 %{tag}_vt_sw0, {e}\n\
                 \x20 %{tag}_vt_i0_{e} = add i32 %{tag}_vt_row0, %{tag}_vt_sw_{e}\n\
                 \x20 %{tag}_vt_idx_{e} = add i32 %{tag}_vt_i0_{e}, {e_off}\n\
                 \x20 %{tag}_vt_lp_{e} = getelementptr inbounds i64, ptr addrspace(3) @{kname}.lds_vt, i32 %{tag}_vt_idx_{e}\n\
                 \x20 store i64 %{tag}_vt_w64_{e}, ptr addrspace(3) %{tag}_vt_lp_{e}, align 8\n"
            );
        }
    }
}

fn emit_m8_k_stage(out: &mut String, kname: &str, cfg: &CdnaM8FaCfg) {
    let g_ty = if cfg.is_bf16 { "i16" } else { "half" };
    for c in 0..4u32 {
        let roff = c * 16;
        let t = format!("ks{c}");
        let _ = write!(
            out,
            "  %{t}_lr = add i32 %r_chunk, {roff}\n\
             \x20 %{t}_gr = add i32 %kv0, %{t}_lr\n\
             \x20 %{t}_rok = icmp ult i32 %{t}_gr, %seq_kv\n"
        );
        if cfg.is_paged {
            let _ = write!(
                out,
                "  br i1 %{t}_rok, label %{t}_pg, label %{t}_zpad\n\
                 {t}_pg:\n\
                 \x20 %{t}_lb = udiv i32 %{t}_gr, %block_size\n\
                 \x20 %{t}_ib = urem i32 %{t}_gr, %block_size\n\
                 \x20 %{t}_lb64 = zext i32 %{t}_lb to i64\n\
                 \x20 %{t}_btp = getelementptr inbounds i32, ptr addrspace(1) %block_tables, i64 (%{t}_bti)\n"
            );
            // Fix invalid inline expression above with proper SSA op
            out.truncate(out.len() - format!("  %{t}_btp = getelementptr inbounds i32, ptr addrspace(1) %block_tables, i64 (%{t}_bti)\n").len());
            let _ = write!(
                out,
                "  %{t}_bti = add i64 %bt_bbase, %{t}_lb64\n\
                 \x20 %{t}_btp = getelementptr inbounds i32, ptr addrspace(1) %block_tables, i64 %{t}_bti\n\
                 \x20 %{t}_pb = load i32, ptr addrspace(1) %{t}_btp, align 4\n\
                 \x20 %{t}_pb64 = zext i32 %{t}_pb to i64\n\
                 \x20 %{t}_bh = mul i64 %{t}_pb64, %nhkv64\n\
                 \x20 %{t}_bh1 = add i64 %{t}_bh, %hkv64\n\
                 \x20 %{t}_bs0 = mul i64 %{t}_bh1, %bs64\n\
                 \x20 %{t}_ib64 = zext i32 %{t}_ib to i64\n\
                 \x20 %{t}_r0 = add i64 %{t}_bs0, %{t}_ib64\n\
                 \x20 %{t}_krbase = mul i64 %{t}_r0, %d64\n\
                 \x20 br i1 %fp8_kv, label %{t}_fp8_chk, label %{t}_f16_chk\n\
                 {t}_fp8_chk:\n\
                 \x20 br i1 %kv_vec8_cfg, label %{t}_fp8_vec, label %{t}_fp8_scl_chk\n\
                 {t}_fp8_vec:\n\
                 \x20 %{t}_ki8 = add i64 %{t}_krbase, %dcol8_64\n\
                 \x20 %{t}_kp8 = getelementptr inbounds i8, ptr addrspace(1) %K_cache, i64 %{t}_ki8\n\
                 \x20 %{t}_f8v = load <8 x i8>, ptr addrspace(1) %{t}_kp8, align 8\n"
            );
            emit_fp8_v8_to_f16_v8(out, &format!("{t}_fv"), &format!("%{t}_f8v"));
            let _ = write!(
                out,
                "  br label %{t}_mrg\n\
                 {t}_fp8_scl_chk:\n\
                 \x20 br i1 %dcol_ok, label %{t}_fp8_scl, label %{t}_zpad\n\
                 {t}_fp8_scl:\n"
            );
            for e in 0..8u32 {
                let _ = write!(
                    out,
                    "  %{t}_fd{e} = add i32 %dcol8, {e}\n\
                     \x20 %{t}_fd64_{e} = zext i32 %{t}_fd{e} to i64\n\
                     \x20 %{t}_fi_{e} = add i64 %{t}_krbase, %{t}_fd64_{e}\n\
                     \x20 %{t}_fp_{e} = getelementptr inbounds i8, ptr addrspace(1) %K_cache, i64 %{t}_fi_{e}\n\
                     \x20 %{t}_fb_{e} = load i8, ptr addrspace(1) %{t}_fp_{e}, align 1\n\
                     \x20 %{t}_fh_{e} = call half @__amda_e4m3_to_f16(i8 %{t}_fb_{e})\n"
                );
            }
            emit_pack_8_elems(out, "half", &format!("{t}_fsp"), |e| format!("%{t}_fh_{e}"), &format!("{t}_fs_v8"));
            let _ = write!(
                out,
                "  br label %{t}_mrg\n\
                 {t}_f16_chk:\n\
                 \x20 br i1 %kv_vec16_cfg, label %{t}_vec, label %{t}_scl_chk\n\
                 {t}_vec:\n\
                 \x20 %{t}_ki = add i64 %{t}_krbase, %dcol8_64\n\
                 \x20 %{t}_kp = getelementptr inbounds half, ptr addrspace(1) %K_cache, i64 %{t}_ki\n\
                 \x20 %{t}_kv8 = load <8 x half>, ptr addrspace(1) %{t}_kp, align 16\n\
                 \x20 br label %{t}_mrg\n\
                 {t}_scl_chk:\n\
                 \x20 br i1 %dcol_ok, label %{t}_scl, label %{t}_zpad\n\
                 {t}_scl:\n"
            );
            for e in 0..8u32 {
                let _ = write!(
                    out,
                    "  %{t}_sd{e} = add i32 %dcol8, {e}\n\
                     \x20 %{t}_sd64_{e} = zext i32 %{t}_sd{e} to i64\n\
                     \x20 %{t}_si_{e} = add i64 %{t}_krbase, %{t}_sd64_{e}\n\
                     \x20 %{t}_sp_{e} = getelementptr inbounds half, ptr addrspace(1) %K_cache, i64 %{t}_si_{e}\n\
                     \x20 %{t}_sv_{e} = load half, ptr addrspace(1) %{t}_sp_{e}, align 2\n"
                );
            }
            emit_pack_8_elems(out, "half", &format!("{t}_ssp"), |e| format!("%{t}_sv_{e}"), &format!("{t}_ss_v8"));
            let _ = write!(
                out,
                "  br label %{t}_mrg\n\
                 {t}_zpad:\n  br label %{t}_mrg\n\
                 {t}_mrg:\n\
                 \x20 %{t}_v8 = phi <8 x half> [ %{t}_fv_v8, %{t}_fp8_vec ], [ %{t}_fs_v8, %{t}_fp8_scl ], \
                   [ %{t}_kv8, %{t}_vec ], [ %{t}_ss_v8, %{t}_scl ], [ zeroinitializer, %{t}_zpad ]\n"
            );
        } else {
            let _ = write!(
                out,
                "  %{t}_gr64 = zext i32 %{t}_gr to i64\n\
                 \x20 %{t}_koff = mul i64 %{t}_gr64, %d64\n\
                 \x20 %{t}_krbase = add i64 %k_bh_base, %{t}_koff\n\
                 \x20 %{t}_vok = and i1 %kv_vec_cfg, %{t}_rok\n\
                 \x20 br i1 %{t}_vok, label %{t}_vec, label %{t}_scl_chk\n\
                 {t}_vec:\n\
                 \x20 %{t}_ki = add i64 %{t}_krbase, %dcol8_64\n\
                 \x20 %{t}_kp = getelementptr inbounds {g_ty}, ptr addrspace(1) %K, i64 %{t}_ki\n\
                 \x20 %{t}_kv8 = load <8 x {g_ty}>, ptr addrspace(1) %{t}_kp, align 16\n\
                 \x20 br label %{t}_mrg\n\
                 {t}_scl_chk:\n\
                 \x20 %{t}_need_scl = and i1 %{t}_rok, %dcol_ok\n\
                 \x20 br i1 %{t}_need_scl, label %{t}_scl, label %{t}_zpad\n\
                 {t}_scl:\n"
            );
            for e in 0..8u32 {
                let _ = write!(
                    out,
                    "  %{t}_sd{e} = add i32 %dcol8, {e}\n\
                     \x20 %{t}_sd64_{e} = zext i32 %{t}_sd{e} to i64\n\
                     \x20 %{t}_si_{e} = add i64 %{t}_krbase, %{t}_sd64_{e}\n\
                     \x20 %{t}_sp_{e} = getelementptr inbounds {g_ty}, ptr addrspace(1) %K, i64 %{t}_si_{e}\n\
                     \x20 %{t}_sv_{e} = load {g_ty}, ptr addrspace(1) %{t}_sp_{e}, align 2\n"
                );
            }
            emit_pack_8_elems(out, g_ty, &format!("{t}_ssp"), |e| format!("%{t}_sv_{e}"), &format!("{t}_ss_v8"));
            let _ = write!(
                out,
                "  br label %{t}_mrg\n\
                 {t}_zpad:\n  br label %{t}_mrg\n\
                 {t}_mrg:\n\
                 \x20 %{t}_v8 = phi <8 x {g_ty}> [ %{t}_kv8, %{t}_vec ], [ %{t}_ss_v8, %{t}_scl ], [ zeroinitializer, %{t}_zpad ]\n"
            );
        }
        // Store `<8 x {g_ty}> %{t}_v8` as `<2 x i64>` to swizzled `lds_k[(row << 5) + ((w2 ^ r_chunk) << 1)]`
        let _ = write!(
            out,
            "  %{t}_v64 = bitcast <8 x {g_ty}> %{t}_v8 to <2 x i64>\n\
             \x20 %{t}_rsh = shl i32 %{t}_lr, 5\n\
             \x20 %{t}_wswz = xor i32 %w2, %r_chunk\n\
             \x20 %{t}_w2i = shl i32 %{t}_wswz, 1\n\
             \x20 %{t}_kidx = add i32 %{t}_rsh, %{t}_w2i\n\
             \x20 %{t}_kldsp = getelementptr inbounds i64, ptr addrspace(3) @{kname}.lds_k, i32 %{t}_kidx\n\
             \x20 store <2 x i64> %{t}_v64, ptr addrspace(3) %{t}_kldsp, align 16\n"
        );
    }
}

fn emit_m8_v_stage(out: &mut String, kname: &str, cfg: &CdnaM8FaCfg) {
    let g_ty = if cfg.is_bf16 { "i16" } else { "half" };
    // Thread `tid` (`r_chunk = tid >> 4`, `w2 = tid & 15`, `dcol8 = w2 * 8`) loads 4 rows `r_chunk*4 + r`
    out.push_str("  %vs_rbase = shl i32 %r_chunk, 2\n");
    for r in 0..4u32 {
        let t = format!("vr{r}");
        let _ = write!(
            out,
            "  %{t}_lr = add i32 %vs_rbase, {r}\n\
             \x20 %{t}_gr = add i32 %kv0, %{t}_lr\n\
             \x20 %{t}_rok = icmp ult i32 %{t}_gr, %seq_kv\n"
        );
        if cfg.is_paged {
            let _ = write!(
                out,
                "  br i1 %{t}_rok, label %{t}_pg, label %{t}_zpad\n\
                 {t}_pg:\n\
                 \x20 %{t}_lb = udiv i32 %{t}_gr, %block_size\n\
                 \x20 %{t}_ib = urem i32 %{t}_gr, %block_size\n\
                 \x20 %{t}_lb64 = zext i32 %{t}_lb to i64\n\
                 \x20 %{t}_bti = add i64 %bt_bbase, %{t}_lb64\n\
                 \x20 %{t}_btp = getelementptr inbounds i32, ptr addrspace(1) %block_tables, i64 %{t}_bti\n\
                 \x20 %{t}_pb = load i32, ptr addrspace(1) %{t}_btp, align 4\n\
                 \x20 %{t}_pb64 = zext i32 %{t}_pb to i64\n\
                 \x20 %{t}_bh = mul i64 %{t}_pb64, %nhkv64\n\
                 \x20 %{t}_bh1 = add i64 %{t}_bh, %hkv64\n\
                 \x20 %{t}_bs0 = mul i64 %{t}_bh1, %bs64\n\
                 \x20 %{t}_ib64 = zext i32 %{t}_ib to i64\n\
                 \x20 %{t}_r0 = add i64 %{t}_bs0, %{t}_ib64\n\
                 \x20 %{t}_vrbase = mul i64 %{t}_r0, %d64\n\
                 \x20 br i1 %fp8_kv, label %{t}_fp8_chk, label %{t}_f16_chk\n\
                 {t}_fp8_chk:\n\
                 \x20 br i1 %kv_vec8_cfg, label %{t}_fp8_vec, label %{t}_fp8_scl_chk\n\
                 {t}_fp8_vec:\n\
                 \x20 %{t}_vi8 = add i64 %{t}_vrbase, %dcol8_64\n\
                 \x20 %{t}_vp8 = getelementptr inbounds i8, ptr addrspace(1) %V_cache, i64 %{t}_vi8\n\
                 \x20 %{t}_f8v = load <8 x i8>, ptr addrspace(1) %{t}_vp8, align 8\n"
            );
            emit_fp8_v8_to_f16_v8(out, &format!("{t}_fv"), &format!("%{t}_f8v"));
            let _ = write!(
                out,
                "  br label %{t}_mrg\n\
                 {t}_fp8_scl_chk:\n\
                 \x20 br i1 %dcol_ok, label %{t}_fp8_scl, label %{t}_zpad\n\
                 {t}_fp8_scl:\n"
            );
            for e in 0..8u32 {
                let _ = write!(
                    out,
                    "  %{t}_fd{e} = add i32 %dcol8, {e}\n\
                     \x20 %{t}_fd64_{e} = zext i32 %{t}_fd{e} to i64\n\
                     \x20 %{t}_fi_{e} = add i64 %{t}_vrbase, %{t}_fd64_{e}\n\
                     \x20 %{t}_fp_{e} = getelementptr inbounds i8, ptr addrspace(1) %V_cache, i64 %{t}_fi_{e}\n\
                     \x20 %{t}_fb_{e} = load i8, ptr addrspace(1) %{t}_fp_{e}, align 1\n\
                     \x20 %{t}_fh_{e} = call half @__amda_e4m3_to_f16(i8 %{t}_fb_{e})\n"
                );
            }
            emit_pack_8_elems(out, "half", &format!("{t}_fsp"), |e| format!("%{t}_fh_{e}"), &format!("{t}_fs_v8"));
            let _ = write!(
                out,
                "  br label %{t}_mrg\n\
                 {t}_f16_chk:\n\
                 \x20 br i1 %kv_vec16_cfg, label %{t}_vec, label %{t}_scl_chk\n\
                 {t}_vec:\n\
                 \x20 %{t}_vi = add i64 %{t}_vrbase, %dcol8_64\n\
                 \x20 %{t}_vp = getelementptr inbounds half, ptr addrspace(1) %V_cache, i64 %{t}_vi\n\
                 \x20 %{t}_vv8 = load <8 x half>, ptr addrspace(1) %{t}_vp, align 16\n\
                 \x20 br label %{t}_mrg\n\
                 {t}_scl_chk:\n\
                 \x20 br i1 %dcol_ok, label %{t}_scl, label %{t}_zpad\n\
                 {t}_scl:\n"
            );
            for e in 0..8u32 {
                let _ = write!(
                    out,
                    "  %{t}_sd{e} = add i32 %dcol8, {e}\n\
                     \x20 %{t}_sd64_{e} = zext i32 %{t}_sd{e} to i64\n\
                     \x20 %{t}_si_{e} = add i64 %{t}_vrbase, %{t}_sd64_{e}\n\
                     \x20 %{t}_sp_{e} = getelementptr inbounds half, ptr addrspace(1) %V_cache, i64 %{t}_si_{e}\n\
                     \x20 %{t}_sv_{e} = load half, ptr addrspace(1) %{t}_sp_{e}, align 2\n"
                );
            }
            emit_pack_8_elems(out, "half", &format!("{t}_ssp"), |e| format!("%{t}_sv_{e}"), &format!("{t}_ss_v8"));
            let _ = write!(
                out,
                "  br label %{t}_mrg\n\
                 {t}_zpad:\n  br label %{t}_mrg\n\
                 {t}_mrg:\n\
                 \x20 %{t}_v8 = phi <8 x half> [ %{t}_fv_v8, %{t}_fp8_vec ], [ %{t}_fs_v8, %{t}_fp8_scl ], \
                   [ %{t}_vv8, %{t}_vec ], [ %{t}_ss_v8, %{t}_scl ], [ zeroinitializer, %{t}_zpad ]\n"
            );
        } else {
            let _ = write!(
                out,
                "  %{t}_gr64 = zext i32 %{t}_gr to i64\n\
                 \x20 %{t}_voff = mul i64 %{t}_gr64, %d64\n\
                 \x20 %{t}_vrbase = add i64 %v_bh_base, %{t}_voff\n\
                 \x20 %{t}_vok = and i1 %kv_vec_cfg, %{t}_rok\n\
                 \x20 br i1 %{t}_vok, label %{t}_vec, label %{t}_scl_chk\n\
                 {t}_vec:\n\
                 \x20 %{t}_vi = add i64 %{t}_vrbase, %dcol8_64\n\
                 \x20 %{t}_vp = getelementptr inbounds {g_ty}, ptr addrspace(1) %V, i64 %{t}_vi\n\
                 \x20 %{t}_vv8 = load <8 x {g_ty}>, ptr addrspace(1) %{t}_vp, align 16\n\
                 \x20 br label %{t}_mrg\n\
                 {t}_scl_chk:\n\
                 \x20 %{t}_need_scl = and i1 %{t}_rok, %dcol_ok\n\
                 \x20 br i1 %{t}_need_scl, label %{t}_scl, label %{t}_zpad\n\
                 {t}_scl:\n"
            );
            for e in 0..8u32 {
                let _ = write!(
                    out,
                    "  %{t}_sd{e} = add i32 %dcol8, {e}\n\
                     \x20 %{t}_sd64_{e} = zext i32 %{t}_sd{e} to i64\n\
                     \x20 %{t}_si_{e} = add i64 %{t}_vrbase, %{t}_sd64_{e}\n\
                     \x20 %{t}_sp_{e} = getelementptr inbounds {g_ty}, ptr addrspace(1) %V, i64 %{t}_si_{e}\n\
                     \x20 %{t}_sv_{e} = load {g_ty}, ptr addrspace(1) %{t}_sp_{e}, align 2\n"
                );
            }
            emit_pack_8_elems(out, g_ty, &format!("{t}_ssp"), |e| format!("%{t}_sv_{e}"), &format!("{t}_ss_v8"));
            let _ = write!(
                out,
                "  br label %{t}_mrg\n\
                 {t}_zpad:\n  br label %{t}_mrg\n\
                 {t}_mrg:\n\
                 \x20 %{t}_v8 = phi <8 x {g_ty}> [ %{t}_vv8, %{t}_vec ], [ %{t}_ss_v8, %{t}_scl ], [ zeroinitializer, %{t}_zpad ]\n"
            );
        }
    }
    // 4x8 in-register transpose (constant indices) -> 8 i64 stores into XOR-swizzled `lds_vt`
    for e in 0..8u32 {
        for r in 0..4u32 {
            let _ = writeln!(out, "  %vt_c_{e}_{r} = extractelement <8 x {g_ty}> %vr{r}_v8, i32 {e}");
            if r == 0 {
                let _ = writeln!(out, "  %vt_p_{e}_0 = insertelement <4 x {g_ty}> poison, {g_ty} %vt_c_{e}_0, i32 0");
            } else {
                let prev = r - 1;
                let dst = if r == 3 { format!("%vt_vec_{e}") } else { format!("%vt_p_{e}_{r}") };
                let _ = writeln!(out, "  {dst} = insertelement <4 x {g_ty}> %vt_p_{e}_{prev}, {g_ty} %vt_c_{e}_{r}, i32 {r}");
            }
        }
        let _ = write!(
            out,
            "  %vt_w64_{e} = bitcast <4 x {g_ty}> %vt_vec_{e} to i64\n\
             \x20 %vt_d_{e} = add i32 %dcol8, {e}\n\
             \x20 %vt_dm_{e} = and i32 %vt_d_{e}, 15\n\
             \x20 %vt_sw_{e} = xor i32 %r_chunk, %vt_dm_{e}\n\
             \x20 %vt_sh_{e} = shl i32 %vt_d_{e}, 4\n\
             \x20 %vt_idx_{e} = add i32 %vt_sh_{e}, %vt_sw_{e}\n\
             \x20 %vt_lp_{e} = getelementptr inbounds i64, ptr addrspace(3) @{kname}.lds_vt, i32 %vt_idx_{e}\n\
             \x20 store i64 %vt_w64_{e}, ptr addrspace(3) %vt_lp_{e}, align 8\n"
        );
    }
}

fn emit_pack_8_elems<F: Fn(u32) -> String>(
    out: &mut String,
    elem_ty: &str,
    tmp_pfx: &str,
    get_elem: F,
    dst_name: &str,
) {
    let e0 = get_elem(0);
    let _ = writeln!(out, "  %{tmp_pfx}_0 = insertelement <8 x {elem_ty}> poison, {elem_ty} {e0}, i32 0");
    for e in 1..8u32 {
        let prev = e - 1;
        let el = get_elem(e);
        let dst = if e == 7 {
            format!("%{dst_name}")
        } else {
            format!("%{tmp_pfx}_{e}")
        };
        let _ = writeln!(out, "  {dst} = insertelement <8 x {elem_ty}> %{tmp_pfx}_{prev}, {elem_ty} {el}, i32 {e}");
    }
}

fn emit_fp8_v8_to_f16_v8(out: &mut String, pfx: &str, src_v8i8: &str) {
    for e in 0..8u32 {
        let _ = write!(
            out,
            "  %{pfx}_b{e} = extractelement <8 x i8> {src_v8i8}, i32 {e}\n\
             \x20 %{pfx}_h{e} = call half @__amda_e4m3_to_f16(i8 %{pfx}_b{e})\n"
        );
    }
    emit_pack_8_elems(out, "half", &format!("{pfx}_pk"), |e| format!("%{pfx}_h{e}"), &format!("{pfx}_v8"));
}

fn emit_m8_softmax_branch(out: &mut String, cfg: &CdnaM8FaCfg, is_fast: bool) {
    let (lbl, pfx) = if is_fast { ("soft_fast", "sf") } else { ("soft_masked", "sm") };
    emit_m8_softmax_core(
        out,
        cfg,
        lbl,
        pfx,
        is_fast,
        "%m_cur_",
        "%l_cur_",
        "%st_fin_",
        "%kv0",
        None,
        None,
        None,
        None,
        Some("soft_done"),
    );
}

#[allow(clippy::too_many_arguments)]
fn emit_m8_softmax_core(
    out: &mut String,
    cfg: &CdnaM8FaCfg,
    lbl: &str,
    pfx: &str,
    is_fast: bool,
    m_cur_pfx: &str,
    l_cur_pfx: &str,
    st_pfx: &str,
    kv0_sym: &str,
    out_m_pfx: Option<&str>,
    out_l_pfx: Option<&str>,
    out_avec_pfx: Option<&str>,
    out_pfrag_pfx: Option<&str>,
    next_lbl: Option<&str>,
) {
    let qm_tiles = cfg.br / 64;
    let op_vec_ty = if cfg.is_bf16 {
        match cfg.bf16_abi {
            crate::tile::Bf16OperandAbi::I16 => "<4 x i16>",
            crate::tile::Bf16OperandAbi::Bfloat => "<4 x bfloat>",
        }
    } else {
        "<4 x half>"
    };
    if next_lbl.is_some() {
        let _ = writeln!(out, "{lbl}:");
    }
    if !is_fast {
        for kc in 0..4u32 {
            let kcr = kc * 16;
            for e in 0..4u32 {
                let _ = write!(
                    out,
                    "  %{pfx}_kvp_{kc}_{e}a = add i32 {kv0_sym}, {kcr}\n\
                     \x20 %{pfx}_kvp_{kc}_{e}b = add i32 %{pfx}_kvp_{kc}_{e}a, %lk\n\
                     \x20 %{pfx}_kvp_{kc}_{e} = add i32 %{pfx}_kvp_{kc}_{e}b, {e}\n\
                     \x20 %{pfx}_kvok_{kc}_{e} = icmp ult i32 %{pfx}_kvp_{kc}_{e}, %seq_kv\n"
                );
            }
        }
    }
    if is_fast {
        let _ = write!(
            out,
            "  %{pfx}_slog_v0 = insertelement <4 x float> poison, float %scale_log2, i32 0\n\
             \x20 %{pfx}_slog_vec = shufflevector <4 x float> %{pfx}_slog_v0, <4 x float> poison, <4 x i32> zeroinitializer\n",
        );
    }
    for qm in 0..qm_tiles {
        let m_new_dst = out_m_pfx.map_or_else(|| format!("%{pfx}_m_new_{qm}"), |p| format!("%{p}{qm}"));
        let l_new_dst = out_l_pfx.map_or_else(|| format!("%{pfx}_l_new_{qm}"), |p| format!("%{p}{qm}"));
        let avec_dst = out_avec_pfx.map_or_else(|| format!("%{pfx}_avec_{qm}"), |p| format!("%{p}{qm}"));
        let mut kc_max = Vec::with_capacity(4);
        for kc in 0..4u32 {
            if is_fast {
                let _ = writeln!(
                    out,
                    "  %{pfx}_ssv_{qm}_{kc} = fmul fast <4 x float> {st_pfx}{qm}_{kc}, %{pfx}_slog_vec"
                );
            }
            for e in 0..4u32 {
                if is_fast {
                    let _ = writeln!(
                        out,
                        "  %{pfx}_ss_{qm}_{kc}_{e} = extractelement <4 x float> %{pfx}_ssv_{qm}_{kc}, i32 {e}"
                    );
                } else {
                    let _ = write!(
                        out,
                        "  %{pfx}_sr_{qm}_{kc}_{e} = extractelement <4 x float> {st_pfx}{qm}_{kc}, i32 {e}\n\
                         \x20 %{pfx}_ss_{qm}_{kc}_{e} = fmul fast float %{pfx}_sr_{qm}_{kc}_{e}, %scale_log2\n\
                         \x20 %{pfx}_cok_{qm}_{kc}_{e} = icmp ule i32 %{pfx}_kvp_{kc}_{e}, %q_caus_lim_{qm}\n\
                         \x20 %{pfx}_cgd_{qm}_{kc}_{e} = or i1 %not_causal, %{pfx}_cok_{qm}_{kc}_{e}\n\
                         \x20 %{pfx}_qk_{qm}_{kc}_{e} = and i1 %q_ok_{qm}, %{pfx}_kvok_{kc}_{e}\n\
                         \x20 %{pfx}_vok_{qm}_{kc}_{e} = and i1 %{pfx}_qk_{qm}_{kc}_{e}, %{pfx}_cgd_{qm}_{kc}_{e}\n\
                         \x20 %{pfx}_s_{qm}_{kc}_{e} = select i1 %{pfx}_vok_{qm}_{kc}_{e}, float %{pfx}_ss_{qm}_{kc}_{e}, float 0xC180000000000000\n"
                    );
                }
            }
            let s_name = |e: u32| -> String {
                if is_fast {
                    format!("%{pfx}_ss_{qm}_{kc}_{e}")
                } else {
                    format!("%{pfx}_s_{qm}_{kc}_{e}")
                }
            };
            let _ = write!(
                out,
                "  %{pfx}_m01_{qm}_{kc} = call fast float @llvm.maxnum.f32(float {}, float {})\n\
                 \x20 %{pfx}_m23_{qm}_{kc} = call fast float @llvm.maxnum.f32(float {}, float {})\n\
                 \x20 %{pfx}_mk_{qm}_{kc} = call fast float @llvm.maxnum.f32(float %{pfx}_m01_{qm}_{kc}, float %{pfx}_m23_{qm}_{kc})\n",
                s_name(0),
                s_name(1),
                s_name(2),
                s_name(3)
            );
            kc_max.push(format!("%{pfx}_mk_{qm}_{kc}"));
        }
        let _ = write!(
            out,
            "  %{pfx}_mx01_{qm} = call fast float @llvm.maxnum.f32(float {}, float {})\n\
             \x20 %{pfx}_mx23_{qm} = call fast float @llvm.maxnum.f32(float {}, float {})\n\
             \x20 %{pfx}_mloc_{qm} = call fast float @llvm.maxnum.f32(float %{pfx}_mx01_{qm}, float %{pfx}_mx23_{qm})\n\
             \x20 %{pfx}_ml_i_{qm} = bitcast float %{pfx}_mloc_{qm} to i32\n\
             \x20 %{pfx}_mp16_i_{qm} = call i32 @llvm.amdgcn.ds.bpermute(i32 %lg_a16, i32 %{pfx}_ml_i_{qm})\n\
             \x20 %{pfx}_mp16_{qm} = bitcast i32 %{pfx}_mp16_i_{qm} to float\n\
             \x20 %{pfx}_mh1_{qm} = call fast float @llvm.maxnum.f32(float %{pfx}_mloc_{qm}, float %{pfx}_mp16_{qm})\n\
             \x20 %{pfx}_mh1_i_{qm} = bitcast float %{pfx}_mh1_{qm} to i32\n\
             \x20 %{pfx}_mp32_i_{qm} = call i32 @llvm.amdgcn.ds.bpermute(i32 %lg_a32, i32 %{pfx}_mh1_i_{qm})\n\
             \x20 %{pfx}_mp32_{qm} = bitcast i32 %{pfx}_mp32_i_{qm} to float\n\
             \x20 %{pfx}_mtile_{qm} = call fast float @llvm.maxnum.f32(float %{pfx}_mh1_{qm}, float %{pfx}_mp32_{qm})\n\
             \x20 {m_new_dst} = call fast float @llvm.maxnum.f32(float {m_cur_pfx}{qm}, float %{pfx}_mtile_{qm})\n\
             \x20 %{pfx}_mdiff_{qm} = fsub fast float {m_cur_pfx}{qm}, {m_new_dst}\n\
             \x20 %{pfx}_alpha_{qm} = call fast float @llvm.exp2.f32(float %{pfx}_mdiff_{qm})\n",
            kc_max[0], kc_max[1], kc_max[2], kc_max[3]
        );
        if is_fast {
            let _ = write!(
                out,
                "  %{pfx}_mn_v0_{qm} = insertelement <4 x float> poison, float {m_new_dst}, i32 0\n\
                 \x20 %{pfx}_mn_vec_{qm} = shufflevector <4 x float> %{pfx}_mn_v0_{qm}, <4 x float> poison, <4 x i32> zeroinitializer\n"
            );
        }
        let mut kc_sum = Vec::with_capacity(4);
        for kc in 0..4u32 {
            let pfrag_dst = out_pfrag_pfx.map_or_else(|| format!("%{pfx}_pfrag_{qm}_{kc}"), |p| format!("%{p}{qm}_{kc}"));
            if is_fast && !cfg.is_bf16 {
                let _ = writeln!(
                    out,
                    "  %{pfx}_sdv_{qm}_{kc} = fsub fast <4 x float> %{pfx}_ssv_{qm}_{kc}, %{pfx}_mn_vec_{qm}"
                );
                for e in 0..4u32 {
                    let _ = write!(
                        out,
                        "  %{pfx}_sd_{qm}_{kc}_{e} = extractelement <4 x float> %{pfx}_sdv_{qm}_{kc}, i32 {e}\n\
                         \x20 %{pfx}_p_{qm}_{kc}_{e} = call fast float @llvm.exp2.f32(float %{pfx}_sd_{qm}_{kc}_{e})\n"
                    );
                }
                let _ = write!(
                    out,
                    "  %{pfx}_pk0_{qm}_{kc} = call <2 x half> @llvm.amdgcn.cvt.pkrtz(float %{pfx}_p_{qm}_{kc}_0, float %{pfx}_p_{qm}_{kc}_1)\n\
                     \x20 %{pfx}_pk1_{qm}_{kc} = call <2 x half> @llvm.amdgcn.cvt.pkrtz(float %{pfx}_p_{qm}_{kc}_2, float %{pfx}_p_{qm}_{kc}_3)\n\
                     \x20 {pfrag_dst} = shufflevector <2 x half> %{pfx}_pk0_{qm}_{kc}, <2 x half> %{pfx}_pk1_{qm}_{kc}, <4 x i32> <i32 0, i32 1, i32 2, i32 3>\n"
                );
            } else if is_fast && cfg.is_bf16 {
                let _ = writeln!(
                    out,
                    "  %{pfx}_sdv_{qm}_{kc} = fsub fast <4 x float> %{pfx}_ssv_{qm}_{kc}, %{pfx}_mn_vec_{qm}"
                );
                for e in 0..4u32 {
                    let _ = write!(
                        out,
                        "  %{pfx}_sd_{qm}_{kc}_{e} = extractelement <4 x float> %{pfx}_sdv_{qm}_{kc}, i32 {e}\n\
                         \x20 %{pfx}_p_{qm}_{kc}_{e} = call fast float @llvm.exp2.f32(float %{pfx}_sd_{qm}_{kc}_{e})\n"
                    );
                    if e == 0 {
                        let _ = writeln!(
                            out,
                            "  %{pfx}_pv4_{qm}_{kc}_0 = insertelement <4 x float> poison, float %{pfx}_p_{qm}_{kc}_0, i32 0"
                        );
                    } else {
                        let prev = e - 1;
                        let dst = if e == 3 {
                            format!("%{pfx}_pv4_{qm}_{kc}")
                        } else {
                            format!("%{pfx}_pv4_{qm}_{kc}_{e}")
                        };
                        let _ = writeln!(
                            out,
                            "  {dst} = insertelement <4 x float> %{pfx}_pv4_{qm}_{kc}_{prev}, float %{pfx}_p_{qm}_{kc}_{e}, i32 {e}"
                        );
                    }
                }
                let pf_i_dst = if cfg.bf16_abi == crate::tile::Bf16OperandAbi::Bfloat {
                    format!("%{pfx}_pf_i_{qm}_{kc}")
                } else {
                    pfrag_dst.clone()
                };
                let _ = write!(
                    out,
                    "  %{pfx}_bi_{qm}_{kc} = bitcast <4 x float> %{pfx}_pv4_{qm}_{kc} to <4 x i32>\n\
                     \x20 %{pfx}_la_{qm}_{kc} = lshr <4 x i32> %{pfx}_bi_{qm}_{kc}, <i32 16, i32 16, i32 16, i32 16>\n\
                     \x20 %{pfx}_lsb_{qm}_{kc} = and <4 x i32> %{pfx}_la_{qm}_{kc}, <i32 1, i32 1, i32 1, i32 1>\n\
                     \x20 %{pfx}_ra_{qm}_{kc} = add <4 x i32> %{pfx}_bi_{qm}_{kc}, <i32 32767, i32 32767, i32 32767, i32 32767>\n\
                     \x20 %{pfx}_rn_{qm}_{kc} = add <4 x i32> %{pfx}_ra_{qm}_{kc}, %{pfx}_lsb_{qm}_{kc}\n\
                     \x20 %{pfx}_sh_{qm}_{kc} = lshr <4 x i32> %{pfx}_rn_{qm}_{kc}, <i32 16, i32 16, i32 16, i32 16>\n\
                     \x20 {pf_i_dst} = trunc <4 x i32> %{pfx}_sh_{qm}_{kc} to <4 x i16>\n"
                );
                if cfg.bf16_abi == crate::tile::Bf16OperandAbi::Bfloat {
                    let _ = writeln!(
                        out,
                        "  {pfrag_dst} = bitcast <4 x i16> {pf_i_dst} to {op_vec_ty}"
                    );
                }
            } else {
                for e in 0..4u32 {
                    let s_src = if is_fast {
                        format!("%{pfx}_ss_{qm}_{kc}_{e}")
                    } else {
                        format!("%{pfx}_s_{qm}_{kc}_{e}")
                    };
                    let _ = write!(
                        out,
                        "  %{pfx}_sd_{qm}_{kc}_{e} = fsub fast float {s_src}, {m_new_dst}\n\
                         \x20 %{pfx}_pe_{qm}_{kc}_{e} = call fast float @llvm.exp2.f32(float %{pfx}_sd_{qm}_{kc}_{e})\n"
                    );
                    if is_fast {
                        let _ = writeln!(out, "  %{pfx}_p_{qm}_{kc}_{e} = fadd fast float %{pfx}_pe_{qm}_{kc}_{e}, 0.0");
                    } else {
                        let _ = writeln!(
                            out,
                            "  %{pfx}_p_{qm}_{kc}_{e} = select i1 %{pfx}_vok_{qm}_{kc}_{e}, float %{pfx}_pe_{qm}_{kc}_{e}, float 0.0"
                        );
                    }
                    if cfg.is_bf16 {
                        let _ = writeln!(
                            out,
                            "  %{pfx}_ph_{qm}_{kc}_{e} = call i16 @__amda_f32_to_bf16(float %{pfx}_p_{qm}_{kc}_{e})"
                        );
                    } else {
                        let _ = writeln!(
                            out,
                            "  %{pfx}_ph_{qm}_{kc}_{e} = fptrunc float %{pfx}_p_{qm}_{kc}_{e} to half"
                        );
                    }
                    let p_el_ty = if cfg.is_bf16 { "i16" } else { "half" };
                    if e == 0 {
                        let _ = writeln!(
                            out,
                            "  %{pfx}_pv_{qm}_{kc}_0 = insertelement <4 x {p_el_ty}> poison, {p_el_ty} %{pfx}_ph_{qm}_{kc}_0, i32 0"
                        );
                    } else {
                        let prev = e - 1;
                        let dst = if e == 3 {
                            if cfg.is_bf16 && cfg.bf16_abi == crate::tile::Bf16OperandAbi::Bfloat {
                                format!("%{pfx}_pf_i_{qm}_{kc}")
                            } else {
                                pfrag_dst.clone()
                            }
                        } else {
                            format!("%{pfx}_pv_{qm}_{kc}_{e}")
                        };
                        let _ = writeln!(
                            out,
                            "  {dst} = insertelement <4 x {p_el_ty}> %{pfx}_pv_{qm}_{kc}_{prev}, {p_el_ty} %{pfx}_ph_{qm}_{kc}_{e}, i32 {e}"
                        );
                    }
                }
                if cfg.is_bf16 && cfg.bf16_abi == crate::tile::Bf16OperandAbi::Bfloat {
                    let _ = writeln!(
                        out,
                        "  {pfrag_dst} = bitcast <4 x i16> %{pfx}_pf_i_{qm}_{kc} to {op_vec_ty}"
                    );
                }
            }
            let _ = write!(
                out,
                "  %{pfx}_l01_{qm}_{kc} = fadd fast float %{pfx}_p_{qm}_{kc}_0, %{pfx}_p_{qm}_{kc}_1\n\
                 \x20 %{pfx}_l23_{qm}_{kc} = fadd fast float %{pfx}_p_{qm}_{kc}_2, %{pfx}_p_{qm}_{kc}_3\n\
                 \x20 %{pfx}_lk_{qm}_{kc} = fadd fast float %{pfx}_l01_{qm}_{kc}, %{pfx}_l23_{qm}_{kc}\n"
            );
            kc_sum.push(format!("%{pfx}_lk_{qm}_{kc}"));
        }
        let _ = write!(
            out,
            "  %{pfx}_lx01_{qm} = fadd fast float {}, {}\n\
             \x20 %{pfx}_lx23_{qm} = fadd fast float {}, {}\n\
             \x20 %{pfx}_lloc_{qm} = fadd fast float %{pfx}_lx01_{qm}, %{pfx}_lx23_{qm}\n\
             \x20 %{pfx}_ll_i_{qm} = bitcast float %{pfx}_lloc_{qm} to i32\n\
             \x20 %{pfx}_lp16_i_{qm} = call i32 @llvm.amdgcn.ds.bpermute(i32 %lg_a16, i32 %{pfx}_ll_i_{qm})\n\
             \x20 %{pfx}_lp16_{qm} = bitcast i32 %{pfx}_lp16_i_{qm} to float\n\
             \x20 %{pfx}_lh1_{qm} = fadd fast float %{pfx}_lloc_{qm}, %{pfx}_lp16_{qm}\n\
             \x20 %{pfx}_lh1_i_{qm} = bitcast float %{pfx}_lh1_{qm} to i32\n\
             \x20 %{pfx}_lp32_i_{qm} = call i32 @llvm.amdgcn.ds.bpermute(i32 %lg_a32, i32 %{pfx}_lh1_i_{qm})\n\
             \x20 %{pfx}_lp32_{qm} = bitcast i32 %{pfx}_lp32_i_{qm} to float\n\
             \x20 %{pfx}_ltile_{qm} = fadd fast float %{pfx}_lh1_{qm}, %{pfx}_lp32_{qm}\n\
             \x20 {l_new_dst} = call fast float @llvm.fma.f32(float {l_cur_pfx}{qm}, float %{pfx}_alpha_{qm}, float %{pfx}_ltile_{qm})\n\
             \x20 %{pfx}_ar_i_{qm} = bitcast float %{pfx}_alpha_{qm} to i32\n",
            kc_sum[0], kc_sum[1], kc_sum[2], kc_sum[3]
        );
        for e in 0..4u32 {
            let _ = write!(
                out,
                "  %{pfx}_av_i_{qm}_{e} = call i32 @llvm.amdgcn.ds.bpermute(i32 %al_a{e}, i32 %{pfx}_ar_i_{qm})\n\
                 \x20 %{pfx}_av_f_{qm}_{e} = bitcast i32 %{pfx}_av_i_{qm}_{e} to float\n"
            );
            if e == 0 {
                let _ = writeln!(out, "  %{pfx}_av_v_{qm}_0 = insertelement <4 x float> poison, float %{pfx}_av_f_{qm}_0, i32 0");
            } else {
                let prev = e - 1;
                let dst = if e == 3 {
                    avec_dst.clone()
                } else {
                    format!("%{pfx}_av_v_{qm}_{e}")
                };
                let _ = writeln!(out, "  {dst} = insertelement <4 x float> %{pfx}_av_v_{qm}_{prev}, float %{pfx}_av_f_{qm}_{e}, i32 {e}");
            }
        }
    }
    if let Some(nxt) = next_lbl {
        let _ = writeln!(out, "  br label %{nxt}\n");
    }
}

fn emit_ggml_fattn_mfma_kernel(out: &mut String) {
    let name = GGML_FATTN_MFMA_F16;
    let cfg = CdnaM8FaCfg {
        br: GGML_FATTN_MFMA_BR,
        is_bf16: false,
        bf16_abi: crate::tile::Bf16OperandAbi::I16,
        is_paged: false,
    };
    let op_vec_ty = "<4 x half>";
    let mfma_intr = "llvm.amdgcn.mfma.f32.16x16x16f16";
    let barrier = "  fence syncscope(\"workgroup\") release\n  call void @llvm.amdgcn.s.barrier()\n  \
                   fence syncscope(\"workgroup\") acquire\n";
    let _ = writeln!(
        out,
        "@{name}.lds_k = internal addrspace(3) global [2048 x i64] undef, align 16\n\
         @{name}.lds_vt = internal addrspace(3) global [2048 x i64] undef, align 16\n\n\
         define amdgpu_kernel void @{name}(ptr addrspace(1) noalias readonly %Q, ptr addrspace(1) noalias readonly %K, \
         ptr addrspace(1) noalias readonly %V, ptr addrspace(1) noalias readonly %mask, ptr addrspace(1) noalias writeonly %O, \
         i64 %k_s3, i64 %v_s3, i64 %m_s2, i64 %m_s3, \
         i32 %nh_q, i32 %nh_kv, i32 %seq_q, i32 %seq_kv, i32 %d, float %scale, \
         i32 %q_s1, i32 %q_s2, i32 %q_s3, i32 %k_s1, i32 %k_s2, i32 %v_s1, i32 %v_s2, \
         i32 %m_ne2, i32 %m_ne3, i32 %m_s1, ptr addrspace(1) noalias readonly %sinks) #6 {{"
    );
    out.push_str(
        "entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %bx = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %hq = call i32 @llvm.amdgcn.workgroup.id.y()\n\
         \x20 %bz = call i32 @llvm.amdgcn.workgroup.id.z()\n\
         \x20 %sq_zero = icmp eq i32 %seq_q, 0\n\
         \x20 %d_zero = icmp eq i32 %d, 0\n\
         \x20 %any_zero = or i1 %sq_zero, %d_zero\n\
         \x20 br i1 %any_zero, label %exit, label %chk_bx\n\n\
         chk_bx:\n\
         \x20 %qb_blk = shl i32 %bx, 6\n\
         \x20 %blk_oob = icmp uge i32 %qb_blk, %seq_q\n\
         \x20 br i1 %blk_oob, label %exit, label %init\n\ninit:\n\
         \x20 %wave = lshr i32 %tid, 6\n\
         \x20 %lane = and i32 %tid, 63\n\
         \x20 %l16 = and i32 %lane, 15\n\
         \x20 %lg = lshr i32 %lane, 4\n\
         \x20 %lk = shl i32 %lg, 2\n\
         \x20 %w16 = shl i32 %wave, 4\n\
         \x20 %q_wave_base = add i32 %qb_blk, %w16\n\
         \x20 %q_pos = add i32 %q_wave_base, %l16\n\
         \x20 %q_valid = icmp ult i32 %q_pos, %seq_q\n\
         \x20 %q_end0 = add i32 %qb_blk, 64\n\
         \x20 %wg_q_full = icmp ule i32 %q_end0, %seq_q\n\
         \x20 %d_gt64 = icmp ugt i32 %d, 64\n\
         \x20 %d_eq64 = icmp eq i32 %d, 64\n\
         \x20 %d_eq128 = icmp eq i32 %d, 128\n\
         \x20 %d_fast_sz = or i1 %d_eq64, %d_eq128\n\
         \x20 %o_fast_ok = and i1 %wg_q_full, %d_fast_sz\n\
         \x20 %gqa_grp = udiv i32 %nh_q, %nh_kv\n\
         \x20 %hkv = udiv i32 %hq, %gqa_grp\n\
         \x20 %bz64 = zext i32 %bz to i64\n\
         \x20 %nhq64 = zext i32 %nh_q to i64\n\
         \x20 %hq64 = zext i32 %hq to i64\n\
         \x20 %hkv64 = zext i32 %hkv to i64\n\
         \x20 %sq64 = zext i32 %seq_q to i64\n\
         \x20 %d64 = zext i32 %d to i64\n\
         \x20 %qs1_64 = sext i32 %q_s1 to i64\n\
         \x20 %qs2_64 = sext i32 %q_s2 to i64\n\
         \x20 %qs3_64 = sext i32 %q_s3 to i64\n\
         \x20 %q_b0 = mul i64 %bz64, %qs3_64\n\
         \x20 %q_h0 = mul i64 %hq64, %qs2_64\n\
         \x20 %q_bh_base = add i64 %q_b0, %q_h0\n\
         \x20 %q_pos64 = zext i32 %q_pos to i64\n\
         \x20 %q_row_off = mul i64 %q_pos64, %qs1_64\n\
         \x20 %q_row_base = add i64 %q_bh_base, %q_row_off\n\
         \x20 %ks1_64 = sext i32 %k_s1 to i64\n\
         \x20 %ks2_64 = sext i32 %k_s2 to i64\n\
         \x20 %k_b0 = mul i64 %bz64, %k_s3\n\
         \x20 %k_h0 = mul i64 %hkv64, %ks2_64\n\
         \x20 %k_bh_base = add i64 %k_b0, %k_h0\n\
         \x20 %vs1_64 = sext i32 %v_s1 to i64\n\
         \x20 %vs2_64 = sext i32 %v_s2 to i64\n\
         \x20 %v_b0 = mul i64 %bz64, %v_s3\n\
         \x20 %v_h0 = mul i64 %hkv64, %vs2_64\n\
         \x20 %v_bh_base = add i64 %v_b0, %v_h0\n\
         \x20 %has_mask = icmp ne ptr addrspace(1) %mask, null\n\
         \x20 %mn2_z = icmp eq i32 %m_ne2, 0\n\
         \x20 %mn2_safe = select i1 %mn2_z, i32 1, i32 %m_ne2\n\
         \x20 %mn3_z = icmp eq i32 %m_ne3, 0\n\
         \x20 %mn3_safe = select i1 %mn3_z, i32 1, i32 %m_ne3\n\
         \x20 %mh_idx = urem i32 %hq, %mn2_safe\n\
         \x20 %mb_idx = urem i32 %bz, %mn3_safe\n\
         \x20 %mh64 = zext i32 %mh_idx to i64\n\
         \x20 %mb64 = zext i32 %mb_idx to i64\n\
         \x20 %m_b0 = mul i64 %mb64, %m_s3\n\
         \x20 %m_h0 = mul i64 %mh64, %m_s2\n\
         \x20 %m_bh_base = add i64 %m_b0, %m_h0\n\
         \x20 %ms1_64 = sext i32 %m_s1 to i64\n\
         \x20 %m_qoff = mul i64 %q_pos64, %ms1_64\n\
         \x20 %m_row_base = add i64 %m_bh_base, %m_qoff\n\
         \x20 %q_max_raw = add i32 %qb_blk, 63\n\
         \x20 %seq_q_m1 = sub i32 %seq_q, 1\n\
         \x20 %q_max = call i32 @llvm.umin.i32(i32 %q_max_raw, i32 %seq_q_m1)\n\
         \x20 %q_max64 = zext i32 %q_max to i64\n\
         \x20 %m_qmax_off = mul i64 %q_max64, %ms1_64\n\
         \x20 %m_qmax_row = add i64 %m_bh_base, %m_qmax_off\n\
         \x20 %o_b0 = mul i64 %bz64, %sq64\n\
         \x20 %q_pi = ptrtoint ptr addrspace(1) %Q to i64\n\
         \x20 %q_pm = and i64 %q_pi, 15\n\
         \x20 %q_pok = icmp eq i64 %q_pm, 0\n\
         \x20 %qs_or0 = or i32 %q_s1, %q_s2\n\
         \x20 %qs_or1 = or i32 %qs_or0, %q_s3\n\
         \x20 %qs_or2 = or i32 %qs_or1, %d\n\
         \x20 %qs_m4 = and i32 %qs_or2, 3\n\
         \x20 %qs_ok = icmp eq i32 %qs_m4, 0\n\
         \x20 %d_ge4 = icmp uge i32 %d, 4\n\
         \x20 %q_vc0 = and i1 %q_pok, %qs_ok\n\
         \x20 %q_vec_cfg = and i1 %q_vc0, %d_ge4\n\
         \x20 br i1 %q_vec_cfg, label %gq_vec, label %gq_scl\n\n\
         gq_vec:\n\
         \x20 %gqv_sc0 = insertelement <4 x float> poison, float %scale, i32 0\n\
         \x20 %gqv_sc = shufflevector <4 x float> %gqv_sc0, <4 x float> poison, <4 x i32> zeroinitializer\n",
    );
    for dt in 0..8u32 {
        let d_sub = dt * 16;
        let _ = write!(
            out,
            "  %gqv_{dt}_d0 = add i32 %lk, {d_sub}\n\
             \x20 %gqv_{dt}_dok = icmp ult i32 %gqv_{dt}_d0, %d\n\
             \x20 %gqv_{dt}_ok = and i1 %q_valid, %gqv_{dt}_dok\n\
             \x20 %gqv_{dt}_d64 = zext i32 %gqv_{dt}_d0 to i64\n\
             \x20 %gqv_{dt}_i0 = add i64 %q_row_base, %gqv_{dt}_d64\n\
             \x20 %gqv_{dt}_i = select i1 %gqv_{dt}_ok, i64 %gqv_{dt}_i0, i64 %q_bh_base\n\
             \x20 %gqv_{dt}_p = getelementptr inbounds float, ptr addrspace(1) %Q, i64 %gqv_{dt}_i\n\
             \x20 %gqv_{dt}_ld = load <4 x float>, ptr addrspace(1) %gqv_{dt}_p, align 16\n\
             \x20 %gqv_{dt}_sm = fmul fast <4 x float> %gqv_{dt}_ld, %gqv_sc\n\
             \x20 %gqv_{dt}_h = fptrunc <4 x float> %gqv_{dt}_sm to <4 x half>\n\
             \x20 %gqv_{dt}_v = select i1 %gqv_{dt}_ok, <4 x half> %gqv_{dt}_h, <4 x half> zeroinitializer\n"
        );
    }
    out.push_str("  br label %gq_mrg\n\ngq_scl:\n");
    for dt in 0..8u32 {
        let d_sub = dt * 16;
        for e in 0..4u32 {
            let tag = format!("gql{dt}_{e}");
            let _ = write!(
                out,
                "  %{tag}_d0 = add i32 %lk, {}\n\
                 \x20 %{tag}_dok = icmp ult i32 %{tag}_d0, %d\n\
                 \x20 %{tag}_ok = and i1 %q_valid, %{tag}_dok\n\
                 \x20 %{tag}_d64 = zext i32 %{tag}_d0 to i64\n\
                 \x20 %{tag}_i0 = add i64 %q_row_base, %{tag}_d64\n\
                 \x20 %{tag}_i = select i1 %{tag}_ok, i64 %{tag}_i0, i64 %q_bh_base\n\
                 \x20 %{tag}_p = getelementptr inbounds float, ptr addrspace(1) %Q, i64 %{tag}_i\n\
                 \x20 %{tag}_ld = load float, ptr addrspace(1) %{tag}_p, align 4\n\
                 \x20 %{tag}_sc = fmul float %{tag}_ld, %scale\n\
                 \x20 %{tag}_h = fptrunc float %{tag}_sc to half\n\
                 \x20 %{tag}_v = select i1 %{tag}_ok, half %{tag}_h, half 0xH0000\n",
                d_sub + e
            );
            if e == 0 {
                let _ = writeln!(out, "  %gqfv{dt}_0 = insertelement <4 x half> poison, half %{tag}_v, i32 0");
            } else {
                let prev = e - 1;
                let dst = if e == 3 {
                    format!("%gqs_{dt}_v")
                } else {
                    format!("%gqfv{dt}_{e}")
                };
                let _ = writeln!(
                    out,
                    "  {dst} = insertelement <4 x half> %gqfv{dt}_{prev}, half %{tag}_v, i32 {e}"
                );
            }
        }
    }
    out.push_str("  br label %gq_mrg\n\ngq_mrg:\n");
    for dt in 0..8u32 {
        let _ = writeln!(
            out,
            "  %qd_0_{dt} = phi <4 x half> [ %gqv_{dt}_v, %gq_vec ], [ %gqs_{dt}_v, %gq_scl ]"
        );
    }

    out.push_str(
        "  %r_chunk = lshr i32 %tid, 4\n\
         \x20 %w2 = and i32 %tid, 15\n\
         \x20 %dcol8 = shl i32 %w2, 3\n\
         \x20 %dcol8_64 = zext i32 %dcol8 to i64\n\
         \x20 %dcol_ok = icmp ult i32 %dcol8, %d\n\
         \x20 %k_pi = ptrtoint ptr addrspace(1) %K to i64\n\
         \x20 %v_pi = ptrtoint ptr addrspace(1) %V to i64\n\
         \x20 %kv_por = or i64 %k_pi, %v_pi\n\
         \x20 %kv_por1 = or i64 %kv_por, %k_s3\n\
         \x20 %kv_por2 = or i64 %kv_por1, %v_s3\n\
         \x20 %kv_pm = and i64 %kv_por2, 15\n\
         \x20 %kv_pok = icmp eq i64 %kv_pm, 0\n\
         \x20 %ks1_m = and i32 %k_s1, 7\n\
         \x20 %ks2_m = and i32 %k_s2, 7\n\
         \x20 %vs1_m = and i32 %v_s1, 7\n\
         \x20 %vs2_m = and i32 %v_s2, 7\n\
         \x20 %dm7 = and i32 %d, 7\n\
         \x20 %kv_sm0 = or i32 %ks1_m, %ks2_m\n\
         \x20 %kv_sm1 = or i32 %vs1_m, %vs2_m\n\
         \x20 %kv_sm2 = or i32 %kv_sm0, %kv_sm1\n\
         \x20 %kv_sm3 = or i32 %kv_sm2, %dm7\n\
         \x20 %kv_sal = icmp eq i32 %kv_sm3, 0\n\
         \x20 %d_ge8 = icmp uge i32 %d, 8\n\
         \x20 %kv_p_sal = and i1 %kv_pok, %kv_sal\n\
         \x20 %kv_vec_cfg = and i1 %kv_p_sal, %d_ge8\n\
         \x20 %m_pi = ptrtoint ptr addrspace(1) %mask to i64\n\
         \x20 %m_ms_or = or i64 %m_s2, %m_s3\n\
         \x20 %m_p_or = or i64 %m_pi, %m_ms_or\n\
         \x20 %m_pm = and i64 %m_p_or, 3\n\
         \x20 %m_pi_m8 = and i64 %m_pi, 7\n\
         \x20 %m_pok = icmp eq i64 %m_pi_m8, 0\n\
         \x20 %ms1_m4 = and i32 %m_s1, 3\n\
         \x20 %m_sok = icmp eq i32 %ms1_m4, 0\n\
         \x20 %m_sok2 = icmp eq i64 %m_pm, 0\n\
         \x20 %m_vc0 = and i1 %m_pok, %m_sok\n\
         \x20 %m_vec_cfg = and i1 %m_vc0, %m_sok2\n\
         \x20 %vr_base = shl i32 %r_chunk, 2\n\
         \x20 %lgx16 = xor i32 %lane, 16\n\
         \x20 %lg_a16 = shl i32 %lgx16, 2\n\
         \x20 %lgx32 = xor i32 %lane, 32\n\
         \x20 %lg_a32 = shl i32 %lgx32, 2\n\
         \x20 %al_a0 = shl i32 %lk, 2\n\
         \x20 %al_a1 = add i32 %al_a0, 4\n\
         \x20 %al_a2 = add i32 %al_a0, 8\n\
         \x20 %al_a3 = add i32 %al_a0, 12\n\
         \x20 br label %kv_loop\n\nkv_loop:\n\
         \x20 %kv0 = phi i32 [ 0, %gq_mrg ], [ %kv0n, %kv_loop_end ]\n\
         \x20 %m_cur_0 = phi float [ 0xC620000000000000, %gq_mrg ], [ %m_end, %kv_loop_end ]\n\
         \x20 %l_cur_0 = phi float [ 0.0, %gq_mrg ], [ %l_end, %kv_loop_end ]\n",
    );
    for dt in 0..8u32 {
        let _ = writeln!(
            out,
            "  %oa_0_{dt} = phi <4 x float> [ zeroinitializer, %gq_mrg ], [ %on_end_{dt}, %kv_loop_end ]"
        );
    }
    out.push_str(
        "  %kv_done = icmp uge i32 %kv0, %seq_kv\n\
         \x20 br i1 %kv_done, label %epi, label %kv_skip_chk\n\n\
         kv_skip_chk:\n\
         \x20 %kv_past_q = icmp ugt i32 %kv0, %q_max\n\
         \x20 %kv_chk_m = and i1 %has_mask, %kv_past_q\n\
         \x20 br i1 %kv_chk_m, label %kv_mask_probe, label %kv_stage\n\n\
         kv_mask_probe:\n\
         \x20 %kv0_64 = zext i32 %kv0 to i64\n\
         \x20 %mp_i = add i64 %m_qmax_row, %kv0_64\n\
         \x20 %mp_p = getelementptr inbounds half, ptr addrspace(1) %mask, i64 %mp_i\n\
         \x20 %mp_h = load half, ptr addrspace(1) %mp_p, align 2\n\
         \x20 %mp_f = fpext half %mp_h to float\n\
         \x20 %mp_neg = fcmp olt float %mp_f, -1.0e4\n\
         \x20 br i1 %mp_neg, label %kv_skip, label %kv_stage\n\n\
         kv_skip:\n\
         \x20 br label %kv_loop_end\n\nkv_stage:\n\
         \x20 %kv_end_t = add i32 %kv0, 64\n\
         \x20 %kv_full_64 = icmp ule i32 %kv_end_t, %seq_kv\n\
         \x20 %kv_tile_fast = and i1 %kv_vec_cfg, %kv_full_64\n\
         \x20 br i1 %kv_tile_fast, label %kv_fast_ld, label %kv_slow_ld\n\n\
         kv_fast_ld:\n",
    );
    for c in 0..4u32 {
        let roff = c * 16;
        let _ = write!(
            out,
            "  %gkf_lr_{c} = add i32 %r_chunk, {roff}\n\
             \x20 %gkf_gr_{c} = add i32 %kv0, %gkf_lr_{c}\n\
             \x20 %gkf_gr64_{c} = zext i32 %gkf_gr_{c} to i64\n\
             \x20 %gkf_off_{c} = mul i64 %gkf_gr64_{c}, %ks1_64\n\
             \x20 %gkf_rb_{c} = add i64 %k_bh_base, %gkf_off_{c}\n\
             \x20 %gkf_i0_{c} = add i64 %gkf_rb_{c}, %dcol8_64\n\
             \x20 %gkf_i_{c} = select i1 %dcol_ok, i64 %gkf_i0_{c}, i64 %k_bh_base\n\
             \x20 %gkf_p_{c} = getelementptr inbounds half, ptr addrspace(1) %K, i64 %gkf_i_{c}\n\
             \x20 %gkf_ld_{c} = load <8 x half>, ptr addrspace(1) %gkf_p_{c}, align 16\n\
             \x20 %gkf_v8_{c} = select i1 %dcol_ok, <8 x half> %gkf_ld_{c}, <8 x half> zeroinitializer\n"
        );
    }
    for r in 0..4u32 {
        let _ = write!(
            out,
            "  %gvf_lr_{r} = add i32 %vr_base, {r}\n\
             \x20 %gvf_gr_{r} = add i32 %kv0, %gvf_lr_{r}\n\
             \x20 %gvf_gr64_{r} = zext i32 %gvf_gr_{r} to i64\n\
             \x20 %gvf_off_{r} = mul i64 %gvf_gr64_{r}, %vs1_64\n\
             \x20 %gvf_rb_{r} = add i64 %v_bh_base, %gvf_off_{r}\n\
             \x20 %gvf_i0_{r} = add i64 %gvf_rb_{r}, %dcol8_64\n\
             \x20 %gvf_i_{r} = select i1 %dcol_ok, i64 %gvf_i0_{r}, i64 %v_bh_base\n\
             \x20 %gvf_p_{r} = getelementptr inbounds half, ptr addrspace(1) %V, i64 %gvf_i_{r}\n\
             \x20 %gvf_ld_{r} = load <8 x half>, ptr addrspace(1) %gvf_p_{r}, align 16\n\
             \x20 %gvf_v8_{r} = select i1 %dcol_ok, <8 x half> %gvf_ld_{r}, <8 x half> zeroinitializer\n"
        );
    }
    out.push_str("  br label %kv_ld_mrg\n\nkv_slow_ld:\n");
    for c in 0..4u32 {
        let roff = c * 16;
        let t = format!("gks_c{c}");
        let _ = write!(
            out,
            "  %{t}_lr = add i32 %r_chunk, {roff}\n\
             \x20 %{t}_gr = add i32 %kv0, %{t}_lr\n\
             \x20 %{t}_rok = icmp ult i32 %{t}_gr, %seq_kv\n\
             \x20 %{t}_gr64 = zext i32 %{t}_gr to i64\n\
             \x20 %{t}_koff = mul i64 %{t}_gr64, %ks1_64\n\
             \x20 %{t}_krbase = add i64 %k_bh_base, %{t}_koff\n\
             \x20 %{t}_need_scl = and i1 %{t}_rok, %dcol_ok\n"
        );
        for e in 0..8u32 {
            let _ = write!(
                out,
                "  %{t}_sd{e} = add i32 %dcol8, {e}\n\
                 \x20 %{t}_sd64_{e} = zext i32 %{t}_sd{e} to i64\n\
                 \x20 %{t}_si0_{e} = add i64 %{t}_krbase, %{t}_sd64_{e}\n\
                 \x20 %{t}_sdok_{e} = icmp ult i32 %{t}_sd{e}, %d\n\
                 \x20 %{t}_eok_{e} = and i1 %{t}_need_scl, %{t}_sdok_{e}\n\
                 \x20 %{t}_si_{e} = select i1 %{t}_eok_{e}, i64 %{t}_si0_{e}, i64 %k_bh_base\n\
                 \x20 %{t}_sp_{e} = getelementptr inbounds half, ptr addrspace(1) %K, i64 %{t}_si_{e}\n\
                 \x20 %{t}_sld_{e} = load half, ptr addrspace(1) %{t}_sp_{e}, align 2\n\
                 \x20 %{t}_sv_{e} = select i1 %{t}_eok_{e}, half %{t}_sld_{e}, half 0xH0000\n"
            );
        }
        emit_pack_8_elems(out, "half", &format!("{t}_pk"), |e| format!("%{t}_sv_{e}"), &format!("{t}_v8"));
    }
    for r in 0..4u32 {
        let t = format!("gvs_r{r}");
        let _ = write!(
            out,
            "  %{t}_lr = add i32 %vr_base, {r}\n\
             \x20 %{t}_gr = add i32 %kv0, %{t}_lr\n\
             \x20 %{t}_rok = icmp ult i32 %{t}_gr, %seq_kv\n\
             \x20 %{t}_gr64 = zext i32 %{t}_gr to i64\n\
             \x20 %{t}_voff = mul i64 %{t}_gr64, %vs1_64\n\
             \x20 %{t}_vrbase = add i64 %v_bh_base, %{t}_voff\n\
             \x20 %{t}_need_scl = and i1 %{t}_rok, %dcol_ok\n"
        );
        for e in 0..8u32 {
            let _ = write!(
                out,
                "  %{t}_sd{e} = add i32 %dcol8, {e}\n\
                 \x20 %{t}_sd64_{e} = zext i32 %{t}_sd{e} to i64\n\
                 \x20 %{t}_si0_{e} = add i64 %{t}_vrbase, %{t}_sd64_{e}\n\
                 \x20 %{t}_sdok_{e} = icmp ult i32 %{t}_sd{e}, %d\n\
                 \x20 %{t}_eok_{e} = and i1 %{t}_need_scl, %{t}_sdok_{e}\n\
                 \x20 %{t}_si_{e} = select i1 %{t}_eok_{e}, i64 %{t}_si0_{e}, i64 %v_bh_base\n\
                 \x20 %{t}_sp_{e} = getelementptr inbounds half, ptr addrspace(1) %V, i64 %{t}_si_{e}\n\
                 \x20 %{t}_sld_{e} = load half, ptr addrspace(1) %{t}_sp_{e}, align 2\n\
                 \x20 %{t}_sv_{e} = select i1 %{t}_eok_{e}, half %{t}_sld_{e}, half 0xH0000\n"
            );
        }
        emit_pack_8_elems(out, "half", &format!("{t}_pk"), |e| format!("%{t}_sv_{e}"), &format!("{t}_v8"));
    }
    out.push_str("  br label %kv_ld_mrg\n\nkv_ld_mrg:\n");
    for c in 0..4u32 {
        let _ = writeln!(
            out,
            "  %gk_v8_{c} = phi <8 x half> [ %gkf_v8_{c}, %kv_fast_ld ], [ %gks_c{c}_v8, %kv_slow_ld ]"
        );
    }
    for r in 0..4u32 {
        let _ = writeln!(
            out,
            "  %gv_v8_{r} = phi <8 x half> [ %gvf_v8_{r}, %kv_fast_ld ], [ %gvs_r{r}_v8, %kv_slow_ld ]"
        );
    }
    emit_m8_k_store_lds(out, name, "gk", "gks", "half");
    emit_m8_v_transpose_store_lds(out, name, "gv", "gvs", "half", "%r_chunk");
    out.push_str(barrier);

    // Step A: S^T = K @ (scale * Q)^T via `emit_m8_kq_block` (`64 x 64` scores across 4 Wave64s).
    emit_m8_kq_block(out, name, &cfg, op_vec_ty, mfma_intr);

    // Step B: Vectorized mask load + online softmax (`16` scores/lane across `kc = 0..3`).
    out.push_str(
        "  %gm_fc0 = and i1 %wg_q_full, %kv_full_64\n\
         \x20 %gm_fc1 = and i1 %gm_fc0, %m_vec_cfg\n\
         \x20 %gm_fast = and i1 %has_mask, %gm_fc1\n\
         \x20 br i1 %has_mask, label %gm_mask_disp, label %gm_none\n\n\
         gm_none:\n  br label %gm_mrg\n\n\
         gm_mask_disp:\n\
         \x20 br i1 %gm_fast, label %gm_vec, label %gm_scl\n\n\
         gm_vec:\n",
    );
    for kc in 0..4u32 {
        let kcr = kc * 16;
        let _ = write!(
            out,
            "  %gmv_k0_{kc} = add i32 %kv0, {kcr}\n\
             \x20 %gmv_kc_{kc} = add i32 %gmv_k0_{kc}, %lk\n\
             \x20 %gmv_kc64_{kc} = zext i32 %gmv_kc_{kc} to i64\n\
             \x20 %gmv_mi_{kc} = add i64 %m_row_base, %gmv_kc64_{kc}\n\
             \x20 %gmv_mp_{kc} = getelementptr inbounds half, ptr addrspace(1) %mask, i64 %gmv_mi_{kc}\n\
             \x20 %gmv_mh4_{kc} = load <4 x half>, ptr addrspace(1) %gmv_mp_{kc}, align 8\n\
             \x20 %gmv_mf4_{kc} = fpext <4 x half> %gmv_mh4_{kc} to <4 x float>\n"
        );
    }
    out.push_str("  br label %gm_mrg\n\ngm_scl:\n");
    for kc in 0..4u32 {
        let kcr = kc * 16;
        for e in 0..4u32 {
            let t = format!("gms_{kc}_{e}");
            let koff = kcr + e;
            let _ = write!(
                out,
                "  %{t}_k0 = add i32 %kv0, {koff}\n\
                 \x20 %{t}_kp = add i32 %{t}_k0, %lk\n\
                 \x20 %{t}_ki = icmp ult i32 %{t}_kp, %seq_kv\n\
                 \x20 %{t}_vb = and i1 %q_valid, %{t}_ki\n\
                 \x20 %{t}_kp64 = zext i32 %{t}_kp to i64\n\
                 \x20 %{t}_mi0 = add i64 %m_row_base, %{t}_kp64\n\
                 \x20 %{t}_mi = select i1 %{t}_vb, i64 %{t}_mi0, i64 %m_bh_base\n\
                 \x20 %{t}_mp = getelementptr inbounds half, ptr addrspace(1) %mask, i64 %{t}_mi\n\
                 \x20 %{t}_mh = load half, ptr addrspace(1) %{t}_mp, align 2\n\
                 \x20 %{t}_mf_ld = fpext half %{t}_mh to float\n\
                 \x20 %{t}_mf = select i1 %{t}_vb, float %{t}_mf_ld, float 0.0\n"
            );
            if e == 0 {
                let _ = writeln!(out, "  %gms_v_{kc}_0 = insertelement <4 x float> poison, float %{t}_mf, i32 0");
            } else {
                let prev = e - 1;
                let dst = if e == 3 {
                    format!("%gms_mf4_{kc}")
                } else {
                    format!("%gms_v_{kc}_{e}")
                };
                let _ = writeln!(
                    out,
                    "  {dst} = insertelement <4 x float> %gms_v_{kc}_{prev}, float %{t}_mf, i32 {e}"
                );
            }
        }
    }
    out.push_str("  br label %gm_mrg\n\ngm_mrg:\n");
    for kc in 0..4u32 {
        let _ = writeln!(
            out,
            "  %mfv_{kc} = phi <4 x float> [ zeroinitializer, %gm_none ], [ %gmv_mf4_{kc}, %gm_vec ], [ %gms_mf4_{kc}, %gm_scl ]"
        );
    }

    let mut kc_max = Vec::with_capacity(4);
    for kc in 0..4u32 {
        let kcr = kc * 16;
        let _ = writeln!(out, "  %smv_{kc} = fadd fast <4 x float> %st_fin_0_{kc}, %mfv_{kc}");
        for e in 0..4u32 {
            let koff = kcr + e;
            let _ = write!(
                out,
                "  %skv0_{kc}_{e} = add i32 %kv0, {koff}\n\
                 \x20 %skvp_{kc}_{e} = add i32 %skv0_{kc}_{e}, %lk\n\
                 \x20 %skvi_{kc}_{e} = icmp ult i32 %skvp_{kc}_{e}, %seq_kv\n\
                 \x20 %svb_{kc}_{e} = and i1 %q_valid, %skvi_{kc}_{e}\n\
                 \x20 %smf_{kc}_{e} = extractelement <4 x float> %mfv_{kc}, i32 {e}\n\
                 \x20 %smneg_{kc}_{e} = fcmp olt float %smf_{kc}_{e}, -1.0e4\n\
                 \x20 %small_{kc}_{e} = xor i1 %smneg_{kc}_{e}, true\n\
                 \x20 %sval_{kc}_{e} = select i1 %has_mask, i1 %small_{kc}_{e}, i1 true\n\
                 \x20 %svok_{kc}_{e} = and i1 %svb_{kc}_{e}, %sval_{kc}_{e}\n\
                 \x20 %ssm_{kc}_{e} = extractelement <4 x float> %smv_{kc}, i32 {e}\n\
                 \x20 %s_{kc}_{e} = select i1 %svok_{kc}_{e}, float %ssm_{kc}_{e}, float 0xC620000000000000\n"
            );
        }
        let _ = write!(
            out,
            "  %sm01_{kc} = call fast float @llvm.maxnum.f32(float %s_{kc}_0, float %s_{kc}_1)\n\
             \x20 %sm23_{kc} = call fast float @llvm.maxnum.f32(float %s_{kc}_2, float %s_{kc}_3)\n\
             \x20 %smk_{kc} = call fast float @llvm.maxnum.f32(float %sm01_{kc}, float %sm23_{kc})\n"
        );
        kc_max.push(format!("%smk_{kc}"));
    }
    let _ = write!(
        out,
        "  %smx01 = call fast float @llvm.maxnum.f32(float {}, float {})\n\
         \x20 %smx23 = call fast float @llvm.maxnum.f32(float {}, float {})\n\
         \x20 %smloc = call fast float @llvm.maxnum.f32(float %smx01, float %smx23)\n\
         \x20 %smloc_i = bitcast float %smloc to i32\n\
         \x20 %smp16_i = call i32 @llvm.amdgcn.ds.bpermute(i32 %lg_a16, i32 %smloc_i)\n\
         \x20 %smp16 = bitcast i32 %smp16_i to float\n\
         \x20 %smh1 = call fast float @llvm.maxnum.f32(float %smloc, float %smp16)\n\
         \x20 %smh1_i = bitcast float %smh1 to i32\n\
         \x20 %smp32_i = call i32 @llvm.amdgcn.ds.bpermute(i32 %lg_a32, i32 %smh1_i)\n\
         \x20 %smp32 = bitcast i32 %smp32_i to float\n\
         \x20 %smtile = call fast float @llvm.maxnum.f32(float %smh1, float %smp32)\n\
         \x20 %m_new_0 = call fast float @llvm.maxnum.f32(float %m_cur_0, float %smtile)\n\
         \x20 %mdiff = fsub fast float %m_cur_0, %m_new_0\n\
         \x20 %mdiff2 = fmul fast float %mdiff, 0x3FF7154760000000\n\
         \x20 %alpha_row = call fast float @llvm.exp2.f32(float %mdiff2)\n",
        kc_max[0], kc_max[1], kc_max[2], kc_max[3]
    );
    let mut kc_sum = Vec::with_capacity(4);
    for kc in 0..4u32 {
        for e in 0..4u32 {
            let _ = write!(
                out,
                "  %ssd_{kc}_{e} = fsub fast float %s_{kc}_{e}, %m_new_0\n\
                 \x20 %ssd2_{kc}_{e} = fmul fast float %ssd_{kc}_{e}, 0x3FF7154760000000\n\
                 \x20 %spe_{kc}_{e} = call fast float @llvm.exp2.f32(float %ssd2_{kc}_{e})\n\
                 \x20 %sp_{kc}_{e} = select i1 %svok_{kc}_{e}, float %spe_{kc}_{e}, float 0.0\n"
            );
        }
        let _ = write!(
            out,
            "  %spk0_{kc} = call <2 x half> @llvm.amdgcn.cvt.pkrtz(float %sp_{kc}_0, float %sp_{kc}_1)\n\
             \x20 %spk1_{kc} = call <2 x half> @llvm.amdgcn.cvt.pkrtz(float %sp_{kc}_2, float %sp_{kc}_3)\n\
             \x20 %pfrag_0_{kc} = shufflevector <2 x half> %spk0_{kc}, <2 x half> %spk1_{kc}, <4 x i32> <i32 0, i32 1, i32 2, i32 3>\n\
             \x20 %sl01_{kc} = fadd fast float %sp_{kc}_0, %sp_{kc}_1\n\
             \x20 %sl23_{kc} = fadd fast float %sp_{kc}_2, %sp_{kc}_3\n\
             \x20 %slk_{kc} = fadd fast float %sl01_{kc}, %sl23_{kc}\n"
        );
        kc_sum.push(format!("%slk_{kc}"));
    }
    let _ = write!(
        out,
        "  %slx01 = fadd fast float {}, {}\n\
         \x20 %slx23 = fadd fast float {}, {}\n\
         \x20 %slloc = fadd fast float %slx01, %slx23\n\
         \x20 %sll_i = bitcast float %slloc to i32\n\
         \x20 %slp16_i = call i32 @llvm.amdgcn.ds.bpermute(i32 %lg_a16, i32 %sll_i)\n\
         \x20 %slp16 = bitcast i32 %slp16_i to float\n\
         \x20 %slh1 = fadd fast float %slloc, %slp16\n\
         \x20 %slh1_i = bitcast float %slh1 to i32\n\
         \x20 %slp32_i = call i32 @llvm.amdgcn.ds.bpermute(i32 %lg_a32, i32 %slh1_i)\n\
         \x20 %slp32 = bitcast i32 %slp32_i to float\n\
         \x20 %sltile = fadd fast float %slh1, %slp32\n\
         \x20 %l_new_0 = call fast float @llvm.fma.f32(float %l_cur_0, float %alpha_row, float %sltile)\n\
         \x20 %sar_i = bitcast float %alpha_row to i32\n",
        kc_sum[0], kc_sum[1], kc_sum[2], kc_sum[3]
    );
    for e in 0..4u32 {
        let _ = write!(
            out,
            "  %sav_i_{e} = call i32 @llvm.amdgcn.ds.bpermute(i32 %al_a{e}, i32 %sar_i)\n\
             \x20 %sav_f_{e} = bitcast i32 %sav_i_{e} to float\n"
        );
        if e == 0 {
            out.push_str("  %sav_v_0 = insertelement <4 x float> poison, float %sav_f_0, i32 0\n");
        } else {
            let prev = e - 1;
            let dst = if e == 3 {
                "%avec_0".to_owned()
            } else {
                format!("%sav_v_{e}")
            };
            let _ = writeln!(
                out,
                "  {dst} = insertelement <4 x float> %sav_v_{prev}, float %sav_f_{e}, i32 {e}"
            );
        }
    }

    // Step C: O += P @ V via `emit_m8_pv_block`, finishing inside `kv_end:`.
    let (pv_lo_exit, pv_hi_exit) = emit_m8_pv_block(out, name, &cfg, op_vec_ty, mfma_intr, false, false);
    for dt in 4..8u32 {
        let _ = writeln!(
            out,
            "  %on_0_{dt} = phi <4 x float> [ zeroinitializer, %{pv_lo_exit} ], [ %on_hi_0_{dt}, %{pv_hi_exit} ]"
        );
    }
    out.push_str(barrier);
    out.push_str(
        "  br label %kv_loop_end\n\n\
         kv_loop_end:\n\
         \x20 %m_end = phi float [ %m_new_0, %kv_end ], [ %m_cur_0, %kv_skip ]\n\
         \x20 %l_end = phi float [ %l_new_0, %kv_end ], [ %l_cur_0, %kv_skip ]\n",
    );
    for dt in 0..8u32 {
        let _ = writeln!(
            out,
            "  %on_end_{dt} = phi <4 x float> [ %on_0_{dt}, %kv_end ], [ %oa_0_{dt}, %kv_skip ]"
        );
    }
    out.push_str("  %kv0n = add i32 %kv0, 64\n  br label %kv_loop\n\nepi:\n");
    let _ = write!(
        out,
        "  %has_sinks = icmp ne ptr addrspace(1) %sinks, null\n\
         \x20 br i1 %has_sinks, label %epi_sink, label %epi_nosink\n\n\
         epi_sink:\n\
         \x20 %sk_p = getelementptr inbounds float, ptr addrspace(1) %sinks, i64 %hq64\n\
         \x20 %sk_v = load float, ptr addrspace(1) %sk_p, align 4\n\
         \x20 %m_sk = call float @llvm.maxnum.f32(float %m_cur_0, float %sk_v)\n\
         \x20 %md_s = fsub float %m_cur_0, %m_sk\n\
         \x20 %md2_s = fmul float %md_s, 0x3FF7154760000000\n\
         \x20 %al_s_raw = call float @llvm.exp2.f32(float %md2_s)\n\
         \x20 %lc_pos = fcmp ogt float %l_cur_0, 0.0\n\
         \x20 %al_s = select i1 %lc_pos, float %al_s_raw, float 0.0\n\
         \x20 %sd_s = fsub float %sk_v, %m_sk\n\
         \x20 %sd2_s = fmul float %sd_s, 0x3FF7154760000000\n\
         \x20 %p_sk = call float @llvm.exp2.f32(float %sd2_s)\n\
         \x20 %l_sk = call float @llvm.fma.f32(float %l_cur_0, float %al_s, float %p_sk)\n\
         \x20 %inv_sk = fdiv float 1.0, %l_sk\n\
         \x20 %inv_row_sk = fmul float %al_s, %inv_sk\n\
         \x20 br label %epi_norm\n\n\
         epi_nosink:\n\
         \x20 %l_pos = fcmp ogt float %l_cur_0, 0.0\n\
         \x20 %inv_r = fdiv float 1.0, %l_cur_0\n\
         \x20 %inv_row_ns = select i1 %l_pos, float %inv_r, float 0.0\n\
         \x20 br label %epi_norm\n\n\
         epi_norm:\n\
         \x20 %inv_row = phi float [ %inv_row_sk, %epi_sink ], [ %inv_row_ns, %epi_nosink ]\n\
         \x20 %inv_i = bitcast float %inv_row to i32\n\
         \x20 %iv_i0 = call i32 @llvm.amdgcn.ds.bpermute(i32 %al_a0, i32 %inv_i)\n\
         \x20 %iv_i1 = call i32 @llvm.amdgcn.ds.bpermute(i32 %al_a1, i32 %inv_i)\n\
         \x20 %iv_i2 = call i32 @llvm.amdgcn.ds.bpermute(i32 %al_a2, i32 %inv_i)\n\
         \x20 %iv_i3 = call i32 @llvm.amdgcn.ds.bpermute(i32 %al_a3, i32 %inv_i)\n\
         \x20 %iv_f0 = bitcast i32 %iv_i0 to float\n\
         \x20 %iv_f1 = bitcast i32 %iv_i1 to float\n\
         \x20 %iv_f2 = bitcast i32 %iv_i2 to float\n\
         \x20 %iv_f3 = bitcast i32 %iv_i3 to float\n\
         \x20 %iv_v0 = insertelement <4 x float> poison, float %iv_f0, i32 0\n\
         \x20 %iv_v1 = insertelement <4 x float> %iv_v0, float %iv_f1, i32 1\n\
         \x20 %iv_v2 = insertelement <4 x float> %iv_v1, float %iv_f2, i32 2\n\
         \x20 %ivec = insertelement <4 x float> %iv_v2, float %iv_f3, i32 3\n"
    );
    for dt in 0..8u32 {
        let _ = writeln!(out, "  %ofn{dt} = fmul fast <4 x float> %oa_0_{dt}, %ivec");
    }
    // ggml permuted layout [D, nh_q, seq_q, batch]: O[((bz*seq_q + r)*nh_q + hq)*d + c]
    out.push_str(
        "  %l16_64 = zext i32 %l16 to i64\n\
         \x20 %qwb_lk = add i32 %q_wave_base, %lk\n\
         \x20 br i1 %o_fast_ok, label %epi_fast, label %epi_slow\n\n\
         epi_fast:\n",
    );
    for e in 0..4u32 {
        let _ = write!(
            out,
            "  %ef_r_{e} = add i32 %qwb_lk, {e}\n\
             \x20 %ef_r64_{e} = zext i32 %ef_r_{e} to i64\n\
             \x20 %ef_sq_{e} = add i64 %o_b0, %ef_r64_{e}\n\
             \x20 %ef_qh0_{e} = mul i64 %ef_sq_{e}, %nhq64\n\
             \x20 %ef_qh1_{e} = add i64 %ef_qh0_{e}, %hq64\n\
             \x20 %ef_d0_{e} = mul i64 %ef_qh1_{e}, %d64\n\
             \x20 %ef_rc_{e} = add i64 %ef_d0_{e}, %l16_64\n"
        );
    }
    for dt in 0..4u32 {
        let d_sub = (dt * 16) as u64;
        for e in 0..4u32 {
            let _ = write!(
                out,
                "  %ef_vf_{dt}_{e} = extractelement <4 x float> %ofn{dt}, i32 {e}\n\
                 \x20 %ef_i_{dt}_{e} = add i64 %ef_rc_{e}, {d_sub}\n\
                 \x20 %ef_p_{dt}_{e} = getelementptr inbounds float, ptr addrspace(1) %O, i64 %ef_i_{dt}_{e}\n\
                 \x20 store float %ef_vf_{dt}_{e}, ptr addrspace(1) %ef_p_{dt}_{e}, align 4\n"
            );
        }
    }
    out.push_str("  br i1 %d_gt64, label %epi_fast_hi, label %exit\n\nepi_fast_hi:\n");
    for dt in 4..8u32 {
        let d_sub = (dt * 16) as u64;
        for e in 0..4u32 {
            let _ = write!(
                out,
                "  %ef_vf_{dt}_{e} = extractelement <4 x float> %ofn{dt}, i32 {e}\n\
                 \x20 %ef_i_{dt}_{e} = add i64 %ef_rc_{e}, {d_sub}\n\
                 \x20 %ef_p_{dt}_{e} = getelementptr inbounds float, ptr addrspace(1) %O, i64 %ef_i_{dt}_{e}\n\
                 \x20 store float %ef_vf_{dt}_{e}, ptr addrspace(1) %ef_p_{dt}_{e}, align 4\n"
            );
        }
    }
    out.push_str("  br label %exit\n\nepi_slow:\n");
    let mut prev_lbl = String::new();
    let mut first = true;
    for dt in 0..8u32 {
        let d_sub = dt * 16;
        for e in 0..4u32 {
            let t = format!("go{dt}_{e}");
            if !first {
                let _ = writeln!(out, "{prev_lbl}:");
            }
            first = false;
            let nxt = format!("gonx{dt}_{e}");
            let _ = write!(
                out,
                "  %{t}_r = add i32 %qwb_lk, {e}\n\
                 \x20 %{t}_c = add i32 %l16, {d_sub}\n\
                 \x20 %{t}_rok = icmp ult i32 %{t}_r, %seq_q\n\
                 \x20 %{t}_cok = icmp ult i32 %{t}_c, %d\n\
                 \x20 %{t}_ok = and i1 %{t}_rok, %{t}_cok\n\
                 \x20 br i1 %{t}_ok, label %gost{t}, label %{nxt}\n\
                 gost{t}:\n  %{t}_vf = extractelement <4 x float> %ofn{dt}, i32 {e}\n\
                 \x20 %{t}_r64 = zext i32 %{t}_r to i64\n\
                 \x20 %{t}_c64 = zext i32 %{t}_c to i64\n\
                 \x20 %{t}_sq0 = add i64 %o_b0, %{t}_r64\n\
                 \x20 %{t}_qh0 = mul i64 %{t}_sq0, %nhq64\n\
                 \x20 %{t}_qh1 = add i64 %{t}_qh0, %hq64\n\
                 \x20 %{t}_d0 = mul i64 %{t}_qh1, %d64\n\
                 \x20 %{t}_i = add i64 %{t}_d0, %{t}_c64\n\
                 \x20 %{t}_p = getelementptr inbounds float, ptr addrspace(1) %O, i64 %{t}_i\n\
                 \x20 store float %{t}_vf, ptr addrspace(1) %{t}_p, align 4\n\
                 \x20 br label %{nxt}\n"
            );
            prev_lbl = nxt;
        }
    }
    let _ = writeln!(out, "{prev_lbl}:\n  br label %exit\nexit:\n  ret void\n}}\n");
}


fn emit_ggml_fattn_mfma_d256_kernel(out: &mut String) {
    let name = GGML_FATTN_MFMA_F16_D256;
    let barrier = "  fence syncscope(\"workgroup\") release\n  call void @llvm.amdgcn.s.barrier()\n  \
                   fence syncscope(\"workgroup\") acquire\n";
    let _ = writeln!(
        out,
        "@{name}.lds_k = internal addrspace(3) global [8448 x half] undef, align 16\n\
         @{name}.lds_vt = internal addrspace(3) global [9216 x half] undef, align 16\n\
         @{name}.lds_s = internal addrspace(3) global [2048 x float] undef, align 16\n\n\
         define amdgpu_kernel void @{name}(ptr addrspace(1) noalias readonly %Q, ptr addrspace(1) noalias readonly %K, \
         ptr addrspace(1) noalias readonly %V, ptr addrspace(1) noalias readonly %mask, ptr addrspace(1) noalias writeonly %O, \
         i64 %k_s3, i64 %v_s3, i64 %m_s2, i64 %m_s3, i32 %nh_q, i32 %nh_kv, i32 %seq_q, \
         i32 %seq_kv, i32 %d, float %scale, i32 %q_s1, i32 %q_s2, i32 %q_s3, \
         i32 %k_s1, i32 %k_s2, i32 %v_s1, i32 %v_s2, i32 %m_ne2, i32 %m_ne3, i32 %m_s1, \
         ptr addrspace(1) noalias readonly %sinks) #6 {{"
    );
    out.push_str(
        "entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %bx = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %hq = call i32 @llvm.amdgcn.workgroup.id.y()\n\
         \x20 %bz = call i32 @llvm.amdgcn.workgroup.id.z()\n\
         \x20 %sq_zero = icmp eq i32 %seq_q, 0\n\
         \x20 br i1 %sq_zero, label %exit, label %init\n\ninit:\n\
         \x20 %wave = lshr i32 %tid, 6\n\
         \x20 %lane = and i32 %tid, 63\n\
         \x20 %l16 = and i32 %lane, 15\n\
         \x20 %lg = lshr i32 %lane, 4\n\
         \x20 %lk = shl i32 %lg, 2\n\
         \x20 %wave_q = and i32 %wave, 1\n\
         \x20 %wave_d = lshr i32 %wave, 1\n\
         \x20 %d_half_off = shl i32 %wave_d, 7\n\
         \x20 %qb_blk = shl i32 %bx, 5\n\
         \x20 %wq16 = shl i32 %wave_q, 4\n\
         \x20 %q_wave_base = add i32 %qb_blk, %wq16\n\
         \x20 %q_pos = add i32 %q_wave_base, %l16\n\
         \x20 %q_pos64 = zext i32 %q_pos to i64\n\
         \x20 %q_valid = icmp ult i32 %q_pos, %seq_q\n\
         \x20 %q_blk_end = add i32 %qb_blk, 32\n\
         \x20 %wg_q_full = icmp ule i32 %q_blk_end, %seq_q\n\
         \x20 %d_eq256 = icmp eq i32 %d, 256\n\
         \x20 %o_fast_ok = and i1 %wg_q_full, %d_eq256\n\
         \x20 %gqa_grp = udiv i32 %nh_q, %nh_kv\n\
         \x20 %hkv = udiv i32 %hq, %gqa_grp\n\
         \x20 %bz64 = zext i32 %bz to i64\n\
         \x20 %nhq64 = zext i32 %nh_q to i64\n\
         \x20 %hq64 = zext i32 %hq to i64\n\
         \x20 %hkv64 = zext i32 %hkv to i64\n\
         \x20 %sq64 = zext i32 %seq_q to i64\n\
         \x20 %d64 = zext i32 %d to i64\n\
         \x20 %qs1_64 = sext i32 %q_s1 to i64\n\
         \x20 %qs2_64 = sext i32 %q_s2 to i64\n\
         \x20 %qs3_64 = sext i32 %q_s3 to i64\n\
         \x20 %q_b0 = mul i64 %bz64, %qs3_64\n\
         \x20 %q_h0 = mul i64 %hq64, %qs2_64\n\
         \x20 %q_bh_base = add i64 %q_b0, %q_h0\n\
         \x20 %q_ro = mul i64 %q_pos64, %qs1_64\n\
         \x20 %q_row_base = add i64 %q_bh_base, %q_ro\n\
         \x20 %ks1_64 = sext i32 %k_s1 to i64\n\
         \x20 %ks2_64 = sext i32 %k_s2 to i64\n\
         \x20 %k_b0 = mul i64 %bz64, %k_s3\n\
         \x20 %k_h0 = mul i64 %hkv64, %ks2_64\n\
         \x20 %k_bh_base = add i64 %k_b0, %k_h0\n\
         \x20 %vs1_64 = sext i32 %v_s1 to i64\n\
         \x20 %vs2_64 = sext i32 %v_s2 to i64\n\
         \x20 %v_b0 = mul i64 %bz64, %v_s3\n\
         \x20 %v_h0 = mul i64 %hkv64, %vs2_64\n\
         \x20 %v_bh_base = add i64 %v_b0, %v_h0\n\
         \x20 %has_mask = icmp ne ptr addrspace(1) %mask, null\n\
         \x20 %mn2_z = icmp eq i32 %m_ne2, 0\n\
         \x20 %mn2_safe = select i1 %mn2_z, i32 1, i32 %m_ne2\n\
         \x20 %mn3_z = icmp eq i32 %m_ne3, 0\n\
         \x20 %mn3_safe = select i1 %mn3_z, i32 1, i32 %m_ne3\n\
         \x20 %mh_idx = urem i32 %hq, %mn2_safe\n\
         \x20 %mb_idx = urem i32 %bz, %mn3_safe\n\
         \x20 %mh64 = zext i32 %mh_idx to i64\n\
         \x20 %mb64 = zext i32 %mb_idx to i64\n\
         \x20 %m_b0 = mul i64 %mb64, %m_s3\n\
         \x20 %m_h0 = mul i64 %mh64, %m_s2\n\
         \x20 %m_bh_base = add i64 %m_b0, %m_h0\n\
         \x20 %ms1_64 = sext i32 %m_s1 to i64\n\
         \x20 %m_qoff = mul i64 %q_pos64, %ms1_64\n\
         \x20 %m_row_base = add i64 %m_bh_base, %m_qoff\n\
         \x20 %q_max_raw = add i32 %qb_blk, 31\n\
         \x20 %seq_q_m1 = sub i32 %seq_q, 1\n\
         \x20 %q_max = call i32 @llvm.umin.i32(i32 %q_max_raw, i32 %seq_q_m1)\n\
         \x20 %q_max64 = zext i32 %q_max to i64\n\
         \x20 %m_qmax_off = mul i64 %q_max64, %ms1_64\n\
         \x20 %m_qmax_row = add i64 %m_bh_base, %m_qmax_off\n\
         \x20 %o_b0 = mul i64 %bz64, %sq64\n\
         \x20 %q_pi = ptrtoint ptr addrspace(1) %Q to i64\n\
         \x20 %q_pm = and i64 %q_pi, 15\n\
         \x20 %q_pok = icmp eq i64 %q_pm, 0\n\
         \x20 %qs_or0 = or i32 %q_s1, %q_s2\n\
         \x20 %qs_or1 = or i32 %qs_or0, %q_s3\n\
         \x20 %qs_or2 = or i32 %qs_or1, %d\n\
         \x20 %qs_m4 = and i32 %qs_or2, 3\n\
         \x20 %qs_ok = icmp eq i32 %qs_m4, 0\n\
         \x20 %q_vc0 = and i1 %q_pok, %qs_ok\n\
         \x20 %d_ge4 = icmp uge i32 %d, 4\n\
         \x20 %q_vec_cfg = and i1 %q_vc0, %d_ge4\n\
         \x20 %lk_d = add i32 %lk, %d_half_off\n\
         \x20 br i1 %q_vec_cfg, label %gq_vec, label %gq_scl\n\n\
         gq_vec:\n\
         \x20 %gqv_sc0 = insertelement <4 x float> poison, float %scale, i32 0\n\
         \x20 %gqv_sc = shufflevector <4 x float> %gqv_sc0, <4 x float> poison, <4 x i32> zeroinitializer\n",
    );
    for dt in 0..8u32 {
        let d_sub = dt * 16;
        let _ = write!(
            out,
            "  %gqv_{dt}_d0 = add i32 %lk_d, {d_sub}\n\
             \x20 %gqv_{dt}_dok = icmp ult i32 %gqv_{dt}_d0, %d\n\
             \x20 %gqv_{dt}_ok = and i1 %q_valid, %gqv_{dt}_dok\n\
             \x20 %gqv_{dt}_d64 = zext i32 %gqv_{dt}_d0 to i64\n\
             \x20 %gqv_{dt}_i0 = add i64 %q_row_base, %gqv_{dt}_d64\n\
             \x20 %gqv_{dt}_i = select i1 %gqv_{dt}_ok, i64 %gqv_{dt}_i0, i64 %q_bh_base\n\
             \x20 %gqv_{dt}_p = getelementptr inbounds float, ptr addrspace(1) %Q, i64 %gqv_{dt}_i\n\
             \x20 %gqv_{dt}_ld = load <4 x float>, ptr addrspace(1) %gqv_{dt}_p, align 16\n\
             \x20 %gqv_{dt}_sm = fmul fast <4 x float> %gqv_{dt}_ld, %gqv_sc\n\
             \x20 %gqv_{dt}_h = fptrunc <4 x float> %gqv_{dt}_sm to <4 x half>\n\
             \x20 %gqv_{dt}_v = select i1 %gqv_{dt}_ok, <4 x half> %gqv_{dt}_h, <4 x half> zeroinitializer\n"
        );
    }
    out.push_str("  br label %gq_mrg\n\ngq_scl:\n");
    for dt in 0..8u32 {
        let d_sub = dt * 16;
        for e in 0..4u32 {
            let tag = format!("gql{dt}_{e}");
            let _ = write!(
                out,
                "  %{tag}_d0 = add i32 %lk_d, {}\n\
                 \x20 %{tag}_dok = icmp ult i32 %{tag}_d0, %d\n\
                 \x20 %{tag}_ok = and i1 %q_valid, %{tag}_dok\n\
                 \x20 %{tag}_d64 = zext i32 %{tag}_d0 to i64\n\
                 \x20 %{tag}_i0 = add i64 %q_row_base, %{tag}_d64\n\
                 \x20 %{tag}_i = select i1 %{tag}_ok, i64 %{tag}_i0, i64 %q_bh_base\n\
                 \x20 %{tag}_p = getelementptr inbounds float, ptr addrspace(1) %Q, i64 %{tag}_i\n\
                 \x20 %{tag}_ld = load float, ptr addrspace(1) %{tag}_p, align 4\n\
                 \x20 %{tag}_sc = fmul float %{tag}_ld, %scale\n\
                 \x20 %{tag}_h = fptrunc float %{tag}_sc to half\n\
                 \x20 %{tag}_v = select i1 %{tag}_ok, half %{tag}_h, half 0xH0000\n",
                d_sub + e
            );
            if e == 0 {
                let _ = writeln!(out, "  %gqfv{dt}_0 = insertelement <4 x half> poison, half %{tag}_v, i32 0");
            } else {
                let prev = e - 1;
                let dst = if e == 3 {
                    format!("%gqs_{dt}_v")
                } else {
                    format!("%gqfv{dt}_{e}")
                };
                let _ = writeln!(
                    out,
                    "  {dst} = insertelement <4 x half> %gqfv{dt}_{prev}, half %{tag}_v, i32 {e}"
                );
            }
        }
    }
    out.push_str("  br label %gq_mrg\n\ngq_mrg:\n");
    for dt in 0..8u32 {
        let _ = writeln!(
            out,
            "  %qd_{dt} = phi <4 x half> [ %gqv_{dt}_v, %gq_vec ], [ %gqs_{dt}_v, %gq_scl ]"
        );
    }
    out.push_str(
        "  %kv_st_r0 = lshr i32 %tid, 5\n\
         \x20 %kv_st_c = and i32 %tid, 31\n\
         \x20 %dcol8 = shl i32 %kv_st_c, 3\n\
         \x20 %dcol8_64 = zext i32 %dcol8 to i64\n\
         \x20 %dcol_ok = icmp ult i32 %dcol8, %d\n\
         \x20 %k_pi = ptrtoint ptr addrspace(1) %K to i64\n\
         \x20 %v_pi = ptrtoint ptr addrspace(1) %V to i64\n\
         \x20 %kv_por = or i64 %k_pi, %v_pi\n\
         \x20 %kv_por1 = or i64 %kv_por, %k_s3\n\
         \x20 %kv_por2 = or i64 %kv_por1, %v_s3\n\
         \x20 %kv_pm = and i64 %kv_por2, 15\n\
         \x20 %kv_pok = icmp eq i64 %kv_pm, 0\n\
         \x20 %ks1_m = and i32 %k_s1, 7\n\
         \x20 %ks2_m = and i32 %k_s2, 7\n\
         \x20 %vs1_m = and i32 %v_s1, 7\n\
         \x20 %vs2_m = and i32 %v_s2, 7\n\
         \x20 %dm7 = and i32 %d, 7\n\
         \x20 %kv_sm0 = or i32 %ks1_m, %ks2_m\n\
         \x20 %kv_sm1 = or i32 %vs1_m, %vs2_m\n\
         \x20 %kv_sm2 = or i32 %kv_sm0, %kv_sm1\n\
         \x20 %kv_sm3 = or i32 %kv_sm2, %dm7\n\
         \x20 %kv_sal = icmp eq i32 %kv_sm3, 0\n\
         \x20 %d_ge8 = icmp uge i32 %d, 8\n\
         \x20 %kv_p_sal = and i1 %kv_pok, %kv_sal\n\
         \x20 %kv_vec_cfg = and i1 %kv_p_sal, %d_ge8\n\
         \x20 %m_pi = ptrtoint ptr addrspace(1) %mask to i64\n\
         \x20 %m_ms_or = or i64 %m_s2, %m_s3\n\
         \x20 %m_p_or = or i64 %m_pi, %m_ms_or\n\
         \x20 %m_pm = and i64 %m_p_or, 3\n\
         \x20 %m_pi_m8 = and i64 %m_pi, 7\n\
         \x20 %m_pok = icmp eq i64 %m_pi_m8, 0\n\
         \x20 %ms1_m4 = and i32 %m_s1, 3\n\
         \x20 %m_sok = icmp eq i32 %ms1_m4, 0\n\
         \x20 %m_sok2 = icmp eq i64 %m_pm, 0\n\
         \x20 %m_vc0 = and i1 %m_pok, %m_sok\n\
         \x20 %m_vec_cfg = and i1 %m_vc0, %m_sok2\n\
         \x20 %lgx16 = xor i32 %lane, 16\n\
         \x20 %lg_a16 = shl i32 %lgx16, 2\n\
         \x20 %lgx32 = xor i32 %lane, 32\n\
         \x20 %lg_a32 = shl i32 %lgx32, 2\n\
         \x20 %al_a0 = shl i32 %lk, 2\n\
         \x20 %al_a1 = add i32 %al_a0, 4\n\
         \x20 %al_a2 = add i32 %al_a0, 8\n\
         \x20 %al_a3 = add i32 %al_a0, 12\n\
         \x20 %wq2 = shl i32 %wave_q, 1\n\
         \x20 %wd_o = xor i32 %wave_d, 1\n\
         \x20 %s_w_self = add i32 %wq2, %wave_d\n\
         \x20 %s_w_other = add i32 %wq2, %wd_o\n\
         \x20 %s_wbase_s = shl i32 %s_w_self, 9\n\
         \x20 %s_wbase_o = shl i32 %s_w_other, 9\n\
         \x20 %lane_x4 = shl i32 %lane, 2\n\
         \x20 br label %kv_loop\n\n\
         kv_loop:\n\
         \x20 %kv0 = phi i32 [ 0, %gq_mrg ], [ %kv0n, %kv_loop_end ]\n\
         \x20 %m_cur = phi float [ 0xC620000000000000, %gq_mrg ], [ %m_end, %kv_loop_end ]\n\
         \x20 %l_cur = phi float [ 0.0, %gq_mrg ], [ %l_end, %kv_loop_end ]\n",
    );
    for dt in 0..8u32 {
        let _ = writeln!(
            out,
            "  %oa_{dt} = phi <4 x float> [ zeroinitializer, %gq_mrg ], [ %on_end_{dt}, %kv_loop_end ]"
        );
    }
    out.push_str(
        "  %kv_done = icmp uge i32 %kv0, %seq_kv\n\
         \x20 br i1 %kv_done, label %epi, label %kv_skip_chk\n\n\
         kv_skip_chk:\n\
         \x20 %kv_past_q = icmp ugt i32 %kv0, %q_max\n\
         \x20 %kv_chk_m = and i1 %has_mask, %kv_past_q\n\
         \x20 br i1 %kv_chk_m, label %kv_mask_probe, label %kv_stage\n\n\
         kv_mask_probe:\n\
         \x20 %kv0_64 = zext i32 %kv0 to i64\n\
         \x20 %mp_i = add i64 %m_qmax_row, %kv0_64\n\
         \x20 %mp_p = getelementptr inbounds half, ptr addrspace(1) %mask, i64 %mp_i\n\
         \x20 %mp_h = load half, ptr addrspace(1) %mp_p, align 2\n\
         \x20 %mp_f = fpext half %mp_h to float\n\
         \x20 %mp_neg = fcmp olt float %mp_f, -1.0e4\n\
         \x20 br i1 %mp_neg, label %kv_skip, label %kv_stage\n\n\
         kv_skip:\n\
         \x20 br label %kv_loop_end\n\nkv_stage:\n\
         \x20 %kv_end_t = add i32 %kv0, 32\n\
         \x20 %kv_full_32 = icmp ule i32 %kv_end_t, %seq_kv\n\
         \x20 %kv_tile_fast = and i1 %kv_vec_cfg, %kv_full_32\n\
         \x20 br i1 %kv_tile_fast, label %kv_fast_ld, label %kv_slow_ld\n\n\
         kv_fast_ld:\n",
    );
    for c in 0..4u32 {
        let roff = c * 8;
        let _ = write!(
            out,
            "  %kf_r_{c} = add i32 %kv_st_r0, {roff}\n\
             \x20 %kf_gr_{c} = add i32 %kv0, %kf_r_{c}\n\
             \x20 %kf_gr64_{c} = zext i32 %kf_gr_{c} to i64\n\
             \x20 %kf_ko_{c} = mul i64 %kf_gr64_{c}, %ks1_64\n\
             \x20 %kf_krb_{c} = add i64 %k_bh_base, %kf_ko_{c}\n\
             \x20 %kf_ki0_{c} = add i64 %kf_krb_{c}, %dcol8_64\n\
             \x20 %kf_ki_{c} = select i1 %dcol_ok, i64 %kf_ki0_{c}, i64 %k_bh_base\n\
             \x20 %kf_kp_{c} = getelementptr inbounds half, ptr addrspace(1) %K, i64 %kf_ki_{c}\n\
             \x20 %kf_kld_{c} = load <8 x half>, ptr addrspace(1) %kf_kp_{c}, align 16\n\
             \x20 %kf_kv8_{c} = select i1 %dcol_ok, <8 x half> %kf_kld_{c}, <8 x half> zeroinitializer\n\
             \x20 %kf_vo_{c} = mul i64 %kf_gr64_{c}, %vs1_64\n\
             \x20 %kf_vrb_{c} = add i64 %v_bh_base, %kf_vo_{c}\n\
             \x20 %kf_vi0_{c} = add i64 %kf_vrb_{c}, %dcol8_64\n\
             \x20 %kf_vi_{c} = select i1 %dcol_ok, i64 %kf_vi0_{c}, i64 %v_bh_base\n\
             \x20 %kf_vp_{c} = getelementptr inbounds half, ptr addrspace(1) %V, i64 %kf_vi_{c}\n\
             \x20 %kf_vld_{c} = load <8 x half>, ptr addrspace(1) %kf_vp_{c}, align 16\n\
             \x20 %kf_vv8_{c} = select i1 %dcol_ok, <8 x half> %kf_vld_{c}, <8 x half> zeroinitializer\n"
        );
    }
    out.push_str("  br label %kv_ld_mrg\n\nkv_slow_ld:\n");
    for c in 0..4u32 {
        let roff = c * 8;
        let _ = write!(
            out,
            "  %ks_r_{c} = add i32 %kv_st_r0, {roff}\n\
             \x20 %ks_gr_{c} = add i32 %kv0, %ks_r_{c}\n\
             \x20 %ks_rok_{c} = icmp ult i32 %ks_gr_{c}, %seq_kv\n\
             \x20 %ks_gr64_{c} = zext i32 %ks_gr_{c} to i64\n\
             \x20 %ks_ko_{c} = mul i64 %ks_gr64_{c}, %ks1_64\n\
             \x20 %ks_krb_{c} = add i64 %k_bh_base, %ks_ko_{c}\n\
             \x20 %ks_vo_{c} = mul i64 %ks_gr64_{c}, %vs1_64\n\
             \x20 %ks_vrb_{c} = add i64 %v_bh_base, %ks_vo_{c}\n"
        );
        for e in 0..8u32 {
            let _ = write!(
                out,
                "  %ks_d_{c}_{e} = add i32 %dcol8, {e}\n\
                 \x20 %ks_dok_{c}_{e} = icmp ult i32 %ks_d_{c}_{e}, %d\n\
                 \x20 %ks_ok_{c}_{e} = and i1 %ks_rok_{c}, %ks_dok_{c}_{e}\n\
                 \x20 %ks_d64_{c}_{e} = zext i32 %ks_d_{c}_{e} to i64\n\
                 \x20 %ks_ki0_{c}_{e} = add i64 %ks_krb_{c}, %ks_d64_{c}_{e}\n\
                 \x20 %ks_ki_{c}_{e} = select i1 %ks_ok_{c}_{e}, i64 %ks_ki0_{c}_{e}, i64 %k_bh_base\n\
                 \x20 %ks_kp_{c}_{e} = getelementptr inbounds half, ptr addrspace(1) %K, i64 %ks_ki_{c}_{e}\n\
                 \x20 %ks_khl_{c}_{e} = load half, ptr addrspace(1) %ks_kp_{c}_{e}, align 2\n\
                 \x20 %ks_kh_{c}_{e} = select i1 %ks_ok_{c}_{e}, half %ks_khl_{c}_{e}, half 0xH0000\n\
                 \x20 %ks_vi0_{c}_{e} = add i64 %ks_vrb_{c}, %ks_d64_{c}_{e}\n\
                 \x20 %ks_vi_{c}_{e} = select i1 %ks_ok_{c}_{e}, i64 %ks_vi0_{c}_{e}, i64 %v_bh_base\n\
                 \x20 %ks_vp_{c}_{e} = getelementptr inbounds half, ptr addrspace(1) %V, i64 %ks_vi_{c}_{e}\n\
                 \x20 %ks_vhl_{c}_{e} = load half, ptr addrspace(1) %ks_vp_{c}_{e}, align 2\n\
                 \x20 %ks_vh_{c}_{e} = select i1 %ks_ok_{c}_{e}, half %ks_vhl_{c}_{e}, half 0xH0000\n"
            );
            let k_dst = if e == 7 {
                format!("%ks_kv8_{c}")
            } else {
                format!("%ks_kb_{c}_{e}")
            };
            let v_dst = if e == 7 {
                format!("%ks_vv8_{c}")
            } else {
                format!("%ks_vb_{c}_{e}")
            };
            if e == 0 {
                let _ = write!(
                    out,
                    "  {k_dst} = insertelement <8 x half> poison, half %ks_kh_{c}_0, i32 0\n\
                     \x20 {v_dst} = insertelement <8 x half> poison, half %ks_vh_{c}_0, i32 0\n"
                );
            } else {
                let prev = e - 1;
                let _ = write!(
                    out,
                    "  {k_dst} = insertelement <8 x half> %ks_kb_{c}_{prev}, half %ks_kh_{c}_{e}, i32 {e}\n\
                     \x20 {v_dst} = insertelement <8 x half> %ks_vb_{c}_{prev}, half %ks_vh_{c}_{e}, i32 {e}\n"
                );
            }
        }
    }
    out.push_str("  br label %kv_ld_mrg\n\nkv_ld_mrg:\n");
    for c in 0..4u32 {
        let _ = writeln!(
            out,
            "  %d2_k8_{c} = phi <8 x half> [ %kf_kv8_{c}, %kv_fast_ld ], [ %ks_kv8_{c}, %kv_slow_ld ]"
        );
    }
    for c in 0..4u32 {
        let _ = writeln!(
            out,
            "  %d2_v8_{c} = phi <8 x half> [ %kf_vv8_{c}, %kv_fast_ld ], [ %ks_vv8_{c}, %kv_slow_ld ]"
        );
    }
    for c in 0..4u32 {
        let roff = c * 8;
        let _ = write!(
            out,
            "  %lr_{c} = add i32 %kv_st_r0, {roff}\n\
             \x20 %lkr_b_{c} = mul i32 %lr_{c}, 264\n\
             \x20 %lk_si_{c} = add i32 %lkr_b_{c}, %dcol8\n\
             \x20 %lk_sp_{c} = getelementptr inbounds half, ptr addrspace(3) @{name}.lds_k, i32 %lk_si_{c}\n\
             \x20 store <8 x half> %d2_k8_{c}, ptr addrspace(3) %lk_sp_{c}, align 16\n"
        );
        for e in 0..8u32 {
            let _ = write!(
                out,
                "  %lvt_ve_{c}_{e} = extractelement <8 x half> %d2_v8_{c}, i32 {e}\n\
                 \x20 %lvt_c_{c}_{e} = add i32 %dcol8, {e}\n\
                 \x20 %lvt_b_{c}_{e} = mul i32 %lvt_c_{c}_{e}, 36\n\
                 \x20 %lvt_i_{c}_{e} = add i32 %lvt_b_{c}_{e}, %lr_{c}\n\
                 \x20 %lvt_p_{c}_{e} = getelementptr inbounds half, ptr addrspace(3) @{name}.lds_vt, i32 %lvt_i_{c}_{e}\n\
                 \x20 store half %lvt_ve_{c}_{e}, ptr addrspace(3) %lvt_p_{c}_{e}, align 2\n"
            );
        }
    }
    out.push_str(barrier);

    // Step A: S_part[kc] = K_lds[half] @ Q[half]^T (`16` MFMAs per wave, `2` kc chunks).
    for kc in 0..2u32 {
        let kcr = kc * 16;
        let mut s_acc = "zeroinitializer".to_owned();
        for dt in 0..8u32 {
            let d_sub = dt * 16;
            let _ = write!(
                out,
                "  %kr_r_{kc}_{dt} = add i32 %l16, {kcr}\n\
                 \x20 %kr_rb_{kc}_{dt} = mul i32 %kr_r_{kc}_{dt}, 264\n\
                 \x20 %kr_d0_{kc}_{dt} = add i32 %lk_d, {d_sub}\n\
                 \x20 %kr_i_{kc}_{dt} = add i32 %kr_rb_{kc}_{dt}, %kr_d0_{kc}_{dt}\n\
                 \x20 %kr_p_{kc}_{dt} = getelementptr inbounds half, ptr addrspace(3) @{name}.lds_k, i32 %kr_i_{kc}_{dt}\n\
                 \x20 %kr_f_{kc}_{dt} = load <4 x half>, ptr addrspace(3) %kr_p_{kc}_{dt}, align 8\n\
                 \x20 %spart_{kc}_{dt} = call fast <4 x float> @llvm.amdgcn.mfma.f32.16x16x16f16(<4 x half> %kr_f_{kc}_{dt}, <4 x half> %qd_{dt}, <4 x float> {s_acc}, i32 0, i32 0, i32 0)\n"
            );
            s_acc = format!("%spart_{kc}_{dt}");
        }
        let s_koff = kc * 256;
        let _ = write!(
            out,
            "  %sw_o0_{kc} = add i32 %s_wbase_s, {s_koff}\n\
             \x20 %sw_i_{kc} = add i32 %sw_o0_{kc}, %lane_x4\n\
             \x20 %sw_p_{kc} = getelementptr inbounds float, ptr addrspace(3) @{name}.lds_s, i32 %sw_i_{kc}\n\
             \x20 store <4 x float> {s_acc}, ptr addrspace(3) %sw_p_{kc}, align 16\n"
        );
    }
    out.push_str(barrier);
    for kc in 0..2u32 {
        let s_koff = kc * 256;
        let _ = write!(
            out,
            "  %sr_o0_{kc} = add i32 %s_wbase_o, {s_koff}\n\
             \x20 %sr_i_{kc} = add i32 %sr_o0_{kc}, %lane_x4\n\
             \x20 %sr_p_{kc} = getelementptr inbounds float, ptr addrspace(3) @{name}.lds_s, i32 %sr_i_{kc}\n\
             \x20 %sother_{kc} = load <4 x float>, ptr addrspace(3) %sr_p_{kc}, align 16\n\
             \x20 %st_fin_{kc} = fadd fast <4 x float> %spart_{kc}_7, %sother_{kc}\n"
        );
    }

    // Step B: Mask load + online softmax across `kc = 0..1` (`8` scores/lane).
    out.push_str(
        "  %gm_fc0 = and i1 %wg_q_full, %kv_full_32\n\
         \x20 %gm_fc1 = and i1 %gm_fc0, %m_vec_cfg\n\
         \x20 %gm_fast = and i1 %has_mask, %gm_fc1\n\
         \x20 br i1 %has_mask, label %gm_mask_disp, label %gm_none\n\n\
         gm_none:\n  br label %gm_mrg\n\n\
         gm_mask_disp:\n\
         \x20 br i1 %gm_fast, label %gm_vec, label %gm_scl\n\n\
         gm_vec:\n",
    );
    for kc in 0..2u32 {
        let kcr = kc * 16;
        let _ = write!(
            out,
            "  %gmv_k0_{kc} = add i32 %kv0, {kcr}\n\
             \x20 %gmv_kc_{kc} = add i32 %gmv_k0_{kc}, %lk\n\
             \x20 %gmv_kc64_{kc} = zext i32 %gmv_kc_{kc} to i64\n\
             \x20 %gmv_mi_{kc} = add i64 %m_row_base, %gmv_kc64_{kc}\n\
             \x20 %gmv_mp_{kc} = getelementptr inbounds half, ptr addrspace(1) %mask, i64 %gmv_mi_{kc}\n\
             \x20 %gmv_mh4_{kc} = load <4 x half>, ptr addrspace(1) %gmv_mp_{kc}, align 8\n\
             \x20 %gmv_mf4_{kc} = fpext <4 x half> %gmv_mh4_{kc} to <4 x float>\n"
        );
    }
    out.push_str("  br label %gm_mrg\n\ngm_scl:\n");
    for kc in 0..2u32 {
        let kcr = kc * 16;
        for e in 0..4u32 {
            let t = format!("gms_{kc}_{e}");
            let koff = kcr + e;
            let _ = write!(
                out,
                "  %{t}_k0 = add i32 %kv0, {koff}\n\
                 \x20 %{t}_kp = add i32 %{t}_k0, %lk\n\
                 \x20 %{t}_ki = icmp ult i32 %{t}_kp, %seq_kv\n\
                 \x20 %{t}_vb = and i1 %q_valid, %{t}_ki\n\
                 \x20 %{t}_kp64 = zext i32 %{t}_kp to i64\n\
                 \x20 %{t}_mi0 = add i64 %m_row_base, %{t}_kp64\n\
                 \x20 %{t}_mi = select i1 %{t}_vb, i64 %{t}_mi0, i64 %m_bh_base\n\
                 \x20 %{t}_mp = getelementptr inbounds half, ptr addrspace(1) %mask, i64 %{t}_mi\n\
                 \x20 %{t}_mh = load half, ptr addrspace(1) %{t}_mp, align 2\n\
                 \x20 %{t}_mf_ld = fpext half %{t}_mh to float\n\
                 \x20 %{t}_mf = select i1 %{t}_vb, float %{t}_mf_ld, float 0.0\n"
            );
            if e == 0 {
                let _ = writeln!(out, "  %gms_v_{kc}_0 = insertelement <4 x float> poison, float %{t}_mf, i32 0");
            } else {
                let prev = e - 1;
                let dst = if e == 3 {
                    format!("%gms_mf4_{kc}")
                } else {
                    format!("%gms_v_{kc}_{e}")
                };
                let _ = writeln!(
                    out,
                    "  {dst} = insertelement <4 x float> %gms_v_{kc}_{prev}, float %{t}_mf, i32 {e}"
                );
            }
        }
    }
    out.push_str("  br label %gm_mrg\n\ngm_mrg:\n");
    for kc in 0..2u32 {
        let _ = writeln!(
            out,
            "  %mfv_{kc} = phi <4 x float> [ zeroinitializer, %gm_none ], [ %gmv_mf4_{kc}, %gm_vec ], [ %gms_mf4_{kc}, %gm_scl ]"
        );
    }

    for kc in 0..2u32 {
        let kcr = kc * 16;
        let _ = writeln!(out, "  %smv_{kc} = fadd fast <4 x float> %st_fin_{kc}, %mfv_{kc}");
        for e in 0..4u32 {
            let koff = kcr + e;
            let _ = write!(
                out,
                "  %skv0_{kc}_{e} = add i32 %kv0, {koff}\n\
                 \x20 %skvp_{kc}_{e} = add i32 %skv0_{kc}_{e}, %lk\n\
                 \x20 %skvi_{kc}_{e} = icmp ult i32 %skvp_{kc}_{e}, %seq_kv\n\
                 \x20 %svb_{kc}_{e} = and i1 %q_valid, %skvi_{kc}_{e}\n\
                 \x20 %smf_{kc}_{e} = extractelement <4 x float> %mfv_{kc}, i32 {e}\n\
                 \x20 %smneg_{kc}_{e} = fcmp olt float %smf_{kc}_{e}, -1.0e4\n\
                 \x20 %small_{kc}_{e} = xor i1 %smneg_{kc}_{e}, true\n\
                 \x20 %sval_{kc}_{e} = select i1 %has_mask, i1 %small_{kc}_{e}, i1 true\n\
                 \x20 %svok_{kc}_{e} = and i1 %svb_{kc}_{e}, %sval_{kc}_{e}\n\
                 \x20 %ssm_{kc}_{e} = extractelement <4 x float> %smv_{kc}, i32 {e}\n\
                 \x20 %s_{kc}_{e} = select i1 %svok_{kc}_{e}, float %ssm_{kc}_{e}, float 0xC620000000000000\n"
            );
        }
        let _ = write!(
            out,
            "  %sm01_{kc} = call fast float @llvm.maxnum.f32(float %s_{kc}_0, float %s_{kc}_1)\n\
             \x20 %sm23_{kc} = call fast float @llvm.maxnum.f32(float %s_{kc}_2, float %s_{kc}_3)\n\
             \x20 %smk_{kc} = call fast float @llvm.maxnum.f32(float %sm01_{kc}, float %sm23_{kc})\n"
        );
    }
    out.push_str(
        "  %smloc = call fast float @llvm.maxnum.f32(float %smk_0, float %smk_1)\n\
         \x20 %smloc_i = bitcast float %smloc to i32\n\
         \x20 %smp16_i = call i32 @llvm.amdgcn.ds.bpermute(i32 %lg_a16, i32 %smloc_i)\n\
         \x20 %smp16 = bitcast i32 %smp16_i to float\n\
         \x20 %smh1 = call fast float @llvm.maxnum.f32(float %smloc, float %smp16)\n\
         \x20 %smh1_i = bitcast float %smh1 to i32\n\
         \x20 %smp32_i = call i32 @llvm.amdgcn.ds.bpermute(i32 %lg_a32, i32 %smh1_i)\n\
         \x20 %smp32 = bitcast i32 %smp32_i to float\n\
         \x20 %smtile = call fast float @llvm.maxnum.f32(float %smh1, float %smp32)\n\
         \x20 %m_new = call fast float @llvm.maxnum.f32(float %m_cur, float %smtile)\n\
         \x20 %mdiff = fsub fast float %m_cur, %m_new\n\
         \x20 %mdiff2 = fmul fast float %mdiff, 0x3FF7154760000000\n\
         \x20 %alpha_row = call fast float @llvm.exp2.f32(float %mdiff2)\n",
    );
    for kc in 0..2u32 {
        for e in 0..4u32 {
            let _ = write!(
                out,
                "  %ssd_{kc}_{e} = fsub fast float %s_{kc}_{e}, %m_new\n\
                 \x20 %ssd2_{kc}_{e} = fmul fast float %ssd_{kc}_{e}, 0x3FF7154760000000\n\
                 \x20 %spe_{kc}_{e} = call fast float @llvm.exp2.f32(float %ssd2_{kc}_{e})\n\
                 \x20 %sp_{kc}_{e} = select i1 %svok_{kc}_{e}, float %spe_{kc}_{e}, float 0.0\n"
            );
        }
        let _ = write!(
            out,
            "  %spk0_{kc} = call <2 x half> @llvm.amdgcn.cvt.pkrtz(float %sp_{kc}_0, float %sp_{kc}_1)\n\
             \x20 %spk1_{kc} = call <2 x half> @llvm.amdgcn.cvt.pkrtz(float %sp_{kc}_2, float %sp_{kc}_3)\n\
             \x20 %pfrag_{kc} = shufflevector <2 x half> %spk0_{kc}, <2 x half> %spk1_{kc}, <4 x i32> <i32 0, i32 1, i32 2, i32 3>\n\
             \x20 %sl01_{kc} = fadd fast float %sp_{kc}_0, %sp_{kc}_1\n\
             \x20 %sl23_{kc} = fadd fast float %sp_{kc}_2, %sp_{kc}_3\n\
             \x20 %slk_{kc} = fadd fast float %sl01_{kc}, %sl23_{kc}\n"
        );
    }
    out.push_str(
        "  %slloc = fadd fast float %slk_0, %slk_1\n\
         \x20 %sll_i = bitcast float %slloc to i32\n\
         \x20 %slp16_i = call i32 @llvm.amdgcn.ds.bpermute(i32 %lg_a16, i32 %sll_i)\n\
         \x20 %slp16 = bitcast i32 %slp16_i to float\n\
         \x20 %slh1 = fadd fast float %slloc, %slp16\n\
         \x20 %slh1_i = bitcast float %slh1 to i32\n\
         \x20 %slp32_i = call i32 @llvm.amdgcn.ds.bpermute(i32 %lg_a32, i32 %slh1_i)\n\
         \x20 %slp32 = bitcast i32 %slp32_i to float\n\
         \x20 %sltile = fadd fast float %slh1, %slp32\n\
         \x20 %l_new = call fast float @llvm.fma.f32(float %l_cur, float %alpha_row, float %sltile)\n\
         \x20 %sar_i = bitcast float %alpha_row to i32\n",
    );
    for e in 0..4u32 {
        let _ = write!(
            out,
            "  %sav_i_{e} = call i32 @llvm.amdgcn.ds.bpermute(i32 %al_a{e}, i32 %sar_i)\n\
             \x20 %sav_f_{e} = bitcast i32 %sav_i_{e} to float\n"
        );
        if e == 0 {
            out.push_str("  %sav_v_0 = insertelement <4 x float> poison, float %sav_f_0, i32 0\n");
        } else {
            let prev = e - 1;
            let dst = if e == 3 {
                "%avec".to_owned()
            } else {
                format!("%sav_v_{e}")
            };
            let _ = writeln!(
                out,
                "  {dst} = insertelement <4 x float> %sav_v_{prev}, float %sav_f_{e}, i32 {e}"
            );
        }
    }

    // Step C: O += P @ V (`16` MFMAs across D-half cols `0..7` and KV chunks `0..1`).
    for dt in 0..8u32 {
        let d_sub = dt * 16;
        let _ = write!(
            out,
            "  %oas_{dt} = fmul fast <4 x float> %oa_{dt}, %avec\n\
             \x20 %vt_c_{dt} = add i32 %d_half_off, %l16\n\
             \x20 %vt_dc_{dt} = add i32 %vt_c_{dt}, {d_sub}\n\
             \x20 %vt_rb_{dt} = mul i32 %vt_dc_{dt}, 36\n\
             \x20 %vt_i0_{dt} = add i32 %vt_rb_{dt}, %lk\n\
             \x20 %vt_p0_{dt} = getelementptr inbounds half, ptr addrspace(3) @{name}.lds_vt, i32 %vt_i0_{dt}\n\
             \x20 %vf0_{dt} = load <4 x half>, ptr addrspace(3) %vt_p0_{dt}, align 8\n\
             \x20 %omid_{dt} = call fast <4 x float> @llvm.amdgcn.mfma.f32.16x16x16f16(<4 x half> %pfrag_0, <4 x half> %vf0_{dt}, <4 x float> %oas_{dt}, i32 0, i32 0, i32 0)\n\
             \x20 %vt_i1_{dt} = add i32 %vt_i0_{dt}, 16\n\
             \x20 %vt_p1_{dt} = getelementptr inbounds half, ptr addrspace(3) @{name}.lds_vt, i32 %vt_i1_{dt}\n\
             \x20 %vf1_{dt} = load <4 x half>, ptr addrspace(3) %vt_p1_{dt}, align 8\n\
             \x20 %on_{dt} = call fast <4 x float> @llvm.amdgcn.mfma.f32.16x16x16f16(<4 x half> %pfrag_1, <4 x half> %vf1_{dt}, <4 x float> %omid_{dt}, i32 0, i32 0, i32 0)\n"
        );
    }
    out.push_str(barrier);
    out.push_str(
        "  br label %kv_loop_end\n\n\
         kv_loop_end:\n\
         \x20 %m_end = phi float [ %m_new, %gm_mrg ], [ %m_cur, %kv_skip ]\n\
         \x20 %l_end = phi float [ %l_new, %gm_mrg ], [ %l_cur, %kv_skip ]\n",
    );
    for dt in 0..8u32 {
        let _ = writeln!(
            out,
            "  %on_end_{dt} = phi <4 x float> [ %on_{dt}, %gm_mrg ], [ %oa_{dt}, %kv_skip ]"
        );
    }
    out.push_str("  %kv0n = add i32 %kv0, 32\n  br label %kv_loop\n\nepi:\n");
    out.push_str(
        "  %has_sinks = icmp ne ptr addrspace(1) %sinks, null\n\
         \x20 br i1 %has_sinks, label %epi_sink, label %epi_nosink\n\n\
         epi_sink:\n\
         \x20 %sk_p = getelementptr inbounds float, ptr addrspace(1) %sinks, i64 %hq64\n\
         \x20 %sk_v = load float, ptr addrspace(1) %sk_p, align 4\n\
         \x20 %m_sk = call float @llvm.maxnum.f32(float %m_cur, float %sk_v)\n\
         \x20 %md_s = fsub float %m_cur, %m_sk\n\
         \x20 %md2_s = fmul float %md_s, 0x3FF7154760000000\n\
         \x20 %al_s_raw = call float @llvm.exp2.f32(float %md2_s)\n\
         \x20 %lc_pos = fcmp ogt float %l_cur, 0.0\n\
         \x20 %al_s = select i1 %lc_pos, float %al_s_raw, float 0.0\n\
         \x20 %sd_s = fsub float %sk_v, %m_sk\n\
         \x20 %sd2_s = fmul float %sd_s, 0x3FF7154760000000\n\
         \x20 %p_sk = call float @llvm.exp2.f32(float %sd2_s)\n\
         \x20 %l_sk = call float @llvm.fma.f32(float %l_cur, float %al_s, float %p_sk)\n\
         \x20 %inv_sk = fdiv float 1.0, %l_sk\n\
         \x20 %inv_row_sk = fmul float %al_s, %inv_sk\n\
         \x20 br label %epi_norm\n\n\
         epi_nosink:\n\
         \x20 %l_pos = fcmp ogt float %l_cur, 0.0\n\
         \x20 %inv_r = fdiv float 1.0, %l_cur\n\
         \x20 %inv_row_ns = select i1 %l_pos, float %inv_r, float 0.0\n\
         \x20 br label %epi_norm\n\n\
         epi_norm:\n\
         \x20 %inv_row = phi float [ %inv_row_sk, %epi_sink ], [ %inv_row_ns, %epi_nosink ]\n\
         \x20 %inv_i = bitcast float %inv_row to i32\n\
         \x20 %iv_i0 = call i32 @llvm.amdgcn.ds.bpermute(i32 %al_a0, i32 %inv_i)\n\
         \x20 %iv_i1 = call i32 @llvm.amdgcn.ds.bpermute(i32 %al_a1, i32 %inv_i)\n\
         \x20 %iv_i2 = call i32 @llvm.amdgcn.ds.bpermute(i32 %al_a2, i32 %inv_i)\n\
         \x20 %iv_i3 = call i32 @llvm.amdgcn.ds.bpermute(i32 %al_a3, i32 %inv_i)\n\
         \x20 %iv_f0 = bitcast i32 %iv_i0 to float\n\
         \x20 %iv_f1 = bitcast i32 %iv_i1 to float\n\
         \x20 %iv_f2 = bitcast i32 %iv_i2 to float\n\
         \x20 %iv_f3 = bitcast i32 %iv_i3 to float\n\
         \x20 %iv_v0 = insertelement <4 x float> poison, float %iv_f0, i32 0\n\
         \x20 %iv_v1 = insertelement <4 x float> %iv_v0, float %iv_f1, i32 1\n\
         \x20 %iv_v2 = insertelement <4 x float> %iv_v1, float %iv_f2, i32 2\n\
         \x20 %ivec = insertelement <4 x float> %iv_v2, float %iv_f3, i32 3\n",
    );
    for dt in 0..8u32 {
        let _ = writeln!(out, "  %ofn{dt} = fmul fast <4 x float> %oa_{dt}, %ivec");
    }
    out.push_str(
        "  %c_base0 = add i32 %d_half_off, %l16\n\
         \x20 %c_base0_64 = zext i32 %c_base0 to i64\n\
         \x20 %qwb_lk = add i32 %q_wave_base, %lk\n\
         \x20 br i1 %o_fast_ok, label %epi_fast, label %epi_slow\n\n\
         epi_fast:\n",
    );
    for e in 0..4u32 {
        let _ = write!(
            out,
            "  %ef_r_{e} = add i32 %qwb_lk, {e}\n\
             \x20 %ef_r64_{e} = zext i32 %ef_r_{e} to i64\n\
             \x20 %ef_sq_{e} = add i64 %o_b0, %ef_r64_{e}\n\
             \x20 %ef_qh0_{e} = mul i64 %ef_sq_{e}, %nhq64\n\
             \x20 %ef_qh1_{e} = add i64 %ef_qh0_{e}, %hq64\n\
             \x20 %ef_d0_{e} = mul i64 %ef_qh1_{e}, %d64\n\
             \x20 %ef_rc_{e} = add i64 %ef_d0_{e}, %c_base0_64\n"
        );
    }
    for dt in 0..8u32 {
        let d_sub = (dt * 16) as u64;
        for e in 0..4u32 {
            let _ = write!(
                out,
                "  %ef_vf_{dt}_{e} = extractelement <4 x float> %ofn{dt}, i32 {e}\n\
                 \x20 %ef_i_{dt}_{e} = add i64 %ef_rc_{e}, {d_sub}\n\
                 \x20 %ef_p_{dt}_{e} = getelementptr inbounds float, ptr addrspace(1) %O, i64 %ef_i_{dt}_{e}\n\
                 \x20 store float %ef_vf_{dt}_{e}, ptr addrspace(1) %ef_p_{dt}_{e}, align 4\n"
            );
        }
    }
    out.push_str("  br label %exit\n\nepi_slow:\n");
    let mut prev_lbl = String::new();
    let mut first = true;
    for dt in 0..8u32 {
        let d_sub = dt * 16;
        for e in 0..4u32 {
            let t = format!("go{dt}_{e}");
            if !first {
                let _ = writeln!(out, "{prev_lbl}:");
            }
            first = false;
            let nxt = format!("gonx{dt}_{e}");
            let _ = write!(
                out,
                "  %{t}_r = add i32 %qwb_lk, {e}\n\
                 \x20 %{t}_c = add i32 %c_base0, {d_sub}\n\
                 \x20 %{t}_rok = icmp ult i32 %{t}_r, %seq_q\n\
                 \x20 %{t}_cok = icmp ult i32 %{t}_c, %d\n\
                 \x20 %{t}_ok = and i1 %{t}_rok, %{t}_cok\n\
                 \x20 br i1 %{t}_ok, label %gost{t}, label %{nxt}\n\
                 gost{t}:\n  %{t}_vf = extractelement <4 x float> %ofn{dt}, i32 {e}\n\
                 \x20 %{t}_r64 = zext i32 %{t}_r to i64\n\
                 \x20 %{t}_c64 = zext i32 %{t}_c to i64\n\
                 \x20 %{t}_sq0 = add i64 %o_b0, %{t}_r64\n\
                 \x20 %{t}_qh0 = mul i64 %{t}_sq0, %nhq64\n\
                 \x20 %{t}_qh1 = add i64 %{t}_qh0, %hq64\n\
                 \x20 %{t}_d0 = mul i64 %{t}_qh1, %d64\n\
                 \x20 %{t}_i = add i64 %{t}_d0, %{t}_c64\n\
                 \x20 %{t}_p = getelementptr inbounds float, ptr addrspace(1) %O, i64 %{t}_i\n\
                 \x20 store float %{t}_vf, ptr addrspace(1) %{t}_p, align 4\n\
                 \x20 br label %{nxt}\n"
            );
            prev_lbl = nxt;
        }
    }
    let _ = writeln!(out, "{prev_lbl}:\n  br label %exit\nexit:\n  ret void\n}}\n");
}


/// Emits RDNA3 / RDNA3.5 (`is_gfx12 = false`) and RDNA4 (`is_gfx12 = true`) Wave32 `WMMA`
/// FlashAttention-2 prefill (`block = 128` = 4 Wave32s, `BR = 32` query rows, `BC = 16` KV rows).
fn emit_ggml_fattn_f16_dim_body(
    out: &mut String,
    name: &str,
    pfx: &str,
    n_elems: u32,
    barrier: &str,
) {
    let _ = writeln!(out, "{pfx}_entry:");
    for i in 0..n_elems {
        let d_off = i * 32;
        let _ = write!(
            out,
            "  %{pfx}_qd_{i} = add i32 %lane, {d_off}\n\
             \x20 %{pfx}_qd64_{i} = zext i32 %{pfx}_qd_{i} to i64\n\
             \x20 %{pfx}_qi_{i} = add i64 %q_row_base, %{pfx}_qd64_{i}\n\
             \x20 %{pfx}_qp_{i} = getelementptr inbounds float, ptr addrspace(1) %Q, i64 %{pfx}_qi_{i}\n\
             \x20 %{pfx}_q_{i} = load float, ptr addrspace(1) %{pfx}_qp_{i}, align 4\n"
        );
    }
    let _ = write!(
        out,
        "  br label %{pfx}_loop\n\n\
         {pfx}_loop:\n\
         \x20 %{pfx}_kv = phi i32 [ %grp, %{pfx}_entry ], [ %{pfx}_kvn, %{pfx}_mrg ]\n\
         \x20 %{pfx}_m_acc = phi float [ 0xC620000000000000, %{pfx}_entry ], [ %{pfx}_m_next, %{pfx}_mrg ]\n\
         \x20 %{pfx}_l_acc = phi float [ 0.0, %{pfx}_entry ], [ %{pfx}_l_next, %{pfx}_mrg ]\n"
    );
    for i in 0..n_elems {
        let _ = writeln!(
            out,
            "  %{pfx}_o_{i} = phi float [ 0.0, %{pfx}_entry ], [ %{pfx}_o_next_{i}, %{pfx}_mrg ]"
        );
    }
    let _ = write!(
        out,
        "  %{pfx}_kv_done = icmp uge i32 %{pfx}_kv, %seq_kv\n\
         \x20 br i1 %{pfx}_kv_done, label %{pfx}_red, label %{pfx}_msk\n\n\
         {pfx}_msk:\n\
         \x20 br i1 %has_mask, label %{pfx}_msk_ld, label %{pfx}_msk_none\n\n\
         {pfx}_msk_ld:\n\
         \x20 %{pfx}_kv64_m = zext i32 %{pfx}_kv to i64\n\
         \x20 %{pfx}_mi = add i64 %m_row_base, %{pfx}_kv64_m\n\
         \x20 %{pfx}_mp = getelementptr inbounds half, ptr addrspace(1) %mask, i64 %{pfx}_mi\n\
         \x20 %{pfx}_mh = load half, ptr addrspace(1) %{pfx}_mp, align 2\n\
         \x20 %{pfx}_mf_ld = fpext half %{pfx}_mh to float\n\
         \x20 %{pfx}_m_skip = fcmp olt float %{pfx}_mf_ld, -10000.0\n\
         \x20 br i1 %{pfx}_m_skip, label %{pfx}_skip, label %{pfx}_body_from_msk\n\n\
         {pfx}_msk_none:\n\
         \x20 br label %{pfx}_body\n\n\
         {pfx}_body_from_msk:\n\
         \x20 br label %{pfx}_body\n\n\
         {pfx}_body:\n\
         \x20 %{pfx}_mf = phi float [ 0.0, %{pfx}_msk_none ], [ %{pfx}_mf_ld, %{pfx}_body_from_msk ]\n\
         \x20 %{pfx}_kv64 = zext i32 %{pfx}_kv to i64\n\
         \x20 %{pfx}_kr = mul i64 %{pfx}_kv64, %ks1_64\n\
         \x20 %{pfx}_kb = add i64 %k_bh_base, %{pfx}_kr\n\
         \x20 %{pfx}_vr = mul i64 %{pfx}_kv64, %vs1_64\n\
         \x20 %{pfx}_vb = add i64 %v_bh_base, %{pfx}_vr\n"
    );
    let mut dot_acc = "0.0".to_owned();
    for i in 0..n_elems {
        let _ = write!(
            out,
            "  %{pfx}_ki_{i} = add i64 %{pfx}_kb, %{pfx}_qd64_{i}\n\
             \x20 %{pfx}_kp_{i} = getelementptr inbounds half, ptr addrspace(1) %K, i64 %{pfx}_ki_{i}\n\
             \x20 %{pfx}_kh_{i} = load half, ptr addrspace(1) %{pfx}_kp_{i}, align 2\n\
             \x20 %{pfx}_kf_{i} = fpext half %{pfx}_kh_{i} to float\n\
             \x20 %{pfx}_dot_{i} = call float @llvm.fma.f32(float %{pfx}_q_{i}, float %{pfx}_kf_{i}, float {dot_acc})\n"
        );
        dot_acc = format!("%{pfx}_dot_{i}");
    }
    // 5-step butterfly over 32-lane virtual subgroup (Wave32 & Wave64 safe).
    let mut rcur = dot_acc;
    for (step, mask) in [16415u32, 8223, 4127, 2079, 1055].into_iter().enumerate() {
        let _ = write!(
            out,
            "  %{pfx}_dri_{step} = bitcast float {rcur} to i32\n\
             \x20 %{pfx}_dsw_{step} = call i32 @llvm.amdgcn.ds.swizzle(i32 %{pfx}_dri_{step}, i32 {mask})\n\
             \x20 %{pfx}_drf_{step} = bitcast i32 %{pfx}_dsw_{step} to float\n\
             \x20 %{pfx}_drs_{step} = fadd float {rcur}, %{pfx}_drf_{step}\n"
        );
        rcur = format!("%{pfx}_drs_{step}");
    }
    let _ = write!(
        out,
        "  %{pfx}_score = call float @llvm.fma.f32(float {rcur}, float %scale, float %{pfx}_mf)\n\
         \x20 %{pfx}_m_new = call float @llvm.maxnum.f32(float %{pfx}_m_acc, float %{pfx}_score)\n\
         \x20 %{pfx}_md = fsub float %{pfx}_m_acc, %{pfx}_m_new\n\
         \x20 %{pfx}_md2 = fmul float %{pfx}_md, 0x3FF7154760000000\n\
         \x20 %{pfx}_al_r = call float @llvm.exp2.f32(float %{pfx}_md2)\n\
         \x20 %{pfx}_la_pos = fcmp ogt float %{pfx}_l_acc, 0.0\n\
         \x20 %{pfx}_al = select i1 %{pfx}_la_pos, float %{pfx}_al_r, float 0.0\n\
         \x20 %{pfx}_sd = fsub float %{pfx}_score, %{pfx}_m_new\n\
         \x20 %{pfx}_sd2 = fmul float %{pfx}_sd, 0x3FF7154760000000\n\
         \x20 %{pfx}_p = call float @llvm.exp2.f32(float %{pfx}_sd2)\n\
         \x20 %{pfx}_l_new = call float @llvm.fma.f32(float %{pfx}_l_acc, float %{pfx}_al, float %{pfx}_p)\n"
    );
    for i in 0..n_elems {
        let _ = write!(
            out,
            "  %{pfx}_vi_{i} = add i64 %{pfx}_vb, %{pfx}_qd64_{i}\n\
             \x20 %{pfx}_vp_{i} = getelementptr inbounds half, ptr addrspace(1) %V, i64 %{pfx}_vi_{i}\n\
             \x20 %{pfx}_vh_{i} = load half, ptr addrspace(1) %{pfx}_vp_{i}, align 2\n\
             \x20 %{pfx}_vf_{i} = fpext half %{pfx}_vh_{i} to float\n\
             \x20 %{pfx}_os_{i} = fmul float %{pfx}_o_{i}, %{pfx}_al\n\
             \x20 %{pfx}_on_{i} = call float @llvm.fma.f32(float %{pfx}_p, float %{pfx}_vf_{i}, float %{pfx}_os_{i})\n"
        );
    }
    let _ = write!(
        out,
        "  br label %{pfx}_mrg\n\n\
         {pfx}_skip:\n\
         \x20 br label %{pfx}_mrg\n\n\
         {pfx}_mrg:\n\
         \x20 %{pfx}_m_next = phi float [ %{pfx}_m_new, %{pfx}_body ], [ %{pfx}_m_acc, %{pfx}_skip ]\n\
         \x20 %{pfx}_l_next = phi float [ %{pfx}_l_new, %{pfx}_body ], [ %{pfx}_l_acc, %{pfx}_skip ]\n"
    );
    for i in 0..n_elems {
        let _ = writeln!(
            out,
            "  %{pfx}_o_next_{i} = phi float [ %{pfx}_on_{i}, %{pfx}_body ], [ %{pfx}_o_{i}, %{pfx}_skip ]"
        );
    }
    let _ = write!(
        out,
        "  %{pfx}_kvn = add i32 %{pfx}_kv, 8\n\
         \x20 br label %{pfx}_loop\n\n\
         {pfx}_red:\n\
         \x20 %{pfx}_g256 = shl i32 %grp, 8\n\
         \x20 %{pfx}_ob = add i32 %{pfx}_g256, %lane\n"
    );
    for i in 0..n_elems {
        let off = i * 32;
        let _ = write!(
            out,
            "  %{pfx}_loi_{i} = add i32 %{pfx}_ob, {off}\n\
             \x20 %{pfx}_lop_{i} = getelementptr inbounds float, ptr addrspace(3) @{name}.lds_o, i32 %{pfx}_loi_{i}\n\
             \x20 store float %{pfx}_o_{i}, ptr addrspace(3) %{pfx}_lop_{i}, align 4\n"
        );
    }
    let _ = write!(
        out,
        "  %{pfx}_ln0 = icmp eq i32 %lane, 0\n\
         \x20 br i1 %{pfx}_ln0, label %{pfx}_ml, label %{pfx}_sync\n\n\
         {pfx}_ml:\n\
         \x20 %{pfx}_mp_w = getelementptr inbounds float, ptr addrspace(3) @{name}.lds_m, i32 %grp\n\
         \x20 %{pfx}_lp_w = getelementptr inbounds float, ptr addrspace(3) @{name}.lds_l, i32 %grp\n\
         \x20 store float %{pfx}_m_acc, ptr addrspace(3) %{pfx}_mp_w, align 4\n\
         \x20 store float %{pfx}_l_acc, ptr addrspace(3) %{pfx}_lp_w, align 4\n\
         \x20 br label %{pfx}_sync\n\n\
         {pfx}_sync:\n"
    );
    out.push_str(barrier);
    let _ = write!(
        out,
        "  %{pfx}_is_g0 = icmp eq i32 %grp, 0\n\
         \x20 br i1 %{pfx}_is_g0, label %{pfx}_comb, label %exit\n\n\
         {pfx}_comb:\n"
    );
    let mut m_glob = "0xC620000000000000".to_owned();
    for g in 0..8u32 {
        let _ = write!(
            out,
            "  %{pfx}_cmp_{g} = getelementptr inbounds float, ptr addrspace(3) @{name}.lds_m, i32 {g}\n\
             \x20 %{pfx}_cmv_{g} = load float, ptr addrspace(3) %{pfx}_cmp_{g}, align 4\n\
             \x20 %{pfx}_clp_{g} = getelementptr inbounds float, ptr addrspace(3) @{name}.lds_l, i32 {g}\n\
             \x20 %{pfx}_clv_{g} = load float, ptr addrspace(3) %{pfx}_clp_{g}, align 4\n\
             \x20 %{pfx}_cmm_{g} = call float @llvm.maxnum.f32(float {m_glob}, float %{pfx}_cmv_{g})\n"
        );
        m_glob = format!("%{pfx}_cmm_{g}");
    }
    let _ = write!(
        out,
        "  br i1 %has_sinks, label %{pfx}_sk_ld, label %{pfx}_sk_no\n\n\
         {pfx}_sk_ld:\n\
         \x20 %{pfx}_sk_p = getelementptr inbounds float, ptr addrspace(1) %sinks, i64 %hq64\n\
         \x20 %{pfx}_sk_v = load float, ptr addrspace(1) %{pfx}_sk_p, align 4\n\
         \x20 %{pfx}_mg_sk = call float @llvm.maxnum.f32(float {m_glob}, float %{pfx}_sk_v)\n\
         \x20 br label %{pfx}_sk_mrg\n\n\
         {pfx}_sk_no:\n\
         \x20 br label %{pfx}_sk_mrg\n\n\
         {pfx}_sk_mrg:\n\
         \x20 %{pfx}_m_fin = phi float [ %{pfx}_mg_sk, %{pfx}_sk_ld ], [ {m_glob}, %{pfx}_sk_no ]\n\
         \x20 %{pfx}_sk_init = phi float [ %{pfx}_sk_v, %{pfx}_sk_ld ], [ 0xC620000000000000, %{pfx}_sk_no ]\n\
         \x20 %{pfx}_sk_df = fsub float %{pfx}_sk_init, %{pfx}_m_fin\n\
         \x20 %{pfx}_sk_df2 = fmul float %{pfx}_sk_df, 0x3FF7154760000000\n\
         \x20 %{pfx}_sk_ex = call float @llvm.exp2.f32(float %{pfx}_sk_df2)\n\
         \x20 %{pfx}_l_seed = select i1 %has_sinks, float %{pfx}_sk_ex, float 0.0\n"
    );
    let mut l_tot = format!("%{pfx}_l_seed");
    let mut o_tot: Vec<String> = (0..n_elems).map(|_| "0.0".to_owned()).collect();
    for g in 0..8u32 {
        let g_off = g * 256;
        let _ = write!(
            out,
            "  %{pfx}_lp_{g} = fcmp ogt float %{pfx}_clv_{g}, 0.0\n\
             \x20 %{pfx}_wd_{g} = fsub float %{pfx}_cmv_{g}, %{pfx}_m_fin\n\
             \x20 %{pfx}_wd2_{g} = fmul float %{pfx}_wd_{g}, 0x3FF7154760000000\n\
             \x20 %{pfx}_we_{g} = call float @llvm.exp2.f32(float %{pfx}_wd2_{g})\n\
             \x20 %{pfx}_w_{g} = select i1 %{pfx}_lp_{g}, float %{pfx}_we_{g}, float 0.0\n\
             \x20 %{pfx}_lt_{g} = call float @llvm.fma.f32(float %{pfx}_w_{g}, float %{pfx}_clv_{g}, float {l_tot})\n"
        );
        l_tot = format!("%{pfx}_lt_{g}");
        for i in 0..n_elems {
            let slot = g_off + i * 32;
            let _ = write!(
                out,
                "  %{pfx}_coi_{g}_{i} = add i32 %lane, {slot}\n\
                 \x20 %{pfx}_cop_{g}_{i} = getelementptr inbounds float, ptr addrspace(3) @{name}.lds_o, i32 %{pfx}_coi_{g}_{i}\n\
                 \x20 %{pfx}_cov_{g}_{i} = load float, ptr addrspace(3) %{pfx}_cop_{g}_{i}, align 4\n\
                 \x20 %{pfx}_oa_{g}_{i} = call float @llvm.fma.f32(float %{pfx}_w_{g}, float %{pfx}_cov_{g}_{i}, float {})\n",
                o_tot[i as usize]
            );
            o_tot[i as usize] = format!("%{pfx}_oa_{g}_{i}");
        }
    }
    let _ = write!(
        out,
        "  %{pfx}_lf_pos = fcmp ogt float {l_tot}, 0.0\n\
         \x20 %{pfx}_inv_r = fdiv float 1.0, {l_tot}\n\
         \x20 %{pfx}_inv = select i1 %{pfx}_lf_pos, float %{pfx}_inv_r, float 0.0\n"
    );
    for i in 0..n_elems {
        let _ = write!(
            out,
            "  %{pfx}_of_{i} = fmul float {}, %{pfx}_inv\n\
             \x20 %{pfx}_oi_{i} = add i64 %o_row_base, %{pfx}_qd64_{i}\n\
             \x20 %{pfx}_op_{i} = getelementptr inbounds float, ptr addrspace(1) %O, i64 %{pfx}_oi_{i}\n\
             \x20 store float %{pfx}_of_{i}, ptr addrspace(1) %{pfx}_op_{i}, align 4\n",
            o_tot[i as usize]
        );
    }
    out.push_str("  br label %exit\n\n");
}

fn emit_ggml_fattn_f16_kernel(out: &mut String) {
    let name = GGML_FATTN_F16;
    let barrier = "  fence syncscope(\"workgroup\") release\n  call void @llvm.amdgcn.s.barrier()\n  \
                   fence syncscope(\"workgroup\") acquire\n";
    let _ = writeln!(
        out,
        "@{name}.lds_m = internal addrspace(3) global [8 x float] undef, align 16\n\
         @{name}.lds_l = internal addrspace(3) global [8 x float] undef, align 16\n\
         @{name}.lds_o = internal addrspace(3) global [2048 x float] undef, align 16\n\n\
         define amdgpu_kernel void @{name}(ptr addrspace(1) noalias readonly %Q, ptr addrspace(1) noalias readonly %K, \
         ptr addrspace(1) noalias readonly %V, ptr addrspace(1) noalias readonly %mask, ptr addrspace(1) noalias writeonly %O, \
         i64 %k_s3, i64 %v_s3, i64 %m_s2, i64 %m_s3, \
         i32 %nh_q, i32 %nh_kv, i32 %seq_q, i32 %seq_kv, i32 %d, float %scale, \
         i32 %q_s1, i32 %q_s2, i32 %q_s3, i32 %k_s1, i32 %k_s2, i32 %v_s1, i32 %v_s2, \
         i32 %m_ne2, i32 %m_ne3, i32 %m_s1, ptr addrspace(1) noalias readonly %sinks) #1 {{"
    );
    out.push_str(
        "entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %q_pos = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %hq = call i32 @llvm.amdgcn.workgroup.id.y()\n\
         \x20 %bz = call i32 @llvm.amdgcn.workgroup.id.z()\n\
         \x20 %q_oob = icmp uge i32 %q_pos, %seq_q\n\
         \x20 %skv_z = icmp eq i32 %seq_kv, 0\n\
         \x20 %bad0 = or i1 %q_oob, %skv_z\n\
         \x20 br i1 %bad0, label %exit, label %init\n\n\
         init:\n\
         \x20 %grp = lshr i32 %tid, 5\n\
         \x20 %lane = and i32 %tid, 31\n\
         \x20 %gqa_grp = udiv i32 %nh_q, %nh_kv\n\
         \x20 %hkv = udiv i32 %hq, %gqa_grp\n\
         \x20 %bz64 = zext i32 %bz to i64\n\
         \x20 %nhq64 = zext i32 %nh_q to i64\n\
         \x20 %hq64 = zext i32 %hq to i64\n\
         \x20 %hkv64 = zext i32 %hkv to i64\n\
         \x20 %sq64 = zext i32 %seq_q to i64\n\
         \x20 %q_pos64 = zext i32 %q_pos to i64\n\
         \x20 %d64 = zext i32 %d to i64\n\
         \x20 %qs1_64 = sext i32 %q_s1 to i64\n\
         \x20 %qs2_64 = sext i32 %q_s2 to i64\n\
         \x20 %qs3_64 = sext i32 %q_s3 to i64\n\
         \x20 %q_b0 = mul i64 %bz64, %qs3_64\n\
         \x20 %q_h0 = mul i64 %hq64, %qs2_64\n\
         \x20 %q_r0 = mul i64 %q_pos64, %qs1_64\n\
         \x20 %q_bh0 = add i64 %q_b0, %q_h0\n\
         \x20 %q_row_base = add i64 %q_bh0, %q_r0\n\
         \x20 %ks1_64 = sext i32 %k_s1 to i64\n\
         \x20 %ks2_64 = sext i32 %k_s2 to i64\n\
         \x20 %k_b0 = mul i64 %bz64, %k_s3\n\
         \x20 %k_h0 = mul i64 %hkv64, %ks2_64\n\
         \x20 %k_bh_base = add i64 %k_b0, %k_h0\n\
         \x20 %vs1_64 = sext i32 %v_s1 to i64\n\
         \x20 %vs2_64 = sext i32 %v_s2 to i64\n\
         \x20 %v_b0 = mul i64 %bz64, %v_s3\n\
         \x20 %v_h0 = mul i64 %hkv64, %vs2_64\n\
         \x20 %v_bh_base = add i64 %v_b0, %v_h0\n\
         \x20 %has_mask = icmp ne ptr addrspace(1) %mask, null\n\
         \x20 %has_sinks = icmp ne ptr addrspace(1) %sinks, null\n\
         \x20 %mn2_z = icmp eq i32 %m_ne2, 0\n\
         \x20 %mn2_safe = select i1 %mn2_z, i32 1, i32 %m_ne2\n\
         \x20 %mn3_z = icmp eq i32 %m_ne3, 0\n\
         \x20 %mn3_safe = select i1 %mn3_z, i32 1, i32 %m_ne3\n\
         \x20 %mh_idx = urem i32 %hq, %mn2_safe\n\
         \x20 %mb_idx = urem i32 %bz, %mn3_safe\n\
         \x20 %mh64 = zext i32 %mh_idx to i64\n\
         \x20 %mb64 = zext i32 %mb_idx to i64\n\
         \x20 %m_b0 = mul i64 %mb64, %m_s3\n\
         \x20 %m_h0 = mul i64 %mh64, %m_s2\n\
         \x20 %m_bh0 = add i64 %m_b0, %m_h0\n\
         \x20 %ms1_64 = sext i32 %m_s1 to i64\n\
         \x20 %m_r0 = mul i64 %q_pos64, %ms1_64\n\
         \x20 %m_row_base = add i64 %m_bh0, %m_r0\n\
         \x20 %o_b0 = mul i64 %bz64, %sq64\n\
         \x20 %o_sq0 = add i64 %o_b0, %q_pos64\n\
         \x20 %o_qh0 = mul i64 %o_sq0, %nhq64\n\
         \x20 %o_qh1 = add i64 %o_qh0, %hq64\n\
         \x20 %o_row_base = mul i64 %o_qh1, %d64\n\
         \x20 %is_d64 = icmp eq i32 %d, 64\n\
         \x20 br i1 %is_d64, label %d64_entry, label %chk_d128\n\n\
         chk_d128:\n\
         \x20 %is_d128 = icmp eq i32 %d, 128\n\
         \x20 br i1 %is_d128, label %d128_entry, label %chk_d256\n\n\
         chk_d256:\n\
         \x20 %is_d256 = icmp eq i32 %d, 256\n\
         \x20 br i1 %is_d256, label %d256_entry, label %exit\n\n",
    );
    emit_ggml_fattn_f16_dim_body(out, name, "d64", 2, barrier);
    emit_ggml_fattn_f16_dim_body(out, name, "d128", 4, barrier);
    emit_ggml_fattn_f16_dim_body(out, name, "d256", 8, barrier);
    out.push_str("exit:\n  ret void\n}\n\n");
}

fn emit_ggml_fattn_wmma_kernel(out: &mut String, is_gfx12: bool, is_d256: bool) {
    let name = if is_d256 {
        GGML_FATTN_WMMA_F16_D256
    } else {
        GGML_FATTN_WMMA_F16
    };
    let frag_lanes = if is_gfx12 { 8u32 } else { 16u32 };
    let d_stride = if is_d256 { 264u32 } else { 132u32 };
    let lds_q_elems = 32 * d_stride;
    let lds_k_elems = 16 * d_stride;
    let lds_vt_elems = if is_d256 { 5120u32 } else { 2560u32 };
    let s_wmma_iters = if is_d256 { 16u32 } else { 8u32 };
    let kvr0_shift = if is_d256 { 5u32 } else { 4u32 };
    let dcol_mask = if is_d256 { 31u32 } else { 15u32 };
    let fn_attr = if is_d256 { "#7" } else { "#0" };
    let barrier = "  fence syncscope(\"workgroup\") release\n  call void @llvm.amdgcn.s.barrier()\n  \
                   fence syncscope(\"workgroup\") acquire\n";
    let _ = writeln!(
        out,
        "@{name}.lds_q = internal addrspace(3) global [{lds_q_elems} x half] undef, align 16\n\
         @{name}.lds_k = internal addrspace(3) global [{lds_k_elems} x half] undef, align 16\n\
         @{name}.lds_vt = internal addrspace(3) global [{lds_vt_elems} x half] undef, align 16\n\n\
         define amdgpu_kernel void @{name}(ptr addrspace(1) noalias readonly %Q, ptr addrspace(1) noalias readonly %K, \
         ptr addrspace(1) noalias readonly %V, ptr addrspace(1) noalias readonly %mask, ptr addrspace(1) noalias writeonly %O, \
         i64 %k_s3, i64 %v_s3, i64 %m_s2, i64 %m_s3, \
         i32 %nh_q, i32 %nh_kv, i32 %seq_q, i32 %seq_kv, i32 %d, float %scale, \
         i32 %q_s1, i32 %q_s2, i32 %q_s3, i32 %k_s1, i32 %k_s2, i32 %v_s1, i32 %v_s2, \
         i32 %m_ne2, i32 %m_ne3, i32 %m_s1, ptr addrspace(1) noalias readonly %sinks) {fn_attr} {{"
    );
    let _ = write!(
        out,
        "entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %bx = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %hq = call i32 @llvm.amdgcn.workgroup.id.y()\n\
         \x20 %bz = call i32 @llvm.amdgcn.workgroup.id.z()\n\
         \x20 %sq_zero = icmp eq i32 %seq_q, 0\n\
         \x20 %skv_zero = icmp eq i32 %seq_kv, 0\n\
         \x20 %empty = or i1 %sq_zero, %skv_zero\n\
         \x20 br i1 %empty, label %exit, label %init\n\n\
         init:\n\
         \x20 %wave = lshr i32 %tid, 5\n\
         \x20 %lane = and i32 %tid, 31\n\
         \x20 %l16 = and i32 %lane, 15\n\
         \x20 %lh = lshr i32 %lane, 4\n\
         \x20 %q_half = and i32 %wave, 1\n\
         \x20 %d_half = lshr i32 %wave, 1\n\
         \x20 %qb_blk = shl i32 %bx, 5\n\
         \x20 %qh16 = shl i32 %q_half, 4\n\
         \x20 %dh64 = shl i32 %d_half, 6\n\
         \x20 %qb_wave = add i32 %qb_blk, %qh16\n\
         \x20 %q_pos = add i32 %qb_wave, %l16\n\
         \x20 %q_valid = icmp ult i32 %q_pos, %seq_q\n\
         \x20 %gqa_grp = udiv i32 %nh_q, %nh_kv\n\
         \x20 %hkv = udiv i32 %hq, %gqa_grp\n\
         \x20 %bz64 = zext i32 %bz to i64\n\
         \x20 %nhq64 = zext i32 %nh_q to i64\n\
         \x20 %hq64 = zext i32 %hq to i64\n\
         \x20 %hkv64 = zext i32 %hkv to i64\n\
         \x20 %sq64 = zext i32 %seq_q to i64\n\
         \x20 %d64 = zext i32 %d to i64\n\
         \x20 %qs1_64 = sext i32 %q_s1 to i64\n\
         \x20 %qs2_64 = sext i32 %q_s2 to i64\n\
         \x20 %qs3_64 = sext i32 %q_s3 to i64\n\
         \x20 %q_bh_base = add i64 0, 0\n\
         \x20 %q_b0 = mul i64 %bz64, %qs3_64\n\
         \x20 %q_h0 = mul i64 %hq64, %qs2_64\n\
         \x20 %q_bh_off = add i64 %q_b0, %q_h0\n\
         \x20 %ks1_64 = sext i32 %k_s1 to i64\n\
         \x20 %ks2_64 = sext i32 %k_s2 to i64\n\
         \x20 %k_b0 = mul i64 %bz64, %k_s3\n\
         \x20 %k_h0 = mul i64 %hkv64, %ks2_64\n\
         \x20 %k_bh_off = add i64 %k_b0, %k_h0\n\
         \x20 %vs1_64 = sext i32 %v_s1 to i64\n\
         \x20 %vs2_64 = sext i32 %v_s2 to i64\n\
         \x20 %v_b0 = mul i64 %bz64, %v_s3\n\
         \x20 %v_h0 = mul i64 %hkv64, %vs2_64\n\
         \x20 %v_bh_off = add i64 %v_b0, %v_h0\n\
         \x20 %has_mask = icmp ne ptr addrspace(1) %mask, null\n\
         \x20 %has_sinks = icmp ne ptr addrspace(1) %sinks, null\n\
         \x20 %mn2_z = icmp eq i32 %m_ne2, 0\n\
         \x20 %mn2_safe = select i1 %mn2_z, i32 1, i32 %m_ne2\n\
         \x20 %mn3_z = icmp eq i32 %m_ne3, 0\n\
         \x20 %mn3_safe = select i1 %mn3_z, i32 1, i32 %m_ne3\n\
         \x20 %mh_idx = urem i32 %hq, %mn2_safe\n\
         \x20 %mb_idx = urem i32 %bz, %mn3_safe\n\
         \x20 %mh64 = zext i32 %mh_idx to i64\n\
         \x20 %mb64 = zext i32 %mb_idx to i64\n\
         \x20 %m_b0 = mul i64 %mb64, %m_s3\n\
         \x20 %m_h0 = mul i64 %mh64, %m_s2\n\
         \x20 %m_bh_off = add i64 %m_b0, %m_h0\n\
         \x20 %ms1_64 = sext i32 %m_s1 to i64\n\
         \x20 %q_pos64 = zext i32 %q_pos to i64\n\
         \x20 %m_qoff = mul i64 %q_pos64, %ms1_64\n\
         \x20 %m_row_base = add i64 %m_bh_off, %m_qoff\n\
         \x20 %kvr0 = lshr i32 %tid, {kvr0_shift}\n\
         \x20 %tid_dm = and i32 %tid, {dcol_mask}\n\
         \x20 %dcol8 = shl i32 %tid_dm, 3\n\
         \x20 %o_b0 = mul i64 %bz64, %sq64\n"
    );
    if is_gfx12 {
        out.push_str("  %lk = shl i32 %lh, 3\n  %lrow_off = shl i32 %lh, 3\n");
    } else {
        out.push_str("  %lk = add i32 0, 0\n  %lrow_off = add i32 %lh, 0\n");
    }
    // Stage 32 Q rows (F32 -> half) into @lds_q.
    for qc in 0..4u32 {
        let roff = qc * 8;
        let tag = format!("wq{qc}");
        let _ = write!(
            out,
            "  %{tag}_lr = add i32 %kvr0, {roff}\n\
             \x20 %{tag}_gr = add i32 %qb_blk, %{tag}_lr\n\
             \x20 %{tag}_rok = icmp ult i32 %{tag}_gr, %seq_q\n\
             \x20 %{tag}_gr64 = zext i32 %{tag}_gr to i64\n\
             \x20 %{tag}_rld = mul i64 %{tag}_gr64, %qs1_64\n\
             \x20 %{tag}_rbase = add i64 %q_bh_off, %{tag}_rld\n\
             \x20 %{tag}_qsr = mul i32 %{tag}_lr, {d_stride}\n"
        );
        for e in 0..8u32 {
            let et = format!("{tag}_e{e}");
            let _ = write!(
                out,
                "  %{et}_d = add i32 %dcol8, {e}\n\
                 \x20 %{et}_dok = icmp ult i32 %{et}_d, %d\n\
                 \x20 %{et}_ok = and i1 %{tag}_rok, %{et}_dok\n\
                 \x20 %{et}_d64 = zext i32 %{et}_d to i64\n\
                 \x20 %{et}_i0 = add i64 %{tag}_rbase, %{et}_d64\n\
                 \x20 %{et}_i = select i1 %{et}_ok, i64 %{et}_i0, i64 %q_bh_base\n\
                 \x20 %{et}_qp = getelementptr inbounds float, ptr addrspace(1) %Q, i64 %{et}_i\n\
                 \x20 %{et}_ql = load float, ptr addrspace(1) %{et}_qp, align 4\n\
                 \x20 %{et}_qf = select i1 %{et}_ok, float %{et}_ql, float 0.0\n\
                 \x20 %{et}_qh = fptrunc float %{et}_qf to half\n\
                 \x20 %{et}_li = add i32 %{tag}_qsr, %{et}_d\n\
                 \x20 %{et}_lp = getelementptr inbounds half, ptr addrspace(3) @{name}.lds_q, i32 %{et}_li\n\
                 \x20 store half %{et}_qh, ptr addrspace(3) %{et}_lp, align 2\n"
            );
        }
    }
    out.push_str(barrier);
    let _ = write!(
        out,
        "  %q_lds_r = add i32 %qh16, %l16\n\
         \x20 %qr_base = mul i32 %q_lds_r, {d_stride}\n\
         \x20 %qr_idx0 = add i32 %qr_base, %lk\n\
         \x20 %kr_base = mul i32 %l16, {d_stride}\n\
         \x20 %kr_idx0 = add i32 %kr_base, %lk\n\
         \x20 %lh_z = icmp eq i32 %lh, 0\n\
         \x20 br label %kv_loop\n\n\
         kv_loop:\n\
         \x20 %kv0 = phi i32 [ 0, %init ], [ %kv0n, %kv_end ]\n\
         \x20 %m_cur = phi float [ 0xC620000000000000, %init ], [ %m_new, %kv_end ]\n\
         \x20 %l_cur = phi float [ 0.0, %init ], [ %l_new, %kv_end ]\n"
    );
    for dt in 0..4u32 {
        let _ = writeln!(
            out,
            "  %oa{dt} = phi <8 x float> [ zeroinitializer, %init ], [ %on{dt}, %kv_end ]"
        );
    }
    out.push_str(
        "  %kv_done = icmp uge i32 %kv0, %seq_kv\n\
         \x20 br i1 %kv_done, label %epi, label %kv_stage\n\n\
         kv_stage:\n",
    );
    // Wait: fix %init predecessor name above (we wrote barrier before %kv_loop with no new block label).
    // Let's emit a clean block label? We already branched from `init` — wait, `kv_loop` phi uses `%init`, which is valid since no label was emitted between `init:` and `kv_loop:`!
    // Stage 16 KV rows (half) into @lds_k and transposed @lds_vt.
    for c in 0..2u32 {
        let roff = c * 8;
        let tag = format!("wk{c}");
        let _ = write!(
            out,
            "  %{tag}_lr = add i32 %kvr0, {roff}\n\
             \x20 %{tag}_gr = add i32 %kv0, %{tag}_lr\n\
             \x20 %{tag}_rok = icmp ult i32 %{tag}_gr, %seq_kv\n\
             \x20 %{tag}_gr64 = zext i32 %{tag}_gr to i64\n\
             \x20 %{tag}_krld = mul i64 %{tag}_gr64, %ks1_64\n\
             \x20 %{tag}_krbase = add i64 %k_bh_off, %{tag}_krld\n\
             \x20 %{tag}_vrld = mul i64 %{tag}_gr64, %vs1_64\n\
             \x20 %{tag}_vrbase = add i64 %v_bh_off, %{tag}_vrld\n\
             \x20 %{tag}_ksr = mul i32 %{tag}_lr, {d_stride}\n"
        );
        for e in 0..8u32 {
            let et = format!("{tag}_e{e}");
            let _ = write!(
                out,
                "  %{et}_d = add i32 %dcol8, {e}\n\
                 \x20 %{et}_dok = icmp ult i32 %{et}_d, %d\n\
                 \x20 %{et}_ok = and i1 %{tag}_rok, %{et}_dok\n\
                 \x20 %{et}_d64 = zext i32 %{et}_d to i64\n\
                 \x20 %{et}_ki0 = add i64 %{tag}_krbase, %{et}_d64\n\
                 \x20 %{et}_ki = select i1 %{et}_ok, i64 %{et}_ki0, i64 %k_bh_off\n\
                 \x20 %{et}_kp = getelementptr inbounds half, ptr addrspace(1) %K, i64 %{et}_ki\n\
                 \x20 %{et}_kl = load half, ptr addrspace(1) %{et}_kp, align 2\n\
                 \x20 %{et}_kv = select i1 %{et}_ok, half %{et}_kl, half 0xH0000\n\
                 \x20 %{et}_kli = add i32 %{tag}_ksr, %{et}_d\n\
                 \x20 %{et}_klp = getelementptr inbounds half, ptr addrspace(3) @{name}.lds_k, i32 %{et}_kli\n\
                 \x20 store half %{et}_kv, ptr addrspace(3) %{et}_klp, align 2\n\
                 \x20 %{et}_vi0 = add i64 %{tag}_vrbase, %{et}_d64\n\
                 \x20 %{et}_vi = select i1 %{et}_ok, i64 %{et}_vi0, i64 %v_bh_off\n\
                 \x20 %{et}_vp = getelementptr inbounds half, ptr addrspace(1) %V, i64 %{et}_vi\n\
                 \x20 %{et}_vl = load half, ptr addrspace(1) %{et}_vp, align 2\n\
                 \x20 %{et}_vv = select i1 %{et}_ok, half %{et}_vl, half 0xH0000\n\
                 \x20 %{et}_vdr = mul i32 %{et}_d, 20\n\
                 \x20 %{et}_vti = add i32 %{et}_vdr, %{tag}_lr\n\
                 \x20 %{et}_vtp = getelementptr inbounds half, ptr addrspace(3) @{name}.lds_vt, i32 %{et}_vti\n\
                 \x20 store half %{et}_vv, ptr addrspace(3) %{et}_vtp, align 2\n"
            );
        }
    }
    out.push_str(barrier);

    // Step A: S^T = K @ Q^T via an explicit loop over `s_wmma_iters` WMMAs across head_dim
    // (keeps VGPR pressure low and zero-spill on RDNA3 Wave32 `<16 x half>` fragments).
    let _ = write!(
        out,
        "  br label %s_loop\n\n\
         s_loop:\n\
         \x20 %sdt = phi i32 [ 0, %kv_stage ], [ %sdt_n, %s_loop ]\n\
         \x20 %st_acc = phi <8 x float> [ zeroinitializer, %kv_stage ], [ %st_nxt, %s_loop ]\n\
         \x20 %sd_sub = shl i32 %sdt, 4\n\
         \x20 %ki_l = add i32 %kr_idx0, %sd_sub\n\
         \x20 %kp_l = getelementptr inbounds half, ptr addrspace(3) @{name}.lds_k, i32 %ki_l\n\
         \x20 %kf_l = load <{frag_lanes} x half>, ptr addrspace(3) %kp_l, align 8\n\
         \x20 %qi_l = add i32 %qr_idx0, %sd_sub\n\
         \x20 %qp_l = getelementptr inbounds half, ptr addrspace(3) @{name}.lds_q, i32 %qi_l\n\
         \x20 %qf_l = load <{frag_lanes} x half>, ptr addrspace(3) %qp_l, align 8\n\
         \x20 %st_nxt = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16(<{frag_lanes} x half> %kf_l, <{frag_lanes} x half> %qf_l, <8 x float> %st_acc)\n\
         \x20 %sdt_n = add i32 %sdt, 1\n\
         \x20 %s_more = icmp ult i32 %sdt_n, {s_wmma_iters}\n\
         \x20 br i1 %s_more, label %s_loop, label %s_done, !llvm.loop !0\n\n\
         s_done:\n"
    );
    let st_cur = "%st_nxt";

    // Step B: Online softmax with optional half mask (mask < -1e4 -> invalid).
    for e in 0..8u32 {
        let kv_elem_off = if is_gfx12 { e } else { 2 * e };
        let _ = write!(
            out,
            "  %kvp{e}_0 = add i32 %kv0, %lrow_off\n\
             \x20 %kvp{e} = add i32 %kvp{e}_0, {kv_elem_off}\n\
             \x20 %kvi{e} = icmp ult i32 %kvp{e}, %seq_kv\n\
             \x20 %vq{e} = and i1 %q_valid, %kvi{e}\n\
             \x20 %ml_ok{e} = and i1 %has_mask, %vq{e}\n\
             \x20 br i1 %ml_ok{e}, label %mld{e}, label %mnm{e}\n\n\
             mld{e}:\n\
             \x20 %kvp64_{e} = zext i32 %kvp{e} to i64\n\
             \x20 %mi_{e} = add i64 %m_row_base, %kvp64_{e}\n\
             \x20 %mp_{e} = getelementptr inbounds half, ptr addrspace(1) %mask, i64 %mi_{e}\n\
             \x20 %mh_{e} = load half, ptr addrspace(1) %mp_{e}, align 2\n\
             \x20 %mf_l{e} = fpext half %mh_{e} to float\n\
             \x20 %mok_{e} = fcmp oge float %mf_l{e}, -10000.0\n\
             \x20 br label %mmg{e}\n\n\
             mnm{e}:\n\
             \x20 br label %mmg{e}\n\n\
             mmg{e}:\n\
             \x20 %mf_{e} = phi float [ %mf_l{e}, %mld{e} ], [ 0.0, %mnm{e} ]\n\
             \x20 %mv_{e} = phi i1 [ %mok_{e}, %mld{e} ], [ true, %mnm{e} ]\n\
             \x20 %val{e} = and i1 %vq{e}, %mv_{e}\n\
             \x20 %sr{e} = extractelement <8 x float> {st_cur}, i32 {e}\n\
             \x20 %ss{e} = call float @llvm.fma.f32(float %sr{e}, float %scale, float %mf_{e})\n\
             \x20 %s{e} = select i1 %val{e}, float %ss{e}, float 0xC620000000000000\n"
        );
    }
    out.push_str(
        "  %m01 = call float @llvm.maxnum.f32(float %s0, float %s1)\n\
         \x20 %m23 = call float @llvm.maxnum.f32(float %s2, float %s3)\n\
         \x20 %m45 = call float @llvm.maxnum.f32(float %s4, float %s5)\n\
         \x20 %m67 = call float @llvm.maxnum.f32(float %s6, float %s7)\n\
         \x20 %m03 = call float @llvm.maxnum.f32(float %m01, float %m23)\n\
         \x20 %m47 = call float @llvm.maxnum.f32(float %m45, float %m67)\n\
         \x20 %mloc = call float @llvm.maxnum.f32(float %m03, float %m47)\n\
         \x20 %mloc_i = bitcast float %mloc to i32\n\
         \x20 %msw_i = call i32 @llvm.amdgcn.ds.swizzle(i32 %mloc_i, i32 16415)\n\
         \x20 %msw = bitcast i32 %msw_i to float\n\
         \x20 %mtile = call float @llvm.maxnum.f32(float %mloc, float %msw)\n\
         \x20 %m_new = call float @llvm.maxnum.f32(float %m_cur, float %mtile)\n\
         \x20 %mdiff = fsub float %m_cur, %m_new\n\
         \x20 %mdiff2 = fmul float %mdiff, 0x3FF7154760000000\n\
         \x20 %alpha_r = call float @llvm.exp2.f32(float %mdiff2)\n\
         \x20 %lc_pos = fcmp ogt float %l_cur, 0.0\n\
         \x20 %alpha_row = select i1 %lc_pos, float %alpha_r, float 0.0\n",
    );
    for e in 0..8u32 {
        let _ = write!(
            out,
            "  %sd{e} = fsub float %s{e}, %m_new\n\
             \x20 %sd2_{e} = fmul float %sd{e}, 0x3FF7154760000000\n\
             \x20 %pe_r{e} = call float @llvm.exp2.f32(float %sd2_{e})\n\
             \x20 %p{e} = select i1 %val{e}, float %pe_r{e}, float 0.0\n\
             \x20 %ph{e} = fptrunc float %p{e} to half\n"
        );
        if e == 0 {
            out.push_str("  %pfv0 = insertelement <8 x half> poison, half %ph0, i32 0\n");
        } else {
            let prev = e - 1;
            let dst = if e == 7 {
                "%pself8".to_owned()
            } else {
                format!("%pfv{e}")
            };
            let _ = writeln!(out, "  {dst} = insertelement <8 x half> %pfv{prev}, half %ph{e}, i32 {e}");
        }
    }
    if is_gfx12 {
        out.push_str("  %pfrag = bitcast <8 x half> %pself8 to <8 x half>\n");
    } else {
        out.push_str("  %psi4 = bitcast <8 x half> %pself8 to <4 x i32>\n");
        for w in 0..4u32 {
            let _ = write!(
                out,
                "  %psi_{w} = extractelement <4 x i32> %psi4, i32 {w}\n\
                 \x20 %psw_{w} = call i32 @llvm.amdgcn.ds.swizzle(i32 %psi_{w}, i32 16415)\n"
            );
            if w == 0 {
                out.push_str("  %pswv0 = insertelement <4 x i32> poison, i32 %psw_0, i32 0\n");
            } else {
                let prev = w - 1;
                let dst = if w == 3 {
                    "%pswiz4".to_owned()
                } else {
                    format!("%pswv{w}")
                };
                let _ = writeln!(out, "  {dst} = insertelement <4 x i32> %pswv{prev}, i32 %psw_{w}, i32 {w}");
            }
        }
        out.push_str(
            "  %pswiz8 = bitcast <4 x i32> %pswiz4 to <8 x half>\n\
             \x20 %peven8 = select i1 %lh_z, <8 x half> %pself8, <8 x half> %pswiz8\n\
             \x20 %podd8 = select i1 %lh_z, <8 x half> %pswiz8, <8 x half> %pself8\n\
             \x20 %pfrag = shufflevector <8 x half> %peven8, <8 x half> %podd8, <16 x i32> <i32 0, i32 8, i32 1, i32 9, i32 2, i32 10, i32 3, i32 11, i32 4, i32 12, i32 5, i32 13, i32 6, i32 14, i32 7, i32 15>\n",
        );
    }
    out.push_str(
        "  %l01 = fadd float %p0, %p1\n\
         \x20 %l23 = fadd float %p2, %p3\n\
         \x20 %l45 = fadd float %p4, %p5\n\
         \x20 %l67 = fadd float %p6, %p7\n\
         \x20 %l03 = fadd float %l01, %l23\n\
         \x20 %l47 = fadd float %l45, %l67\n\
         \x20 %lloc = fadd float %l03, %l47\n\
         \x20 %lloc_i = bitcast float %lloc to i32\n\
         \x20 %lsw_i = call i32 @llvm.amdgcn.ds.swizzle(i32 %lloc_i, i32 16415)\n\
         \x20 %lsw = bitcast i32 %lsw_i to float\n\
         \x20 %ltile = fadd float %lloc, %lsw\n\
         \x20 %l_new = call float @llvm.fma.f32(float %l_cur, float %alpha_row, float %ltile)\n\
         \x20 %av0 = insertelement <8 x float> poison, float %alpha_row, i32 0\n",
    );
    for e in 1..8u32 {
        let prev = e - 1;
        let dst = if e == 7 {
            "%avec".to_owned()
        } else {
            format!("%av{e}")
        };
        let _ = writeln!(out, "  {dst} = insertelement <8 x float> %av{prev}, float %alpha_row, i32 {e}");
    }
    for dt in 0..4u32 {
        let d_sub = dt * 16;
        let _ = write!(
            out,
            "  %os{dt} = fmul <8 x float> %oa{dt}, %avec\n\
             \x20 %vd0_{dt} = add i32 %dh64, {d_sub}\n\
             \x20 %vd{dt} = add i32 %vd0_{dt}, %l16\n\
             \x20 %vr{dt} = mul i32 %vd{dt}, 20\n\
             \x20 %vi{dt} = add i32 %vr{dt}, %lk\n\
             \x20 %vp{dt} = getelementptr inbounds half, ptr addrspace(3) @{name}.lds_vt, i32 %vi{dt}\n\
             \x20 %vf{dt} = load <{frag_lanes} x half>, ptr addrspace(3) %vp{dt}, align 8\n\
             \x20 %on{dt} = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16(<{frag_lanes} x half> %vf{dt}, <{frag_lanes} x half> %pfrag, <8 x float> %os{dt})\n\
             \x20 call void @llvm.amdgcn.sched.barrier(i32 0)\n"
        );
    }
    out.push_str(barrier);
    out.push_str(
        "  %kv0n = add i32 %kv0, 16\n\
         \x20 br label %kv_end\n\n\
         kv_end:\n\
         \x20 br label %kv_loop\n\n\
         epi:\n\
         \x20 br i1 %has_sinks, label %epi_sink, label %epi_nosink\n\n\
         epi_sink:\n\
         \x20 %sk_p = getelementptr inbounds float, ptr addrspace(1) %sinks, i64 %hq64\n\
         \x20 %sk_v = load float, ptr addrspace(1) %sk_p, align 4\n\
         \x20 %m_sk = call float @llvm.maxnum.f32(float %m_cur, float %sk_v)\n\
         \x20 %md_s = fsub float %m_cur, %m_sk\n\
         \x20 %md2_s = fmul float %md_s, 0x3FF7154760000000\n\
         \x20 %al_s_raw = call float @llvm.exp2.f32(float %md2_s)\n\
         \x20 %lc_e = fcmp ogt float %l_cur, 0.0\n\
         \x20 %al_s = select i1 %lc_e, float %al_s_raw, float 0.0\n\
         \x20 %sd_s = fsub float %sk_v, %m_sk\n\
         \x20 %sd2_s = fmul float %sd_s, 0x3FF7154760000000\n\
         \x20 %p_sk = call float @llvm.exp2.f32(float %sd2_s)\n\
         \x20 %l_sk = call float @llvm.fma.f32(float %l_cur, float %al_s, float %p_sk)\n\
         \x20 %inv_sk = fdiv float 1.0, %l_sk\n\
         \x20 %inv_row_sk = fmul float %al_s, %inv_sk\n\
         \x20 br label %epi_norm\n\n\
         epi_nosink:\n\
         \x20 %l_pos = fcmp ogt float %l_cur, 0.0\n\
         \x20 %inv_r = fdiv float 1.0, %l_cur\n\
         \x20 %inv_row_ns = select i1 %l_pos, float %inv_r, float 0.0\n\
         \x20 br label %epi_norm\n\n\
         epi_norm:\n\
         \x20 %inv_row = phi float [ %inv_row_sk, %epi_sink ], [ %inv_row_ns, %epi_nosink ]\n\
         \x20 %iv0 = insertelement <8 x float> poison, float %inv_row, i32 0\n",
    );
    for e in 1..8u32 {
        let prev = e - 1;
        let dst = if e == 7 {
            "%ivec".to_owned()
        } else {
            format!("%iv{e}")
        };
        let _ = writeln!(out, "  {dst} = insertelement <8 x float> %iv{prev}, float %inv_row, i32 {e}");
    }
    for dt in 0..4u32 {
        let _ = writeln!(out, "  %ofn{dt} = fmul <8 x float> %oa{dt}, %ivec");
    }
    // ggml permuted layout [D, nh_q, seq_q, batch]: O[((bz*seq_q + q_pos)*nh_q + hq)*d + c]
    out.push_str(
        "  %o_sq0 = add i64 %o_b0, %q_pos64\n\
         \x20 %o_qh0 = mul i64 %o_sq0, %nhq64\n\
         \x20 %o_qh1 = add i64 %o_qh0, %hq64\n\
         \x20 %orow_base = mul i64 %o_qh1, %d64\n",
    );
    let mut prev_lbl = String::new();
    let mut first = true;
    for dt in 0..4u32 {
        let d_sub = dt * 16;
        for e in 0..8u32 {
            let t = format!("wo{dt}_{e}");
            if !first {
                let _ = writeln!(out, "{prev_lbl}:");
            }
            first = false;
            let nxt = format!("wonx{dt}_{e}");
            let d_elem_off = if is_gfx12 { d_sub + e } else { d_sub + 2 * e };
            let _ = write!(
                out,
                "  %{t}_c0 = add i32 %dh64, %lrow_off\n\
                 \x20 %{t}_c = add i32 %{t}_c0, {d_elem_off}\n\
                 \x20 %{t}_cok = icmp ult i32 %{t}_c, %d\n\
                 \x20 %{t}_ok = and i1 %q_valid, %{t}_cok\n\
                 \x20 br i1 %{t}_ok, label %wost{t}, label %{nxt}\n\
                 wost{t}:\n\
                 \x20 %{t}_vf = extractelement <8 x float> %ofn{dt}, i32 {e}\n\
                 \x20 %{t}_c64 = zext i32 %{t}_c to i64\n\
                 \x20 %{t}_i = add i64 %orow_base, %{t}_c64\n\
                 \x20 %{t}_p = getelementptr inbounds float, ptr addrspace(1) %O, i64 %{t}_i\n\
                 \x20 store float %{t}_vf, ptr addrspace(1) %{t}_p, align 4\n\
                 \x20 br label %{nxt}\n"
            );
            prev_lbl = nxt;
        }
    }
    let _ = writeln!(out, "{prev_lbl}:\n  br label %exit\nexit:\n  ret void\n}}\n");
}

fn emit_wmma_prefill_kernel(
    out: &mut String,
    is_gfx12: bool,
    is_bf16: bool,
    bf16_abi: crate::tile::Bf16OperandAbi,
) {
    let name = if is_bf16 {
        FLASH_ATTN_MFMA_BF16
    } else {
        FLASH_ATTN_MFMA_F16
    };
    let frag_lanes = if is_gfx12 { 8u32 } else { 16u32 };
    let elem_ty = if is_bf16 { "i16" } else { "half" };
    let elem_zero = if is_bf16 { "0" } else { "0xH0000" };
    let use_bfloat = is_bf16 && bf16_abi == crate::tile::Bf16OperandAbi::Bfloat;
    let wmma_intr = if is_bf16 {
        "@llvm.amdgcn.wmma.f32.16x16x16.bf16"
    } else {
        "@llvm.amdgcn.wmma.f32.16x16x16.f16"
    };
    let wmma_elem_ty = if is_bf16 {
        match bf16_abi {
            crate::tile::Bf16OperandAbi::I16 => "i16",
            crate::tile::Bf16OperandAbi::Bfloat => "bfloat",
        }
    } else {
        "half"
    };
    let barrier = "  fence syncscope(\"workgroup\") release\n  call void @llvm.amdgcn.s.barrier()\n  \
                   fence syncscope(\"workgroup\") acquire\n";
    let _ = writeln!(
        out,
        "@{name}.lds_q = internal addrspace(3) global [4224 x {elem_ty}] undef, align 16\n\
         @{name}.lds_k = internal addrspace(3) global [2112 x {elem_ty}] undef, align 16\n\
         @{name}.lds_vt = internal addrspace(3) global [2560 x {elem_ty}] undef, align 16\n\n\
         define amdgpu_kernel void @{name}(ptr addrspace(1) %Q, ptr addrspace(1) %K, ptr addrspace(1) %V, \
         ptr addrspace(1) %O, i32 %nh_q, i32 %nh_kv, i32 %seq_q, i32 %seq_kv, i32 %d, float %scale, \
         i32 %causal, i32 %q_offset) #0 {{"
    );
    out.push_str(
        "entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %bx = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %hq = call i32 @llvm.amdgcn.workgroup.id.y()\n\
         \x20 %bz = call i32 @llvm.amdgcn.workgroup.id.z()\n\
         \x20 %sq_zero = icmp eq i32 %seq_q, 0\n\
         \x20 br i1 %sq_zero, label %exit, label %init\n\ninit:\n\
         \x20 %wave = lshr i32 %tid, 5\n\
         \x20 %lane = and i32 %tid, 31\n\
         \x20 %l16 = and i32 %lane, 15\n\
         \x20 %lh = lshr i32 %lane, 4\n\
         \x20 %q_half = and i32 %wave, 1\n\
         \x20 %d_half = lshr i32 %wave, 1\n\
         \x20 %qb_blk = shl i32 %bx, 5\n\
         \x20 %qh16 = shl i32 %q_half, 4\n\
         \x20 %dh64 = shl i32 %d_half, 6\n\
         \x20 %qb_wave = add i32 %qb_blk, %qh16\n\
         \x20 %q_pos = add i32 %qb_wave, %l16\n\
         \x20 %q_valid = icmp ult i32 %q_pos, %seq_q\n\
         \x20 %gqa_grp = udiv i32 %nh_q, %nh_kv\n\
         \x20 %hkv = udiv i32 %hq, %gqa_grp\n\
         \x20 %bz64 = zext i32 %bz to i64\n\
         \x20 %nhq64 = zext i32 %nh_q to i64\n\
         \x20 %nhkv64 = zext i32 %nh_kv to i64\n\
         \x20 %hq64 = zext i32 %hq to i64\n\
         \x20 %hkv64 = zext i32 %hkv to i64\n\
         \x20 %sq64 = zext i32 %seq_q to i64\n\
         \x20 %skv64 = zext i32 %seq_kv to i64\n\
         \x20 %d64 = zext i32 %d to i64\n\
         \x20 %q_bh0 = mul i64 %bz64, %nhq64\n\
         \x20 %q_bh1 = add i64 %q_bh0, %hq64\n\
         \x20 %q_bh2 = mul i64 %q_bh1, %sq64\n\
         \x20 %q_bh_base = mul i64 %q_bh2, %d64\n\
         \x20 %kv_bh0 = mul i64 %bz64, %nhkv64\n\
         \x20 %kv_bh1 = add i64 %kv_bh0, %hkv64\n\
         \x20 %kv_bh2 = mul i64 %kv_bh1, %skv64\n\
         \x20 %kv_bh_base = mul i64 %kv_bh2, %d64\n\
         \x20 %kvr0 = lshr i32 %tid, 4\n\
         \x20 %tid_m16 = and i32 %tid, 15\n\
         \x20 %dcol8 = shl i32 %tid_m16, 3\n\
         \x20 %dcol8_64 = zext i32 %dcol8 to i64\n\
         \x20 %q_pi = ptrtoint ptr addrspace(1) %Q to i64\n\
         \x20 %q_pm = and i64 %q_pi, 15\n\
         \x20 %q_pok = icmp eq i64 %q_pm, 0\n\
         \x20 %k_pi = ptrtoint ptr addrspace(1) %K to i64\n\
         \x20 %v_pi = ptrtoint ptr addrspace(1) %V to i64\n\
         \x20 %kv_por = or i64 %k_pi, %v_pi\n\
         \x20 %kv_pm = and i64 %kv_por, 15\n\
         \x20 %kv_pok = icmp eq i64 %kv_pm, 0\n\
         \x20 %d_is128 = icmp eq i32 %d, 128\n\
         \x20 %q_vec_cfg = and i1 %q_pok, %d_is128\n\
         \x20 %kv_vec_cfg = and i1 %kv_pok, %d_is128\n",
    );
    if is_gfx12 {
        out.push_str("  %lk = shl i32 %lh, 3\n  %lrow_off = shl i32 %lh, 3\n");
    } else {
        out.push_str("  %lk = add i32 0, 0\n  %lrow_off = add i32 %lh, 0\n");
    }

    // Cooperatively stage 32 Q rows (`qc = 0..4` chunks of 8 rows) into `@lds_q`.
    for qc in 0..4u32 {
        let roff = qc * 8;
        let tag = format!("qst{qc}");
        let _ = write!(
            out,
            "  %{tag}_lr = add i32 %kvr0, {roff}\n  \
             %{tag}_gr = add i32 %qb_blk, %{tag}_lr\n  \
             %{tag}_rok = icmp ult i32 %{tag}_gr, %seq_q\n  \
             %{tag}_gr64 = zext i32 %{tag}_gr to i64\n  \
             %{tag}_rld = mul i64 %{tag}_gr64, %d64\n  \
             %{tag}_rbase = add i64 %q_bh_base, %{tag}_rld\n  \
             %{tag}_vok = and i1 %q_vec_cfg, %{tag}_rok\n  \
             br i1 %{tag}_vok, label %{tag}_vec, label %{tag}_scl\n\
             {tag}_vec:\n  %{tag}_vi = add i64 %{tag}_rbase, %dcol8_64\n  \
             %{tag}_qp = getelementptr inbounds {elem_ty}, ptr addrspace(1) %Q, i64 %{tag}_vi\n  \
             %{tag}_qv8 = load <8 x {elem_ty}>, ptr addrspace(1) %{tag}_qp, align 16\n  \
             %{tag}_qvh0 = shufflevector <8 x {elem_ty}> %{tag}_qv8, <8 x {elem_ty}> poison, <4 x i32> <i32 0, i32 1, i32 2, i32 3>\n  \
             %{tag}_qvh1 = shufflevector <8 x {elem_ty}> %{tag}_qv8, <8 x {elem_ty}> poison, <4 x i32> <i32 4, i32 5, i32 6, i32 7>\n  \
             br label %{tag}_mrg\n\
             {tag}_scl:\n"
        );
        for e in 0..8u32 {
            let et = format!("{tag}_e{e}");
            let _ = write!(
                out,
                "  %{et}_d = add i32 %dcol8, {e}\n  \
                 %{et}_dok = icmp ult i32 %{et}_d, %d\n  \
                 %{et}_ok = and i1 %{tag}_rok, %{et}_dok\n  \
                 %{et}_d64 = zext i32 %{et}_d to i64\n  \
                 %{et}_i0 = add i64 %{tag}_rbase, %{et}_d64\n  \
                 %{et}_i = select i1 %{et}_ok, i64 %{et}_i0, i64 %q_bh_base\n  \
                 %{et}_qp = getelementptr inbounds {elem_ty}, ptr addrspace(1) %Q, i64 %{et}_i\n  \
                 %{et}_ql = load {elem_ty}, ptr addrspace(1) %{et}_qp, align 2\n  \
                 %{et}_qv = select i1 %{et}_ok, {elem_ty} %{et}_ql, {elem_ty} {elem_zero}\n"
            );
        }
        for half in 0..2u32 {
            let _ = writeln!(
                out,
                "  %{tag}_sq{half}_0 = insertelement <4 x {elem_ty}> poison, {elem_ty} %{tag}_e{}_qv, i32 0",
                4 * half
            );
            for lane in 1..4u32 {
                let prev_l = lane - 1;
                let dst = if lane == 3 {
                    format!("%{tag}_qsh{half}")
                } else {
                    format!("%{tag}_sq{half}_{lane}")
                };
                let _ = writeln!(
                    out,
                    "  {dst} = insertelement <4 x {elem_ty}> %{tag}_sq{half}_{prev_l}, {elem_ty} %{tag}_e{}_qv, i32 {lane}",
                    4 * half + lane
                );
            }
        }
        let _ = write!(
            out,
            "  br label %{tag}_mrg\n\
             {tag}_mrg:\n  %{tag}_qh0 = phi <4 x {elem_ty}> [ %{tag}_qvh0, %{tag}_vec ], [ %{tag}_qsh0, %{tag}_scl ]\n  \
             %{tag}_qh1 = phi <4 x {elem_ty}> [ %{tag}_qvh1, %{tag}_vec ], [ %{tag}_qsh1, %{tag}_scl ]\n  \
             %{tag}_qsr = mul i32 %{tag}_lr, 132\n  \
             %{tag}_qsi0 = add i32 %{tag}_qsr, %dcol8\n  \
             %{tag}_qsi1 = add i32 %{tag}_qsi0, 4\n  \
             %{tag}_qsp0 = getelementptr inbounds {elem_ty}, ptr addrspace(3) @{name}.lds_q, i32 %{tag}_qsi0\n  \
             %{tag}_qsp1 = getelementptr inbounds {elem_ty}, ptr addrspace(3) @{name}.lds_q, i32 %{tag}_qsi1\n  \
             store <4 x {elem_ty}> %{tag}_qh0, ptr addrspace(3) %{tag}_qsp0, align 8\n  \
             store <4 x {elem_ty}> %{tag}_qh1, ptr addrspace(3) %{tag}_qsp1, align 8\n"
        );
    }
    out.push_str(barrier);

    out.push_str(
        "  %is_causal = icmp ne i32 %causal, 0\n\
         \x20 %q_bmax_r = add i32 %qb_blk, 31\n\
         \x20 %sq_m1 = sub i32 %seq_q, 1\n\
         \x20 %q_bmax = call i32 @llvm.umin.i32(i32 %q_bmax_r, i32 %sq_m1)\n\
         \x20 %clim0 = add i32 %q_bmax, %q_offset\n\
         \x20 %clim1 = add i32 %clim0, 1\n\
         \x20 %clim = call i32 @llvm.umin.i32(i32 %seq_kv, i32 %clim1)\n\
         \x20 %kv_lim = select i1 %is_causal, i32 %clim, i32 %seq_kv\n\
         \x20 %q_lds_r = add i32 %qh16, %l16\n\
         \x20 %qr_base = mul i32 %q_lds_r, 132\n\
         \x20 %qr_idx0 = add i32 %qr_base, %lk\n\
         \x20 %kr_base = mul i32 %l16, 132\n\
         \x20 %kr_idx0 = add i32 %kr_base, %lk\n\
         \x20 %q_caus_max = add i32 %q_pos, %q_offset\n\
         \x20 %lh_z = icmp eq i32 %lh, 0\n\
         \x20 br label %q_done\nq_done:\n\
         \x20 br label %kv_loop\n\nkv_loop:\n\
         \x20 %kv0 = phi i32 [ 0, %q_done ], [ %kv0n, %kv_end ]\n\
         \x20 %m_cur = phi float [ 0xC620000000000000, %q_done ], [ %m_new, %kv_end ]\n\
         \x20 %l_cur = phi float [ 0.0, %q_done ], [ %l_new, %kv_end ]\n",
    );
    for dt in 0..4u32 {
        let _ = writeln!(
            out,
            "  %oa{dt} = phi <8 x float> [ zeroinitializer, %q_done ], [ %on{dt}, %kv_end ]"
        );
    }
    out.push_str(
        "  %kv_done = icmp uge i32 %kv0, %kv_lim\n\
         \x20 br i1 %kv_done, label %epi, label %kv_stage\n\nkv_stage:\n",
    );

    // Stage 16 KV rows (`c = 0, 1` of 8 rows) into `@lds_k` and transposed `@lds_vt`.
    for c in 0..2u32 {
        let roff = c * 8;
        let tag = format!("st{c}");
        let _ = write!(
            out,
            "  %{tag}_lr = add i32 %kvr0, {roff}\n  \
             %{tag}_gr = add i32 %kv0, %{tag}_lr\n  \
             %{tag}_rok = icmp ult i32 %{tag}_gr, %seq_kv\n  \
             %{tag}_gr64 = zext i32 %{tag}_gr to i64\n  \
             %{tag}_rld = mul i64 %{tag}_gr64, %d64\n  \
             %{tag}_rbase = add i64 %kv_bh_base, %{tag}_rld\n  \
             %{tag}_vok = and i1 %kv_vec_cfg, %{tag}_rok\n  \
             br i1 %{tag}_vok, label %{tag}_vec, label %{tag}_scl\n\
             {tag}_vec:\n  %{tag}_vi = add i64 %{tag}_rbase, %dcol8_64\n  \
             %{tag}_kp = getelementptr inbounds {elem_ty}, ptr addrspace(1) %K, i64 %{tag}_vi\n  \
             %{tag}_vp = getelementptr inbounds {elem_ty}, ptr addrspace(1) %V, i64 %{tag}_vi\n  \
             %{tag}_kv8 = load <8 x {elem_ty}>, ptr addrspace(1) %{tag}_kp, align 16\n  \
             %{tag}_vv8 = load <8 x {elem_ty}>, ptr addrspace(1) %{tag}_vp, align 16\n  \
             %{tag}_kvh0 = shufflevector <8 x {elem_ty}> %{tag}_kv8, <8 x {elem_ty}> poison, <4 x i32> <i32 0, i32 1, i32 2, i32 3>\n  \
             %{tag}_kvh1 = shufflevector <8 x {elem_ty}> %{tag}_kv8, <8 x {elem_ty}> poison, <4 x i32> <i32 4, i32 5, i32 6, i32 7>\n  \
             br label %{tag}_mrg\n\
             {tag}_scl:\n"
        );
        for e in 0..8u32 {
            let et = format!("{tag}_e{e}");
            let _ = write!(
                out,
                "  %{et}_d = add i32 %dcol8, {e}\n  \
                 %{et}_dok = icmp ult i32 %{et}_d, %d\n  \
                 %{et}_ok = and i1 %{tag}_rok, %{et}_dok\n  \
                 %{et}_d64 = zext i32 %{et}_d to i64\n  \
                 %{et}_i0 = add i64 %{tag}_rbase, %{et}_d64\n  \
                 %{et}_i = select i1 %{et}_ok, i64 %{et}_i0, i64 %kv_bh_base\n  \
                 %{et}_kp = getelementptr inbounds {elem_ty}, ptr addrspace(1) %K, i64 %{et}_i\n  \
                 %{et}_vp = getelementptr inbounds {elem_ty}, ptr addrspace(1) %V, i64 %{et}_i\n  \
                 %{et}_kl = load {elem_ty}, ptr addrspace(1) %{et}_kp, align 2\n  \
                 %{et}_vl = load {elem_ty}, ptr addrspace(1) %{et}_vp, align 2\n  \
                 %{et}_kv = select i1 %{et}_ok, {elem_ty} %{et}_kl, {elem_ty} {elem_zero}\n  \
                 %{et}_vv = select i1 %{et}_ok, {elem_ty} %{et}_vl, {elem_ty} {elem_zero}\n"
            );
        }
        for half in 0..2u32 {
            let _ = writeln!(
                out,
                "  %{tag}_sk{half}_0 = insertelement <4 x {elem_ty}> poison, {elem_ty} %{tag}_e{}_kv, i32 0",
                4 * half
            );
            for lane in 1..4u32 {
                let prev_l = lane - 1;
                let dst = if lane == 3 {
                    format!("%{tag}_ksh{half}")
                } else {
                    format!("%{tag}_sk{half}_{lane}")
                };
                let _ = writeln!(
                    out,
                    "  {dst} = insertelement <4 x {elem_ty}> %{tag}_sk{half}_{prev_l}, {elem_ty} %{tag}_e{}_kv, i32 {lane}",
                    4 * half + lane
                );
            }
        }
        out.push_str(&format!("  %{tag}_sv0 = insertelement <8 x {elem_ty}> poison, {elem_ty} %{tag}_e0_vv, i32 0\n"));
        for e in 1..8u32 {
            let prev_e = e - 1;
            let dst = if e == 7 {
                format!("%{tag}_sv8")
            } else {
                format!("%{tag}_sv{e}")
            };
            let _ = writeln!(
                out,
                "  {dst} = insertelement <8 x {elem_ty}> %{tag}_sv{prev_e}, {elem_ty} %{tag}_e{e}_vv, i32 {e}"
            );
        }
        let _ = write!(
            out,
            "  br label %{tag}_mrg\n\
             {tag}_mrg:\n  %{tag}_kh0 = phi <4 x {elem_ty}> [ %{tag}_kvh0, %{tag}_vec ], [ %{tag}_ksh0, %{tag}_scl ]\n  \
             %{tag}_kh1 = phi <4 x {elem_ty}> [ %{tag}_kvh1, %{tag}_vec ], [ %{tag}_ksh1, %{tag}_scl ]\n  \
             %{tag}_v8 = phi <8 x {elem_ty}> [ %{tag}_vv8, %{tag}_vec ], [ %{tag}_sv8, %{tag}_scl ]\n  \
             %{tag}_ksr = mul i32 %{tag}_lr, 132\n  \
             %{tag}_ksi0 = add i32 %{tag}_ksr, %dcol8\n  \
             %{tag}_ksi1 = add i32 %{tag}_ksi0, 4\n  \
             %{tag}_ksp0 = getelementptr inbounds {elem_ty}, ptr addrspace(3) @{name}.lds_k, i32 %{tag}_ksi0\n  \
             %{tag}_ksp1 = getelementptr inbounds {elem_ty}, ptr addrspace(3) @{name}.lds_k, i32 %{tag}_ksi1\n  \
             store <4 x {elem_ty}> %{tag}_kh0, ptr addrspace(3) %{tag}_ksp0, align 8\n  \
             store <4 x {elem_ty}> %{tag}_kh1, ptr addrspace(3) %{tag}_ksp1, align 8\n"
        );
        for e in 0..8u32 {
            let _ = write!(
                out,
                "  %{tag}_ve{e} = extractelement <8 x {elem_ty}> %{tag}_v8, i32 {e}\n  \
                 %{tag}_vd{e} = add i32 %dcol8, {e}\n  \
                 %{tag}_vdr{e} = mul i32 %{tag}_vd{e}, 20\n  \
                 %{tag}_vti{e} = add i32 %{tag}_vdr{e}, %{tag}_lr\n  \
                 %{tag}_vtp{e} = getelementptr inbounds {elem_ty}, ptr addrspace(3) @{name}.lds_vt, i32 %{tag}_vti{e}\n  \
                 store {elem_ty} %{tag}_ve{e}, ptr addrspace(3) %{tag}_vtp{e}, align 2\n"
            );
        }
    }
    out.push_str(barrier);

    // Step A: S^T = K @ Q^T via 8 WMMAs across head_dim <= 128.
    let mut st_cur = "zeroinitializer".to_owned();
    for dt in 0..8u32 {
        let d_sub = dt * 16;
        let _ = write!(
            out,
            "  %ki{dt} = add i32 %kr_idx0, {d_sub}\n  \
             %kp{dt} = getelementptr inbounds {elem_ty}, ptr addrspace(3) @{name}.lds_k, i32 %ki{dt}\n  \
             %kf{dt} = load <{frag_lanes} x {elem_ty}>, ptr addrspace(3) %kp{dt}, align 8\n  \
             %qi{dt} = add i32 %qr_idx0, {d_sub}\n  \
             %qp{dt} = getelementptr inbounds {elem_ty}, ptr addrspace(3) @{name}.lds_q, i32 %qi{dt}\n  \
             %qf{dt} = load <{frag_lanes} x {elem_ty}>, ptr addrspace(3) %qp{dt}, align 8\n"
        );
        if use_bfloat {
            let _ = write!(
                out,
                "  %kfb{dt} = bitcast <{frag_lanes} x i16> %kf{dt} to <{frag_lanes} x bfloat>\n  \
                 %qfb{dt} = bitcast <{frag_lanes} x i16> %qf{dt} to <{frag_lanes} x bfloat>\n  \
                 %st{dt} = call <8 x float> {wmma_intr}(<{frag_lanes} x {wmma_elem_ty}> %kfb{dt}, <{frag_lanes} x {wmma_elem_ty}> %qfb{dt}, <8 x float> {st_cur})\n"
            );
        } else {
            let _ = writeln!(
                out,
                "  %st{dt} = call <8 x float> {wmma_intr}(<{frag_lanes} x {wmma_elem_ty}> %kf{dt}, <{frag_lanes} x {wmma_elem_ty}> %qf{dt}, <8 x float> {st_cur})"
            );
        }
        st_cur = format!("%st{dt}");
    }

    // Step B: Online softmax across the 16 KV scores for query row `q_pos = qb_wave + l16`.
    for e in 0..8u32 {
        let kv_elem_off = if is_gfx12 { e } else { 2 * e };
        let _ = write!(
            out,
            "  %kvp{e}_0 = add i32 %kv0, %lrow_off\n  \
             %kvp{e} = add i32 %kvp{e}_0, {kv_elem_off}\n  \
             %kvi{e} = icmp ult i32 %kvp{e}, %seq_kv\n  \
             %cle{e} = icmp ule i32 %kvp{e}, %q_caus_max\n  \
             %cok{e} = select i1 %is_causal, i1 %cle{e}, i1 true\n  \
             %vq{e} = and i1 %q_valid, %kvi{e}\n  \
             %val{e} = and i1 %vq{e}, %cok{e}\n  \
             %sr{e} = extractelement <8 x float> %st7, i32 {e}\n  \
             %ss{e} = fmul float %sr{e}, %scale\n  \
             %s{e} = select i1 %val{e}, float %ss{e}, float 0xC620000000000000\n"
        );
    }
    out.push_str(
        "  %m01 = call float @llvm.maxnum.f32(float %s0, float %s1)\n\
         \x20 %m23 = call float @llvm.maxnum.f32(float %s2, float %s3)\n\
         \x20 %m45 = call float @llvm.maxnum.f32(float %s4, float %s5)\n\
         \x20 %m67 = call float @llvm.maxnum.f32(float %s6, float %s7)\n\
         \x20 %m03 = call float @llvm.maxnum.f32(float %m01, float %m23)\n\
         \x20 %m47 = call float @llvm.maxnum.f32(float %m45, float %m67)\n\
         \x20 %mloc = call float @llvm.maxnum.f32(float %m03, float %m47)\n\
         \x20 %mloc_i = bitcast float %mloc to i32\n\
         \x20 %msw_i = call i32 @llvm.amdgcn.ds.swizzle(i32 %mloc_i, i32 16415)\n\
         \x20 %msw = bitcast i32 %msw_i to float\n\
         \x20 %mtile = call float @llvm.maxnum.f32(float %mloc, float %msw)\n\
         \x20 %m_new = call float @llvm.maxnum.f32(float %m_cur, float %mtile)\n\
         \x20 %mdiff = fsub float %m_cur, %m_new\n\
         \x20 %mdiff2 = fmul float %mdiff, 0x3FF7154760000000\n\
         \x20 %alpha_row = call float @llvm.exp2.f32(float %mdiff2)\n",
    );
    for e in 0..8u32 {
        let cvt = if is_bf16 {
            format!("%ph{e} = call i16 @__amda_f32_to_bf16(float %p{e})")
        } else {
            format!("%ph{e} = fptrunc float %p{e} to half")
        };
        let _ = write!(
            out,
            "  %sd{e} = fsub float %s{e}, %m_new\n  \
             %sd2_{e} = fmul float %sd{e}, 0x3FF7154760000000\n  \
             %pe_r{e} = call float @llvm.exp2.f32(float %sd2_{e})\n  \
             %p{e} = select i1 %val{e}, float %pe_r{e}, float 0.0\n  \
             {cvt}\n"
        );
        if e == 0 {
            let _ = writeln!(
                out,
                "  %pfv0 = insertelement <8 x {elem_ty}> poison, {elem_ty} %ph0, i32 0"
            );
        } else {
            let prev = e - 1;
            let dst = if e == 7 {
                "%pself8".to_owned()
            } else {
                format!("%pfv{e}")
            };
            let _ = writeln!(
                out,
                "  {dst} = insertelement <8 x {elem_ty}> %pfv{prev}, {elem_ty} %ph{e}, i32 {e}"
            );
        }
    }
    if is_gfx12 {
        let _ = writeln!(
            out,
            "  %pfrag = bitcast <8 x {elem_ty}> %pself8 to <8 x {elem_ty}>"
        );
    } else {
        let _ = writeln!(out, "  %psi4 = bitcast <8 x {elem_ty}> %pself8 to <4 x i32>");
        for w in 0..4u32 {
            let _ = write!(
                out,
                "  %psi_{w} = extractelement <4 x i32> %psi4, i32 {w}\n  \
                 %psw_{w} = call i32 @llvm.amdgcn.ds.swizzle(i32 %psi_{w}, i32 16415)\n"
            );
            if w == 0 {
                out.push_str("  %pswv0 = insertelement <4 x i32> poison, i32 %psw_0, i32 0\n");
            } else {
                let prev = w - 1;
                let dst = if w == 3 {
                    "%pswiz4".to_owned()
                } else {
                    format!("%pswv{w}")
                };
                let _ = writeln!(
                    out,
                    "  {dst} = insertelement <4 x i32> %pswv{prev}, i32 %psw_{w}, i32 {w}"
                );
            }
        }
        let _ = write!(
            out,
            "  %pswiz8 = bitcast <4 x i32> %pswiz4 to <8 x {elem_ty}>\n\
             \x20 %peven8 = select i1 %lh_z, <8 x {elem_ty}> %pself8, <8 x {elem_ty}> %pswiz8\n\
             \x20 %podd8 = select i1 %lh_z, <8 x {elem_ty}> %pswiz8, <8 x {elem_ty}> %pself8\n\
             \x20 %pfrag = shufflevector <8 x {elem_ty}> %peven8, <8 x {elem_ty}> %podd8, <16 x i32> <i32 0, i32 8, i32 1, i32 9, i32 2, i32 10, i32 3, i32 11, i32 4, i32 12, i32 5, i32 13, i32 6, i32 14, i32 7, i32 15>\n"
        );
    }
    out.push_str(
        "  %l01 = fadd float %p0, %p1\n\
         \x20 %l23 = fadd float %p2, %p3\n\
         \x20 %l45 = fadd float %p4, %p5\n\
         \x20 %l67 = fadd float %p6, %p7\n\
         \x20 %l03 = fadd float %l01, %l23\n\
         \x20 %l47 = fadd float %l45, %l67\n\
         \x20 %lloc = fadd float %l03, %l47\n\
         \x20 %lloc_i = bitcast float %lloc to i32\n\
         \x20 %lsw_i = call i32 @llvm.amdgcn.ds.swizzle(i32 %lloc_i, i32 16415)\n\
         \x20 %lsw = bitcast i32 %lsw_i to float\n\
         \x20 %ltile = fadd float %lloc, %lsw\n\
         \x20 %l_new = call float @llvm.fma.f32(float %l_cur, float %alpha_row, float %ltile)\n",
    );
    out.push_str("  %av0 = insertelement <8 x float> poison, float %alpha_row, i32 0\n");
    for e in 1..8u32 {
        let prev = e - 1;
        let dst = if e == 7 {
            "%avec".to_owned()
        } else {
            format!("%av{e}")
        };
        let _ = writeln!(
            out,
            "  {dst} = insertelement <8 x float> %av{prev}, float %alpha_row, i32 {e}"
        );
    }

    // Step C: O^T[d, q] = alpha_row * O^T[d, q] + V^T[d, kv] @ P^T[kv, q] for this wave's 4 `dt` slices.
    if use_bfloat {
        let _ = writeln!(
            out,
            "  %pfrag_b = bitcast <{frag_lanes} x i16> %pfrag to <{frag_lanes} x bfloat>"
        );
    }
    for dt in 0..4u32 {
        let d_sub = dt * 16;
        let _ = write!(
            out,
            "  %os{dt} = fmul <8 x float> %oa{dt}, %avec\n  \
             %vd0_{dt} = add i32 %dh64, {d_sub}\n  \
             %vd{dt} = add i32 %vd0_{dt}, %l16\n  \
             %vr{dt} = mul i32 %vd{dt}, 20\n  \
             %vi{dt} = add i32 %vr{dt}, %lk\n  \
             %vp{dt} = getelementptr inbounds {elem_ty}, ptr addrspace(3) @{name}.lds_vt, i32 %vi{dt}\n  \
             %vf{dt} = load <{frag_lanes} x {elem_ty}>, ptr addrspace(3) %vp{dt}, align 8\n"
        );
        if use_bfloat {
            let _ = write!(
                out,
                "  %vfb{dt} = bitcast <{frag_lanes} x i16> %vf{dt} to <{frag_lanes} x bfloat>\n  \
                 %on{dt} = call <8 x float> {wmma_intr}(<{frag_lanes} x {wmma_elem_ty}> %vfb{dt}, <{frag_lanes} x {wmma_elem_ty}> %pfrag_b, <8 x float> %os{dt})\n"
            );
        } else {
            let _ = writeln!(
                out,
                "  %on{dt} = call <8 x float> {wmma_intr}(<{frag_lanes} x {wmma_elem_ty}> %vf{dt}, <{frag_lanes} x {wmma_elem_ty}> %pfrag, <8 x float> %os{dt})"
            );
        }
    }
    out.push_str(barrier);
    out.push_str("  %kv0n = add i32 %kv0, 16\n  br label %kv_end\nkv_end:\n  br label %kv_loop\n\nepi:\n");
    out.push_str(
        "  %l_pos = fcmp ogt float %l_cur, 0.0\n\
         \x20 %inv_r = fdiv float 1.0, %l_cur\n\
         \x20 %inv_row = select i1 %l_pos, float %inv_r, float 0.0\n\
         \x20 %iv0 = insertelement <8 x float> poison, float %inv_row, i32 0\n",
    );
    for e in 1..8u32 {
        let prev = e - 1;
        let dst = if e == 7 {
            "%ivec".to_owned()
        } else {
            format!("%iv{e}")
        };
        let _ = writeln!(
            out,
            "  {dst} = insertelement <8 x float> %iv{prev}, float %inv_row, i32 {e}"
        );
    }
    for dt in 0..4u32 {
        let _ = writeln!(out, "  %ofn{dt} = fmul <8 x float> %oa{dt}, %ivec");
    }
    out.push_str("  %qp64 = zext i32 %q_pos to i64\n  %qro = mul i64 %qp64, %d64\n  %orow_base = add i64 %q_bh_base, %qro\n");
    let mut prev_lbl = String::new();
    let mut first = true;
    for dt in 0..4u32 {
        let d_sub = dt * 16;
        for e in 0..8u32 {
            let t = format!("o{dt}_{e}");
            if !first {
                let _ = writeln!(out, "{prev_lbl}:");
            }
            first = false;
            let nxt = format!("onx{dt}_{e}");
            let d_elem_off = if is_gfx12 { d_sub + e } else { d_sub + 2 * e };
            let _ = write!(
                out,
                "  %{t}_c0 = add i32 %dh64, %lrow_off\n  \
                 %{t}_c = add i32 %{t}_c0, {d_elem_off}\n  \
                 %{t}_cok = icmp ult i32 %{t}_c, %d\n  \
                 %{t}_ok = and i1 %q_valid, %{t}_cok\n  \
                 br i1 %{t}_ok, label %ost{t}, label %{nxt}\n\
                 ost{t}:\n  %{t}_vf = extractelement <8 x float> %ofn{dt}, i32 {e}\n  \
                 {}  \
                 %{t}_c64 = zext i32 %{t}_c to i64\n  \
                 %{t}_i = add i64 %orow_base, %{t}_c64\n  \
                 %{t}_p = getelementptr inbounds {elem_ty}, ptr addrspace(1) %O, i64 %{t}_i\n  \
                 store {elem_ty} %{t}_vh, ptr addrspace(1) %{t}_p, align 2\n  \
                 br label %{nxt}\n",
                if is_bf16 {
                    format!("%{t}_vh = call i16 @__amda_f32_to_bf16(float %{t}_vf)\n")
                } else {
                    format!("%{t}_vh = fptrunc float %{t}_vf to half\n")
                }
            );
            prev_lbl = nxt;
        }
    }
    let _ = writeln!(out, "{prev_lbl}:\n  br label %exit\nexit:\n  ret void\n}}\n");
}

fn emit_split_decode_kernel(out: &mut String, bf16: bool) {
    let (name, elem) = if bf16 {
        (FLASH_ATTN_DECODE_BF16, "i16")
    } else {
        (FLASH_ATTN_DECODE_F16, "half")
    };
    // Storage and final rounding vary by dtype. The dot product, online
    // softmax and cross-group reduction all accumulate in FP32.
    let widen = |value: &str, e: u32| {
        if bf16 {
            format!("call float @__amda_bf16_to_f32(i16 %{value}{e})")
        } else {
            format!("fpext half %{value}{e} to float")
        }
    };
    let barrier = "  fence syncscope(\"workgroup\") release\n  call void @llvm.amdgcn.s.barrier()\n  \
                   fence syncscope(\"workgroup\") acquire\n";
    let _ = writeln!(
        out,
        "@{name}.lds_m = internal addrspace(3) global [16 x float] undef, align 16\n\
         @{name}.lds_l = internal addrspace(3) global [16 x float] undef, align 16\n\
         @{name}.lds_o = internal addrspace(3) global [2048 x float] undef, align 16\n\n\
         define amdgpu_kernel void @{name}(ptr addrspace(1) %Q, ptr addrspace(1) %K, ptr addrspace(1) %V, \
         ptr addrspace(1) %O, i32 %nh_q, i32 %nh_kv, i32 %seq_q, i32 %seq_kv, i32 %d, float %scale, \
         i32 %causal, i32 %q_offset) #1 {{"
    );
    out.push_str(
        "entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %q_pos = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %hq = call i32 @llvm.amdgcn.workgroup.id.y()\n\
         \x20 %bz = call i32 @llvm.amdgcn.workgroup.id.z()\n\
         \x20 %q_oob = icmp uge i32 %q_pos, %seq_q\n\
         \x20 br i1 %q_oob, label %exit, label %init\n\ninit:\n\
         \x20 %grp = lshr i32 %tid, 4\n\
         \x20 %dlane = and i32 %tid, 15\n\
         \x20 %dbase = shl i32 %dlane, 3\n\
         \x20 %dbase64 = zext i32 %dbase to i64\n\
         \x20 %gqa_grp = udiv i32 %nh_q, %nh_kv\n\
         \x20 %hkv = udiv i32 %hq, %gqa_grp\n\
         \x20 %bz64 = zext i32 %bz to i64\n\
         \x20 %nhq64 = zext i32 %nh_q to i64\n\
         \x20 %nhkv64 = zext i32 %nh_kv to i64\n\
         \x20 %hq64 = zext i32 %hq to i64\n\
         \x20 %hkv64 = zext i32 %hkv to i64\n\
         \x20 %sq64 = zext i32 %seq_q to i64\n\
         \x20 %skv64 = zext i32 %seq_kv to i64\n\
         \x20 %d64 = zext i32 %d to i64\n\
         \x20 %q_bh0 = mul i64 %bz64, %nhq64\n\
         \x20 %q_bh1 = add i64 %q_bh0, %hq64\n\
         \x20 %q_bh2 = mul i64 %q_bh1, %sq64\n\
         \x20 %q_bh_base = mul i64 %q_bh2, %d64\n\
         \x20 %kv_bh0 = mul i64 %bz64, %nhkv64\n\
         \x20 %kv_bh1 = add i64 %kv_bh0, %hkv64\n\
         \x20 %kv_bh2 = mul i64 %kv_bh1, %skv64\n\
         \x20 %kv_bh_base = mul i64 %kv_bh2, %d64\n\
         \x20 %qp64 = zext i32 %q_pos to i64\n\
         \x20 %qro = mul i64 %qp64, %d64\n\
         \x20 %qr_base = add i64 %q_bh_base, %qro\n",
    );
    for e in 0..8u32 {
        let ql_fp = widen("ql_", e);
        let _ = write!(
            out,
            "  %qd{e} = add i32 %dbase, {e}\n  \
             %qdok{e} = icmp ult i32 %qd{e}, %d\n  \
             %qd64_{e} = zext i32 %qd{e} to i64\n  \
             %qi0_{e} = add i64 %qr_base, %qd64_{e}\n  \
             %qi_{e} = select i1 %qdok{e}, i64 %qi0_{e}, i64 %q_bh_base\n  \
             %qp_{e} = getelementptr inbounds {elem}, ptr addrspace(1) %Q, i64 %qi_{e}\n  \
             %ql_{e} = load {elem}, ptr addrspace(1) %qp_{e}, align 2\n  \
             %qhf_{e} = {ql_fp}\n  \
             %qf_{e} = select i1 %qdok{e}, float %qhf_{e}, float 0.0\n"
        );
    }
    out.push_str(
        "  %k_pi = ptrtoint ptr addrspace(1) %K to i64\n\
         \x20 %v_pi = ptrtoint ptr addrspace(1) %V to i64\n\
         \x20 %kv_por = or i64 %k_pi, %v_pi\n\
         \x20 %kv_pm = and i64 %kv_por, 15\n\
         \x20 %kv_pok = icmp eq i64 %kv_pm, 0\n\
         \x20 %d_is128 = icmp eq i32 %d, 128\n\
         \x20 %vec_cfg = and i1 %kv_pok, %d_is128\n\
         \x20 %is_causal = icmp ne i32 %causal, 0\n\
         \x20 %clim0 = add i32 %q_pos, %q_offset\n\
         \x20 %clim1 = add i32 %clim0, 1\n\
         \x20 %clim = call i32 @llvm.umin.i32(i32 %seq_kv, i32 %clim1)\n\
         \x20 %kv_lim = select i1 %is_causal, i32 %clim, i32 %seq_kv\n\
         \x20 br label %kv_loop\n\nkv_loop:\n\
         \x20 %kv = phi i32 [ %grp, %init ], [ %kvn, %kv_mrg ]\n\
         \x20 %mg = phi float [ 0xC620000000000000, %init ], [ %mg_n, %kv_mrg ]\n\
         \x20 %lg = phi float [ 0.0, %init ], [ %lg_n, %kv_mrg ]\n",
    );
    for e in 0..8u32 {
        let _ = writeln!(out, "  %og{e} = phi float [ 0.0, %init ], [ %og_n{e}, %kv_mrg ]");
    }
    let _ = write!(
        out,
        "  %kv_cont = icmp ult i32 %kv, %kv_lim\n\
         \x20 br i1 %kv_cont, label %kv_body, label %lds_red\n\nkv_body:\n\
         \x20 %kv64 = zext i32 %kv to i64\n\
         \x20 %kvro = mul i64 %kv64, %d64\n\
         \x20 %kvr_base = add i64 %kv_bh_base, %kvro\n\
         \x20 br i1 %vec_cfg, label %kv_vec, label %kv_scl\n\nkv_vec:\n\
         \x20 %kvi_v = add i64 %kvr_base, %dbase64\n\
         \x20 %kp_v = getelementptr inbounds {elem}, ptr addrspace(1) %K, i64 %kvi_v\n\
         \x20 %vp_v = getelementptr inbounds {elem}, ptr addrspace(1) %V, i64 %kvi_v\n\
         \x20 %kv8 = load <8 x {elem}>, ptr addrspace(1) %kp_v, align 16\n\
         \x20 %vv8 = load <8 x {elem}>, ptr addrspace(1) %vp_v, align 16\n",
    );
    for e in 0..8u32 {
        let kvefp = widen("kve", e);
        let vvefp = widen("vve", e);
        let _ = write!(
            out,
            "  %kve{e} = extractelement <8 x {elem}> %kv8, i32 {e}\n  \
             %kf_v{e} = {kvefp}\n  \
             %vve{e} = extractelement <8 x {elem}> %vv8, i32 {e}\n  \
             %vf_v{e} = {vvefp}\n"
        );
    }
    out.push_str("  br label %kv_dot\n\nkv_scl:\n");
    for e in 0..8u32 {
        let ksl_fp = widen("ksl_", e);
        let vsl_fp = widen("vsl_", e);
        let _ = write!(
            out,
            "  %ksi0_{e} = add i64 %kvr_base, %qd64_{e}\n  \
             %ksi_{e} = select i1 %qdok{e}, i64 %ksi0_{e}, i64 %kv_bh_base\n  \
             %ksp_{e} = getelementptr inbounds {elem}, ptr addrspace(1) %K, i64 %ksi_{e}\n  \
             %vsp_{e} = getelementptr inbounds {elem}, ptr addrspace(1) %V, i64 %ksi_{e}\n  \
             %ksl_{e} = load {elem}, ptr addrspace(1) %ksp_{e}, align 2\n  \
             %vsl_{e} = load {elem}, ptr addrspace(1) %vsp_{e}, align 2\n  \
             %ksf0_{e} = {ksl_fp}\n  \
             %vsf0_{e} = {vsl_fp}\n  \
             %kf_s{e} = select i1 %qdok{e}, float %ksf0_{e}, float 0.0\n  \
             %vf_s{e} = select i1 %qdok{e}, float %vsf0_{e}, float 0.0\n"
        );
    }
    out.push_str("  br label %kv_dot\n\nkv_dot:\n");
    for e in 0..8u32 {
        let _ = write!(
            out,
            "  %kf{e} = phi float [ %kf_v{e}, %kv_vec ], [ %kf_s{e}, %kv_scl ]\n  \
             %vf{e} = phi float [ %vf_v{e}, %kv_vec ], [ %vf_s{e}, %kv_scl ]\n"
        );
    }
    let mut dcur = "0.0".to_owned();
    for e in 0..8u32 {
        let _ = writeln!(
            out,
            "  %dp{e} = call float @llvm.fma.f32(float %qf_{e}, float %kf{e}, float {dcur})"
        );
        dcur = format!("%dp{e}");
    }
    let mut rcur = dcur;
    for (step, mask) in [(8, 8223), (4, 4127), (2, 2079), (1, 1055)] {
        let _ = write!(
            out,
            "  %dri_{step} = bitcast float {rcur} to i32\n  \
             %dsw_{step} = call i32 @llvm.amdgcn.ds.swizzle(i32 %dri_{step}, i32 {mask})\n  \
             %drf_{step} = bitcast i32 %dsw_{step} to float\n  \
             %drs_{step} = fadd float {rcur}, %drf_{step}\n"
        );
        rcur = format!("%drs_{step}");
    }
    let _ = write!(
        out,
        "  %score = fmul float {rcur}, %scale\n  \
         %mg_n = call float @llvm.maxnum.f32(float %mg, float %score)\n  \
         %mdiff = fsub float %mg, %mg_n\n  \
         %mdiff2 = fmul float %mdiff, 0x3FF7154760000000\n  \
         %alpha = call float @llvm.exp2.f32(float %mdiff2)\n  \
         %sdiff = fsub float %score, %mg_n\n  \
         %sdiff2 = fmul float %sdiff, 0x3FF7154760000000\n  \
         %p = call float @llvm.exp2.f32(float %sdiff2)\n  \
         %lg_n = call float @llvm.fma.f32(float %lg, float %alpha, float %p)\n"
    );
    for e in 0..8u32 {
        let _ = write!(
            out,
            "  %os{e} = fmul float %og{e}, %alpha\n  \
             %og_n{e} = call float @llvm.fma.f32(float %p, float %vf{e}, float %os{e})\n"
        );
    }
    out.push_str(
        "  %kvn = add i32 %kv, 16\n  br label %kv_mrg\nkv_mrg:\n  br label %kv_loop\n\nlds_red:\n\
         \x20 %g128 = shl i32 %grp, 7\n\
         \x20 %oi_base = add i32 %g128, %dbase\n",
    );
    for e in 0..8u32 {
        let _ = write!(
            out,
            "  %loi{e} = add i32 %oi_base, {e}\n  \
             %lop{e} = getelementptr inbounds float, ptr addrspace(3) @{name}.lds_o, i32 %loi{e}\n  \
             store float %og{e}, ptr addrspace(3) %lop{e}, align 4\n"
        );
    }
    let _ = write!(
        out,
        "  %dl_z = icmp eq i32 %dlane, 0\n  \
         br i1 %dl_z, label %ml_wr, label %ml_sync\n\
         ml_wr:\n  %mp = getelementptr inbounds float, ptr addrspace(3) @{name}.lds_m, i32 %grp\n  \
         %lp = getelementptr inbounds float, ptr addrspace(3) @{name}.lds_l, i32 %grp\n  \
         store float %mg, ptr addrspace(3) %mp, align 4\n  \
         store float %lg, ptr addrspace(3) %lp, align 4\n  \
         br label %ml_sync\n\
         ml_sync:\n"
    );
    out.push_str(barrier);
    let _ = write!(
        out,
        "  %is_g0 = icmp eq i32 %grp, 0\n  \
         br i1 %is_g0, label %comb, label %exit\n\ncomb:\n"
    );
    let mut m_acc = "0xC620000000000000".to_owned();
    for g in 0..16u32 {
        let _ = write!(
            out,
            "  %cmp{g} = getelementptr inbounds float, ptr addrspace(3) @{name}.lds_m, i32 {g}\n  \
             %cmv{g} = load float, ptr addrspace(3) %cmp{g}, align 4\n  \
             %clp{g} = getelementptr inbounds float, ptr addrspace(3) @{name}.lds_l, i32 {g}\n  \
             %clv{g} = load float, ptr addrspace(3) %clp{g}, align 4\n  \
             %cmm{g} = call float @llvm.maxnum.f32(float {m_acc}, float %cmv{g})\n"
        );
        m_acc = format!("%cmm{g}");
    }
    let mut l_tot = "0.0".to_owned();
    let mut o_tot: [String; 8] = core::array::from_fn(|_| "0.0".to_owned());
    for g in 0..16u32 {
        let g_off = g * 128;
        let _ = write!(
            out,
            "  %lpos{g} = fcmp ogt float %clv{g}, 0.0\n  \
             %wdf{g} = fsub float %cmv{g}, %cmm15\n  \
             %wdf2_{g} = fmul float %wdf{g}, 0x3FF7154760000000\n  \
             %we{g} = call float @llvm.exp2.f32(float %wdf2_{g})\n  \
             %wg{g} = select i1 %lpos{g}, float %we{g}, float 0.0\n  \
             %lt{g} = call float @llvm.fma.f32(float %clv{g}, float %wg{g}, float {l_tot})\n"
        );
        l_tot = format!("%lt{g}");
        for (e, ot) in o_tot.iter_mut().enumerate() {
            let _ = write!(
                out,
                "  %coi{g}_{e} = add i32 %dbase, {}\n  \
                 %cop{g}_{e} = getelementptr inbounds float, ptr addrspace(3) @{name}.lds_o, i32 %coi{g}_{e}\n  \
                 %cov{g}_{e} = load float, ptr addrspace(3) %cop{g}_{e}, align 4\n  \
                 %cot{g}_{e} = call float @llvm.fma.f32(float %cov{g}_{e}, float %wg{g}, float {ot})\n",
                g_off + (e as u32)
            );
            *ot = format!("%cot{g}_{e}");
        }
    }
    out.push_str(
        "  %lt_pos = fcmp ogt float %lt15, 0.0\n\
         \x20 %inv_r = fdiv float 1.0, %lt15\n\
         \x20 %inv_l = select i1 %lt_pos, float %inv_r, float 0.0\n",
    );
    let mut prev_lbl = "comb".to_owned();
    for (e, ot) in o_tot.iter().enumerate() {
        if e > 0 {
            let _ = writeln!(out, "{prev_lbl}:");
        }
        let narrow = if bf16 {
            format!("call i16 @__amda_f32_to_bf16(float %cfv{e})")
        } else {
            format!("fptrunc float %cfv{e} to half")
        };
        let nxt = if e == 7 { "exit".to_owned() } else { format!("cnx{e}") };
        let _ = write!(
            out,
            "  br i1 %qdok{e}, label %cst{e}, label %{nxt}\n\
             cst{e}:\n  %cfv{e} = fmul float {ot}, %inv_l\n  \
             %cfh{e} = {narrow}\n  \
             %co_p{e} = getelementptr inbounds {elem}, ptr addrspace(1) %O, i64 %qi0_{e}\n  \
             store {elem} %cfh{e}, ptr addrspace(1) %co_p{e}, align 2\n  \
             br label %{nxt}\n"
        );
        prev_lbl = nxt;
    }
    out.push_str("exit:\n  ret void\n}\n\n");
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::validate_llvm_ir;

    #[test]
    fn flash_attn_module_emits_valid_cdna_and_rdna_wmma_llvm_ir() {
        let ir_1030 =
            emit_flash_attn_module_llvm_ir(IsaTarget::Gfx1030).expect("gfx1030 flash attn");
        assert!(ir_1030.contains(&format!("define amdgpu_kernel void @{GGML_FATTN_F16}(")));
        assert!(ir_1030.contains(&format!("define amdgpu_kernel void @{FLASH_ATTN_DECODE_F16}(")));
        assert!(!ir_1030.contains(&format!("define amdgpu_kernel void @{FLASH_ATTN_MFMA_F16}(")));
        assert!(!ir_1030.contains(&format!("define amdgpu_kernel void @{GGML_FATTN_WMMA_F16}(")));
        let ir = emit_flash_attn_module_llvm_ir(IsaTarget::Gfx942).expect("gfx942 flash attn");
        assert!(ir.contains(&format!("define amdgpu_kernel void @{FLASH_ATTN_MFMA_F16}(")));
        assert!(ir.contains(&format!("define amdgpu_kernel void @{FLASH_ATTN_MFMA_F16_BR64}(")));
        assert!(ir.contains(&format!("define amdgpu_kernel void @{FLASH_ATTN_MFMA_BF16}(")));
        assert!(ir.contains(&format!("define amdgpu_kernel void @{FLASH_ATTN_PAGED_F16}(")));
        assert!(ir.contains(&format!("define amdgpu_kernel void @{FLASH_ATTN_MFMA_F16_SPLITKV}(")));
        assert!(ir.contains(&format!("define amdgpu_kernel void @{FLASH_ATTN_MFMA_BF16_SPLITKV}(")));
        assert!(ir.contains(&format!("define amdgpu_kernel void @{FLASH_ATTN_SPLITKV_REDUCE}(")));
        assert!(ir.contains(&format!("define amdgpu_kernel void @{GGML_FATTN_MFMA_F16}(")));
        assert!(ir.contains(&format!("define amdgpu_kernel void @{GGML_FATTN_MFMA_F16_D256}(")));
        assert!(ir.contains(&format!("define amdgpu_kernel void @{FLASH_ATTN_DECODE_F16}(")));
        assert!(ir.contains("@llvm.amdgcn.mfma.f32.16x16x16f16"));
        assert!(ir.contains("@llvm.amdgcn.mfma.f32.16x16x16bf16.1k"));
        assert!(ir.contains("@llvm.amdgcn.ds.bpermute"));
        validate_llvm_ir(&ir).expect("flash attn LLVM IR validates");

        let metas = flash_attn_module_kernel_metadata_list();
        assert_eq!(metas.len(), 11);
        assert_eq!(metas[10].name, GGML_FATTN_F16);
        assert_eq!(metas[10].kernarg_segment_size, GGML_FATTN_KERNARG_BYTES);
        assert_eq!(metas[10].group_segment_fixed_size, GGML_FATTN_F16_LDS_BYTES);
        assert_eq!(metas[0].kernarg_segment_size, FLASH_ATTN_KERNARG_BYTES);
        assert_eq!(metas[0].group_segment_fixed_size, FLASH_ATTN_M8_BR128_LDS_BYTES);
        assert_eq!(metas[0].max_flat_workgroup_size, FLASH_ATTN_M8_BR128_THREADS);
        assert_eq!(metas[1].group_segment_fixed_size, FLASH_ATTN_DECODE_LDS_BYTES);
        assert_eq!(metas[2].name, GGML_FATTN_MFMA_F16);
        assert_eq!(metas[2].kernarg_segment_size, GGML_FATTN_KERNARG_BYTES);
        assert_eq!(metas[2].group_segment_fixed_size, GGML_FATTN_MFMA_LDS_BYTES);
        assert_eq!(metas[3].name, GGML_FATTN_MFMA_F16_D256);
        assert_eq!(metas[3].kernarg_segment_size, GGML_FATTN_KERNARG_BYTES);
        assert_eq!(metas[3].group_segment_fixed_size, GGML_FATTN_MFMA_D256_LDS_BYTES);
        assert_eq!(metas[4].name, FLASH_ATTN_MFMA_F16_BR64);
        assert_eq!(metas[5].name, FLASH_ATTN_MFMA_BF16);
        assert_eq!(metas[5].group_segment_fixed_size, FLASH_ATTN_M8_BR128_LDS_BYTES);
        assert_eq!(metas[5].max_flat_workgroup_size, FLASH_ATTN_M8_BR128_THREADS);
        assert_eq!(metas[6].name, FLASH_ATTN_PAGED_F16);
        assert_eq!(metas[6].kernarg_segment_size, FLASH_ATTN_PAGED_KERNARG_BYTES);
        assert_eq!(metas[7].name, FLASH_ATTN_MFMA_F16_SPLITKV);
        assert_eq!(metas[7].kernarg_segment_size, FLASH_ATTN_SPLITKV_KERNARG_BYTES);
        assert_eq!(metas[8].name, FLASH_ATTN_MFMA_BF16_SPLITKV);
        assert_eq!(metas[9].name, FLASH_ATTN_SPLITKV_REDUCE);
        assert_eq!(metas[9].kernarg_segment_size, FLASH_ATTN_SPLITKV_REDUCE_KERNARG_BYTES);
        assert_eq!(metas[9].group_segment_fixed_size, 0);

        for target in [IsaTarget::Gfx1100, IsaTarget::Gfx1151, IsaTarget::Gfx1201] {
            for abi in [
                crate::tile::Bf16OperandAbi::I16,
                crate::tile::Bf16OperandAbi::Bfloat,
            ] {
                let w_ir = emit_flash_attn_module_llvm_ir_for_abi(target, Some(abi))
                    .expect("rdna flash attn");
                assert!(w_ir.contains(&format!("define amdgpu_kernel void @{FLASH_ATTN_MFMA_F16}(")));
                assert!(w_ir.contains(&format!("define amdgpu_kernel void @{FLASH_ATTN_MFMA_BF16}(")));
                assert!(w_ir.contains(&format!("define amdgpu_kernel void @{FLASH_ATTN_DECODE_F16}(")));
                assert!(w_ir.contains("@llvm.amdgcn.wmma.f32.16x16x16.f16"));
                assert!(w_ir.contains("@llvm.amdgcn.wmma.f32.16x16x16.bf16"));
                let frag = if target.is_gfx12_family() { 8 } else { 16 };
                let bf_elem = match abi {
                    crate::tile::Bf16OperandAbi::I16 => "i16",
                    crate::tile::Bf16OperandAbi::Bfloat => "bfloat",
                };
                assert!(w_ir.contains(&format!(
                    "declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.bf16(<{frag} x {bf_elem}>, <{frag} x {bf_elem}>, <8 x float>)"
                )));
                assert!(w_ir.contains("+wavefrontsize32,-wavefrontsize64"));
                validate_llvm_ir(&w_ir).expect("rdna flash attn LLVM IR validates");
            }
            let w_metas = flash_attn_module_kernel_metadata_list_for_target(target);
            if target == IsaTarget::Gfx1201 {
                assert_eq!(w_metas.len(), 7);
                assert_eq!(w_metas[3].name, FLASH_ATTN_DECODE_BF16);
                assert_eq!(w_metas[3].args, w_metas[1].args);
                assert_eq!(w_metas[3].max_flat_workgroup_size, FLASH_ATTN_DECODE_THREADS);
            } else {
                assert_eq!(w_metas.len(), 6);
            }
            assert_eq!(w_metas[0].name, FLASH_ATTN_MFMA_F16);
            assert_eq!(w_metas[0].wavefront_size, 32);
            assert_eq!(w_metas[0].group_segment_fixed_size, FLASH_ATTN_WMMA_LDS_BYTES);
            assert_eq!(w_metas[1].name, FLASH_ATTN_DECODE_F16);
            assert_eq!(w_metas[2].name, FLASH_ATTN_MFMA_BF16);
            assert_eq!(w_metas[2].wavefront_size, 32);
            assert_eq!(w_metas[2].group_segment_fixed_size, FLASH_ATTN_WMMA_LDS_BYTES);
            assert_eq!(w_metas[2].max_flat_workgroup_size, FLASH_ATTN_MFMA_THREADS);
        }
    }

    #[test]
    fn ggml_fattn_tile_symbol_parser_and_decoder_roundtrip() {
        let mut args = Vec::with_capacity(39);
        let sizes = [
            8u32, 8, 8, 8, 8, 8, 8, 8, 8, // 0..8 pointers
            4, 4, 4, 4, 4, 4, // 9..14 scalars
            4, 12, 4, 4, // 15..18 ne00..ne03 (ne01 = uint3 = 12B)
            4, 4, 4, // 19..21 s01..s03
            4, 4, 4, 4, // 22..25 ne10..ne13
            4, 4, 8, // 26..28 s11..s13
            4, 4, 8, // 29..31 s21..s23
            4, 4, 4, // 32..34 ne31..ne33
            4, 8, 8, // 35..37 s31..s33
            32, // 38 fattn_bias_indexed
        ];
        let mut off = 0u32;
        for (i, sz) in sizes.iter().enumerate() {
            let align = (*sz).min(8);
            off = (off + align - 1) & !(align - 1);
            args.push(KernelArgMetadata {
                name: format!("a{i}"),
                size: *sz,
                offset: off,
                value_kind: if *sz == 8 && i <= 8 {
                    ValueKind::GlobalBuffer
                } else {
                    ValueKind::ByValue
                },
            });
            off += sz;
        }
        let tile_name = "_Z15flash_attn_tileILi128ELi128ELi16ELi2ELb0ELb0EL9ggml_type1ELS0_1ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed";
        let meta = KernelMetadata {
            symbol: "fa.kd".to_owned(),
            name: tile_name.to_owned(),
            kernarg_segment_size: off,
            group_segment_fixed_size: 42048,
            private_segment_fixed_size: 0,
            wavefront_size: 32,
            max_flat_workgroup_size: 256,
            args: args.clone(),
        };
        let parsed = parse_ggml_fattn_tile_symbol(&meta.name, &meta).expect("parse fattn_tile");
        assert_eq!(parsed.dkq, 128);
        assert_eq!(parsed.dv, 128);
        assert_eq!(parsed.ncols1, 16);
        assert_eq!(parsed.ncols2, 2);

        let mut ka = vec![0u8; off as usize];
        let wr_u64 = |ka: &mut [u8], idx: usize, v: u64| {
            let o = args[idx].offset as usize;
            ka[o..o + 8].copy_from_slice(&v.to_le_bytes());
        };
        let wr_u32 = |ka: &mut [u8], idx: usize, v: u32| {
            let o = args[idx].offset as usize;
            ka[o..o + 4].copy_from_slice(&v.to_le_bytes());
        };
        let wr_u3 = |ka: &mut [u8], idx: usize, v: u32| {
            let o = args[idx].offset as usize + 8;
            ka[o..o + 4].copy_from_slice(&v.to_le_bytes());
        };
        wr_u64(&mut ka, 0, 0x1000_0000);
        wr_u64(&mut ka, 1, 0x2000_0000);
        wr_u64(&mut ka, 2, 0x3000_0000);
        wr_u64(&mut ka, 3, 0x4000_0000);
        wr_u64(&mut ka, 7, 0x5000_0000);
        wr_u64(&mut ka, 8, 0x6000_0000);
        wr_u32(&mut ka, 9, (1.0_f32 / 128.0_f32.sqrt()).to_bits());
        wr_u32(&mut ka, 15, 128);
        wr_u3(&mut ka, 16, 512);
        wr_u32(&mut ka, 17, 28);
        wr_u32(&mut ka, 18, 1);
        wr_u32(&mut ka, 19, 64);
        wr_u32(&mut ka, 20, 64 * 512);
        wr_u32(&mut ka, 22, 128);
        wr_u32(&mut ka, 23, 512);
        wr_u32(&mut ka, 24, 4);
        wr_u32(&mut ka, 26, 256);
        wr_u32(&mut ka, 27, 64);
        wr_u32(&mut ka, 29, 256);
        wr_u32(&mut ka, 30, 64);
        wr_u32(&mut ka, 33, 1);
        wr_u32(&mut ka, 34, 1);
        wr_u32(&mut ka, 35, 512);

        let mut dec = decode_ggml_fattn_tile_launch(parsed, &meta, &ka).expect("decode fattn");
        assert_eq!(dec.grid_dim, [8, 28, 1]);
        assert_eq!(dec.block_dim, [256, 1, 1]);
        assert_eq!(dec.dst_ptr, 0x5000_0000);
        assert_eq!(dec.dst_meta_ptr, 0x6000_0000);
        patch_ggml_fattn_dst_ptr(&mut dec.kernarg, 0x7000_0000);
        assert_eq!(
            u64::from_le_bytes(dec.kernarg[32..40].try_into().unwrap()),
            0x7000_0000
        );

        let c_meta = KernelMetadata {
            symbol: "cmb.kd".to_owned(),
            name: "_Z26flash_attn_combine_resultsILi128EEvPKfPK6float2Pfi".to_owned(),
            kernarg_segment_size: 28,
            group_segment_fixed_size: 16,
            private_segment_fixed_size: 0,
            wavefront_size: 32,
            max_flat_workgroup_size: 128,
            args: args[0..4]
                .iter()
                .enumerate()
                .map(|(i, a)| KernelArgMetadata {
                    size: if i == 3 { 4 } else { 8 },
                    ..a.clone()
                })
                .collect(),
        };
        assert!(is_ggml_fattn_combine_symbol(&c_meta.name, &c_meta));

        let mk_args = |sizes: &[u32]| {
            let mut o = 0u32;
            sizes
                .iter()
                .enumerate()
                .map(|(i, &sz)| {
                    let align = if sz >= 8 { 8 } else { 4 };
                    o = o.div_ceil(align) * align;
                    let a = KernelArgMetadata {
                        name: format!("a{i}"),
                        size: sz,
                        offset: o,
                        value_kind: if i < 2 {
                            ValueKind::GlobalBuffer
                        } else {
                            ValueKind::ByValue
                        },
                    };
                    o += sz;
                    a
                })
                .collect::<Vec<_>>()
        };

        let u_args = mk_args(&[8, 8, 4, 4, 4, 4, 4, 4, 12, 12, 12]);
        let u_meta = KernelMetadata {
            symbol: "u.kd".to_owned(),
            name: "_Z33flash_attn_stream_k_fixup_uniformILi256ELi8ELi8EEvPfPK6float2iiiiii5uint3S4_S4_".to_owned(),
            kernarg_segment_size: 80,
            group_segment_fixed_size: 0,
            private_segment_fixed_size: 0,
            wavefront_size: 64,
            max_flat_workgroup_size: 256,
            args: u_args,
        };
        assert!(is_ggml_fattn_stream_k_fixup_symbol(&u_meta.name, &u_meta));
        let mut u_ka = [0u8; 80];
        u_ka[0..8].copy_from_slice(&0xDEAD_0000u64.to_le_bytes());
        u_ka[8..16].copy_from_slice(&0xBEEF_0000u64.to_le_bytes());
        assert_eq!(
            decode_ggml_fattn_stream_k_fixup_ptrs(&u_meta, &u_ka),
            Some((0xDEAD_0000, 0xBEEF_0000))
        );

        let g_args = mk_args(&[8, 8, 4, 4, 4, 4, 12, 12, 12, 12]);
        let g_meta = KernelMetadata {
            symbol: "g.kd".to_owned(),
            name: "_Z33flash_attn_stream_k_fixup_generalILi256ELi8ELi8EEvPfPK6float2iiii5uint3S4_S4_S4_".to_owned(),
            kernarg_segment_size: 80,
            group_segment_fixed_size: 0,
            private_segment_fixed_size: 0,
            wavefront_size: 64,
            max_flat_workgroup_size: 256,
            args: g_args,
        };
        assert!(is_ggml_fattn_stream_k_fixup_symbol(&g_meta.name, &g_meta));
        assert!(!is_ggml_fattn_stream_k_fixup_symbol(&c_meta.name, &c_meta));

        let ext_meta = KernelMetadata {
            name: "_Z18flash_attn_ext_f16ILi256ELi256ELi8ELi8ELb0ELb0ELb0EL9ggml_type1ELS0_1EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed".to_owned(),
            ..meta
        };
        assert!(is_ggml_fattn_stream_k_symbol(&ext_meta.name, &ext_meta));
        assert!(!is_ggml_fattn_stream_k_symbol(tile_name, &ext_meta));

        // Verify `seq_q = 1, D = 256` decodes with `sinks_ptr` packed at `[136..144]` and rejects non-null `bias_ptr`.
        let parsed_256 = ParsedGgmlFattnTileSymbol {
            dkq: 256,
            dv: 256,
            ncols1: 8,
            ncols2: 8,
        };
        wr_u32(&mut ka, 15, 256);
        wr_u3(&mut ka, 16, 1);
        wr_u32(&mut ka, 22, 256);
        wr_u64(&mut ka, 4, 0x9999_0000);
        let dec_sq1 = decode_ggml_fattn_tile_launch(parsed_256, &ext_meta, &ka).expect("seq_q=1 D=256");
        assert_eq!(dec_sq1.seq_q, 1);
        assert!(dec_sq1.has_sinks);
        assert_eq!(
            u64::from_le_bytes(dec_sq1.kernarg[136..144].try_into().unwrap()),
            0x9999_0000
        );
        if ext_meta.args[38].size >= 8 {
            wr_u64(&mut ka, 38, 0x1234_0000);
            assert!(decode_ggml_fattn_tile_launch(parsed_256, &ext_meta, &ka).is_none());
        }

        // Exact b13603 10-arg `flash_attn_ext_f16` (`bias_indexed = false`, 56-byte `param_38`):
        // PTX never reads `param_38`, so non-zero bytes at offset `a[38].offset` must still decode.
        let mut b13603_args = ext_meta.args.clone();
        b13603_args[38].size = 56;
        let b13603_meta = KernelMetadata {
            name: "_Z18flash_attn_ext_f16ILi256ELi256ELi1ELi8ELb0ELb0ELb0ELb0EL9ggml_type1ELS0_1EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed".to_owned(),
            kernarg_segment_size: b13603_args[38].offset + 56,
            args: b13603_args,
            ..ext_meta.clone()
        };
        let mut b13603_ka = vec![0u8; b13603_meta.kernarg_segment_size as usize];
        b13603_ka[..ka.len()].copy_from_slice(&ka);
        let p38_off = b13603_meta.args[38].offset as usize;
        b13603_ka[p38_off..p38_off + 8].copy_from_slice(&0xDEAD_BEEFu64.to_le_bytes());
        let parsed_b13603 =
            parse_ggml_fattn_tile_symbol(&b13603_meta.name, &b13603_meta).expect("parse b13603 fa");
        assert_eq!(parsed_b13603.dkq, 256);
        assert_eq!(parsed_b13603.ncols1, 1);
        let dec_b13603 =
            decode_ggml_fattn_tile_launch(parsed_b13603, &b13603_meta, &b13603_ka)
                .expect("decode b13603 fa with dead 56B param_38");
        assert_eq!(dec_b13603.seq_q, 1);
        assert_eq!(dec_b13603.head_dim, 256);
        assert!(dec_b13603.has_sinks);
    }

    #[test]
    fn fattn_f16_and_wmma_ir_valid_across_cdna_and_rdna_targets() {
        for target in [
            IsaTarget::Gfx942,
            IsaTarget::Gfx1201,
            IsaTarget::Gfx1100,
            IsaTarget::Gfx1030,
        ] {
            let ir = emit_flash_attn_module_llvm_ir(target)
                .unwrap_or_else(|| panic!("expected FA IR for {target}"));
            crate::ir::validate_llvm_ir(&ir)
                .unwrap_or_else(|e| panic!("FA IR invalid on {target}: {e}"));
            let metas = flash_attn_module_kernel_metadata_list_for_target(target);
            let f16_meta = metas
                .iter()
                .find(|m| m.name == GGML_FATTN_F16)
                .unwrap_or_else(|| panic!("missing {GGML_FATTN_F16} on {target}"));
            assert_eq!(f16_meta.group_segment_fixed_size, GGML_FATTN_F16_LDS_BYTES);
            assert_eq!(f16_meta.kernarg_segment_size, GGML_FATTN_KERNARG_BYTES);
            if crate::tile::tile_wmma_supported(target) {
                let w128 = metas
                    .iter()
                    .find(|m| m.name == GGML_FATTN_WMMA_F16)
                    .expect("wmma f16 meta");
                let w256 = metas
                    .iter()
                    .find(|m| m.name == GGML_FATTN_WMMA_F16_D256)
                    .expect("wmma f16 d256 meta");
                assert_eq!(w128.group_segment_fixed_size, GGML_FATTN_WMMA_LDS_BYTES);
                assert_eq!(w256.group_segment_fixed_size, GGML_FATTN_WMMA_D256_LDS_BYTES);
            }
        }
    }
}
