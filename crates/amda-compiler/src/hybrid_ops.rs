//! Native AMDGPU Wave64/Wave32 kernels and interception decoders for hybrid-attention, MoE
//! routing, BF16 GEMV, gated activations, and concatenation ops (`Q4_GEMV_MODULE` extensions).

use crate::ggml_fingerprint::parse_itanium_template;
use amda_elf::{IsaTarget, KernelArgMetadata, KernelMetadata, ValueKind};
use std::fmt::Write as _;

/// Exported kernel symbol for Wave64/Wave32 BF16 GEMV (`ncols_dst == 1`, F32 activations/output).
pub const GGML_BF16_GEMV_W64_KERNEL_NAME: &str = "amda_ggml_bf16_gemv_w64";
/// Workgroup thread count for [`GGML_BF16_GEMV_W64_KERNEL_NAME`] (`64` threads).
pub const GGML_BF16_GEMV_W64_THREADS: u32 = 64;
/// Kernarg byte size for [`GGML_BF16_GEMV_W64_KERNEL_NAME`] (`4` ptrs + `12` scalars = `80` B).
pub const GGML_BF16_GEMV_W64_KERNARG_BYTES: u32 = 80;

/// Exported kernel symbol for single-Wave64 MoE `topk_moe_cuda<256, false>` replacement.
pub const GGML_TOPK_MOE_W64_KERNEL_NAME: &str = "amda_ggml_topk_moe_w64";
/// Workgroup thread count for [`GGML_TOPK_MOE_W64_KERNEL_NAME`] (`64` threads).
pub const GGML_TOPK_MOE_W64_THREADS: u32 = 64;
/// Kernarg byte size for [`GGML_TOPK_MOE_W64_KERNEL_NAME`] (`3` ptrs + `8` scalars = `56` B).
pub const GGML_TOPK_MOE_W64_KERNARG_BYTES: u32 = 56;

/// Exported kernel symbol for native Wave64/Wave32 F32 `S_v=128` Gated Delta Net kernel.
pub const GGML_GDN_F32_D128_KERNEL_NAME: &str = "amda_ggml_gdn_f32_d128";
/// Workgroup thread count for [`GGML_GDN_F32_D128_KERNEL_NAME`] (`256` threads = `16` columns/WG).
pub const GGML_GDN_F32_D128_THREADS: u32 = 256;
/// Kernarg byte size for [`GGML_GDN_F32_D128_KERNEL_NAME`] (`10` ptrs + `12` i64 + `6` i32/f32 = `200` B).
pub const GGML_GDN_F32_D128_KERNARG_BYTES: u32 = 200;

/// Exported kernel symbol for vectorized `<4 x i32>` `concat_non_cont<uint32_t, 0>`.
pub const GGML_CONCAT_NON_CONT_U32_KERNEL_NAME: &str = "amda_ggml_concat_non_cont_u32";
/// Workgroup thread count for [`GGML_CONCAT_NON_CONT_U32_KERNEL_NAME`] (`256` threads).
pub const GGML_CONCAT_NON_CONT_U32_THREADS: u32 = 256;
/// Kernarg byte size for [`GGML_CONCAT_NON_CONT_U32_KERNEL_NAME`] (`3` ptrs + `9` i64 + `12` i32 = `144` B).
pub const GGML_CONCAT_NON_CONT_U32_KERNARG_BYTES: u32 = 144;

/// Exported kernel symbol for fused `unary_gated_op_kernel<op_silu, float>` + `quantize_q8_1`.
pub const GGML_UNARY_GATED_Q8_1_KERNEL_NAME: &str = "amda_ggml_unary_gated_q8_1";
/// Workgroup thread count for [`GGML_UNARY_GATED_Q8_1_KERNEL_NAME`] (`256` threads = `8` Q8_1 blocks).
pub const GGML_UNARY_GATED_Q8_1_THREADS: u32 = 256;
/// Kernarg byte size for [`GGML_UNARY_GATED_Q8_1_KERNEL_NAME`] (`4` ptrs + `8` u32 = `64` B).
pub const GGML_UNARY_GATED_Q8_1_KERNARG_BYTES: u32 = 64;

/// Number of kernels appended by `hybrid_ops` into `Q4_GEMV_MODULE`.
pub const HYBRID_OPS_KERNEL_COUNT: usize = 5;

/// Parsed upstream BF16 GEMV symbol (`mul_mat_vec_f_bf16_warp_rows` or `mul_mat_vec_f<__nv_bfloat16, ...>`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ParsedGgmlBf16GemvSymbol {
    /// `mul_mat_vec_f_bf16_warp_rows<nw>` (`7`-arg fast warp-per-row kernel).
    WarpRows,
    /// `mul_mat_vec_f<__nv_bfloat16, float, 1, ...>` (`19`-arg general matrix-vector kernel).
    General1Col { has_fusion: bool },
}

/// Decoded BF16 GEMV launch ready for native `amda_ggml_bf16_gemv_w64` dispatch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedGgmlBf16GemvLaunch {
    pub x_ptr: u64,
    pub y_ptr: u64,
    pub x_bias_ptr: u64,
    pub dst_ptr: u64,
    pub ncols2: u32,
    pub nrows: u32,
    pub stride_row: u32,
    pub grid_dim: [u32; 3],
    pub block_dim: [u32; 3],
    pub kernarg: [u8; GGML_BF16_GEMV_W64_KERNARG_BYTES as usize],
}

/// Parsed upstream `topk_moe_cuda<n_experts, has_bias>` symbol.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ParsedGgmlTopkMoeSymbol {
    pub n_experts: u32,
    pub has_bias: bool,
}

/// Decoded `topk_moe_cuda<256, false>` launch ready for `amda_ggml_topk_moe_w64`.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedGgmlTopkMoeLaunch {
    pub logits_ptr: u64,
    pub weights_ptr: u64,
    pub ids_ptr: u64,
    pub n_rows: u32,
    pub n_expert_used: u32,
    pub grid_dim: [u32; 3],
    pub block_dim: [u32; 3],
    pub kernarg: [u8; GGML_TOPK_MOE_W64_KERNARG_BYTES as usize],
}

/// Parsed upstream `gated_delta_net_cuda` symbol (`T=float`, `S_v=128`, non-KDA, non-replay).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ParsedGgmlGdnSymbol {
    pub prologue: bool,
}

/// Decoded `gated_delta_net_cuda` launch ready for [`GGML_GDN_F32_D128_KERNEL_NAME`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedGgmlGdnLaunch {
    pub q_ptr: u64,
    pub k_ptr: u64,
    pub v_ptr: u64,
    pub g_ptr: u64,
    pub beta_ptr: u64,
    pub curr_state_ptr: u64,
    pub dst_ptr: u64,
    pub state_ptr: u64,
    pub dt_ptr: u64,
    pub a_ptr: u64,
    pub h: u64,
    pub n_tokens: u64,
    pub n_seqs: u64,
    pub grid_dim: [u32; 3],
    pub block_dim: [u32; 3],
    pub kernarg: [u8; GGML_GDN_F32_D128_KERNARG_BYTES as usize],
}

/// Decoded `concat_non_cont<uint32_t, 0>` launch ready for [`GGML_CONCAT_NON_CONT_U32_KERNEL_NAME`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedGgmlConcatU32Launch {
    pub src0_ptr: u64,
    pub src1_ptr: u64,
    pub dst_ptr: u64,
    pub src0_bytes: u64,
    pub src1_bytes: u64,
    pub dst_bytes: u64,
    pub grid_dim: [u32; 3],
    pub block_dim: [u32; 3],
    pub kernarg: [u8; GGML_CONCAT_NON_CONT_U32_KERNARG_BYTES as usize],
}

fn read_le_i64(buf: &[u8], off: usize) -> Option<i64> {
    read_le_u64(buf, off).map(|u| u as i64)
}

fn read_le_u32(buf: &[u8], off: usize) -> Option<u32> {
    let s = buf.get(off..off.checked_add(4)?)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_le_i32(buf: &[u8], off: usize) -> Option<i32> {
    read_le_u32(buf, off).map(|u| u as i32)
}

fn read_le_u64(buf: &[u8], off: usize) -> Option<u64> {
    let s = buf.get(off..off.checked_add(8)?)?;
    Some(u64::from_le_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

fn ptr_arg(name: &str, offset: u32) -> KernelArgMetadata {
    KernelArgMetadata {
        name: name.to_owned(),
        offset,
        size: 8,
        value_kind: ValueKind::GlobalBuffer,
    }
}

fn val32_arg(name: &str, offset: u32) -> KernelArgMetadata {
    KernelArgMetadata {
        name: name.to_owned(),
        offset,
        size: 4,
        value_kind: ValueKind::ByValue,
    }
}

/// Matches upstream `mul_mat_vec_f_bf16_warp_rows<nw>` and `mul_mat_vec_f<__nv_bfloat16, float, 1, ...>`.
pub fn parse_ggml_bf16_gemv_symbol(
    name: &str,
    meta: &KernelMetadata,
) -> Option<ParsedGgmlBf16GemvSymbol> {
    let info = parse_itanium_template(name)?;
    let a = &meta.args;
    if info.base_name == "mul_mat_vec_f_bf16_warp_rows" {
        if a.len() == 7
            && a[0..4].iter().all(|x| x.size == 8)
            && a[4..7].iter().all(|x| x.size == 4)
        {
            return Some(ParsedGgmlBf16GemvSymbol::WarpRows);
        }
        return None;
    }
    if info.base_name == "mul_mat_vec_f" && info.template_args.len() >= 4 && a.len() == 19 {
        let is_bf16 = matches!(
            &info.template_args[0],
            crate::ggml_fingerprint::ItaniumTemplateArg::TypeName(t)
                if t.contains("bfloat16")
        );
        let is_f32_acc = matches!(
            &info.template_args[1],
            crate::ggml_fingerprint::ItaniumTemplateArg::TypeName(t) if t == "f"
        );
        let ncols_dst = info.template_args[2].as_i64()?;
        let has_fusion = info
            .template_args
            .get(4)
            .and_then(|x| x.as_bool())
            .unwrap_or(false);
        let is_multi_token_id = info
            .template_args
            .get(5)
            .and_then(|x| x.as_bool())
            .unwrap_or(false);
        let t_y_f32 = info.template_args.get(6).is_none_or(|arg| {
            matches!(
                arg,
                crate::ggml_fingerprint::ItaniumTemplateArg::TypeName(t) if t == "f"
            )
        });
        let t_dst_f32 = info.template_args.get(7).is_none_or(|arg| {
            matches!(
                arg,
                crate::ggml_fingerprint::ItaniumTemplateArg::TypeName(t) if t == "f"
            )
        });
        if is_bf16
            && is_f32_acc
            && ncols_dst == 1
            && !is_multi_token_id
            && t_y_f32
            && t_dst_f32
            && a[0..3].iter().all(|x| x.size == 8)
            && a[3].size >= 8
            && a[4].size == 8
            && a[5].size == 4
            && a[6].size == 12
            && a[10].size == 12
            && a[14].size == 12
        {
            return Some(ParsedGgmlBf16GemvSymbol::General1Col { has_fusion });
        }
    }
    None
}

/// Decodes an intercepted BF16 GEMV launch into [`DecodedGgmlBf16GemvLaunch`].
pub fn decode_ggml_bf16_gemv_launch(
    parsed: ParsedGgmlBf16GemvSymbol,
    meta: &KernelMetadata,
    orig_grid: [u32; 3],
    ptx_kernargs: &[u8],
) -> Option<DecodedGgmlBf16GemvLaunch> {
    let a = &meta.args;
    let mut ka = [0u8; GGML_BF16_GEMV_W64_KERNARG_BYTES as usize];
    match parsed {
        ParsedGgmlBf16GemvSymbol::WarpRows => {
            let x_ptr = read_le_u64(ptx_kernargs, a[0].offset as usize)?;
            let y_ptr = read_le_u64(ptx_kernargs, a[1].offset as usize)?;
            let x_bias_ptr = read_le_u64(ptx_kernargs, a[2].offset as usize)?;
            let dst_ptr = read_le_u64(ptx_kernargs, a[3].offset as usize)?;
            let ncols2 = read_le_i32(ptx_kernargs, a[4].offset as usize)?;
            let nrows = read_le_i32(ptx_kernargs, a[5].offset as usize)?;
            let stride_row = read_le_i32(ptx_kernargs, a[6].offset as usize)?;
            if x_ptr == 0 || y_ptr == 0 || dst_ptr == 0 || ncols2 <= 0 || nrows <= 0 || stride_row <= 0 {
                return None;
            }
            let ncols2 = ncols2 as u32;
            let nrows = nrows as u32;
            let stride_row = stride_row as u32;
            if stride_row < ncols2.saturating_mul(2) {
                return None;
            }
            ka[0..8].copy_from_slice(&x_ptr.to_le_bytes());
            ka[8..16].copy_from_slice(&y_ptr.to_le_bytes());
            ka[16..24].copy_from_slice(&x_bias_ptr.to_le_bytes());
            ka[24..32].copy_from_slice(&dst_ptr.to_le_bytes());
            ka[32..36].copy_from_slice(&ncols2.to_le_bytes());
            ka[36..40].copy_from_slice(&nrows.to_le_bytes());
            ka[40..44].copy_from_slice(&stride_row.to_le_bytes());
            ka[44..48].copy_from_slice(&1u32.to_le_bytes()); // channel_ratio
            ka[60..64].copy_from_slice(&1u32.to_le_bytes()); // sample_ratio
            Some(DecodedGgmlBf16GemvLaunch {
                x_ptr,
                y_ptr,
                x_bias_ptr,
                dst_ptr,
                ncols2,
                nrows,
                stride_row,
                grid_dim: [nrows, 1, 1],
                block_dim: [GGML_BF16_GEMV_W64_THREADS, 1, 1],
                kernarg: ka,
            })
        }
        ParsedGgmlBf16GemvSymbol::General1Col { has_fusion } => {
            let x_ptr = read_le_u64(ptx_kernargs, a[0].offset as usize)?;
            let y_ptr = read_le_u64(ptx_kernargs, a[1].offset as usize)?;
            let ids_ptr = read_le_u64(ptx_kernargs, a[2].offset as usize)?;
            if x_ptr == 0 || y_ptr == 0 || ids_ptr != 0 {
                return None;
            }
            let x_bias_ptr = if has_fusion {
                let foff = a[3].offset as usize;
                let xb = read_le_u64(ptx_kernargs, foff)?;
                let gt = read_le_u64(ptx_kernargs, foff + 8)?;
                let gb = read_le_u64(ptx_kernargs, foff + 16)?;
                let xs = read_le_u64(ptx_kernargs, foff + 24)?;
                let gs = read_le_u64(ptx_kernargs, foff + 32)?;
                let sh_up = if a[3].size >= 56 {
                    read_le_u64(ptx_kernargs, foff + 48)?
                } else {
                    0
                };
                let xb_type = if a[3].size >= 80 {
                    read_le_u32(ptx_kernargs, foff + 76)?
                } else {
                    0
                };
                if gt != 0 || gb != 0 || xs != 0 || gs != 0 || sh_up != 0 || (xb != 0 && xb_type != 0)
                {
                    return None;
                }
                xb
            } else {
                0
            };
            let dst_ptr = read_le_u64(ptx_kernargs, a[4].offset as usize)?;
            let ncols2 = read_le_i32(ptx_kernargs, a[5].offset as usize)?;
            let stride_row = read_le_i32(ptx_kernargs, a[7].offset as usize)?;
            let channel_ratio = read_le_u32(ptx_kernargs, a[10].offset as usize + 8)?.max(1);
            let stride_channel_x = read_le_i32(ptx_kernargs, a[11].offset as usize)?;
            let stride_channel_y = read_le_i32(ptx_kernargs, a[12].offset as usize)?;
            let stride_channel_dst = read_le_i32(ptx_kernargs, a[13].offset as usize)?;
            let sample_ratio = read_le_u32(ptx_kernargs, a[14].offset as usize + 8)?.max(1);
            let stride_sample_x = read_le_i32(ptx_kernargs, a[15].offset as usize)?;
            let stride_sample_y = read_le_i32(ptx_kernargs, a[16].offset as usize)?;
            let stride_sample_dst = read_le_i32(ptx_kernargs, a[17].offset as usize)?;
            let nrows = orig_grid[0];
            if dst_ptr == 0
                || nrows == 0
                || orig_grid[1] == 0
                || orig_grid[2] == 0
                || ncols2 <= 0
                || stride_row <= 0
                || stride_channel_x < 0
                || stride_channel_y < 0
                || stride_channel_dst < 0
                || stride_sample_x < 0
                || stride_sample_y < 0
                || stride_sample_dst < 0
            {
                return None;
            }
            let ncols2 = ncols2 as u32;
            let stride_row = stride_row as u32;
            if stride_row < ncols2.saturating_mul(2) {
                return None;
            }
            ka[0..8].copy_from_slice(&x_ptr.to_le_bytes());
            ka[8..16].copy_from_slice(&y_ptr.to_le_bytes());
            ka[16..24].copy_from_slice(&x_bias_ptr.to_le_bytes());
            ka[24..32].copy_from_slice(&dst_ptr.to_le_bytes());
            ka[32..36].copy_from_slice(&ncols2.to_le_bytes());
            ka[36..40].copy_from_slice(&nrows.to_le_bytes());
            ka[40..44].copy_from_slice(&stride_row.to_le_bytes());
            ka[44..48].copy_from_slice(&channel_ratio.to_le_bytes());
            ka[48..52].copy_from_slice(&(stride_channel_x as u32).to_le_bytes());
            ka[52..56].copy_from_slice(&(stride_channel_y as u32).to_le_bytes());
            ka[56..60].copy_from_slice(&(stride_channel_dst as u32).to_le_bytes());
            ka[60..64].copy_from_slice(&sample_ratio.to_le_bytes());
            ka[64..68].copy_from_slice(&(stride_sample_x as u32).to_le_bytes());
            ka[68..72].copy_from_slice(&(stride_sample_y as u32).to_le_bytes());
            ka[72..76].copy_from_slice(&(stride_sample_dst as u32).to_le_bytes());
            Some(DecodedGgmlBf16GemvLaunch {
                x_ptr,
                y_ptr,
                x_bias_ptr,
                dst_ptr,
                ncols2,
                nrows,
                stride_row,
                grid_dim: [nrows, orig_grid[1], orig_grid[2]],
                block_dim: [GGML_BF16_GEMV_W64_THREADS, 1, 1],
                kernarg: ka,
            })
        }
    }
}

/// Matches upstream `topk_moe_cuda<256, false>` (`9` args).
pub fn parse_ggml_topk_moe_symbol(
    name: &str,
    meta: &KernelMetadata,
) -> Option<ParsedGgmlTopkMoeSymbol> {
    let info = parse_itanium_template(name)?;
    if info.base_name != "topk_moe_cuda" || info.template_args.len() < 2 {
        return None;
    }
    let n_experts = u32::try_from(info.template_args[0].as_i64()?).ok()?;
    let has_bias = info.template_args[1].as_bool()?;
    let a = &meta.args;
    if n_experts != 256
        || has_bias
        || a.len() != 9
        || a[0..4].iter().any(|x| x.size != 8)
        || a[4..8].iter().any(|x| x.size != 4)
        || a[8].size < 16
    {
        return None;
    }
    Some(ParsedGgmlTopkMoeSymbol {
        n_experts,
        has_bias,
    })
}

/// Decodes `topk_moe_cuda<256, false>` launch parameters into [`DecodedGgmlTopkMoeLaunch`].
pub fn decode_ggml_topk_moe_launch(
    parsed: ParsedGgmlTopkMoeSymbol,
    meta: &KernelMetadata,
    ptx_kernargs: &[u8],
) -> Option<DecodedGgmlTopkMoeLaunch> {
    if parsed.n_experts != 256 || parsed.has_bias || meta.args.len() != 9 {
        return None;
    }
    let a = &meta.args;
    let logits_ptr = read_le_u64(ptx_kernargs, a[0].offset as usize)?;
    let weights_ptr = read_le_u64(ptx_kernargs, a[1].offset as usize)?;
    let ids_ptr = read_le_u64(ptx_kernargs, a[2].offset as usize)?;
    let n_rows = read_le_i32(ptx_kernargs, a[4].offset as usize)?;
    let n_expert_used = read_le_i32(ptx_kernargs, a[5].offset as usize)?;
    let clamp_bits = read_le_u32(ptx_kernargs, a[6].offset as usize)?;
    let scale_bits = read_le_u32(ptx_kernargs, a[7].offset as usize)?;
    let coff = a[8].offset as usize;
    let cfg_bytes = ptx_kernargs.get(coff..coff.checked_add(16)?)?;
    let use_sigmoid = cfg_bytes[0] != 0;
    let use_sqrt_softplus = cfg_bytes[1] != 0;
    let with_norm = cfg_bytes[2] != 0;
    let delayed_softmax = cfg_bytes[3] != 0;
    let n_groups = i32::from_le_bytes([cfg_bytes[4], cfg_bytes[5], cfg_bytes[6], cfg_bytes[7]]);
    let norm_bias_bits =
        u32::from_le_bytes([cfg_bytes[12], cfg_bytes[13], cfg_bytes[14], cfg_bytes[15]]);

    if logits_ptr == 0
        || weights_ptr == 0
        || ids_ptr == 0
        || n_rows <= 0
        || n_expert_used <= 0
        || n_expert_used > 16
        || n_groups != 0
        || (with_norm && delayed_softmax)
    {
        return None;
    }
    let flags = u32::from(use_sigmoid)
        | (u32::from(use_sqrt_softplus) << 1)
        | (u32::from(with_norm) << 2)
        | (u32::from(delayed_softmax) << 3);

    let mut ka = [0u8; GGML_TOPK_MOE_W64_KERNARG_BYTES as usize];
    ka[0..8].copy_from_slice(&logits_ptr.to_le_bytes());
    ka[8..16].copy_from_slice(&weights_ptr.to_le_bytes());
    ka[16..24].copy_from_slice(&ids_ptr.to_le_bytes());
    ka[24..28].copy_from_slice(&(n_rows as u32).to_le_bytes());
    ka[28..32].copy_from_slice(&(n_expert_used as u32).to_le_bytes());
    ka[32..36].copy_from_slice(&clamp_bits.to_le_bytes());
    ka[36..40].copy_from_slice(&scale_bits.to_le_bytes());
    ka[40..44].copy_from_slice(&norm_bias_bits.to_le_bytes());
    ka[44..48].copy_from_slice(&flags.to_le_bytes());

    let n_rows = n_rows as u32;
    let n_expert_used = n_expert_used as u32;
    Some(DecodedGgmlTopkMoeLaunch {
        logits_ptr,
        weights_ptr,
        ids_ptr,
        n_rows,
        n_expert_used,
        grid_dim: [n_rows, 1, 1],
        block_dim: [GGML_TOPK_MOE_W64_THREADS, 1, 1],
        kernarg: ka,
    })
}

pub(crate) fn bf16_gemv_w64_kernel_metadata(target: IsaTarget) -> KernelMetadata {
    KernelMetadata {
        name: GGML_BF16_GEMV_W64_KERNEL_NAME.to_owned(),
        symbol: format!("{GGML_BF16_GEMV_W64_KERNEL_NAME}.kd"),
        kernarg_segment_size: GGML_BF16_GEMV_W64_KERNARG_BYTES,
        group_segment_fixed_size: if target.native_wave_size() == 64 {
            0
        } else {
            8
        },
        private_segment_fixed_size: 0,
        wavefront_size: target.native_wave_size(),
        max_flat_workgroup_size: GGML_BF16_GEMV_W64_THREADS,
        args: vec![
            ptr_arg("x_ptr", 0),
            ptr_arg("y_ptr", 8),
            ptr_arg("x_bias_ptr", 16),
            ptr_arg("dst_ptr", 24),
            val32_arg("ncols2", 32),
            val32_arg("nrows", 36),
            val32_arg("stride_row", 40),
            val32_arg("channel_ratio", 44),
            val32_arg("stride_channel_x", 48),
            val32_arg("stride_channel_y", 52),
            val32_arg("stride_channel_dst", 56),
            val32_arg("sample_ratio", 60),
            val32_arg("stride_sample_x", 64),
            val32_arg("stride_sample_y", 68),
            val32_arg("stride_sample_dst", 72),
            val32_arg("_pad", 76),
        ],
    }
}

pub(crate) fn topk_moe_w64_kernel_metadata(target: IsaTarget) -> KernelMetadata {
    KernelMetadata {
        name: GGML_TOPK_MOE_W64_KERNEL_NAME.to_owned(),
        symbol: format!("{GGML_TOPK_MOE_W64_KERNEL_NAME}.kd"),
        kernarg_segment_size: GGML_TOPK_MOE_W64_KERNARG_BYTES,
        group_segment_fixed_size: if target.native_wave_size() == 64 {
            0
        } else {
            16
        },
        private_segment_fixed_size: 0,
        wavefront_size: target.native_wave_size(),
        max_flat_workgroup_size: GGML_TOPK_MOE_W64_THREADS,
        args: vec![
            ptr_arg("logits_ptr", 0),
            ptr_arg("weights_ptr", 8),
            ptr_arg("ids_ptr", 16),
            val32_arg("n_rows", 24),
            val32_arg("n_expert_used", 28),
            val32_arg("clamp_val", 32),
            val32_arg("scale_val", 36),
            val32_arg("norm_bias", 40),
            val32_arg("flags", 44),
            val32_arg("_pad0", 48),
            val32_arg("_pad1", 52),
        ],
    }
}

pub(crate) fn gdn_f32_d128_kernel_metadata(target: IsaTarget) -> KernelMetadata {
    let mut args = vec![
        ptr_arg("q_ptr", 0),
        ptr_arg("k_ptr", 8),
        ptr_arg("v_ptr", 16),
        ptr_arg("g_ptr", 24),
        ptr_arg("beta_ptr", 32),
        ptr_arg("curr_state_ptr", 40),
        ptr_arg("dst_ptr", 48),
        ptr_arg("state_ptr", 56),
        ptr_arg("dt_ptr", 64),
        ptr_arg("a_ptr", 72),
    ];
    let i64_names = [
        "H", "n_tokens", "n_seqs", "sq1", "sq2", "sq3", "sv1", "sv2", "sv3", "sb1", "sb2", "sb3",
    ];
    for (idx, name) in i64_names.iter().enumerate() {
        args.push(KernelArgMetadata {
            name: (*name).to_owned(),
            offset: 80 + (idx as u32) * 8,
            size: 8,
            value_kind: ValueKind::ByValue,
        });
    }
    for (idx, name) in ["neqk1", "rq3", "scale", "eps", "qk_scale", "flags"]
        .iter()
        .enumerate()
    {
        args.push(val32_arg(name, 176 + (idx as u32) * 4));
    }
    KernelMetadata {
        symbol: format!("{GGML_GDN_F32_D128_KERNEL_NAME}.kd"),
        name: GGML_GDN_F32_D128_KERNEL_NAME.to_owned(),
        kernarg_segment_size: GGML_GDN_F32_D128_KERNARG_BYTES,
        group_segment_fixed_size: 0,
        private_segment_fixed_size: 0,
        wavefront_size: target.native_wave_size(),
        max_flat_workgroup_size: GGML_GDN_F32_D128_THREADS,
        args,
    }
}

pub(crate) fn concat_non_cont_u32_kernel_metadata(target: IsaTarget) -> KernelMetadata {
    let mut args = vec![
        ptr_arg("src0_ptr", 0),
        ptr_arg("src1_ptr", 8),
        ptr_arg("dst_ptr", 16),
    ];
    let stride_names = [
        "nb01", "nb02", "nb03", "nb11", "nb12", "nb13", "nb1", "nb2", "nb3",
    ];
    for (idx, name) in stride_names.iter().enumerate() {
        args.push(KernelArgMetadata {
            name: (*name).to_owned(),
            offset: 24 + (idx as u32) * 8,
            size: 8,
            value_kind: ValueKind::ByValue,
        });
    }
    let u32_names = [
        "ne00",
        "ne10",
        "ne0",
        "ne1",
        "ne2",
        "ne3",
        "n_rows",
        "lanes_per_row",
        "rows_per_wg",
        "_pad0",
        "_pad1",
        "_pad2",
    ];
    for (idx, name) in u32_names.iter().enumerate() {
        args.push(val32_arg(name, 96 + (idx as u32) * 4));
    }
    KernelMetadata {
        symbol: format!("{GGML_CONCAT_NON_CONT_U32_KERNEL_NAME}.kd"),
        name: GGML_CONCAT_NON_CONT_U32_KERNEL_NAME.to_owned(),
        kernarg_segment_size: GGML_CONCAT_NON_CONT_U32_KERNARG_BYTES,
        group_segment_fixed_size: 0,
        private_segment_fixed_size: 0,
        wavefront_size: target.native_wave_size(),
        max_flat_workgroup_size: GGML_CONCAT_NON_CONT_U32_THREADS,
        args,
    }
}

pub(crate) fn unary_gated_q8_1_kernel_metadata(target: IsaTarget) -> KernelMetadata {
    KernelMetadata {
        symbol: format!("{GGML_UNARY_GATED_Q8_1_KERNEL_NAME}.kd"),
        name: GGML_UNARY_GATED_Q8_1_KERNEL_NAME.to_owned(),
        kernarg_segment_size: GGML_UNARY_GATED_Q8_1_KERNARG_BYTES,
        group_segment_fixed_size: 0,
        private_segment_fixed_size: 0,
        wavefront_size: target.native_wave_size(),
        max_flat_workgroup_size: GGML_UNARY_GATED_Q8_1_THREADS,
        args: vec![
            ptr_arg("x_ptr", 0),
            ptr_arg("g_ptr", 8),
            ptr_arg("dst_f32_ptr", 16),
            ptr_arg("dst_q8_1_ptr", 24),
            val32_arg("n_cols", 32),
            val32_arg("nrows", 36),
            val32_arg("o0", 40),
            val32_arg("o1", 44),
            val32_arg("kx_padded", 48),
            val32_arg("stride_row_q8_blocks", 52),
            val32_arg("_pad0", 56),
            val32_arg("_pad1", 60),
        ],
    }
}

/// Matches upstream `gated_delta_net_cuda<float?, 128, false, false, false, cpw, prologue>`.
pub fn parse_ggml_gdn_symbol(name: &str, meta: &KernelMetadata) -> Option<ParsedGgmlGdnSymbol> {
    let info = parse_itanium_template(name)?;
    if info.base_name != "gated_delta_net_cuda" || info.template_args.len() < 3 {
        return None;
    }
    let idx_off = match &info.template_args[0] {
        crate::ggml_fingerprint::ItaniumTemplateArg::TypeName(t)
            if t == "f" || t == "float" =>
        {
            1
        }
        crate::ggml_fingerprint::ItaniumTemplateArg::Int(_) => 0,
        _ => return None,
    };
    let s_v = info.template_args.get(idx_off)?.as_i64()?;
    let kda = info.template_args.get(idx_off + 1)?.as_bool()?;
    let keep_rs = info.template_args.get(idx_off + 2)?.as_bool()?;
    let replay = info
        .template_args
        .get(idx_off + 3)
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let prologue = info
        .template_args
        .get(idx_off + 5)
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    if s_v != 128 || kda || keep_rs || replay {
        return None;
    }
    let a = &meta.args;
    if a.len() < 23
        || a[0..20].iter().any(|x| x.size != 8)
        || a[20].size != 12
        || a[21].size != 12
        || a[22].size != 4
    {
        return None;
    }
    if prologue {
        let rep_struct_ok = a.len() == 26 && a[25].size >= 232;
        let sep_args_ok = a.len() == 27
            && a[23].size == 4
            && a[24].size == 4
            && a[25].size == 8
            && a[26].size == 8;
        if !rep_struct_ok && !sep_args_ok {
            return None;
        }
    }
    Some(ParsedGgmlGdnSymbol { prologue })
}

/// Decodes an intercepted `gated_delta_net_cuda` launch into [`DecodedGgmlGdnLaunch`].
pub fn decode_ggml_gdn_launch(
    parsed: ParsedGgmlGdnSymbol,
    meta: &KernelMetadata,
    ptx_kernargs: &[u8],
) -> Option<DecodedGgmlGdnLaunch> {
    let a = &meta.args;
    if a.len() < 23 {
        return None;
    }
    let q_ptr = read_le_u64(ptx_kernargs, a[0].offset as usize)?;
    let k_ptr = read_le_u64(ptx_kernargs, a[1].offset as usize)?;
    let v_ptr = read_le_u64(ptx_kernargs, a[2].offset as usize)?;
    let g_ptr = read_le_u64(ptx_kernargs, a[3].offset as usize)?;
    let beta_ptr = read_le_u64(ptx_kernargs, a[4].offset as usize)?;
    let curr_state_ptr = read_le_u64(ptx_kernargs, a[5].offset as usize)?;
    let dst_ptr = read_le_u64(ptx_kernargs, a[6].offset as usize)?;
    let state_ptr = read_le_u64(ptx_kernargs, a[7].offset as usize)?;
    if [
        q_ptr,
        k_ptr,
        v_ptr,
        g_ptr,
        beta_ptr,
        curr_state_ptr,
        dst_ptr,
        state_ptr,
    ]
    .contains(&0)
    {
        return None;
    }

    let mut i64_vals = [0i64; 12];
    for i in 0..12 {
        i64_vals[i] = read_le_i64(ptx_kernargs, a[8 + i].offset as usize)?;
    }
    let h = u64::try_from(i64_vals[0]).ok()?;
    let n_tokens = u64::try_from(i64_vals[1]).ok()?;
    let n_seqs = u64::try_from(i64_vals[2]).ok()?;
    if h == 0
        || n_tokens == 0
        || n_seqs == 0
        || h > u64::from(u16::MAX)
        || n_seqs > u64::from(u16::MAX)
    {
        return None;
    }

    let neqk1 = read_le_u32(ptx_kernargs, a[20].offset as usize + 8)?;
    let rq3 = read_le_u32(ptx_kernargs, a[21].offset as usize + 8)?;
    let scale_bits = read_le_u32(ptx_kernargs, a[22].offset as usize)?;
    if neqk1 == 0 || rq3 == 0 {
        return None;
    }

    let (eps_bits, qk_scale_bits, dt_ptr, a_ptr, flags) = if parsed.prologue {
        if a.len() == 26 && a[25].size >= 232 {
            let base = a[25].offset as usize;
            (
                read_le_u32(ptx_kernargs, base + 208)?,
                read_le_u32(ptx_kernargs, base + 212)?,
                read_le_u64(ptx_kernargs, base + 216)?,
                read_le_u64(ptx_kernargs, base + 224)?,
                1u32,
            )
        } else if a.len() == 27 {
            (
                read_le_u32(ptx_kernargs, a[23].offset as usize)?,
                read_le_u32(ptx_kernargs, a[24].offset as usize)?,
                read_le_u64(ptx_kernargs, a[25].offset as usize)?,
                read_le_u64(ptx_kernargs, a[26].offset as usize)?,
                1u32,
            )
        } else {
            return None;
        }
    } else {
        (0u32, 0u32, 0u64, 0u64, 0u32)
    };
    if parsed.prologue && (dt_ptr == 0 || a_ptr == 0) {
        return None;
    }

    let mut ka = [0u8; GGML_GDN_F32_D128_KERNARG_BYTES as usize];
    for (idx, p) in [
        q_ptr,
        k_ptr,
        v_ptr,
        g_ptr,
        beta_ptr,
        curr_state_ptr,
        dst_ptr,
        state_ptr,
        dt_ptr,
        a_ptr,
    ]
    .iter()
    .enumerate()
    {
        ka[idx * 8..(idx + 1) * 8].copy_from_slice(&p.to_le_bytes());
    }
    for (idx, v) in i64_vals.iter().enumerate() {
        ka[80 + idx * 8..80 + (idx + 1) * 8].copy_from_slice(&v.to_le_bytes());
    }
    ka[176..180].copy_from_slice(&neqk1.to_le_bytes());
    ka[180..184].copy_from_slice(&rq3.to_le_bytes());
    ka[184..188].copy_from_slice(&scale_bits.to_le_bytes());
    ka[188..192].copy_from_slice(&eps_bits.to_le_bytes());
    ka[192..196].copy_from_slice(&qk_scale_bits.to_le_bytes());
    ka[196..200].copy_from_slice(&flags.to_le_bytes());

    Some(DecodedGgmlGdnLaunch {
        q_ptr,
        k_ptr,
        v_ptr,
        g_ptr,
        beta_ptr,
        curr_state_ptr,
        dst_ptr,
        state_ptr,
        dt_ptr,
        a_ptr,
        h,
        n_tokens,
        n_seqs,
        grid_dim: [h as u32, n_seqs as u32, 8],
        block_dim: [GGML_GDN_F32_D128_THREADS, 1, 1],
        kernarg: ka,
    })
}

/// Matches upstream `concat_non_cont<uint32_t, 0>` (`27` args).
pub fn is_ggml_concat_non_cont_u32_symbol(name: &str, meta: &KernelMetadata) -> bool {
    let Some(info) = parse_itanium_template(name) else {
        return false;
    };
    if info.base_name != "concat_non_cont" || info.template_args.len() != 2 {
        return false;
    }
    let is_u32 = matches!(
        &info.template_args[0],
        crate::ggml_fingerprint::ItaniumTemplateArg::TypeName(t)
            if t == "j" || t == "unsigned int"
    );
    let dim_zero = info.template_args[1].as_i64() == Some(0);
    is_u32
        && dim_zero
        && meta.args.len() == 27
        && meta.args.iter().all(|x| x.size == 8)
}

/// Decodes an intercepted `concat_non_cont<uint32_t, 0>` launch into [`DecodedGgmlConcatU32Launch`].
pub fn decode_ggml_concat_non_cont_u32_launch(
    meta: &KernelMetadata,
    ptx_kernargs: &[u8],
) -> Option<DecodedGgmlConcatU32Launch> {
    let a = &meta.args;
    if a.len() != 27 {
        return None;
    }
    let src0_ptr = read_le_u64(ptx_kernargs, a[0].offset as usize)?;
    let src1_ptr = read_le_u64(ptx_kernargs, a[1].offset as usize)?;
    let dst_ptr = read_le_u64(ptx_kernargs, a[2].offset as usize)?;
    if src0_ptr == 0 || src1_ptr == 0 || dst_ptr == 0 {
        return None;
    }
    let ne00 = u32::try_from(read_le_i64(ptx_kernargs, a[3].offset as usize)?).ok()?;
    let ne01 = u64::try_from(read_le_i64(ptx_kernargs, a[4].offset as usize)?).ok()?;
    let ne02 = u64::try_from(read_le_i64(ptx_kernargs, a[5].offset as usize)?).ok()?;
    let ne03 = u64::try_from(read_le_i64(ptx_kernargs, a[6].offset as usize)?).ok()?;
    let nb00 = read_le_u64(ptx_kernargs, a[7].offset as usize)?;
    let nb01 = read_le_u64(ptx_kernargs, a[8].offset as usize)?;
    let nb02 = read_le_u64(ptx_kernargs, a[9].offset as usize)?;
    let nb03 = read_le_u64(ptx_kernargs, a[10].offset as usize)?;

    let ne10 = u32::try_from(read_le_i64(ptx_kernargs, a[11].offset as usize)?).ok()?;
    let ne11 = u64::try_from(read_le_i64(ptx_kernargs, a[12].offset as usize)?).ok()?;
    let ne12 = u64::try_from(read_le_i64(ptx_kernargs, a[13].offset as usize)?).ok()?;
    let ne13 = u64::try_from(read_le_i64(ptx_kernargs, a[14].offset as usize)?).ok()?;
    let nb10 = read_le_u64(ptx_kernargs, a[15].offset as usize)?;
    let nb11 = read_le_u64(ptx_kernargs, a[16].offset as usize)?;
    let nb12 = read_le_u64(ptx_kernargs, a[17].offset as usize)?;
    let nb13 = read_le_u64(ptx_kernargs, a[18].offset as usize)?;

    let ne0 = u32::try_from(read_le_i64(ptx_kernargs, a[19].offset as usize)?).ok()?;
    let ne1 = u32::try_from(read_le_i64(ptx_kernargs, a[20].offset as usize)?).ok()?;
    let ne2 = u32::try_from(read_le_i64(ptx_kernargs, a[21].offset as usize)?).ok()?;
    let ne3 = u32::try_from(read_le_i64(ptx_kernargs, a[22].offset as usize)?).ok()?;
    let nb0 = read_le_u64(ptx_kernargs, a[23].offset as usize)?;
    let nb1 = read_le_u64(ptx_kernargs, a[24].offset as usize)?;
    let nb2 = read_le_u64(ptx_kernargs, a[25].offset as usize)?;
    let nb3 = read_le_u64(ptx_kernargs, a[26].offset as usize)?;

    if nb00 != 4
        || nb10 != 4
        || nb0 != 4
        || ne0 == 0
        || ne1 == 0
        || ne2 == 0
        || ne3 == 0
        || ne00.checked_add(ne10) != Some(ne0)
        || ne01 < u64::from(ne1)
        || ne02 < u64::from(ne2)
        || ne03 < u64::from(ne3)
        || ne11 < u64::from(ne1)
        || ne12 < u64::from(ne2)
        || ne13 < u64::from(ne3)
    {
        return None;
    }

    let n_rows = u64::from(ne1)
        .checked_mul(u64::from(ne2))?
        .checked_mul(u64::from(ne3))?;
    let n_rows_u32 = u32::try_from(n_rows).ok()?;
    if n_rows_u32 == 0 {
        return None;
    }

    let lanes_per_row: u32 = if ne0 <= 64 {
        16
    } else if ne0 <= 128 {
        32
    } else if ne0 <= 256 {
        64
    } else {
        256
    };
    let rows_per_wg = GGML_CONCAT_NON_CONT_U32_THREADS / lanes_per_row;
    let grid_x = n_rows_u32.div_ceil(rows_per_wg);

    let span_bytes = |elems0: u32, b1: u64, b2: u64, b3: u64| -> u64 {
        u64::from(ne3.saturating_sub(1))
            .saturating_mul(b3)
            .saturating_add(u64::from(ne2.saturating_sub(1)).saturating_mul(b2))
            .saturating_add(u64::from(ne1.saturating_sub(1)).saturating_mul(b1))
            .saturating_add(u64::from(elems0).saturating_mul(4))
    };

    let mut ka = [0u8; GGML_CONCAT_NON_CONT_U32_KERNARG_BYTES as usize];
    for (idx, v) in [
        src0_ptr, src1_ptr, dst_ptr, nb01, nb02, nb03, nb11, nb12, nb13, nb1, nb2, nb3,
    ]
    .iter()
    .enumerate()
    {
        ka[idx * 8..(idx + 1) * 8].copy_from_slice(&v.to_le_bytes());
    }
    for (idx, v) in [
        ne00,
        ne10,
        ne0,
        ne1,
        ne2,
        ne3,
        n_rows_u32,
        lanes_per_row,
        rows_per_wg,
        0,
        0,
        0,
    ]
    .iter()
    .enumerate()
    {
        ka[96 + idx * 4..96 + (idx + 1) * 4].copy_from_slice(&v.to_le_bytes());
    }

    Some(DecodedGgmlConcatU32Launch {
        src0_ptr,
        src1_ptr,
        dst_ptr,
        src0_bytes: span_bytes(ne00, nb01, nb02, nb03),
        src1_bytes: span_bytes(ne10, nb11, nb12, nb13),
        dst_bytes: span_bytes(ne0, nb1, nb2, nb3),
        grid_dim: [grid_x, 1, 1],
        block_dim: [GGML_CONCAT_NON_CONT_U32_THREADS, 1, 1],
        kernarg: ka,
    })
}

/// Packs a `64`-byte kernarg buffer for [`GGML_UNARY_GATED_Q8_1_KERNEL_NAME`].
#[allow(clippy::too_many_arguments)]
pub fn pack_ggml_unary_gated_q8_1_kernargs(
    x_ptr: u64,
    g_ptr: u64,
    dst_f32_ptr: u64,
    dst_q8_1_ptr: u64,
    n_cols: u32,
    nrows: u32,
    o0: u32,
    o1: u32,
    kx_padded: u32,
    stride_row_q8_blocks: u32,
) -> [u8; GGML_UNARY_GATED_Q8_1_KERNARG_BYTES as usize] {
    let mut ka = [0u8; GGML_UNARY_GATED_Q8_1_KERNARG_BYTES as usize];
    ka[0..8].copy_from_slice(&x_ptr.to_le_bytes());
    ka[8..16].copy_from_slice(&g_ptr.to_le_bytes());
    ka[16..24].copy_from_slice(&dst_f32_ptr.to_le_bytes());
    ka[24..32].copy_from_slice(&dst_q8_1_ptr.to_le_bytes());
    ka[32..36].copy_from_slice(&n_cols.to_le_bytes());
    ka[36..40].copy_from_slice(&nrows.to_le_bytes());
    ka[40..44].copy_from_slice(&o0.to_le_bytes());
    ka[44..48].copy_from_slice(&o1.to_le_bytes());
    ka[48..52].copy_from_slice(&kx_padded.to_le_bytes());
    ka[52..56].copy_from_slice(&stride_row_q8_blocks.to_le_bytes());
    ka
}

pub(crate) fn append_hybrid_ops_metadata(target: IsaTarget, metas: &mut Vec<KernelMetadata>) {
    metas.push(bf16_gemv_w64_kernel_metadata(target));
    metas.push(topk_moe_w64_kernel_metadata(target));
    metas.push(gdn_f32_d128_kernel_metadata(target));
    metas.push(concat_non_cont_u32_kernel_metadata(target));
    metas.push(unary_gated_q8_1_kernel_metadata(target));
}

#[allow(clippy::too_many_arguments)]
fn emit_wave_reduce_f32_all(
    out: &mut String,
    kname: &str,
    pfx: &str,
    tid_var: &str,
    bperm_addr_var: &str,
    init_val: &str,
    is_wave64: bool,
    is_max: bool,
) -> String {
    let mut cur = init_val.to_owned();
    for (step, mask) in [(16, 16415), (8, 8223), (4, 4127), (2, 2079), (1, 1055)] {
        let _ = write!(
            out,
            "  %{pfx}_ri_{step} = bitcast float {cur} to i32\n\
             \x20 %{pfx}_sw_{step} = call i32 @llvm.amdgcn.ds.swizzle(i32 %{pfx}_ri_{step}, i32 {mask})\n\
             \x20 %{pfx}_rf_{step} = bitcast i32 %{pfx}_sw_{step} to float\n"
        );
        if is_max {
            let _ = writeln!(
                out,
                "  %{pfx}_rs_{step} = call float @llvm.maxnum.f32(float {cur}, float %{pfx}_rf_{step})"
            );
        } else {
            let _ = writeln!(out, "  %{pfx}_rs_{step} = fadd float {cur}, %{pfx}_rf_{step}");
        }
        cur = format!("%{pfx}_rs_{step}");
    }
    if is_wave64 {
        let _ = write!(
            out,
            "  %{pfx}_b32 = bitcast float {cur} to i32\n\
             \x20 %{pfx}_bp_i = call i32 @llvm.amdgcn.ds.bpermute(i32 {bperm_addr_var}, i32 %{pfx}_b32)\n\
             \x20 %{pfx}_bp = bitcast i32 %{pfx}_bp_i to float\n"
        );
        if is_max {
            let _ = writeln!(
                out,
                "  %{pfx}_all = call float @llvm.maxnum.f32(float {cur}, float %{pfx}_bp)"
            );
        } else {
            let _ = writeln!(out, "  %{pfx}_all = fadd float {cur}, %{pfx}_bp");
        }
        return format!("%{pfx}_all");
    }
    let _ = write!(
        out,
        "  %{pfx}_w32_l = and i32 {tid_var}, 31\n\
         \x20 %{pfx}_w32_w = lshr i32 {tid_var}, 5\n\
         \x20 %{pfx}_w32_is0 = icmp eq i32 %{pfx}_w32_l, 0\n\
         \x20 br i1 %{pfx}_w32_is0, label %{pfx}_lwr, label %{pfx}_lsync\n\n\
         {pfx}_lwr:\n\
         \x20 %{pfx}_lp = getelementptr inbounds float, ptr addrspace(3) @{kname}.lds_f, i32 %{pfx}_w32_w\n\
         \x20 store float {cur}, ptr addrspace(3) %{pfx}_lp, align 4\n\
         \x20 br label %{pfx}_lsync\n\n\
         {pfx}_lsync:\n\
         \x20 fence syncscope(\"workgroup\") release\n\
         \x20 call void @llvm.amdgcn.s.barrier()\n\
         \x20 fence syncscope(\"workgroup\") acquire\n\
         \x20 %{pfx}_other_w = xor i32 %{pfx}_w32_w, 1\n\
         \x20 %{pfx}_rp = getelementptr inbounds float, ptr addrspace(3) @{kname}.lds_f, i32 %{pfx}_other_w\n\
         \x20 %{pfx}_ov = load float, ptr addrspace(3) %{pfx}_rp, align 4\n"
    );
    if is_max {
        let _ = writeln!(
            out,
            "  %{pfx}_all = call float @llvm.maxnum.f32(float {cur}, float %{pfx}_ov)"
        );
    } else {
        let _ = writeln!(out, "  %{pfx}_all = fadd float {cur}, %{pfx}_ov");
    }
    format!("%{pfx}_all")
}

#[allow(clippy::too_many_arguments)]
fn emit_wave_argmax_f32_all(
    out: &mut String,
    kname: &str,
    pfx: &str,
    tid_var: &str,
    bperm_addr_var: &str,
    init_val: &str,
    init_idx: &str,
    is_wave64: bool,
) -> (String, String) {
    let mut cur_v = init_val.to_owned();
    let mut cur_i = init_idx.to_owned();
    for (step, mask) in [(16, 16415), (8, 8223), (4, 4127), (2, 2079), (1, 1055)] {
        let _ = write!(
            out,
            "  %{pfx}_vi_{step} = bitcast float {cur_v} to i32\n\
             \x20 %{pfx}_swv_{step} = call i32 @llvm.amdgcn.ds.swizzle(i32 %{pfx}_vi_{step}, i32 {mask})\n\
             \x20 %{pfx}_ov_{step} = bitcast i32 %{pfx}_swv_{step} to float\n\
             \x20 %{pfx}_oi_{step} = call i32 @llvm.amdgcn.ds.swizzle(i32 {cur_i}, i32 {mask})\n\
             \x20 %{pfx}_gt_{step} = fcmp ogt float %{pfx}_ov_{step}, {cur_v}\n\
             \x20 %{pfx}_eq_{step} = fcmp oeq float %{pfx}_ov_{step}, {cur_v}\n\
             \x20 %{pfx}_lti_{step} = icmp slt i32 %{pfx}_oi_{step}, {cur_i}\n\
             \x20 %{pfx}_tie_{step} = and i1 %{pfx}_eq_{step}, %{pfx}_lti_{step}\n\
             \x20 %{pfx}_tk_{step} = or i1 %{pfx}_gt_{step}, %{pfx}_tie_{step}\n\
             \x20 %{pfx}_nv_{step} = select i1 %{pfx}_tk_{step}, float %{pfx}_ov_{step}, float {cur_v}\n\
             \x20 %{pfx}_ni_{step} = select i1 %{pfx}_tk_{step}, i32 %{pfx}_oi_{step}, i32 {cur_i}\n"
        );
        cur_v = format!("%{pfx}_nv_{step}");
        cur_i = format!("%{pfx}_ni_{step}");
    }
    if is_wave64 {
        let _ = write!(
            out,
            "  %{pfx}_bv = bitcast float {cur_v} to i32\n\
             \x20 %{pfx}_ov32_i = call i32 @llvm.amdgcn.ds.bpermute(i32 {bperm_addr_var}, i32 %{pfx}_bv)\n\
             \x20 %{pfx}_ov32 = bitcast i32 %{pfx}_ov32_i to float\n\
             \x20 %{pfx}_oi32 = call i32 @llvm.amdgcn.ds.bpermute(i32 {bperm_addr_var}, i32 {cur_i})\n\
             \x20 %{pfx}_gt32 = fcmp ogt float %{pfx}_ov32, {cur_v}\n\
             \x20 %{pfx}_eq32 = fcmp oeq float %{pfx}_ov32, {cur_v}\n\
             \x20 %{pfx}_lti32 = icmp slt i32 %{pfx}_oi32, {cur_i}\n\
             \x20 %{pfx}_tie32 = and i1 %{pfx}_eq32, %{pfx}_lti32\n\
             \x20 %{pfx}_tk32 = or i1 %{pfx}_gt32, %{pfx}_tie32\n\
             \x20 %{pfx}_gv = select i1 %{pfx}_tk32, float %{pfx}_ov32, float {cur_v}\n\
             \x20 %{pfx}_gi = select i1 %{pfx}_tk32, i32 %{pfx}_oi32, i32 {cur_i}\n"
        );
        return (format!("%{pfx}_gv"), format!("%{pfx}_gi"));
    }
    let _ = write!(
        out,
        "  %{pfx}_w32_l = and i32 {tid_var}, 31\n\
         \x20 %{pfx}_w32_w = lshr i32 {tid_var}, 5\n\
         \x20 %{pfx}_w32_is0 = icmp eq i32 %{pfx}_w32_l, 0\n\
         \x20 br i1 %{pfx}_w32_is0, label %{pfx}_lwr, label %{pfx}_lsync\n\n\
         {pfx}_lwr:\n\
         \x20 %{pfx}_lvp = getelementptr inbounds float, ptr addrspace(3) @{kname}.lds_f, i32 %{pfx}_w32_w\n\
         \x20 %{pfx}_lip = getelementptr inbounds i32, ptr addrspace(3) @{kname}.lds_i, i32 %{pfx}_w32_w\n\
         \x20 store float {cur_v}, ptr addrspace(3) %{pfx}_lvp, align 4\n\
         \x20 store i32 {cur_i}, ptr addrspace(3) %{pfx}_lip, align 4\n\
         \x20 br label %{pfx}_lsync\n\n\
         {pfx}_lsync:\n\
         \x20 fence syncscope(\"workgroup\") release\n\
         \x20 call void @llvm.amdgcn.s.barrier()\n\
         \x20 fence syncscope(\"workgroup\") acquire\n\
         \x20 %{pfx}_ow = xor i32 %{pfx}_w32_w, 1\n\
         \x20 %{pfx}_rvp = getelementptr inbounds float, ptr addrspace(3) @{kname}.lds_f, i32 %{pfx}_ow\n\
         \x20 %{pfx}_rip = getelementptr inbounds i32, ptr addrspace(3) @{kname}.lds_i, i32 %{pfx}_ow\n\
         \x20 %{pfx}_ov32 = load float, ptr addrspace(3) %{pfx}_rvp, align 4\n\
         \x20 %{pfx}_oi32 = load i32, ptr addrspace(3) %{pfx}_rip, align 4\n\
         \x20 %{pfx}_gt32 = fcmp ogt float %{pfx}_ov32, {cur_v}\n\
         \x20 %{pfx}_eq32 = fcmp oeq float %{pfx}_ov32, {cur_v}\n\
         \x20 %{pfx}_lti32 = icmp slt i32 %{pfx}_oi32, {cur_i}\n\
         \x20 %{pfx}_tie32 = and i1 %{pfx}_eq32, %{pfx}_lti32\n\
         \x20 %{pfx}_tk32 = or i1 %{pfx}_gt32, %{pfx}_tie32\n\
         \x20 %{pfx}_gv = select i1 %{pfx}_tk32, float %{pfx}_ov32, float {cur_v}\n\
         \x20 %{pfx}_gi = select i1 %{pfx}_tk32, i32 %{pfx}_oi32, i32 {cur_i}\n"
    );
    (format!("%{pfx}_gv"), format!("%{pfx}_gi"))
}

fn emit_bf16_gemv_w64_kernel(out: &mut String, target: IsaTarget, attr_idx: u32) {
    let kname = GGML_BF16_GEMV_W64_KERNEL_NAME;
    let is_wave64 = target.native_wave_size() == 64;
    if !is_wave64 {
        let _ = writeln!(
            out,
            "@{kname}.lds_f = internal unnamed_addr addrspace(3) global [2 x float] poison, align 8"
        );
    }
    let _ = writeln!(
        out,
        "define amdgpu_kernel void @{kname}(\
         ptr addrspace(1) readonly %x_ptr, \
         ptr addrspace(1) readonly %y_ptr, \
         ptr addrspace(1) readonly %x_bias_ptr, \
         ptr addrspace(1) writeonly %dst_ptr, \
         i32 %ncols2, i32 %nrows, i32 %stride_row, \
         i32 %channel_ratio, i32 %stride_channel_x, i32 %stride_channel_y, i32 %stride_channel_dst, \
         i32 %sample_ratio, i32 %stride_sample_x, i32 %stride_sample_y, i32 %stride_sample_dst, \
         i32 %_pad) #{attr_idx} {{"
    );
    let _ = write!(
        out,
        "entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %row = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %ch_dst = call i32 @llvm.amdgcn.workgroup.id.y()\n\
         \x20 %sp_dst = call i32 @llvm.amdgcn.workgroup.id.z()\n\
         \x20 %row_ok = icmp ult i32 %row, %nrows\n\
         \x20 %cr_pos = icmp ugt i32 %channel_ratio, 0\n\
         \x20 %cr_safe = select i1 %cr_pos, i32 %channel_ratio, i32 1\n\
         \x20 %ch_x = udiv i32 %ch_dst, %cr_safe\n\
         \x20 %sr_pos = icmp ugt i32 %sample_ratio, 0\n\
         \x20 %sr_safe = select i1 %sr_pos, i32 %sample_ratio, i32 1\n\
         \x20 %sp_x = udiv i32 %sp_dst, %sr_safe\n\
         \x20 %row64 = zext i32 %row to i64\n\
         \x20 %sr64 = zext i32 %stride_row to i64\n\
         \x20 %ch_x64 = zext i32 %ch_x to i64\n\
         \x20 %sp_x64 = zext i32 %sp_x to i64\n\
         \x20 %scx64 = zext i32 %stride_channel_x to i64\n\
         \x20 %ssx64 = zext i32 %stride_sample_x to i64\n\
         \x20 %x_o0 = mul i64 %sp_x64, %ssx64\n\
         \x20 %x_o1 = mul i64 %ch_x64, %scx64\n\
         \x20 %x_o2 = mul i64 %row64, %sr64\n\
         \x20 %x_o01 = add i64 %x_o0, %x_o1\n\
         \x20 %x_base = add i64 %x_o01, %x_o2\n\
         \x20 %x_row_p = getelementptr inbounds i16, ptr addrspace(1) %x_ptr, i64 %x_base\n\
         \x20 %ch_y64 = zext i32 %ch_dst to i64\n\
         \x20 %sp_y64 = zext i32 %sp_dst to i64\n\
         \x20 %scy64 = zext i32 %stride_channel_y to i64\n\
         \x20 %ssy64 = zext i32 %stride_sample_y to i64\n\
         \x20 %y_o0 = mul i64 %sp_y64, %ssy64\n\
         \x20 %y_o1 = mul i64 %ch_y64, %scy64\n\
         \x20 %y_base = add i64 %y_o0, %y_o1\n\
         \x20 %y_row_p = getelementptr inbounds float, ptr addrspace(1) %y_ptr, i64 %y_base\n\
         \x20 %nvec4 = lshr i32 %ncols2, 1\n\
         \x20 %has_tail2_bit = and i32 %ncols2, 1\n\
         \x20 %has_tail2 = icmp ne i32 %has_tail2_bit, 0\n\
         \x20 %v4_gt0 = icmp ugt i32 %nvec4, 0\n\
         \x20 %in_v4 = icmp ult i32 %tid, %nvec4\n\
         \x20 %enter_v4 = and i1 %row_ok, %v4_gt0\n\
         \x20 %enter_loop = and i1 %enter_v4, %in_v4\n\
         \x20 br i1 %enter_loop, label %v4_loop, label %after_v4\n\n\
         v4_loop:\n\
         \x20 %i4 = phi i32 [ %tid, %entry ], [ %i4_next, %v4_loop ]\n\
         \x20 %acc = phi float [ 0.0, %entry ], [ %s3, %v4_loop ]\n\
         \x20 %i4_64 = zext i32 %i4 to i64\n\
         \x20 %xp4 = getelementptr inbounds <4 x i16>, ptr addrspace(1) %x_row_p, i64 %i4_64\n\
         \x20 %yp4 = getelementptr inbounds <4 x float>, ptr addrspace(1) %y_row_p, i64 %i4_64\n\
         \x20 %x16 = load <4 x i16>, ptr addrspace(1) %xp4, align 2\n\
         \x20 %yf = load <4 x float>, ptr addrspace(1) %yp4, align 4\n\
         \x20 %x32 = zext <4 x i16> %x16 to <4 x i32>\n\
         \x20 %xsh = shl <4 x i32> %x32, <i32 16, i32 16, i32 16, i32 16>\n\
         \x20 %xf = bitcast <4 x i32> %xsh to <4 x float>\n\
         \x20 %x0 = extractelement <4 x float> %xf, i32 0\n\
         \x20 %x1 = extractelement <4 x float> %xf, i32 1\n\
         \x20 %x2 = extractelement <4 x float> %xf, i32 2\n\
         \x20 %x3 = extractelement <4 x float> %xf, i32 3\n\
         \x20 %y0 = extractelement <4 x float> %yf, i32 0\n\
         \x20 %y1 = extractelement <4 x float> %yf, i32 1\n\
         \x20 %y2 = extractelement <4 x float> %yf, i32 2\n\
         \x20 %y3 = extractelement <4 x float> %yf, i32 3\n\
         \x20 %s0 = call float @llvm.fma.f32(float %x0, float %y0, float %acc)\n\
         \x20 %s1 = call float @llvm.fma.f32(float %x1, float %y1, float %s0)\n\
         \x20 %s2 = call float @llvm.fma.f32(float %x2, float %y2, float %s1)\n\
         \x20 %s3 = call float @llvm.fma.f32(float %x3, float %y3, float %s2)\n\
         \x20 %i4_next = add i32 %i4, 64\n\
         \x20 %more4 = icmp ult i32 %i4_next, %nvec4\n\
         \x20 br i1 %more4, label %v4_loop, label %after_v4\n\n\
         after_v4:\n\
         \x20 %sum_v4 = phi float [ 0.0, %entry ], [ %s3, %v4_loop ]\n\
         \x20 %is_t0 = icmp eq i32 %tid, 0\n\
         \x20 %do_tail0 = and i1 %row_ok, %has_tail2\n\
         \x20 %do_tail = and i1 %do_tail0, %is_t0\n\
         \x20 br i1 %do_tail, label %tail2, label %reduce\n\n\
         tail2:\n\
         \x20 %t_off = shl i32 %nvec4, 2\n\
         \x20 %t_off64 = zext i32 %t_off to i64\n\
         \x20 %txp = getelementptr inbounds i16, ptr addrspace(1) %x_row_p, i64 %t_off64\n\
         \x20 %typ = getelementptr inbounds float, ptr addrspace(1) %y_row_p, i64 %t_off64\n\
         \x20 %tx16 = load <2 x i16>, ptr addrspace(1) %txp, align 2\n\
         \x20 %tyf = load <2 x float>, ptr addrspace(1) %typ, align 4\n\
         \x20 %tx32 = zext <2 x i16> %tx16 to <2 x i32>\n\
         \x20 %txsh = shl <2 x i32> %tx32, <i32 16, i32 16>\n\
         \x20 %txf = bitcast <2 x i32> %txsh to <2 x float>\n\
         \x20 %tx0 = extractelement <2 x float> %txf, i32 0\n\
         \x20 %tx1 = extractelement <2 x float> %txf, i32 1\n\
         \x20 %ty0 = extractelement <2 x float> %tyf, i32 0\n\
         \x20 %ty1 = extractelement <2 x float> %tyf, i32 1\n\
         \x20 %ts0 = call float @llvm.fma.f32(float %tx0, float %ty0, float %sum_v4)\n\
         \x20 %ts1 = call float @llvm.fma.f32(float %tx1, float %ty1, float %ts0)\n\
         \x20 br label %reduce\n\n\
         reduce:\n\
         \x20 %part = phi float [ %sum_v4, %after_v4 ], [ %ts1, %tail2 ]\n\
         \x20 %xor32 = xor i32 %tid, 32\n\
         \x20 %baddr = shl i32 %xor32, 2\n"
    );
    let tot = emit_wave_reduce_f32_all(out, kname, "bf", "%tid", "%baddr", "%part", is_wave64, false);
    let _ = write!(
        out,
        "  %do_wr = and i1 %is_t0, %row_ok\n\
         \x20 br i1 %do_wr, label %write_out, label %exit\n\n\
         write_out:\n\
         \x20 %scdst64 = zext i32 %stride_channel_dst to i64\n\
         \x20 %ssdst64 = zext i32 %stride_sample_dst to i64\n\
         \x20 %d_o0 = mul i64 %sp_y64, %ssdst64\n\
         \x20 %d_o1 = mul i64 %ch_y64, %scdst64\n\
         \x20 %d_o01 = add i64 %d_o0, %d_o1\n\
         \x20 %d_idx = add i64 %d_o01, %row64\n\
         \x20 %has_bias = icmp ne ptr addrspace(1) %x_bias_ptr, null\n\
         \x20 br i1 %has_bias, label %add_bias, label %store_dst\n\n\
         add_bias:\n\
         \x20 %bp = getelementptr inbounds float, ptr addrspace(1) %x_bias_ptr, i64 %d_idx\n\
         \x20 %bv = load float, ptr addrspace(1) %bp, align 4\n\
         \x20 %with_b = fadd float {tot}, %bv\n\
         \x20 br label %store_dst\n\n\
         store_dst:\n\
         \x20 %out_v = phi float [ {tot}, %write_out ], [ %with_b, %add_bias ]\n\
         \x20 %dp = getelementptr inbounds float, ptr addrspace(1) %dst_ptr, i64 %d_idx\n\
         \x20 store float %out_v, ptr addrspace(1) %dp, align 4\n\
         \x20 br label %exit\n\n\
         exit:\n\
         \x20 ret void\n\
         }}\n\n"
    );
}

fn emit_topk_moe_w64_kernel(out: &mut String, target: IsaTarget, attr_idx: u32) {
    let kname = GGML_TOPK_MOE_W64_KERNEL_NAME;
    let is_wave64 = target.native_wave_size() == 64;
    let log2e_bits = core::f32::consts::LOG2_E.to_bits() as i32;
    let ln2_bits = core::f32::consts::LN_2.to_bits() as i32;
    let twenty_ln2 = 20.0f32.to_bits() as i32;
    let ninf_bits = f32::NEG_INFINITY.to_bits() as i32;
    let nfltmax_bits = (-f32::MAX).to_bits() as i32;
    if !is_wave64 {
        let _ = write!(
            out,
            "@{kname}.lds_f = internal unnamed_addr addrspace(3) global [2 x float] poison, align 8\n\
             @{kname}.lds_i = internal unnamed_addr addrspace(3) global [2 x i32] poison, align 8\n"
        );
    }
    let _ = writeln!(
        out,
        "define amdgpu_kernel void @{kname}(\
         ptr addrspace(1) readonly %logits_ptr, \
         ptr addrspace(1) writeonly %weights_ptr, \
         ptr addrspace(1) writeonly %ids_ptr, \
         i32 %n_rows, i32 %n_expert_used, float %clamp_val, float %scale_val, \
         float %norm_bias, i32 %flags, i32 %_pad0, i32 %_pad1) #{attr_idx} {{"
    );
    let _ = write!(
        out,
        "entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %row = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %row_ok = icmp ult i32 %row, %n_rows\n\
         \x20 br i1 %row_ok, label %row_active, label %exit\n\n\
         row_active:\n\
         \x20 %xor32 = xor i32 %tid, 32\n\
         \x20 %baddr = shl i32 %xor32, 2\n\
         \x20 %log2e = bitcast i32 {log2e_bits} to float\n\
         \x20 %ln2 = bitcast i32 {ln2_bits} to float\n\
         \x20 %twenty = bitcast i32 {twenty_ln2} to float\n\
         \x20 %ninf = bitcast i32 {ninf_bits} to float\n\
         \x20 %nfltmax = bitcast i32 {nfltmax_bits} to float\n\
         \x20 %row64 = zext i32 %row to i64\n\
         \x20 %row256 = shl i64 %row64, 8\n\
         \x20 %tid64 = zext i32 %tid to i64\n"
    );
    for i in 0..4u32 {
        let off = i * 64;
        let _ = write!(
            out,
            "  %eidx_{i} = add i32 %tid, {off}\n\
             \x20 %loff_{i} = add i64 %row256, {off}\n\
             \x20 %lidx_{i} = add i64 %loff_{i}, %tid64\n\
             \x20 %lp_{i} = getelementptr inbounds float, ptr addrspace(1) %logits_ptr, i64 %lidx_{i}\n\
             \x20 %lv_{i} = load float, ptr addrspace(1) %lp_{i}, align 4\n"
        );
    }
    let _ = write!(
        out,
        "  %f_delay = and i32 %flags, 8\n\
         \x20 %is_delay = icmp ne i32 %f_delay, 0\n\
         \x20 br i1 %is_delay, label %after_act, label %do_act\n\n\
         do_act:\n\
         \x20 %f_sig = and i32 %flags, 1\n\
         \x20 %is_sig = icmp ne i32 %f_sig, 0\n\
         \x20 %f_sp = and i32 %flags, 2\n\
         \x20 %is_sp = icmp ne i32 %f_sp, 0\n\
         \x20 br i1 %is_sig, label %act_sigmoid, label %chk_sp\n\n\
         chk_sp:\n\
         \x20 br i1 %is_sp, label %act_softplus, label %act_softmax\n\n\
         act_sigmoid:\n"
    );
    for i in 0..4u32 {
        let _ = write!(
            out,
            "  %sig_n_{i} = fneg float %lv_{i}\n\
             \x20 %sig_e_{i} = fmul float %sig_n_{i}, %log2e\n\
             \x20 %sig_p_{i} = call float @llvm.exp2.f32(float %sig_e_{i})\n\
             \x20 %sig_d_{i} = fadd float 1.0, %sig_p_{i}\n\
             \x20 %sig_v_{i} = fdiv float 1.0, %sig_d_{i}\n"
        );
    }
    out.push_str("  br label %after_act\n\nact_softplus:\n");
    for i in 0..4u32 {
        let _ = write!(
            out,
            "  %sp_e_{i} = fmul float %lv_{i}, %log2e\n\
             \x20 %sp_ex_{i} = call float @llvm.exp2.f32(float %sp_e_{i})\n\
             \x20 %sp_1p_{i} = fadd float 1.0, %sp_ex_{i}\n\
             \x20 %sp_lg_{i} = call float @llvm.log2.f32(float %sp_1p_{i})\n\
             \x20 %sp_ln_{i} = fmul float %sp_lg_{i}, %ln2\n\
             \x20 %sp_gt_{i} = fcmp ogt float %lv_{i}, %twenty\n\
             \x20 %sp_cl_{i} = select i1 %sp_gt_{i}, float %lv_{i}, float %sp_ln_{i}\n\
             \x20 %sp_v_{i} = call float @llvm.sqrt.f32(float %sp_cl_{i})\n"
        );
    }
    out.push_str(
        "  br label %after_act\n\n\
         act_softmax:\n\
         \x20 %sm_m01 = call float @llvm.maxnum.f32(float %lv_0, float %lv_1)\n\
         \x20 %sm_m23 = call float @llvm.maxnum.f32(float %lv_2, float %lv_3)\n\
         \x20 %sm_tmax = call float @llvm.maxnum.f32(float %sm_m01, float %sm_m23)\n",
    );
    let sm_gmax = emit_wave_reduce_f32_all(
        out,
        kname,
        "smx",
        "%tid",
        "%baddr",
        "%sm_tmax",
        is_wave64,
        true,
    );
    for i in 0..4u32 {
        let _ = write!(
            out,
            "  %sm_d_{i} = fsub float %lv_{i}, {sm_gmax}\n\
             \x20 %sm_el_{i} = fmul float %sm_d_{i}, %log2e\n\
             \x20 %sm_e_{i} = call float @llvm.exp2.f32(float %sm_el_{i})\n"
        );
    }
    out.push_str(
        "  %sm_s01 = fadd float %sm_e_0, %sm_e_1\n\
         \x20 %sm_s23 = fadd float %sm_e_2, %sm_e_3\n\
         \x20 %sm_tsum = fadd float %sm_s01, %sm_s23\n",
    );
    let sm_gsum = emit_wave_reduce_f32_all(
        out,
        kname,
        "sms",
        "%tid",
        "%baddr",
        "%sm_tsum",
        is_wave64,
        false,
    );
    let _ = writeln!(out, "  %sm_inv = fdiv float 1.0, {sm_gsum}");
    for i in 0..4u32 {
        let _ = writeln!(out, "  %sm_w_{i} = fmul float %sm_e_{i}, %sm_inv");
    }
    let sm_pred = if is_wave64 { "%act_softmax" } else { "%sms_lsync" };
    let norm_pred = if is_wave64 { "%do_norm" } else { "%wn_lsync" };
    let dsm_pred = if is_wave64 { "%do_delay_sm" } else { "%dsms_lsync" };
    out.push_str("  br label %after_act\n\nafter_act:\n");
    for i in 0..4u32 {
        let _ = writeln!(
            out,
            "  %aw_{i} = phi float [ %lv_{i}, %row_active ], [ %sig_v_{i}, %act_sigmoid ], [ %sp_v_{i}, %act_softplus ], [ %sm_w_{i}, {sm_pred} ]"
        );
    }
    for i in 0..4u32 {
        let _ = write!(
            out,
            "  %isnan_{i} = fcmp uno float %aw_{i}, 0.0\n\
             \x20 %w_init_{i} = select i1 %isnan_{i}, float %nfltmax, float %aw_{i}\n"
        );
    }
    out.push_str(
        "  %has_k0 = icmp ugt i32 %n_expert_used, 0\n\
         \x20 br i1 %has_k0, label %topk_loop, label %topk_done\n\n\
         topk_loop:\n\
         \x20 %k = phi i32 [ 0, %after_act ], [ %k_next, %topk_latch ]\n\
         \x20 %w0 = phi float [ %w_init_0, %after_act ], [ %w0_next, %topk_latch ]\n\
         \x20 %w1 = phi float [ %w_init_1, %after_act ], [ %w1_next, %topk_latch ]\n\
         \x20 %w2 = phi float [ %w_init_2, %after_act ], [ %w2_next, %topk_latch ]\n\
         \x20 %w3 = phi float [ %w_init_3, %after_act ], [ %w3_next, %topk_latch ]\n\
         \x20 %out_w = phi float [ 0.0, %after_act ], [ %out_w_next, %topk_latch ]\n\
         \x20 %out_id = phi i32 [ 0, %after_act ], [ %out_id_next, %topk_latch ]\n\
         \x20 %gt1 = fcmp ogt float %w1, %w0\n\
         \x20 %bw01 = select i1 %gt1, float %w1, float %w0\n\
         \x20 %bi01 = select i1 %gt1, i32 %eidx_1, i32 %eidx_0\n\
         \x20 %gt2 = fcmp ogt float %w2, %bw01\n\
         \x20 %bw02 = select i1 %gt2, float %w2, float %bw01\n\
         \x20 %bi02 = select i1 %gt2, i32 %eidx_2, i32 %bi01\n\
         \x20 %gt3 = fcmp ogt float %w3, %bw02\n\
         \x20 %bw_loc = select i1 %gt3, float %w3, float %bw02\n\
         \x20 %bi_loc = select i1 %gt3, i32 %eidx_3, i32 %bi02\n",
    );
    let (g_max_w, g_max_exp) = emit_wave_argmax_f32_all(
        out,
        kname,
        "tk",
        "%tid",
        "%baddr",
        "%bw_loc",
        "%bi_loc",
        is_wave64,
    );
    let _ = write!(
        out,
        "  %win_lane = and i32 {g_max_exp}, 63\n\
         \x20 %win_slot = lshr i32 {g_max_exp}, 6\n\
         \x20 %is_wlane = icmp eq i32 %tid, %win_lane\n\
         \x20 br label %topk_latch\n\n\
         topk_latch:\n\
         \x20 %ms0 = icmp eq i32 %win_slot, 0\n\
         \x20 %ms1 = icmp eq i32 %win_slot, 1\n\
         \x20 %ms2 = icmp eq i32 %win_slot, 2\n\
         \x20 %ms3 = icmp eq i32 %win_slot, 3\n\
         \x20 %m0 = and i1 %is_wlane, %ms0\n\
         \x20 %m1 = and i1 %is_wlane, %ms1\n\
         \x20 %m2 = and i1 %is_wlane, %ms2\n\
         \x20 %m3 = and i1 %is_wlane, %ms3\n\
         \x20 %w0_next = select i1 %m0, float %ninf, float %w0\n\
         \x20 %w1_next = select i1 %m1, float %ninf, float %w1\n\
         \x20 %w2_next = select i1 %m2, float %ninf, float %w2\n\
         \x20 %w3_next = select i1 %m3, float %ninf, float %w3\n\
         \x20 %is_k = icmp eq i32 %tid, %k\n\
         \x20 %out_w_next = select i1 %is_k, float {g_max_w}, float %out_w\n\
         \x20 %out_id_next = select i1 %is_k, i32 {g_max_exp}, i32 %out_id\n\
         \x20 %k_next = add i32 %k, 1\n\
         \x20 %more_k = icmp ult i32 %k_next, %n_expert_used\n\
         \x20 br i1 %more_k, label %topk_loop, label %topk_done\n\n\
         topk_done:\n\
         \x20 %sel_w = phi float [ 0.0, %after_act ], [ %out_w_next, %topk_latch ]\n\
         \x20 %sel_id = phi i32 [ 0, %after_act ], [ %out_id_next, %topk_latch ]\n\
         \x20 %in_k = icmp ult i32 %tid, %n_expert_used\n\
         \x20 %f_norm = and i32 %flags, 4\n\
         \x20 %is_norm = icmp ne i32 %f_norm, 0\n\
         \x20 br i1 %is_norm, label %do_norm, label %chk_delay_sm\n\n\
         do_norm:\n\
         \x20 %n_part = select i1 %in_k, float %sel_w, float 0.0\n",
    );
    let wt_sum = emit_wave_reduce_f32_all(
        out,
        kname,
        "wn",
        "%tid",
        "%baddr",
        "%n_part",
        is_wave64,
        false,
    );
    let _ = write!(
        out,
        "  %wt_clamp = call float @llvm.maxnum.f32(float {wt_sum}, float %clamp_val)\n\
         \x20 %wt_den = fadd float %wt_clamp, %norm_bias\n\
         \x20 %wt_inv = fdiv float 1.0, %wt_den\n\
         \x20 %norm_w = fmul float %sel_w, %wt_inv\n\
         \x20 br label %final_store\n\n\
         chk_delay_sm:\n\
         \x20 br i1 %is_delay, label %do_delay_sm, label %final_store\n\n\
         do_delay_sm:\n\
         \x20 %dsm_in = select i1 %in_k, float %sel_w, float %ninf\n",
    );
    let dsm_max = emit_wave_reduce_f32_all(
        out,
        kname,
        "dsmx",
        "%tid",
        "%baddr",
        "%dsm_in",
        is_wave64,
        true,
    );
    let _ = write!(
        out,
        "  %dsm_diff = fsub float %sel_w, {dsm_max}\n\
         \x20 %dsm_el = fmul float %dsm_diff, %log2e\n\
         \x20 %dsm_e0 = call float @llvm.exp2.f32(float %dsm_el)\n\
         \x20 %dsm_e = select i1 %in_k, float %dsm_e0, float 0.0\n"
    );
    let dsm_sum = emit_wave_reduce_f32_all(
        out,
        kname,
        "dsms",
        "%tid",
        "%baddr",
        "%dsm_e",
        is_wave64,
        false,
    );
    let _ = write!(
        out,
        "  %dsm_inv = fdiv float 1.0, {dsm_sum}\n\
         \x20 %dsm_w = fmul float %dsm_e, %dsm_inv\n\
         \x20 br label %final_store\n\n\
         final_store:\n\
         \x20 %final_w0 = phi float [ %norm_w, {norm_pred} ], [ %dsm_w, {dsm_pred} ], [ %sel_w, %chk_delay_sm ]\n\
         \x20 br i1 %in_k, label %wr_out, label %exit\n\n\
         wr_out:\n\
         \x20 %scaled_w = fmul float %final_w0, %scale_val\n\
         \x20 %neu64 = zext i32 %n_expert_used to i64\n\
         \x20 %w_base = mul i64 %row64, %neu64\n\
         \x20 %w_idx = add i64 %w_base, %tid64\n\
         \x20 %wp = getelementptr inbounds float, ptr addrspace(1) %weights_ptr, i64 %w_idx\n\
         \x20 store float %scaled_w, ptr addrspace(1) %wp, align 4\n\
         \x20 %id_idx = add i64 %row256, %tid64\n\
         \x20 %idp = getelementptr inbounds i32, ptr addrspace(1) %ids_ptr, i64 %id_idx\n\
         \x20 store i32 %sel_id, ptr addrspace(1) %idp, align 4\n\
         \x20 br label %exit\n\n\
         exit:\n\
         \x20 ret void\n\
         }}\n\n"
    );
}

fn emit_swizzle_reduce_f32(
    out: &mut String,
    pfx: &str,
    init: &str,
    masks: &[(u32, u32)],
    is_max: bool,
) -> String {
    let mut cur = init.to_owned();
    for &(step, mask) in masks {
        let _ = write!(
            out,
            "  %{pfx}_ri_{step} = bitcast float {cur} to i32\n\
             \x20 %{pfx}_sw_{step} = call i32 @llvm.amdgcn.ds.swizzle(i32 %{pfx}_ri_{step}, i32 {mask})\n\
             \x20 %{pfx}_rf_{step} = bitcast i32 %{pfx}_sw_{step} to float\n"
        );
        if is_max {
            let _ = writeln!(
                out,
                "  %{pfx}_rs_{step} = call float @llvm.maxnum.f32(float {cur}, float %{pfx}_rf_{step})"
            );
        } else {
            let _ = writeln!(out, "  %{pfx}_rs_{step} = fadd float {cur}, %{pfx}_rf_{step}");
        }
        cur = format!("%{pfx}_rs_{step}");
    }
    cur
}

fn emit_gdn_f32_d128_kernel(out: &mut String, attr_idx: u32) {
    const LOG2E_F64: &str = "0x3FF7154760000000";
    const LN2_F64: &str = "0x3FE62E4300000000";
    const SW32: [(u32, u32); 5] = [(16, 16415), (8, 8223), (4, 4127), (2, 2079), (1, 1055)];
    const SW16: [(u32, u32); 4] = [(8, 8223), (4, 4127), (2, 2079), (1, 1055)];
    let kname = GGML_GDN_F32_D128_KERNEL_NAME;
    let _ = writeln!(
        out,
        "define amdgpu_kernel void @{kname}(\
         ptr addrspace(1) readonly %q_ptr, ptr addrspace(1) readonly %k_ptr, \
         ptr addrspace(1) readonly %v_ptr, ptr addrspace(1) readonly %g_ptr, \
         ptr addrspace(1) readonly %beta_ptr, ptr addrspace(1) readonly %curr_state_ptr, \
         ptr addrspace(1) noalias writeonly %dst_ptr, ptr addrspace(1) writeonly %state_ptr, \
         ptr addrspace(1) readonly %dt_ptr, ptr addrspace(1) readonly %a_ptr, \
         i64 %H, i64 %n_tokens, i64 %n_seqs, \
         i64 %sq1, i64 %sq2, i64 %sq3, i64 %sv1, i64 %sv2, i64 %sv3, \
         i64 %sb1, i64 %sb2, i64 %sb3, \
         i32 %neqk1, i32 %rq3, float %scale, float %eps, float %qk_scale, i32 %flags) #{attr_idx} {{"
    );
    out.push_str(
        "entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %wg_x = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %wg_y = call i32 @llvm.amdgcn.workgroup.id.y()\n\
         \x20 %wg_z = call i32 @llvm.amdgcn.workgroup.id.z()\n\
         \x20 %h_idx = zext i32 %wg_x to i64\n\
         \x20 %seq = zext i32 %wg_y to i64\n\
         \x20 %bz = zext i32 %wg_z to i64\n\
         \x20 %col_wg = lshr i32 %tid, 4\n\
         \x20 %col_wg64 = zext i32 %col_wg to i64\n\
         \x20 %lane_col = and i32 %tid, 15\n\
         \x20 %lane_col64 = zext i32 %lane_col to i64\n\
         \x20 %lane32 = and i32 %tid, 31\n\
         \x20 %lane32_v4 = shl i32 %lane32, 2\n\
         \x20 %lane32_v4_64 = zext i32 %lane32_v4 to i64\n\
         \x20 %bz16 = shl i64 %bz, 4\n\
         \x20 %col = add i64 %bz16, %col_wg64\n\
         \x20 %neqk1_64 = zext i32 %neqk1 to i64\n\
         \x20 %rq3_64 = zext i32 %rq3 to i64\n\
         \x20 %iq1 = urem i64 %h_idx, %neqk1_64\n\
         \x20 %iq3 = udiv i64 %seq, %rq3_64\n\
         \x20 %sh0 = mul i64 %seq, %H\n\
         \x20 %sh1 = add i64 %sh0, %h_idx\n\
         \x20 %sh2 = shl i64 %sh1, 14\n\
         \x20 %col_row = shl i64 %col, 7\n\
         \x20 %state_base = add i64 %sh2, %col_row\n\
         \x20 %iq_base0 = mul i64 %iq3, %sq3\n\
         \x20 %iq_base1 = mul i64 %iq1, %sq1\n\
         \x20 %iq_base = add i64 %iq_base0, %iq_base1\n\
         \x20 %iv_base0 = mul i64 %seq, %sv3\n\
         \x20 %iv_base1 = mul i64 %h_idx, %sv1\n\
         \x20 %iv_base = add i64 %iv_base0, %iv_base1\n\
         \x20 %gb_base0 = mul i64 %seq, %sb3\n\
         \x20 %gb_base1 = mul i64 %h_idx, %sb1\n\
         \x20 %gb_base = add i64 %gb_base0, %gb_base1\n\
         \x20 %attn_step = shl i64 %H, 7\n\
         \x20 %attn_s0 = mul i64 %seq, %n_tokens\n\
         \x20 %attn_s1 = mul i64 %attn_s0, %H\n\
         \x20 %attn_s2 = add i64 %attn_s1, %h_idx\n\
         \x20 %attn_s3 = shl i64 %attn_s2, 7\n\
         \x20 %attn_base = add i64 %attn_s3, %col\n\
         \x20 %is_l0 = icmp eq i32 %lane_col, 0\n\
         \x20 %pro_bit = and i32 %flags, 1\n\
         \x20 %has_pro = icmp ne i32 %pro_bit, 0\n",
    );
    for r in 0..8u64 {
        let off = r * 16;
        let _ = write!(
            out,
            "  %si_o{r} = add i64 %lane_col64, {off}\n\
             \x20 %si_i{r} = add i64 %state_base, %si_o{r}\n\
             \x20 %si_p{r} = getelementptr inbounds float, ptr addrspace(1) %curr_state_ptr, i64 %si_i{r}\n\
             \x20 %s_init_{r} = load float, ptr addrspace(1) %si_p{r}, align 4\n"
        );
    }
    out.push_str("  br label %gdn_loop\n\ngdn_loop:\n  %t = phi i64 [ 0, %entry ], [ %t_next, %gdn_iter_end ]\n");
    for r in 0..8 {
        let _ = writeln!(
            out,
            "  %s_{r} = phi float [ %s_init_{r}, %entry ], [ %s_next_{r}, %gdn_iter_end ]"
        );
    }
    out.push_str(
        "  %t_cond = icmp slt i64 %t, %n_tokens\n\
         \x20 br i1 %t_cond, label %gdn_body, label %gdn_store\n\n\
         gdn_body:\n\
         \x20 %tq2 = mul i64 %t, %sq2\n\
         \x20 %qk_off = add i64 %iq_base, %tq2\n\
         \x20 %tv2 = mul i64 %t, %sv2\n\
         \x20 %v_row_off = add i64 %iv_base, %tv2\n\
         \x20 %tgb2 = mul i64 %t, %sb2\n\
         \x20 %gb_off = add i64 %gb_base, %tgb2\n\
         \x20 %beta_p = getelementptr inbounds float, ptr addrspace(1) %beta_ptr, i64 %gb_off\n\
         \x20 %beta_raw = load float, ptr addrspace(1) %beta_p, align 4\n\
         \x20 %g_p = getelementptr inbounds float, ptr addrspace(1) %g_ptr, i64 %gb_off\n\
         \x20 %g_raw = load float, ptr addrspace(1) %g_p, align 4\n\
         \x20 %v_idx = add i64 %v_row_off, %col\n\
         \x20 %v_p = getelementptr inbounds float, ptr addrspace(1) %v_ptr, i64 %v_idx\n\
         \x20 %v_col = load float, ptr addrspace(1) %v_p, align 4\n",
    );
    for r in 0..8u64 {
        let off = r * 16;
        let _ = write!(
            out,
            "  %qk_el{r} = add i64 %lane_col64, {off}\n\
             \x20 %qk_i{r} = add i64 %qk_off, %qk_el{r}\n\
             \x20 %kp_{r} = getelementptr inbounds float, ptr addrspace(1) %k_ptr, i64 %qk_i{r}\n\
             \x20 %kr_raw_{r} = load float, ptr addrspace(1) %kp_{r}, align 4\n\
             \x20 %qp_{r} = getelementptr inbounds float, ptr addrspace(1) %q_ptr, i64 %qk_i{r}\n\
             \x20 %qr_raw_{r} = load float, ptr addrspace(1) %qp_{r}, align 4\n"
        );
    }
    out.push_str(
        "  br i1 %has_pro, label %gdn_pro, label %gdn_post_pro\n\n\
         gdn_pro:\n\
         \x20 %rms_off = add i64 %qk_off, %lane32_v4_64\n\
         \x20 %k_rms_p = getelementptr inbounds float, ptr addrspace(1) %k_ptr, i64 %rms_off\n\
         \x20 %k_v4 = load <4 x float>, ptr addrspace(1) %k_rms_p, align 4\n\
         \x20 %k_v4_sq = fmul <4 x float> %k_v4, %k_v4\n\
         \x20 %k0 = extractelement <4 x float> %k_v4_sq, i32 0\n\
         \x20 %k1 = extractelement <4 x float> %k_v4_sq, i32 1\n\
         \x20 %k2 = extractelement <4 x float> %k_v4_sq, i32 2\n\
         \x20 %k3 = extractelement <4 x float> %k_v4_sq, i32 3\n\
         \x20 %k01 = fadd float %k0, %k1\n\
         \x20 %k23 = fadd float %k2, %k3\n\
         \x20 %ksq_loc = fadd float %k01, %k23\n",
    );
    let ksum = emit_swizzle_reduce_f32(out, "gdn_ksq", "%ksq_loc", &SW32, false);
    out.push_str(
        "  %q_rms_p = getelementptr inbounds float, ptr addrspace(1) %q_ptr, i64 %rms_off\n\
         \x20 %q_v4 = load <4 x float>, ptr addrspace(1) %q_rms_p, align 4\n\
         \x20 %q_v4_sq = fmul <4 x float> %q_v4, %q_v4\n\
         \x20 %q0 = extractelement <4 x float> %q_v4_sq, i32 0\n\
         \x20 %q1 = extractelement <4 x float> %q_v4_sq, i32 1\n\
         \x20 %q2 = extractelement <4 x float> %q_v4_sq, i32 2\n\
         \x20 %q3 = extractelement <4 x float> %q_v4_sq, i32 3\n\
         \x20 %q01 = fadd float %q0, %q1\n\
         \x20 %q23 = fadd float %q2, %q3\n\
         \x20 %qsq_loc = fadd float %q01, %q23\n",
    );
    let qsum = emit_swizzle_reduce_f32(out, "gdn_qsq", "%qsq_loc", &SW32, false);
    let _ = write!(
        out,
        "  %k_mean = fmul float {ksum}, 0.0078125\n\
         \x20 %k_var = fadd float %k_mean, %eps\n\
         \x20 %k_std = call float @llvm.sqrt.f32(float %k_var)\n\
         \x20 %scale_k = fdiv float 1.0, %k_std\n\
         \x20 %q_mean = fmul float {qsum}, 0.0078125\n\
         \x20 %q_var = fadd float %q_mean, %eps\n\
         \x20 %q_std = call float @llvm.sqrt.f32(float %q_var)\n\
         \x20 %scale_q = fdiv float 1.0, %q_std\n\
         \x20 %neg_b = fsub float 0.0, %beta_raw\n\
         \x20 %neg_b_l2 = fmul float %neg_b, {LOG2E_F64}\n\
         \x20 %exp_neg_b = call float @llvm.exp2.f32(float %neg_b_l2)\n\
         \x20 %b_den = fadd float 1.0, %exp_neg_b\n\
         \x20 %beta_pro = fdiv float 1.0, %b_den\n\
         \x20 %dt_p = getelementptr inbounds float, ptr addrspace(1) %dt_ptr, i64 %h_idx\n\
         \x20 %dt_v = load float, ptr addrspace(1) %dt_p, align 4\n\
         \x20 %a_p = getelementptr inbounds float, ptr addrspace(1) %a_ptr, i64 %h_idx\n\
         \x20 %a_v = load float, ptr addrspace(1) %a_p, align 4\n\
         \x20 %alpha = fadd float %g_raw, %dt_v\n\
         \x20 %alpha_l2 = fmul float %alpha, {LOG2E_F64}\n\
         \x20 %exp_a = call float @llvm.exp2.f32(float %alpha_l2)\n\
         \x20 %one_plus = fadd float 1.0, %exp_a\n\
         \x20 %sp_l2 = call float @llvm.log2.f32(float %one_plus)\n\
         \x20 %sp_ln = fmul float %sp_l2, {LN2_F64}\n\
         \x20 %alpha_gt20 = fcmp ogt float %alpha, 20.0\n\
         \x20 %sp = select i1 %alpha_gt20, float %alpha, float %sp_ln\n\
         \x20 %g_pro = fmul float %sp, %a_v\n"
    );
    for r in 0..8 {
        let _ = write!(
            out,
            "  %kr_nrm_{r} = fmul float %scale_k, %kr_raw_{r}\n\
             \x20 %kr_pro_{r} = fmul float %kr_nrm_{r}, %qk_scale\n\
             \x20 %qr_nrm_{r} = fmul float %scale_q, %qr_raw_{r}\n\
             \x20 %qr_pro_{r} = fmul float %qr_nrm_{r}, %qk_scale\n"
        );
    }
    out.push_str(
        "  br label %gdn_post_pro\n\n\
         gdn_post_pro:\n\
         \x20 %beta_val = phi float [ %beta_raw, %gdn_body ], [ %beta_pro, %gdn_pro ]\n\
         \x20 %g_log = phi float [ %g_raw, %gdn_body ], [ %g_pro, %gdn_pro ]\n",
    );
    for r in 0..8 {
        let _ = write!(
            out,
            "  %k_reg_{r} = phi float [ %kr_raw_{r}, %gdn_body ], [ %kr_pro_{r}, %gdn_pro ]\n\
             \x20 %q_reg_{r} = phi float [ %qr_raw_{r}, %gdn_body ], [ %qr_pro_{r}, %gdn_pro ]\n"
        );
    }
    let _ = write!(
        out,
        "  %g_l2 = fmul float %g_log, {LOG2E_F64}\n\
         \x20 %g_val = call float @llvm.exp2.f32(float %g_l2)\n"
    );
    let mut kv_acc = "0.0".to_owned();
    for r in 0..8 {
        let _ = writeln!(
            out,
            "  %kv_sh_{r} = call float @llvm.fma.f32(float %s_{r}, float %k_reg_{r}, float {kv_acc})"
        );
        kv_acc = format!("%kv_sh_{r}");
    }
    let kv_col = emit_swizzle_reduce_f32(out, "gdn_kv", &kv_acc, &SW16, false);
    let _ = write!(
        out,
        "  %g_kv = fmul float %g_val, {kv_col}\n\
         \x20 %v_diff = fsub float %v_col, %g_kv\n\
         \x20 %delta_col = fmul float %v_diff, %beta_val\n"
    );
    let mut attn_acc = "0.0".to_owned();
    for r in 0..8 {
        let _ = write!(
            out,
            "  %gs_{r} = fmul float %g_val, %s_{r}\n\
             \x20 %s_next_{r} = call float @llvm.fma.f32(float %k_reg_{r}, float %delta_col, float %gs_{r})\n\
             \x20 %at_sh_{r} = call float @llvm.fma.f32(float %s_next_{r}, float %q_reg_{r}, float {attn_acc})\n"
        );
        attn_acc = format!("%at_sh_{r}");
    }
    let attn_col = emit_swizzle_reduce_f32(out, "gdn_at", &attn_acc, &SW16, false);
    let _ = write!(
        out,
        "  br i1 %is_l0, label %gdn_wr_at, label %gdn_iter_end\n\n\
         gdn_wr_at:\n\
         \x20 %attn_scaled = fmul float {attn_col}, %scale\n\
         \x20 %t_attn_off = mul i64 %t, %attn_step\n\
         \x20 %dst_idx = add i64 %attn_base, %t_attn_off\n\
         \x20 %dst_p = getelementptr inbounds float, ptr addrspace(1) %dst_ptr, i64 %dst_idx\n\
         \x20 store float %attn_scaled, ptr addrspace(1) %dst_p, align 4\n\
         \x20 br label %gdn_iter_end\n\n\
         gdn_iter_end:\n\
         \x20 %t_next = add i64 %t, 1\n\
         \x20 br label %gdn_loop\n\n\
         gdn_store:\n"
    );
    for r in 0..8u64 {
        let off = r * 16;
        let _ = write!(
            out,
            "  %so_o{r} = add i64 %lane_col64, {off}\n\
             \x20 %so_i{r} = add i64 %state_base, %so_o{r}\n\
             \x20 %so_p{r} = getelementptr inbounds float, ptr addrspace(1) %state_ptr, i64 %so_i{r}\n\
             \x20 store float %s_{r}, ptr addrspace(1) %so_p{r}, align 4\n"
        );
    }
    out.push_str("  br label %exit\n\nexit:\n  ret void\n}\n\n");
}

fn emit_concat_non_cont_u32_kernel(out: &mut String, attr_idx: u32) {
    let kname = GGML_CONCAT_NON_CONT_U32_KERNEL_NAME;
    let _ = writeln!(
        out,
        "define amdgpu_kernel void @{kname}(\
         ptr addrspace(1) readonly %src0_ptr, ptr addrspace(1) readonly %src1_ptr, \
         ptr addrspace(1) writeonly %dst_ptr, \
         i64 %nb01, i64 %nb02, i64 %nb03, i64 %nb11, i64 %nb12, i64 %nb13, \
         i64 %nb1, i64 %nb2, i64 %nb3, \
         i32 %ne00, i32 %ne10, i32 %ne0, i32 %ne1, i32 %ne2, i32 %ne3, \
         i32 %n_rows, i32 %lanes_per_row, i32 %rows_per_wg, i32 %_pad0, i32 %_pad1, i32 %_pad2) #{attr_idx} {{"
    );
    out.push_str(
        "entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %wg_x = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %row_wg = udiv i32 %tid, %lanes_per_row\n\
         \x20 %lane = urem i32 %tid, %lanes_per_row\n\
         \x20 %row_base = mul i32 %wg_x, %rows_per_wg\n\
         \x20 %row = add i32 %row_base, %row_wg\n\
         \x20 %row_ok = icmp ult i32 %row, %n_rows\n\
         \x20 br i1 %row_ok, label %row_init, label %exit\n\n\
         row_init:\n\
         \x20 %ne2_1 = icmp eq i32 %ne2, 1\n\
         \x20 %ne3_1 = icmp eq i32 %ne3, 1\n\
         \x20 %is_2d = and i1 %ne2_1, %ne3_1\n\
         \x20 br i1 %is_2d, label %idx_2d, label %idx_4d\n\n\
         idx_2d:\n\
         \x20 br label %idx_mrg\n\n\
         idx_4d:\n\
         \x20 %i1_4 = urem i32 %row, %ne1\n\
         \x20 %r12 = udiv i32 %row, %ne1\n\
         \x20 %i2_4 = urem i32 %r12, %ne2\n\
         \x20 %i3_4 = udiv i32 %r12, %ne2\n\
         \x20 br label %idx_mrg\n\n\
         idx_mrg:\n\
         \x20 %i1 = phi i32 [ %row, %idx_2d ], [ %i1_4, %idx_4d ]\n\
         \x20 %i2 = phi i32 [ 0, %idx_2d ], [ %i2_4, %idx_4d ]\n\
         \x20 %i3 = phi i32 [ 0, %idx_2d ], [ %i3_4, %idx_4d ]\n\
         \x20 %i1_64 = zext i32 %i1 to i64\n\
         \x20 %i2_64 = zext i32 %i2 to i64\n\
         \x20 %i3_64 = zext i32 %i3 to i64\n\
         \x20 %s0_o1 = mul i64 %i1_64, %nb01\n\
         \x20 %s0_o2 = mul i64 %i2_64, %nb02\n\
         \x20 %s0_o3 = mul i64 %i3_64, %nb03\n\
         \x20 %s0_o12 = add i64 %s0_o1, %s0_o2\n\
         \x20 %s0_off = add i64 %s0_o12, %s0_o3\n\
         \x20 %p_s0 = getelementptr inbounds i8, ptr addrspace(1) %src0_ptr, i64 %s0_off\n\
         \x20 %s1_o1 = mul i64 %i1_64, %nb11\n\
         \x20 %s1_o2 = mul i64 %i2_64, %nb12\n\
         \x20 %s1_o3 = mul i64 %i3_64, %nb13\n\
         \x20 %s1_o12 = add i64 %s1_o1, %s1_o2\n\
         \x20 %s1_off = add i64 %s1_o12, %s1_o3\n\
         \x20 %p_s1 = getelementptr inbounds i8, ptr addrspace(1) %src1_ptr, i64 %s1_off\n\
         \x20 %d_o1 = mul i64 %i1_64, %nb1\n\
         \x20 %d_o2 = mul i64 %i2_64, %nb2\n\
         \x20 %d_o3 = mul i64 %i3_64, %nb3\n\
         \x20 %d_o12 = add i64 %d_o1, %d_o2\n\
         \x20 %d_off = add i64 %d_o12, %d_o3\n\
         \x20 %p_dst0 = getelementptr inbounds i8, ptr addrspace(1) %dst_ptr, i64 %d_off\n\
         \x20 %ne00_64 = zext i32 %ne00 to i64\n\
         \x20 %ne00_bytes = shl i64 %ne00_64, 2\n\
         \x20 %p_dst1 = getelementptr inbounds i8, ptr addrspace(1) %p_dst0, i64 %ne00_bytes\n\
         \x20 %nvec0 = lshr i32 %ne00, 2\n\
         \x20 %vtail0 = shl i32 %nvec0, 2\n\
         \x20 %nvec1 = lshr i32 %ne10, 2\n\
         \x20 %vtail1 = shl i32 %nvec1, 2\n\
         \x20 br label %p0_vloop\n\n\
         p0_vloop:\n\
         \x20 %v0 = phi i32 [ %lane, %idx_mrg ], [ %v0_n, %p0_vbody ]\n\
         \x20 %v0_ok = icmp ult i32 %v0, %nvec0\n\
         \x20 br i1 %v0_ok, label %p0_vbody, label %p0_tloop_ent\n\n\
         p0_vbody:\n\
         \x20 %v0_64 = zext i32 %v0 to i64\n\
         \x20 %v0_b = shl i64 %v0_64, 4\n\
         \x20 %p0_sp = getelementptr inbounds i8, ptr addrspace(1) %p_s0, i64 %v0_b\n\
         \x20 %p0_vv = load <4 x i32>, ptr addrspace(1) %p0_sp, align 4\n\
         \x20 %p0_dp = getelementptr inbounds i8, ptr addrspace(1) %p_dst0, i64 %v0_b\n\
         \x20 store <4 x i32> %p0_vv, ptr addrspace(1) %p0_dp, align 4\n\
         \x20 %v0_n = add i32 %v0, %lanes_per_row\n\
         \x20 br label %p0_vloop\n\n\
         p0_tloop_ent:\n\
         \x20 %t0_init = add i32 %vtail0, %lane\n\
         \x20 br label %p0_tloop\n\n\
         p0_tloop:\n\
         \x20 %t0 = phi i32 [ %t0_init, %p0_tloop_ent ], [ %t0_n, %p0_tbody ]\n\
         \x20 %t0_ok = icmp ult i32 %t0, %ne00\n\
         \x20 br i1 %t0_ok, label %p0_tbody, label %p1_vloop_ent\n\n\
         p0_tbody:\n\
         \x20 %t0_64 = zext i32 %t0 to i64\n\
         \x20 %t0_b = shl i64 %t0_64, 2\n\
         \x20 %t0_sp = getelementptr inbounds i8, ptr addrspace(1) %p_s0, i64 %t0_b\n\
         \x20 %t0_val = load i32, ptr addrspace(1) %t0_sp, align 4\n\
         \x20 %t0_dp = getelementptr inbounds i8, ptr addrspace(1) %p_dst0, i64 %t0_b\n\
         \x20 store i32 %t0_val, ptr addrspace(1) %t0_dp, align 4\n\
         \x20 %t0_n = add i32 %t0, %lanes_per_row\n\
         \x20 br label %p0_tloop\n\n\
         p1_vloop_ent:\n\
         \x20 br label %p1_vloop\n\n\
         p1_vloop:\n\
         \x20 %v1 = phi i32 [ %lane, %p1_vloop_ent ], [ %v1_n, %p1_vbody ]\n\
         \x20 %v1_ok = icmp ult i32 %v1, %nvec1\n\
         \x20 br i1 %v1_ok, label %p1_vbody, label %p1_tloop_ent\n\n\
         p1_vbody:\n\
         \x20 %v1_64 = zext i32 %v1 to i64\n\
         \x20 %v1_b = shl i64 %v1_64, 4\n\
         \x20 %p1_sp = getelementptr inbounds i8, ptr addrspace(1) %p_s1, i64 %v1_b\n\
         \x20 %p1_vv = load <4 x i32>, ptr addrspace(1) %p1_sp, align 4\n\
         \x20 %p1_dp = getelementptr inbounds i8, ptr addrspace(1) %p_dst1, i64 %v1_b\n\
         \x20 store <4 x i32> %p1_vv, ptr addrspace(1) %p1_dp, align 4\n\
         \x20 %v1_n = add i32 %v1, %lanes_per_row\n\
         \x20 br label %p1_vloop\n\n\
         p1_tloop_ent:\n\
         \x20 %t1_init = add i32 %vtail1, %lane\n\
         \x20 br label %p1_tloop\n\n\
         p1_tloop:\n\
         \x20 %t1 = phi i32 [ %t1_init, %p1_tloop_ent ], [ %t1_n, %p1_tbody ]\n\
         \x20 %t1_ok = icmp ult i32 %t1, %ne10\n\
         \x20 br i1 %t1_ok, label %p1_tbody, label %exit\n\n\
         p1_tbody:\n\
         \x20 %t1_64 = zext i32 %t1 to i64\n\
         \x20 %t1_b = shl i64 %t1_64, 2\n\
         \x20 %t1_sp = getelementptr inbounds i8, ptr addrspace(1) %p_s1, i64 %t1_b\n\
         \x20 %t1_val = load i32, ptr addrspace(1) %t1_sp, align 4\n\
         \x20 %t1_dp = getelementptr inbounds i8, ptr addrspace(1) %p_dst1, i64 %t1_b\n\
         \x20 store i32 %t1_val, ptr addrspace(1) %t1_dp, align 4\n\
         \x20 %t1_n = add i32 %t1, %lanes_per_row\n\
         \x20 br label %p1_tloop\n\n\
         exit:\n\
         \x20 ret void\n\
         }\n\n"
    );
}

fn emit_unary_gated_q8_1_kernel(out: &mut String, attr_idx: u32) {
    const LOG2E_F64: &str = "0x3FF7154760000000";
    const SW32: [(u32, u32); 5] = [(16, 16415), (8, 8223), (4, 4127), (2, 2079), (1, 1055)];
    let kname = GGML_UNARY_GATED_Q8_1_KERNEL_NAME;
    let _ = writeln!(
        out,
        "define amdgpu_kernel void @{kname}(\
         ptr addrspace(1) readonly %x_ptr, ptr addrspace(1) readonly %g_ptr, \
         ptr addrspace(1) writeonly %dst_f32_ptr, ptr addrspace(1) noalias writeonly %dst_q8_1_ptr, \
         i32 %n_cols, i32 %nrows, i32 %o0, i32 %o1, i32 %kx_padded, i32 %stride_row_q8_blocks, \
         i32 %_pad0, i32 %_pad1) #{attr_idx} {{"
    );
    out.push_str(
        "entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %wg_x = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %wg_y = call i32 @llvm.amdgcn.workgroup.id.y()\n\
         \x20 %row_ok = icmp ult i32 %wg_y, %nrows\n\
         \x20 %grp = lshr i32 %tid, 5\n\
         \x20 %lane32 = and i32 %tid, 31\n\
         \x20 %blk_wg = shl i32 %wg_x, 3\n\
         \x20 %blk = add i32 %blk_wg, %grp\n\
         \x20 %n_blks = lshr i32 %kx_padded, 5\n\
         \x20 %blk_ok = icmp ult i32 %blk, %n_blks\n\
         \x20 %active = and i1 %row_ok, %blk_ok\n\
         \x20 br i1 %active, label %calc, label %exit\n\n\
         calc:\n\
         \x20 %col0 = shl i32 %blk, 5\n\
         \x20 %col = add i32 %col0, %lane32\n\
         \x20 %col_ok = icmp ult i32 %col, %n_cols\n\
         \x20 %row64 = zext i32 %wg_y to i64\n\
         \x20 %col64 = zext i32 %col to i64\n\
         \x20 br i1 %col_ok, label %do_silu, label %quant\n\n\
         do_silu:\n\
         \x20 %o0_64 = zext i32 %o0 to i64\n\
         \x20 %o1_64 = zext i32 %o1 to i64\n\
         \x20 %xb = mul i64 %row64, %o0_64\n\
         \x20 %xi = add i64 %xb, %col64\n\
         \x20 %xp = getelementptr inbounds float, ptr addrspace(1) %x_ptr, i64 %xi\n\
         \x20 %xv = load float, ptr addrspace(1) %xp, align 4\n\
         \x20 %gb = mul i64 %row64, %o1_64\n\
         \x20 %gi = add i64 %gb, %col64\n\
         \x20 %gp = getelementptr inbounds float, ptr addrspace(1) %g_ptr, i64 %gi\n\
         \x20 %gv = load float, ptr addrspace(1) %gp, align 4\n",
    );
    let _ = write!(
        out,
        "  %neg_x = fsub float 0.0, %xv\n\
         \x20 %nx_l2 = fmul float %neg_x, {LOG2E_F64}\n\
         \x20 %exp_nx = call float @llvm.exp2.f32(float %nx_l2)\n\
         \x20 %sig_den = fadd float 1.0, %exp_nx\n\
         \x20 %sig = fdiv float %xv, %sig_den\n\
         \x20 %sv_calc = fmul float %sig, %gv\n\
         \x20 %has_f32 = icmp ne ptr addrspace(1) %dst_f32_ptr, null\n\
         \x20 br i1 %has_f32, label %wr_f32, label %quant\n\n\
         wr_f32:\n\
         \x20 %nc64 = zext i32 %n_cols to i64\n\
         \x20 %fb = mul i64 %row64, %nc64\n\
         \x20 %fi = add i64 %fb, %col64\n\
         \x20 %fp = getelementptr inbounds float, ptr addrspace(1) %dst_f32_ptr, i64 %fi\n\
         \x20 store float %sv_calc, ptr addrspace(1) %fp, align 4\n\
         \x20 br label %quant\n\n\
         quant:\n\
         \x20 %sv = phi float [ 0.0, %calc ], [ %sv_calc, %do_silu ], [ %sv_calc, %wr_f32 ]\n\
         \x20 %abs_sv = call float @llvm.fabs.f32(float %sv)\n"
    );
    let amax = emit_swizzle_reduce_f32(out, "ug_mx", "%abs_sv", &SW32, true);
    let _ = write!(
        out,
        "  %qd = fdiv float {amax}, 127.0\n\
         \x20 %qnz = fcmp one float {amax}, 0.0\n\
         \x20 %invd_r = fdiv float 127.0, {amax}\n\
         \x20 %qinv = select i1 %qnz, float %invd_r, float 0.0\n\
         \x20 %qsc = fmul float %sv, %qinv\n\
         \x20 %qrd = call float @llvm.round.f32(float %qsc)\n\
         \x20 %qi32 = fptosi float %qrd to i32\n\
         \x20 %qi8 = trunc i32 %qi32 to i8\n"
    );
    let mut scur = "%qi32".to_owned();
    for (step, mask) in SW32 {
        let _ = write!(
            out,
            "  %ug_ssw_{step} = call i32 @llvm.amdgcn.ds.swizzle(i32 {scur}, i32 {mask})\n\
             \x20 %ug_ss_{step} = add i32 {scur}, %ug_ssw_{step}\n"
        );
        scur = format!("%ug_ss_{step}");
    }
    let _ = write!(
        out,
        "  %srq64 = zext i32 %stride_row_q8_blocks to i64\n\
         \x20 %blk64 = zext i32 %blk to i64\n\
         \x20 %qblk0 = mul i64 %row64, %srq64\n\
         \x20 %qblk = add i64 %qblk0, %blk64\n\
         \x20 %qbyte = mul i64 %qblk, 36\n\
         \x20 %lane_off = add i32 %lane32, 4\n\
         \x20 %lane_off64 = zext i32 %lane_off to i64\n\
         \x20 %qoff = add i64 %qbyte, %lane_off64\n\
         \x20 %qp = getelementptr inbounds i8, ptr addrspace(1) %dst_q8_1_ptr, i64 %qoff\n\
         \x20 store i8 %qi8, ptr addrspace(1) %qp, align 1\n\
         \x20 %is_l0 = icmp eq i32 %lane32, 0\n\
         \x20 br i1 %is_l0, label %wr_ds, label %exit\n\n\
         wr_ds:\n\
         \x20 %dh = fptrunc float %qd to half\n\
         \x20 %sumf = sitofp i32 {scur} to float\n\
         \x20 %dsf = fmul float %qd, %sumf\n\
         \x20 %sh = fptrunc float %dsf to half\n\
         \x20 %d16 = bitcast half %dh to i16\n\
         \x20 %s16 = bitcast half %sh to i16\n\
         \x20 %d32 = zext i16 %d16 to i32\n\
         \x20 %s32 = zext i16 %s16 to i32\n\
         \x20 %s32hi = shl i32 %s32, 16\n\
         \x20 %ds32 = or i32 %d32, %s32hi\n\
         \x20 %dsp = getelementptr inbounds i8, ptr addrspace(1) %dst_q8_1_ptr, i64 %qbyte\n\
         \x20 store i32 %ds32, ptr addrspace(1) %dsp, align 4\n\
         \x20 br label %exit\n\n\
         exit:\n\
         \x20 ret void\n\
         }}\n\n"
    );
}

pub(crate) fn append_hybrid_ops_llvm_ir(out: &mut String, target: IsaTarget) {
    emit_bf16_gemv_w64_kernel(out, target, 4);
    emit_topk_moe_w64_kernel(out, target, 4);
    emit_gdn_f32_d128_kernel(out, 6);
    emit_concat_non_cont_u32_kernel(out, 6);
    emit_unary_gated_q8_1_kernel(out, 6);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_gemv_and_topk_moe_decoders_and_ir_validate() {
        let bf_name = "_Z28mul_mat_vec_f_bf16_warp_rowsILi4EEvPK13__nv_bfloat16PKfS4_Pfi";
        let bf_meta = KernelMetadata {
            symbol: format!("{bf_name}.kd"),
            name: bf_name.to_owned(),
            kernarg_segment_size: 48,
            group_segment_fixed_size: 0,
            private_segment_fixed_size: 0,
            wavefront_size: 64,
            max_flat_workgroup_size: 128,
            args: vec![
                ptr_arg("x", 0),
                ptr_arg("y", 8),
                ptr_arg("bias", 16),
                ptr_arg("dst", 24),
                val32_arg("ncols2", 32),
                val32_arg("nrows", 36),
                val32_arg("srow", 40),
            ],
        };
        let p_bf = parse_ggml_bf16_gemv_symbol(bf_name, &bf_meta).expect("parse warp rows");
        assert_eq!(p_bf, ParsedGgmlBf16GemvSymbol::WarpRows);
        let mut ka = [0u8; 48];
        ka[0..8].copy_from_slice(&0x1000u64.to_le_bytes());
        ka[8..16].copy_from_slice(&0x2000u64.to_le_bytes());
        ka[24..32].copy_from_slice(&0x3000u64.to_le_bytes());
        ka[32..36].copy_from_slice(&1024u32.to_le_bytes());
        ka[36..40].copy_from_slice(&4096u32.to_le_bytes());
        ka[40..44].copy_from_slice(&2048u32.to_le_bytes());
        let d_bf = decode_ggml_bf16_gemv_launch(p_bf, &bf_meta, [1024, 1, 1], &ka)
            .expect("decode warp rows");
        assert_eq!(d_bf.grid_dim, [4096, 1, 1]);
        assert_eq!(d_bf.block_dim, [64, 1, 1]);

        let tk_name = "_Z13topk_moe_cudaILi256ELb0EEvPKfPfPiS2_iiff15topk_moe_config";
        let tk_meta = KernelMetadata {
            symbol: format!("{tk_name}.kd"),
            name: tk_name.to_owned(),
            kernarg_segment_size: 64,
            group_segment_fixed_size: 0,
            private_segment_fixed_size: 0,
            wavefront_size: 64,
            max_flat_workgroup_size: 256,
            args: vec![
                ptr_arg("logits", 0),
                ptr_arg("weights", 8),
                ptr_arg("ids", 16),
                ptr_arg("bias", 24),
                val32_arg("n_rows", 32),
                val32_arg("n_expert_used", 36),
                val32_arg("clamp", 40),
                val32_arg("scale", 44),
                KernelArgMetadata {
                    name: "cfg".to_owned(),
                    offset: 48,
                    size: 16,
                    value_kind: ValueKind::ByValue,
                },
            ],
        };
        let p_tk = parse_ggml_topk_moe_symbol(tk_name, &tk_meta).expect("parse topk_moe");
        let mut tk_ka = [0u8; 64];
        tk_ka[0..8].copy_from_slice(&0xA000u64.to_le_bytes());
        tk_ka[8..16].copy_from_slice(&0xB000u64.to_le_bytes());
        tk_ka[16..24].copy_from_slice(&0xC000u64.to_le_bytes());
        tk_ka[32..36].copy_from_slice(&128u32.to_le_bytes());
        tk_ka[36..40].copy_from_slice(&8u32.to_le_bytes());
        tk_ka[50] = 1; // with_norm = true
        let d_tk = decode_ggml_topk_moe_launch(p_tk, &tk_meta, &tk_ka).expect("decode topk_moe");
        assert_eq!(d_tk.grid_dim, [128, 1, 1]);
        assert_eq!(d_tk.block_dim, [64, 1, 1]);
        assert_eq!(u32::from_le_bytes(d_tk.kernarg[44..48].try_into().unwrap()), 4);

        let gdn_name = "_Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4ELb1EEvPKfS1_S1_S1_S1_S1_PfS2_llll";
        let mut gdn_args: Vec<KernelArgMetadata> = (0..20)
            .map(|i| KernelArgMetadata {
                name: format!("a{i}"),
                offset: i * 8,
                size: 8,
                value_kind: if i < 8 {
                    ValueKind::GlobalBuffer
                } else {
                    ValueKind::ByValue
                },
            })
            .collect();
        gdn_args.push(KernelArgMetadata {
            name: "neqk1".to_owned(),
            offset: 160,
            size: 12,
            value_kind: ValueKind::ByValue,
        });
        gdn_args.push(KernelArgMetadata {
            name: "rq3".to_owned(),
            offset: 172,
            size: 12,
            value_kind: ValueKind::ByValue,
        });
        gdn_args.push(val32_arg("scale", 184));
        gdn_args.push(KernelArgMetadata {
            name: "state_slot_stride".to_owned(),
            offset: 192,
            size: 8,
            value_kind: ValueKind::ByValue,
        });
        gdn_args.push(val32_arg("K", 200));
        gdn_args.push(KernelArgMetadata {
            name: "rep".to_owned(),
            offset: 208,
            size: 232,
            value_kind: ValueKind::ByValue,
        });
        let gdn_meta = KernelMetadata {
            symbol: format!("{gdn_name}.kd"),
            name: gdn_name.to_owned(),
            kernarg_segment_size: 440,
            group_segment_fixed_size: 0,
            private_segment_fixed_size: 0,
            wavefront_size: 64,
            max_flat_workgroup_size: 256,
            args: gdn_args,
        };
        let p_gdn = parse_ggml_gdn_symbol(gdn_name, &gdn_meta).expect("parse gdn");
        assert!(p_gdn.prologue);
        let mut gdn_ka = [0u8; 440];
        for i in 0..8usize {
            gdn_ka[i * 8..(i + 1) * 8].copy_from_slice(&(0x1000u64 + i as u64 * 0x100).to_le_bytes());
        }
        gdn_ka[64..72].copy_from_slice(&48u64.to_le_bytes()); // H
        gdn_ka[72..80].copy_from_slice(&512u64.to_le_bytes()); // n_tokens
        gdn_ka[80..88].copy_from_slice(&1u64.to_le_bytes()); // n_seqs
        gdn_ka[168..172].copy_from_slice(&16u32.to_le_bytes()); // neqk1
        gdn_ka[180..184].copy_from_slice(&1u32.to_le_bytes()); // rq3
        gdn_ka[208 + 216..208 + 224].copy_from_slice(&0x9000u64.to_le_bytes()); // dt
        gdn_ka[208 + 224..208 + 232].copy_from_slice(&0x9800u64.to_le_bytes()); // a
        let d_gdn = decode_ggml_gdn_launch(p_gdn, &gdn_meta, &gdn_ka).expect("decode gdn");
        assert_eq!(d_gdn.grid_dim, [48, 1, 8]);
        assert_eq!(d_gdn.block_dim, [256, 1, 1]);

        let cat_name = "_Z15concat_non_contIjLi0EEvPKcS1_Pcllllmmmmllllmmmmllllmmmm";
        let cat_args: Vec<KernelArgMetadata> = (0..27)
            .map(|i| KernelArgMetadata {
                name: format!("c{i}"),
                offset: i * 8,
                size: 8,
                value_kind: if i < 3 {
                    ValueKind::GlobalBuffer
                } else {
                    ValueKind::ByValue
                },
            })
            .collect();
        let cat_meta = KernelMetadata {
            symbol: format!("{cat_name}.kd"),
            name: cat_name.to_owned(),
            kernarg_segment_size: 216,
            group_segment_fixed_size: 0,
            private_segment_fixed_size: 0,
            wavefront_size: 64,
            max_flat_workgroup_size: 256,
            args: cat_args,
        };
        assert!(is_ggml_concat_non_cont_u32_symbol(cat_name, &cat_meta));
        let mut cat_ka = [0u8; 216];
        for i in 0..3usize {
            cat_ka[i * 8..(i + 1) * 8].copy_from_slice(&(0x2000u64 + i as u64 * 0x100).to_le_bytes());
        }
        cat_ka[24..32].copy_from_slice(&32i64.to_le_bytes()); // ne00
        cat_ka[32..40].copy_from_slice(&512i64.to_le_bytes()); // ne01
        cat_ka[40..48].copy_from_slice(&1i64.to_le_bytes());
        cat_ka[48..56].copy_from_slice(&1i64.to_le_bytes());
        cat_ka[56..64].copy_from_slice(&4u64.to_le_bytes()); // nb00
        cat_ka[88..96].copy_from_slice(&96i64.to_le_bytes()); // ne10
        cat_ka[96..104].copy_from_slice(&512i64.to_le_bytes()); // ne11
        cat_ka[104..112].copy_from_slice(&1i64.to_le_bytes());
        cat_ka[112..120].copy_from_slice(&1i64.to_le_bytes());
        cat_ka[120..128].copy_from_slice(&4u64.to_le_bytes()); // nb10
        cat_ka[152..160].copy_from_slice(&128i64.to_le_bytes()); // ne0
        cat_ka[160..168].copy_from_slice(&512i64.to_le_bytes()); // ne1
        cat_ka[168..176].copy_from_slice(&1i64.to_le_bytes());
        cat_ka[176..184].copy_from_slice(&1i64.to_le_bytes());
        cat_ka[184..192].copy_from_slice(&4u64.to_le_bytes()); // nb0
        let d_cat = decode_ggml_concat_non_cont_u32_launch(&cat_meta, &cat_ka).expect("decode concat");
        assert_eq!(d_cat.grid_dim, [64, 1, 1]);
    }
}
