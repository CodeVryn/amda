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

/// Number of kernels appended by `hybrid_ops` into `Q4_GEMV_MODULE`.
pub const HYBRID_OPS_KERNEL_COUNT: usize = 2;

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

pub(crate) fn append_hybrid_ops_metadata(target: IsaTarget, metas: &mut Vec<KernelMetadata>) {
    metas.push(bf16_gemv_w64_kernel_metadata(target));
    metas.push(topk_moe_w64_kernel_metadata(target));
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

pub(crate) fn append_hybrid_ops_llvm_ir(out: &mut String, target: IsaTarget) {
    emit_bf16_gemv_w64_kernel(out, target, 4);
    emit_topk_moe_w64_kernel(out, target, 4);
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
    }
}
