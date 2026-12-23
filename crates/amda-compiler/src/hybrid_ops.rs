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
/// Workgroup thread count for [`GGML_GDN_F32_D128_KERNEL_NAME`] (`64` threads = `4` columns/WG).
pub const GGML_GDN_F32_D128_THREADS: u32 = 64;
/// Kernarg byte size for [`GGML_GDN_F32_D128_KERNEL_NAME`] (`10` ptrs + `12` i64 + `6` i32/f32 = `200` B).
pub const GGML_GDN_F32_D128_KERNARG_BYTES: u32 = 200;

/// Exported kernel symbol for native Wave64 MFMA / Wave32 F32 chunked Gated Delta Net kernel
/// replacing `ggml_cuda_gated_delta_net_mma::gdn_single<C, V, BLOCKS>`.
pub const GGML_GDN_MMA_D128_KERNEL_NAME: &str = "amda_ggml_gdn_mma_d128";
/// Workgroup thread count for [`GGML_GDN_MMA_D128_KERNEL_NAME`] (`256` threads).
pub const GGML_GDN_MMA_D128_THREADS: u32 = 256;
/// Kernarg byte size for [`GGML_GDN_MMA_D128_KERNEL_NAME`] (`8` ptrs + `14` i64 + `1` f32 = `180` B).
pub const GGML_GDN_MMA_D128_KERNARG_BYTES: u32 = 180;
/// Static LDS bytes for CDNA Wave64 [`GGML_GDN_MMA_D128_KERNEL_NAME`] (`24,192` B).
pub const GGML_GDN_MMA_D128_LDS_BYTES: u32 = 24_192;

/// Exported kernel symbol for vectorized `<4 x i32>` `concat_non_cont<uint32_t, 0>`.
pub const GGML_CONCAT_NON_CONT_U32_KERNEL_NAME: &str = "amda_ggml_concat_non_cont_u32";
/// Workgroup thread count for [`GGML_CONCAT_NON_CONT_U32_KERNEL_NAME`] (`256` threads).
pub const GGML_CONCAT_NON_CONT_U32_THREADS: u32 = 256;
/// Kernarg byte size for [`GGML_CONCAT_NON_CONT_U32_KERNEL_NAME`] (`3` ptrs + `9` i64 + `12` i32 = `144` B).
pub const GGML_CONCAT_NON_CONT_U32_KERNARG_BYTES: u32 = 144;

/// Exported kernel symbol for LDS-tiled `32×33` transposed-`src1` `concat_non_cont<uint32_t, 0>`.
pub const GGML_CONCAT_NON_CONT_U32_T0_KERNEL_NAME: &str = "amda_ggml_concat_non_cont_u32_t0";
/// Workgroup thread count for [`GGML_CONCAT_NON_CONT_U32_T0_KERNEL_NAME`] (`256` threads = `32×8`).
pub const GGML_CONCAT_NON_CONT_U32_T0_THREADS: u32 = 256;
/// Kernarg byte size for [`GGML_CONCAT_NON_CONT_U32_T0_KERNEL_NAME`] (`3` ptrs + `9` i64 + `6` i32 = `120` B).
pub const GGML_CONCAT_NON_CONT_U32_T0_KERNARG_BYTES: u32 = 120;
/// Static LDS bytes for bank-conflict-free `32×33` `u32` transpose tile (`4224` B).
pub const GGML_CONCAT_NON_CONT_U32_T0_LDS_BYTES: u32 = 32 * 33 * 4;

/// Exported kernel symbol for fused `unary_gated_op_kernel<op_silu, float>` + `quantize_q8_1`.
pub const GGML_UNARY_GATED_Q8_1_KERNEL_NAME: &str = "amda_ggml_unary_gated_q8_1";
/// Workgroup thread count for [`GGML_UNARY_GATED_Q8_1_KERNEL_NAME`] (`256` threads = `8` Q8_1 blocks).
pub const GGML_UNARY_GATED_Q8_1_THREADS: u32 = 256;
/// Kernarg byte size for [`GGML_UNARY_GATED_Q8_1_KERNEL_NAME`] (`4` ptrs + `8` u32 = `64` B).
pub const GGML_UNARY_GATED_Q8_1_KERNARG_BYTES: u32 = 64;

/// Exported kernel symbol for multi-block `256`-thread `dequantize_block_q4_K<half>`.
pub const GGML_DEQUANT_Q4_K_F16_KERNEL_NAME: &str = "amda_ggml_dequant_q4_k_f16";
/// Workgroup thread count for [`GGML_DEQUANT_Q4_K_F16_KERNEL_NAME`] (`256` threads = `16` blocks/WG).
pub const GGML_DEQUANT_Q4_K_F16_THREADS: u32 = 256;
/// Kernarg byte size for [`GGML_DEQUANT_Q4_K_F16_KERNEL_NAME`] (`2` ptrs + `2` u32 = `24` B).
pub const GGML_DEQUANT_Q4_K_F16_KERNARG_BYTES: u32 = 24;

/// Exported kernel symbol for multi-block `256`-thread `dequantize_block_q5_K<half>`.
pub const GGML_DEQUANT_Q5_K_F16_KERNEL_NAME: &str = "amda_ggml_dequant_q5_k_f16";
/// Workgroup thread count for [`GGML_DEQUANT_Q5_K_F16_KERNEL_NAME`] (`256` threads = `16` blocks/WG).
pub const GGML_DEQUANT_Q5_K_F16_THREADS: u32 = 256;
/// Kernarg byte size for [`GGML_DEQUANT_Q5_K_F16_KERNEL_NAME`] (`2` ptrs + `2` u32 = `24` B).
pub const GGML_DEQUANT_Q5_K_F16_KERNARG_BYTES: u32 = 24;

/// Exported kernel symbol for multi-block `256`-thread `dequantize_block_iq4_xs<half>`.
pub const GGML_DEQUANT_IQ4_XS_F16_KERNEL_NAME: &str = "amda_ggml_dequant_iq4_xs_f16";
/// Workgroup thread count for [`GGML_DEQUANT_IQ4_XS_F16_KERNEL_NAME`] (`256` threads = `16` blocks/WG).
pub const GGML_DEQUANT_IQ4_XS_F16_THREADS: u32 = 256;
/// Kernarg byte size for [`GGML_DEQUANT_IQ4_XS_F16_KERNEL_NAME`] (`2` ptrs + `2` u32 = `24` B).
pub const GGML_DEQUANT_IQ4_XS_F16_KERNARG_BYTES: u32 = 24;

/// Exported kernel symbol for `256`-thread `convert_unary_cont_vec4<float, __half>`.
pub const GGML_CVT_F32_TO_F16_V4_KERNEL_NAME: &str = "amda_ggml_cvt_f32_to_f16_v4";
/// Exported kernel symbol for `256`-thread `convert_unary_cont_vec4<__half, float>`.
pub const GGML_CVT_F16_TO_F32_V4_KERNEL_NAME: &str = "amda_ggml_cvt_f16_to_f32_v4";
/// Workgroup thread count for native vec4 unary conversions (`256` threads × `4` vec4/thread).
pub const GGML_CVT_V4_THREADS: u32 = 256;
/// Kernarg byte size for native vec4 unary conversions (`2` ptrs + `1` u64 = `24` B).
pub const GGML_CVT_V4_KERNARG_BYTES: u32 = 24;

/// Exported kernel symbol for native Wave64/Wave32 `dsv4_hc_pre<true, float>`.
pub const GGML_DSV4_HC_PRE_W64_KERNEL_NAME: &str = "amda_ggml_dsv4_hc_pre_w64";
/// Workgroup thread count for [`GGML_DSV4_HC_PRE_W64_KERNEL_NAME`] (`64` threads).
pub const GGML_DSV4_HC_PRE_W64_THREADS: u32 = 64;
/// Kernarg byte size for [`GGML_DSV4_HC_PRE_W64_KERNEL_NAME`] (`3` ptrs + `5` i64 + `u32` + `f32` = `72` B).
pub const GGML_DSV4_HC_PRE_W64_KERNARG_BYTES: u32 = 72;

/// Exported kernel symbol for native Wave64/Wave32 `dsv4_hc_post<false, true, float>`.
pub const GGML_DSV4_HC_POST_W64_KERNEL_NAME: &str = "amda_ggml_dsv4_hc_post_w64";
/// Workgroup thread count for [`GGML_DSV4_HC_POST_W64_KERNEL_NAME`] (`64` threads).
pub const GGML_DSV4_HC_POST_W64_THREADS: u32 = 64;
/// Kernarg byte size for [`GGML_DSV4_HC_POST_W64_KERNEL_NAME`] (`4` ptrs + `7` i64 + `u32` + `2` f32 + `pad` = `104` B).
pub const GGML_DSV4_HC_POST_W64_KERNARG_BYTES: u32 = 104;

/// Exported kernel symbol for Wave64/Wave32 `quantize_mmq_q8_1<float, D4, scatter=false>`.
pub const GGML_QUANTIZE_MMQ_Q8_1_D4_KERNEL_NAME: &str = "amda_ggml_quantize_mmq_q8_1_d4";
/// Workgroup thread count for [`GGML_QUANTIZE_MMQ_Q8_1_D4_KERNEL_NAME`] (`128` threads = `4` `block_q8_1_mmq`/WG).
pub const GGML_QUANTIZE_MMQ_Q8_1_D4_THREADS: u32 = 128;
/// Kernarg byte size for [`GGML_QUANTIZE_MMQ_Q8_1_D4_KERNEL_NAME`] (`3` ptrs + `5` i64 + `4` i32 = `80` B).
pub const GGML_QUANTIZE_MMQ_Q8_1_D4_KERNARG_BYTES: u32 = 80;

/// Exported kernel symbol for Wave64/Wave32 `quantize_mmq_q8_1<float, D4, scatter=true>` (expert fanout).
pub const GGML_QUANTIZE_MMQ_Q8_1_D4_FANOUT_KERNEL_NAME: &str =
    "amda_ggml_quantize_mmq_q8_1_d4_fanout";
/// Workgroup thread count for [`GGML_QUANTIZE_MMQ_Q8_1_D4_FANOUT_KERNEL_NAME`] (`128` threads = `4` `block_q8_1_mmq`/WG).
pub const GGML_QUANTIZE_MMQ_Q8_1_D4_FANOUT_THREADS: u32 = 128;
/// Kernarg byte size for [`GGML_QUANTIZE_MMQ_Q8_1_D4_FANOUT_KERNEL_NAME`] (`3` ptrs + `5` i64 + `4` i32 = `80` B, slot 76 = `n_expert_used`).
pub const GGML_QUANTIZE_MMQ_Q8_1_D4_FANOUT_KERNARG_BYTES: u32 = 80;

/// Exported kernel symbol for native Wave64/Wave32 `mm_ids_helper<8>`.
pub const GGML_MM_IDS_HELPER_8_KERNEL_NAME: &str = "amda_ggml_mm_ids_helper_8";
/// Kernarg byte size for [`GGML_MM_IDS_HELPER_8_KERNEL_NAME`] (`5` ptrs + `2` i64 + `11` i32 = `100` B).
pub const GGML_MM_IDS_HELPER_8_KERNARG_BYTES: u32 = 100;
/// Static LDS slot capacity (`u32` matched indices) for [`GGML_MM_IDS_HELPER_8_KERNEL_NAME`].
pub const GGML_MM_IDS_HELPER_8_STORE_CAP: u32 = 1024;
/// Static LDS byte size (`1024 × 4` B = `4096` B) for [`GGML_MM_IDS_HELPER_8_KERNEL_NAME`].
pub const GGML_MM_IDS_HELPER_8_LDS_BYTES: u32 = GGML_MM_IDS_HELPER_8_STORE_CAP * 4;

/// Exported kernel symbol for fused `unary_gated_op_kernel<op_silu, float>` + `quantize_mmq_q8_1<D4, scatter=false>`.
pub const GGML_UNARY_GATED_MMQ_D4_KERNEL_NAME: &str = "amda_ggml_unary_gated_mmq_q8_1_d4";
/// Workgroup thread count for [`GGML_UNARY_GATED_MMQ_D4_KERNEL_NAME`] (`128` threads = `4` `block_q8_1_mmq`/WG).
pub const GGML_UNARY_GATED_MMQ_D4_THREADS: u32 = 128;
/// Kernarg byte size for [`GGML_UNARY_GATED_MMQ_D4_KERNEL_NAME`] (`4` ptrs + `8` u32 = `64` B).
pub const GGML_UNARY_GATED_MMQ_D4_KERNARG_BYTES: u32 = 64;

/// Exported kernel symbol for standalone 2D-grid Wave64/Wave32 vectorized `rms_norm_f32`.
pub const GGML_RMS_NORM_F32_W64_KERNEL_NAME: &str = "amda_ggml_rms_norm_f32_w64";
/// Kernarg byte size for [`GGML_RMS_NORM_F32_W64_KERNEL_NAME`] (`4` ptrs + `6` i64 + `8` scalars = `112` B).
pub const GGML_RMS_NORM_F32_W64_KERNARG_BYTES: u32 = 112;

/// Exported kernel symbol for fused 1-input `unary_op_kernel<op_silu, float>` + `quantize_q8_1`.
pub const GGML_UNARY_SILU_Q8_1_KERNEL_NAME: &str = "amda_ggml_unary_silu_q8_1";
/// Workgroup thread count for [`GGML_UNARY_SILU_Q8_1_KERNEL_NAME`] (`256` threads = `8` Q8_1 blocks).
pub const GGML_UNARY_SILU_Q8_1_THREADS: u32 = 256;
/// Kernarg byte size for [`GGML_UNARY_SILU_Q8_1_KERNEL_NAME`] (`3` ptrs + `6` u32 = `48` B).
pub const GGML_UNARY_SILU_Q8_1_KERNARG_BYTES: u32 = 48;

/// Exported kernel symbol for standalone zero-barrier Wave64/Wave32 `quantize_q8_1<float>`.
pub const GGML_QUANTIZE_Q8_1_F32_KERNEL_NAME: &str = "amda_ggml_quantize_q8_1_f32";
/// Workgroup thread count for [`GGML_QUANTIZE_Q8_1_F32_KERNEL_NAME`] (`64` threads = `8` Q8_1 blocks).
pub const GGML_QUANTIZE_Q8_1_F32_THREADS: u32 = 64;
/// Kernarg byte size for [`GGML_QUANTIZE_Q8_1_F32_KERNEL_NAME`] (`2` ptrs + `1` u64 + `4` u32 = `40` B).
pub const GGML_QUANTIZE_Q8_1_F32_KERNARG_BYTES: u32 = 40;

/// Exported kernel symbol for fused 1-input `unary_op_kernel<op_silu, float>` + `k_bin_bcast<op_add>`.
pub const GGML_UNARY_SILU_ADD_F32_KERNEL_NAME: &str = "amda_ggml_unary_silu_add_f32";
/// Workgroup thread count for [`GGML_UNARY_SILU_ADD_F32_KERNEL_NAME`].
pub const GGML_UNARY_SILU_ADD_F32_THREADS: u32 = 256;
/// Kernarg byte size for [`GGML_UNARY_SILU_ADD_F32_KERNEL_NAME`] (`5` ptrs + `2` u32 = `48` B).
pub const GGML_UNARY_SILU_ADD_F32_KERNARG_BYTES: u32 = 48;

/// Exported kernel symbol for fused `unary_gated_op_kernel<op_sigmoid, float>` + `quantize_q8_1`.
pub const GGML_UNARY_GATED_SIGMOID_Q8_1_KERNEL_NAME: &str =
    "amda_ggml_unary_gated_sigmoid_q8_1_f32";
/// Workgroup thread count for [`GGML_UNARY_GATED_SIGMOID_Q8_1_KERNEL_NAME`] (`128` threads = `16` Q8_1 blocks = `512` floats/WG).
pub const GGML_UNARY_GATED_SIGMOID_Q8_1_THREADS: u32 = 128;
/// Kernarg byte size for [`GGML_UNARY_GATED_SIGMOID_Q8_1_KERNEL_NAME`] (`4` ptrs + `8` u32 = `64` B).
pub const GGML_UNARY_GATED_SIGMOID_Q8_1_KERNARG_BYTES: u32 = 64;

/// Number of kernels appended by `hybrid_ops` into `Q4_GEMV_MODULE`.
pub const HYBRID_OPS_KERNEL_COUNT: usize = 27;

/// Number of extra Track-3 v36 kernels exposed via `append_hybrid_ops_v36_*`.
pub const HYBRID_OPS_V36_EXTRA_KERNEL_COUNT: usize = 4;

/// Exported kernel symbol for fused Wave64/Wave32 `dsv4_hc_pre<true, [false,] float>` + `quantize_q8_1<float>`.
pub const GGML_DSV4_HC_PRE_Q8_1_W64_KERNEL_NAME: &str = "amda_ggml_dsv4_hc_pre_q8_1_w64";
/// Workgroup thread count for [`GGML_DSV4_HC_PRE_Q8_1_W64_KERNEL_NAME`] (`64` threads).
pub const GGML_DSV4_HC_PRE_Q8_1_W64_THREADS: u32 = 64;
/// Kernarg byte size for [`GGML_DSV4_HC_PRE_Q8_1_W64_KERNEL_NAME`] (`4` ptrs + `5` i64 + `5` scalars = `92` B).
pub const GGML_DSV4_HC_PRE_Q8_1_W64_KERNARG_BYTES: u32 = 92;

/// Exported kernel symbol for fused Wave64/Wave32 MoE combine + optional shared gate/shexp + `dsv4_hc_post`.
pub const GGML_MOE_COMBINE_HC_POST_W64_KERNEL_NAME: &str = "amda_ggml_moe_combine_hc_post_w64";
/// Workgroup thread count for [`GGML_MOE_COMBINE_HC_POST_W64_KERNEL_NAME`] (`64` threads).
pub const GGML_MOE_COMBINE_HC_POST_W64_THREADS: u32 = 64;
/// Kernarg byte size for [`GGML_MOE_COMBINE_HC_POST_W64_KERNEL_NAME`] (`9` ptrs + `6` i64 + `5` scalars = `140` B).
pub const GGML_MOE_COMBINE_HC_POST_W64_KERNARG_BYTES: u32 = 140;

/// Exported kernel symbol for native Wave64/Wave32 `ssm_conv_state<float, 128, 4>` (`n_t == 1`, `n_dst == 3`).
pub const GGML_SSM_CONV_STATE_NT1_W64_KERNEL_NAME: &str = "amda_ggml_ssm_conv_state_nt1_w64";
/// Workgroup thread count for [`GGML_SSM_CONV_STATE_NT1_W64_KERNEL_NAME`] (`64` threads).
pub const GGML_SSM_CONV_STATE_NT1_W64_THREADS: u32 = 64;
/// Kernarg byte size for [`GGML_SSM_CONV_STATE_NT1_W64_KERNEL_NAME`] (`5` ptrs + `4` i64 + `2` scalars = `80` B).
pub const GGML_SSM_CONV_STATE_NT1_W64_KERNARG_BYTES: u32 = 80;

/// Exported kernel symbol for single-WG Wave64/Wave32 descending Top-K (`n_pool <= 1024`, `k <= 64`).
pub const GGML_TOPK_QSA_W64_KERNEL_NAME: &str = "amda_ggml_topk_qsa_w64";
/// Workgroup thread count for [`GGML_TOPK_QSA_W64_KERNEL_NAME`] (`64` threads).
pub const GGML_TOPK_QSA_W64_THREADS: u32 = 64;
/// Kernarg byte size for [`GGML_TOPK_QSA_W64_KERNEL_NAME`] (`2` ptrs + `2` u32 = `24` B).
pub const GGML_TOPK_QSA_W64_KERNARG_BYTES: u32 = 24;
/// Static LDS byte size for [`GGML_TOPK_QSA_W64_KERNEL_NAME`] key array (`1024 × 4` B = `4,096` B).
pub const GGML_TOPK_QSA_W64_LDS_BYTES: u32 = 1024 * 4;

/// Flag bit: write optional `dst_f32_ptr` in [`GGML_DSV4_HC_PRE_Q8_1_W64_KERNEL_NAME`].
pub const GGML_DSV4_HC_PRE_Q8_1_FLAG_WRITE_F32: u32 = 1 << 0;

/// Flag bit: write optional `comb_dst_ptr` in [`GGML_MOE_COMBINE_HC_POST_W64_KERNEL_NAME`].
pub const GGML_MOE_COMBINE_FLAG_WRITE_COMB_DST: u32 = 1 << 0;
/// Flag bit: execute optional `dsv4_hc_post` in [`GGML_MOE_COMBINE_HC_POST_W64_KERNEL_NAME`].
pub const GGML_MOE_COMBINE_FLAG_DO_HC_POST: u32 = 1 << 1;
/// Flag bit: multiply experts by `expert_scale_ptr` in [`GGML_MOE_COMBINE_HC_POST_W64_KERNEL_NAME`].
pub const GGML_MOE_COMBINE_FLAG_HAS_EXPERT_SCALE: u32 = 1 << 2;
/// Flag bit: add optional `shexp_ptr` in [`GGML_MOE_COMBINE_HC_POST_W64_KERNEL_NAME`].
pub const GGML_MOE_COMBINE_FLAG_HAS_SHEXP: u32 = 1 << 3;
/// Flag bit: multiply `shexp` by `sigmoid(shared_gate[tok])` in [`GGML_MOE_COMBINE_HC_POST_W64_KERNEL_NAME`].
pub const GGML_MOE_COMBINE_FLAG_HAS_SHARED_GATE_SIGMOID: u32 = 1 << 4;

/// Parsed upstream `moe_weighted_reduction` symbol (`b13146` 5-arg F32 or `b13603+` 6-arg `<float>`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ParsedGgmlMoeWeightedReductionSymbol {
    pub has_expert_scale_arg: bool,
}

/// Decoded `moe_weighted_reduction` launch ready for [`GGML_MOE_COMBINE_HC_POST_W64_KERNEL_NAME`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedGgmlMoeWeightedReductionLaunch {
    pub experts_ptr: u64,
    pub expert_scale_ptr: u64,
    pub weights_ptr: u64,
    pub dst_ptr: u64,
    pub n_embd: u64,
    pub n_vec4: u32,
    pub n_tokens: u32,
    pub n_expert_used: u32,
    pub grid_dim: [u32; 3],
    pub block_dim: [u32; 3],
    pub kernarg: [u8; GGML_MOE_COMBINE_HC_POST_W64_KERNARG_BYTES as usize],
}

/// Parsed upstream `ssm_conv_state<float, split_d_inner, 4>` symbol.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ParsedGgmlSsmConvStateSymbol {
    pub split_d_inner: u32,
    pub d_conv: u32,
}

/// Decoded `ssm_conv_state<float, 128, 4>` (`n_t == 1`, `cols == null`, `n_dst == 3`) launch
/// ready for [`GGML_SSM_CONV_STATE_NT1_W64_KERNEL_NAME`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedGgmlSsmConvStateLaunch {
    pub state_ptr: u64,
    pub x_ptr: u64,
    pub store_ptr: u64,
    pub w_ptr: u64,
    pub dst_ptr: u64,
    pub state_ss: i64,
    pub x_ss: i64,
    pub store_ss: i64,
    pub dst_nb2_elems: i64,
    pub src1_nb1_b: i32,
    pub nr: u32,
    pub n_s: u32,
    pub grid_dim: [u32; 3],
    pub block_dim: [u32; 3],
    pub kernarg: [u8; GGML_SSM_CONV_STATE_NT1_W64_KERNARG_BYTES as usize],
}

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

/// Parsed upstream `ggml_cuda_gated_delta_net_mma::gdn_single<C, V, BLOCKS>` symbol.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ParsedGgmlGdnMmaSymbol {
    pub chunk_size: u32,
    pub v_tile: u32,
    pub blocks: u32,
}

/// Decoded `ggml_cuda_gdn_mma_args` launch ready for [`GGML_GDN_MMA_D128_KERNEL_NAME`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedGgmlGdnMmaLaunch {
    pub q_ptr: u64,
    pub k_ptr: u64,
    pub v_ptr: u64,
    pub g_ptr: u64,
    pub beta_ptr: u64,
    pub state_ptr: u64,
    pub dst_ptr: u64,
    pub state_out_ptr: u64,
    pub h: u64,
    pub h_k: u64,
    pub n_tokens: u64,
    pub n_seqs: u64,
    pub rq3: u64,
    pub sq2: i64,
    pub sq3: i64,
    pub sv2: i64,
    pub sv3: i64,
    pub sb2: i64,
    pub sb3: i64,
    pub grid_dim: [u32; 3],
    pub block_dim: [u32; 3],
    pub kernarg: [u8; GGML_GDN_MMA_D128_KERNARG_BYTES as usize],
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

/// Decoded transposed-`src1` `concat_non_cont<uint32_t, 0>` launch ready for
/// [`GGML_CONCAT_NON_CONT_U32_T0_KERNEL_NAME`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedGgmlConcatU32T0Launch {
    pub src0_ptr: u64,
    pub src1_ptr: u64,
    pub dst_ptr: u64,
    pub src0_bytes: u64,
    pub src1_bytes: u64,
    pub dst_bytes: u64,
    pub grid_dim: [u32; 3],
    pub block_dim: [u32; 3],
    pub kernarg: [u8; GGML_CONCAT_NON_CONT_U32_T0_KERNARG_BYTES as usize],
}

/// Decoded `dequantize_block_q4_K/q5_K/iq4_xs<half>` launch (`16` blocks per `256`-thread WG).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedGgmlDequantF16Launch {
    pub vx_ptr: u64,
    pub y_ptr: u64,
    pub vx_bytes: u64,
    pub y_bytes: u64,
    pub grid_dim: [u32; 3],
    pub block_dim: [u32; 3],
    pub kernarg: [u8; 24],
}

/// Decoded `convert_unary_cont_vec4<float, __half>` or `<__half, float>` launch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedGgmlCvtV4Launch {
    pub vx_ptr: u64,
    pub y_ptr: u64,
    pub k4: u64,
    pub vx_bytes: u64,
    pub y_bytes: u64,
    pub grid_dim: [u32; 3],
    pub block_dim: [u32; 3],
    pub kernarg: [u8; GGML_CVT_V4_KERNARG_BYTES as usize],
}

/// Parsed upstream `dsv4_hc_pre<gated, float>` symbol (`llama-b13146` 2-template-arg form).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ParsedGgmlDsv4HcPreSymbol {
    pub gated: bool,
}

/// Decoded `dsv4_hc_pre<true, float>` launch ready for [`GGML_DSV4_HC_PRE_W64_KERNEL_NAME`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedGgmlDsv4HcPreLaunch {
    pub x_ptr: u64,
    pub weights_ptr: u64,
    pub dst_ptr: u64,
    pub n_vec4: u32,
    pub n_tokens: u32,
    pub sx1_b: i64,
    pub sx2_b: i64,
    pub sw1_b: i64,
    pub sw2_b: i64,
    pub sd1_b: i64,
    pub grid_dim: [u32; 3],
    pub block_dim: [u32; 3],
    pub kernarg: [u8; GGML_DSV4_HC_PRE_W64_KERNARG_BYTES as usize],
}

/// Parsed upstream `dsv4_hc_post<has_comb, gated, float>` symbol (`llama-b13146` 3-template-arg form).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ParsedGgmlDsv4HcPostSymbol {
    pub has_comb: bool,
    pub gated: bool,
}

/// Decoded `dsv4_hc_post<false, true, float>` launch ready for [`GGML_DSV4_HC_POST_W64_KERNEL_NAME`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedGgmlDsv4HcPostLaunch {
    pub x_ptr: u64,
    pub residual_ptr: u64,
    pub post_ptr: u64,
    pub dst_ptr: u64,
    pub n_vec4: u32,
    pub n_tokens: u32,
    pub sx1_b: i64,
    pub sr1_b: i64,
    pub sr2_b: i64,
    pub sp0_b: i64,
    pub sp1_b: i64,
    pub sd1_b: i64,
    pub sd2_b: i64,
    pub grid_dim: [u32; 3],
    pub block_dim: [u32; 3],
    pub kernarg: [u8; GGML_DSV4_HC_POST_W64_KERNARG_BYTES as usize],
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

fn val64_arg(name: &str, offset: u32) -> KernelArgMetadata {
    KernelArgMetadata {
        name: name.to_owned(),
        offset,
        size: 8,
        value_kind: ValueKind::ByValue,
    }
}

/// Parsed upstream `quantize_mmq_q8_1<float, mmq_q8_1_ds_layout::D4, scatter>` symbol
/// (`ggml-org/llama.cpp` `ade310008`: `ELb0E` = normal, `ELb1E` = token-to-expert scatter fanout).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ParsedGgmlQuantizeMmqSymbol {
    pub ds_layout: u32,
    pub scatter: bool,
}

/// Decoded `quantize_mmq_q8_1<float, D4, scatter>` launch ready for
/// [`GGML_QUANTIZE_MMQ_Q8_1_D4_KERNEL_NAME`] (`scatter=false`) or
/// [`GGML_QUANTIZE_MMQ_Q8_1_D4_FANOUT_KERNEL_NAME`] (`scatter=true`) dispatch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedGgmlQuantizeMmqLaunch {
    pub x_ptr: u64,
    pub ids_ptr: u64,
    pub vy_ptr: u64,
    pub ne00: i64,
    pub s01: i64,
    pub s02: i64,
    pub s03: i64,
    pub ne0: i64,
    pub ne1: u32,
    pub ne2: u32,
    pub ne3: u32,
    pub n_expert_used: u32,
    pub grid_dim: [u32; 3],
    pub block_dim: [u32; 3],
    pub kernarg: [u8; GGML_QUANTIZE_MMQ_Q8_1_D4_KERNARG_BYTES as usize],
}

/// Parsed upstream `mm_ids_helper<n_expert_used_template>` symbol (`llama-b13146`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ParsedGgmlMmIdsHelperSymbol {
    pub n_expert_used: i32,
}

/// Decoded `mm_ids_helper<8>` launch ready for [`GGML_MM_IDS_HELPER_8_KERNEL_NAME`] dispatch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedGgmlMmIdsHelperLaunch {
    pub ids_ptr: u64,
    pub ids_src1_ptr: u64,
    pub ids_dst_ptr: u64,
    pub tile_spec_ptr: u64,
    pub dst_ptr: u64,
    pub stride_channel_dst: i64,
    pub stride_col_dst: i64,
    pub n_tokens: u32,
    pub n_experts: u32,
    pub nchannels_y: u32,
    pub sis1: i32,
    pub nrows: u32,
    pub tile_width: [u32; 3],
    pub write_inverse: bool,
    pub nblocks_zero: u32,
    pub grid_dim: [u32; 3],
    pub block_dim: [u32; 3],
    pub kernarg: [u8; GGML_MM_IDS_HELPER_8_KERNARG_BYTES as usize],
}

fn i64_arg(name: &str, offset: u32) -> KernelArgMetadata {
    KernelArgMetadata {
        name: name.to_owned(),
        offset,
        size: 8,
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

pub(crate) fn concat_non_cont_u32_t0_kernel_metadata(target: IsaTarget) -> KernelMetadata {
    let mut args = vec![
        ptr_arg("src0_ptr", 0),
        ptr_arg("src1_ptr", 8),
        ptr_arg("dst_ptr", 16),
    ];
    let stride_names = [
        "nb01", "nb02", "nb03", "nb10", "nb12", "nb13", "nb1", "nb2", "nb3",
    ];
    for (idx, name) in stride_names.iter().enumerate() {
        args.push(KernelArgMetadata {
            name: (*name).to_owned(),
            offset: 24 + (idx as u32) * 8,
            size: 8,
            value_kind: ValueKind::ByValue,
        });
    }
    let u32_names = ["ne00", "ne10", "ne0", "ne1", "ne2", "ne3"];
    for (idx, name) in u32_names.iter().enumerate() {
        args.push(val32_arg(name, 96 + (idx as u32) * 4));
    }
    KernelMetadata {
        symbol: format!("{GGML_CONCAT_NON_CONT_U32_T0_KERNEL_NAME}.kd"),
        name: GGML_CONCAT_NON_CONT_U32_T0_KERNEL_NAME.to_owned(),
        kernarg_segment_size: GGML_CONCAT_NON_CONT_U32_T0_KERNARG_BYTES,
        group_segment_fixed_size: GGML_CONCAT_NON_CONT_U32_T0_LDS_BYTES,
        private_segment_fixed_size: 0,
        wavefront_size: target.native_wave_size(),
        max_flat_workgroup_size: GGML_CONCAT_NON_CONT_U32_T0_THREADS,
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

pub(crate) fn unary_gated_sigmoid_q8_1_kernel_metadata(target: IsaTarget) -> KernelMetadata {
    KernelMetadata {
        symbol: format!("{GGML_UNARY_GATED_SIGMOID_Q8_1_KERNEL_NAME}.kd"),
        name: GGML_UNARY_GATED_SIGMOID_Q8_1_KERNEL_NAME.to_owned(),
        kernarg_segment_size: GGML_UNARY_GATED_SIGMOID_Q8_1_KERNARG_BYTES,
        group_segment_fixed_size: 0,
        private_segment_fixed_size: 0,
        wavefront_size: target.native_wave_size(),
        max_flat_workgroup_size: GGML_UNARY_GATED_SIGMOID_Q8_1_THREADS,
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

pub(crate) fn unary_silu_q8_1_kernel_metadata(target: IsaTarget) -> KernelMetadata {
    KernelMetadata {
        symbol: format!("{GGML_UNARY_SILU_Q8_1_KERNEL_NAME}.kd"),
        name: GGML_UNARY_SILU_Q8_1_KERNEL_NAME.to_owned(),
        kernarg_segment_size: GGML_UNARY_SILU_Q8_1_KERNARG_BYTES,
        group_segment_fixed_size: 0,
        private_segment_fixed_size: 0,
        wavefront_size: target.native_wave_size(),
        max_flat_workgroup_size: GGML_UNARY_SILU_Q8_1_THREADS,
        args: vec![
            ptr_arg("x_ptr", 0),
            ptr_arg("dst_f32_ptr", 8),
            ptr_arg("dst_q8_1_ptr", 16),
            val32_arg("n_cols", 24),
            val32_arg("nrows", 28),
            val32_arg("kx_padded", 32),
            val32_arg("stride_row_q8_blocks", 36),
            val32_arg("_pad0", 40),
            val32_arg("_pad1", 44),
        ],
    }
}

pub(crate) fn quantize_q8_1_f32_kernel_metadata(target: IsaTarget) -> KernelMetadata {
    KernelMetadata {
        symbol: format!("{GGML_QUANTIZE_Q8_1_F32_KERNEL_NAME}.kd"),
        name: GGML_QUANTIZE_Q8_1_F32_KERNEL_NAME.to_owned(),
        kernarg_segment_size: GGML_QUANTIZE_Q8_1_F32_KERNARG_BYTES,
        group_segment_fixed_size: 0,
        private_segment_fixed_size: 0,
        wavefront_size: target.native_wave_size(),
        max_flat_workgroup_size: GGML_QUANTIZE_Q8_1_F32_THREADS,
        args: vec![
            ptr_arg("x_ptr", 0),
            ptr_arg("vy_ptr", 8),
            val64_arg("s01_elems", 16),
            val32_arg("n_cols", 24),
            val32_arg("nrows", 28),
            val32_arg("n_blks_row", 32),
            val32_arg("_pad", 36),
        ],
    }
}

pub(crate) fn unary_silu_add_f32_kernel_metadata(target: IsaTarget) -> KernelMetadata {
    KernelMetadata {
        symbol: format!("{GGML_UNARY_SILU_ADD_F32_KERNEL_NAME}.kd"),
        name: GGML_UNARY_SILU_ADD_F32_KERNEL_NAME.to_owned(),
        kernarg_segment_size: GGML_UNARY_SILU_ADD_F32_KERNARG_BYTES,
        group_segment_fixed_size: 0,
        private_segment_fixed_size: 0,
        wavefront_size: target.native_wave_size(),
        max_flat_workgroup_size: GGML_UNARY_SILU_ADD_F32_THREADS,
        args: vec![
            ptr_arg("x_ptr", 0),
            ptr_arg("other_ptr", 8),
            ptr_arg("src2_ptr", 16),
            ptr_arg("dst_f32_ptr", 24),
            ptr_arg("dst_ptr", 32),
            val32_arg("k", 40),
            val32_arg("flags", 44),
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
        grid_dim: [h as u32, n_seqs as u32, 32],
        block_dim: [GGML_GDN_F32_D128_THREADS, 1, 1],
        kernarg: ka,
    })
}

pub(crate) fn gdn_mma_d128_kernel_metadata(target: IsaTarget) -> KernelMetadata {
    let mut args = Vec::with_capacity(23);
    for (i, name) in [
        "q_ptr",
        "k_ptr",
        "v_ptr",
        "g_ptr",
        "beta_ptr",
        "curr_state_ptr",
        "dst_ptr",
        "state_ptr",
    ]
    .iter()
    .enumerate()
    {
        args.push(ptr_arg(name, (i as u32) * 8));
    }
    for (i, name) in [
        "H", "H_k", "n_tokens", "n_seqs", "rq3", "sq1", "sq2", "sq3", "sv1", "sv2", "sv3", "sb1",
        "sb2", "sb3",
    ]
    .iter()
    .enumerate()
    {
        args.push(KernelArgMetadata {
            name: (*name).to_owned(),
            offset: 64 + (i as u32) * 8,
            size: 8,
            value_kind: ValueKind::ByValue,
        });
    }
    args.push(val32_arg("scale", 176));
    KernelMetadata {
        symbol: format!("{GGML_GDN_MMA_D128_KERNEL_NAME}.kd"),
        name: GGML_GDN_MMA_D128_KERNEL_NAME.to_owned(),
        kernarg_segment_size: GGML_GDN_MMA_D128_KERNARG_BYTES,
        group_segment_fixed_size: if target.is_cdna() {
            GGML_GDN_MMA_D128_LDS_BYTES
        } else {
            0
        },
        private_segment_fixed_size: 0,
        wavefront_size: target.native_wave_size(),
        max_flat_workgroup_size: GGML_GDN_MMA_D128_THREADS,
        args,
    }
}

fn parse_li_u32(s: &str) -> Option<(u32, &str)> {
    let rest = s.strip_prefix("Li")?;
    let end = rest.find('E')?;
    let val = rest[..end].parse::<u32>().ok()?;
    Some((val, &rest[end + 1..]))
}

/// Matches upstream `ggml_cuda_gated_delta_net_mma::gdn_single<C, V, BLOCKS>(ggml_cuda_gdn_mma_args)`
/// (`llama-b13146`) and `gdn_single<float, C, V, BLOCKS>(ggml_cuda_gdn_mma_args<float>)`
/// (`llama-b13603`).
///
/// Exact upstream struct layout (`ggml/src/ggml-cuda/gated-delta-net-mma.cuh` @ `ade310008`,
/// `sizeof == 184` bytes; identical for `ggml_cuda_gdn_mma_args<float>`):
/// - `0..64`:   `q, k, v, g, beta, state, dst, state_out` (`8 × ptr`)
/// - `64..176`: `H, H_k, n_tokens, n_seqs, rq3, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3` (`14 × int64_t`)
/// - `176..180`: `scale` (`float`)
/// - `180..181`: `eligible` (`bool`), padded to `184` bytes.
pub fn parse_ggml_gdn_mma_symbol(
    name: &str,
    meta: &KernelMetadata,
) -> Option<ParsedGgmlGdnMmaSymbol> {
    let rest = name.strip_prefix("_ZN29ggml_cuda_gated_delta_net_mma10gdn_singleI")?;
    let (templated_f32, rest) = if let Some(after_f) = rest.strip_prefix('f') {
        (true, after_f)
    } else {
        (false, rest)
    };
    let (chunk_size, rest) = parse_li_u32(rest)?;
    let (v_tile, rest) = parse_li_u32(rest)?;
    let (blocks, rest) = if let Some((b, r)) = parse_li_u32(rest) {
        (b, r)
    } else {
        (1, rest)
    };
    let expected_tail = if templated_f32 {
        "EEv22ggml_cuda_gdn_mma_argsIT_E"
    } else {
        "EEv22ggml_cuda_gdn_mma_args"
    };
    if rest != expected_tail {
        return None;
    }
    if chunk_size < 16
        || !chunk_size.is_power_of_two()
        || v_tile == 0
        || 128 % v_tile != 0
        || blocks == 0
    {
        return None;
    }
    // Single by-value `ggml_cuda_gdn_mma_args` struct parameter (`eligible` ends at offset 181).
    if meta.args.len() != 1 || meta.args[0].size < 181 {
        return None;
    }
    Some(ParsedGgmlGdnMmaSymbol {
        chunk_size,
        v_tile,
        blocks,
    })
}

/// Decodes an intercepted `gdn_single` launch into [`DecodedGgmlGdnMmaLaunch`].
pub fn decode_ggml_gdn_mma_launch(
    _parsed: ParsedGgmlGdnMmaSymbol,
    meta: &KernelMetadata,
    ptx_kernargs: &[u8],
) -> Option<DecodedGgmlGdnMmaLaunch> {
    let arg0 = meta.args.first()?;
    if meta.args.len() != 1 || arg0.size < 181 {
        return None;
    }
    let base = arg0.offset as usize;
    let q_ptr = read_le_u64(ptx_kernargs, base)?;
    let k_ptr = read_le_u64(ptx_kernargs, base + 8)?;
    let v_ptr = read_le_u64(ptx_kernargs, base + 16)?;
    let g_ptr = read_le_u64(ptx_kernargs, base + 24)?;
    let beta_ptr = read_le_u64(ptx_kernargs, base + 32)?;
    let state_ptr = read_le_u64(ptx_kernargs, base + 40)?;
    let dst_ptr = read_le_u64(ptx_kernargs, base + 48)?;
    let state_out_ptr = read_le_u64(ptx_kernargs, base + 56)?;
    if [
        q_ptr,
        k_ptr,
        v_ptr,
        g_ptr,
        beta_ptr,
        state_ptr,
        dst_ptr,
        state_out_ptr,
    ]
    .contains(&0)
    {
        return None;
    }
    let h_i64 = read_le_i64(ptx_kernargs, base + 64)?;
    let h_k_i64 = read_le_i64(ptx_kernargs, base + 72)?;
    let n_tokens_i64 = read_le_i64(ptx_kernargs, base + 80)?;
    let n_seqs_i64 = read_le_i64(ptx_kernargs, base + 88)?;
    let rq3_i64 = read_le_i64(ptx_kernargs, base + 96)?;
    let sq2 = read_le_i64(ptx_kernargs, base + 112)?;
    let sq3 = read_le_i64(ptx_kernargs, base + 120)?;
    let sv2 = read_le_i64(ptx_kernargs, base + 136)?;
    let sv3 = read_le_i64(ptx_kernargs, base + 144)?;
    let sb2 = read_le_i64(ptx_kernargs, base + 160)?;
    let sb3 = read_le_i64(ptx_kernargs, base + 168)?;
    let eligible = *ptx_kernargs.get(base + 180)?;
    if eligible == 0 {
        return None;
    }
    let h = u64::try_from(h_i64).ok()?;
    let h_k = u64::try_from(h_k_i64).ok()?;
    let n_tokens = u64::try_from(n_tokens_i64).ok()?;
    let n_seqs = u64::try_from(n_seqs_i64).ok()?;
    let rq3 = u64::try_from(rq3_i64).ok()?;
    if h == 0
        || h_k == 0
        || n_tokens == 0
        || n_seqs == 0
        || rq3 == 0
        || h > u64::from(u16::MAX)
        || n_seqs > u64::from(u16::MAX)
    {
        return None;
    }
    let mut kernarg = [0u8; GGML_GDN_MMA_D128_KERNARG_BYTES as usize];
    kernarg.copy_from_slice(ptx_kernargs.get(base..base + 180)?);
    Some(DecodedGgmlGdnMmaLaunch {
        q_ptr,
        k_ptr,
        v_ptr,
        g_ptr,
        beta_ptr,
        state_ptr,
        dst_ptr,
        state_out_ptr,
        h,
        h_k,
        n_tokens,
        n_seqs,
        rq3,
        sq2,
        sq3,
        sv2,
        sv3,
        sb2,
        sb3,
        grid_dim: [8, h as u32, n_seqs as u32],
        block_dim: [GGML_GDN_MMA_D128_THREADS, 1, 1],
        kernarg,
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

    let (lanes_per_row, lane_shift): (u32, u32) = if ne0 <= 128 {
        (32, 5)
    } else if ne0 <= 1024 {
        (64, 6)
    } else if ne0 <= 2048 {
        (128, 7)
    } else {
        (256, 8)
    };
    let lane_mask = lanes_per_row - 1;
    let use_vec4 = u32::from(
        ne00.is_multiple_of(4)
            && ne10.is_multiple_of(4)
            && nb01.is_multiple_of(16)
            && nb11.is_multiple_of(16)
            && nb1.is_multiple_of(16),
    );
    let rows_per_wg = GGML_CONCAT_NON_CONT_U32_THREADS / lanes_per_row;
    let grid_x = n_rows_u32.div_ceil(rows_per_wg);

    let span_bytes = |elems0: u32, b0: u64, b1: u64, b2: u64, b3: u64| -> u64 {
        if elems0 == 0 || ne1 == 0 || ne2 == 0 || ne3 == 0 {
            return 0;
        }
        u64::from(ne3.saturating_sub(1))
            .saturating_mul(b3)
            .saturating_add(u64::from(ne2.saturating_sub(1)).saturating_mul(b2))
            .saturating_add(u64::from(ne1.saturating_sub(1)).saturating_mul(b1))
            .saturating_add(u64::from(elems0.saturating_sub(1)).saturating_mul(b0))
            .saturating_add(4)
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
        lane_shift,
        lane_mask,
        use_vec4,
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
        src0_bytes: span_bytes(ne00, nb00, nb01, nb02, nb03),
        src1_bytes: span_bytes(ne10, nb10, nb11, nb12, nb13),
        dst_bytes: span_bytes(ne0, nb0, nb1, nb2, nb3),
        grid_dim: [grid_x, 1, 1],
        block_dim: [GGML_CONCAT_NON_CONT_U32_THREADS, 1, 1],
        kernarg: ka,
    })
}

#[allow(clippy::too_many_arguments)]
fn checked_concat_span_bytes(
    elems0: u32,
    b0: u64,
    ne1: u32,
    b1: u64,
    ne2: u32,
    b2: u64,
    ne3: u32,
    b3: u64,
) -> Option<u64> {
    if elems0 == 0 || ne1 == 0 || ne2 == 0 || ne3 == 0 {
        return Some(0);
    }
    u64::from(ne3 - 1)
        .checked_mul(b3)?
        .checked_add(u64::from(ne2 - 1).checked_mul(b2)?)?
        .checked_add(u64::from(ne1 - 1).checked_mul(b1)?)?
        .checked_add(u64::from(elems0 - 1).checked_mul(b0)?)?
        .checked_add(4)
}

/// Decodes an intercepted transposed-`src1` `concat_non_cont<uint32_t, 0>` launch into
/// [`DecodedGgmlConcatU32T0Launch`] for the `32×33` LDS-tiled transpose + prefix kernel.
pub fn decode_ggml_concat_non_cont_u32_t0_launch(
    meta: &KernelMetadata,
    ptx_kernargs: &[u8],
) -> Option<DecodedGgmlConcatU32T0Launch> {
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

    // Reject wrapped negative strides (size_t parameters that exceed i64::MAX).
    let max_stride = i64::MAX as u64;
    if [nb01, nb02, nb03, nb10, nb12, nb13, nb1, nb2, nb3]
        .iter()
        .any(|&s| s > max_stride)
    {
        return None;
    }

    if nb00 != 4
        || nb11 != 4
        || nb0 != 4
        || nb10 == 4
        || nb10 == 0
        || !nb10.is_multiple_of(4)
        || ne0 == 0
        || ne1 == 0
        || ne10 == 0
        || ne2 == 0
        || ne3 == 0
        || ne00.checked_add(ne10) != Some(ne0)
        || ne00.checked_add(32).is_none()
        || ne10.checked_add(31).is_none()
        || ne1.checked_add(31).is_none()
        || ne01 < u64::from(ne1)
        || ne02 < u64::from(ne2)
        || ne03 < u64::from(ne3)
        || ne11 < u64::from(ne1)
        || ne12 < u64::from(ne2)
        || ne13 < u64::from(ne3)
    {
        return None;
    }

    // Ensure 4-byte alignment for all scalar `i32` loads/stores actually exercised.
    if !src1_ptr.is_multiple_of(4)
        || !dst_ptr.is_multiple_of(4)
        || (ne00 > 0 && !src0_ptr.is_multiple_of(4))
        || (ne1 > 1 && (!nb1.is_multiple_of(4) || (ne00 > 0 && !nb01.is_multiple_of(4))))
        || (ne2 > 1
            && (!nb12.is_multiple_of(4)
                || !nb2.is_multiple_of(4)
                || (ne00 > 0 && !nb02.is_multiple_of(4))))
        || (ne3 > 1
            && (!nb13.is_multiple_of(4)
                || !nb3.is_multiple_of(4)
                || (ne00 > 0 && !nb03.is_multiple_of(4))))
    {
        return None;
    }

    let grid_x = ne10.div_ceil(32);
    let grid_y = ne1.div_ceil(32);
    let grid_z = ne2.checked_mul(ne3)?;
    if grid_y > u32::from(u16::MAX) || grid_z > u32::from(u16::MAX) {
        return None;
    }

    let src0_bytes = checked_concat_span_bytes(ne00, nb00, ne1, nb01, ne2, nb02, ne3, nb03)?;
    let src1_bytes = checked_concat_span_bytes(ne10, nb10, ne1, nb11, ne2, nb12, ne3, nb13)?;
    let dst_bytes = checked_concat_span_bytes(ne0, nb0, ne1, nb1, ne2, nb2, ne3, nb3)?;

    // Reject in-place aliasing and pointer arithmetic overflow.
    let ranges_overlap = |a_ptr: u64, a_len: u64, b_ptr: u64, b_len: u64| -> bool {
        if a_len == 0 || b_len == 0 {
            return false;
        }
        let Some(a_end) = a_ptr.checked_add(a_len) else {
            return true;
        };
        let Some(b_end) = b_ptr.checked_add(b_len) else {
            return true;
        };
        a_ptr < b_end && b_ptr < a_end
    };
    if ranges_overlap(dst_ptr, dst_bytes, src0_ptr, src0_bytes)
        || ranges_overlap(dst_ptr, dst_bytes, src1_ptr, src1_bytes)
    {
        return None;
    }

    let mut ka = [0u8; GGML_CONCAT_NON_CONT_U32_T0_KERNARG_BYTES as usize];
    for (idx, v) in [
        src0_ptr, src1_ptr, dst_ptr, nb01, nb02, nb03, nb10, nb12, nb13, nb1, nb2, nb3,
    ]
    .iter()
    .enumerate()
    {
        ka[idx * 8..(idx + 1) * 8].copy_from_slice(&v.to_le_bytes());
    }
    for (idx, v) in [ne00, ne10, ne0, ne1, ne2, ne3].iter().enumerate() {
        ka[96 + idx * 4..96 + (idx + 1) * 4].copy_from_slice(&v.to_le_bytes());
    }

    Some(DecodedGgmlConcatU32T0Launch {
        src0_ptr,
        src1_ptr,
        dst_ptr,
        src0_bytes,
        src1_bytes,
        dst_bytes,
        grid_dim: [grid_x, grid_y, grid_z],
        block_dim: [GGML_CONCAT_NON_CONT_U32_T0_THREADS, 1, 1],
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

/// Packs a `64`-byte kernarg buffer for [`GGML_UNARY_GATED_SIGMOID_Q8_1_KERNEL_NAME`].
#[allow(clippy::too_many_arguments)]
pub fn pack_ggml_unary_gated_sigmoid_q8_1_kernargs(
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
) -> [u8; GGML_UNARY_GATED_SIGMOID_Q8_1_KERNARG_BYTES as usize] {
    pack_ggml_unary_gated_q8_1_kernargs(
        x_ptr,
        g_ptr,
        dst_f32_ptr,
        dst_q8_1_ptr,
        n_cols,
        nrows,
        o0,
        o1,
        kx_padded,
        stride_row_q8_blocks,
    )
}

/// Packs a `48`-byte kernarg buffer for [`GGML_UNARY_SILU_Q8_1_KERNEL_NAME`].
pub fn pack_ggml_unary_silu_q8_1_kernargs(
    x_ptr: u64,
    dst_f32_ptr: u64,
    dst_q8_1_ptr: u64,
    n_cols: u32,
    nrows: u32,
    kx_padded: u32,
    stride_row_q8_blocks: u32,
) -> [u8; GGML_UNARY_SILU_Q8_1_KERNARG_BYTES as usize] {
    let mut ka = [0u8; GGML_UNARY_SILU_Q8_1_KERNARG_BYTES as usize];
    ka[0..8].copy_from_slice(&x_ptr.to_le_bytes());
    ka[8..16].copy_from_slice(&dst_f32_ptr.to_le_bytes());
    ka[16..24].copy_from_slice(&dst_q8_1_ptr.to_le_bytes());
    ka[24..28].copy_from_slice(&n_cols.to_le_bytes());
    ka[28..32].copy_from_slice(&nrows.to_le_bytes());
    ka[32..36].copy_from_slice(&kx_padded.to_le_bytes());
    ka[36..40].copy_from_slice(&stride_row_q8_blocks.to_le_bytes());
    ka
}

/// Packs a `40`-byte kernarg buffer for [`GGML_QUANTIZE_Q8_1_F32_KERNEL_NAME`].
pub fn pack_ggml_quantize_q8_1_f32_kernargs(
    x_ptr: u64,
    vy_ptr: u64,
    s01_elems: u64,
    n_cols: u32,
    nrows: u32,
    n_blks_row: u32,
) -> [u8; GGML_QUANTIZE_Q8_1_F32_KERNARG_BYTES as usize] {
    let mut ka = [0u8; GGML_QUANTIZE_Q8_1_F32_KERNARG_BYTES as usize];
    ka[0..8].copy_from_slice(&x_ptr.to_le_bytes());
    ka[8..16].copy_from_slice(&vy_ptr.to_le_bytes());
    ka[16..24].copy_from_slice(&s01_elems.to_le_bytes());
    ka[24..28].copy_from_slice(&n_cols.to_le_bytes());
    ka[28..32].copy_from_slice(&nrows.to_le_bytes());
    ka[32..36].copy_from_slice(&n_blks_row.to_le_bytes());
    ka
}

/// Packs a `48`-byte kernarg buffer for [`GGML_UNARY_SILU_ADD_F32_KERNEL_NAME`].
/// `flags`: bit 0 = `has_src2`, bit 1 = `write_silu_dst`, bit 2 = `vec4_fast` (`k % 4 == 0` and 16B aligned).
pub fn pack_ggml_unary_silu_add_f32_kernargs(
    x_ptr: u64,
    other_ptr: u64,
    src2_ptr: u64,
    dst_f32_ptr: u64,
    dst_ptr: u64,
    k: u32,
    flags: u32,
) -> [u8; GGML_UNARY_SILU_ADD_F32_KERNARG_BYTES as usize] {
    let mut ka = [0u8; GGML_UNARY_SILU_ADD_F32_KERNARG_BYTES as usize];
    ka[0..8].copy_from_slice(&x_ptr.to_le_bytes());
    ka[8..16].copy_from_slice(&other_ptr.to_le_bytes());
    ka[16..24].copy_from_slice(&src2_ptr.to_le_bytes());
    ka[24..32].copy_from_slice(&dst_f32_ptr.to_le_bytes());
    ka[32..40].copy_from_slice(&dst_ptr.to_le_bytes());
    ka[40..44].copy_from_slice(&k.to_le_bytes());
    ka[44..48].copy_from_slice(&flags.to_le_bytes());
    ka
}

/// Packs a `64`-byte kernarg buffer for [`GGML_UNARY_GATED_MMQ_D4_KERNEL_NAME`].
#[allow(clippy::too_many_arguments)]
pub fn pack_ggml_unary_gated_mmq_d4_kernargs(
    x_ptr: u64,
    g_ptr: u64,
    dst_f32_ptr: u64,
    vy_ptr: u64,
    n_cols: u32,
    nrows: u32,
    o0: u32,
    o1: u32,
    ne0: u32,
    s01: u32,
) -> [u8; GGML_UNARY_GATED_MMQ_D4_KERNARG_BYTES as usize] {
    let mut ka = [0u8; GGML_UNARY_GATED_MMQ_D4_KERNARG_BYTES as usize];
    ka[0..8].copy_from_slice(&x_ptr.to_le_bytes());
    ka[8..16].copy_from_slice(&g_ptr.to_le_bytes());
    ka[16..24].copy_from_slice(&dst_f32_ptr.to_le_bytes());
    ka[24..32].copy_from_slice(&vy_ptr.to_le_bytes());
    ka[32..36].copy_from_slice(&n_cols.to_le_bytes());
    ka[36..40].copy_from_slice(&nrows.to_le_bytes());
    ka[40..44].copy_from_slice(&o0.to_le_bytes());
    ka[44..48].copy_from_slice(&o1.to_le_bytes());
    ka[48..52].copy_from_slice(&ne0.to_le_bytes());
    ka[52..56].copy_from_slice(&s01.to_le_bytes());
    ka
}

/// Packs a `112`-byte kernarg buffer for [`GGML_RMS_NORM_F32_W64_KERNEL_NAME`].
/// `flags`: bit 0 = `pair_mode` (Wave64 only: 2 rows/WG, 32 lanes/row, `ncols <= 128 && nrows % 2 == 0`),
/// bit 1 = `has_add_and_scale` (apply `scale_out` after `add` instead of folding into `rsq`).
#[allow(clippy::too_many_arguments)]
pub fn pack_ggml_rms_norm_f32_w64_kernargs(
    x_ptr: u64,
    dst_ptr: u64,
    mul_ptr: u64,
    add_ptr: u64,
    stride_row_x: i64,
    stride_ch_x: i64,
    mul_stride_row: i64,
    mul_stride_ch: i64,
    add_stride_row: i64,
    add_stride_ch: i64,
    ncols: u32,
    nrows: u32,
    nchannels: u32,
    eps: f32,
    scale_out: f32,
    flags: u32,
) -> [u8; GGML_RMS_NORM_F32_W64_KERNARG_BYTES as usize] {
    let mut ka = [0u8; GGML_RMS_NORM_F32_W64_KERNARG_BYTES as usize];
    let inv_ncols = if ncols > 0 { 1.0f32 / (ncols as f32) } else { 0.0f32 };
    ka[0..8].copy_from_slice(&x_ptr.to_le_bytes());
    ka[8..16].copy_from_slice(&dst_ptr.to_le_bytes());
    ka[16..24].copy_from_slice(&mul_ptr.to_le_bytes());
    ka[24..32].copy_from_slice(&add_ptr.to_le_bytes());
    ka[32..40].copy_from_slice(&stride_row_x.to_le_bytes());
    ka[40..48].copy_from_slice(&stride_ch_x.to_le_bytes());
    ka[48..56].copy_from_slice(&mul_stride_row.to_le_bytes());
    ka[56..64].copy_from_slice(&mul_stride_ch.to_le_bytes());
    ka[64..72].copy_from_slice(&add_stride_row.to_le_bytes());
    ka[72..80].copy_from_slice(&add_stride_ch.to_le_bytes());
    ka[80..84].copy_from_slice(&ncols.to_le_bytes());
    ka[84..88].copy_from_slice(&nrows.to_le_bytes());
    ka[88..92].copy_from_slice(&nchannels.to_le_bytes());
    ka[92..96].copy_from_slice(&inv_ncols.to_le_bytes());
    ka[96..100].copy_from_slice(&eps.to_le_bytes());
    ka[100..104].copy_from_slice(&scale_out.to_le_bytes());
    ka[104..108].copy_from_slice(&flags.to_le_bytes());
    ka
}

fn dequant_f16_kernel_metadata(
    target: IsaTarget,
    name: &str,
    threads: u32,
) -> KernelMetadata {
    KernelMetadata {
        symbol: format!("{name}.kd"),
        name: name.to_owned(),
        kernarg_segment_size: 24,
        group_segment_fixed_size: 0,
        private_segment_fixed_size: 0,
        wavefront_size: target.native_wave_size(),
        max_flat_workgroup_size: threads,
        args: vec![
            ptr_arg("vx_ptr", 0),
            ptr_arg("y_ptr", 8),
            val32_arg("nb", 16),
            val32_arg("_pad", 20),
        ],
    }
}

fn cvt_v4_kernel_metadata(target: IsaTarget, name: &str) -> KernelMetadata {
    KernelMetadata {
        symbol: format!("{name}.kd"),
        name: name.to_owned(),
        kernarg_segment_size: GGML_CVT_V4_KERNARG_BYTES,
        group_segment_fixed_size: 0,
        private_segment_fixed_size: 0,
        wavefront_size: target.native_wave_size(),
        max_flat_workgroup_size: GGML_CVT_V4_THREADS,
        args: vec![
            ptr_arg("vx_ptr", 0),
            ptr_arg("y_ptr", 8),
            KernelArgMetadata {
                name: "k4".to_owned(),
                offset: 16,
                size: 8,
                value_kind: ValueKind::ByValue,
            },
        ],
    }
}

fn is_ggml_dequant_f16_symbol(name: &str, stem: &str, meta: &KernelMetadata) -> bool {
    if meta.args.len() != 2 || meta.args[0].size != 8 || meta.args[1].size != 8 {
        return false;
    }
    let prefix = format!("_Z{}{stem}I", stem.len());
    let Some(rest) = name.strip_prefix(&prefix) else {
        return false;
    };
    let is_half = rest.starts_with("6__halfE")
        || rest.starts_with("9__nv_halfE")
        || rest.starts_with("4halfE")
        || rest.starts_with("DhE");
    is_half
        && (rest.ends_with("vPKvPT_") || rest.ends_with("vPKvPT0_") || rest.ends_with("vPKvP6__half"))
}

/// Matches upstream `dequantize_block_q4_K<half>(const void * vx, half * yy)`.
pub fn is_ggml_dequant_q4_k_f16_symbol(name: &str, meta: &KernelMetadata) -> bool {
    is_ggml_dequant_f16_symbol(name, "dequantize_block_q4_K", meta)
}

/// Matches upstream `dequantize_block_q5_K<half>(const void * vx, half * yy)`.
pub fn is_ggml_dequant_q5_k_f16_symbol(name: &str, meta: &KernelMetadata) -> bool {
    is_ggml_dequant_f16_symbol(name, "dequantize_block_q5_K", meta)
}

/// Matches upstream `dequantize_block_iq4_xs<half>(const void * vx, half * yy)`.
pub fn is_ggml_dequant_iq4_xs_f16_symbol(name: &str, meta: &KernelMetadata) -> bool {
    is_ggml_dequant_f16_symbol(name, "dequantize_block_iq4_xs", meta)
}

fn is_ggml_cvt_vec4_symbol(name: &str, meta: &KernelMetadata, f32_to_f16: bool) -> bool {
    if meta.args.len() != 3 || !meta.args.iter().all(|a| a.size == 8) {
        return false;
    }
    let Some(rest) = name.strip_prefix("_Z23convert_unary_cont_vec4I") else {
        return false;
    };
    let types_ok = if f32_to_f16 {
        rest.starts_with("f6__halfE")
            || rest.starts_with("f9__nv_halfE")
            || rest.starts_with("f4halfE")
            || rest.starts_with("fDhE")
    } else {
        rest.starts_with("6__halffE")
            || rest.starts_with("9__nv_halffE")
            || rest.starts_with("4halffE")
            || rest.starts_with("DhfE")
    };
    types_ok && (rest.ends_with("vPKvPT0_l") || rest.ends_with("vPKvPT0_x"))
}

/// Matches upstream `convert_unary_cont_vec4<float, __half>(const void * vx, half * y, int64_t k4)`.
pub fn is_ggml_cvt_f32_to_f16_v4_symbol(name: &str, meta: &KernelMetadata) -> bool {
    is_ggml_cvt_vec4_symbol(name, meta, true)
}

/// Matches upstream `convert_unary_cont_vec4<__half, float>(const void * vx, float * y, int64_t k4)`.
pub fn is_ggml_cvt_f16_to_f32_v4_symbol(name: &str, meta: &KernelMetadata) -> bool {
    is_ggml_cvt_vec4_symbol(name, meta, false)
}

/// Decodes a `2`-arg `dequantize_block_*<half>` launch into native `256`-thread `16`-blocks/WG kernargs.
pub fn decode_ggml_dequant_f16_launch(
    meta: &KernelMetadata,
    orig_grid: [u32; 3],
    kernarg: &[u8],
    qk: u32,
    block_bytes: u32,
) -> Option<DecodedGgmlDequantF16Launch> {
    if meta.args.len() != 2 || orig_grid[0] == 0 || orig_grid[1] != 1 || orig_grid[2] != 1 {
        return None;
    }
    if meta.args[0].size != 8 || meta.args[1].size != 8 {
        return None;
    }
    let vx_ptr = read_le_u64(kernarg, meta.args[0].offset as usize)?;
    let y_ptr = read_le_u64(kernarg, meta.args[1].offset as usize)?;
    if vx_ptr == 0 || y_ptr == 0 {
        return None;
    }
    let nb32 = orig_grid[0];
    let nb = u64::from(nb32);
    let vx_bytes = nb.checked_mul(u64::from(block_bytes))?;
    let y_bytes = nb.checked_mul(u64::from(qk))?.checked_mul(2)?;
    let mut ka = [0u8; 24];
    ka[0..8].copy_from_slice(&vx_ptr.to_le_bytes());
    ka[8..16].copy_from_slice(&y_ptr.to_le_bytes());
    ka[16..20].copy_from_slice(&nb32.to_le_bytes());
    Some(DecodedGgmlDequantF16Launch {
        vx_ptr,
        y_ptr,
        vx_bytes,
        y_bytes,
        grid_dim: [nb32.div_ceil(16), 1, 1],
        block_dim: [GGML_DEQUANT_Q5_K_F16_THREADS, 1, 1],
        kernarg: ka,
    })
}

/// Decodes a `convert_unary_cont_vec4<T0, T1>` launch into native `256`-thread `4`-vec4/thread kernargs.
pub fn decode_ggml_cvt_v4_launch(
    meta: &KernelMetadata,
    orig_grid: [u32; 3],
    kernarg: &[u8],
    src_elem_bytes: u32,
    dst_elem_bytes: u32,
) -> Option<DecodedGgmlCvtV4Launch> {
    if meta.args.len() != 3 || orig_grid[0] == 0 || orig_grid[1] != 1 || orig_grid[2] != 1 {
        return None;
    }
    if !meta.args.iter().all(|a| a.size == 8) {
        return None;
    }
    let vx_ptr = read_le_u64(kernarg, meta.args[0].offset as usize)?;
    let y_ptr = read_le_u64(kernarg, meta.args[1].offset as usize)?;
    let k4_i64 = read_le_i64(kernarg, meta.args[2].offset as usize)?;
    if vx_ptr == 0 || y_ptr == 0 || k4_i64 <= 0 {
        return None;
    }
    let k4 = k4_i64 as u64;
    let vx_bytes = k4.checked_mul(u64::from(src_elem_bytes).checked_mul(4)?)?;
    let y_bytes = k4.checked_mul(u64::from(dst_elem_bytes).checked_mul(4)?)?;
    let grid_x = u32::try_from(k4.div_ceil(1024)).ok()?.max(1);
    let mut ka = [0u8; GGML_CVT_V4_KERNARG_BYTES as usize];
    ka[0..8].copy_from_slice(&vx_ptr.to_le_bytes());
    ka[8..16].copy_from_slice(&y_ptr.to_le_bytes());
    ka[16..24].copy_from_slice(&k4.to_le_bytes());
    Some(DecodedGgmlCvtV4Launch {
        vx_ptr,
        y_ptr,
        k4,
        vx_bytes,
        y_bytes,
        grid_dim: [grid_x, 1, 1],
        block_dim: [GGML_CVT_V4_THREADS, 1, 1],
        kernarg: ka,
    })
}

/// Matches upstream `quantize_mmq_q8_1<float, mmq_q8_1_ds_layout(0) [D4], scatter>` (`10`-arg legacy or `11`-arg `b13146`).
pub fn parse_ggml_quantize_mmq_symbol(
    name: &str,
    meta: &KernelMetadata,
) -> Option<ParsedGgmlQuantizeMmqSymbol> {
    let info = parse_itanium_template(name)?;
    if info.base_name != "quantize_mmq_q8_1" || info.template_args.len() != 3 {
        return None;
    }
    let is_f32 = matches!(
        &info.template_args[0],
        crate::ggml_fingerprint::ItaniumTemplateArg::TypeName(t) if t == "f"
    );
    let ds_layout = match &info.template_args[1] {
        crate::ggml_fingerprint::ItaniumTemplateArg::EnumLiteral { enum_name, val }
            if enum_name == "mmq_q8_1_ds_layout" && *val == 0 =>
        {
            0u32
        }
        _ => return None,
    };
    let scatter = info.template_args[2].as_bool()?;
    let a = &meta.args;
    if !is_f32
        || !(a.len() == 10 || a.len() == 11)
        || a[0..8].iter().any(|x| x.size != 8)
        || a[8..].iter().any(|x| x.size != 4)
    {
        return None;
    }
    Some(ParsedGgmlQuantizeMmqSymbol { ds_layout, scatter })
}

/// Decodes an intercepted `quantize_mmq_q8_1<float, D4, scatter>` launch into [`DecodedGgmlQuantizeMmqLaunch`].
///
/// Upstream `ggml-org/llama.cpp` (`ade310008`) semantics:
/// - `scatter == false` (`ELb0E`, `arg[10] == 0` on 11-arg `b13146`): grid `[ne1, ceil(ne0/512), ne2*ne3]`;
///   `i01 = ids ? ids[blockIdx.x] : blockIdx.x`, `base_idx = i3*s03 + i2*s02 + i01*s01`, writes single slot
///   `ib = (blockIdx.z * (ne0/128) + k_block) * ne1 + blockIdx.x`.
/// - `scatter == true` (`ELb1E`, `arg[10] = n_expert_used > 0` on 11-arg `b13146`): grid
///   `[n_tokens, ceil(ne0/512), 1]`, `ids != NULL` (inverse map `token * n_expert_used + slot -> compact row`);
///   `base_idx = blockIdx.x * s02` (ignores `s01`/`s03`/`i2`/`i3`), quantizes once and scatters to
///   `ib = k_block * ne1 + ids[blockIdx.x * n_expert_used + slot]` for `slot in 0..n_expert_used`.
pub fn decode_ggml_quantize_mmq_launch(
    parsed: ParsedGgmlQuantizeMmqSymbol,
    meta: &KernelMetadata,
    grid_dim: [u32; 3],
    block_dim: [u32; 3],
    ptx_kernargs: &[u8],
) -> Option<DecodedGgmlQuantizeMmqLaunch> {
    let a = &meta.args;
    if parsed.ds_layout != 0
        || !(a.len() == 10 || a.len() == 11)
        || a[0..8].iter().any(|x| x.size != 8)
        || a[8..].iter().any(|x| x.size != 4)
    {
        return None;
    }
    if block_dim != [GGML_QUANTIZE_MMQ_Q8_1_D4_THREADS, 1, 1] {
        return None;
    }
    let x_ptr = read_le_u64(ptx_kernargs, a[0].offset as usize)?;
    let ids_ptr = read_le_u64(ptx_kernargs, a[1].offset as usize)?;
    let vy_ptr = read_le_u64(ptx_kernargs, a[2].offset as usize)?;
    let ne00 = read_le_i64(ptx_kernargs, a[3].offset as usize)?;
    let s01 = read_le_i64(ptx_kernargs, a[4].offset as usize)?;
    let s02 = read_le_i64(ptx_kernargs, a[5].offset as usize)?;
    let s03 = read_le_i64(ptx_kernargs, a[6].offset as usize)?;
    let ne0 = read_le_i64(ptx_kernargs, a[7].offset as usize)?;
    let ne1_i32 = read_le_i32(ptx_kernargs, a[8].offset as usize)?;
    let ne2_i32 = read_le_i32(ptx_kernargs, a[9].offset as usize)?;
    let (ne3_i32, n_expert_used) = if a.len() == 11 {
        let arg10 = read_le_i32(ptx_kernargs, a[10].offset as usize)?;
        if parsed.scatter {
            if arg10 <= 0 || ids_ptr == 0 {
                return None;
            }
            (1, arg10 as u32)
        } else if arg10 == 0 {
            (1, 0)
        } else {
            return None;
        }
    } else if parsed.scatter {
        // Legacy 10-arg builds lack `n_expert_used`.
        return None;
    } else {
        (1, 0)
    };
    if x_ptr == 0
        || vy_ptr == 0
        || x_ptr == vy_ptr
        || ids_ptr == vy_ptr
        || ne00 <= 0
        || s01 < 0
        || s02 < 0
        || s03 < 0
        || ne0 < 128
        || (ne0 & 127) != 0
        || ne1_i32 <= 0
        || ne2_i32 <= 0
        || ne3_i32 <= 0
    {
        return None;
    }
    let ne1 = ne1_i32 as u32;
    let ne2 = ne2_i32 as u32;
    let ne3 = ne3_i32 as u32;
    let expected_gy = u32::try_from((ne0 as u64).div_ceil(512)).ok()?;
    if parsed.scatter {
        // Scatter mode writes `blockIdx.x * n_expert_used + slot -> compact row` in `[0, ne1)`.
        if ne2 != 1 || ne3 != 1 || grid_dim[0] == 0 || grid_dim[1] != expected_gy || grid_dim[2] != 1
        {
            return None;
        }
    } else {
        // With non-null `ids_ptr`, restrict to single-batch (`ne2 == 1 && ne3 == 1`) where `ids[i1]`
        // uniquely maps each output column `i1` to its source row without batch-stride ambiguity.
        if ids_ptr != 0 && (ne2 != 1 || ne3 != 1) {
            return None;
        }
        let expected_gz = ne2.checked_mul(ne3)?;
        if grid_dim != [ne1, expected_gy, expected_gz] {
            return None;
        }
    }
    let mut ka = [0u8; GGML_QUANTIZE_MMQ_Q8_1_D4_KERNARG_BYTES as usize];
    ka[0..8].copy_from_slice(&x_ptr.to_le_bytes());
    ka[8..16].copy_from_slice(&ids_ptr.to_le_bytes());
    ka[16..24].copy_from_slice(&vy_ptr.to_le_bytes());
    ka[24..32].copy_from_slice(&ne00.to_le_bytes());
    ka[32..40].copy_from_slice(&s01.to_le_bytes());
    ka[40..48].copy_from_slice(&s02.to_le_bytes());
    ka[48..56].copy_from_slice(&s03.to_le_bytes());
    ka[56..64].copy_from_slice(&ne0.to_le_bytes());
    ka[64..68].copy_from_slice(&ne1.to_le_bytes());
    ka[68..72].copy_from_slice(&ne2.to_le_bytes());
    ka[72..76].copy_from_slice(&ne3.to_le_bytes());
    ka[76..80].copy_from_slice(&n_expert_used.to_le_bytes());
    Some(DecodedGgmlQuantizeMmqLaunch {
        x_ptr,
        ids_ptr,
        vy_ptr,
        ne00,
        s01,
        s02,
        s03,
        ne0,
        ne1,
        ne2,
        ne3,
        n_expert_used,
        grid_dim,
        block_dim,
        kernarg: ka,
    })
}

pub fn parse_ggml_dsv4_hc_pre_symbol(
    name: &str,
    meta: &KernelMetadata,
) -> Option<ParsedGgmlDsv4HcPreSymbol> {
    let info = parse_itanium_template(name)?;
    if info.base_name != "dsv4_hc_pre" {
        return None;
    }
    let a = &meta.args;
    let (gated, is_f32) = match info.template_args.len() {
        // `b13146`: `dsv4_hc_pre<gated, T>` (15 args).
        2 => {
            let gated = info.template_args[0].as_bool()?;
            let is_f32 = matches!(
                &info.template_args[1],
                crate::ggml_fingerprint::ItaniumTemplateArg::TypeName(t) if t == "f"
            );
            if a.len() != 15 || a[0..14].iter().any(|x| x.size != 8) || a[14].size != 4 {
                return None;
            }
            (gated, is_f32)
        }
        // `b13603+`: `dsv4_hc_pre<gated, affine, T>` (19 args; only `affine == false` supported).
        3 => {
            let gated = info.template_args[0].as_bool()?;
            let affine = info.template_args[1].as_bool()?;
            let is_f32 = matches!(
                &info.template_args[2],
                crate::ggml_fingerprint::ItaniumTemplateArg::TypeName(t) if t == "f"
            );
            if affine
                || a.len() != 19
                || a[0..14].iter().any(|x| x.size != 8)
                || a[14].size != 4
                || a[15..17].iter().any(|x| x.size != 8)
                || a[17..19].iter().any(|x| x.size != 4)
            {
                return None;
            }
            (gated, is_f32)
        }
        _ => return None,
    };
    if !gated || !is_f32 {
        return None;
    }
    Some(ParsedGgmlDsv4HcPreSymbol { gated })
}

/// Decodes an intercepted `dsv4_hc_pre<true, [false,] float>` launch into [`DecodedGgmlDsv4HcPreLaunch`].
pub fn decode_ggml_dsv4_hc_pre_launch(
    parsed: ParsedGgmlDsv4HcPreSymbol,
    meta: &KernelMetadata,
    ptx_kernargs: &[u8],
) -> Option<DecodedGgmlDsv4HcPreLaunch> {
    let a = &meta.args;
    let args_ok = (a.len() == 15 && a[0..14].iter().all(|x| x.size == 8) && a[14].size == 4)
        || (a.len() == 19
            && a[0..14].iter().all(|x| x.size == 8)
            && a[14].size == 4
            && a[15..17].iter().all(|x| x.size == 8)
            && a[17..19].iter().all(|x| x.size == 4));
    if !parsed.gated || !args_ok {
        return None;
    }
    let x_ptr = read_le_u64(ptx_kernargs, a[0].offset as usize)?;
    let weights_ptr = read_le_u64(ptx_kernargs, a[1].offset as usize)?;
    let dst_ptr = read_le_u64(ptx_kernargs, a[2].offset as usize)?;
    let n_embd = read_le_i64(ptx_kernargs, a[3].offset as usize)?;
    let hc = read_le_i64(ptx_kernargs, a[4].offset as usize)?;
    let n_tokens = read_le_i64(ptx_kernargs, a[5].offset as usize)?;
    let sx0 = read_le_i64(ptx_kernargs, a[6].offset as usize)?;
    let sx1 = read_le_i64(ptx_kernargs, a[7].offset as usize)?;
    let sx2 = read_le_i64(ptx_kernargs, a[8].offset as usize)?;
    let sw0 = read_le_i64(ptx_kernargs, a[9].offset as usize)?;
    let sw1 = read_le_i64(ptx_kernargs, a[10].offset as usize)?;
    let sw2 = read_le_i64(ptx_kernargs, a[11].offset as usize)?;
    let sd0 = read_le_i64(ptx_kernargs, a[12].offset as usize)?;
    let sd1 = read_le_i64(ptx_kernargs, a[13].offset as usize)?;
    let scale_bits = read_le_u32(ptx_kernargs, a[14].offset as usize)?;

    if x_ptr == 0
        || weights_ptr == 0
        || dst_ptr == 0
        || hc != 4
        || n_embd <= 0
        || (n_embd & 3) != 0
        || n_tokens < 1
        || n_tokens > i64::from(u16::MAX)
        || sx0 != 1
        || sw0 != 1
        || sd0 != 1
        || ((x_ptr | weights_ptr | dst_ptr) & 15) != 0
        || ((sx1 | sx2 | sw1 | sw2 | sd1) & 3) != 0
    {
        return None;
    }
    let n_vec4 = u32::try_from(n_embd / 4).ok()?;
    let n_tokens_u32 = u32::try_from(n_tokens).ok()?;
    let sx1_b = sx1.checked_mul(4)?;
    let sx2_b = sx2.checked_mul(4)?;
    let sw1_b = sw1.checked_mul(4)?;
    let sw2_b = sw2.checked_mul(4)?;
    let sd1_b = sd1.checked_mul(4)?;

    let mut ka = [0u8; GGML_DSV4_HC_PRE_W64_KERNARG_BYTES as usize];
    ka[0..8].copy_from_slice(&x_ptr.to_le_bytes());
    ka[8..16].copy_from_slice(&weights_ptr.to_le_bytes());
    ka[16..24].copy_from_slice(&dst_ptr.to_le_bytes());
    ka[24..32].copy_from_slice(&sx1_b.to_le_bytes());
    ka[32..40].copy_from_slice(&sx2_b.to_le_bytes());
    ka[40..48].copy_from_slice(&sw1_b.to_le_bytes());
    ka[48..56].copy_from_slice(&sw2_b.to_le_bytes());
    ka[56..64].copy_from_slice(&sd1_b.to_le_bytes());
    ka[64..68].copy_from_slice(&n_vec4.to_le_bytes());
    ka[68..72].copy_from_slice(&scale_bits.to_le_bytes());

    Some(DecodedGgmlDsv4HcPreLaunch {
        x_ptr,
        weights_ptr,
        dst_ptr,
        n_vec4,
        n_tokens: n_tokens_u32,
        sx1_b,
        sx2_b,
        sw1_b,
        sw2_b,
        sd1_b,
        grid_dim: [n_vec4.div_ceil(GGML_DSV4_HC_PRE_W64_THREADS), n_tokens_u32, 1],
        block_dim: [GGML_DSV4_HC_PRE_W64_THREADS, 1, 1],
        kernarg: ka,
    })
}

/// Matches upstream `llama-b13146` `dsv4_hc_post<has_comb=false, gated=true, T=float>` (`23` args, `176` B kernarg).
pub fn parse_ggml_dsv4_hc_post_symbol(
    name: &str,
    meta: &KernelMetadata,
) -> Option<ParsedGgmlDsv4HcPostSymbol> {
    let info = parse_itanium_template(name)?;
    if info.base_name != "dsv4_hc_post" || info.template_args.len() != 3 {
        return None;
    }
    let has_comb = info.template_args[0].as_bool()?;
    let gated = info.template_args[1].as_bool()?;
    let is_f32 = matches!(
        &info.template_args[2],
        crate::ggml_fingerprint::ItaniumTemplateArg::TypeName(t) if t == "f"
    );
    let a = &meta.args;
    if has_comb
        || !gated
        || !is_f32
        || a.len() != 23
        || a[0..21].iter().any(|x| x.size != 8)
        || a[21..23].iter().any(|x| x.size != 4)
    {
        return None;
    }
    Some(ParsedGgmlDsv4HcPostSymbol { has_comb, gated })
}

/// Decodes an intercepted `dsv4_hc_post<false, true, float>` launch into [`DecodedGgmlDsv4HcPostLaunch`].
pub fn decode_ggml_dsv4_hc_post_launch(
    parsed: ParsedGgmlDsv4HcPostSymbol,
    meta: &KernelMetadata,
    ptx_kernargs: &[u8],
) -> Option<DecodedGgmlDsv4HcPostLaunch> {
    if parsed.has_comb || !parsed.gated || meta.args.len() != 23 {
        return None;
    }
    let a = &meta.args;
    if a[0..21].iter().any(|x| x.size != 8) || a[21..23].iter().any(|x| x.size != 4) {
        return None;
    }
    let x_ptr = read_le_u64(ptx_kernargs, a[0].offset as usize)?;
    let residual_ptr = read_le_u64(ptx_kernargs, a[1].offset as usize)?;
    let post_ptr = read_le_u64(ptx_kernargs, a[2].offset as usize)?;
    // a[3] is comb (unused when has_comb == false).
    let dst_ptr = read_le_u64(ptx_kernargs, a[4].offset as usize)?;
    let n_embd = read_le_i64(ptx_kernargs, a[5].offset as usize)?;
    let hc = read_le_i64(ptx_kernargs, a[6].offset as usize)?;
    let n_tokens = read_le_i64(ptx_kernargs, a[7].offset as usize)?;
    let sx0 = read_le_i64(ptx_kernargs, a[8].offset as usize)?;
    let sx1 = read_le_i64(ptx_kernargs, a[9].offset as usize)?;
    let sr0 = read_le_i64(ptx_kernargs, a[10].offset as usize)?;
    let sr1 = read_le_i64(ptx_kernargs, a[11].offset as usize)?;
    let sr2 = read_le_i64(ptx_kernargs, a[12].offset as usize)?;
    let sp0 = read_le_i64(ptx_kernargs, a[13].offset as usize)?;
    let sp1 = read_le_i64(ptx_kernargs, a[14].offset as usize)?;
    // a[15..18] are sc0..sc2 (unused when has_comb == false).
    let sd0 = read_le_i64(ptx_kernargs, a[18].offset as usize)?;
    let sd1 = read_le_i64(ptx_kernargs, a[19].offset as usize)?;
    let sd2 = read_le_i64(ptx_kernargs, a[20].offset as usize)?;
    let gate_scale_in_bits = read_le_u32(ptx_kernargs, a[21].offset as usize)?;
    let gate_scale_out_bits = read_le_u32(ptx_kernargs, a[22].offset as usize)?;

    if x_ptr == 0
        || residual_ptr == 0
        || post_ptr == 0
        || dst_ptr == 0
        || hc != 4
        || n_embd <= 0
        || (n_embd & 3) != 0
        || n_tokens < 1
        || n_tokens > i64::from(u16::MAX)
        || sx0 != 1
        || sr0 != 1
        || sd0 != 1
        || ((x_ptr | residual_ptr | dst_ptr) & 15) != 0
        || (post_ptr & 3) != 0
        || ((sx1 | sr1 | sr2 | sd1 | sd2) & 3) != 0
    {
        return None;
    }
    let n_vec4 = u32::try_from(n_embd / 4).ok()?;
    let n_tokens_u32 = u32::try_from(n_tokens).ok()?;
    let sx1_b = sx1.checked_mul(4)?;
    let sr1_b = sr1.checked_mul(4)?;
    let sr2_b = sr2.checked_mul(4)?;
    let sp0_b = sp0.checked_mul(4)?;
    let sp1_b = sp1.checked_mul(4)?;
    let sd1_b = sd1.checked_mul(4)?;
    let sd2_b = sd2.checked_mul(4)?;

    let mut ka = [0u8; GGML_DSV4_HC_POST_W64_KERNARG_BYTES as usize];
    ka[0..8].copy_from_slice(&x_ptr.to_le_bytes());
    ka[8..16].copy_from_slice(&residual_ptr.to_le_bytes());
    ka[16..24].copy_from_slice(&post_ptr.to_le_bytes());
    ka[24..32].copy_from_slice(&dst_ptr.to_le_bytes());
    ka[32..40].copy_from_slice(&sx1_b.to_le_bytes());
    ka[40..48].copy_from_slice(&sr1_b.to_le_bytes());
    ka[48..56].copy_from_slice(&sr2_b.to_le_bytes());
    ka[56..64].copy_from_slice(&sp0_b.to_le_bytes());
    ka[64..72].copy_from_slice(&sp1_b.to_le_bytes());
    ka[72..80].copy_from_slice(&sd1_b.to_le_bytes());
    ka[80..88].copy_from_slice(&sd2_b.to_le_bytes());
    ka[88..92].copy_from_slice(&n_vec4.to_le_bytes());
    ka[92..96].copy_from_slice(&gate_scale_in_bits.to_le_bytes());
    ka[96..100].copy_from_slice(&gate_scale_out_bits.to_le_bytes());

    Some(DecodedGgmlDsv4HcPostLaunch {
        x_ptr,
        residual_ptr,
        post_ptr,
        dst_ptr,
        n_vec4,
        n_tokens: n_tokens_u32,
        sx1_b,
        sr1_b,
        sr2_b,
        sp0_b,
        sp1_b,
        sd1_b,
        sd2_b,
        grid_dim: [
            n_vec4.div_ceil(GGML_DSV4_HC_POST_W64_THREADS),
            n_tokens_u32,
            1,
        ],
        block_dim: [GGML_DSV4_HC_POST_W64_THREADS, 1, 1],
        kernarg: ka,
    })
}

pub(crate) fn quantize_mmq_q8_1_d4_kernel_metadata(target: IsaTarget) -> KernelMetadata {
    KernelMetadata {
        symbol: format!("{GGML_QUANTIZE_MMQ_Q8_1_D4_KERNEL_NAME}.kd"),
        name: GGML_QUANTIZE_MMQ_Q8_1_D4_KERNEL_NAME.to_owned(),
        kernarg_segment_size: GGML_QUANTIZE_MMQ_Q8_1_D4_KERNARG_BYTES,
        group_segment_fixed_size: 0,
        private_segment_fixed_size: 0,
        wavefront_size: if target.is_cdna() { 64 } else { 32 },
        max_flat_workgroup_size: GGML_QUANTIZE_MMQ_Q8_1_D4_THREADS,
        args: vec![
            ptr_arg("x_ptr", 0),
            ptr_arg("ids_ptr", 8),
            ptr_arg("vy_ptr", 16),
            val64_arg("ne00", 24),
            val64_arg("s01", 32),
            val64_arg("s02", 40),
            val64_arg("s03", 48),
            val64_arg("ne0", 56),
            val32_arg("ne1", 64),
            val32_arg("ne2", 68),
            val32_arg("ne3", 72),
            val32_arg("_pad", 76),
        ],
    }
}

pub(crate) fn quantize_mmq_q8_1_d4_fanout_kernel_metadata(target: IsaTarget) -> KernelMetadata {
    KernelMetadata {
        symbol: format!("{GGML_QUANTIZE_MMQ_Q8_1_D4_FANOUT_KERNEL_NAME}.kd"),
        name: GGML_QUANTIZE_MMQ_Q8_1_D4_FANOUT_KERNEL_NAME.to_owned(),
        kernarg_segment_size: GGML_QUANTIZE_MMQ_Q8_1_D4_FANOUT_KERNARG_BYTES,
        group_segment_fixed_size: 0,
        private_segment_fixed_size: 0,
        wavefront_size: if target.is_cdna() { 64 } else { 32 },
        max_flat_workgroup_size: GGML_QUANTIZE_MMQ_Q8_1_D4_FANOUT_THREADS,
        args: vec![
            ptr_arg("x_ptr", 0),
            ptr_arg("ids_ptr", 8),
            ptr_arg("vy_ptr", 16),
            val64_arg("ne00", 24),
            val64_arg("s01", 32),
            val64_arg("s02", 40),
            val64_arg("s03", 48),
            val64_arg("ne0", 56),
            val32_arg("ne1", 64),
            val32_arg("ne2", 68),
            val32_arg("ne3", 72),
            val32_arg("n_expert_used", 76),
        ],
    }
}

pub(crate) fn dsv4_hc_pre_w64_kernel_metadata(target: IsaTarget) -> KernelMetadata {
    KernelMetadata {
        symbol: format!("{GGML_DSV4_HC_PRE_W64_KERNEL_NAME}.kd"),
        name: GGML_DSV4_HC_PRE_W64_KERNEL_NAME.to_owned(),
        kernarg_segment_size: GGML_DSV4_HC_PRE_W64_KERNARG_BYTES,
        group_segment_fixed_size: 0,
        private_segment_fixed_size: 0,
        wavefront_size: target.native_wave_size(),
        max_flat_workgroup_size: GGML_DSV4_HC_PRE_W64_THREADS,
        args: vec![
            ptr_arg("x_ptr", 0),
            ptr_arg("weights_ptr", 8),
            ptr_arg("dst_ptr", 16),
            i64_arg("sx1_b", 24),
            i64_arg("sx2_b", 32),
            i64_arg("sw1_b", 40),
            i64_arg("sw2_b", 48),
            i64_arg("sd1_b", 56),
            val32_arg("n_vec4", 64),
            val32_arg("scale", 68),
        ],
    }
}

pub(crate) fn dsv4_hc_post_w64_kernel_metadata(target: IsaTarget) -> KernelMetadata {
    KernelMetadata {
        symbol: format!("{GGML_DSV4_HC_POST_W64_KERNEL_NAME}.kd"),
        name: GGML_DSV4_HC_POST_W64_KERNEL_NAME.to_owned(),
        kernarg_segment_size: GGML_DSV4_HC_POST_W64_KERNARG_BYTES,
        group_segment_fixed_size: 0,
        private_segment_fixed_size: 0,
        wavefront_size: target.native_wave_size(),
        max_flat_workgroup_size: GGML_DSV4_HC_POST_W64_THREADS,
        args: vec![
            ptr_arg("x_ptr", 0),
            ptr_arg("residual_ptr", 8),
            ptr_arg("post_ptr", 16),
            ptr_arg("dst_ptr", 24),
            i64_arg("sx1_b", 32),
            i64_arg("sr1_b", 40),
            i64_arg("sr2_b", 48),
            i64_arg("sp0_b", 56),
            i64_arg("sp1_b", 64),
            i64_arg("sd1_b", 72),
            i64_arg("sd2_b", 80),
            val32_arg("n_vec4", 88),
            val32_arg("gate_scale_in", 92),
            val32_arg("gate_scale_out", 96),
            val32_arg("_pad", 100),
        ],
    }
}

/// Validates `mm_ids_helper<8>` parameter sizes and returns the `dst` arg index:
/// `Some(12)` for the 17-arg `llama-b13146` ABI, `Some(13)` for the 18-arg `llama-b13603` ABI
/// (which inserts a `bool` argument at index `12` before `dst`).
fn mm_ids_helper_dst_arg_index(a: &[KernelArgMetadata]) -> Option<usize> {
    let dst_idx = match a.len() {
        17 => 12,
        18 => 13,
        _ => return None,
    };
    if a[0..4].iter().any(|x| x.size != 8)
        || a[4..7].iter().any(|x| x.size != 4)
        || a[7].size != 12
        || a[8..10].iter().any(|x| x.size != 4)
        || (a[10].size != 1 && a[10].size != 4)
        || a[11].size != 4
        || (dst_idx == 13 && a[12].size != 1 && a[12].size != 4)
        || a[dst_idx].size != 8
        || a[dst_idx + 1..dst_idx + 3].iter().any(|x| x.size != 4)
        || a[dst_idx + 3..dst_idx + 5].iter().any(|x| x.size != 8)
    {
        return None;
    }
    Some(dst_idx)
}

/// Matches upstream `mm_ids_helper<8>` (`llama-b13146`, 17 args) and
/// `mm_ids_helper<8, GGML_TYPE_F32>` (`llama-b13603`, 18 args with an extra `bool` before `dst`).
pub fn parse_ggml_mm_ids_helper_symbol(
    name: &str,
    meta: &KernelMetadata,
) -> Option<ParsedGgmlMmIdsHelperSymbol> {
    let info = parse_itanium_template(name)?;
    if info.base_name != "mm_ids_helper" {
        return None;
    }
    let dst_idx = mm_ids_helper_dst_arg_index(&meta.args)?;
    let n_expert_used = match info.template_args.as_slice() {
        [n_ex_arg] if dst_idx == 12 => i32::try_from(n_ex_arg.as_i64()?).ok()?,
        [n_ex_arg, type_arg] if dst_idx == 13 => {
            let is_f32_dst = matches!(
                type_arg,
                crate::ggml_fingerprint::ItaniumTemplateArg::EnumLiteral { enum_name, val: 0 }
                    if enum_name == "ggml_type"
            );
            if !is_f32_dst {
                return None;
            }
            i32::try_from(n_ex_arg.as_i64()?).ok()?
        }
        _ => return None,
    };
    if n_expert_used != 8 {
        return None;
    }
    Some(ParsedGgmlMmIdsHelperSymbol { n_expert_used })
}

/// Decodes an intercepted `mm_ids_helper<8>` launch into [`DecodedGgmlMmIdsHelperLaunch`].
///
/// Exact upstream parameter layout (`ggml/src/ggml-cuda/mmid.cu` at `ade310008`, 17 args):
/// `0: ids (ptr)`, `1: ids_src1 (ptr)`, `2: ids_dst (ptr)`, `3: tile_spec (ptr)`,
/// `4: n_tokens (i32)`, `5: n_expert_used_var (i32)`, `6: nchannels_y (i32)`,
/// `7: tile_width (uint3 {mp, L, d})`, `8: si1 (i32)`, `9: sis1 (i32)`,
/// `10: write_inverse (bool)`, `11: ne_store (i32)`, `12: dst (ptr)`,
/// `13: n_experts (i32)`, `14: nrows (i32)`, `15: stride_channel_dst (i64)`,
/// `16: stride_col_dst (i64)`.
///
/// `llama-b13603` (`mm_ids_helper<8, ggml_type0>`, 18 args) inserts an extra `bool` at arg `12`,
/// shifting `dst..stride_col_dst` to indices `13..18`. Non-zero values for that extra `bool` are
/// conservatively rejected until its upstream semantics are verified against `b13603` `mmid.cu`.
pub fn decode_ggml_mm_ids_helper_launch(
    parsed: ParsedGgmlMmIdsHelperSymbol,
    meta: &KernelMetadata,
    grid_dim: [u32; 3],
    block_dim: [u32; 3],
    ptx_kernargs: &[u8],
    native_threads: u32,
) -> Option<DecodedGgmlMmIdsHelperLaunch> {
    if parsed.n_expert_used != 8
        || (native_threads != 32 && native_threads != 64)
        || grid_dim[1] != 1
        || grid_dim[2] != 1
        || block_dim[1] != 1
        || block_dim[2] != 1
        || (block_dim[0] != 32 && block_dim[0] != 64)
    {
        return None;
    }
    let a = &meta.args;
    let dst_idx = mm_ids_helper_dst_arg_index(a)?;

    let ids_ptr = read_le_u64(ptx_kernargs, a[0].offset as usize)?;
    let ids_src1_ptr = read_le_u64(ptx_kernargs, a[1].offset as usize)?;
    let ids_dst_ptr = read_le_u64(ptx_kernargs, a[2].offset as usize)?;
    let tile_spec_ptr = read_le_u64(ptx_kernargs, a[3].offset as usize)?;
    let n_tokens = read_le_i32(ptx_kernargs, a[4].offset as usize)?;
    let n_expert_used_var = read_le_i32(ptx_kernargs, a[5].offset as usize)?;
    let nchannels_y = read_le_i32(ptx_kernargs, a[6].offset as usize)?;
    let tw_off = a[7].offset as usize;
    let tw_x = read_le_u32(ptx_kernargs, tw_off)?;
    let tw_y = read_le_u32(ptx_kernargs, tw_off + 4)?;
    let tw_z = read_le_u32(ptx_kernargs, tw_off + 8)?;
    let si1 = read_le_i32(ptx_kernargs, a[8].offset as usize)?;
    let sis1 = read_le_i32(ptx_kernargs, a[9].offset as usize)?;
    let write_inverse = if a[10].size == 1 {
        *ptx_kernargs.get(a[10].offset as usize)? != 0
    } else {
        read_le_u32(ptx_kernargs, a[10].offset as usize)? != 0
    };
    let _ne_store = read_le_i32(ptx_kernargs, a[11].offset as usize)?;
    if dst_idx == 13 {
        let extra_bool_nonzero = if a[12].size == 1 {
            *ptx_kernargs.get(a[12].offset as usize)? != 0
        } else {
            read_le_u32(ptx_kernargs, a[12].offset as usize)? != 0
        };
        if extra_bool_nonzero {
            return None;
        }
    }
    let dst_ptr = read_le_u64(ptx_kernargs, a[dst_idx].offset as usize)?;
    let n_experts = read_le_i32(ptx_kernargs, a[dst_idx + 1].offset as usize)?;
    let nrows = read_le_i32(ptx_kernargs, a[dst_idx + 2].offset as usize)?;
    let stride_channel_dst = read_le_i64(ptx_kernargs, a[dst_idx + 3].offset as usize)?;
    let stride_col_dst = read_le_i64(ptx_kernargs, a[dst_idx + 4].offset as usize)?;

    if ids_ptr == 0
        || ids_src1_ptr == 0
        || ids_dst_ptr == 0
        || tile_spec_ptr == 0
        || (ids_ptr & 15) != 0
        || (tile_spec_ptr & 15) != 0
        || ((ids_src1_ptr | ids_dst_ptr | dst_ptr) & 3) != 0
        || !(0..(1 << 22)).contains(&n_tokens)
        || n_expert_used_var != 8
        || si1 < 8
        || (si1 & 3) != 0
        || si1 > (1 << 20)
        || nchannels_y < 1
        || tw_z == 0
        || tw_z > i32::MAX as u32
        || tw_y >= 32
        || n_experts < 0
        || nrows < 0
    {
        return None;
    }
    let n_experts_u32 = u32::try_from(n_experts).ok()?;
    let expert_blocks = n_experts_u32.checked_add(1)?;
    if grid_dim[0] < expert_blocks {
        return None;
    }
    let nblocks_zero = grid_dim[0] - expert_blocks;
    if nblocks_zero > 0 && nrows > 0 && n_tokens > 0 && dst_ptr == 0 {
        return None;
    }
    let n_tokens_u32 = u32::try_from(n_tokens).ok()?;
    let nchannels_y_u32 = u32::try_from(nchannels_y).ok()?;
    let nrows_u32 = u32::try_from(nrows).ok()?;
    let winv_u32 = u32::from(write_inverse);

    let mut ka = [0u8; GGML_MM_IDS_HELPER_8_KERNARG_BYTES as usize];
    ka[0..8].copy_from_slice(&ids_ptr.to_le_bytes());
    ka[8..16].copy_from_slice(&ids_src1_ptr.to_le_bytes());
    ka[16..24].copy_from_slice(&ids_dst_ptr.to_le_bytes());
    ka[24..32].copy_from_slice(&tile_spec_ptr.to_le_bytes());
    ka[32..40].copy_from_slice(&dst_ptr.to_le_bytes());
    ka[40..48].copy_from_slice(&stride_channel_dst.to_le_bytes());
    ka[48..56].copy_from_slice(&stride_col_dst.to_le_bytes());
    ka[56..60].copy_from_slice(&n_tokens_u32.to_le_bytes());
    ka[60..64].copy_from_slice(&n_experts_u32.to_le_bytes());
    ka[64..68].copy_from_slice(&nchannels_y_u32.to_le_bytes());
    ka[68..72].copy_from_slice(&sis1.to_le_bytes());
    ka[72..76].copy_from_slice(&nrows_u32.to_le_bytes());
    ka[76..80].copy_from_slice(&tw_x.to_le_bytes());
    ka[80..84].copy_from_slice(&tw_y.to_le_bytes());
    ka[84..88].copy_from_slice(&tw_z.to_le_bytes());
    ka[88..92].copy_from_slice(&winv_u32.to_le_bytes());
    ka[92..96].copy_from_slice(&nblocks_zero.to_le_bytes());
    ka[96..100].copy_from_slice(&(si1 as u32).to_le_bytes());

    Some(DecodedGgmlMmIdsHelperLaunch {
        ids_ptr,
        ids_src1_ptr,
        ids_dst_ptr,
        tile_spec_ptr,
        dst_ptr,
        stride_channel_dst,
        stride_col_dst,
        n_tokens: n_tokens_u32,
        n_experts: n_experts_u32,
        nchannels_y: nchannels_y_u32,
        sis1,
        nrows: nrows_u32,
        tile_width: [tw_x, tw_y, tw_z],
        write_inverse,
        nblocks_zero,
        grid_dim: [grid_dim[0], 1, 1],
        block_dim: [native_threads, 1, 1],
        kernarg: ka,
    })
}

pub(crate) fn mm_ids_helper_8_kernel_metadata(target: IsaTarget) -> KernelMetadata {
    let wave = target.native_wave_size();
    KernelMetadata {
        symbol: format!("{GGML_MM_IDS_HELPER_8_KERNEL_NAME}.kd"),
        name: GGML_MM_IDS_HELPER_8_KERNEL_NAME.to_owned(),
        kernarg_segment_size: GGML_MM_IDS_HELPER_8_KERNARG_BYTES,
        group_segment_fixed_size: GGML_MM_IDS_HELPER_8_LDS_BYTES,
        private_segment_fixed_size: 0,
        wavefront_size: wave,
        max_flat_workgroup_size: wave,
        args: vec![
            ptr_arg("ids_ptr", 0),
            ptr_arg("ids_src1_ptr", 8),
            ptr_arg("ids_dst_ptr", 16),
            ptr_arg("tile_spec_ptr", 24),
            ptr_arg("dst_ptr", 32),
            i64_arg("stride_channel_dst", 40),
            i64_arg("stride_col_dst", 48),
            val32_arg("n_tokens", 56),
            val32_arg("n_experts", 60),
            val32_arg("nchannels_y", 64),
            val32_arg("sis1", 68),
            val32_arg("nrows", 72),
            val32_arg("tw_x", 76),
            val32_arg("tw_y", 80),
            val32_arg("tw_z", 84),
            val32_arg("write_inverse", 88),
            val32_arg("nblocks_zero", 92),
            val32_arg("si1", 96),
        ],
    }
}

pub(crate) fn unary_gated_mmq_d4_kernel_metadata(target: IsaTarget) -> KernelMetadata {
    KernelMetadata {
        symbol: format!("{GGML_UNARY_GATED_MMQ_D4_KERNEL_NAME}.kd"),
        name: GGML_UNARY_GATED_MMQ_D4_KERNEL_NAME.to_owned(),
        kernarg_segment_size: GGML_UNARY_GATED_MMQ_D4_KERNARG_BYTES,
        group_segment_fixed_size: 0,
        private_segment_fixed_size: 0,
        wavefront_size: target.native_wave_size(),
        max_flat_workgroup_size: GGML_UNARY_GATED_MMQ_D4_THREADS,
        args: vec![
            ptr_arg("x_ptr", 0),
            ptr_arg("g_ptr", 8),
            ptr_arg("dst_f32_ptr", 16),
            ptr_arg("vy_ptr", 24),
            val32_arg("n_cols", 32),
            val32_arg("nrows", 36),
            val32_arg("o0", 40),
            val32_arg("o1", 44),
            val32_arg("ne0", 48),
            val32_arg("s01", 52),
            val32_arg("_pad0", 56),
            val32_arg("_pad1", 60),
        ],
    }
}

pub(crate) fn rms_norm_f32_w64_kernel_metadata(target: IsaTarget) -> KernelMetadata {
    let wave = target.native_wave_size();
    KernelMetadata {
        symbol: format!("{GGML_RMS_NORM_F32_W64_KERNEL_NAME}.kd"),
        name: GGML_RMS_NORM_F32_W64_KERNEL_NAME.to_owned(),
        kernarg_segment_size: GGML_RMS_NORM_F32_W64_KERNARG_BYTES,
        group_segment_fixed_size: 0,
        private_segment_fixed_size: 0,
        wavefront_size: wave,
        max_flat_workgroup_size: wave,
        args: vec![
            ptr_arg("x_ptr", 0),
            ptr_arg("dst_ptr", 8),
            ptr_arg("mul_ptr", 16),
            ptr_arg("add_ptr", 24),
            val64_arg("stride_row_x", 32),
            val64_arg("stride_ch_x", 40),
            val64_arg("mul_stride_row", 48),
            val64_arg("mul_stride_ch", 56),
            val64_arg("add_stride_row", 64),
            val64_arg("add_stride_ch", 72),
            val32_arg("ncols", 80),
            val32_arg("nrows", 84),
            val32_arg("nchannels", 88),
            val32_arg("inv_ncols", 92),
            val32_arg("eps", 96),
            val32_arg("scale_out", 100),
            val32_arg("flags", 104),
            val32_arg("_pad", 108),
        ],
    }
}

pub(crate) fn append_hybrid_ops_metadata(target: IsaTarget, metas: &mut Vec<KernelMetadata>) {
    metas.push(bf16_gemv_w64_kernel_metadata(target));
    metas.push(topk_moe_w64_kernel_metadata(target));
    metas.push(gdn_f32_d128_kernel_metadata(target));
    metas.push(gdn_mma_d128_kernel_metadata(target));
    metas.push(concat_non_cont_u32_kernel_metadata(target));
    metas.push(concat_non_cont_u32_t0_kernel_metadata(target));
    metas.push(unary_gated_q8_1_kernel_metadata(target));
    metas.push(dequant_f16_kernel_metadata(
        target,
        GGML_DEQUANT_Q4_K_F16_KERNEL_NAME,
        GGML_DEQUANT_Q4_K_F16_THREADS,
    ));
    metas.push(dequant_f16_kernel_metadata(
        target,
        GGML_DEQUANT_Q5_K_F16_KERNEL_NAME,
        GGML_DEQUANT_Q5_K_F16_THREADS,
    ));
    metas.push(dequant_f16_kernel_metadata(
        target,
        GGML_DEQUANT_IQ4_XS_F16_KERNEL_NAME,
        GGML_DEQUANT_IQ4_XS_F16_THREADS,
    ));
    metas.push(cvt_v4_kernel_metadata(target, GGML_CVT_F32_TO_F16_V4_KERNEL_NAME));
    metas.push(cvt_v4_kernel_metadata(target, GGML_CVT_F16_TO_F32_V4_KERNEL_NAME));
    metas.push(quantize_mmq_q8_1_d4_kernel_metadata(target));
    metas.push(quantize_mmq_q8_1_d4_fanout_kernel_metadata(target));
    metas.push(dsv4_hc_pre_w64_kernel_metadata(target));
    metas.push(dsv4_hc_post_w64_kernel_metadata(target));
    metas.push(mm_ids_helper_8_kernel_metadata(target));
    metas.push(unary_gated_mmq_d4_kernel_metadata(target));
    metas.push(rms_norm_f32_w64_kernel_metadata(target));
    metas.push(unary_silu_q8_1_kernel_metadata(target));
    metas.push(quantize_q8_1_f32_kernel_metadata(target));
    metas.push(unary_silu_add_f32_kernel_metadata(target));
    metas.push(unary_gated_sigmoid_q8_1_kernel_metadata(target));
    metas.push(dsv4_hc_pre_q8_1_w64_kernel_metadata(target));
    metas.push(moe_combine_hc_post_w64_kernel_metadata(target));
    metas.push(ssm_conv_state_nt1_w64_kernel_metadata(target));
    metas.push(topk_qsa_w64_kernel_metadata(target));
}

pub(crate) fn dsv4_hc_pre_q8_1_w64_kernel_metadata(target: IsaTarget) -> KernelMetadata {
    KernelMetadata {
        symbol: format!("{GGML_DSV4_HC_PRE_Q8_1_W64_KERNEL_NAME}.kd"),
        name: GGML_DSV4_HC_PRE_Q8_1_W64_KERNEL_NAME.to_owned(),
        kernarg_segment_size: GGML_DSV4_HC_PRE_Q8_1_W64_KERNARG_BYTES,
        group_segment_fixed_size: 0,
        private_segment_fixed_size: 0,
        wavefront_size: target.native_wave_size(),
        max_flat_workgroup_size: GGML_DSV4_HC_PRE_Q8_1_W64_THREADS,
        args: vec![
            ptr_arg("x_ptr", 0),
            ptr_arg("weights_ptr", 8),
            ptr_arg("dst_f32_ptr", 16),
            ptr_arg("vy_ptr", 24),
            i64_arg("sx1_b", 32),
            i64_arg("sx2_b", 40),
            i64_arg("sw1_b", 48),
            i64_arg("sw2_b", 56),
            i64_arg("sd1_b", 64),
            val32_arg("n_vec4", 72),
            val32_arg("n_blks_row", 76),
            val32_arg("scale", 80),
            val32_arg("flags", 84),
            val32_arg("_pad", 88),
        ],
    }
}

pub(crate) fn moe_combine_hc_post_w64_kernel_metadata(target: IsaTarget) -> KernelMetadata {
    KernelMetadata {
        symbol: format!("{GGML_MOE_COMBINE_HC_POST_W64_KERNEL_NAME}.kd"),
        name: GGML_MOE_COMBINE_HC_POST_W64_KERNEL_NAME.to_owned(),
        kernarg_segment_size: GGML_MOE_COMBINE_HC_POST_W64_KERNARG_BYTES,
        group_segment_fixed_size: 0,
        private_segment_fixed_size: 0,
        wavefront_size: target.native_wave_size(),
        max_flat_workgroup_size: GGML_MOE_COMBINE_HC_POST_W64_THREADS,
        args: vec![
            ptr_arg("experts_ptr", 0),
            ptr_arg("expert_scale_ptr", 8),
            ptr_arg("weights_ptr", 16),
            ptr_arg("shexp_ptr", 24),
            ptr_arg("shared_gate_ptr", 32),
            ptr_arg("comb_dst_ptr", 40),
            ptr_arg("residual_ptr", 48),
            ptr_arg("post_ptr", 56),
            ptr_arg("hc_dst_ptr", 64),
            i64_arg("sr1_b", 72),
            i64_arg("sr2_b", 80),
            i64_arg("sp0_b", 88),
            i64_arg("sp1_b", 96),
            i64_arg("sd1_b", 104),
            i64_arg("sd2_b", 112),
            val32_arg("n_vec4", 120),
            val32_arg("n_expert_used", 124),
            val32_arg("gate_scale_in", 128),
            val32_arg("gate_scale_out", 132),
            val32_arg("flags", 136),
        ],
    }
}

pub(crate) fn ssm_conv_state_nt1_w64_kernel_metadata(target: IsaTarget) -> KernelMetadata {
    KernelMetadata {
        symbol: format!("{GGML_SSM_CONV_STATE_NT1_W64_KERNEL_NAME}.kd"),
        name: GGML_SSM_CONV_STATE_NT1_W64_KERNEL_NAME.to_owned(),
        kernarg_segment_size: GGML_SSM_CONV_STATE_NT1_W64_KERNARG_BYTES,
        group_segment_fixed_size: 0,
        private_segment_fixed_size: 0,
        wavefront_size: target.native_wave_size(),
        max_flat_workgroup_size: GGML_SSM_CONV_STATE_NT1_W64_THREADS,
        args: vec![
            ptr_arg("state_ptr", 0),
            ptr_arg("x_ptr", 8),
            ptr_arg("store_ptr", 16),
            ptr_arg("w_ptr", 24),
            ptr_arg("dst_ptr", 32),
            i64_arg("state_ss", 40),
            i64_arg("x_ss", 48),
            i64_arg("store_ss", 56),
            i64_arg("dst_nb2_elems", 64),
            val32_arg("src1_nb1_b", 72),
            val32_arg("nr", 76),
        ],
    }
}

pub(crate) fn topk_qsa_w64_kernel_metadata(target: IsaTarget) -> KernelMetadata {
    let lds_bytes = if target.is_cdna() {
        GGML_TOPK_QSA_W64_LDS_BYTES
    } else {
        // Wave32 adds 2 x [2 x i32] = 16 B for cross-wave reduction scratch.
        GGML_TOPK_QSA_W64_LDS_BYTES + 16
    };
    KernelMetadata {
        symbol: format!("{GGML_TOPK_QSA_W64_KERNEL_NAME}.kd"),
        name: GGML_TOPK_QSA_W64_KERNEL_NAME.to_owned(),
        kernarg_segment_size: GGML_TOPK_QSA_W64_KERNARG_BYTES,
        group_segment_fixed_size: lds_bytes,
        private_segment_fixed_size: 0,
        wavefront_size: target.native_wave_size(),
        max_flat_workgroup_size: GGML_TOPK_QSA_W64_THREADS,
        args: vec![
            ptr_arg("src_ptr", 0),
            ptr_arg("dst_ptr", 8),
            val32_arg("n_pool", 16),
            val32_arg("k", 20),
        ],
    }
}

/// Appends Track-3 v36 kernel metadata (`HYBRID_OPS_V36_EXTRA_KERNEL_COUNT = 4` entries).
#[allow(dead_code)] // Wired in the v36 integration PR once Track 2 merges.
pub(crate) fn append_hybrid_ops_v36_metadata(target: IsaTarget, metas: &mut Vec<KernelMetadata>) {
    metas.push(dsv4_hc_pre_q8_1_w64_kernel_metadata(target));
    metas.push(moe_combine_hc_post_w64_kernel_metadata(target));
    metas.push(ssm_conv_state_nt1_w64_kernel_metadata(target));
    metas.push(topk_qsa_w64_kernel_metadata(target));
}

#[allow(clippy::too_many_arguments)]
pub fn pack_ggml_dsv4_hc_pre_q8_1_w64_kernargs(
    x_ptr: u64,
    weights_ptr: u64,
    dst_f32_ptr: u64,
    vy_ptr: u64,
    sx1_b: i64,
    sx2_b: i64,
    sw1_b: i64,
    sw2_b: i64,
    sd1_b: i64,
    n_vec4: u32,
    n_blks_row: u32,
    scale: f32,
    flags: u32,
) -> [u8; GGML_DSV4_HC_PRE_Q8_1_W64_KERNARG_BYTES as usize] {
    let mut ka = [0u8; GGML_DSV4_HC_PRE_Q8_1_W64_KERNARG_BYTES as usize];
    ka[0..8].copy_from_slice(&x_ptr.to_le_bytes());
    ka[8..16].copy_from_slice(&weights_ptr.to_le_bytes());
    ka[16..24].copy_from_slice(&dst_f32_ptr.to_le_bytes());
    ka[24..32].copy_from_slice(&vy_ptr.to_le_bytes());
    ka[32..40].copy_from_slice(&sx1_b.to_le_bytes());
    ka[40..48].copy_from_slice(&sx2_b.to_le_bytes());
    ka[48..56].copy_from_slice(&sw1_b.to_le_bytes());
    ka[56..64].copy_from_slice(&sw2_b.to_le_bytes());
    ka[64..72].copy_from_slice(&sd1_b.to_le_bytes());
    ka[72..76].copy_from_slice(&n_vec4.to_le_bytes());
    ka[76..80].copy_from_slice(&n_blks_row.to_le_bytes());
    ka[80..84].copy_from_slice(&scale.to_le_bytes());
    ka[84..88].copy_from_slice(&flags.to_le_bytes());
    ka
}

#[allow(clippy::too_many_arguments)]
pub fn pack_ggml_moe_combine_hc_post_w64_kernargs(
    experts_ptr: u64,
    expert_scale_ptr: u64,
    weights_ptr: u64,
    shexp_ptr: u64,
    shared_gate_ptr: u64,
    comb_dst_ptr: u64,
    residual_ptr: u64,
    post_ptr: u64,
    hc_dst_ptr: u64,
    sr1_b: i64,
    sr2_b: i64,
    sp0_b: i64,
    sp1_b: i64,
    sd1_b: i64,
    sd2_b: i64,
    n_vec4: u32,
    n_expert_used: u32,
    gate_scale_in: f32,
    gate_scale_out: f32,
    flags: u32,
) -> [u8; GGML_MOE_COMBINE_HC_POST_W64_KERNARG_BYTES as usize] {
    let mut ka = [0u8; GGML_MOE_COMBINE_HC_POST_W64_KERNARG_BYTES as usize];
    ka[0..8].copy_from_slice(&experts_ptr.to_le_bytes());
    ka[8..16].copy_from_slice(&expert_scale_ptr.to_le_bytes());
    ka[16..24].copy_from_slice(&weights_ptr.to_le_bytes());
    ka[24..32].copy_from_slice(&shexp_ptr.to_le_bytes());
    ka[32..40].copy_from_slice(&shared_gate_ptr.to_le_bytes());
    ka[40..48].copy_from_slice(&comb_dst_ptr.to_le_bytes());
    ka[48..56].copy_from_slice(&residual_ptr.to_le_bytes());
    ka[56..64].copy_from_slice(&post_ptr.to_le_bytes());
    ka[64..72].copy_from_slice(&hc_dst_ptr.to_le_bytes());
    ka[72..80].copy_from_slice(&sr1_b.to_le_bytes());
    ka[80..88].copy_from_slice(&sr2_b.to_le_bytes());
    ka[88..96].copy_from_slice(&sp0_b.to_le_bytes());
    ka[96..104].copy_from_slice(&sp1_b.to_le_bytes());
    ka[104..112].copy_from_slice(&sd1_b.to_le_bytes());
    ka[112..120].copy_from_slice(&sd2_b.to_le_bytes());
    ka[120..124].copy_from_slice(&n_vec4.to_le_bytes());
    ka[124..128].copy_from_slice(&n_expert_used.to_le_bytes());
    ka[128..132].copy_from_slice(&gate_scale_in.to_le_bytes());
    ka[132..136].copy_from_slice(&gate_scale_out.to_le_bytes());
    ka[136..140].copy_from_slice(&flags.to_le_bytes());
    ka
}

#[allow(clippy::too_many_arguments)]
pub fn pack_ggml_ssm_conv_state_nt1_w64_kernargs(
    state_ptr: u64,
    x_ptr: u64,
    store_ptr: u64,
    w_ptr: u64,
    dst_ptr: u64,
    state_ss: i64,
    x_ss: i64,
    store_ss: i64,
    dst_nb2_elems: i64,
    src1_nb1_b: i32,
    nr: u32,
) -> [u8; GGML_SSM_CONV_STATE_NT1_W64_KERNARG_BYTES as usize] {
    let mut ka = [0u8; GGML_SSM_CONV_STATE_NT1_W64_KERNARG_BYTES as usize];
    ka[0..8].copy_from_slice(&state_ptr.to_le_bytes());
    ka[8..16].copy_from_slice(&x_ptr.to_le_bytes());
    ka[16..24].copy_from_slice(&store_ptr.to_le_bytes());
    ka[24..32].copy_from_slice(&w_ptr.to_le_bytes());
    ka[32..40].copy_from_slice(&dst_ptr.to_le_bytes());
    ka[40..48].copy_from_slice(&state_ss.to_le_bytes());
    ka[48..56].copy_from_slice(&x_ss.to_le_bytes());
    ka[56..64].copy_from_slice(&store_ss.to_le_bytes());
    ka[64..72].copy_from_slice(&dst_nb2_elems.to_le_bytes());
    ka[72..76].copy_from_slice(&src1_nb1_b.to_le_bytes());
    ka[76..80].copy_from_slice(&nr.to_le_bytes());
    ka
}

pub fn pack_ggml_topk_qsa_w64_kernargs(
    src_ptr: u64,
    dst_ptr: u64,
    n_pool: u32,
    k: u32,
) -> [u8; GGML_TOPK_QSA_W64_KERNARG_BYTES as usize] {
    let mut ka = [0u8; GGML_TOPK_QSA_W64_KERNARG_BYTES as usize];
    ka[0..8].copy_from_slice(&src_ptr.to_le_bytes());
    ka[8..16].copy_from_slice(&dst_ptr.to_le_bytes());
    ka[16..20].copy_from_slice(&n_pool.to_le_bytes());
    ka[20..24].copy_from_slice(&k.to_le_bytes());
    ka
}

/// Matches upstream `moe_weighted_reduction` in both `b13146` (`_Z26moe_weighted_reduction_f32...`,
/// 5 args: `experts, weights, dst, n_embd, n_expert_used`) and `b13603+`
/// (`moe_weighted_reduction<float>`, 6 args: `experts, expert_scale, weights, dst, n_embd, n_expert_used`).
pub fn parse_ggml_moe_weighted_reduction_symbol(
    name: &str,
    meta: &KernelMetadata,
) -> Option<ParsedGgmlMoeWeightedReductionSymbol> {
    let a = &meta.args;
    if name.starts_with("_Z26moe_weighted_reduction_f32") {
        if a.len() == 5 && a[0..4].iter().all(|x| x.size == 8) && a[4].size == 4 {
            return Some(ParsedGgmlMoeWeightedReductionSymbol {
                has_expert_scale_arg: false,
            });
        }
        return None;
    }
    let info = parse_itanium_template(name)?;
    if info.base_name != "moe_weighted_reduction" || info.template_args.len() != 1 {
        return None;
    }
    let is_f32 = matches!(
        &info.template_args[0],
        crate::ggml_fingerprint::ItaniumTemplateArg::TypeName(t) if t == "f"
    );
    if !is_f32 || a.len() != 6 || a[0..5].iter().any(|x| x.size != 8) || a[5].size != 4 {
        return None;
    }
    Some(ParsedGgmlMoeWeightedReductionSymbol {
        has_expert_scale_arg: true,
    })
}

/// Decodes an intercepted `moe_weighted_reduction` launch into [`DecodedGgmlMoeWeightedReductionLaunch`].
pub fn decode_ggml_moe_weighted_reduction_launch(
    parsed: ParsedGgmlMoeWeightedReductionSymbol,
    meta: &KernelMetadata,
    grid_dim: [u32; 3],
    ptx_kernargs: &[u8],
) -> Option<DecodedGgmlMoeWeightedReductionLaunch> {
    let a = &meta.args;
    let (experts_ptr, expert_scale_ptr, weights_ptr, dst_ptr, n_embd_i64, n_expert_used_i32) =
        if parsed.has_expert_scale_arg {
            if a.len() != 6 || a[0..5].iter().any(|x| x.size != 8) || a[5].size != 4 {
                return None;
            }
            (
                read_le_u64(ptx_kernargs, a[0].offset as usize)?,
                read_le_u64(ptx_kernargs, a[1].offset as usize)?,
                read_le_u64(ptx_kernargs, a[2].offset as usize)?,
                read_le_u64(ptx_kernargs, a[3].offset as usize)?,
                read_le_i64(ptx_kernargs, a[4].offset as usize)?,
                read_le_i32(ptx_kernargs, a[5].offset as usize)?,
            )
        } else {
            if a.len() != 5 || a[0..4].iter().any(|x| x.size != 8) || a[4].size != 4 {
                return None;
            }
            (
                read_le_u64(ptx_kernargs, a[0].offset as usize)?,
                0u64,
                read_le_u64(ptx_kernargs, a[1].offset as usize)?,
                read_le_u64(ptx_kernargs, a[2].offset as usize)?,
                read_le_i64(ptx_kernargs, a[3].offset as usize)?,
                read_le_i32(ptx_kernargs, a[4].offset as usize)?,
            )
        };
    let n_tokens = grid_dim[0];
    if experts_ptr == 0
        || weights_ptr == 0
        || dst_ptr == 0
        || n_tokens == 0
        || n_tokens > u32::from(u16::MAX)
        || grid_dim[2] != 1
        || n_embd_i64 <= 0
        || (n_embd_i64 & 3) != 0
        || n_expert_used_i32 <= 0
        || ((experts_ptr | dst_ptr) & 15) != 0
        || (weights_ptr & 3) != 0
        || (expert_scale_ptr != 0 && (expert_scale_ptr & 3) != 0)
    {
        return None;
    }
    let n_embd = u64::try_from(n_embd_i64).ok()?;
    let n_vec4 = u32::try_from(n_embd / 4).ok()?;
    let n_expert_used = u32::try_from(n_expert_used_i32).ok()?;
    let mut flags = GGML_MOE_COMBINE_FLAG_WRITE_COMB_DST;
    if expert_scale_ptr != 0 {
        flags |= GGML_MOE_COMBINE_FLAG_HAS_EXPERT_SCALE;
    }
    let kernarg = pack_ggml_moe_combine_hc_post_w64_kernargs(
        experts_ptr,
        expert_scale_ptr,
        weights_ptr,
        0,
        0,
        dst_ptr,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        n_vec4,
        n_expert_used,
        0.0,
        0.0,
        flags,
    );
    Some(DecodedGgmlMoeWeightedReductionLaunch {
        experts_ptr,
        expert_scale_ptr,
        weights_ptr,
        dst_ptr,
        n_embd,
        n_vec4,
        n_tokens,
        n_expert_used,
        grid_dim: [
            n_vec4.div_ceil(GGML_MOE_COMBINE_HC_POST_W64_THREADS),
            n_tokens,
            1,
        ],
        block_dim: [GGML_MOE_COMBINE_HC_POST_W64_THREADS, 1, 1],
        kernarg,
    })
}

/// Matches upstream `ssm_conv_state<float, split_d_inner, 4>` (`ssm-conv.cu:134-135`)
/// and `ssm_conv_state_f32<split_d_inner, 4>` (`b13603+`, `ggml_cuda_ssm_conv_state<float>`
/// = 14 fields / 112 B passed by value at arg 0).
pub fn parse_ggml_ssm_conv_state_symbol(
    name: &str,
    meta: &KernelMetadata,
) -> Option<ParsedGgmlSsmConvStateSymbol> {
    let info = parse_itanium_template(name)?;
    let (split_d_inner, d_conv) = if info.base_name == "ssm_conv_state"
        && info.template_args.len() == 3
    {
        let is_f32 = matches!(
            &info.template_args[0],
            crate::ggml_fingerprint::ItaniumTemplateArg::TypeName(t) if t == "f"
        );
        if !is_f32 {
            return None;
        }
        (
            u32::try_from(info.template_args[1].as_i64()?).ok()?,
            u32::try_from(info.template_args[2].as_i64()?).ok()?,
        )
    } else if info.base_name == "ssm_conv_state_f32" && info.template_args.len() == 2 {
        (
            u32::try_from(info.template_args[0].as_i64()?).ok()?,
            u32::try_from(info.template_args[1].as_i64()?).ok()?,
        )
    } else {
        return None;
    };
    if split_d_inner == 0 || d_conv != 4 {
        return None;
    }
    let a = &meta.args;
    if a.len() != 7
        || a[0].size < 112
        || a[1].size != 8
        || a[2].size != 4
        || a[3].size != 8
        || a[4].size != 4
        || a[5].size != 4
        || a[6].size != 8
    {
        return None;
    }
    Some(ParsedGgmlSsmConvStateSymbol {
        split_d_inner,
        d_conv,
    })
}

/// Decoded 4-kernel CUB `DeviceTopK::MaxPairs` chain (`n_pool <= 1024`, `select::max` /
/// descending float keys with `counting_iterator<int>(0)` indices) eligible for replacement by
/// single-WG `amda_ggml_topk_qsa_w64`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodedCubDeviceTopKChain {
    pub src_ptr: u64,
    pub dst_ptr: u64,
    pub counter_ptr: u64,
    pub hist_ptr: u64,
    pub n_pool: u32,
    pub k: u32,
    pub kernarg: [u8; GGML_TOPK_QSA_W64_KERNARG_BYTES as usize],
}

fn is_cub_topk_f32_max_counting_common(name: &str) -> bool {
    name.starts_with("_ZN3cub")
        && name.contains("4topk")
        && name.contains("policy_selector_from_typesIfE")
        && name.contains("EPKf")
        && name.contains("discard_iterator")
        && name.contains("counting_iteratorIilLi0ELi0ELi0EE")
        && name.contains("EPijjf")
        && name.contains("6selectE1E")
        && name.contains("identity_decomposer_t")
}

/// Matches CUB `DeviceTopKHistogramKernel<f32, discard_iterator, counting_iterator<int>(0), int*, max>`.
pub fn is_cub_topk_histogram_symbol(name: &str, meta: &KernelMetadata) -> bool {
    const SIZES: [u32; 12] = [8, 8, 4, 8, 8, 8, 4, 4, 4, 12, 4, 1];
    name.contains("25DeviceTopKHistogramKernel")
        && is_cub_topk_f32_max_counting_common(name)
        && meta.args.len() == SIZES.len()
        && meta.args.iter().zip(SIZES).all(|(a, s)| a.size == s)
}

/// Matches CUB `DeviceTopKKernel<f32, discard_iterator, counting_iterator<int>(0), int*, max>`.
pub fn is_cub_topk_kernel_symbol(name: &str, meta: &KernelMetadata) -> bool {
    const SIZES: [u32; 17] = [8, 8, 4, 8, 8, 8, 8, 8, 8, 8, 4, 4, 4, 12, 16, 4, 1];
    name.contains("16DeviceTopKKernel")
        && is_cub_topk_f32_max_counting_common(name)
        && meta.args.len() == SIZES.len()
        && meta.args.iter().zip(SIZES).all(|(a, s)| a.size == s)
}

/// Matches CUB `DeviceTopKLastFilterKernel<f32, discard_iterator, counting_iterator<int>(0), int*, max>`.
pub fn is_cub_topk_last_filter_symbol(name: &str, meta: &KernelMetadata) -> bool {
    const SIZES: [u32; 12] = [8, 8, 4, 8, 8, 8, 8, 4, 4, 4, 16, 4];
    name.contains("26DeviceTopKLastFilterKernel")
        && is_cub_topk_f32_max_counting_common(name)
        && meta.args.len() == SIZES.len()
        && meta.args.iter().zip(SIZES).all(|(a, s)| a.size == s)
}

/// Validates and decodes a consecutive 4-kernel CUB `DeviceTopK` chain:
/// `Histogram -> TopK -> TopK -> LastFilter` (`grid=[1,1,1]`, `block=[512,1,1]`, `n_pool <= 1024`).
#[allow(clippy::too_many_arguments)]
pub fn decode_cub_topk_chain_launch(
    k0_meta: &KernelMetadata,
    k0_grid: [u32; 3],
    k0_block: [u32; 3],
    k0_ka: &[u8],
    k1_meta: &KernelMetadata,
    k1_grid: [u32; 3],
    k1_block: [u32; 3],
    k1_ka: &[u8],
    k2_meta: &KernelMetadata,
    k2_grid: [u32; 3],
    k2_block: [u32; 3],
    k2_ka: &[u8],
    k3_meta: &KernelMetadata,
    k3_grid: [u32; 3],
    k3_block: [u32; 3],
    k3_ka: &[u8],
) -> Option<DecodedCubDeviceTopKChain> {
    if k0_grid != [1, 1, 1]
        || k1_grid != [1, 1, 1]
        || k2_grid != [1, 1, 1]
        || k3_grid != [1, 1, 1]
        || k0_block != [512, 1, 1]
        || k1_block != [512, 1, 1]
        || k2_block != [512, 1, 1]
        || k3_block != [512, 1, 1]
        || !is_cub_topk_histogram_symbol(&k0_meta.name, k0_meta)
        || !is_cub_topk_kernel_symbol(&k1_meta.name, k1_meta)
        || !is_cub_topk_kernel_symbol(&k2_meta.name, k2_meta)
        || !is_cub_topk_last_filter_symbol(&k3_meta.name, k3_meta)
    {
        return None;
    }

    let a0 = &k0_meta.args;
    let a1 = &k1_meta.args;
    let a2 = &k2_meta.args;
    let a3 = &k3_meta.args;

    let src_ptr = read_le_u64(k0_ka, a0[0].offset as usize)?;
    let k0_dst = read_le_u64(k0_ka, a0[3].offset as usize)?;
    let counter_ptr = read_le_u64(k0_ka, a0[4].offset as usize)?;
    let hist_ptr = read_le_u64(k0_ka, a0[5].offset as usize)?;
    let n_pool = read_le_u32(k0_ka, a0[6].offset as usize)?;
    let k = read_le_u32(k0_ka, a0[7].offset as usize)?;

    let k1_src = read_le_u64(k1_ka, a1[0].offset as usize)?;
    let k1_base = read_le_u32(k1_ka, a1[2].offset as usize)?;
    let k1_dst = read_le_u64(k1_ka, a1[3].offset as usize)?;
    let k1_counter = read_le_u64(k1_ka, a1[8].offset as usize)?;
    let k1_n_pool = read_le_u32(k1_ka, a1[10].offset as usize)?;

    let k2_src = read_le_u64(k2_ka, a2[0].offset as usize)?;
    let k2_base = read_le_u32(k2_ka, a2[2].offset as usize)?;
    let k2_dst = read_le_u64(k2_ka, a2[3].offset as usize)?;
    let k2_counter = read_le_u64(k2_ka, a2[8].offset as usize)?;
    let k2_n_pool = read_le_u32(k2_ka, a2[10].offset as usize)?;

    let k3_src = read_le_u64(k3_ka, a3[0].offset as usize)?;
    let k3_base = read_le_u32(k3_ka, a3[2].offset as usize)?;
    let dst_ptr = read_le_u64(k3_ka, a3[3].offset as usize)?;
    let k3_counter = read_le_u64(k3_ka, a3[6].offset as usize)?;
    let k3_n_pool = read_le_u32(k3_ka, a3[7].offset as usize)?;
    let k3_k = read_le_u32(k3_ka, a3[8].offset as usize)?;

    if src_ptr == 0
        || dst_ptr == 0
        || counter_ptr == 0
        || n_pool == 0
        || n_pool > 1024
        || k == 0
        || k > n_pool
        || ((src_ptr | dst_ptr) & 3) != 0
        || k1_src != src_ptr
        || k2_src != src_ptr
        || k3_src != src_ptr
        || k1_base != 0
        || k2_base != 0
        || k3_base != 0
        || k1_dst != dst_ptr
        || k2_dst != dst_ptr
        || (k0_dst != 0 && k0_dst != dst_ptr)
        || k1_counter != counter_ptr
        || k2_counter != counter_ptr
        || k3_counter != counter_ptr
        || k1_n_pool != n_pool
        || k2_n_pool != n_pool
        || k3_n_pool != n_pool
        || k3_k != k
    {
        return None;
    }

    let src_end = src_ptr.checked_add(u64::from(n_pool).checked_mul(4)?)?;
    let dst_end = dst_ptr.checked_add(u64::from(k).checked_mul(4)?)?;
    if src_ptr < dst_end && dst_ptr < src_end {
        return None;
    }

    let kernarg = pack_ggml_topk_qsa_w64_kernargs(src_ptr, dst_ptr, n_pool, k);
    Some(DecodedCubDeviceTopKChain {
        src_ptr,
        dst_ptr,
        counter_ptr,
        hist_ptr,
        n_pool,
        k,
        kernarg,
    })
}

/// Decodes an intercepted `ssm_conv_state<float, split_d_inner, 4>` launch for the
/// `n_t == 1, cols == null, n_dst == 3, state_sc == 3, state_sj == 1, store_sc == 3, store_sj == 1`
/// fast path into [`DecodedGgmlSsmConvStateLaunch`].
pub fn decode_ggml_ssm_conv_state_launch(
    parsed: ParsedGgmlSsmConvStateSymbol,
    meta: &KernelMetadata,
    grid_dim: [u32; 3],
    block_dim: [u32; 3],
    ptx_kernargs: &[u8],
) -> Option<DecodedGgmlSsmConvStateLaunch> {
    let a = &meta.args;
    if parsed.d_conv != 4
        || parsed.split_d_inner == 0
        || a.len() != 7
        || a[0].size < 112
        || a[1].size != 8
        || a[2].size != 4
        || a[3].size != 8
        || a[4].size != 4
        || a[5].size != 4
        || a[6].size != 8
    {
        return None;
    }
    let base = a[0].offset as usize;
    let state_ptr = read_le_u64(ptx_kernargs, base)?;
    let state_sc = read_le_i64(ptx_kernargs, base + 8)?;
    let state_sj = read_le_i64(ptx_kernargs, base + 16)?;
    let state_ss = read_le_i64(ptx_kernargs, base + 24)?;
    let cols_ptr = read_le_u64(ptx_kernargs, base + 32)?;
    let _cols_ss = read_le_i64(ptx_kernargs, base + 40)?;
    let x_ptr = read_le_u64(ptx_kernargs, base + 48)?;
    let _x_st = read_le_i64(ptx_kernargs, base + 56)?;
    let x_ss = read_le_i64(ptx_kernargs, base + 64)?;
    let store_ptr = read_le_u64(ptx_kernargs, base + 72)?;
    let store_sc = read_le_i64(ptx_kernargs, base + 80)?;
    let store_sj = read_le_i64(ptx_kernargs, base + 88)?;
    let store_ss = read_le_i64(ptx_kernargs, base + 96)?;
    let n_dst = read_le_i64(ptx_kernargs, base + 104)?;

    let w_ptr = read_le_u64(ptx_kernargs, a[1].offset as usize)?;
    let src1_nb1_b = read_le_i32(ptx_kernargs, a[2].offset as usize)?;
    let dst_ptr = read_le_u64(ptx_kernargs, a[3].offset as usize)?;
    let _dst_nb1_b = read_le_i32(ptx_kernargs, a[4].offset as usize)?;
    let dst_nb2_b = read_le_i32(ptx_kernargs, a[5].offset as usize)?;
    let n_t = read_le_i64(ptx_kernargs, a[6].offset as usize)?;

    if n_t != 1
        || cols_ptr != 0
        || n_dst != 3
        || state_sc != 3
        || state_sj != 1
        || store_sc != 3
        || store_sj != 1
        || state_ptr == 0
        || x_ptr == 0
        || store_ptr == 0
        || w_ptr == 0
        || dst_ptr == 0
        || src1_nb1_b <= 0
        || (src1_nb1_b & 3) != 0
        || (dst_nb2_b & 3) != 0
        || ((state_ptr | x_ptr | store_ptr | w_ptr | dst_ptr) & 3) != 0
    {
        return None;
    }
    let n_s = grid_dim[0];
    if n_s == 0
        || n_s > u32::from(u16::MAX)
        || grid_dim[1] == 0
        || grid_dim[2] != 1
        || block_dim[0] != parsed.split_d_inner
    {
        return None;
    }
    let nr = grid_dim[1].checked_mul(block_dim[0])?;
    let dst_nb2_elems = i64::from(dst_nb2_b / 4);
    let kernarg = pack_ggml_ssm_conv_state_nt1_w64_kernargs(
        state_ptr,
        x_ptr,
        store_ptr,
        w_ptr,
        dst_ptr,
        state_ss,
        x_ss,
        store_ss,
        dst_nb2_elems,
        src1_nb1_b,
        nr,
    );
    Some(DecodedGgmlSsmConvStateLaunch {
        state_ptr,
        x_ptr,
        store_ptr,
        w_ptr,
        dst_ptr,
        state_ss,
        x_ss,
        store_ss,
        dst_nb2_elems,
        src1_nb1_b,
        nr,
        n_s,
        grid_dim: [
            nr.div_ceil(GGML_SSM_CONV_STATE_NT1_W64_THREADS),
            n_s,
            1,
        ],
        block_dim: [GGML_SSM_CONV_STATE_NT1_W64_THREADS, 1, 1],
        kernarg,
    })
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
         ptr addrspace(1) noalias readonly %x_ptr, \
         ptr addrspace(1) noalias readonly %y_ptr, \
         ptr addrspace(1) noalias readonly %x_bias_ptr, \
         ptr addrspace(1) noalias writeonly %dst_ptr, \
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
         \x20 %tid_p64 = add i32 %tid, 64\n\
         \x20 %in_v8 = icmp ult i32 %tid_p64, %nvec4\n\
         \x20 %enter_v8 = and i1 %row_ok, %in_v8\n\
         \x20 br i1 %enter_v8, label %v8_loop, label %v4_rem_chk\n\n\
         v8_loop:\n\
         \x20 %i8 = phi i32 [ %tid, %entry ], [ %i8_next, %v8_loop ]\n\
         \x20 %acc0 = phi float [ 0.0, %entry ], [ %a0_3, %v8_loop ]\n\
         \x20 %acc1 = phi float [ 0.0, %entry ], [ %a1_3, %v8_loop ]\n\
         \x20 %i8_lo64 = zext i32 %i8 to i64\n\
         \x20 %i8_hi = add i32 %i8, 64\n\
         \x20 %i8_hi64 = zext i32 %i8_hi to i64\n\
         \x20 %xp0 = getelementptr inbounds <4 x i16>, ptr addrspace(1) %x_row_p, i64 %i8_lo64\n\
         \x20 %yp0 = getelementptr inbounds <4 x float>, ptr addrspace(1) %y_row_p, i64 %i8_lo64\n\
         \x20 %xp1 = getelementptr inbounds <4 x i16>, ptr addrspace(1) %x_row_p, i64 %i8_hi64\n\
         \x20 %yp1 = getelementptr inbounds <4 x float>, ptr addrspace(1) %y_row_p, i64 %i8_hi64\n\
         \x20 %x16_0 = load <4 x i16>, ptr addrspace(1) %xp0, align 2\n\
         \x20 %yf_0 = load <4 x float>, ptr addrspace(1) %yp0, align 4\n\
         \x20 %x16_1 = load <4 x i16>, ptr addrspace(1) %xp1, align 2\n\
         \x20 %yf_1 = load <4 x float>, ptr addrspace(1) %yp1, align 4\n\
         \x20 %x32_0 = zext <4 x i16> %x16_0 to <4 x i32>\n\
         \x20 %xsh_0 = shl <4 x i32> %x32_0, <i32 16, i32 16, i32 16, i32 16>\n\
         \x20 %xf_0 = bitcast <4 x i32> %xsh_0 to <4 x float>\n\
         \x20 %x32_1 = zext <4 x i16> %x16_1 to <4 x i32>\n\
         \x20 %xsh_1 = shl <4 x i32> %x32_1, <i32 16, i32 16, i32 16, i32 16>\n\
         \x20 %xf_1 = bitcast <4 x i32> %xsh_1 to <4 x float>\n\
         \x20 %x0_0 = extractelement <4 x float> %xf_0, i32 0\n\
         \x20 %x0_1 = extractelement <4 x float> %xf_0, i32 1\n\
         \x20 %x0_2 = extractelement <4 x float> %xf_0, i32 2\n\
         \x20 %x0_3 = extractelement <4 x float> %xf_0, i32 3\n\
         \x20 %y0_0 = extractelement <4 x float> %yf_0, i32 0\n\
         \x20 %y0_1 = extractelement <4 x float> %yf_0, i32 1\n\
         \x20 %y0_2 = extractelement <4 x float> %yf_0, i32 2\n\
         \x20 %y0_3 = extractelement <4 x float> %yf_0, i32 3\n\
         \x20 %a0_0 = call float @llvm.fma.f32(float %x0_0, float %y0_0, float %acc0)\n\
         \x20 %a0_1 = call float @llvm.fma.f32(float %x0_1, float %y0_1, float %a0_0)\n\
         \x20 %a0_2 = call float @llvm.fma.f32(float %x0_2, float %y0_2, float %a0_1)\n\
         \x20 %a0_3 = call float @llvm.fma.f32(float %x0_3, float %y0_3, float %a0_2)\n\
         \x20 %x1_0 = extractelement <4 x float> %xf_1, i32 0\n\
         \x20 %x1_1 = extractelement <4 x float> %xf_1, i32 1\n\
         \x20 %x1_2 = extractelement <4 x float> %xf_1, i32 2\n\
         \x20 %x1_3 = extractelement <4 x float> %xf_1, i32 3\n\
         \x20 %y1_0 = extractelement <4 x float> %yf_1, i32 0\n\
         \x20 %y1_1 = extractelement <4 x float> %yf_1, i32 1\n\
         \x20 %y1_2 = extractelement <4 x float> %yf_1, i32 2\n\
         \x20 %y1_3 = extractelement <4 x float> %yf_1, i32 3\n\
         \x20 %a1_0 = call float @llvm.fma.f32(float %x1_0, float %y1_0, float %acc1)\n\
         \x20 %a1_1 = call float @llvm.fma.f32(float %x1_1, float %y1_1, float %a1_0)\n\
         \x20 %a1_2 = call float @llvm.fma.f32(float %x1_2, float %y1_2, float %a1_1)\n\
         \x20 %a1_3 = call float @llvm.fma.f32(float %x1_3, float %y1_3, float %a1_2)\n\
         \x20 %i8_next = add i32 %i8, 128\n\
         \x20 %i8_next_hi = add i32 %i8_next, 64\n\
         \x20 %more8 = icmp ult i32 %i8_next_hi, %nvec4\n\
         \x20 br i1 %more8, label %v8_loop, label %v4_rem_chk\n\n\
         v4_rem_chk:\n\
         \x20 %rem_i4 = phi i32 [ %tid, %entry ], [ %i8_next, %v8_loop ]\n\
         \x20 %v8_s0 = phi float [ 0.0, %entry ], [ %a0_3, %v8_loop ]\n\
         \x20 %v8_s1 = phi float [ 0.0, %entry ], [ %a1_3, %v8_loop ]\n\
         \x20 %v8_sum = fadd float %v8_s0, %v8_s1\n\
         \x20 %rem_in = icmp ult i32 %rem_i4, %nvec4\n\
         \x20 %enter_rem = and i1 %row_ok, %rem_in\n\
         \x20 br i1 %enter_rem, label %v4_rem_body, label %after_v4\n\n\
         v4_rem_body:\n\
         \x20 %r_i4_64 = zext i32 %rem_i4 to i64\n\
         \x20 %rxp4 = getelementptr inbounds <4 x i16>, ptr addrspace(1) %x_row_p, i64 %r_i4_64\n\
         \x20 %ryp4 = getelementptr inbounds <4 x float>, ptr addrspace(1) %y_row_p, i64 %r_i4_64\n\
         \x20 %rx16 = load <4 x i16>, ptr addrspace(1) %rxp4, align 2\n\
         \x20 %ryf = load <4 x float>, ptr addrspace(1) %ryp4, align 4\n\
         \x20 %rx32 = zext <4 x i16> %rx16 to <4 x i32>\n\
         \x20 %rxsh = shl <4 x i32> %rx32, <i32 16, i32 16, i32 16, i32 16>\n\
         \x20 %rxf = bitcast <4 x i32> %rxsh to <4 x float>\n\
         \x20 %rx0 = extractelement <4 x float> %rxf, i32 0\n\
         \x20 %rx1 = extractelement <4 x float> %rxf, i32 1\n\
         \x20 %rx2 = extractelement <4 x float> %rxf, i32 2\n\
         \x20 %rx3 = extractelement <4 x float> %rxf, i32 3\n\
         \x20 %ry0 = extractelement <4 x float> %ryf, i32 0\n\
         \x20 %ry1 = extractelement <4 x float> %ryf, i32 1\n\
         \x20 %ry2 = extractelement <4 x float> %ryf, i32 2\n\
         \x20 %ry3 = extractelement <4 x float> %ryf, i32 3\n\
         \x20 %rs0 = call float @llvm.fma.f32(float %rx0, float %ry0, float %v8_sum)\n\
         \x20 %rs1 = call float @llvm.fma.f32(float %rx1, float %ry1, float %rs0)\n\
         \x20 %rs2 = call float @llvm.fma.f32(float %rx2, float %ry2, float %rs1)\n\
         \x20 %rs3 = call float @llvm.fma.f32(float %rx3, float %ry3, float %rs2)\n\
         \x20 br label %after_v4\n\n\
         after_v4:\n\
         \x20 %sum_v4 = phi float [ %v8_sum, %v4_rem_chk ], [ %rs3, %v4_rem_body ]\n\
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

fn emit_f32_to_bf16_pair_vec4(out: &mut String, pfx: &str, vec_var: &str) -> (String, String) {
    let _ = write!(
        out,
        "  %{pfx}_b = bitcast <4 x float> {vec_var} to <4 x i32>\n\
         \x20 %{pfx}_ls = lshr <4 x i32> %{pfx}_b, <i32 16, i32 16, i32 16, i32 16>\n\
         \x20 %{pfx}_l1 = and <4 x i32> %{pfx}_ls, <i32 1, i32 1, i32 1, i32 1>\n\
         \x20 %{pfx}_bi = add <4 x i32> %{pfx}_l1, <i32 32767, i32 32767, i32 32767, i32 32767>\n\
         \x20 %{pfx}_rn = add <4 x i32> %{pfx}_b, %{pfx}_bi\n\
         \x20 %{pfx}_h3 = lshr <4 x i32> %{pfx}_rn, <i32 16, i32 16, i32 16, i32 16>\n\
         \x20 %{pfx}_hi = trunc <4 x i32> %{pfx}_h3 to <4 x i16>\n\
         \x20 %{pfx}_hfs = shl <4 x i32> %{pfx}_h3, <i32 16, i32 16, i32 16, i32 16>\n\
         \x20 %{pfx}_hf = bitcast <4 x i32> %{pfx}_hfs to <4 x float>\n\
         \x20 %{pfx}_rm = fsub <4 x float> {vec_var}, %{pfx}_hf\n\
         \x20 %{pfx}_rb = bitcast <4 x float> %{pfx}_rm to <4 x i32>\n\
         \x20 %{pfx}_rls = lshr <4 x i32> %{pfx}_rb, <i32 16, i32 16, i32 16, i32 16>\n\
         \x20 %{pfx}_rl1 = and <4 x i32> %{pfx}_rls, <i32 1, i32 1, i32 1, i32 1>\n\
         \x20 %{pfx}_rbi = add <4 x i32> %{pfx}_rl1, <i32 32767, i32 32767, i32 32767, i32 32767>\n\
         \x20 %{pfx}_rrn = add <4 x i32> %{pfx}_rb, %{pfx}_rbi\n\
         \x20 %{pfx}_l3 = lshr <4 x i32> %{pfx}_rrn, <i32 16, i32 16, i32 16, i32 16>\n\
         \x20 %{pfx}_lo = trunc <4 x i32> %{pfx}_l3 to <4 x i16>\n"
    );
    (format!("%{pfx}_hi"), format!("%{pfx}_lo"))
}

fn emit_f32_to_bf16_pair_scalar(out: &mut String, pfx: &str, val_var: &str) -> (String, String) {
    let _ = write!(
        out,
        "  %{pfx}_b = bitcast float {val_var} to i32\n\
         \x20 %{pfx}_ls = lshr i32 %{pfx}_b, 16\n\
         \x20 %{pfx}_l1 = and i32 %{pfx}_ls, 1\n\
         \x20 %{pfx}_bi = add i32 %{pfx}_l1, 32767\n\
         \x20 %{pfx}_rn = add i32 %{pfx}_b, %{pfx}_bi\n\
         \x20 %{pfx}_h3 = lshr i32 %{pfx}_rn, 16\n\
         \x20 %{pfx}_hi = trunc i32 %{pfx}_h3 to i16\n\
         \x20 %{pfx}_hfs = shl i32 %{pfx}_h3, 16\n\
         \x20 %{pfx}_hf = bitcast i32 %{pfx}_hfs to float\n\
         \x20 %{pfx}_rm = fsub float {val_var}, %{pfx}_hf\n\
         \x20 %{pfx}_rb = bitcast float %{pfx}_rm to i32\n\
         \x20 %{pfx}_rls = lshr i32 %{pfx}_rb, 16\n\
         \x20 %{pfx}_rl1 = and i32 %{pfx}_rls, 1\n\
         \x20 %{pfx}_rbi = add i32 %{pfx}_rl1, 32767\n\
         \x20 %{pfx}_rrn = add i32 %{pfx}_rb, %{pfx}_rbi\n\
         \x20 %{pfx}_l3 = lshr i32 %{pfx}_rrn, 16\n\
         \x20 %{pfx}_lo = trunc i32 %{pfx}_l3 to i16\n"
    );
    (format!("%{pfx}_hi"), format!("%{pfx}_lo"))
}

#[allow(clippy::too_many_arguments)]
fn emit_mfma_bf16_pair(
    out: &mut String,
    pfx: &str,
    ah: &str,
    al: &str,
    bh: &str,
    bl: &str,
    acc: &str,
) -> String {
    let _ = write!(
        out,
        "  %{pfx}_1 = call <4 x float> @llvm.amdgcn.mfma.f32.16x16x16bf16.1k(<4 x i16> {al}, <4 x i16> {bh}, <4 x float> {acc}, i32 0, i32 0, i32 0)\n\
         \x20 %{pfx}_2 = call <4 x float> @llvm.amdgcn.mfma.f32.16x16x16bf16.1k(<4 x i16> {ah}, <4 x i16> {bl}, <4 x float> %{pfx}_1, i32 0, i32 0, i32 0)\n\
         \x20 %{pfx}_3 = call <4 x float> @llvm.amdgcn.mfma.f32.16x16x16bf16.1k(<4 x i16> {ah}, <4 x i16> {bh}, <4 x float> %{pfx}_2, i32 0, i32 0, i32 0)\n"
    );
    format!("%{pfx}_3")
}

fn emit_gdn_wg_barrier(out: &mut String) {
    out.push_str(
        "  fence syncscope(\"workgroup\") release\n\
         \x20 call void @llvm.amdgcn.s.barrier()\n\
         \x20 fence syncscope(\"workgroup\") acquire\n",
    );
}

fn emit_gdn_mma_load_f4_guarded(
    out: &mut String,
    pfx: &str,
    base_ptr: &str,
    elem_off: &str,
    in_bounds: &str,
    aligned16: &str,
    cont_lbl: &str,
) -> String {
    let _ = write!(
        out,
        "  br i1 {in_bounds}, label %{pfx}_inb, label %{pfx}_done\n\n\
         {pfx}_inb:\n\
         \x20 %ptr_{pfx} = getelementptr inbounds float, ptr addrspace(1) {base_ptr}, i64 {elem_off}\n\
         \x20 br i1 {aligned16}, label %{pfx}_vec, label %{pfx}_sca\n\n\
         {pfx}_vec:\n\
         \x20 %vv_{pfx} = load <4 x float>, ptr addrspace(1) %ptr_{pfx}, align 16\n\
         \x20 br label %{pfx}_done\n\n\
         {pfx}_sca:\n\
         \x20 %s0_{pfx} = load float, ptr addrspace(1) %ptr_{pfx}, align 4\n\
         \x20 %p1_{pfx} = getelementptr inbounds float, ptr addrspace(1) %ptr_{pfx}, i64 1\n\
         \x20 %s1_{pfx} = load float, ptr addrspace(1) %p1_{pfx}, align 4\n\
         \x20 %p2_{pfx} = getelementptr inbounds float, ptr addrspace(1) %ptr_{pfx}, i64 2\n\
         \x20 %s2_{pfx} = load float, ptr addrspace(1) %p2_{pfx}, align 4\n\
         \x20 %p3_{pfx} = getelementptr inbounds float, ptr addrspace(1) %ptr_{pfx}, i64 3\n\
         \x20 %s3_{pfx} = load float, ptr addrspace(1) %p3_{pfx}, align 4\n\
         \x20 %sv0_{pfx} = insertelement <4 x float> undef, float %s0_{pfx}, i32 0\n\
         \x20 %sv1_{pfx} = insertelement <4 x float> %sv0_{pfx}, float %s1_{pfx}, i32 1\n\
         \x20 %sv2_{pfx} = insertelement <4 x float> %sv1_{pfx}, float %s2_{pfx}, i32 2\n\
         \x20 %sv3_{pfx} = insertelement <4 x float> %sv2_{pfx}, float %s3_{pfx}, i32 3\n\
         \x20 br label %{pfx}_done\n\n\
         {pfx}_done:\n\
         \x20 %res_{pfx} = phi <4 x float> [ zeroinitializer, %{cont_lbl} ], [ %vv_{pfx}, %{pfx}_vec ], [ %sv3_{pfx}, %{pfx}_sca ]\n"
    );
    format!("%res_{pfx}")
}

fn emit_gdn_mma_d128_cdna(out: &mut String, attr_idx: u32) {
    const LOG2E_F64: &str = "0x3FF7154760000000";
    let kname = GGML_GDN_MMA_D128_KERNEL_NAME;
    // Total static LDS = 16384 + 64 + 64 + 1024 + 4*640 + 4*512 + 1024 + 1024 = 24192 B.
    // `part` (16384 B) is reused as `kt` ([2][4][2][16][20] i16 = 10240 B) between Barrier #2 and #5.
    // `v_tmp` ([256 x float] = 1024 B) replaces unused `w_hi`/`w_lo` and transposes `V` (Step 2, Wave 2)
    // and `O` (Step 4, Wave 1) with XOR-swizzled columns (`col ^ g4`) for coalesced <4 x float> global I/O.
    let _ = writeln!(
        out,
        "@{kname}.part = internal addrspace(3) global [4096 x float] undef, align 16\n\
         @{kname}.prefix = internal addrspace(3) global [16 x float] undef, align 16\n\
         @{kname}.beta = internal addrspace(3) global [16 x float] undef, align 16\n\
         @{kname}.lower = internal addrspace(3) global [256 x float] undef, align 16\n\
         @{kname}.p_hi = internal addrspace(3) global [320 x i16] undef, align 16\n\
         @{kname}.p_lo = internal addrspace(3) global [320 x i16] undef, align 16\n\
         @{kname}.inv_hi = internal addrspace(3) global [320 x i16] undef, align 16\n\
         @{kname}.inv_lo = internal addrspace(3) global [320 x i16] undef, align 16\n\
         @{kname}.delta_hi = internal addrspace(3) global [256 x i16] undef, align 16\n\
         @{kname}.delta_lo = internal addrspace(3) global [256 x i16] undef, align 16\n\
         @{kname}.wd_hi = internal addrspace(3) global [256 x i16] undef, align 16\n\
         @{kname}.wd_lo = internal addrspace(3) global [256 x i16] undef, align 16\n\
         @{kname}.base_out = internal addrspace(3) global [256 x float] undef, align 16\n\
         @{kname}.v_tmp = internal addrspace(3) global [256 x float] undef, align 16\n\n\
         define amdgpu_kernel void @{kname}(\
         ptr addrspace(1) noalias readonly %q_ptr, ptr addrspace(1) noalias readonly %k_ptr, \
         ptr addrspace(1) noalias readonly %v_ptr, ptr addrspace(1) noalias readonly %g_ptr, \
         ptr addrspace(1) noalias readonly %beta_ptr, ptr addrspace(1) readonly %curr_state_ptr, \
         ptr addrspace(1) noalias writeonly %dst_ptr, ptr addrspace(1) writeonly %state_ptr, \
         i64 %H, i64 %H_k, i64 %n_tokens, i64 %n_seqs, i64 %rq3, \
         i64 %sq1, i64 %sq2, i64 %sq3, i64 %sv1, i64 %sv2, i64 %sv3, \
         i64 %sb1, i64 %sb2, i64 %sb3, float %scale) #{attr_idx} {{"
    );
    out.push_str(
        "entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %wg_x = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %wg_y = call i32 @llvm.amdgcn.workgroup.id.y()\n\
         \x20 %wg_z = call i32 @llvm.amdgcn.workgroup.id.z()\n\
         \x20 %wave = lshr i32 %tid, 6\n\
         \x20 %lane = and i32 %tid, 63\n\
         \x20 %g = lshr i32 %lane, 4\n\
         \x20 %l = and i32 %lane, 15\n\
         \x20 %g4 = shl i32 %g, 2\n\
         \x20 %g4_64 = zext i32 %g4 to i64\n\
         \x20 %l64 = zext i32 %l to i64\n\
         \x20 %lane4 = shl i32 %lane, 2\n\
         \x20 %wave256 = shl i32 %wave, 8\n\
         \x20 %w_lane4 = add i32 %wave256, %lane4\n\
         \x20 %is_w0 = icmp eq i32 %wave, 0\n\
         \x20 %is_w1 = icmp eq i32 %wave, 1\n\
         \x20 %lane_lt16 = icmp ult i32 %lane, 16\n\
         \x20 %tl_64 = zext i32 %lane to i64\n\
         \x20 %slice = zext i32 %wg_x to i64\n\
         \x20 %h_idx = zext i32 %wg_y to i64\n\
         \x20 %seq = zext i32 %wg_z to i64\n\
         \x20 %v0 = shl i64 %slice, 4\n\
         \x20 %d_base32 = shl i32 %wave, 5\n\
         \x20 %d_base = zext i32 %d_base32 to i64\n\
         \x20 %d_row0 = add i64 %d_base, %g4_64\n\
         \x20 %d_row1 = add i64 %d_row0, 16\n\
         \x20 %iq1 = urem i64 %h_idx, %H_k\n\
         \x20 %iq3 = udiv i64 %seq, %rq3\n\
         \x20 %sh0 = mul i64 %seq, %H\n\
         \x20 %sh1 = add i64 %sh0, %h_idx\n\
         \x20 %soff = shl i64 %sh1, 14\n\
         \x20 %qoff0 = mul i64 %iq3, %sq3\n\
         \x20 %qoff1 = mul i64 %iq1, %sq1\n\
         \x20 %qoff = add i64 %qoff0, %qoff1\n\
         \x20 %voff0 = mul i64 %seq, %sv3\n\
         \x20 %voff1 = mul i64 %h_idx, %sv1\n\
         \x20 %voff2 = add i64 %voff0, %voff1\n\
         \x20 %voff = add i64 %voff2, %v0\n\
         \x20 %goff0 = mul i64 %seq, %sb3\n\
         \x20 %goff1 = mul i64 %h_idx, %sb1\n\
         \x20 %goff = add i64 %goff0, %goff1\n\
         \x20 %out_stride_t = shl i64 %H, 7\n\
         \x20 %out_b0 = mul i64 %seq, %n_tokens\n\
         \x20 %out_b1 = mul i64 %out_b0, %H\n\
         \x20 %out_b2 = add i64 %out_b1, %h_idx\n\
         \x20 %out_b3 = shl i64 %out_b2, 7\n\
         \x20 %out_base = add i64 %out_b3, %v0\n\
         \x20 %vl = add i64 %v0, %l64\n\
         \x20 %vl_d = shl i64 %vl, 7\n\
         \x20 %st_base = add i64 %soff, %vl_d\n\
         \x20 %st_off0 = add i64 %st_base, %d_row0\n\
         \x20 %st_off1 = add i64 %st_base, %d_row1\n\
         \x20 %scale_i0 = insertelement <4 x float> undef, float %scale, i32 0\n\
         \x20 %scale_v4 = shufflevector <4 x float> %scale_i0, <4 x float> undef, <4 x i32> zeroinitializer\n\
         \x20 %qi_addr = ptrtoint ptr addrspace(1) %q_ptr to i64\n\
         \x20 %ki_addr = ptrtoint ptr addrspace(1) %k_ptr to i64\n\
         \x20 %qk_or0 = or i64 %qi_addr, %ki_addr\n\
         \x20 %qk_ptr_al = and i64 %qk_or0, 15\n\
         \x20 %sq_or0 = or i64 %sq1, %sq2\n\
         \x20 %sq_or1 = or i64 %sq_or0, %sq3\n\
         \x20 %sq_al = and i64 %sq_or1, 3\n\
         \x20 %qk_ok0 = icmp eq i64 %qk_ptr_al, 0\n\
         \x20 %qk_ok1 = icmp eq i64 %sq_al, 0\n\
         \x20 %qk_aligned16 = and i1 %qk_ok0, %qk_ok1\n\
         \x20 %vi_addr = ptrtoint ptr addrspace(1) %v_ptr to i64\n\
         \x20 %vi_ptr_al = and i64 %vi_addr, 15\n\
         \x20 %sv_or0 = or i64 %sv1, %sv2\n\
         \x20 %sv_or1 = or i64 %sv_or0, %sv3\n\
         \x20 %sv_al = and i64 %sv_or1, 3\n\
         \x20 %v_ok0 = icmp eq i64 %vi_ptr_al, 0\n\
         \x20 %v_ok1 = icmp eq i64 %sv_al, 0\n\
         \x20 %v_aligned16 = and i1 %v_ok0, %v_ok1\n\
         \x20 %oi_addr = ptrtoint ptr addrspace(1) %dst_ptr to i64\n\
         \x20 %oi_ptr_al = and i64 %oi_addr, 15\n\
         \x20 %o_aligned16 = icmp eq i64 %oi_ptr_al, 0\n\
         \x20 %si_addr = ptrtoint ptr addrspace(1) %curr_state_ptr to i64\n\
         \x20 %so_addr = ptrtoint ptr addrspace(1) %state_ptr to i64\n\
         \x20 %st_or = or i64 %si_addr, %so_addr\n\
         \x20 %st_mask = and i64 %st_or, 15\n\
         \x20 %st_aligned16 = icmp eq i64 %st_mask, 0\n\
         \x20 %si_p0 = getelementptr inbounds float, ptr addrspace(1) %curr_state_ptr, i64 %st_off0\n\
         \x20 %si_p1 = getelementptr inbounds float, ptr addrspace(1) %curr_state_ptr, i64 %st_off1\n\
         \x20 br i1 %st_aligned16, label %ld_st_vec, label %ld_st_sca\n\n\
         ld_st_vec:\n\
         \x20 %siv0 = load <4 x float>, ptr addrspace(1) %si_p0, align 16\n\
         \x20 %siv1 = load <4 x float>, ptr addrspace(1) %si_p1, align 16\n\
         \x20 br label %chunk_loop_pre\n\n\
         ld_st_sca:\n\
         \x20 %sis0 = load <4 x float>, ptr addrspace(1) %si_p0, align 4\n\
         \x20 %sis1 = load <4 x float>, ptr addrspace(1) %si_p1, align 4\n\
         \x20 br label %chunk_loop_pre\n\n\
         chunk_loop_pre:\n\
         \x20 %s_init_0 = phi <4 x float> [ %siv0, %ld_st_vec ], [ %sis0, %ld_st_sca ]\n\
         \x20 %s_init_1 = phi <4 x float> [ %siv1, %ld_st_vec ], [ %sis1, %ld_st_sca ]\n\
         \x20 %w_kt_base = mul i32 %wave, 640\n\
         \x20 %d_kt0 = mul i32 %g4, 20\n\
         \x20 %kt_w_off0 = add i32 %w_kt_base, %d_kt0\n\
         \x20 %kt_w_off1 = add i32 %kt_w_off0, 320\n\
         \x20 %l_20 = mul i32 %l, 20\n\
         \x20 %mat_r_off = add i32 %l_20, %g4\n\
         \x20 %kt_r_off0 = add i32 %w_kt_base, %mat_r_off\n\
         \x20 %kt_r_off1 = add i32 %kt_r_off0, 320\n\
         \x20 %w4 = shl i32 %wave, 2\n\
         \x20 %inv_row = add i32 %w4, %g\n\
         \x20 %inv_row_20 = mul i32 %inv_row, 20\n\
         \x20 %inv_rc = add i32 %inv_row_20, %l\n\
         \x20 %inv_row_16 = shl i32 %inv_row, 4\n\
         \x20 %low_rc = add i32 %inv_row_16, %l\n\
         \x20 %g16 = shl i32 %g, 4\n\
         \x20 %is_diag = icmp eq i32 %l, %inv_row\n\
         \x20 %is_sub = icmp slt i32 %l, %inv_row\n\
         \x20 %sub = lshr i32 %l, 2\n\
         \x20 %q_l = and i32 %l, 3\n\
         \x20 %col4 = shl i32 %q_l, 2\n\
         \x20 %col4_swz = xor i32 %col4, %g4\n\
         \x20 %l_swz = xor i32 %l, %g4\n\
         \x20 %col4_64 = zext i32 %col4 to i64\n\
         \x20 %r_sub = add i32 %g4, %sub\n\
         \x20 %r_sub64 = zext i32 %r_sub to i64\n\
         \x20 %r_sub_16 = shl i32 %r_sub, 4\n\
         \x20 %vtmp_vec_idx = add i32 %r_sub_16, %col4_swz\n\
         \x20 %g4_16 = shl i32 %g4, 4\n\
         \x20 %vtmp_s_base = add i32 %g4_16, %l_swz\n\
         \x20 br label %chunk_loop\n\n\
         chunk_loop:\n\
         \x20 %t0 = phi i64 [ 0, %chunk_loop_pre ], [ %t0_next, %chunk_latch ]\n\
         \x20 %s0 = phi <4 x float> [ %s_init_0, %chunk_loop_pre ], [ %s5s0_3, %chunk_latch ]\n\
         \x20 %s1 = phi <4 x float> [ %s_init_1, %chunk_loop_pre ], [ %s5s1_3, %chunk_latch ]\n\
         \x20 %has_pref = phi i1 [ false, %chunk_loop_pre ], [ %pref_issued, %chunk_latch ]\n\
         \x20 %pq0_in = phi <4 x float> [ zeroinitializer, %chunk_loop_pre ], [ %pref_q0_lat, %chunk_latch ]\n\
         \x20 %pk0_in = phi <4 x float> [ zeroinitializer, %chunk_loop_pre ], [ %pref_k0_lat, %chunk_latch ]\n\
         \x20 %pq1_in = phi <4 x float> [ zeroinitializer, %chunk_loop_pre ], [ %pref_q1_lat, %chunk_latch ]\n\
         \x20 %pk1_in = phi <4 x float> [ zeroinitializer, %chunk_loop_pre ], [ %pref_k1_lat, %chunk_latch ]\n\
         \x20 %pg_in = phi float [ 0.0, %chunk_loop_pre ], [ %pref_g_lat, %chunk_latch ]\n\
         \x20 %pb_in = phi float [ 0.0, %chunk_loop_pre ], [ %pref_b_lat, %chunk_latch ]\n\
         \x20 %loop_ok = icmp slt i64 %t0, %n_tokens\n\
         \x20 br i1 %loop_ok, label %step1_entry, label %store_state\n\n\
         step1_entry:\n\
         \x20 %rem_tok = sub i64 %n_tokens, %t0\n\
         \x20 %rem_lt16 = icmp slt i64 %rem_tok, 16\n\
         \x20 %valid64 = select i1 %rem_lt16, i64 %rem_tok, i64 16\n\
         \x20 %valid = trunc i64 %valid64 to i32\n\
         \x20 br i1 %has_pref, label %step1_mfma, label %step1_qk\n\n\
         step1_qk:\n\
         \x20 %t_l = add i64 %t0, %l64\n\
         \x20 %t_l_ok = icmp slt i32 %l, %valid\n\
         \x20 %t_sq2 = mul i64 %t_l, %sq2\n\
         \x20 %qk_t_base = add i64 %qoff, %t_sq2\n\
         \x20 %qk_off0 = add i64 %qk_t_base, %d_row0\n\
         \x20 %qk_off1 = add i64 %qk_t_base, %d_row1\n\
         \x20 %valid_eq16 = icmp eq i32 %valid, 16\n\
         \x20 %qk_fast = and i1 %qk_aligned16, %valid_eq16\n\
         \x20 br i1 %qk_fast, label %step1_qk_fast, label %step1_qk_slow\n\n\
         step1_qk_fast:\n\
         \x20 %qp0_f = getelementptr inbounds float, ptr addrspace(1) %q_ptr, i64 %qk_off0\n\
         \x20 %kp0_f = getelementptr inbounds float, ptr addrspace(1) %k_ptr, i64 %qk_off0\n\
         \x20 %qp1_f = getelementptr inbounds float, ptr addrspace(1) %q_ptr, i64 %qk_off1\n\
         \x20 %kp1_f = getelementptr inbounds float, ptr addrspace(1) %k_ptr, i64 %qk_off1\n\
         \x20 %q0_fv = load <4 x float>, ptr addrspace(1) %qp0_f, align 16\n\
         \x20 %k0_fv = load <4 x float>, ptr addrspace(1) %kp0_f, align 16\n\
         \x20 %q1_fv = load <4 x float>, ptr addrspace(1) %qp1_f, align 16\n\
         \x20 %k1_fv = load <4 x float>, ptr addrspace(1) %kp1_f, align 16\n\
         \x20 br label %step1_qk_join\n\n\
         step1_qk_slow:\n\
         \x20 br i1 %t_l_ok, label %step1_qk_slow_inb, label %step1_qk_join\n\n\
         step1_qk_slow_inb:\n\
         \x20 %qp0_s = getelementptr inbounds float, ptr addrspace(1) %q_ptr, i64 %qk_off0\n\
         \x20 %kp0_s = getelementptr inbounds float, ptr addrspace(1) %k_ptr, i64 %qk_off0\n\
         \x20 %qp1_s = getelementptr inbounds float, ptr addrspace(1) %q_ptr, i64 %qk_off1\n\
         \x20 %kp1_s = getelementptr inbounds float, ptr addrspace(1) %k_ptr, i64 %qk_off1\n\
         \x20 br i1 %qk_aligned16, label %step1_qk_slow_vec, label %step1_qk_slow_sca\n\n\
         step1_qk_slow_vec:\n\
         \x20 %q0_sv = load <4 x float>, ptr addrspace(1) %qp0_s, align 16\n\
         \x20 %k0_sv = load <4 x float>, ptr addrspace(1) %kp0_s, align 16\n\
         \x20 %q1_sv = load <4 x float>, ptr addrspace(1) %qp1_s, align 16\n\
         \x20 %k1_sv = load <4 x float>, ptr addrspace(1) %kp1_s, align 16\n\
         \x20 br label %step1_qk_join\n\n\
         step1_qk_slow_sca:\n",
    );
    for (tag, ptr_var) in [
        ("q0", "%qp0_s"),
        ("k0", "%kp0_s"),
        ("q1", "%qp1_s"),
        ("k1", "%kp1_s"),
    ] {
        let _ = write!(
            out,
            "  %s0_{tag} = load float, ptr addrspace(1) {ptr_var}, align 4\n\
             \x20 %p1_{tag} = getelementptr inbounds float, ptr addrspace(1) {ptr_var}, i64 1\n\
             \x20 %s1_{tag} = load float, ptr addrspace(1) %p1_{tag}, align 4\n\
             \x20 %p2_{tag} = getelementptr inbounds float, ptr addrspace(1) {ptr_var}, i64 2\n\
             \x20 %s2_{tag} = load float, ptr addrspace(1) %p2_{tag}, align 4\n\
             \x20 %p3_{tag} = getelementptr inbounds float, ptr addrspace(1) {ptr_var}, i64 3\n\
             \x20 %s3_{tag} = load float, ptr addrspace(1) %p3_{tag}, align 4\n\
             \x20 %sv0_{tag} = insertelement <4 x float> undef, float %s0_{tag}, i32 0\n\
             \x20 %sv1_{tag} = insertelement <4 x float> %sv0_{tag}, float %s1_{tag}, i32 1\n\
             \x20 %sv2_{tag} = insertelement <4 x float> %sv1_{tag}, float %s2_{tag}, i32 2\n\
             \x20 %{tag}_scv = insertelement <4 x float> %sv2_{tag}, float %s3_{tag}, i32 3\n"
        );
    }
    // Wave 0 prefetches g[0..15] and beta[0..15] before the 12 BF16 MFMAs to hide global load latency.
    let _ = write!(
        out,
        "  br label %step1_qk_join\n\n\
         step1_qk_join:\n\
         \x20 %q0_ld = phi <4 x float> [ %q0_fv, %step1_qk_fast ], [ zeroinitializer, %step1_qk_slow ], [ %q0_sv, %step1_qk_slow_vec ], [ %q0_scv, %step1_qk_slow_sca ]\n\
         \x20 %k0_ld = phi <4 x float> [ %k0_fv, %step1_qk_fast ], [ zeroinitializer, %step1_qk_slow ], [ %k0_sv, %step1_qk_slow_vec ], [ %k0_scv, %step1_qk_slow_sca ]\n\
         \x20 %q1_ld = phi <4 x float> [ %q1_fv, %step1_qk_fast ], [ zeroinitializer, %step1_qk_slow ], [ %q1_sv, %step1_qk_slow_vec ], [ %q1_scv, %step1_qk_slow_sca ]\n\
         \x20 %k1_ld = phi <4 x float> [ %k1_fv, %step1_qk_fast ], [ zeroinitializer, %step1_qk_slow ], [ %k1_sv, %step1_qk_slow_vec ], [ %k1_scv, %step1_qk_slow_sca ]\n\
         \x20 br i1 %is_w0, label %step1_pref_chk, label %step1_mfma\n\n\
         step1_pref_chk:\n\
         \x20 %pref_ok = icmp slt i32 %lane, %valid\n\
         \x20 br i1 %pref_ok, label %step1_pref_ld, label %step1_mfma\n\n\
         step1_pref_ld:\n\
         \x20 %tg = add i64 %t0, %tl_64\n\
         \x20 %tg_sb2 = mul i64 %tg, %sb2\n\
         \x20 %gb_off = add i64 %goff, %tg_sb2\n\
         \x20 %g_ldp = getelementptr inbounds float, ptr addrspace(1) %g_ptr, i64 %gb_off\n\
         \x20 %g_ld = load float, ptr addrspace(1) %g_ldp, align 4\n\
         \x20 %b_ldp = getelementptr inbounds float, ptr addrspace(1) %beta_ptr, i64 %gb_off\n\
         \x20 %b_ld = load float, ptr addrspace(1) %b_ldp, align 4\n\
         \x20 br label %step1_mfma\n\n\
         step1_mfma:\n\
         \x20 %q0_raw = phi <4 x float> [ %pq0_in, %step1_entry ], [ %q0_ld, %step1_qk_join ], [ %q0_ld, %step1_pref_chk ], [ %q0_ld, %step1_pref_ld ]\n\
         \x20 %k0_raw = phi <4 x float> [ %pk0_in, %step1_entry ], [ %k0_ld, %step1_qk_join ], [ %k0_ld, %step1_pref_chk ], [ %k0_ld, %step1_pref_ld ]\n\
         \x20 %q1_raw = phi <4 x float> [ %pq1_in, %step1_entry ], [ %q1_ld, %step1_qk_join ], [ %q1_ld, %step1_pref_chk ], [ %q1_ld, %step1_pref_ld ]\n\
         \x20 %k1_raw = phi <4 x float> [ %pk1_in, %step1_entry ], [ %k1_ld, %step1_qk_join ], [ %k1_ld, %step1_pref_chk ], [ %k1_ld, %step1_pref_ld ]\n\
         \x20 %g_sc0 = phi float [ %pg_in, %step1_entry ], [ 0.0, %step1_qk_join ], [ 0.0, %step1_pref_chk ], [ %g_ld, %step1_pref_ld ]\n\
         \x20 %b_sc0 = phi float [ %pb_in, %step1_entry ], [ 0.0, %step1_qk_join ], [ 0.0, %step1_pref_chk ], [ %b_ld, %step1_pref_ld ]\n\
         \x20 %q0_sc = fmul <4 x float> %q0_raw, %scale_v4\n\
         \x20 %q1_sc = fmul <4 x float> %q1_raw, %scale_v4\n"
    );
    let (q0_h, q0_l) = emit_f32_to_bf16_pair_vec4(out, "q0bf", "%q0_sc");
    let (k0_h, k0_l) = emit_f32_to_bf16_pair_vec4(out, "k0bf", "%k0_raw");
    let (q1_h, q1_l) = emit_f32_to_bf16_pair_vec4(out, "q1bf", "%q1_sc");
    let (k1_h, k1_l) = emit_f32_to_bf16_pair_vec4(out, "k1bf", "%k1_raw");
    let (s0_h, s0_l) = emit_f32_to_bf16_pair_vec4(out, "s0bf", "%s0");
    let (s1_h, s1_l) = emit_f32_to_bf16_pair_vec4(out, "s1bf", "%s1");
    let qs_p0 = emit_mfma_bf16_pair(out, "qs_m0", &q0_h, &q0_l, &s0_h, &s0_l, "zeroinitializer");
    let qs_p1 = emit_mfma_bf16_pair(out, "qs_m1", &q1_h, &q1_l, &s1_h, &s1_l, &qs_p0);
    let ks_p0 = emit_mfma_bf16_pair(out, "ks_m0", &k0_h, &k0_l, &s0_h, &s0_l, "zeroinitializer");
    let ks_p1 = emit_mfma_bf16_pair(out, "ks_m1", &k1_h, &k1_l, &s1_h, &s1_l, &ks_p0);
    let kk_p0 = emit_mfma_bf16_pair(out, "kk_m0", &k0_h, &k0_l, &k0_h, &k0_l, "zeroinitializer");
    let kk_p1 = emit_mfma_bf16_pair(out, "kk_m1", &k1_h, &k1_l, &k1_h, &k1_l, &kk_p0);
    let qk_p0 = emit_mfma_bf16_pair(out, "qk_m0", &q0_h, &q0_l, &k0_h, &k0_l, "zeroinitializer");
    let qk_p1 = emit_mfma_bf16_pair(out, "qk_m1", &q1_h, &q1_l, &k1_h, &k1_l, &qk_p0);
    for (mat_idx, val_var) in [
        (0u32, qs_p1.as_str()),
        (1u32, ks_p1.as_str()),
        (2u32, kk_p1.as_str()),
        (3u32, qk_p1.as_str()),
    ] {
        let off_add = mat_idx * 1024;
        let _ = write!(
            out,
            "  %pw_i_{mat_idx} = add i32 %w_lane4, {off_add}\n\
             \x20 %pw_p_{mat_idx} = getelementptr inbounds float, ptr addrspace(3) @{kname}.part, i32 %pw_i_{mat_idx}\n\
             \x20 store <4 x float> {val_var}, ptr addrspace(3) %pw_p_{mat_idx}, align 16\n"
        );
    }
    // Wave 0 computes inclusive prefix scan of g[0..15] and caches beta[0..15].
    out.push_str(
        "  br i1 %is_w0, label %step1_prefix, label %step1_b1\n\n\
         step1_prefix:\n",
    );
    let mut g_cur = "%g_sc0".to_owned();
    for step in [1u32, 2, 4, 8] {
        let _ = write!(
            out,
            "  %ps_ge_{step} = icmp uge i32 %lane, {step}\n\
             \x20 %ps_sub_{step} = sub i32 %lane, {step}\n\
             \x20 %ps_src_{step} = select i1 %ps_ge_{step}, i32 %ps_sub_{step}, i32 0\n\
             \x20 %ps_adr_{step} = shl i32 %ps_src_{step}, 2\n\
             \x20 %ps_bi_{step} = bitcast float {g_cur} to i32\n\
             \x20 %ps_bp_{step} = call i32 @llvm.amdgcn.ds.bpermute(i32 %ps_adr_{step}, i32 %ps_bi_{step})\n\
             \x20 %ps_pv_{step} = bitcast i32 %ps_bp_{step} to float\n\
             \x20 %ps_ad_{step} = fadd float {g_cur}, %ps_pv_{step}\n\
             \x20 %ps_nx_{step} = select i1 %ps_ge_{step}, float %ps_ad_{step}, float {g_cur}\n"
        );
        g_cur = format!("%ps_nx_{step}");
    }
    let _ = write!(
        out,
        "  %pref_wr_ok = icmp ult i32 %lane, 16\n\
         \x20 br i1 %pref_wr_ok, label %step1_pref_st, label %step1_b1\n\n\
         step1_pref_st:\n\
         \x20 %pr_stp = getelementptr inbounds float, ptr addrspace(3) @{kname}.prefix, i32 %lane\n\
         \x20 store float {g_cur}, ptr addrspace(3) %pr_stp, align 4\n\
         \x20 %bt_stp = getelementptr inbounds float, ptr addrspace(3) @{kname}.beta, i32 %lane\n\
         \x20 store float %b_sc0, ptr addrspace(3) %bt_stp, align 4\n\
         \x20 br label %step1_b1\n\n\
         step1_b1:\n"
    );
    emit_gdn_wg_barrier(out);
    out.push_str(
        "  switch i32 %wave, label %step2_w3 [ i32 0, label %step2_w0  i32 1, label %step2_w1  i32 2, label %step2_w2 ]\n\n",
    );

    // Helper closure for reducing 4 wave partials of matrix `mat_idx` in Step 2.
    let emit_reduce_part = |out: &mut String, pfx: &str, mat_idx: u32| -> String {
        let base = mat_idx * 1024;
        for w in 0..4u32 {
            let off = base + w * 256;
            let _ = write!(
                out,
                "  %{pfx}_ri_{w} = add i32 %lane4, {off}\n\
                 \x20 %{pfx}_rp_{w} = getelementptr inbounds float, ptr addrspace(3) @{kname}.part, i32 %{pfx}_ri_{w}\n\
                 \x20 %{pfx}_rv_{w} = load <4 x float>, ptr addrspace(3) %{pfx}_rp_{w}, align 16\n"
            );
        }
        let _ = write!(
            out,
            "  %{pfx}_s01 = fadd <4 x float> %{pfx}_rv_0, %{pfx}_rv_1\n\
             \x20 %{pfx}_s23 = fadd <4 x float> %{pfx}_rv_2, %{pfx}_rv_3\n\
             \x20 %{pfx}_sum = fadd <4 x float> %{pfx}_s01, %{pfx}_s23\n"
        );
        format!("%{pfx}_sum")
    };

    // Wave 0: reduce KK -> lds_lower[16][16]
    out.push_str("step2_w0:\n");
    let kk_sum = emit_reduce_part(out, "s2kk", 2);
    let _ = write!(
        out,
        "  %w0_pc_p = getelementptr inbounds float, ptr addrspace(3) @{kname}.prefix, i32 %l\n\
         \x20 %w0_pc = load float, ptr addrspace(3) %w0_pc_p, align 4\n\
         \x20 %w0_prv_p = getelementptr inbounds float, ptr addrspace(3) @{kname}.prefix, i32 %g4\n\
         \x20 %w0_prv = load <4 x float>, ptr addrspace(3) %w0_prv_p, align 16\n\
         \x20 %w0_btv_p = getelementptr inbounds float, ptr addrspace(3) @{kname}.beta, i32 %g4\n\
         \x20 %w0_btv = load <4 x float>, ptr addrspace(3) %w0_btv_p, align 16\n"
    );
    for i in 0..4u32 {
        let _ = write!(
            out,
            "  %w0_r_{i} = add i32 %g4, {i}\n\
             \x20 %w0_ok_v_{i} = icmp slt i32 %w0_r_{i}, %valid\n\
             \x20 %w0_ok_c_{i} = icmp ult i32 %l, %w0_r_{i}\n\
             \x20 %w0_in_{i} = and i1 %w0_ok_v_{i}, %w0_ok_c_{i}\n\
             \x20 %w0_pr_{i} = extractelement <4 x float> %w0_prv, i32 {i}\n\
             \x20 %w0_bt_{i} = extractelement <4 x float> %w0_btv, i32 {i}\n\
             \x20 %w0_df_{i} = fsub float %w0_pr_{i}, %w0_pc\n\
             \x20 %w0_dfc_{i} = select i1 %w0_in_{i}, float %w0_df_{i}, float -1000.0\n\
             \x20 %w0_dl2_{i} = fmul float %w0_dfc_{i}, {LOG2E_F64}\n\
             \x20 %w0_ex_{i} = call float @llvm.exp2.f32(float %w0_dl2_{i})\n\
             \x20 %w0_kk_{i} = extractelement <4 x float> {kk_sum}, i32 {i}\n\
             \x20 %w0_m0_{i} = fmul float %w0_kk_{i}, %w0_ex_{i}\n\
             \x20 %w0_m1_{i} = fmul float %w0_m0_{i}, %w0_bt_{i}\n\
             \x20 %w0_lv_{i} = select i1 %w0_in_{i}, float %w0_m1_{i}, float 0.0\n\
             \x20 %w0_r16_{i} = shl i32 %w0_r_{i}, 4\n\
             \x20 %w0_li_{i} = add i32 %w0_r16_{i}, %l\n\
             \x20 %w0_lp_{i} = getelementptr inbounds float, ptr addrspace(3) @{kname}.lower, i32 %w0_li_{i}\n\
             \x20 store float %w0_lv_{i}, ptr addrspace(3) %w0_lp_{i}, align 4\n"
        );
    }
    out.push_str("  br label %step2_b2\n\n");

    // Wave 1: reduce QK -> lds_p_hi/lo[16][20]
    out.push_str("step2_w1:\n");
    let qk_sum = emit_reduce_part(out, "s2qk", 3);
    let _ = write!(
        out,
        "  %w1_pc_p = getelementptr inbounds float, ptr addrspace(3) @{kname}.prefix, i32 %l\n\
         \x20 %w1_pc = load float, ptr addrspace(3) %w1_pc_p, align 4\n\
         \x20 %w1_prv_p = getelementptr inbounds float, ptr addrspace(3) @{kname}.prefix, i32 %g4\n\
         \x20 %w1_prv = load <4 x float>, ptr addrspace(3) %w1_prv_p, align 16\n"
    );
    for i in 0..4u32 {
        let _ = write!(
            out,
            "  %w1_r_{i} = add i32 %g4, {i}\n\
             \x20 %w1_ok_v_{i} = icmp slt i32 %w1_r_{i}, %valid\n\
             \x20 %w1_ok_c_{i} = icmp ule i32 %l, %w1_r_{i}\n\
             \x20 %w1_in_{i} = and i1 %w1_ok_v_{i}, %w1_ok_c_{i}\n\
             \x20 %w1_pr_{i} = extractelement <4 x float> %w1_prv, i32 {i}\n\
             \x20 %w1_df_{i} = fsub float %w1_pr_{i}, %w1_pc\n\
             \x20 %w1_dfc_{i} = select i1 %w1_in_{i}, float %w1_df_{i}, float -1000.0\n\
             \x20 %w1_dl2_{i} = fmul float %w1_dfc_{i}, {LOG2E_F64}\n\
             \x20 %w1_ex_{i} = call float @llvm.exp2.f32(float %w1_dl2_{i})\n\
             \x20 %w1_qk_{i} = extractelement <4 x float> {qk_sum}, i32 {i}\n\
             \x20 %w1_m0_{i} = fmul float %w1_qk_{i}, %w1_ex_{i}\n\
             \x20 %w1_pv_{i} = select i1 %w1_in_{i}, float %w1_m0_{i}, float 0.0\n"
        );
        let (ph, pl) = emit_f32_to_bf16_pair_scalar(out, &format!("w1pbf_{i}"), &format!("%w1_pv_{i}"));
        let _ = write!(
            out,
            "  %w1_r20_{i} = mul i32 %w1_r_{i}, 20\n\
             \x20 %w1_pi_{i} = add i32 %w1_r20_{i}, %l\n\
             \x20 %w1_php_{i} = getelementptr inbounds i16, ptr addrspace(3) @{kname}.p_hi, i32 %w1_pi_{i}\n\
             \x20 %w1_plp_{i} = getelementptr inbounds i16, ptr addrspace(3) @{kname}.p_lo, i32 %w1_pi_{i}\n\
             \x20 store i16 {ph}, ptr addrspace(3) %w1_php_{i}, align 2\n\
             \x20 store i16 {pl}, ptr addrspace(3) %w1_plp_{i}, align 2\n"
        );
    }
    out.push_str("  br label %step2_b2\n\n");

    // Wave 2: issue coalesced <4 x float> V load early, reduce KS, transpose V via v_tmp -> lds_delta_hi/lo[64][4]
    let _ = write!(
        out,
        "step2_w2:\n\
         \x20 %w2_sub_ok = icmp slt i32 %r_sub, %valid\n\
         \x20 %w2_t_sub = add i64 %t0, %r_sub64\n\
         \x20 %w2_ts_sub = mul i64 %w2_t_sub, %sv2\n\
         \x20 %w2_vb_sub = add i64 %voff, %w2_ts_sub\n\
         \x20 %w2_vi_sub = add i64 %w2_vb_sub, %col4_64\n"
    );
    let w2_v4 = emit_gdn_mma_load_f4_guarded(
        out,
        "w2v",
        "%v_ptr",
        "%w2_vi_sub",
        "%w2_sub_ok",
        "%v_aligned16",
        "step2_w2",
    );
    let ks_sum = emit_reduce_part(out, "s2ks", 1);
    let _ = write!(
        out,
        "  %w2_prv_p = getelementptr inbounds float, ptr addrspace(3) @{kname}.prefix, i32 %g4\n\
         \x20 %w2_prv = load <4 x float>, ptr addrspace(3) %w2_prv_p, align 16\n\
         \x20 %w2_btv_p = getelementptr inbounds float, ptr addrspace(3) @{kname}.beta, i32 %g4\n\
         \x20 %w2_btv = load <4 x float>, ptr addrspace(3) %w2_btv_p, align 16\n"
    );
    for i in 0..4u32 {
        let _ = write!(
            out,
            "  %w2_pr_{i} = extractelement <4 x float> %w2_prv, i32 {i}\n\
             \x20 %w2_dl2_{i} = fmul float %w2_pr_{i}, {LOG2E_F64}\n\
             \x20 %w2_ex_{i} = call float @llvm.exp2.f32(float %w2_dl2_{i})\n\
             \x20 %w2_ks_{i} = extractelement <4 x float> {ks_sum}, i32 {i}\n\
             \x20 %w2_dk_{i} = fmul float %w2_ex_{i}, %w2_ks_{i}\n"
        );
    }
    let _ = write!(
        out,
        "  %w2_vt_wp = getelementptr inbounds float, ptr addrspace(3) @{kname}.v_tmp, i32 %vtmp_vec_idx\n\
         \x20 store <4 x float> {w2_v4}, ptr addrspace(3) %w2_vt_wp, align 16\n\
         \x20 fence syncscope(\"wavefront\") acq_rel\n"
    );
    let mut del_vec = "undef".to_owned();
    for i in 0..4u32 {
        let row_off = i * 16;
        let _ = write!(
            out,
            "  %w2_r_{i} = add i32 %g4, {i}\n\
             \x20 %w2_in_{i} = icmp slt i32 %w2_r_{i}, %valid\n\
             \x20 %w2_vt_ri_{i} = add i32 %vtmp_s_base, {row_off}\n\
             \x20 %w2_vt_rp_{i} = getelementptr inbounds float, ptr addrspace(3) @{kname}.v_tmp, i32 %w2_vt_ri_{i}\n\
             \x20 %w2_vv_{i} = load float, ptr addrspace(3) %w2_vt_rp_{i}, align 4\n\
             \x20 %w2_bt_{i} = extractelement <4 x float> %w2_btv, i32 {i}\n\
             \x20 %w2_sub_{i} = fsub float %w2_vv_{i}, %w2_dk_{i}\n\
             \x20 %w2_dv_{i} = fmul float %w2_bt_{i}, %w2_sub_{i}\n\
             \x20 %w2_df_{i} = select i1 %w2_in_{i}, float %w2_dv_{i}, float 0.0\n\
             \x20 %w2_vec_{i} = insertelement <4 x float> {del_vec}, float %w2_df_{i}, i32 {i}\n"
        );
        del_vec = format!("%w2_vec_{i}");
    }
    let (dh, dl) = emit_f32_to_bf16_pair_vec4(out, "w2dbf", &del_vec);
    let _ = write!(
        out,
        "  %w2_dhp = getelementptr inbounds i16, ptr addrspace(3) @{kname}.delta_hi, i32 %lane4\n\
         \x20 %w2_dlp = getelementptr inbounds i16, ptr addrspace(3) @{kname}.delta_lo, i32 %lane4\n\
         \x20 store <4 x i16> {dh}, ptr addrspace(3) %w2_dhp, align 8\n\
         \x20 store <4 x i16> {dl}, ptr addrspace(3) %w2_dlp, align 8\n\
         \x20 br label %step2_b2\n\n"
    );

    // Wave 3: reduce QS -> lds_base_out[64][4]
    out.push_str("step2_w3:\n");
    let qs_sum = emit_reduce_part(out, "s2qs", 0);
    let _ = write!(
        out,
        "  %w3_prv_p = getelementptr inbounds float, ptr addrspace(3) @{kname}.prefix, i32 %g4\n\
         \x20 %w3_prv = load <4 x float>, ptr addrspace(3) %w3_prv_p, align 16\n"
    );
    let mut bo_vec = "undef".to_owned();
    for i in 0..4u32 {
        let _ = write!(
            out,
            "  %w3_r_{i} = add i32 %g4, {i}\n\
             \x20 %w3_in_{i} = icmp slt i32 %w3_r_{i}, %valid\n\
             \x20 %w3_pr_{i} = extractelement <4 x float> %w3_prv, i32 {i}\n\
             \x20 %w3_prc_{i} = select i1 %w3_in_{i}, float %w3_pr_{i}, float -1000.0\n\
             \x20 %w3_dl2_{i} = fmul float %w3_prc_{i}, {LOG2E_F64}\n\
             \x20 %w3_ex_{i} = call float @llvm.exp2.f32(float %w3_dl2_{i})\n\
             \x20 %w3_qs_{i} = extractelement <4 x float> {qs_sum}, i32 {i}\n\
             \x20 %w3_m_{i} = fmul float %w3_ex_{i}, %w3_qs_{i}\n\
             \x20 %w3_bv_{i} = select i1 %w3_in_{i}, float %w3_m_{i}, float 0.0\n\
             \x20 %w3_vec_{i} = insertelement <4 x float> {bo_vec}, float %w3_bv_{i}, i32 {i}\n"
        );
        bo_vec = format!("%w3_vec_{i}");
    }
    let _ = write!(
        out,
        "  %w3_bop = getelementptr inbounds float, ptr addrspace(3) @{kname}.base_out, i32 %lane4\n\
         \x20 store <4 x float> {bo_vec}, ptr addrspace(3) %w3_bop, align 16\n\
         \x20 br label %step2_b2\n\n\
         step2_b2:\n"
    );
    emit_gdn_wg_barrier(out);

    // Step 3: All 4 waves write K_u transposed into aliased `part` (kt_hi @ 0, kt_lo @ 2560 i16)
    // AND compute 4 rows of M = (I + L)^-1 in parallel.
    for (u, k_h, k_l, w_off) in [
        (0u32, k0_h.as_str(), k0_l.as_str(), "%kt_w_off0"),
        (1u32, k1_h.as_str(), k1_l.as_str(), "%kt_w_off1"),
    ] {
        for i in 0..4u32 {
            let off_hi = i * 20;
            let off_lo = 2560 + i * 20;
            let _ = write!(
                out,
                "  %kh_e_{u}_{i} = extractelement <4 x i16> {k_h}, i32 {i}\n\
                 \x20 %kl_e_{u}_{i} = extractelement <4 x i16> {k_l}, i32 {i}\n\
                 \x20 %kt_hi_b_{u}_{i} = add i32 {w_off}, {off_hi}\n\
                 \x20 %kt_hi_i_{u}_{i} = add i32 %kt_hi_b_{u}_{i}, %l\n\
                 \x20 %kt_hi_p_{u}_{i} = getelementptr inbounds i16, ptr addrspace(3) @{kname}.part, i32 %kt_hi_i_{u}_{i}\n\
                 \x20 store i16 %kh_e_{u}_{i}, ptr addrspace(3) %kt_hi_p_{u}_{i}, align 2\n\
                 \x20 %kt_lo_b_{u}_{i} = add i32 {w_off}, {off_lo}\n\
                 \x20 %kt_lo_i_{u}_{i} = add i32 %kt_lo_b_{u}_{i}, %l\n\
                 \x20 %kt_lo_p_{u}_{i} = getelementptr inbounds i16, ptr addrspace(3) @{kname}.part, i32 %kt_lo_i_{u}_{i}\n\
                 \x20 store i16 %kl_e_{u}_{i}, ptr addrspace(3) %kt_lo_p_{u}_{i}, align 2\n"
            );
        }
    }
    let _ = write!(
        out,
        "  %il_p0 = getelementptr inbounds float, ptr addrspace(3) @{kname}.lower, i32 %low_rc\n\
         \x20 %il_v0 = load float, ptr addrspace(3) %il_p0, align 4\n\
         \x20 %il_neg = fsub float 0.0, %il_v0\n\
         \x20 %ix_sub = select i1 %is_sub, float %il_neg, float 0.0\n\
         \x20 %ix_init = select i1 %is_diag, float 1.0, float %ix_sub\n\
         \x20 br label %inv_loop\n\n\
         inv_loop:\n\
         \x20 %pivot = phi i32 [ 14, %step2_b2 ], [ %piv_next, %inv_loop ]\n\
         \x20 %ix = phi float [ %ix_init, %step2_b2 ], [ %ix_next, %inv_loop ]\n\
         \x20 %piv_lane = add i32 %g16, %pivot\n\
         \x20 %piv_addr = shl i32 %piv_lane, 2\n\
         \x20 %ix_bi = bitcast float %ix to i32\n\
         \x20 %ix_bp = call i32 @llvm.amdgcn.ds.bpermute(i32 %piv_addr, i32 %ix_bi)\n\
         \x20 %xp = bitcast i32 %ix_bp to float\n\
         \x20 %piv16 = shl i32 %pivot, 4\n\
         \x20 %pl_idx = add i32 %piv16, %l\n\
         \x20 %pl_p = getelementptr inbounds float, ptr addrspace(3) @{kname}.lower, i32 %pl_idx\n\
         \x20 %lpiv = load float, ptr addrspace(3) %pl_p, align 4\n\
         \x20 %neg_xp = fsub float 0.0, %xp\n\
         \x20 %ix_upd = call float @llvm.fma.f32(float %neg_xp, float %lpiv, float %ix)\n\
         \x20 %c_lt_p = icmp ult i32 %l, %pivot\n\
         \x20 %p_lt_r = icmp ult i32 %pivot, %inv_row\n\
         \x20 %do_upd = and i1 %c_lt_p, %p_lt_r\n\
         \x20 %ix_next = select i1 %do_upd, float %ix_upd, float %ix\n\
         \x20 %piv_next = sub i32 %pivot, 1\n\
         \x20 %piv_more = icmp ugt i32 %pivot, 1\n\
         \x20 br i1 %piv_more, label %inv_loop, label %inv_done\n\n\
         inv_done:\n"
    );
    let (invh, invl) = emit_f32_to_bf16_pair_scalar(out, "invbf", "%ix_next");
    let _ = write!(
        out,
        "  %inv_hp = getelementptr inbounds i16, ptr addrspace(3) @{kname}.inv_hi, i32 %inv_rc\n\
         \x20 %inv_lp = getelementptr inbounds i16, ptr addrspace(3) @{kname}.inv_lo, i32 %inv_rc\n\
         \x20 store i16 {invh}, ptr addrspace(3) %inv_hp, align 2\n\
         \x20 store i16 {invl}, ptr addrspace(3) %inv_lp, align 2\n"
    );
    emit_gdn_wg_barrier(out);

    // Step 4: Wave 0 computes W_decayed = (M @ delta) * exp(prefix[valid-1] - prefix[t]) -> wd_hi/lo.
    //         Wave 1 computes W = M @ delta in registers and O = base_out + P @ W -> dst_ptr
    //         in parallel (no w_hi/lo LDS round-trip, no Step 5 stall on Wave 0).
    let _ = write!(
        out,
        "  %valid_m1 = sub i32 %valid, 1\n\
         \x20 %pl_pref_p = getelementptr inbounds float, ptr addrspace(3) @{kname}.prefix, i32 %valid_m1\n\
         \x20 %pref_last = load float, ptr addrspace(3) %pl_pref_p, align 4\n\
         \x20 switch i32 %wave, label %step4_b4 [ i32 0, label %step4_w0  i32 1, label %step4_w1 ]\n\n\
         step4_w0:\n\
         \x20 %s4_mhp = getelementptr inbounds i16, ptr addrspace(3) @{kname}.inv_hi, i32 %mat_r_off\n\
         \x20 %s4_mlp = getelementptr inbounds i16, ptr addrspace(3) @{kname}.inv_lo, i32 %mat_r_off\n\
         \x20 %s4_mh = load <4 x i16>, ptr addrspace(3) %s4_mhp, align 8\n\
         \x20 %s4_ml = load <4 x i16>, ptr addrspace(3) %s4_mlp, align 8\n\
         \x20 %s4_dhp = getelementptr inbounds i16, ptr addrspace(3) @{kname}.delta_hi, i32 %lane4\n\
         \x20 %s4_dlp = getelementptr inbounds i16, ptr addrspace(3) @{kname}.delta_lo, i32 %lane4\n\
         \x20 %s4_dh = load <4 x i16>, ptr addrspace(3) %s4_dhp, align 8\n\
         \x20 %s4_dl = load <4 x i16>, ptr addrspace(3) %s4_dlp, align 8\n\
         \x20 %s4_prv_p = getelementptr inbounds float, ptr addrspace(3) @{kname}.prefix, i32 %g4\n\
         \x20 %s4_prv = load <4 x float>, ptr addrspace(3) %s4_prv_p, align 16\n"
    );
    let w_mat = emit_mfma_bf16_pair(out, "s4w", "%s4_mh", "%s4_ml", "%s4_dh", "%s4_dl", "zeroinitializer");
    let mut wd_vec = "undef".to_owned();
    for i in 0..4u32 {
        let _ = write!(
            out,
            "  %s4_r_{i} = add i32 %g4, {i}\n\
             \x20 %s4_in_{i} = icmp slt i32 %s4_r_{i}, %valid\n\
             \x20 %s4_pr_{i} = extractelement <4 x float> %s4_prv, i32 {i}\n\
             \x20 %s4_df_{i} = fsub float %pref_last, %s4_pr_{i}\n\
             \x20 %s4_dfc_{i} = select i1 %s4_in_{i}, float %s4_df_{i}, float -1000.0\n\
             \x20 %s4_dl2_{i} = fmul float %s4_dfc_{i}, {LOG2E_F64}\n\
             \x20 %s4_ex_{i} = call float @llvm.exp2.f32(float %s4_dl2_{i})\n\
             \x20 %s4_we_{i} = extractelement <4 x float> {w_mat}, i32 {i}\n\
             \x20 %s4_wm_{i} = fmul float %s4_we_{i}, %s4_ex_{i}\n\
             \x20 %s4_wd_{i} = select i1 %s4_in_{i}, float %s4_wm_{i}, float 0.0\n\
             \x20 %s4_wdv_{i} = insertelement <4 x float> {wd_vec}, float %s4_wd_{i}, i32 {i}\n"
        );
        wd_vec = format!("%s4_wdv_{i}");
    }
    let (wdh, wdl) = emit_f32_to_bf16_pair_vec4(out, "s4wdbf", &wd_vec);
    let _ = write!(
        out,
        "  %s4_wdhp = getelementptr inbounds i16, ptr addrspace(3) @{kname}.wd_hi, i32 %lane4\n\
         \x20 %s4_wdlp = getelementptr inbounds i16, ptr addrspace(3) @{kname}.wd_lo, i32 %lane4\n\
         \x20 store <4 x i16> {wdh}, ptr addrspace(3) %s4_wdhp, align 8\n\
         \x20 store <4 x i16> {wdl}, ptr addrspace(3) %s4_wdlp, align 8\n\
         \x20 br label %step4_b4\n\n\
         step4_w1:\n\
         \x20 %s41_mhp = getelementptr inbounds i16, ptr addrspace(3) @{kname}.inv_hi, i32 %mat_r_off\n\
         \x20 %s41_mlp = getelementptr inbounds i16, ptr addrspace(3) @{kname}.inv_lo, i32 %mat_r_off\n\
         \x20 %s41_mh = load <4 x i16>, ptr addrspace(3) %s41_mhp, align 8\n\
         \x20 %s41_ml = load <4 x i16>, ptr addrspace(3) %s41_mlp, align 8\n\
         \x20 %s41_dhp = getelementptr inbounds i16, ptr addrspace(3) @{kname}.delta_hi, i32 %lane4\n\
         \x20 %s41_dlp = getelementptr inbounds i16, ptr addrspace(3) @{kname}.delta_lo, i32 %lane4\n\
         \x20 %s41_dh = load <4 x i16>, ptr addrspace(3) %s41_dhp, align 8\n\
         \x20 %s41_dl = load <4 x i16>, ptr addrspace(3) %s41_dlp, align 8\n"
    );
    let w_mat_w1 = emit_mfma_bf16_pair(out, "s4w1", "%s41_mh", "%s41_ml", "%s41_dh", "%s41_dl", "zeroinitializer");
    let (wh1, wl1) = emit_f32_to_bf16_pair_vec4(out, "s4w1bf", &w_mat_w1);
    let _ = write!(
        out,
        "  br label %step4_b4\n\n\
         step4_b4:\n\
         \x20 %wh1_b4 = phi <4 x i16> [ zeroinitializer, %inv_done ], [ zeroinitializer, %step4_w0 ], [ {wh1}, %step4_w1 ]\n\
         \x20 %wl1_b4 = phi <4 x i16> [ zeroinitializer, %inv_done ], [ zeroinitializer, %step4_w0 ], [ {wl1}, %step4_w1 ]\n"
    );
    emit_gdn_wg_barrier(out);
    // Decoupled Step 5: Waves 0, 2, 3 enter state update immediately once Wave 0 publishes `wd_hi/lo`,
    // while Wave 1 computes `O = base_out + P @ W`, transposes via `v_tmp`, and issues the global
    // `dst_ptr` store after barrier #4 (so its global store latency hides behind `s5s0`/`s5s1` MFMAs).
    let _ = write!(
        out,
        "  br i1 %is_w1, label %step5_w1_o, label %step5_update\n\n\
         step5_w1_o:\n\
         \x20 %s41_php = getelementptr inbounds i16, ptr addrspace(3) @{kname}.p_hi, i32 %mat_r_off\n\
         \x20 %s41_plp = getelementptr inbounds i16, ptr addrspace(3) @{kname}.p_lo, i32 %mat_r_off\n\
         \x20 %s41_ph = load <4 x i16>, ptr addrspace(3) %s41_php, align 8\n\
         \x20 %s41_pl = load <4 x i16>, ptr addrspace(3) %s41_plp, align 8\n\
         \x20 %s41_bop = getelementptr inbounds float, ptr addrspace(3) @{kname}.base_out, i32 %lane4\n\
         \x20 %s41_bo = load <4 x float>, ptr addrspace(3) %s41_bop, align 16\n"
    );
    let o_mat = emit_mfma_bf16_pair(out, "s4o", "%s41_ph", "%s41_pl", "%wh1_b4", "%wl1_b4", "%s41_bo");
    for i in 0..4u32 {
        let row_off = i * 16;
        let _ = write!(
            out,
            "  %s41_ov_{i} = extractelement <4 x float> {o_mat}, i32 {i}\n\
             \x20 %s41_vt_wi_{i} = add i32 %vtmp_s_base, {row_off}\n\
             \x20 %s41_vt_wp_{i} = getelementptr inbounds float, ptr addrspace(3) @{kname}.v_tmp, i32 %s41_vt_wi_{i}\n\
             \x20 store float %s41_ov_{i}, ptr addrspace(3) %s41_vt_wp_{i}, align 4\n"
        );
    }
    let _ = write!(
        out,
        "  fence syncscope(\"wavefront\") acq_rel\n\
         \x20 %s41_vt_rp = getelementptr inbounds float, ptr addrspace(3) @{kname}.v_tmp, i32 %vtmp_vec_idx\n\
         \x20 %s41_ov4 = load <4 x float>, ptr addrspace(3) %s41_vt_rp, align 16\n\
         \x20 %s41_o_in = icmp slt i32 %r_sub, %valid\n\
         \x20 br i1 %s41_o_in, label %s41_ost, label %step5_update\n\n\
         s41_ost:\n\
         \x20 %s41_t = add i64 %t0, %r_sub64\n\
         \x20 %s41_ts = mul i64 %s41_t, %out_stride_t\n\
         \x20 %s41_ob = add i64 %out_base, %s41_ts\n\
         \x20 %s41_oi = add i64 %s41_ob, %col4_64\n\
         \x20 %s41_op = getelementptr inbounds float, ptr addrspace(1) %dst_ptr, i64 %s41_oi\n\
         \x20 br i1 %o_aligned16, label %s41_ost_vec, label %s41_ost_sca\n\n\
         s41_ost_vec:\n\
         \x20 store <4 x float> %s41_ov4, ptr addrspace(1) %s41_op, align 16\n\
         \x20 br label %step5_update\n\n\
         s41_ost_sca:\n\
         \x20 %s41_oe0 = extractelement <4 x float> %s41_ov4, i32 0\n\
         \x20 store float %s41_oe0, ptr addrspace(1) %s41_op, align 4\n\
         \x20 %s41_op1 = getelementptr inbounds float, ptr addrspace(1) %s41_op, i64 1\n\
         \x20 %s41_oe1 = extractelement <4 x float> %s41_ov4, i32 1\n\
         \x20 store float %s41_oe1, ptr addrspace(1) %s41_op1, align 4\n\
         \x20 %s41_op2 = getelementptr inbounds float, ptr addrspace(1) %s41_op, i64 2\n\
         \x20 %s41_oe2 = extractelement <4 x float> %s41_ov4, i32 2\n\
         \x20 store float %s41_oe2, ptr addrspace(1) %s41_op2, align 4\n\
         \x20 %s41_op3 = getelementptr inbounds float, ptr addrspace(1) %s41_op, i64 3\n\
         \x20 %s41_oe3 = extractelement <4 x float> %s41_ov4, i32 3\n\
         \x20 store float %s41_oe3, ptr addrspace(1) %s41_op3, align 4\n\
         \x20 br label %step5_update\n\n\
         step5_update:\n\
         \x20 %de_l2 = fmul float %pref_last, {LOG2E_F64}\n\
         \x20 %de_f = call float @llvm.exp2.f32(float %de_l2)\n\
         \x20 %de_i0 = insertelement <4 x float> undef, float %de_f, i32 0\n\
         \x20 %de_v4 = shufflevector <4 x float> %de_i0, <4 x float> undef, <4 x i32> zeroinitializer\n\
         \x20 %s0_dec = fmul <4 x float> %s0, %de_v4\n\
         \x20 %s1_dec = fmul <4 x float> %s1, %de_v4\n\
         \x20 %s5_wdhp = getelementptr inbounds i16, ptr addrspace(3) @{kname}.wd_hi, i32 %lane4\n\
         \x20 %s5_wdlp = getelementptr inbounds i16, ptr addrspace(3) @{kname}.wd_lo, i32 %lane4\n\
         \x20 %s5_wdh = load <4 x i16>, ptr addrspace(3) %s5_wdhp, align 8\n\
         \x20 %s5_wdl = load <4 x i16>, ptr addrspace(3) %s5_wdlp, align 8\n\
         \x20 %kt0_lo_off = add i32 %kt_r_off0, 2560\n\
         \x20 %kt1_lo_off = add i32 %kt_r_off1, 2560\n\
         \x20 %kt0_hp = getelementptr inbounds i16, ptr addrspace(3) @{kname}.part, i32 %kt_r_off0\n\
         \x20 %kt0_lp = getelementptr inbounds i16, ptr addrspace(3) @{kname}.part, i32 %kt0_lo_off\n\
         \x20 %kt1_hp = getelementptr inbounds i16, ptr addrspace(3) @{kname}.part, i32 %kt_r_off1\n\
         \x20 %kt1_lp = getelementptr inbounds i16, ptr addrspace(3) @{kname}.part, i32 %kt1_lo_off\n\
         \x20 %kt0_h = load <4 x i16>, ptr addrspace(3) %kt0_hp, align 8\n\
         \x20 %kt0_l = load <4 x i16>, ptr addrspace(3) %kt0_lp, align 8\n\
         \x20 %kt1_h = load <4 x i16>, ptr addrspace(3) %kt1_hp, align 8\n\
         \x20 %kt1_l = load <4 x i16>, ptr addrspace(3) %kt1_lp, align 8\n\
         \x20 %t0_next = add i64 %t0, 16\n\
         \x20 %next_rem = sub i64 %n_tokens, %t0_next\n\
         \x20 %next_full = icmp sge i64 %next_rem, 16\n\
         \x20 %pref_issued = and i1 %qk_aligned16, %next_full\n\
         \x20 br i1 %pref_issued, label %s5_pref_qk, label %s5_mfma\n\n\
         s5_pref_qk:\n\
         \x20 %nt_l = add i64 %t0_next, %l64\n\
         \x20 %nt_sq2 = mul i64 %nt_l, %sq2\n\
         \x20 %nqk_base = add i64 %qoff, %nt_sq2\n\
         \x20 %nqk_off0 = add i64 %nqk_base, %d_row0\n\
         \x20 %nqk_off1 = add i64 %nqk_base, %d_row1\n\
         \x20 %nqp0 = getelementptr inbounds float, ptr addrspace(1) %q_ptr, i64 %nqk_off0\n\
         \x20 %nkp0 = getelementptr inbounds float, ptr addrspace(1) %k_ptr, i64 %nqk_off0\n\
         \x20 %nqp1 = getelementptr inbounds float, ptr addrspace(1) %q_ptr, i64 %nqk_off1\n\
         \x20 %nkp1 = getelementptr inbounds float, ptr addrspace(1) %k_ptr, i64 %nqk_off1\n\
         \x20 %pq0_l = load <4 x float>, ptr addrspace(1) %nqp0, align 16\n\
         \x20 %pk0_l = load <4 x float>, ptr addrspace(1) %nkp0, align 16\n\
         \x20 %pq1_l = load <4 x float>, ptr addrspace(1) %nqp1, align 16\n\
         \x20 %pk1_l = load <4 x float>, ptr addrspace(1) %nkp1, align 16\n\
         \x20 br i1 %is_w0, label %s5_pref_w0, label %s5_mfma\n\n\
         s5_pref_w0:\n\
         \x20 br i1 %lane_lt16, label %s5_pref_gb, label %s5_mfma\n\n\
         s5_pref_gb:\n\
         \x20 %ntg = add i64 %t0_next, %tl_64\n\
         \x20 %ntg_sb2 = mul i64 %ntg, %sb2\n\
         \x20 %ngb_off = add i64 %goff, %ntg_sb2\n\
         \x20 %ng_p = getelementptr inbounds float, ptr addrspace(1) %g_ptr, i64 %ngb_off\n\
         \x20 %pg_l = load float, ptr addrspace(1) %ng_p, align 4\n\
         \x20 %nb_p = getelementptr inbounds float, ptr addrspace(1) %beta_ptr, i64 %ngb_off\n\
         \x20 %pb_l = load float, ptr addrspace(1) %nb_p, align 4\n\
         \x20 br label %s5_mfma\n\n\
         s5_mfma:\n\
         \x20 %pref_q0_lat = phi <4 x float> [ zeroinitializer, %step5_update ], [ %pq0_l, %s5_pref_qk ], [ %pq0_l, %s5_pref_w0 ], [ %pq0_l, %s5_pref_gb ]\n\
         \x20 %pref_k0_lat = phi <4 x float> [ zeroinitializer, %step5_update ], [ %pk0_l, %s5_pref_qk ], [ %pk0_l, %s5_pref_w0 ], [ %pk0_l, %s5_pref_gb ]\n\
         \x20 %pref_q1_lat = phi <4 x float> [ zeroinitializer, %step5_update ], [ %pq1_l, %s5_pref_qk ], [ %pq1_l, %s5_pref_w0 ], [ %pq1_l, %s5_pref_gb ]\n\
         \x20 %pref_k1_lat = phi <4 x float> [ zeroinitializer, %step5_update ], [ %pk1_l, %s5_pref_qk ], [ %pk1_l, %s5_pref_w0 ], [ %pk1_l, %s5_pref_gb ]\n\
         \x20 %pref_g_lat = phi float [ 0.0, %step5_update ], [ 0.0, %s5_pref_qk ], [ 0.0, %s5_pref_w0 ], [ %pg_l, %s5_pref_gb ]\n\
         \x20 %pref_b_lat = phi float [ 0.0, %step5_update ], [ 0.0, %s5_pref_qk ], [ 0.0, %s5_pref_w0 ], [ %pb_l, %s5_pref_gb ]\n"
    );
    let _s0_next = emit_mfma_bf16_pair(out, "s5s0", "%kt0_h", "%kt0_l", "%s5_wdh", "%s5_wdl", "%s0_dec");
    let _s1_next = emit_mfma_bf16_pair(out, "s5s1", "%kt1_h", "%kt1_l", "%s5_wdh", "%s5_wdl", "%s1_dec");
    out.push_str(
        "  br label %chunk_latch\n\n\
         chunk_latch:\n",
    );
    emit_gdn_wg_barrier(out);
    out.push_str(
        "  br label %chunk_loop\n\n\
         store_state:\n\
         \x20 %so_p0 = getelementptr inbounds float, ptr addrspace(1) %state_ptr, i64 %st_off0\n\
         \x20 %so_p1 = getelementptr inbounds float, ptr addrspace(1) %state_ptr, i64 %st_off1\n\
         \x20 br i1 %st_aligned16, label %st_st_vec, label %st_st_sca\n\n\
         st_st_vec:\n\
         \x20 store <4 x float> %s0, ptr addrspace(1) %so_p0, align 16\n\
         \x20 store <4 x float> %s1, ptr addrspace(1) %so_p1, align 16\n\
         \x20 ret void\n\n\
         st_st_sca:\n\
         \x20 store <4 x float> %s0, ptr addrspace(1) %so_p0, align 4\n\
         \x20 store <4 x float> %s1, ptr addrspace(1) %so_p1, align 4\n\
         \x20 ret void\n\
         }\n\n",
    );
}

fn emit_gdn_mma_d128_rdna(out: &mut String, attr_idx: u32) {
    const LOG2E_F64: &str = "0x3FF7154760000000";
    const SW16: [(u32, u32); 4] = [(8, 8223), (4, 4127), (2, 2079), (1, 1055)];
    let kname = GGML_GDN_MMA_D128_KERNEL_NAME;
    // Exact FP32 Wave32 fallback: 256 threads = 16 columns x 16 lanes/column, 8 state floats/lane.
    // Shares exact ABI, grid [8, H, n_seqs], and block [256, 1, 1] with CDNA MFMA kernel.
    let _ = writeln!(
        out,
        "define amdgpu_kernel void @{kname}(\
         ptr addrspace(1) noalias readonly %q_ptr, ptr addrspace(1) noalias readonly %k_ptr, \
         ptr addrspace(1) noalias readonly %v_ptr, ptr addrspace(1) noalias readonly %g_ptr, \
         ptr addrspace(1) noalias readonly %beta_ptr, ptr addrspace(1) readonly %curr_state_ptr, \
         ptr addrspace(1) noalias writeonly %dst_ptr, ptr addrspace(1) writeonly %state_ptr, \
         i64 %H, i64 %H_k, i64 %n_tokens, i64 %n_seqs, i64 %rq3, \
         i64 %sq1, i64 %sq2, i64 %sq3, i64 %sv1, i64 %sv2, i64 %sv3, \
         i64 %sb1, i64 %sb2, i64 %sb3, float %scale) #{attr_idx} {{"
    );
    out.push_str(
        "entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %wg_x = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %wg_y = call i32 @llvm.amdgcn.workgroup.id.y()\n\
         \x20 %wg_z = call i32 @llvm.amdgcn.workgroup.id.z()\n\
         \x20 %slice = zext i32 %wg_x to i64\n\
         \x20 %h_idx = zext i32 %wg_y to i64\n\
         \x20 %seq = zext i32 %wg_z to i64\n\
         \x20 %col_in = lshr i32 %tid, 4\n\
         \x20 %col_in64 = zext i32 %col_in to i64\n\
         \x20 %lane_col = and i32 %tid, 15\n\
         \x20 %lane_col64 = zext i32 %lane_col to i64\n\
         \x20 %row8 = shl i64 %lane_col64, 3\n\
         \x20 %row8_hi = add i64 %row8, 4\n\
         \x20 %v0 = shl i64 %slice, 4\n\
         \x20 %col = add i64 %v0, %col_in64\n\
         \x20 %iq1 = urem i64 %h_idx, %H_k\n\
         \x20 %iq3 = udiv i64 %seq, %rq3\n\
         \x20 %sh0 = mul i64 %seq, %H\n\
         \x20 %sh1 = add i64 %sh0, %h_idx\n\
         \x20 %soff = shl i64 %sh1, 14\n\
         \x20 %col_d = shl i64 %col, 7\n\
         \x20 %st_base = add i64 %soff, %col_d\n\
         \x20 %qoff0 = mul i64 %iq3, %sq3\n\
         \x20 %qoff1 = mul i64 %iq1, %sq1\n\
         \x20 %qoff = add i64 %qoff0, %qoff1\n\
         \x20 %voff0 = mul i64 %seq, %sv3\n\
         \x20 %voff1 = mul i64 %h_idx, %sv1\n\
         \x20 %voff2 = add i64 %voff0, %voff1\n\
         \x20 %voff = add i64 %voff2, %col\n\
         \x20 %goff0 = mul i64 %seq, %sb3\n\
         \x20 %goff1 = mul i64 %h_idx, %sb1\n\
         \x20 %goff = add i64 %goff0, %goff1\n\
         \x20 %out_step = shl i64 %H, 7\n\
         \x20 %out_b0 = mul i64 %seq, %n_tokens\n\
         \x20 %out_b1 = mul i64 %out_b0, %H\n\
         \x20 %out_b2 = add i64 %out_b1, %h_idx\n\
         \x20 %out_b3 = shl i64 %out_b2, 7\n\
         \x20 %out_base = add i64 %out_b3, %col\n\
         \x20 %is_l0 = icmp eq i32 %lane_col, 0\n\
         \x20 %si_lo_i = add i64 %st_base, %row8\n\
         \x20 %si_hi_i = add i64 %st_base, %row8_hi\n\
         \x20 %si_lo_p = getelementptr inbounds float, ptr addrspace(1) %curr_state_ptr, i64 %si_lo_i\n\
         \x20 %si_hi_p = getelementptr inbounds float, ptr addrspace(1) %curr_state_ptr, i64 %si_hi_i\n\
         \x20 %si_lo = load <4 x float>, ptr addrspace(1) %si_lo_p, align 4\n\
         \x20 %si_hi = load <4 x float>, ptr addrspace(1) %si_hi_p, align 4\n\
         \x20 br label %r_loop\n\n\
         r_loop:\n\
         \x20 %t = phi i64 [ 0, %entry ], [ %t_next, %r_latch ]\n\
         \x20 %s_lo = phi <4 x float> [ %si_lo, %entry ], [ %sn_lo, %r_latch ]\n\
         \x20 %s_hi = phi <4 x float> [ %si_hi, %entry ], [ %sn_hi, %r_latch ]\n\
         \x20 %ok = icmp slt i64 %t, %n_tokens\n\
         \x20 br i1 %ok, label %r_body, label %r_store\n\n\
         r_body:\n\
         \x20 %t_sq2 = mul i64 %t, %sq2\n\
         \x20 %qk_b = add i64 %qoff, %t_sq2\n\
         \x20 %qk_lo_i = add i64 %qk_b, %row8\n\
         \x20 %qk_hi_i = add i64 %qk_b, %row8_hi\n\
         \x20 %kp_lo = getelementptr inbounds float, ptr addrspace(1) %k_ptr, i64 %qk_lo_i\n\
         \x20 %kp_hi = getelementptr inbounds float, ptr addrspace(1) %k_ptr, i64 %qk_hi_i\n\
         \x20 %k_lo = load <4 x float>, ptr addrspace(1) %kp_lo, align 4\n\
         \x20 %k_hi = load <4 x float>, ptr addrspace(1) %kp_hi, align 4\n\
         \x20 %qp_lo = getelementptr inbounds float, ptr addrspace(1) %q_ptr, i64 %qk_lo_i\n\
         \x20 %qp_hi = getelementptr inbounds float, ptr addrspace(1) %q_ptr, i64 %qk_hi_i\n\
         \x20 %q_lo = load <4 x float>, ptr addrspace(1) %qp_lo, align 4\n\
         \x20 %q_hi = load <4 x float>, ptr addrspace(1) %qp_hi, align 4\n\
         \x20 %t_sv2 = mul i64 %t, %sv2\n\
         \x20 %v_i = add i64 %voff, %t_sv2\n\
         \x20 %vp = getelementptr inbounds float, ptr addrspace(1) %v_ptr, i64 %v_i\n\
         \x20 %v_val = load float, ptr addrspace(1) %vp, align 4\n\
         \x20 %t_sb2 = mul i64 %t, %sb2\n\
         \x20 %gb_i = add i64 %goff, %t_sb2\n\
         \x20 %gp = getelementptr inbounds float, ptr addrspace(1) %g_ptr, i64 %gb_i\n\
         \x20 %g_val = load float, ptr addrspace(1) %gp, align 4\n\
         \x20 %bp = getelementptr inbounds float, ptr addrspace(1) %beta_ptr, i64 %gb_i\n\
         \x20 %b_val = load float, ptr addrspace(1) %bp, align 4\n\
         \x20 %g_l2 = fmul float %g_val, {LOG2E_F64}\n\
         \x20 %dec = call float @llvm.exp2.f32(float %g_l2)\n\
         \x20 %dec0 = insertelement <4 x float> undef, float %dec, i32 0\n\
         \x20 %dec4 = shufflevector <4 x float> %dec0, <4 x float> undef, <4 x i32> zeroinitializer\n\
         \x20 %sd_lo = fmul <4 x float> %s_lo, %dec4\n\
         \x20 %sd_hi = fmul <4 x float> %s_hi, %dec4\n\
         \x20 %kv_lo = fmul <4 x float> %sd_lo, %k_lo\n\
         \x20 %kv_hi = fmul <4 x float> %sd_hi, %k_hi\n\
         \x20 %kv_v = fadd <4 x float> %kv_lo, %kv_hi\n\
         \x20 %kv0 = extractelement <4 x float> %kv_v, i32 0\n\
         \x20 %kv1 = extractelement <4 x float> %kv_v, i32 1\n\
         \x20 %kv2 = extractelement <4 x float> %kv_v, i32 2\n\
         \x20 %kv3 = extractelement <4 x float> %kv_v, i32 3\n\
         \x20 %kv01 = fadd float %kv0, %kv1\n\
         \x20 %kv23 = fadd float %kv2, %kv3\n\
         \x20 %kv_loc = fadd float %kv01, %kv23\n"
        .replace("{LOG2E_F64}", LOG2E_F64)
        .as_str(),
    );
    let kv_sum = emit_swizzle_reduce_f32(out, "gdnmk", "%kv_loc", &SW16, false);
    let _ = write!(
        out,
        "  %diff = fsub float %v_val, {kv_sum}\n\
         \x20 %delta = fmul float %diff, %b_val\n\
         \x20 %del0 = insertelement <4 x float> undef, float %delta, i32 0\n\
         \x20 %del4 = shufflevector <4 x float> %del0, <4 x float> undef, <4 x i32> zeroinitializer\n\
         \x20 %kd_lo = fmul <4 x float> %k_lo, %del4\n\
         \x20 %kd_hi = fmul <4 x float> %k_hi, %del4\n\
         \x20 %sn_lo = fadd <4 x float> %sd_lo, %kd_lo\n\
         \x20 %sn_hi = fadd <4 x float> %sd_hi, %kd_hi\n\
         \x20 %qo_lo = fmul <4 x float> %sn_lo, %q_lo\n\
         \x20 %qo_hi = fmul <4 x float> %sn_hi, %q_hi\n\
         \x20 %qo_v = fadd <4 x float> %qo_lo, %qo_hi\n\
         \x20 %qo0 = extractelement <4 x float> %qo_v, i32 0\n\
         \x20 %qo1 = extractelement <4 x float> %qo_v, i32 1\n\
         \x20 %qo2 = extractelement <4 x float> %qo_v, i32 2\n\
         \x20 %qo3 = extractelement <4 x float> %qo_v, i32 3\n\
         \x20 %qo01 = fadd float %qo0, %qo1\n\
         \x20 %qo23 = fadd float %qo2, %qo3\n\
         \x20 %qo_loc = fadd float %qo01, %qo23\n"
    );
    let qo_sum = emit_swizzle_reduce_f32(out, "gdnmq", "%qo_loc", &SW16, false);
    let _ = write!(
        out,
        "  br i1 %is_l0, label %r_out, label %r_latch\n\n\
         r_out:\n\
         \x20 %o_sc = fmul float {qo_sum}, %scale\n\
         \x20 %t_ost = mul i64 %t, %out_step\n\
         \x20 %o_i = add i64 %out_base, %t_ost\n\
         \x20 %op = getelementptr inbounds float, ptr addrspace(1) %dst_ptr, i64 %o_i\n\
         \x20 store float %o_sc, ptr addrspace(1) %op, align 4\n\
         \x20 br label %r_latch\n\n\
         r_latch:\n\
         \x20 %t_next = add i64 %t, 1\n\
         \x20 br label %r_loop\n\n\
         r_store:\n\
         \x20 %so_lo_p = getelementptr inbounds float, ptr addrspace(1) %state_ptr, i64 %si_lo_i\n\
         \x20 %so_hi_p = getelementptr inbounds float, ptr addrspace(1) %state_ptr, i64 %si_hi_i\n\
         \x20 store <4 x float> %s_lo, ptr addrspace(1) %so_lo_p, align 4\n\
         \x20 store <4 x float> %s_hi, ptr addrspace(1) %so_hi_p, align 4\n\
         \x20 ret void\n\
         }}\n\n"
    );
}

fn emit_gdn_mma_d128_kernel(out: &mut String, target: IsaTarget, attr_idx: u32) {
    if target.is_cdna() {
        emit_gdn_mma_d128_cdna(out, attr_idx);
    } else {
        emit_gdn_mma_d128_rdna(out, attr_idx);
    }
}

fn emit_gdn_f32_d128_kernel(out: &mut String, attr_idx: u32) {
    const LOG2E_F64: &str = "0x3FF7154760000000";
    const LN2_F64: &str = "0x3FE62E4300000000";
    const SW16: [(u32, u32); 4] = [(8, 8223), (4, 4127), (2, 2079), (1, 1055)];
    let kname = GGML_GDN_F32_D128_KERNEL_NAME;
    let _ = writeln!(
        out,
        "define amdgpu_kernel void @{kname}(\
         ptr addrspace(1) noalias readonly %q_ptr, ptr addrspace(1) noalias readonly %k_ptr, \
         ptr addrspace(1) noalias readonly %v_ptr, ptr addrspace(1) noalias readonly %g_ptr, \
         ptr addrspace(1) noalias readonly %beta_ptr, ptr addrspace(1) readonly %curr_state_ptr, \
         ptr addrspace(1) noalias writeonly %dst_ptr, ptr addrspace(1) writeonly %state_ptr, \
         ptr addrspace(1) noalias readonly %dt_ptr, ptr addrspace(1) noalias readonly %a_ptr, \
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
         \x20 %row8 = shl i64 %lane_col64, 3\n\
         \x20 %row8_hi = add i64 %row8, 4\n\
         \x20 %bz4 = shl i64 %bz, 2\n\
         \x20 %col = add i64 %bz4, %col_wg64\n\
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
         \x20 %has_pro = icmp ne i32 %pro_bit, 0\n\
         \x20 %si_i_lo = add i64 %state_base, %row8\n\
         \x20 %si_p_lo = getelementptr inbounds float, ptr addrspace(1) %curr_state_ptr, i64 %si_i_lo\n\
         \x20 %si_v_lo = load <4 x float>, ptr addrspace(1) %si_p_lo, align 4\n\
         \x20 %si_i_hi = add i64 %state_base, %row8_hi\n\
         \x20 %si_p_hi = getelementptr inbounds float, ptr addrspace(1) %curr_state_ptr, i64 %si_i_hi\n\
         \x20 %si_v_hi = load <4 x float>, ptr addrspace(1) %si_p_hi, align 4\n\
         \x20 %s_init_0 = extractelement <4 x float> %si_v_lo, i32 0\n\
         \x20 %s_init_1 = extractelement <4 x float> %si_v_lo, i32 1\n\
         \x20 %s_init_2 = extractelement <4 x float> %si_v_lo, i32 2\n\
         \x20 %s_init_3 = extractelement <4 x float> %si_v_lo, i32 3\n\
         \x20 %s_init_4 = extractelement <4 x float> %si_v_hi, i32 0\n\
         \x20 %s_init_5 = extractelement <4 x float> %si_v_hi, i32 1\n\
         \x20 %s_init_6 = extractelement <4 x float> %si_v_hi, i32 2\n\
         \x20 %s_init_7 = extractelement <4 x float> %si_v_hi, i32 3\n\
         \x20 br i1 %has_pro, label %entry_pro_ld, label %gdn_pre_loop\n\n\
         entry_pro_ld:\n\
         \x20 %dt_p = getelementptr inbounds float, ptr addrspace(1) %dt_ptr, i64 %h_idx\n\
         \x20 %dt_ld = load float, ptr addrspace(1) %dt_p, align 4\n\
         \x20 %a_p = getelementptr inbounds float, ptr addrspace(1) %a_ptr, i64 %h_idx\n\
         \x20 %a_ld = load float, ptr addrspace(1) %a_p, align 4\n\
         \x20 br label %gdn_pre_loop\n\n\
         gdn_pre_loop:\n\
         \x20 %dt_v = phi float [ 0.0, %entry ], [ %dt_ld, %entry_pro_ld ]\n\
         \x20 %a_v = phi float [ 0.0, %entry ], [ %a_ld, %entry_pro_ld ]\n\
         \x20 br label %gdn_loop\n\n\
         gdn_loop:\n\
         \x20 %t = phi i64 [ 0, %gdn_pre_loop ], [ %t_next, %gdn_iter_end ]\n",
    );
    for r in 0..8 {
        let _ = writeln!(
            out,
            "  %s_{r} = phi float [ %s_init_{r}, %gdn_pre_loop ], [ %s_next_{r}, %gdn_iter_end ]"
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
         \x20 %v_col = load float, ptr addrspace(1) %v_p, align 4\n\
         \x20 %qk_i_lo = add i64 %qk_off, %row8\n\
         \x20 %qk_i_hi = add i64 %qk_off, %row8_hi\n\
         \x20 %kp_lo = getelementptr inbounds float, ptr addrspace(1) %k_ptr, i64 %qk_i_lo\n\
         \x20 %kp_hi = getelementptr inbounds float, ptr addrspace(1) %k_ptr, i64 %qk_i_hi\n\
         \x20 %kv_lo = load <4 x float>, ptr addrspace(1) %kp_lo, align 4\n\
         \x20 %kv_hi = load <4 x float>, ptr addrspace(1) %kp_hi, align 4\n\
         \x20 %qp_lo = getelementptr inbounds float, ptr addrspace(1) %q_ptr, i64 %qk_i_lo\n\
         \x20 %qp_hi = getelementptr inbounds float, ptr addrspace(1) %q_ptr, i64 %qk_i_hi\n\
         \x20 %qv_lo = load <4 x float>, ptr addrspace(1) %qp_lo, align 4\n\
         \x20 %qv_hi = load <4 x float>, ptr addrspace(1) %qp_hi, align 4\n\
         \x20 %kr_raw_0 = extractelement <4 x float> %kv_lo, i32 0\n\
         \x20 %kr_raw_1 = extractelement <4 x float> %kv_lo, i32 1\n\
         \x20 %kr_raw_2 = extractelement <4 x float> %kv_lo, i32 2\n\
         \x20 %kr_raw_3 = extractelement <4 x float> %kv_lo, i32 3\n\
         \x20 %kr_raw_4 = extractelement <4 x float> %kv_hi, i32 0\n\
         \x20 %kr_raw_5 = extractelement <4 x float> %kv_hi, i32 1\n\
         \x20 %kr_raw_6 = extractelement <4 x float> %kv_hi, i32 2\n\
         \x20 %kr_raw_7 = extractelement <4 x float> %kv_hi, i32 3\n\
         \x20 %qr_raw_0 = extractelement <4 x float> %qv_lo, i32 0\n\
         \x20 %qr_raw_1 = extractelement <4 x float> %qv_lo, i32 1\n\
         \x20 %qr_raw_2 = extractelement <4 x float> %qv_lo, i32 2\n\
         \x20 %qr_raw_3 = extractelement <4 x float> %qv_lo, i32 3\n\
         \x20 %qr_raw_4 = extractelement <4 x float> %qv_hi, i32 0\n\
         \x20 %qr_raw_5 = extractelement <4 x float> %qv_hi, i32 1\n\
         \x20 %qr_raw_6 = extractelement <4 x float> %qv_hi, i32 2\n\
         \x20 %qr_raw_7 = extractelement <4 x float> %qv_hi, i32 3\n\
         \x20 br i1 %has_pro, label %gdn_pro, label %gdn_post_pro\n\n\
         gdn_pro:\n\
         \x20 %k_sq_lo = fmul <4 x float> %kv_lo, %kv_lo\n\
         \x20 %k_sq_hi = fmul <4 x float> %kv_hi, %kv_hi\n\
         \x20 %k_sq_v = fadd <4 x float> %k_sq_lo, %k_sq_hi\n\
         \x20 %ks0 = extractelement <4 x float> %k_sq_v, i32 0\n\
         \x20 %ks1 = extractelement <4 x float> %k_sq_v, i32 1\n\
         \x20 %ks2 = extractelement <4 x float> %k_sq_v, i32 2\n\
         \x20 %ks3 = extractelement <4 x float> %k_sq_v, i32 3\n\
         \x20 %ks01 = fadd float %ks0, %ks1\n\
         \x20 %ks23 = fadd float %ks2, %ks3\n\
         \x20 %ksq_loc = fadd float %ks01, %ks23\n",
    );
    let ksum = emit_swizzle_reduce_f32(out, "gdn_ksq", "%ksq_loc", &SW16, false);
    out.push_str(
        "  %q_sq_lo = fmul <4 x float> %qv_lo, %qv_lo\n\
         \x20 %q_sq_hi = fmul <4 x float> %qv_hi, %qv_hi\n\
         \x20 %q_sq_v = fadd <4 x float> %q_sq_lo, %q_sq_hi\n\
         \x20 %qs0 = extractelement <4 x float> %q_sq_v, i32 0\n\
         \x20 %qs1 = extractelement <4 x float> %q_sq_v, i32 1\n\
         \x20 %qs2 = extractelement <4 x float> %q_sq_v, i32 2\n\
         \x20 %qs3 = extractelement <4 x float> %q_sq_v, i32 3\n\
         \x20 %qs01 = fadd float %qs0, %qs1\n\
         \x20 %qs23 = fadd float %qs2, %qs3\n\
         \x20 %qsq_loc = fadd float %qs01, %qs23\n",
    );
    let qsum = emit_swizzle_reduce_f32(out, "gdn_qsq", "%qsq_loc", &SW16, false);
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
         gdn_store:\n\
         \x20 %so_v0 = insertelement <4 x float> poison, float %s_0, i32 0\n\
         \x20 %so_v1 = insertelement <4 x float> %so_v0, float %s_1, i32 1\n\
         \x20 %so_v2 = insertelement <4 x float> %so_v1, float %s_2, i32 2\n\
         \x20 %so_v3 = insertelement <4 x float> %so_v2, float %s_3, i32 3\n\
         \x20 %so_v4 = insertelement <4 x float> poison, float %s_4, i32 0\n\
         \x20 %so_v5 = insertelement <4 x float> %so_v4, float %s_5, i32 1\n\
         \x20 %so_v6 = insertelement <4 x float> %so_v5, float %s_6, i32 2\n\
         \x20 %so_v7 = insertelement <4 x float> %so_v6, float %s_7, i32 3\n\
         \x20 %so_p_lo = getelementptr inbounds float, ptr addrspace(1) %state_ptr, i64 %si_i_lo\n\
         \x20 %so_p_hi = getelementptr inbounds float, ptr addrspace(1) %state_ptr, i64 %si_i_hi\n\
         \x20 store <4 x float> %so_v3, ptr addrspace(1) %so_p_lo, align 4\n\
         \x20 store <4 x float> %so_v7, ptr addrspace(1) %so_p_hi, align 4\n\
         \x20 br label %exit\n\n\
         exit:\n\
         \x20 ret void\n\
         }}\n\n"
    );
}

fn emit_concat_non_cont_u32_kernel(out: &mut String, attr_idx: u32) {
    let kname = GGML_CONCAT_NON_CONT_U32_KERNEL_NAME;
    let _ = writeln!(
        out,
        "define amdgpu_kernel void @{kname}(\
         ptr addrspace(1) noalias readonly %src0_ptr, ptr addrspace(1) noalias readonly %src1_ptr, \
         ptr addrspace(1) noalias writeonly %dst_ptr, \
         i64 %nb01, i64 %nb02, i64 %nb03, i64 %nb11, i64 %nb12, i64 %nb13, \
         i64 %nb1, i64 %nb2, i64 %nb3, \
         i32 %ne00, i32 %ne10, i32 %ne0, i32 %ne1, i32 %ne2, i32 %ne3, \
         i32 %n_rows, i32 %lanes_per_row, i32 %rows_per_wg, i32 %lane_shift, i32 %lane_mask, i32 %use_vec4) #{attr_idx} {{"
    );
    out.push_str(
        "entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %wg_x = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %row_wg = lshr i32 %tid, %lane_shift\n\
         \x20 %lane = and i32 %tid, %lane_mask\n\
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
         \x20 %vec_ok = icmp ne i32 %use_vec4, 0\n\
         \x20 br i1 %vec_ok, label %p0_vloop, label %u32_loop_ent\n\n\
         u32_loop_ent:\n\
         \x20 br label %u32_loop\n\n\
         u32_loop:\n\
         \x20 %i0 = phi i32 [ %lane, %u32_loop_ent ], [ %i0_n, %u32_wr ]\n\
         \x20 %i0_ok = icmp ult i32 %i0, %ne0\n\
         \x20 br i1 %i0_ok, label %u32_body, label %exit\n\n\
         u32_body:\n\
         \x20 %in_s0 = icmp ult i32 %i0, %ne00\n\
         \x20 br i1 %in_s0, label %u32_s0, label %u32_s1\n\n\
         u32_s0:\n\
         \x20 %i0_64a = zext i32 %i0 to i64\n\
         \x20 %s0p = getelementptr inbounds i32, ptr addrspace(1) %p_s0, i64 %i0_64a\n\
         \x20 %v_s0 = load i32, ptr addrspace(1) %s0p, align 4\n\
         \x20 br label %u32_wr\n\n\
         u32_s1:\n\
         \x20 %j1 = sub i32 %i0, %ne00\n\
         \x20 %j1_64 = zext i32 %j1 to i64\n\
         \x20 %s1p = getelementptr inbounds i32, ptr addrspace(1) %p_s1, i64 %j1_64\n\
         \x20 %v_s1 = load i32, ptr addrspace(1) %s1p, align 4\n\
         \x20 br label %u32_wr\n\n\
         u32_wr:\n\
         \x20 %val_u = phi i32 [ %v_s0, %u32_s0 ], [ %v_s1, %u32_s1 ]\n\
         \x20 %i0_64b = zext i32 %i0 to i64\n\
         \x20 %dp = getelementptr inbounds i32, ptr addrspace(1) %p_dst0, i64 %i0_64b\n\
         \x20 store i32 %val_u, ptr addrspace(1) %dp, align 4\n\
         \x20 %i0_n = add i32 %i0, %lanes_per_row\n\
         \x20 br label %u32_loop\n\n\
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

fn emit_concat_non_cont_u32_t0_kernel(out: &mut String, attr_idx: u32) {
    let kname = GGML_CONCAT_NON_CONT_U32_T0_KERNEL_NAME;
    // Padded 32x33 u32 LDS tile (4224 B): bank-conflict-free transpose across 32 LDS banks.
    let _ = writeln!(
        out,
        "@{kname}.lds = internal unnamed_addr addrspace(3) global [1056 x i32] poison, align 4\n\n\
         define amdgpu_kernel void @{kname}(\
         ptr addrspace(1) readonly %src0_ptr, ptr addrspace(1) readonly %src1_ptr, \
         ptr addrspace(1) writeonly %dst_ptr, \
         i64 %nb01, i64 %nb02, i64 %nb03, i64 %nb10, i64 %nb12, i64 %nb13, \
         i64 %nb1, i64 %nb2, i64 %nb3, \
         i32 %ne00, i32 %ne10, i32 %ne0, i32 %ne1, i32 %ne2, i32 %ne3) #{attr_idx} {{"
    );
    out.push_str(
        "entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %wg_x = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %wg_y = call i32 @llvm.amdgcn.workgroup.id.y()\n\
         \x20 %wg_z = call i32 @llvm.amdgcn.workgroup.id.z()\n\
         \x20 %tx = and i32 %tid, 31\n\
         \x20 %ty = lshr i32 %tid, 5\n\
         \x20 %col_base = shl i32 %wg_x, 5\n\
         \x20 %row_base = shl i32 %wg_y, 5\n\
         \x20 %ne2_1 = icmp eq i32 %ne2, 1\n\
         \x20 %ne3_1 = icmp eq i32 %ne3, 1\n\
         \x20 %is_2d = and i1 %ne2_1, %ne3_1\n\
         \x20 br i1 %is_2d, label %slice_2d, label %slice_4d\n\n\
         slice_2d:\n\
         \x20 br label %slice_mrg\n\n\
         slice_4d:\n\
         \x20 %i2_4 = urem i32 %wg_z, %ne2\n\
         \x20 %i3_4 = udiv i32 %wg_z, %ne2\n\
         \x20 br label %slice_mrg\n\n\
         slice_mrg:\n\
         \x20 %i2 = phi i32 [ 0, %slice_2d ], [ %i2_4, %slice_4d ]\n\
         \x20 %i3 = phi i32 [ 0, %slice_2d ], [ %i3_4, %slice_4d ]\n\
         \x20 %i2_64 = zext i32 %i2 to i64\n\
         \x20 %i3_64 = zext i32 %i3 to i64\n\
         \x20 %s0_o2 = mul i64 %i2_64, %nb02\n\
         \x20 %s0_o3 = mul i64 %i3_64, %nb03\n\
         \x20 %s0_off = add i64 %s0_o2, %s0_o3\n\
         \x20 %p_s0_sl = getelementptr inbounds i8, ptr addrspace(1) %src0_ptr, i64 %s0_off\n\
         \x20 %s1_o2 = mul i64 %i2_64, %nb12\n\
         \x20 %s1_o3 = mul i64 %i3_64, %nb13\n\
         \x20 %s1_off = add i64 %s1_o2, %s1_o3\n\
         \x20 %p_s1_sl = getelementptr inbounds i8, ptr addrspace(1) %src1_ptr, i64 %s1_off\n\
         \x20 %d_o2 = mul i64 %i2_64, %nb2\n\
         \x20 %d_o3 = mul i64 %i3_64, %nb3\n\
         \x20 %d_off = add i64 %d_o2, %d_o3\n\
         \x20 %p_dst_sl = getelementptr inbounds i8, ptr addrspace(1) %dst_ptr, i64 %d_off\n\
         \x20 %ne00_64 = zext i32 %ne00 to i64\n\
         \x20 %ne00_b = shl i64 %ne00_64, 2\n\
         \x20 %p_dst_s1 = getelementptr inbounds i8, ptr addrspace(1) %p_dst_sl, i64 %ne00_b\n\
         \x20 %s1_row = add i32 %row_base, %tx\n\
         \x20 %s1_row_ok = icmp ult i32 %s1_row, %ne1\n\
         \x20 %s1_row64 = zext i32 %s1_row to i64\n\
         \x20 %s1_row_b = shl i64 %s1_row64, 2\n\
         \x20 %p_s1_row = getelementptr inbounds i8, ptr addrspace(1) %p_s1_sl, i64 %s1_row_b\n\
         \x20 br i1 %s1_row_ok, label %ld_0, label %sync\n\n",
    );
    // Phase 1: coalesced reads from src1 along i1 (nb11 == 4) into lds[tile_c * 33 + tx].
    for k in 0..4u32 {
        let s = k * 8;
        let next_lbl = if k == 3 {
            "sync".to_owned()
        } else {
            format!("ld_{}", k + 1)
        };
        let _ = write!(
            out,
            "ld_{k}:\n\
             \x20 %lc_{k} = add i32 %ty, {s}\n\
             \x20 %scol_{k} = add i32 %col_base, %lc_{k}\n\
             \x20 %scol_ok_{k} = icmp ult i32 %scol_{k}, %ne10\n\
             \x20 br i1 %scol_ok_{k}, label %ld_b_{k}, label %sync\n\n\
             ld_b_{k}:\n\
             \x20 %scol64_{k} = zext i32 %scol_{k} to i64\n\
             \x20 %scol_b_{k} = mul i64 %scol64_{k}, %nb10\n\
             \x20 %s1p_{k} = getelementptr inbounds i8, ptr addrspace(1) %p_s1_row, i64 %scol_b_{k}\n\
             \x20 %s1v_{k} = load i32, ptr addrspace(1) %s1p_{k}, align 4\n\
             \x20 %lw_row_{k} = mul i32 %lc_{k}, 33\n\
             \x20 %lw_idx_{k} = add i32 %lw_row_{k}, %tx\n\
             \x20 %lwp_{k} = getelementptr inbounds i32, ptr addrspace(3) @{kname}.lds, i32 %lw_idx_{k}\n\
             \x20 store i32 %s1v_{k}, ptr addrspace(3) %lwp_{k}, align 4\n\
             \x20 br label %{next_lbl}\n\n"
        );
    }
    // Unconditional barrier executed by all 256 threads in the workgroup.
    out.push_str(
        "sync:\n\
         \x20 call void @llvm.amdgcn.s.barrier()\n\
         \x20 %d_col = add i32 %col_base, %tx\n\
         \x20 %d_col_ok = icmp ult i32 %d_col, %ne10\n\
         \x20 %d_col64 = zext i32 %d_col to i64\n\
         \x20 %d_col_b = shl i64 %d_col64, 2\n\
         \x20 %p_dst_col = getelementptr inbounds i8, ptr addrspace(1) %p_dst_s1, i64 %d_col_b\n\
         \x20 %lr_base = mul i32 %tx, 33\n\
         \x20 br i1 %d_col_ok, label %st_0, label %pfx_chk\n\n",
    );
    // Phase 2: transposed reads from lds[tx * 33 + tile_r] and coalesced stores to dst along i0.
    for k in 0..4u32 {
        let s = k * 8;
        let next_lbl = if k == 3 {
            "pfx_chk".to_owned()
        } else {
            format!("st_{}", k + 1)
        };
        let _ = write!(
            out,
            "st_{k}:\n\
             \x20 %lr_{k} = add i32 %ty, {s}\n\
             \x20 %drow_{k} = add i32 %row_base, %lr_{k}\n\
             \x20 %drow_ok_{k} = icmp ult i32 %drow_{k}, %ne1\n\
             \x20 br i1 %drow_ok_{k}, label %st_b_{k}, label %pfx_chk\n\n\
             st_b_{k}:\n\
             \x20 %lr_idx_{k} = add i32 %lr_base, %lr_{k}\n\
             \x20 %lrp_{k} = getelementptr inbounds i32, ptr addrspace(3) @{kname}.lds, i32 %lr_idx_{k}\n\
             \x20 %val_{k} = load i32, ptr addrspace(3) %lrp_{k}, align 4\n\
             \x20 %drow64_{k} = zext i32 %drow_{k} to i64\n\
             \x20 %drow_b_{k} = mul i64 %drow64_{k}, %nb1\n\
             \x20 %dp_{k} = getelementptr inbounds i8, ptr addrspace(1) %p_dst_col, i64 %drow_b_{k}\n\
             \x20 store i32 %val_{k}, ptr addrspace(1) %dp_{k}, align 4\n\
             \x20 br label %{next_lbl}\n\n"
        );
    }
    // Phase 3: prefix copy from src0 -> dst[0..ne00) executed only by tile_x == 0 CTAs.
    out.push_str(
        "pfx_chk:\n\
         \x20 %is_wg0 = icmp eq i32 %wg_x, 0\n\
         \x20 %has_p0 = icmp ne i32 %ne00, 0\n\
         \x20 %do_pfx = and i1 %is_wg0, %has_p0\n\
         \x20 br i1 %do_pfx, label %pfx_0, label %exit\n\n",
    );
    for k in 0..4u32 {
        let s = k * 8;
        let next_lbl = if k == 3 {
            "exit".to_owned()
        } else {
            format!("pfx_{}", k + 1)
        };
        let _ = write!(
            out,
            "pfx_{k}:\n\
             \x20 %pr_{k} = add i32 %ty, {s}\n\
             \x20 %prow_{k} = add i32 %row_base, %pr_{k}\n\
             \x20 %prow_ok_{k} = icmp ult i32 %prow_{k}, %ne1\n\
             \x20 br i1 %prow_ok_{k}, label %pfx_r_{k}, label %exit\n\n\
             pfx_r_{k}:\n\
             \x20 %prow64_{k} = zext i32 %prow_{k} to i64\n\
             \x20 %ps0_rb_{k} = mul i64 %prow64_{k}, %nb01\n\
             \x20 %ps0_rp_{k} = getelementptr inbounds i8, ptr addrspace(1) %p_s0_sl, i64 %ps0_rb_{k}\n\
             \x20 %pd_rb_{k} = mul i64 %prow64_{k}, %nb1\n\
             \x20 %pd_rp_{k} = getelementptr inbounds i8, ptr addrspace(1) %p_dst_sl, i64 %pd_rb_{k}\n\
             \x20 br label %pfx_l_{k}\n\n\
             pfx_l_{k}:\n\
             \x20 %p0_{k} = phi i32 [ %tx, %pfx_r_{k} ], [ %p0_n_{k}, %pfx_b_{k} ]\n\
             \x20 %p0_ok_{k} = icmp ult i32 %p0_{k}, %ne00\n\
             \x20 br i1 %p0_ok_{k}, label %pfx_b_{k}, label %{next_lbl}\n\n\
             pfx_b_{k}:\n\
             \x20 %p0_64_{k} = zext i32 %p0_{k} to i64\n\
             \x20 %p0_b_{k} = shl i64 %p0_64_{k}, 2\n\
             \x20 %ps0p_{k} = getelementptr inbounds i8, ptr addrspace(1) %ps0_rp_{k}, i64 %p0_b_{k}\n\
             \x20 %pv_{k} = load i32, ptr addrspace(1) %ps0p_{k}, align 4\n\
             \x20 %pdp_{k} = getelementptr inbounds i8, ptr addrspace(1) %pd_rp_{k}, i64 %p0_b_{k}\n\
             \x20 store i32 %pv_{k}, ptr addrspace(1) %pdp_{k}, align 4\n\
             \x20 %p0_n_{k} = add i32 %p0_{k}, 32\n\
             \x20 br label %pfx_l_{k}\n\n"
        );
    }
    out.push_str(
        "exit:\n\
         \x20 ret void\n\
         }\n\n",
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

fn emit_dequant_k_f16_kernel(out: &mut String, attr_id: u32, is_q5k: bool) {
    let kname = if is_q5k {
        GGML_DEQUANT_Q5_K_F16_KERNEL_NAME
    } else {
        GGML_DEQUANT_Q4_K_F16_KERNEL_NAME
    };
    let blk_bytes: u64 = if is_q5k { 176 } else { 144 };
    let qs_off: u64 = if is_q5k { 48 } else { 16 };
    let _ = write!(
        out,
        "define amdgpu_kernel void @{kname}(ptr addrspace(1) noalias readonly %vx_ptr, ptr addrspace(1) noalias writeonly %y_ptr, i32 %nb, i32 %_pad) #{attr_id} {{\n\
         entry:\n\
         \x20 %raw_tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %wg_x = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %wave_id = lshr i32 %raw_tid, 6\n\
         \x20 %tid = and i32 %raw_tid, 63\n\
         \x20 %wg16 = shl i32 %wg_x, 4\n\
         \x20 %base_ib = add i32 %wg16, %wave_id\n\
         \x20 %il = lshr i32 %tid, 4\n\
         \x20 %ir = and i32 %tid, 15\n\
         \x20 %is = shl i32 %il, 1\n\
         \x20 %il32 = mul i32 %il, 32\n\
         \x20 %ir2 = shl i32 %ir, 1\n\
         \x20 %ql_rel = add i32 %il32, %ir2\n\
         \x20 %ql_rel64 = zext i32 %ql_rel to i64\n\
         \x20 %ir2_64 = zext i32 %ir2 to i64\n\
         \x20 %il64 = shl i32 %il, 6\n\
         \x20 %y_rel = add i32 %il64, %ir2\n\
         \x20 %y_rel64 = zext i32 %y_rel to i64\n\
         \x20 %is64 = zext i32 %is to i64\n\
         \x20 %il_ge2 = icmp uge i32 %il, 2\n\
         \x20 %hm = shl i32 1, %is\n\
         \x20 %hm2 = shl i32 %hm, 1\n\
         \x20 br label %blk_loop\n\n\
         blk_loop:\n\
         \x20 %k = phi i32 [ 0, %entry ], [ %k_next, %blk_latch ]\n\
         \x20 %k4 = shl i32 %k, 2\n\
         \x20 %ib = add i32 %base_ib, %k4\n\
         \x20 %ib_ok = icmp ult i32 %ib, %nb\n\
         \x20 br i1 %ib_ok, label %blk_body, label %exit\n\n\
         blk_body:\n\
         \x20 %ib64 = zext i32 %ib to i64\n\
         \x20 %blk_off = mul i64 %ib64, {blk_bytes}\n\
         \x20 %dm_p = getelementptr inbounds i8, ptr addrspace(1) %vx_ptr, i64 %blk_off\n\
         \x20 %dm = load <2 x half>, ptr addrspace(1) %dm_p, align 2\n\
         \x20 %dall_h = extractelement <2 x half> %dm, i32 0\n\
         \x20 %dmin_h = extractelement <2 x half> %dm, i32 1\n\
         \x20 %dall = fpext half %dall_h to float\n\
         \x20 %dmin = fpext half %dmin_h to float\n\
         \x20 %sc_base = add i64 %blk_off, 4\n\
         \x20 br i1 %il_ge2, label %sc_hi, label %sc_lo\n\n\
         sc_lo:\n\
         \x20 %i0_lo = add i64 %sc_base, %is64\n\
         \x20 %i1_lo = add i64 %i0_lo, 1\n\
         \x20 %i4_lo = add i64 %i0_lo, 4\n\
         \x20 %i5_lo = add i64 %i0_lo, 5\n\
         \x20 %p0_lo = getelementptr inbounds i8, ptr addrspace(1) %vx_ptr, i64 %i0_lo\n\
         \x20 %p1_lo = getelementptr inbounds i8, ptr addrspace(1) %vx_ptr, i64 %i1_lo\n\
         \x20 %p4_lo = getelementptr inbounds i8, ptr addrspace(1) %vx_ptr, i64 %i4_lo\n\
         \x20 %p5_lo = getelementptr inbounds i8, ptr addrspace(1) %vx_ptr, i64 %i5_lo\n\
         \x20 %b0_lo = load i8, ptr addrspace(1) %p0_lo, align 1\n\
         \x20 %b1_lo = load i8, ptr addrspace(1) %p1_lo, align 1\n\
         \x20 %b4_lo = load i8, ptr addrspace(1) %p4_lo, align 1\n\
         \x20 %b5_lo = load i8, ptr addrspace(1) %p5_lo, align 1\n\
         \x20 %u0_lo = zext i8 %b0_lo to i32\n\
         \x20 %u1_lo = zext i8 %b1_lo to i32\n\
         \x20 %u4_lo = zext i8 %b4_lo to i32\n\
         \x20 %u5_lo = zext i8 %b5_lo to i32\n\
         \x20 %sc1_lo = and i32 %u0_lo, 63\n\
         \x20 %m1_lo = and i32 %u4_lo, 63\n\
         \x20 %sc2_lo = and i32 %u1_lo, 63\n\
         \x20 %m2_lo = and i32 %u5_lo, 63\n\
         \x20 br label %dequant\n\n\
         sc_hi:\n\
         \x20 %i_m4 = add i64 %sc_base, %is64\n\
         \x20 %i_s_m4 = sub i64 %i_m4, 4\n\
         \x20 %i_s_m3 = sub i64 %i_m4, 3\n\
         \x20 %i_s_0 = add i64 %sc_base, %is64\n\
         \x20 %i_s_1 = add i64 %i_s_0, 1\n\
         \x20 %i_s_4 = add i64 %i_s_0, 4\n\
         \x20 %i_s_5 = add i64 %i_s_0, 5\n\
         \x20 %pm4 = getelementptr inbounds i8, ptr addrspace(1) %vx_ptr, i64 %i_s_m4\n\
         \x20 %pm3 = getelementptr inbounds i8, ptr addrspace(1) %vx_ptr, i64 %i_s_m3\n\
         \x20 %p0_hi = getelementptr inbounds i8, ptr addrspace(1) %vx_ptr, i64 %i_s_0\n\
         \x20 %p1_hi = getelementptr inbounds i8, ptr addrspace(1) %vx_ptr, i64 %i_s_1\n\
         \x20 %p4_hi = getelementptr inbounds i8, ptr addrspace(1) %vx_ptr, i64 %i_s_4\n\
         \x20 %p5_hi = getelementptr inbounds i8, ptr addrspace(1) %vx_ptr, i64 %i_s_5\n\
         \x20 %bm4 = load i8, ptr addrspace(1) %pm4, align 1\n\
         \x20 %bm3 = load i8, ptr addrspace(1) %pm3, align 1\n\
         \x20 %b0_hi = load i8, ptr addrspace(1) %p0_hi, align 1\n\
         \x20 %b1_hi = load i8, ptr addrspace(1) %p1_hi, align 1\n\
         \x20 %b4_hi = load i8, ptr addrspace(1) %p4_hi, align 1\n\
         \x20 %b5_hi = load i8, ptr addrspace(1) %p5_hi, align 1\n\
         \x20 %um4 = zext i8 %bm4 to i32\n\
         \x20 %um3 = zext i8 %bm3 to i32\n\
         \x20 %u0_hi = zext i8 %b0_hi to i32\n\
         \x20 %u1_hi = zext i8 %b1_hi to i32\n\
         \x20 %u4_hi = zext i8 %b4_hi to i32\n\
         \x20 %u5_hi = zext i8 %b5_hi to i32\n\
         \x20 %u4_hi_lo = and i32 %u4_hi, 15\n\
         \x20 %um4_top = lshr i32 %um4, 6\n\
         \x20 %um4_s4 = shl i32 %um4_top, 4\n\
         \x20 %sc1_hi = or i32 %u4_hi_lo, %um4_s4\n\
         \x20 %u4_hi_hi = lshr i32 %u4_hi, 4\n\
         \x20 %u0_top = lshr i32 %u0_hi, 6\n\
         \x20 %u0_s4 = shl i32 %u0_top, 4\n\
         \x20 %m1_hi = or i32 %u4_hi_hi, %u0_s4\n\
         \x20 %u5_hi_lo = and i32 %u5_hi, 15\n\
         \x20 %um3_top = lshr i32 %um3, 6\n\
         \x20 %um3_s4 = shl i32 %um3_top, 4\n\
         \x20 %sc2_hi = or i32 %u5_hi_lo, %um3_s4\n\
         \x20 %u5_hi_hi = lshr i32 %u5_hi, 4\n\
         \x20 %u1_top = lshr i32 %u1_hi, 6\n\
         \x20 %u1_s4 = shl i32 %u1_top, 4\n\
         \x20 %m2_hi = or i32 %u5_hi_hi, %u1_s4\n\
         \x20 br label %dequant\n\n\
         dequant:\n\
         \x20 %sc1_i = phi i32 [ %sc1_lo, %sc_lo ], [ %sc1_hi, %sc_hi ]\n\
         \x20 %mn1_i = phi i32 [ %m1_lo, %sc_lo ], [ %m1_hi, %sc_hi ]\n\
         \x20 %sc2_i = phi i32 [ %sc2_lo, %sc_lo ], [ %sc2_hi, %sc_hi ]\n\
         \x20 %mn2_i = phi i32 [ %m2_lo, %sc_lo ], [ %m2_hi, %sc_hi ]\n\
         \x20 %sc1_f = uitofp i32 %sc1_i to float\n\
         \x20 %mn1_f = uitofp i32 %mn1_i to float\n\
         \x20 %sc2_f = uitofp i32 %sc2_i to float\n\
         \x20 %mn2_f = uitofp i32 %mn2_i to float\n\
         \x20 %d1 = fmul float %dall, %sc1_f\n\
         \x20 %m1 = fmul float %dmin, %mn1_f\n\
         \x20 %d2 = fmul float %dall, %sc2_f\n\
         \x20 %m2 = fmul float %dmin, %mn2_f\n\
         \x20 %ql_off0 = add i64 %blk_off, {qs_off}\n\
         \x20 %ql_off = add i64 %ql_off0, %ql_rel64\n\
         \x20 %ql_p = getelementptr inbounds i8, ptr addrspace(1) %vx_ptr, i64 %ql_off\n\
         \x20 %ql_pair = load <2 x i8>, ptr addrspace(1) %ql_p, align 2\n\
         \x20 %ql0_8 = extractelement <2 x i8> %ql_pair, i32 0\n\
         \x20 %ql1_8 = extractelement <2 x i8> %ql_pair, i32 1\n\
         \x20 %ql0 = zext i8 %ql0_8 to i32\n\
         \x20 %ql1 = zext i8 %ql1_8 to i32\n\
         \x20 %l0_nib = and i32 %ql0, 15\n\
         \x20 %l1_nib = and i32 %ql1, 15\n\
         \x20 %h0_nib = lshr i32 %ql0, 4\n\
         \x20 %h1_nib = lshr i32 %ql1, 4\n"
    );
    if is_q5k {
        out.push_str(
            "  %qh_off0 = add i64 %blk_off, 16\n\
             \x20 %qh_off = add i64 %qh_off0, %ir2_64\n\
             \x20 %qh_p = getelementptr inbounds i8, ptr addrspace(1) %vx_ptr, i64 %qh_off\n\
             \x20 %qh_pair = load <2 x i8>, ptr addrspace(1) %qh_p, align 2\n\
             \x20 %qh0_8 = extractelement <2 x i8> %qh_pair, i32 0\n\
             \x20 %qh1_8 = extractelement <2 x i8> %qh_pair, i32 1\n\
             \x20 %qh0 = zext i8 %qh0_8 to i32\n\
             \x20 %qh1 = zext i8 %qh1_8 to i32\n\
             \x20 %qh0_m1 = and i32 %qh0, %hm\n\
             \x20 %qh1_m1 = and i32 %qh1, %hm\n\
             \x20 %hb0_c1 = icmp ne i32 %qh0_m1, 0\n\
             \x20 %hb1_c1 = icmp ne i32 %qh1_m1, 0\n\
             \x20 %hb0_1 = select i1 %hb0_c1, i32 16, i32 0\n\
             \x20 %hb1_1 = select i1 %hb1_c1, i32 16, i32 0\n\
             \x20 %q0_1 = add i32 %l0_nib, %hb0_1\n\
             \x20 %q1_1 = add i32 %l1_nib, %hb1_1\n\
             \x20 %qh0_m2 = and i32 %qh0, %hm2\n\
             \x20 %qh1_m2 = and i32 %qh1, %hm2\n\
             \x20 %hb0_c2 = icmp ne i32 %qh0_m2, 0\n\
             \x20 %hb1_c2 = icmp ne i32 %qh1_m2, 0\n\
             \x20 %hb0_2 = select i1 %hb0_c2, i32 16, i32 0\n\
             \x20 %hb1_2 = select i1 %hb1_c2, i32 16, i32 0\n\
             \x20 %q0_2 = add i32 %h0_nib, %hb0_2\n\
             \x20 %q1_2 = add i32 %h1_nib, %hb1_2\n"
        );
    } else {
        out.push_str(
            "  %q0_1 = add i32 %l0_nib, 0\n\
             \x20 %q1_1 = add i32 %l1_nib, 0\n\
             \x20 %q0_2 = add i32 %h0_nib, 0\n\
             \x20 %q1_2 = add i32 %h1_nib, 0\n"
        );
    }
    out.push_str(
        "  %q0_1f = uitofp i32 %q0_1 to float\n\
         \x20 %q1_1f = uitofp i32 %q1_1 to float\n\
         \x20 %y0_p = fmul float %d1, %q0_1f\n\
         \x20 %y1_p = fmul float %d1, %q1_1f\n\
         \x20 %y0_f = fsub float %y0_p, %m1\n\
         \x20 %y1_f = fsub float %y1_p, %m1\n\
         \x20 %y0_h = fptrunc float %y0_f to half\n\
         \x20 %y1_h = fptrunc float %y1_f to half\n\
         \x20 %q0_2f = uitofp i32 %q0_2 to float\n\
         \x20 %q1_2f = uitofp i32 %q1_2 to float\n\
         \x20 %y32_p = fmul float %d2, %q0_2f\n\
         \x20 %y33_p = fmul float %d2, %q1_2f\n\
         \x20 %y32_f = fsub float %y32_p, %m2\n\
         \x20 %y33_f = fsub float %y33_p, %m2\n\
         \x20 %y32_h = fptrunc float %y32_f to half\n\
         \x20 %y33_h = fptrunc float %y33_f to half\n\
         \x20 %v1_a = insertelement <2 x half> poison, half %y0_h, i32 0\n\
         \x20 %v1 = insertelement <2 x half> %v1_a, half %y1_h, i32 1\n\
         \x20 %v2_a = insertelement <2 x half> poison, half %y32_h, i32 0\n\
         \x20 %v2 = insertelement <2 x half> %v2_a, half %y33_h, i32 1\n\
         \x20 %y_base = shl i64 %ib64, 8\n\
         \x20 %y_idx0 = add i64 %y_base, %y_rel64\n\
         \x20 %y_idx32 = add i64 %y_idx0, 32\n\
         \x20 %yp0 = getelementptr inbounds half, ptr addrspace(1) %y_ptr, i64 %y_idx0\n\
         \x20 %yp32 = getelementptr inbounds half, ptr addrspace(1) %y_ptr, i64 %y_idx32\n\
         \x20 store <2 x half> %v1, ptr addrspace(1) %yp0, align 4\n\
         \x20 store <2 x half> %v2, ptr addrspace(1) %yp32, align 4\n\
         \x20 br label %blk_latch\n\n\
         blk_latch:\n\
         \x20 %k_next = add i32 %k, 1\n\
         \x20 %k_more = icmp ult i32 %k_next, 4\n\
         \x20 br i1 %k_more, label %blk_loop, label %exit\n\n\
         exit:\n\
         \x20 ret void\n\
         }\n\n"
    );
}

fn emit_dequant_iq4_xs_f16_kernel(out: &mut String, attr_id: u32) {
    const KVALUES_IQ4NL: [i8; 16] = [
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
    ];
    let lo_tbl = i64::from_le_bytes([
        KVALUES_IQ4NL[0] as u8,
        KVALUES_IQ4NL[1] as u8,
        KVALUES_IQ4NL[2] as u8,
        KVALUES_IQ4NL[3] as u8,
        KVALUES_IQ4NL[4] as u8,
        KVALUES_IQ4NL[5] as u8,
        KVALUES_IQ4NL[6] as u8,
        KVALUES_IQ4NL[7] as u8,
    ]);
    let hi_tbl = i64::from_le_bytes([
        KVALUES_IQ4NL[8] as u8,
        KVALUES_IQ4NL[9] as u8,
        KVALUES_IQ4NL[10] as u8,
        KVALUES_IQ4NL[11] as u8,
        KVALUES_IQ4NL[12] as u8,
        KVALUES_IQ4NL[13] as u8,
        KVALUES_IQ4NL[14] as u8,
        KVALUES_IQ4NL[15] as u8,
    ]);
    let _ = write!(
        out,
        "define amdgpu_kernel void @{GGML_DEQUANT_IQ4_XS_F16_KERNEL_NAME}(ptr addrspace(1) noalias readonly %vx_ptr, ptr addrspace(1) noalias writeonly %y_ptr, i32 %nb, i32 %_pad) #{attr_id} {{\n\
         entry:\n\
         \x20 %raw_tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %wg_x = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %wave_id = lshr i32 %raw_tid, 6\n\
         \x20 %tid = and i32 %raw_tid, 63\n\
         \x20 %wg16 = shl i32 %wg_x, 4\n\
         \x20 %base_ib = add i32 %wg16, %wave_id\n\
         \x20 %ib_sub = lshr i32 %tid, 3\n\
         \x20 %il = and i32 %tid, 7\n\
         \x20 %sl_idx = lshr i32 %ib_sub, 1\n\
         \x20 %sl_idx64 = zext i32 %sl_idx to i64\n\
         \x20 %sub_odd = and i32 %ib_sub, 1\n\
         \x20 %sl_shift = shl i32 %sub_odd, 2\n\
         \x20 %sh_shift = shl i32 %ib_sub, 1\n\
         \x20 %sub16 = shl i32 %ib_sub, 4\n\
         \x20 %il2 = shl i32 %il, 1\n\
         \x20 %qs_rel = add i32 %sub16, %il2\n\
         \x20 %qs_rel64 = zext i32 %qs_rel to i64\n\
         \x20 %sub32 = shl i32 %ib_sub, 5\n\
         \x20 %y_rel = add i32 %sub32, %il2\n\
         \x20 %y_rel64 = zext i32 %y_rel to i64\n\
         \x20 br label %blk_loop\n\n\
         blk_loop:\n\
         \x20 %k = phi i32 [ 0, %entry ], [ %k_next, %blk_latch ]\n\
         \x20 %k4 = shl i32 %k, 2\n\
         \x20 %ib = add i32 %base_ib, %k4\n\
         \x20 %ib_ok = icmp ult i32 %ib, %nb\n\
         \x20 br i1 %ib_ok, label %blk_body, label %exit\n\n\
         blk_body:\n\
         \x20 %ib64 = zext i32 %ib to i64\n\
         \x20 %blk_off = mul i64 %ib64, 136\n\
         \x20 %d_p = getelementptr inbounds i8, ptr addrspace(1) %vx_ptr, i64 %blk_off\n\
         \x20 %d_h = load half, ptr addrspace(1) %d_p, align 2\n\
         \x20 %d_f = fpext half %d_h to float\n\
         \x20 %sh_off = add i64 %blk_off, 2\n\
         \x20 %sh_p = getelementptr inbounds i8, ptr addrspace(1) %vx_ptr, i64 %sh_off\n\
         \x20 %sh16 = load i16, ptr addrspace(1) %sh_p, align 2\n\
         \x20 %sh32 = zext i16 %sh16 to i32\n\
         \x20 %sl_off0 = add i64 %blk_off, 4\n\
         \x20 %sl_off = add i64 %sl_off0, %sl_idx64\n\
         \x20 %sl_p = getelementptr inbounds i8, ptr addrspace(1) %vx_ptr, i64 %sl_off\n\
         \x20 %sl8 = load i8, ptr addrspace(1) %sl_p, align 1\n\
         \x20 %sl32 = zext i8 %sl8 to i32\n\
         \x20 %sl_sh = lshr i32 %sl32, %sl_shift\n\
         \x20 %ls_lo4 = and i32 %sl_sh, 15\n\
         \x20 %sh_sh = lshr i32 %sh32, %sh_shift\n\
         \x20 %sh_and = and i32 %sh_sh, 3\n\
         \x20 %ls_hi2 = shl i32 %sh_and, 4\n\
         \x20 %ls = or i32 %ls_lo4, %ls_hi2\n\
         \x20 %ls_m32 = sub i32 %ls, 32\n\
         \x20 %ls_f = sitofp i32 %ls_m32 to float\n\
         \x20 %db = fmul float %d_f, %ls_f\n\
         \x20 %qs_off0 = add i64 %blk_off, 8\n\
         \x20 %qs_off = add i64 %qs_off0, %qs_rel64\n\
         \x20 %qs_p = getelementptr inbounds i8, ptr addrspace(1) %vx_ptr, i64 %qs_off\n\
         \x20 %q_pair = load <2 x i8>, ptr addrspace(1) %qs_p, align 2\n\
         \x20 %q0_8 = extractelement <2 x i8> %q_pair, i32 0\n\
         \x20 %q1_8 = extractelement <2 x i8> %q_pair, i32 1\n\
         \x20 %q0 = zext i8 %q0_8 to i32\n\
         \x20 %q1 = zext i8 %q1_8 to i32\n"
    );
    for (tag, nib_expr) in [
        ("l0", "and i32 %q0, 15"),
        ("l1", "and i32 %q1, 15"),
        ("h0", "lshr i32 %q0, 4"),
        ("h1", "lshr i32 %q1, 4"),
    ] {
        let _ = write!(
            out,
            "  %n_{tag} = {nib_expr}\n\
             \x20 %hi_{tag} = icmp uge i32 %n_{tag}, 8\n\
             \x20 %tbl_{tag} = select i1 %hi_{tag}, i64 {hi_tbl}, i64 {lo_tbl}\n\
             \x20 %nlo_{tag} = and i32 %n_{tag}, 7\n\
             \x20 %sh32_{tag} = shl i32 %nlo_{tag}, 3\n\
             \x20 %sh64_{tag} = zext i32 %sh32_{tag} to i64\n\
             \x20 %shv_{tag} = lshr i64 %tbl_{tag}, %sh64_{tag}\n\
             \x20 %b8_{tag} = trunc i64 %shv_{tag} to i8\n\
             \x20 %kv_{tag} = sext i8 %b8_{tag} to i32\n\
             \x20 %kvf_{tag} = sitofp i32 %kv_{tag} to float\n\
             \x20 %yf_{tag} = fmul float %db, %kvf_{tag}\n\
             \x20 %yh_{tag} = fptrunc float %yf_{tag} to half\n"
        );
    }
    let _ = write!(
        out,
        "  %vlo_a = insertelement <2 x half> poison, half %yh_l0, i32 0\n\
         \x20 %vlo = insertelement <2 x half> %vlo_a, half %yh_l1, i32 1\n\
         \x20 %vhi_a = insertelement <2 x half> poison, half %yh_h0, i32 0\n\
         \x20 %vhi = insertelement <2 x half> %vhi_a, half %yh_h1, i32 1\n\
         \x20 %y_base = shl i64 %ib64, 8\n\
         \x20 %y_idx0 = add i64 %y_base, %y_rel64\n\
         \x20 %y_idx16 = add i64 %y_idx0, 16\n\
         \x20 %yp0 = getelementptr inbounds half, ptr addrspace(1) %y_ptr, i64 %y_idx0\n\
         \x20 %yp16 = getelementptr inbounds half, ptr addrspace(1) %y_ptr, i64 %y_idx16\n\
         \x20 store <2 x half> %vlo, ptr addrspace(1) %yp0, align 4\n\
         \x20 store <2 x half> %vhi, ptr addrspace(1) %yp16, align 4\n\
         \x20 br label %blk_latch\n\n\
         blk_latch:\n\
         \x20 %k_next = add i32 %k, 1\n\
         \x20 %k_more = icmp ult i32 %k_next, 4\n\
         \x20 br i1 %k_more, label %blk_loop, label %exit\n\n\
         exit:\n\
         \x20 ret void\n\
         }}\n\n"
    );
}

fn emit_cvt_v4_kernel(out: &mut String, attr_id: u32, f32_to_f16: bool) {
    let (kname, src_ty, dst_ty, op) = if f32_to_f16 {
        (GGML_CVT_F32_TO_F16_V4_KERNEL_NAME, "<4 x float>", "<4 x half>", "fptrunc")
    } else {
        (GGML_CVT_F16_TO_F32_V4_KERNEL_NAME, "<4 x half>", "<4 x float>", "fpext")
    };
    let _ = write!(
        out,
        "define amdgpu_kernel void @{kname}(ptr addrspace(1) noalias readonly %vx_ptr, ptr addrspace(1) noalias writeonly %y_ptr, i64 %k4) #{attr_id} {{\n\
         entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %wg_x = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %wg64 = zext i32 %wg_x to i64\n\
         \x20 %wg_base = shl i64 %wg64, 10\n\
         \x20 %tid64 = zext i32 %tid to i64\n\
         \x20 %i0 = add i64 %wg_base, %tid64\n\
         \x20 %end_wg = add i64 %wg_base, 1024\n\
         \x20 %all_in = icmp ule i64 %end_wg, %k4\n\
         \x20 br i1 %all_in, label %fast4, label %t0\n\n\
         fast4:\n"
    );
    for s in 0..4u64 {
        let off = s * 256;
        let _ = write!(
            out,
            "  %fi{s} = add i64 %i0, {off}\n\
             \x20 %fsp{s} = getelementptr inbounds {src_ty}, ptr addrspace(1) %vx_ptr, i64 %fi{s}\n\
             \x20 %fsv{s} = load {src_ty}, ptr addrspace(1) %fsp{s}, align 4\n\
             \x20 %fdv{s} = {op} {src_ty} %fsv{s} to {dst_ty}\n\
             \x20 %fdp{s} = getelementptr inbounds {dst_ty}, ptr addrspace(1) %y_ptr, i64 %fi{s}\n\
             \x20 store {dst_ty} %fdv{s}, ptr addrspace(1) %fdp{s}, align 4\n"
        );
    }
    out.push_str("  br label %exit\n\n");
    for s in 0..4u64 {
        let off = s * 256;
        let next_lbl = if s == 3 {
            "exit".to_owned()
        } else {
            format!("t{}", s + 1)
        };
        let _ = write!(
            out,
            "t{s}:\n\
             \x20 %ti{s} = add i64 %i0, {off}\n\
             \x20 %tok{s} = icmp ult i64 %ti{s}, %k4\n\
             \x20 br i1 %tok{s}, label %tb{s}, label %exit\n\n\
             tb{s}:\n\
             \x20 %tsp{s} = getelementptr inbounds {src_ty}, ptr addrspace(1) %vx_ptr, i64 %ti{s}\n\
             \x20 %tsv{s} = load {src_ty}, ptr addrspace(1) %tsp{s}, align 4\n\
             \x20 %tdv{s} = {op} {src_ty} %tsv{s} to {dst_ty}\n\
             \x20 %tdp{s} = getelementptr inbounds {dst_ty}, ptr addrspace(1) %y_ptr, i64 %ti{s}\n\
             \x20 store {dst_ty} %tdv{s}, ptr addrspace(1) %tdp{s}, align 4\n\
             \x20 br label %{next_lbl}\n\n"
        );
    }
    out.push_str("exit:\n  ret void\n}\n\n");
}

fn emit_quantize_mmq_q8_1_d4_kernel(out: &mut String, attr_idx: u32) {
    // Each 128-element `block_q8_1_mmq` (layout `D4`: 4 × f32 `d4[4]` + 128 × i8 `qs[128]` = 144 B = 36 i32)
    // is handled by 32 consecutive lanes, with each 32-element sub-block owned by 8 lanes × `<4 x float>`.
    // Sub-block amax reduction uses only 3 `ds_swizzle` XOR steps (4, 2, 1): 0 B LDS, 0 barriers,
    // and identical lane behavior across Wave64 (CDNA) and Wave32 (RDNA).
    const SW8: [(u32, u32); 3] = [(4, 4127), (2, 2079), (1, 1055)];
    let inv127_bits = (1.0f32 / 127.0f32).to_bits();
    let kname = GGML_QUANTIZE_MMQ_Q8_1_D4_KERNEL_NAME;
    let _ = writeln!(
        out,
        "define amdgpu_kernel void @{kname}(\
         ptr addrspace(1) readonly %x_ptr, ptr addrspace(1) readonly %ids_ptr, \
         ptr addrspace(1) noalias writeonly %vy_ptr, \
         i64 %ne00, i64 %s01, i64 %s02, i64 %s03, i64 %ne0, \
         i32 %ne1, i32 %ne2, i32 %ne3, i32 %_pad) #{attr_idx} {{"
    );
    out.push_str(
        "entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %wg_x = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %wg_y = call i32 @llvm.amdgcn.workgroup.id.y()\n\
         \x20 %wg_z = call i32 @llvm.amdgcn.workgroup.id.z()\n\
         \x20 %wg_y64 = zext i32 %wg_y to i64\n\
         \x20 %tid64 = zext i32 %tid to i64\n\
         \x20 %wg_y128 = shl i64 %wg_y64, 7\n\
         \x20 %tidx = add i64 %wg_y128, %tid64\n\
         \x20 %i0 = shl i64 %tidx, 2\n\
         \x20 %i0_ok = icmp slt i64 %i0, %ne0\n\
         \x20 %i1_ok = icmp ult i32 %wg_x, %ne1\n\
         \x20 %n23 = mul i32 %ne2, %ne3\n\
         \x20 %z_ok = icmp ult i32 %wg_z, %n23\n\
         \x20 %ok01 = and i1 %i0_ok, %i1_ok\n\
         \x20 %ok = and i1 %ok01, %z_ok\n\
         \x20 br i1 %ok, label %active, label %exit\n\n\
         active:\n\
         \x20 %i1 = zext i32 %wg_x to i64\n\
         \x20 %i2_u32 = urem i32 %wg_z, %ne2\n\
         \x20 %i3_u32 = udiv i32 %wg_z, %ne2\n\
         \x20 %i2 = zext i32 %i2_u32 to i64\n\
         \x20 %i3 = zext i32 %i3_u32 to i64\n\
         \x20 %has_ids = icmp ne ptr addrspace(1) %ids_ptr, null\n\
         \x20 br i1 %has_ids, label %load_id, label %have_row\n\n\
         load_id:\n\
         \x20 %id_p = getelementptr inbounds i32, ptr addrspace(1) %ids_ptr, i64 %i1\n\
         \x20 %id_raw = load i32, ptr addrspace(1) %id_p, align 4\n\
         \x20 %id_neg = icmp slt i32 %id_raw, 0\n\
         \x20 %id_64 = sext i32 %id_raw to i64\n\
         \x20 br i1 %id_neg, label %zero_vals, label %have_row\n\n\
         have_row:\n\
         \x20 %i01 = phi i64 [ %i1, %active ], [ %id_64, %load_id ]\n\
         \x20 %o1 = mul i64 %i01, %s01\n\
         \x20 %o2 = mul i64 %i2, %s02\n\
         \x20 %o3 = mul i64 %i3, %s03\n\
         \x20 %o12 = add i64 %o1, %o2\n\
         \x20 %o123 = add i64 %o12, %o3\n\
         \x20 %x_off = add i64 %o123, %i0\n\
         \x20 %i0_p3 = add i64 %i0, 3\n\
         \x20 %full_vec = icmp slt i64 %i0_p3, %ne00\n\
         \x20 br i1 %full_vec, label %load_vec4, label %check_tail\n\n\
         load_vec4:\n\
         \x20 %x_addr = ptrtoint ptr addrspace(1) %x_ptr to i64\n\
         \x20 %row_bytes = shl i64 %o123, 2\n\
         \x20 %row_addr = add i64 %x_addr, %row_bytes\n\
         \x20 %row_al_mask = and i64 %row_addr, 15\n\
         \x20 %x_aligned16 = icmp eq i64 %row_al_mask, 0\n\
         \x20 %xvp = getelementptr inbounds float, ptr addrspace(1) %x_ptr, i64 %x_off\n\
         \x20 br i1 %x_aligned16, label %load_vec4_a16, label %load_vec4_a4\n\n\
         load_vec4_a16:\n\
         \x20 %xv4_16 = load <4 x float>, ptr addrspace(1) %xvp, align 16\n\
         \x20 br label %load_vec4_done\n\n\
         load_vec4_a4:\n\
         \x20 %xv4_4 = load <4 x float>, ptr addrspace(1) %xvp, align 4\n\
         \x20 br label %load_vec4_done\n\n\
         load_vec4_done:\n\
         \x20 %xv4 = phi <4 x float> [ %xv4_16, %load_vec4_a16 ], [ %xv4_4, %load_vec4_a4 ]\n\
         \x20 %vf0 = extractelement <4 x float> %xv4, i32 0\n\
         \x20 %vf1 = extractelement <4 x float> %xv4, i32 1\n\
         \x20 %vf2 = extractelement <4 x float> %xv4, i32 2\n\
         \x20 %vf3 = extractelement <4 x float> %xv4, i32 3\n\
         \x20 br label %quant\n\n\
         check_tail:\n\
         \x20 %any_tail = icmp slt i64 %i0, %ne00\n\
         \x20 br i1 %any_tail, label %load_tail, label %zero_vals\n\n\
         load_tail:\n\
         \x20 %xp0 = getelementptr inbounds float, ptr addrspace(1) %x_ptr, i64 %x_off\n\
         \x20 %vt0 = load float, ptr addrspace(1) %xp0, align 4\n\
         \x20 %i0_p1 = add i64 %i0, 1\n\
         \x20 %ok1 = icmp slt i64 %i0_p1, %ne00\n\
         \x20 br i1 %ok1, label %lt1, label %lt1_z\n\n\
         lt1:\n\
         \x20 %x_off1 = add i64 %x_off, 1\n\
         \x20 %xp1 = getelementptr inbounds float, ptr addrspace(1) %x_ptr, i64 %x_off1\n\
         \x20 %vt1_l = load float, ptr addrspace(1) %xp1, align 4\n\
         \x20 br label %lt1_m\n\n\
         lt1_z:\n\
         \x20 br label %lt1_m\n\n\
         lt1_m:\n\
         \x20 %vt1 = phi float [ %vt1_l, %lt1 ], [ 0.0, %lt1_z ]\n\
         \x20 %i0_p2 = add i64 %i0, 2\n\
         \x20 %ok2 = icmp slt i64 %i0_p2, %ne00\n\
         \x20 br i1 %ok2, label %lt2, label %lt2_z\n\n\
         lt2:\n\
         \x20 %x_off2 = add i64 %x_off, 2\n\
         \x20 %xp2 = getelementptr inbounds float, ptr addrspace(1) %x_ptr, i64 %x_off2\n\
         \x20 %vt2_l = load float, ptr addrspace(1) %xp2, align 4\n\
         \x20 br label %lt2_m\n\n\
         lt2_z:\n\
         \x20 br label %lt2_m\n\n\
         lt2_m:\n\
         \x20 %vt2 = phi float [ %vt2_l, %lt2 ], [ 0.0, %lt2_z ]\n\
         \x20 br label %quant\n\n\
         zero_vals:\n\
         \x20 br label %quant\n\n\
         quant:\n\
         \x20 %v0 = phi float [ %vf0, %load_vec4_done ], [ %vt0, %lt2_m ], [ 0.0, %zero_vals ]\n\
         \x20 %v1 = phi float [ %vf1, %load_vec4_done ], [ %vt1, %lt2_m ], [ 0.0, %zero_vals ]\n\
         \x20 %v2 = phi float [ %vf2, %load_vec4_done ], [ %vt2, %lt2_m ], [ 0.0, %zero_vals ]\n\
         \x20 %v3 = phi float [ %vf3, %load_vec4_done ], [ 0.0, %lt2_m ], [ 0.0, %zero_vals ]\n\
         \x20 %a0 = call float @llvm.fabs.f32(float %v0)\n\
         \x20 %a1 = call float @llvm.fabs.f32(float %v1)\n\
         \x20 %a2 = call float @llvm.fabs.f32(float %v2)\n\
         \x20 %a3 = call float @llvm.fabs.f32(float %v3)\n\
         \x20 %m01 = call float @llvm.maxnum.f32(float %a0, float %a1)\n\
         \x20 %m23 = call float @llvm.maxnum.f32(float %a2, float %a3)\n\
         \x20 %am0 = call float @llvm.maxnum.f32(float %m01, float %m23)\n",
    );
    let amax = emit_swizzle_reduce_f32(out, "qm_mx", "%am0", &SW8, true);
    let _ = write!(
        out,
        "  %inv127 = bitcast i32 {inv127_bits} to float\n\
         \x20 %qd = fmul float {amax}, %inv127\n\
         \x20 %qnz = fcmp one float {amax}, 0.0\n\
         \x20 %amax_rcp = call float @llvm.amdgcn.rcp.f32(float {amax})\n\
         \x20 %qinv_r = fmul float 127.0, %amax_rcp\n\
         \x20 %qinv = select i1 %qnz, float %qinv_r, float 0.0\n"
    );
    for c in 0..4 {
        let _ = write!(
            out,
            "  %qsc{c} = fmul float %v{c}, %qinv\n\
             \x20 %qrd{c} = call float @llvm.round.f32(float %qsc{c})\n\
             \x20 %qcl_lo{c} = call float @llvm.maxnum.f32(float %qrd{c}, float -127.0)\n\
             \x20 %qcl{c} = call float @llvm.minnum.f32(float %qcl_lo{c}, float 127.0)\n\
             \x20 %qi{c} = fptosi float %qcl{c} to i32\n"
        );
    }
    out.push_str(
        "  %q0_u = and i32 %qi0, 255\n\
         \x20 %q1_u = and i32 %qi1, 255\n\
         \x20 %q1_s = shl i32 %q1_u, 8\n\
         \x20 %q2_u = and i32 %qi2, 255\n\
         \x20 %q2_s = shl i32 %q2_u, 16\n\
         \x20 %q3_s = shl i32 %qi3, 24\n\
         \x20 %q01 = or i32 %q0_u, %q1_s\n\
         \x20 %q23 = or i32 %q2_s, %q3_s\n\
         \x20 %qpak = or i32 %q01, %q23\n\
         \x20 %n_blk_row = lshr i64 %ne0, 7\n\
         \x20 %ib0 = lshr i64 %i0, 7\n\
         \x20 %z64 = zext i32 %wg_z to i64\n\
         \x20 %ne1_64 = zext i32 %ne1 to i64\n\
         \x20 %z_blk = mul i64 %z64, %n_blk_row\n\
         \x20 %blk_row = add i64 %z_blk, %ib0\n\
         \x20 %blk_idx0 = mul i64 %blk_row, %ne1_64\n\
         \x20 %blk_idx = add i64 %blk_idx0, %i1\n\
         \x20 %blk_i32_off = mul i64 %blk_idx, 36\n\
         \x20 %lane32 = and i32 %tid, 31\n\
         \x20 %lane32_64 = zext i32 %lane32 to i64\n\
         \x20 %q_w_off = add i64 %lane32_64, 4\n\
         \x20 %q_i32_off = add i64 %blk_i32_off, %q_w_off\n\
         \x20 %qp = getelementptr inbounds i32, ptr addrspace(1) %vy_ptr, i64 %q_i32_off\n\
         \x20 store i32 %qpak, ptr addrspace(1) %qp, align 4\n\
         \x20 %qd_i32 = bitcast float %qd to i32\n\
         \x20 %d_sw8 = call i32 @llvm.amdgcn.ds.swizzle(i32 %qd_i32, i32 8223)\n\
         \x20 %d_sw16_0 = call i32 @llvm.amdgcn.ds.swizzle(i32 %qd_i32, i32 16415)\n\
         \x20 %d_sw16_1 = call i32 @llvm.amdgcn.ds.swizzle(i32 %d_sw8, i32 16415)\n\
         \x20 %is_l0 = icmp eq i32 %lane32, 0\n\
         \x20 br i1 %is_l0, label %wr_d, label %exit\n\n\
         wr_d:\n\
         \x20 %d1_f = bitcast i32 %d_sw8 to float\n\
         \x20 %d2_f = bitcast i32 %d_sw16_0 to float\n\
         \x20 %d3_f = bitcast i32 %d_sw16_1 to float\n\
         \x20 %dv0 = insertelement <4 x float> poison, float %qd, i32 0\n\
         \x20 %dv1 = insertelement <4 x float> %dv0, float %d1_f, i32 1\n\
         \x20 %dv2 = insertelement <4 x float> %dv1, float %d2_f, i32 2\n\
         \x20 %dv3 = insertelement <4 x float> %dv2, float %d3_f, i32 3\n\
         \x20 %dp = getelementptr inbounds i32, ptr addrspace(1) %vy_ptr, i64 %blk_i32_off\n\
         \x20 store <4 x float> %dv3, ptr addrspace(1) %dp, align 16\n\
         \x20 br label %exit\n\n\
         exit:\n\
         \x20 ret void\n\
         }\n\n",
    );
}

fn emit_quantize_mmq_q8_1_d4_fanout_kernel(out: &mut String, attr_idx: u32) {
    // Upstream `quantize_mmq_q8_1<float, MMQ_Q8_1_DS_LAYOUT_D4, scatter=true>` (`ggml-org/llama.cpp` `ade310008`).
    // Grid over tokens (`wg_x = token`, `wg_y = chunk of 512 elems`, `wg_z = 1`): reads one physical row
    // `x[wg_x * s02 + i0]` via 1× `<4 x float>` load, reduces sub-block amax via 3× `ds_swizzle` XOR `(4,2,1)`
    // (0 B LDS, 0 barriers), quantizes once using fast `v_rcp_f32` + `*(1/127)` (zero software `fdiv`),
    // and scatters the packed `i32` (`global_store_dword`) + `d4` float into every valid target row
    // `ids[wg_x * n_expert_used + slot] < ne1` (with an unrolled branchless 8-slot fast path for MoE top-8).
    const SW8: [(u32, u32); 3] = [(4, 4127), (2, 2079), (1, 1055)];
    let inv127_bits = (1.0f32 / 127.0f32).to_bits();
    let kname = GGML_QUANTIZE_MMQ_Q8_1_D4_FANOUT_KERNEL_NAME;
    let _ = writeln!(
        out,
        "define amdgpu_kernel void @{kname}(\
         ptr addrspace(1) readonly %x_ptr, ptr addrspace(1) readonly %ids_ptr, \
         ptr addrspace(1) noalias writeonly %vy_ptr, \
         i64 %ne00, i64 %_s01, i64 %s02, i64 %_s03, i64 %ne0, \
         i32 %ne1, i32 %_ne2, i32 %_ne3, i32 %n_expert_used) #{attr_idx} {{"
    );
    out.push_str(
        "entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %wg_x = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %wg_y = call i32 @llvm.amdgcn.workgroup.id.y()\n\
         \x20 %wg_y64 = zext i32 %wg_y to i64\n\
         \x20 %tid64 = zext i32 %tid to i64\n\
         \x20 %wg_y128 = shl i64 %wg_y64, 7\n\
         \x20 %tidx = add i64 %wg_y128, %tid64\n\
         \x20 %i0 = shl i64 %tidx, 2\n\
         \x20 %i0_ok = icmp slt i64 %i0, %ne0\n\
         \x20 %n_ok = icmp ugt i32 %n_expert_used, 0\n\
         \x20 %ok = and i1 %i0_ok, %n_ok\n\
         \x20 br i1 %ok, label %active, label %exit\n\n\
         active:\n\
         \x20 %tok = zext i32 %wg_x to i64\n\
         \x20 %tok_off = mul i64 %tok, %s02\n\
         \x20 %x_off = add i64 %tok_off, %i0\n\
         \x20 %i0_p3 = add i64 %i0, 3\n\
         \x20 %full_vec = icmp slt i64 %i0_p3, %ne00\n\
         \x20 br i1 %full_vec, label %load_vec4, label %check_tail\n\n\
         load_vec4:\n\
         \x20 %xvp = getelementptr inbounds float, ptr addrspace(1) %x_ptr, i64 %x_off\n\
         \x20 %xv4 = load <4 x float>, ptr addrspace(1) %xvp, align 4\n\
         \x20 %vf0 = extractelement <4 x float> %xv4, i32 0\n\
         \x20 %vf1 = extractelement <4 x float> %xv4, i32 1\n\
         \x20 %vf2 = extractelement <4 x float> %xv4, i32 2\n\
         \x20 %vf3 = extractelement <4 x float> %xv4, i32 3\n\
         \x20 br label %quant\n\n\
         check_tail:\n\
         \x20 %any_tail = icmp slt i64 %i0, %ne00\n\
         \x20 br i1 %any_tail, label %load_tail, label %zero_vals\n\n\
         load_tail:\n\
         \x20 %xp0 = getelementptr inbounds float, ptr addrspace(1) %x_ptr, i64 %x_off\n\
         \x20 %vt0 = load float, ptr addrspace(1) %xp0, align 4\n\
         \x20 %i0_p1 = add i64 %i0, 1\n\
         \x20 %ok1 = icmp slt i64 %i0_p1, %ne00\n\
         \x20 br i1 %ok1, label %lt1, label %lt1_z\n\n\
         lt1:\n\
         \x20 %x_off1 = add i64 %x_off, 1\n\
         \x20 %xp1 = getelementptr inbounds float, ptr addrspace(1) %x_ptr, i64 %x_off1\n\
         \x20 %vt1_l = load float, ptr addrspace(1) %xp1, align 4\n\
         \x20 br label %lt1_m\n\n\
         lt1_z:\n\
         \x20 br label %lt1_m\n\n\
         lt1_m:\n\
         \x20 %vt1 = phi float [ %vt1_l, %lt1 ], [ 0.0, %lt1_z ]\n\
         \x20 %i0_p2 = add i64 %i0, 2\n\
         \x20 %ok2 = icmp slt i64 %i0_p2, %ne00\n\
         \x20 br i1 %ok2, label %lt2, label %lt2_z\n\n\
         lt2:\n\
         \x20 %x_off2 = add i64 %x_off, 2\n\
         \x20 %xp2 = getelementptr inbounds float, ptr addrspace(1) %x_ptr, i64 %x_off2\n\
         \x20 %vt2_l = load float, ptr addrspace(1) %xp2, align 4\n\
         \x20 br label %lt2_m\n\n\
         lt2_z:\n\
         \x20 br label %lt2_m\n\n\
         lt2_m:\n\
         \x20 %vt2 = phi float [ %vt2_l, %lt2 ], [ 0.0, %lt2_z ]\n\
         \x20 br label %quant\n\n\
         zero_vals:\n\
         \x20 br label %quant\n\n\
         quant:\n\
         \x20 %v0 = phi float [ %vf0, %load_vec4 ], [ %vt0, %lt2_m ], [ 0.0, %zero_vals ]\n\
         \x20 %v1 = phi float [ %vf1, %load_vec4 ], [ %vt1, %lt2_m ], [ 0.0, %zero_vals ]\n\
         \x20 %v2 = phi float [ %vf2, %load_vec4 ], [ %vt2, %lt2_m ], [ 0.0, %zero_vals ]\n\
         \x20 %v3 = phi float [ %vf3, %load_vec4 ], [ 0.0, %lt2_m ], [ 0.0, %zero_vals ]\n\
         \x20 %a0 = call float @llvm.fabs.f32(float %v0)\n\
         \x20 %a1 = call float @llvm.fabs.f32(float %v1)\n\
         \x20 %a2 = call float @llvm.fabs.f32(float %v2)\n\
         \x20 %a3 = call float @llvm.fabs.f32(float %v3)\n\
         \x20 %m01 = call float @llvm.maxnum.f32(float %a0, float %a1)\n\
         \x20 %m23 = call float @llvm.maxnum.f32(float %a2, float %a3)\n\
         \x20 %am0 = call float @llvm.maxnum.f32(float %m01, float %m23)\n",
    );
    let amax = emit_swizzle_reduce_f32(out, "qmf_mx", "%am0", &SW8, true);
    let _ = write!(
        out,
        "  %inv127 = bitcast i32 {inv127_bits} to float\n\
         \x20 %qd = fmul float {amax}, %inv127\n\
         \x20 %qnz = fcmp one float {amax}, 0.0\n\
         \x20 %amax_rcp = call float @llvm.amdgcn.rcp.f32(float {amax})\n\
         \x20 %qinv_r = fmul float 127.0, %amax_rcp\n\
         \x20 %qinv = select i1 %qnz, float %qinv_r, float 0.0\n"
    );
    for c in 0..4 {
        let _ = write!(
            out,
            "  %qsc{c} = fmul float %v{c}, %qinv\n\
             \x20 %qrd{c} = call float @llvm.round.f32(float %qsc{c})\n\
             \x20 %qcl_lo{c} = call float @llvm.maxnum.f32(float %qrd{c}, float -127.0)\n\
             \x20 %qcl{c} = call float @llvm.minnum.f32(float %qcl_lo{c}, float 127.0)\n\
             \x20 %qi{c} = fptosi float %qcl{c} to i32\n"
        );
    }
    out.push_str(
        "  %q0_u = and i32 %qi0, 255\n\
         \x20 %q1_u = and i32 %qi1, 255\n\
         \x20 %q1_s = shl i32 %q1_u, 8\n\
         \x20 %q2_u = and i32 %qi2, 255\n\
         \x20 %q2_s = shl i32 %q2_u, 16\n\
         \x20 %q3_s = shl i32 %qi3, 24\n\
         \x20 %q01 = or i32 %q0_u, %q1_s\n\
         \x20 %q23 = or i32 %q2_s, %q3_s\n\
         \x20 %qpak = or i32 %q01, %q23\n\
         \x20 %ib0 = lshr i64 %i0, 7\n\
         \x20 %ne1_64 = zext i32 %ne1 to i64\n\
         \x20 %k_base = mul i64 %ib0, %ne1_64\n\
         \x20 %k_base_i32 = mul i64 %k_base, 36\n\
         \x20 %lane32 = and i32 %tid, 31\n\
         \x20 %lane32_64 = zext i32 %lane32 to i64\n\
         \x20 %q_w_off = add i64 %lane32_64, 4\n\
         \x20 %q_base_off = add i64 %k_base_i32, %q_w_off\n\
         \x20 %vy_q_base = getelementptr inbounds i32, ptr addrspace(1) %vy_ptr, i64 %q_base_off\n\
         \x20 %lane8 = and i32 %tid, 7\n\
         \x20 %is_s0 = icmp eq i32 %lane8, 0\n\
         \x20 %s_idx = lshr i32 %lane32, 3\n\
         \x20 %s_idx64 = zext i32 %s_idx to i64\n\
         \x20 %d_base_off = add i64 %k_base_i32, %s_idx64\n\
         \x20 %vy_d_base = getelementptr inbounds i32, ptr addrspace(1) %vy_ptr, i64 %d_base_off\n\
         \x20 %n_exp64 = zext i32 %n_expert_used to i64\n\
         \x20 %ids_base = mul i64 %tok, %n_exp64\n\
         \x20 %is_e8 = icmp eq i32 %n_expert_used, 8\n\
         \x20 br i1 %is_e8, label %fan8, label %loop_hdr\n\n\
         fan8:\n\
         \x20 %ids_p0 = getelementptr inbounds i32, ptr addrspace(1) %ids_ptr, i64 %ids_base\n\
         \x20 %ids_idx1 = add i64 %ids_base, 4\n\
         \x20 %ids_p1 = getelementptr inbounds i32, ptr addrspace(1) %ids_ptr, i64 %ids_idx1\n\
         \x20 %ids_v0 = load <4 x i32>, ptr addrspace(1) %ids_p0, align 4\n\
         \x20 %ids_v1 = load <4 x i32>, ptr addrspace(1) %ids_p1, align 4\n\
         \x20 %f8_id0 = extractelement <4 x i32> %ids_v0, i32 0\n\
         \x20 %f8_id1 = extractelement <4 x i32> %ids_v0, i32 1\n\
         \x20 %f8_id2 = extractelement <4 x i32> %ids_v0, i32 2\n\
         \x20 %f8_id3 = extractelement <4 x i32> %ids_v0, i32 3\n\
         \x20 %f8_id4 = extractelement <4 x i32> %ids_v1, i32 0\n\
         \x20 %f8_id5 = extractelement <4 x i32> %ids_v1, i32 1\n\
         \x20 %f8_id6 = extractelement <4 x i32> %ids_v1, i32 2\n\
         \x20 %f8_id7 = extractelement <4 x i32> %ids_v1, i32 3\n\
         \x20 %f8_ok0 = icmp ult i32 %f8_id0, %ne1\n\
         \x20 %f8_ok1 = icmp ult i32 %f8_id1, %ne1\n\
         \x20 %f8_ok2 = icmp ult i32 %f8_id2, %ne1\n\
         \x20 %f8_ok3 = icmp ult i32 %f8_id3, %ne1\n\
         \x20 %f8_ok4 = icmp ult i32 %f8_id4, %ne1\n\
         \x20 %f8_ok5 = icmp ult i32 %f8_id5, %ne1\n\
         \x20 %f8_ok6 = icmp ult i32 %f8_id6, %ne1\n\
         \x20 %f8_ok7 = icmp ult i32 %f8_id7, %ne1\n\
         \x20 %f8_ok01 = and i1 %f8_ok0, %f8_ok1\n\
         \x20 %f8_ok23 = and i1 %f8_ok2, %f8_ok3\n\
         \x20 %f8_ok45 = and i1 %f8_ok4, %f8_ok5\n\
         \x20 %f8_ok67 = and i1 %f8_ok6, %f8_ok7\n\
         \x20 %f8_ok03 = and i1 %f8_ok01, %f8_ok23\n\
         \x20 %f8_ok47 = and i1 %f8_ok45, %f8_ok67\n\
         \x20 %f8_all_ok = and i1 %f8_ok03, %f8_ok47\n\
         \x20 br i1 %f8_all_ok, label %fan8_ok, label %loop_hdr\n\n\
         fan8_ok:\n",
    );
    for s in 0..8 {
        let _ = write!(
            out,
            "  %f8_i64_{s} = zext i32 %f8_id{s} to i64\n\
             \x20 %f8_off_{s} = mul i64 %f8_i64_{s}, 36\n\
             \x20 %f8_qp_{s} = getelementptr inbounds i32, ptr addrspace(1) %vy_q_base, i64 %f8_off_{s}\n\
             \x20 store i32 %qpak, ptr addrspace(1) %f8_qp_{s}, align 4\n"
        );
    }
    out.push_str(
        "  br i1 %is_s0, label %fan8_d, label %exit\n\n\
         fan8_d:\n",
    );
    for s in 0..8 {
        let _ = write!(
            out,
            "  %f8_dp_{s} = getelementptr inbounds i32, ptr addrspace(1) %vy_d_base, i64 %f8_off_{s}\n\
             \x20 store float %qd, ptr addrspace(1) %f8_dp_{s}, align 4\n"
        );
    }
    out.push_str(
        "  br label %exit\n\n\
         loop_hdr:\n\
         \x20 %slot = phi i32 [ 0, %quant ], [ 0, %fan8 ], [ %slot_next, %loop_next ]\n\
         \x20 %slot64 = zext i32 %slot to i64\n\
         \x20 %id_idx = add i64 %ids_base, %slot64\n\
         \x20 %id_p = getelementptr inbounds i32, ptr addrspace(1) %ids_ptr, i64 %id_idx\n\
         \x20 %id_raw = load i32, ptr addrspace(1) %id_p, align 4\n\
         \x20 %id_ok = icmp ult i32 %id_raw, %ne1\n\
         \x20 br i1 %id_ok, label %loop_store, label %loop_next\n\n\
         loop_store:\n\
         \x20 %id_64 = zext i32 %id_raw to i64\n\
         \x20 %slot_i32_off = mul i64 %id_64, 36\n\
         \x20 %qp = getelementptr inbounds i32, ptr addrspace(1) %vy_q_base, i64 %slot_i32_off\n\
         \x20 store i32 %qpak, ptr addrspace(1) %qp, align 4\n\
         \x20 br i1 %is_s0, label %wr_d, label %loop_next\n\n\
         wr_d:\n\
         \x20 %dp = getelementptr inbounds i32, ptr addrspace(1) %vy_d_base, i64 %slot_i32_off\n\
         \x20 store float %qd, ptr addrspace(1) %dp, align 4\n\
         \x20 br label %loop_next\n\n\
         loop_next:\n\
         \x20 %slot_next = add i32 %slot, 1\n\
         \x20 %more = icmp ult i32 %slot_next, %n_expert_used\n\
         \x20 br i1 %more, label %loop_hdr, label %exit\n\n\
         exit:\n\
         \x20 ret void\n\
         }\n\n",
    );
}

fn emit_dsv4_hc_pre_w64_kernel(out: &mut String, attr_id: u32) {
    let log2e_bits = core::f32::consts::LOG2_E.to_bits() as i32;
    let _ = write!(
        out,
        "define amdgpu_kernel void @{GGML_DSV4_HC_PRE_W64_KERNEL_NAME}(\
         ptr addrspace(1) %x_ptr, \
         ptr addrspace(1) %weights_ptr, \
         ptr addrspace(1) %dst_ptr, \
         i64 %sx1_b, i64 %sx2_b, i64 %sw1_b, i64 %sw2_b, i64 %sd1_b, \
         i32 %n_vec4, float %scale) #{attr_id} {{\n\
         entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %wg_x = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %wg_y = call i32 @llvm.amdgcn.workgroup.id.y()\n\
         \x20 %wg_x64 = shl i32 %wg_x, 6\n\
         \x20 %v = add i32 %wg_x64, %tid\n\
         \x20 %in_bounds = icmp ult i32 %v, %n_vec4\n\
         \x20 br i1 %in_bounds, label %body, label %exit\n\n\
         body:\n\
         \x20 %v64 = zext i32 %v to i64\n\
         \x20 %v_bytes = shl i64 %v64, 4\n\
         \x20 %tok64 = zext i32 %wg_y to i64\n\
         \x20 %x_tok_off = mul i64 %tok64, %sx2_b\n\
         \x20 %x_base_off = add i64 %x_tok_off, %v_bytes\n\
         \x20 %xp0 = getelementptr inbounds i8, ptr addrspace(1) %x_ptr, i64 %x_base_off\n\
         \x20 %xp1 = getelementptr inbounds i8, ptr addrspace(1) %xp0, i64 %sx1_b\n\
         \x20 %xp2 = getelementptr inbounds i8, ptr addrspace(1) %xp1, i64 %sx1_b\n\
         \x20 %xp3 = getelementptr inbounds i8, ptr addrspace(1) %xp2, i64 %sx1_b\n\
         \x20 %w_tok_off = mul i64 %tok64, %sw2_b\n\
         \x20 %w_base_off = add i64 %w_tok_off, %v_bytes\n\
         \x20 %wp0 = getelementptr inbounds i8, ptr addrspace(1) %weights_ptr, i64 %w_base_off\n\
         \x20 %wp1 = getelementptr inbounds i8, ptr addrspace(1) %wp0, i64 %sw1_b\n\
         \x20 %wp2 = getelementptr inbounds i8, ptr addrspace(1) %wp1, i64 %sw1_b\n\
         \x20 %wp3 = getelementptr inbounds i8, ptr addrspace(1) %wp2, i64 %sw1_b\n\
         \x20 %x0 = load <4 x float>, ptr addrspace(1) %xp0, align 16\n\
         \x20 %x1 = load <4 x float>, ptr addrspace(1) %xp1, align 16\n\
         \x20 %x2 = load <4 x float>, ptr addrspace(1) %xp2, align 16\n\
         \x20 %x3 = load <4 x float>, ptr addrspace(1) %xp3, align 16\n\
         \x20 %w0 = load <4 x float>, ptr addrspace(1) %wp0, align 16\n\
         \x20 %w1 = load <4 x float>, ptr addrspace(1) %wp1, align 16\n\
         \x20 %w2 = load <4 x float>, ptr addrspace(1) %wp2, align 16\n\
         \x20 %w3 = load <4 x float>, ptr addrspace(1) %wp3, align 16\n\
         \x20 %log2e = bitcast i32 {log2e_bits} to float\n"
    );
    let mut prev = "poison".to_owned();
    for c in 0..4u32 {
        let mut acc = String::new();
        for h in 0..4u32 {
            let _ = write!(
                out,
                "  %x{h}_{c} = extractelement <4 x float> %x{h}, i32 {c}\n\
                 \x20 %w{h}_{c} = extractelement <4 x float> %w{h}, i32 {c}\n\
                 \x20 %wn{h}_{c} = fneg float %w{h}_{c}\n\
                 \x20 %we{h}_{c} = fmul float %wn{h}_{c}, %log2e\n\
                 \x20 %wx{h}_{c} = call float @llvm.exp2.f32(float %we{h}_{c})\n\
                 \x20 %wd{h}_{c} = fadd float 1.0, %wx{h}_{c}\n\
                 \x20 %ws{h}_{c} = call float @llvm.amdgcn.rcp.f32(float %wd{h}_{c})\n\
                 \x20 %p{h}_{c} = fmul float %x{h}_{c}, %ws{h}_{c}\n"
            );
            if h == 0 {
                acc = format!("%p0_{c}");
            } else {
                let next_acc = format!("%a{h}_{c}");
                let _ = writeln!(out, "  {next_acc} = fadd float {acc}, %p{h}_{c}");
                acc = next_acc;
            }
        }
        let next_vec = format!("%out_{c}");
        let _ = write!(
            out,
            "  %s_{c} = fmul float %scale, {acc}\n\
             \x20 {next_vec} = insertelement <4 x float> {prev}, float %s_{c}, i32 {c}\n"
        );
        prev = next_vec;
    }
    let _ = write!(
        out,
        "  %d_tok_off = mul i64 %tok64, %sd1_b\n\
         \x20 %d_base_off = add i64 %d_tok_off, %v_bytes\n\
         \x20 %dp = getelementptr inbounds i8, ptr addrspace(1) %dst_ptr, i64 %d_base_off\n\
         \x20 store <4 x float> {prev}, ptr addrspace(1) %dp, align 16\n\
         \x20 br label %exit\n\n\
         exit:\n\
         \x20 ret void\n\
         }}\n\n"
    );
}

fn emit_dsv4_hc_post_w64_kernel(out: &mut String, attr_id: u32) {
    let log2e_bits = core::f32::consts::LOG2_E.to_bits() as i32;
    let _ = write!(
        out,
        "define amdgpu_kernel void @{GGML_DSV4_HC_POST_W64_KERNEL_NAME}(\
         ptr addrspace(1) %x_ptr, \
         ptr addrspace(1) %residual_ptr, \
         ptr addrspace(1) %post_ptr, \
         ptr addrspace(1) %dst_ptr, \
         i64 %sx1_b, i64 %sr1_b, i64 %sr2_b, i64 %sp0_b, i64 %sp1_b, i64 %sd1_b, i64 %sd2_b, \
         i32 %n_vec4, float %gate_scale_in, float %gate_scale_out, i32 %_pad) #{attr_id} {{\n\
         entry:\n\
         \x20 %wg_y = call i32 @llvm.amdgcn.workgroup.id.y()\n\
         \x20 %tok64 = zext i32 %wg_y to i64\n\
         \x20 %p_tok_off = mul i64 %tok64, %sp1_b\n\
         \x20 %pp0 = getelementptr inbounds i8, ptr addrspace(1) %post_ptr, i64 %p_tok_off\n\
         \x20 %pp1 = getelementptr inbounds i8, ptr addrspace(1) %pp0, i64 %sp0_b\n\
         \x20 %pp2 = getelementptr inbounds i8, ptr addrspace(1) %pp1, i64 %sp0_b\n\
         \x20 %pp3 = getelementptr inbounds i8, ptr addrspace(1) %pp2, i64 %sp0_b\n\
         \x20 %pv0 = load float, ptr addrspace(1) %pp0, align 4\n\
         \x20 %pv1 = load float, ptr addrspace(1) %pp1, align 4\n\
         \x20 %pv2 = load float, ptr addrspace(1) %pp2, align 4\n\
         \x20 %pv3 = load float, ptr addrspace(1) %pp3, align 4\n\
         \x20 %log2e = bitcast i32 {log2e_bits} to float\n"
    );
    for h in 0..4u32 {
        let _ = write!(
            out,
            "  %gp{h} = fmul float %gate_scale_in, %pv{h}\n\
             \x20 %gn{h} = fneg float %gp{h}\n\
             \x20 %ge{h} = fmul float %gn{h}, %log2e\n\
             \x20 %gx{h} = call float @llvm.exp2.f32(float %ge{h})\n\
             \x20 %gd{h} = fadd float 1.0, %gx{h}\n\
             \x20 %gs{h} = call float @llvm.amdgcn.rcp.f32(float %gd{h})\n\
             \x20 %g{h} = fmul float %gate_scale_out, %gs{h}\n"
        );
    }
    let _ = write!(
        out,
        "  %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %wg_x = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %wg_x64 = shl i32 %wg_x, 6\n\
         \x20 %v = add i32 %wg_x64, %tid\n\
         \x20 %in_bounds = icmp ult i32 %v, %n_vec4\n\
         \x20 br i1 %in_bounds, label %body, label %exit\n\n\
         body:\n\
         \x20 %v64 = zext i32 %v to i64\n\
         \x20 %v_bytes = shl i64 %v64, 4\n\
         \x20 %x_tok_off = mul i64 %tok64, %sx1_b\n\
         \x20 %x_off = add i64 %x_tok_off, %v_bytes\n\
         \x20 %xp = getelementptr inbounds i8, ptr addrspace(1) %x_ptr, i64 %x_off\n\
         \x20 %r_tok_off = mul i64 %tok64, %sr2_b\n\
         \x20 %r_off = add i64 %r_tok_off, %v_bytes\n\
         \x20 %rp0 = getelementptr inbounds i8, ptr addrspace(1) %residual_ptr, i64 %r_off\n\
         \x20 %rp1 = getelementptr inbounds i8, ptr addrspace(1) %rp0, i64 %sr1_b\n\
         \x20 %rp2 = getelementptr inbounds i8, ptr addrspace(1) %rp1, i64 %sr1_b\n\
         \x20 %rp3 = getelementptr inbounds i8, ptr addrspace(1) %rp2, i64 %sr1_b\n\
         \x20 %xv = load <4 x float>, ptr addrspace(1) %xp, align 16\n\
         \x20 %r0 = load <4 x float>, ptr addrspace(1) %rp0, align 16\n\
         \x20 %r1 = load <4 x float>, ptr addrspace(1) %rp1, align 16\n\
         \x20 %r2 = load <4 x float>, ptr addrspace(1) %rp2, align 16\n\
         \x20 %r3 = load <4 x float>, ptr addrspace(1) %rp3, align 16\n\
         \x20 %d_tok_off = mul i64 %tok64, %sd2_b\n\
         \x20 %d_off = add i64 %d_tok_off, %v_bytes\n\
         \x20 %dp0 = getelementptr inbounds i8, ptr addrspace(1) %dst_ptr, i64 %d_off\n\
         \x20 %dp1 = getelementptr inbounds i8, ptr addrspace(1) %dp0, i64 %sd1_b\n\
         \x20 %dp2 = getelementptr inbounds i8, ptr addrspace(1) %dp1, i64 %sd1_b\n\
         \x20 %dp3 = getelementptr inbounds i8, ptr addrspace(1) %dp2, i64 %sd1_b\n"
    );
    for h in 0..4u32 {
        let _ = write!(
            out,
            "  %gv_ins{h} = insertelement <4 x float> poison, float %g{h}, i32 0\n\
             \x20 %gv{h} = shufflevector <4 x float> %gv_ins{h}, <4 x float> poison, <4 x i32> zeroinitializer\n\
             \x20 %xs{h} = fmul <4 x float> %xv, %gv{h}\n\
             \x20 %out{h} = fadd <4 x float> %xs{h}, %r{h}\n\
             \x20 store <4 x float> %out{h}, ptr addrspace(1) %dp{h}, align 16\n"
        );
    }
    out.push_str("  br label %exit\n\nexit:\n  ret void\n}\n\n");
}

#[allow(clippy::too_many_arguments)]
fn emit_mm_ids_match_store(
    out: &mut String,
    pfx: &str,
    v_vec: &str,
    expert_var: &str,
    slot_base: &str,
    itc_in: &str,
    lt_mask: &str,
    store_sym: &str,
    is_wave64: bool,
    np_in: Option<&str>,
    done_lbl: &str,
) -> (String, Option<String>) {
    let mask_ty = if is_wave64 { "i64" } else { "i32" };
    let ballot_fn = if is_wave64 {
        "@llvm.amdgcn.ballot.i64"
    } else {
        "@llvm.amdgcn.ballot.i32"
    };
    let ctpop = |out: &mut String, dst: &str, src: &str| {
        if is_wave64 {
            let _ = writeln!(out, "  {dst}_64 = call i64 @llvm.ctpop.i64(i64 {src})");
            let _ = writeln!(out, "  {dst} = trunc i64 {dst}_64 to i32");
        } else {
            let _ = writeln!(out, "  {dst} = call i32 @llvm.ctpop.i32(i32 {src})");
        }
    };

    for c in 0..4 {
        let _ = writeln!(out, "  %{pfx}_v{c} = extractelement <4 x i32> {v_vec}, i32 {c}");
    }
    let np_out = if let Some(np_var) = np_in {
        for c in 0..4 {
            let _ = writeln!(
                out,
                "  %{pfx}_l{c} = icmp slt i32 %{pfx}_v{c}, {expert_var}\n\
                 \x20 %{pfx}_l{c}z = zext i1 %{pfx}_l{c} to i32"
            );
        }
        let _ = write!(
            out,
            "  %{pfx}_l01 = add i32 %{pfx}_l0z, %{pfx}_l1z\n\
             \x20 %{pfx}_l23 = add i32 %{pfx}_l2z, %{pfx}_l3z\n\
             \x20 %{pfx}_ls = add i32 %{pfx}_l01, %{pfx}_l23\n\
             \x20 %{pfx}_np_out = add i32 {np_var}, %{pfx}_ls\n"
        );
        Some(format!("%{pfx}_np_out"))
    } else {
        None
    };

    for c in 0..4 {
        let _ = writeln!(
            out,
            "  %{pfx}_e{c} = icmp eq i32 %{pfx}_v{c}, {expert_var}\n\
             \x20 %{pfx}_e{c}z = zext i1 %{pfx}_e{c} to i32"
        );
    }
    let _ = write!(
        out,
        "  %{pfx}_e01 = add i32 %{pfx}_e0z, %{pfx}_e1z\n\
         \x20 %{pfx}_e23 = add i32 %{pfx}_e2z, %{pfx}_e3z\n\
         \x20 %{pfx}_myn = add i32 %{pfx}_e01, %{pfx}_e23\n\
         \x20 %{pfx}_anye = icmp ne i32 %{pfx}_myn, 0\n\
         \x20 %{pfx}_anym = call {mask_ty} {ballot_fn}(i1 %{pfx}_anye)\n\
         \x20 %{pfx}_hasm = icmp ne {mask_ty} %{pfx}_anym, 0\n\
         \x20 br i1 %{pfx}_hasm, label %{pfx}_st, label %{done_lbl}\n\n\
         {pfx}_st:\n\
         \x20 %{pfx}_b0i = and i32 %{pfx}_myn, 1\n\
         \x20 %{pfx}_b1i = and i32 %{pfx}_myn, 2\n\
         \x20 %{pfx}_b2i = and i32 %{pfx}_myn, 4\n\
         \x20 %{pfx}_b0 = icmp ne i32 %{pfx}_b0i, 0\n\
         \x20 %{pfx}_b1 = icmp ne i32 %{pfx}_b1i, 0\n\
         \x20 %{pfx}_b2 = icmp ne i32 %{pfx}_b2i, 0\n\
         \x20 %{pfx}_p0 = call {mask_ty} {ballot_fn}(i1 %{pfx}_b0)\n\
         \x20 %{pfx}_p1 = call {mask_ty} {ballot_fn}(i1 %{pfx}_b1)\n\
         \x20 %{pfx}_p2 = call {mask_ty} {ballot_fn}(i1 %{pfx}_b2)\n\
         \x20 %{pfx}_m0 = and {mask_ty} %{pfx}_p0, {lt_mask}\n\
         \x20 %{pfx}_m1 = and {mask_ty} %{pfx}_p1, {lt_mask}\n\
         \x20 %{pfx}_m2 = and {mask_ty} %{pfx}_p2, {lt_mask}\n"
    );
    ctpop(out, &format!("%{pfx}_o0"), &format!("%{pfx}_m0"));
    ctpop(out, &format!("%{pfx}_o1r"), &format!("%{pfx}_m1"));
    ctpop(out, &format!("%{pfx}_o2r"), &format!("%{pfx}_m2"));
    ctpop(out, &format!("%{pfx}_t0"), &format!("%{pfx}_p0"));
    ctpop(out, &format!("%{pfx}_t1r"), &format!("%{pfx}_p1"));
    ctpop(out, &format!("%{pfx}_t2r"), &format!("%{pfx}_p2"));
    let _ = write!(
        out,
        "  %{pfx}_o1 = shl i32 %{pfx}_o1r, 1\n\
         \x20 %{pfx}_o2 = shl i32 %{pfx}_o2r, 2\n\
         \x20 %{pfx}_o01 = add i32 %{pfx}_o0, %{pfx}_o1\n\
         \x20 %{pfx}_off = add i32 %{pfx}_o01, %{pfx}_o2\n\
         \x20 %{pfx}_t1 = shl i32 %{pfx}_t1r, 1\n\
         \x20 %{pfx}_t2 = shl i32 %{pfx}_t2r, 2\n\
         \x20 %{pfx}_t01 = add i32 %{pfx}_t0, %{pfx}_t1\n\
         \x20 %{pfx}_tot = add i32 %{pfx}_t01, %{pfx}_t2\n\
         \x20 %{pfx}_idx0 = add i32 {itc_in}, %{pfx}_off\n"
    );
    let mut cur_idx = format!("%{pfx}_idx0");
    let mut cur_pred = format!("{pfx}_st");
    for c in 0..4 {
        let wr_lbl = format!("{pfx}_w{c}");
        let nx_lbl = if c == 3 {
            format!("{pfx}_w_done")
        } else {
            format!("{pfx}_wn{c}")
        };
        let _ = write!(
            out,
            "  br i1 %{pfx}_e{c}, label %{wr_lbl}, label %{nx_lbl}\n\n\
             {wr_lbl}:\n\
             \x20 %{pfx}_sp{c} = getelementptr inbounds [{GGML_MM_IDS_HELPER_8_STORE_CAP} x i32], ptr addrspace(3) @{store_sym}, i32 0, i32 {cur_idx}\n"
        );
        if c == 0 {
            let _ = writeln!(out, "  store i32 {slot_base}, ptr addrspace(3) %{pfx}_sp0, align 4");
        } else {
            let _ = writeln!(out, "  %{pfx}_sv{c} = add i32 {slot_base}, {c}");
            let _ = writeln!(
                out,
                "  store i32 %{pfx}_sv{c}, ptr addrspace(3) %{pfx}_sp{c}, align 4"
            );
        }
        let next_idx = if c < 3 {
            let _ = writeln!(out, "  %{pfx}_iw{c} = add i32 {cur_idx}, 1");
            format!("%{pfx}_iw{c}")
        } else {
            String::new()
        };
        let _ = write!(out, "  br label %{nx_lbl}\n\n{nx_lbl}:\n");
        if c < 3 {
            let _ = writeln!(
                out,
                "  %{pfx}_idx{} = phi i32 [ {cur_idx}, %{cur_pred} ], [ {next_idx}, %{wr_lbl} ]",
                c + 1
            );
            cur_idx = format!("%{pfx}_idx{}", c + 1);
        }
        cur_pred = nx_lbl;
    }
    let _ = write!(
        out,
        "  %{pfx}_itc_upd = add i32 {itc_in}, %{pfx}_tot\n\
         \x20 br label %{done_lbl}\n\n\
         {done_lbl}:\n\
         \x20 %{pfx}_itc_out = phi i32 [ {itc_in}, %{pfx}_proc ], [ %{pfx}_itc_upd, %{pfx}_w_done ]\n"
    );
    (format!("%{pfx}_itc_out"), np_out)
}

#[allow(clippy::too_many_arguments)]
fn emit_mm_ids_dump_store(
    out: &mut String,
    pfx: &str,
    np_total: &str,
    nd_in: &str,
    itc_cnt: &str,
    tid: &str,
    wave_size: u32,
    store_sym: &str,
    next_lbl: &str,
) -> String {
    let _ = write!(
        out,
        "  %{pfx}_base_out = add i32 {np_total}, {nd_in}\n\
         \x20 %{pfx}_go = icmp ult i32 {tid}, {itc_cnt}\n\
         \x20 br i1 %{pfx}_go, label %{pfx}_loop, label %{pfx}_done\n\n\
         {pfx}_loop:\n\
         \x20 %{pfx}_itc = phi i32 [ {tid}, %{pfx}_enter ], [ %{pfx}_itc_n, %{pfx}_latch ]\n\
         \x20 %{pfx}_sp = getelementptr inbounds [{GGML_MM_IDS_HELPER_8_STORE_CAP} x i32], ptr addrspace(3) @{store_sym}, i32 0, i32 %{pfx}_itc\n\
         \x20 %{pfx}_slot = load i32, ptr addrspace(3) %{pfx}_sp, align 4\n\
         \x20 %{pfx}_oi = add i32 %{pfx}_base_out, %{pfx}_itc\n\
         \x20 %{pfx}_oi64 = zext i32 %{pfx}_oi to i64\n\
         \x20 %{pfx}_dp = getelementptr inbounds i32, ptr addrspace(1) %ids_dst_ptr, i64 %{pfx}_oi64\n\
         \x20 store i32 %{pfx}_slot, ptr addrspace(1) %{pfx}_dp, align 4\n\
         \x20 br i1 %is_inv, label %{pfx}_inv, label %{pfx}_fwd\n\n\
         {pfx}_inv:\n\
         \x20 %{pfx}_sl64 = zext i32 %{pfx}_slot to i64\n\
         \x20 %{pfx}_ip = getelementptr inbounds i32, ptr addrspace(1) %ids_src1_ptr, i64 %{pfx}_sl64\n\
         \x20 store i32 %{pfx}_oi, ptr addrspace(1) %{pfx}_ip, align 4\n\
         \x20 br label %{pfx}_latch\n\n\
         {pfx}_fwd:\n\
         \x20 %{pfx}_it = lshr i32 %{pfx}_slot, 3\n\
         \x20 %{pfx}_iex = and i32 %{pfx}_slot, 7\n\
         \x20 br i1 %ch_is_1, label %{pfx}_fm1, label %{pfx}_fmc\n\n\
         {pfx}_fm1:\n\
         \x20 br label %{pfx}_fwr\n\n\
         {pfx}_fmc:\n\
         \x20 br i1 %ch_ge_8, label %{pfx}_fm8, label %{pfx}_fmd\n\n\
         {pfx}_fm8:\n\
         \x20 br label %{pfx}_fwr\n\n\
         {pfx}_fmd:\n\
         \x20 %{pfx}_rm = urem i32 %{pfx}_iex, %nchannels_y\n\
         \x20 br label %{pfx}_fwr\n\n\
         {pfx}_fwr:\n\
         \x20 %{pfx}_mod = phi i32 [ 0, %{pfx}_fm1 ], [ %{pfx}_iex, %{pfx}_fm8 ], [ %{pfx}_rm, %{pfx}_fmd ]\n\
         \x20 %{pfx}_it_s = mul i32 %{pfx}_it, %sis1\n\
         \x20 %{pfx}_fv = add i32 %{pfx}_it_s, %{pfx}_mod\n\
         \x20 %{pfx}_fp = getelementptr inbounds i32, ptr addrspace(1) %ids_src1_ptr, i64 %{pfx}_oi64\n\
         \x20 store i32 %{pfx}_fv, ptr addrspace(1) %{pfx}_fp, align 4\n\
         \x20 br label %{pfx}_latch\n\n\
         {pfx}_latch:\n\
         \x20 %{pfx}_itc_n = add i32 %{pfx}_itc, {wave_size}\n\
         \x20 %{pfx}_more = icmp ult i32 %{pfx}_itc_n, {itc_cnt}\n\
         \x20 br i1 %{pfx}_more, label %{pfx}_loop, label %{pfx}_done\n\n\
         {pfx}_done:\n\
         \x20 %{pfx}_nd_out = add i32 {nd_in}, {itc_cnt}\n\
         \x20 br label %{next_lbl}\n\n"
    );
    format!("%{pfx}_nd_out")
}

fn emit_mm_ids_helper_8_kernel(out: &mut String, target: IsaTarget, attr_idx: u32) {
    let kname = GGML_MM_IDS_HELPER_8_KERNEL_NAME;
    let store_sym = format!("{kname}.store");
    let is_wave64 = target.is_cdna();
    let wave_size = target.native_wave_size();
    let step_slots = wave_size * 4; // 256 on Wave64, 128 on Wave32
    let store_limit = GGML_MM_IDS_HELPER_8_STORE_CAP - step_slots; // 768 on Wave64, 896 on Wave32
    let mask_ty = if is_wave64 { "i64" } else { "i32" };

    let _ = write!(
        out,
        "@{store_sym} = internal addrspace(3) global [{GGML_MM_IDS_HELPER_8_STORE_CAP} x i32] undef, align 16\n\n\
         define amdgpu_kernel void @{kname}(\
         ptr addrspace(1) readonly %ids_ptr, \
         ptr addrspace(1) noalias %ids_src1_ptr, \
         ptr addrspace(1) noalias %ids_dst_ptr, \
         ptr addrspace(1) noalias %tile_spec_ptr, \
         ptr addrspace(1) %dst_ptr, \
         i64 %stride_channel_dst, i64 %stride_col_dst, \
         i32 %n_tokens, i32 %n_experts, i32 %nchannels_y, \
         i32 %sis1, i32 %nrows, \
         i32 %tw_x, i32 %tw_y, i32 %tw_z, \
         i32 %write_inverse, i32 %nblocks_zero, i32 %si1) #{attr_idx} {{\n\
         entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %wg_x = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %n_slots = shl i32 %n_tokens, 3\n\
         \x20 %si1_64 = zext i32 %si1 to i64\n\
         \x20 %is_zblk = icmp sgt i32 %wg_x, %n_experts\n\
         \x20 br i1 %is_zblk, label %zero_entry, label %expert_entry\n\n\
         zero_entry:\n\
         \x20 %z_t0 = sub i32 %wg_x, %n_experts\n\
         \x20 %z_it0 = add i32 %z_t0, -1\n\
         \x20 %z_it_ok = icmp slt i32 %z_it0, %n_tokens\n\
         \x20 %z_nr_ok = icmp sgt i32 %nrows, 0\n\
         \x20 %z_go = and i1 %z_it_ok, %z_nr_ok\n\
         \x20 br i1 %z_go, label %zero_tok_loop, label %exit\n\n\
         zero_tok_loop:\n\
         \x20 %z_it = phi i32 [ %z_it0, %zero_entry ], [ %z_it_next, %zero_tok_latch ]\n\
         \x20 %z_it64_ids = zext i32 %z_it to i64\n\
         \x20 %z_sb64 = mul i64 %z_it64_ids, %si1_64\n\
         \x20 %z_p0 = getelementptr inbounds i32, ptr addrspace(1) %ids_ptr, i64 %z_sb64\n\
         \x20 %z_v0 = load <4 x i32>, ptr addrspace(1) %z_p0, align 16\n\
         \x20 %z_p1 = getelementptr inbounds i32, ptr addrspace(1) %z_p0, i64 4\n\
         \x20 %z_v1 = load <4 x i32>, ptr addrspace(1) %z_p1, align 16\n\
         \x20 %z_or = or <4 x i32> %z_v0, %z_v1\n\
         \x20 %z_o0 = extractelement <4 x i32> %z_or, i32 0\n\
         \x20 %z_o1 = extractelement <4 x i32> %z_or, i32 1\n\
         \x20 %z_o2 = extractelement <4 x i32> %z_or, i32 2\n\
         \x20 %z_o3 = extractelement <4 x i32> %z_or, i32 3\n\
         \x20 %z_o01 = or i32 %z_o0, %z_o1\n\
         \x20 %z_o23 = or i32 %z_o2, %z_o3\n\
         \x20 %z_any = or i32 %z_o01, %z_o23\n\
         \x20 %z_has_neg = icmp slt i32 %z_any, 0\n\
         \x20 br i1 %z_has_neg, label %zero_neg_start, label %zero_tok_latch\n\n\
         zero_neg_start:\n\
         \x20 %z_it64 = zext i32 %z_it to i64\n\
         \x20 %z_col_off = mul i64 %z_it64, %stride_col_dst\n\
         \x20 %zi_ok0 = icmp slt i32 %tid, %nrows\n"
    );
    for iex in 0..8 {
        let vec = if iex < 4 { "%z_v0" } else { "%z_v1" };
        let el = iex & 3;
        let _ = writeln!(out, "  %z_id{iex} = extractelement <4 x i32> {vec}, i32 {el}");
    }
    let _ = write!(out, "  br label %z_e0\n\n");
    for iex in 0..8 {
        let next_e = if iex == 7 {
            "zero_tok_latch".to_owned()
        } else {
            format!("z_e{}", iex + 1)
        };
        let _ = write!(
            out,
            "z_e{iex}:\n\
             \x20 %z_neg{iex} = icmp slt i32 %z_id{iex}, 0\n\
             \x20 %z_do{iex} = and i1 %z_neg{iex}, %zi_ok0\n\
             \x20 br i1 %z_do{iex}, label %z_e{iex}_pre, label %{next_e}\n\n\
             z_e{iex}_pre:\n\
             \x20 %z_ch{iex} = mul i64 {iex}, %stride_channel_dst\n\
             \x20 %z_ro{iex} = add i64 %z_col_off, %z_ch{iex}\n\
             \x20 %z_rp{iex} = getelementptr inbounds float, ptr addrspace(1) %dst_ptr, i64 %z_ro{iex}\n\
             \x20 br label %z_e{iex}_lp\n\n\
             z_e{iex}_lp:\n\
             \x20 %z_i{iex} = phi i32 [ %tid, %z_e{iex}_pre ], [ %z_in{iex}, %z_e{iex}_lp ]\n\
             \x20 %z_i64_{iex} = zext i32 %z_i{iex} to i64\n\
             \x20 %z_dp{iex} = getelementptr inbounds float, ptr addrspace(1) %z_rp{iex}, i64 %z_i64_{iex}\n\
             \x20 store float 0.0, ptr addrspace(1) %z_dp{iex}, align 4\n\
             \x20 %z_in{iex} = add i32 %z_i{iex}, {wave_size}\n\
             \x20 %z_mr{iex} = icmp slt i32 %z_in{iex}, %nrows\n\
             \x20 br i1 %z_mr{iex}, label %z_e{iex}_lp, label %{next_e}\n\n"
        );
    }
    let _ = write!(
        out,
        "zero_tok_latch:\n\
         \x20 %z_it_next = add i32 %z_it, %nblocks_zero\n\
         \x20 %z_more = icmp slt i32 %z_it_next, %n_tokens\n\
         \x20 br i1 %z_more, label %zero_tok_loop, label %exit\n\n\
         expert_entry:\n\
         \x20 %is_neg1 = icmp eq i32 %wg_x, %n_experts\n\
         \x20 %expert = select i1 %is_neg1, i32 -1, i32 %wg_x\n\
         \x20 %is_inv = icmp ne i32 %write_inverse, 0\n\
         \x20 %ch_is_1 = icmp eq i32 %nchannels_y, 1\n\
         \x20 %ch_ge_8 = icmp sge i32 %nchannels_y, 8\n\
         \x20 %tid_x4 = shl i32 %tid, 2\n"
    );
    if is_wave64 {
        out.push_str(
            "  %tid64 = zext i32 %tid to i64\n\
             \x20 %lt_sh = shl i64 1, %tid64\n\
             \x20 %lt_mask = add i64 %lt_sh, -1\n",
        );
    } else {
        out.push_str(
            "  %lt_sh = shl i32 1, %tid\n\
             \x20 %lt_mask = add i32 %lt_sh, -1\n",
        );
    }
    let _ = write!(
        out,
        "  %has_slots = icmp sgt i32 %n_slots, 0\n\
         \x20 br i1 %has_slots, label %s1_hdr, label %finish_zero\n\n\
         finish_zero:\n\
         \x20 br label %tile_spec_check\n\n\
         s1_hdr:\n\
         \x20 %s1_base = phi i32 [ 0, %expert_entry ], [ %s1_base_next, %s1_next ]\n\
         \x20 %s1_np = phi i32 [ 0, %expert_entry ], [ %s1_np_out, %s1_next ]\n\
         \x20 %s1_itc = phi i32 [ 0, %expert_entry ], [ %s1_itc_out, %s1_next ]\n\
         \x20 %s1_in = icmp slt i32 %s1_base, %n_slots\n\
         \x20 %s1_fit = icmp ule i32 %s1_itc, {store_limit}\n\
         \x20 %s1_go = and i1 %s1_in, %s1_fit\n\
         \x20 br i1 %s1_go, label %s1_body, label %s1_done\n\n\
         s1_body:\n\
         \x20 %s1_s = add i32 %s1_base, %tid_x4\n\
         \x20 %s1_fc = add i32 %s1_base, {step_slots}\n\
         \x20 %s1_full = icmp sle i32 %s1_fc, %n_slots\n\
         \x20 br i1 %s1_full, label %s1_ld_full, label %s1_ld_tail\n\n\
         s1_ld_full:\n\
         \x20 %s1_it_f = lshr i32 %s1_s, 3\n\
         \x20 %s1_ex_f = and i32 %s1_s, 4\n\
         \x20 %s1_it64_f = zext i32 %s1_it_f to i64\n\
         \x20 %s1_ex64_f = zext i32 %s1_ex_f to i64\n\
         \x20 %s1_rb64_f = mul i64 %s1_it64_f, %si1_64\n\
         \x20 %s1_sf64 = add i64 %s1_rb64_f, %s1_ex64_f\n\
         \x20 %s1_pf = getelementptr inbounds i32, ptr addrspace(1) %ids_ptr, i64 %s1_sf64\n\
         \x20 %s1_vf = load <4 x i32>, ptr addrspace(1) %s1_pf, align 16\n\
         \x20 br label %s1_proc\n\n\
         s1_ld_tail:\n\
         \x20 %s1_lok = icmp slt i32 %s1_s, %n_slots\n\
         \x20 br i1 %s1_lok, label %s1_lt_in, label %s1_lt_oob\n\n\
         s1_lt_in:\n\
         \x20 %s1_it_t = lshr i32 %s1_s, 3\n\
         \x20 %s1_ex_t = and i32 %s1_s, 4\n\
         \x20 %s1_it64_t = zext i32 %s1_it_t to i64\n\
         \x20 %s1_ex64_t = zext i32 %s1_ex_t to i64\n\
         \x20 %s1_rb64_t = mul i64 %s1_it64_t, %si1_64\n\
         \x20 %s1_st64 = add i64 %s1_rb64_t, %s1_ex64_t\n\
         \x20 %s1_pt = getelementptr inbounds i32, ptr addrspace(1) %ids_ptr, i64 %s1_st64\n\
         \x20 %s1_vt = load <4 x i32>, ptr addrspace(1) %s1_pt, align 16\n\
         \x20 br label %s1_proc\n\n\
         s1_lt_oob:\n\
         \x20 br label %s1_proc\n\n\
         s1_proc:\n\
         \x20 %s1_v = phi <4 x i32> [ %s1_vf, %s1_ld_full ], [ %s1_vt, %s1_lt_in ], [ <i32 2147483647, i32 2147483647, i32 2147483647, i32 2147483647>, %s1_lt_oob ]\n"
    );
    let (s1_itc_out, s1_np_out) = emit_mm_ids_match_store(
        out,
        "s1",
        "%s1_v",
        "%expert",
        "%s1_s",
        "%s1_itc",
        "%lt_mask",
        &store_sym,
        is_wave64,
        Some("%s1_np"),
        "s1_next",
    );
    let s1_np_out = s1_np_out.expect("step 1 tracks nex_prev");
    let _ = write!(
        out,
        "  %s1_base_next = add i32 %s1_base, {step_slots}\n\
         \x20 br label %s1_hdr\n\n\
         s1_done:\n\
         \x20 %s1_more_np = icmp slt i32 %s1_base, %n_slots\n\
         \x20 br i1 %s1_more_np, label %s15_hdr, label %reduce_np\n\n\
         s15_hdr:\n\
         \x20 %s15_base = phi i32 [ %s1_base, %s1_done ], [ %s15_base_n, %s15_proc ]\n\
         \x20 %s15_np = phi i32 [ %s1_np, %s1_done ], [ %s15_np_out, %s15_proc ]\n\
         \x20 %s15_go = icmp slt i32 %s15_base, %n_slots\n\
         \x20 br i1 %s15_go, label %s15_body, label %reduce_np\n\n\
         s15_body:\n\
         \x20 %s15_s = add i32 %s15_base, %tid_x4\n\
         \x20 %s15_fc = add i32 %s15_base, {step_slots}\n\
         \x20 %s15_full = icmp sle i32 %s15_fc, %n_slots\n\
         \x20 br i1 %s15_full, label %s15_ld_full, label %s15_ld_tail\n\n\
         s15_ld_full:\n\
         \x20 %s15_it_f = lshr i32 %s15_s, 3\n\
         \x20 %s15_ex_f = and i32 %s15_s, 4\n\
         \x20 %s15_it64_f = zext i32 %s15_it_f to i64\n\
         \x20 %s15_ex64_f = zext i32 %s15_ex_f to i64\n\
         \x20 %s15_rb64_f = mul i64 %s15_it64_f, %si1_64\n\
         \x20 %s15_sf64 = add i64 %s15_rb64_f, %s15_ex64_f\n\
         \x20 %s15_pf = getelementptr inbounds i32, ptr addrspace(1) %ids_ptr, i64 %s15_sf64\n\
         \x20 %s15_vf = load <4 x i32>, ptr addrspace(1) %s15_pf, align 16\n\
         \x20 br label %s15_proc\n\n\
         s15_ld_tail:\n\
         \x20 %s15_lok = icmp slt i32 %s15_s, %n_slots\n\
         \x20 br i1 %s15_lok, label %s15_lt_in, label %s15_lt_oob\n\n\
         s15_lt_in:\n\
         \x20 %s15_it_t = lshr i32 %s15_s, 3\n\
         \x20 %s15_ex_t = and i32 %s15_s, 4\n\
         \x20 %s15_it64_t = zext i32 %s15_it_t to i64\n\
         \x20 %s15_ex64_t = zext i32 %s15_ex_t to i64\n\
         \x20 %s15_rb64_t = mul i64 %s15_it64_t, %si1_64\n\
         \x20 %s15_st64 = add i64 %s15_rb64_t, %s15_ex64_t\n\
         \x20 %s15_pt = getelementptr inbounds i32, ptr addrspace(1) %ids_ptr, i64 %s15_st64\n\
         \x20 %s15_vt = load <4 x i32>, ptr addrspace(1) %s15_pt, align 16\n\
         \x20 br label %s15_proc\n\n\
         s15_lt_oob:\n\
         \x20 br label %s15_proc\n\n\
         s15_proc:\n\
         \x20 %s15_v = phi <4 x i32> [ %s15_vf, %s15_ld_full ], [ %s15_vt, %s15_lt_in ], [ <i32 2147483647, i32 2147483647, i32 2147483647, i32 2147483647>, %s15_lt_oob ]\n\
         \x20 %s15_v0 = extractelement <4 x i32> %s15_v, i32 0\n\
         \x20 %s15_v1 = extractelement <4 x i32> %s15_v, i32 1\n\
         \x20 %s15_v2 = extractelement <4 x i32> %s15_v, i32 2\n\
         \x20 %s15_v3 = extractelement <4 x i32> %s15_v, i32 3\n\
         \x20 %s15_l0 = icmp slt i32 %s15_v0, %expert\n\
         \x20 %s15_l1 = icmp slt i32 %s15_v1, %expert\n\
         \x20 %s15_l2 = icmp slt i32 %s15_v2, %expert\n\
         \x20 %s15_l3 = icmp slt i32 %s15_v3, %expert\n\
         \x20 %s15_l0z = zext i1 %s15_l0 to i32\n\
         \x20 %s15_l1z = zext i1 %s15_l1 to i32\n\
         \x20 %s15_l2z = zext i1 %s15_l2 to i32\n\
         \x20 %s15_l3z = zext i1 %s15_l3 to i32\n\
         \x20 %s15_l01 = add i32 %s15_l0z, %s15_l1z\n\
         \x20 %s15_l23 = add i32 %s15_l2z, %s15_l3z\n\
         \x20 %s15_ls = add i32 %s15_l01, %s15_l23\n\
         \x20 %s15_np_out = add i32 %s15_np, %s15_ls\n\
         \x20 %s15_base_n = add i32 %s15_base, {step_slots}\n\
         \x20 br label %s15_hdr\n\n\
         reduce_np:\n\
         \x20 %np_v = phi i32 [ %s1_np, %s1_done ], [ %s15_np, %s15_hdr ]\n"
    );
    let mut np_cur = "%np_v".to_owned();
    for (step, mask) in [(16, 16415), (8, 8223), (4, 4127), (2, 2079), (1, 1055)] {
        let _ = write!(
            out,
            "  %np_sw_{step} = call i32 @llvm.amdgcn.ds.swizzle(i32 {np_cur}, i32 {mask})\n\
             \x20 %np_ad_{step} = add i32 {np_cur}, %np_sw_{step}\n"
        );
        np_cur = format!("%np_ad_{step}");
    }
    let np_total = if is_wave64 {
        let _ = write!(
            out,
            "  %np_bpl = xor i32 %tid, 32\n\
             \x20 %np_bpa = shl i32 %np_bpl, 2\n\
             \x20 %np_hi = call i32 @llvm.amdgcn.ds.bpermute(i32 %np_bpa, i32 {np_cur})\n\
             \x20 %np_tot = add i32 {np_cur}, %np_hi\n"
        );
        "%np_tot"
    } else {
        np_cur.as_str()
    };
    let _ = write!(out, "  br label %s2_enter\n\ns2_enter:\n");
    let s2_nd = emit_mm_ids_dump_store(
        out,
        "s2",
        np_total,
        "0",
        "%s1_itc",
        "%tid",
        wave_size,
        &store_sym,
        "s2_after",
    );
    let _ = write!(
        out,
        "s2_after:\n\
         \x20 br i1 %s1_more_np, label %s3_hdr, label %tile_spec_check\n\n\
         s3_hdr:\n\
         \x20 %s3_base = phi i32 [ %s1_base, %s2_after ], [ %s3_base_n, %s3_next ]\n\
         \x20 %s3_nd = phi i32 [ {s2_nd}, %s2_after ], [ %s3_nd_cur, %s3_next ]\n\
         \x20 %s3_itc = phi i32 [ 0, %s2_after ], [ %s3_itc_out, %s3_next ]\n\
         \x20 %s3_go = icmp slt i32 %s3_base, %n_slots\n\
         \x20 br i1 %s3_go, label %s3_chk_flush, label %s3_tail_flush_chk\n\n\
         s3_chk_flush:\n\
         \x20 %s3_need_fl = icmp ugt i32 %s3_itc, {store_limit}\n\
         \x20 br i1 %s3_need_fl, label %s3f_enter, label %s3_body\n\n\
         s3f_enter:\n"
    );
    let s3f_nd = emit_mm_ids_dump_store(
        out,
        "s3f",
        np_total,
        "%s3_nd",
        "%s3_itc",
        "%tid",
        wave_size,
        &store_sym,
        "s3_body",
    );
    let _ = write!(
        out,
        "s3_body:\n\
         \x20 %s3_nd_cur = phi i32 [ %s3_nd, %s3_chk_flush ], [ {s3f_nd}, %s3f_done ]\n\
         \x20 %s3_itc_cur = phi i32 [ %s3_itc, %s3_chk_flush ], [ 0, %s3f_done ]\n\
         \x20 %s3_s = add i32 %s3_base, %tid_x4\n\
         \x20 %s3_fc = add i32 %s3_base, {step_slots}\n\
         \x20 %s3_full = icmp sle i32 %s3_fc, %n_slots\n\
         \x20 br i1 %s3_full, label %s3_ld_full, label %s3_ld_tail\n\n\
         s3_ld_full:\n\
         \x20 %s3_it_f = lshr i32 %s3_s, 3\n\
         \x20 %s3_ex_f = and i32 %s3_s, 4\n\
         \x20 %s3_it64_f = zext i32 %s3_it_f to i64\n\
         \x20 %s3_ex64_f = zext i32 %s3_ex_f to i64\n\
         \x20 %s3_rb64_f = mul i64 %s3_it64_f, %si1_64\n\
         \x20 %s3_sf64 = add i64 %s3_rb64_f, %s3_ex64_f\n\
         \x20 %s3_pf = getelementptr inbounds i32, ptr addrspace(1) %ids_ptr, i64 %s3_sf64\n\
         \x20 %s3_vf = load <4 x i32>, ptr addrspace(1) %s3_pf, align 16\n\
         \x20 br label %s3_proc\n\n\
         s3_ld_tail:\n\
         \x20 %s3_lok = icmp slt i32 %s3_s, %n_slots\n\
         \x20 br i1 %s3_lok, label %s3_lt_in, label %s3_lt_oob\n\n\
         s3_lt_in:\n\
         \x20 %s3_it_t = lshr i32 %s3_s, 3\n\
         \x20 %s3_ex_t = and i32 %s3_s, 4\n\
         \x20 %s3_it64_t = zext i32 %s3_it_t to i64\n\
         \x20 %s3_ex64_t = zext i32 %s3_ex_t to i64\n\
         \x20 %s3_rb64_t = mul i64 %s3_it64_t, %si1_64\n\
         \x20 %s3_st64 = add i64 %s3_rb64_t, %s3_ex64_t\n\
         \x20 %s3_pt = getelementptr inbounds i32, ptr addrspace(1) %ids_ptr, i64 %s3_st64\n\
         \x20 %s3_vt = load <4 x i32>, ptr addrspace(1) %s3_pt, align 16\n\
         \x20 br label %s3_proc\n\n\
         s3_lt_oob:\n\
         \x20 br label %s3_proc\n\n\
         s3_proc:\n\
         \x20 %s3_v = phi <4 x i32> [ %s3_vf, %s3_ld_full ], [ %s3_vt, %s3_lt_in ], [ <i32 2147483647, i32 2147483647, i32 2147483647, i32 2147483647>, %s3_lt_oob ]\n"
    );
    let (s3_itc_out, _) = emit_mm_ids_match_store(
        out,
        "s3",
        "%s3_v",
        "%expert",
        "%s3_s",
        "%s3_itc_cur",
        "%lt_mask",
        &store_sym,
        is_wave64,
        None,
        "s3_next",
    );
    let _ = write!(
        out,
        "  %s3_base_n = add i32 %s3_base, {step_slots}\n\
         \x20 br label %s3_hdr\n\n\
         s3_tail_flush_chk:\n\
         \x20 %s3_has_rem = icmp ugt i32 %s3_itc, 0\n\
         \x20 br i1 %s3_has_rem, label %s3t_enter, label %tile_spec_check\n\n\
         s3t_enter:\n"
    );
    let s3t_nd = emit_mm_ids_dump_store(
        out,
        "s3t",
        np_total,
        "%s3_nd",
        "%s3_itc",
        "%tid",
        wave_size,
        &store_sym,
        "tile_spec_check",
    );
    // Avoid unused register warning when `emit_mm_ids_match_store` formats `%s1_itc_out` / `%s1_np_out`
    let _ = (s1_itc_out, s1_np_out, s3_itc_out, mask_ty);

    let _ = write!(
        out,
        "tile_spec_check:\n\
         \x20 %ts_np = phi i32 [ 0, %finish_zero ], [ {np_total}, %s2_after ], [ {np_total}, %s3_tail_flush_chk ], [ {np_total}, %s3t_done ]\n\
         \x20 %ts_nd = phi i32 [ 0, %finish_zero ], [ {s2_nd}, %s2_after ], [ %s3_nd, %s3_tail_flush_chk ], [ {s3t_nd}, %s3t_done ]\n\
         \x20 %is_l0 = icmp eq i32 %tid, 0\n\
         \x20 br i1 %is_l0, label %ts_init, label %exit\n\n\
         ts_init:\n\
         \x20 %ts_end = add i32 %ts_np, %ts_nd\n\
         \x20 %ts_min_lt = icmp slt i32 %tw_z, %ts_nd\n\
         \x20 %ts_min0 = select i1 %ts_min_lt, i32 %tw_z, i32 %ts_nd\n\
         \x20 %ts_ch0 = add i32 %ts_np, %ts_min0\n\
         \x20 %tw_zm1 = add i32 %tw_z, -1\n\
         \x20 %tw_x64 = zext i32 %tw_x to i64\n\
         \x20 br label %ts_hdr\n\n\
         ts_hdr:\n\
         \x20 %ts_cl = phi i32 [ %ts_np, %ts_init ], [ %ts_ch, %ts_body ]\n\
         \x20 %ts_ch = phi i32 [ %ts_ch0, %ts_init ], [ %ts_ch_n, %ts_body ]\n\
         \x20 %ts_in = add i32 %ts_cl, %tw_zm1\n\
         \x20 %ts_in64 = zext i32 %ts_in to i64\n\
         \x20 %ts_prod = mul i64 %ts_in64, %tw_x64\n\
         \x20 %ts_hi64 = lshr i64 %ts_prod, 32\n\
         \x20 %ts_hi = trunc i64 %ts_hi64 to i32\n\
         \x20 %ts_sum = add i32 %ts_hi, %ts_in\n\
         \x20 %ts_seam = lshr i32 %ts_sum, %tw_y\n\
         \x20 %ts_scol = mul i32 %ts_seam, %tw_z\n\
         \x20 %ts_more = icmp sgt i32 %ts_ch, %ts_scol\n\
         \x20 br i1 %ts_more, label %ts_body, label %ts_after\n\n\
         ts_body:\n\
         \x20 %ts_ch_w = select i1 %is_neg1, i32 %ts_cl, i32 %ts_ch\n\
         \x20 %ts_v0 = insertelement <4 x i32> undef, i32 %expert, i32 0\n\
         \x20 %ts_v1 = insertelement <4 x i32> %ts_v0, i32 %ts_cl, i32 1\n\
         \x20 %ts_v2 = insertelement <4 x i32> %ts_v1, i32 %ts_ch_w, i32 2\n\
         \x20 %ts_v3 = insertelement <4 x i32> %ts_v2, i32 0, i32 3\n\
         \x20 %ts_sm64 = zext i32 %ts_seam to i64\n\
         \x20 %ts_p = getelementptr inbounds <4 x i32>, ptr addrspace(1) %tile_spec_ptr, i64 %ts_sm64\n\
         \x20 store <4 x i32> %ts_v3, ptr addrspace(1) %ts_p, align 16\n\
         \x20 %ts_ch_c = add i32 %ts_ch, %tw_z\n\
         \x20 %ts_ch_lt = icmp slt i32 %ts_ch_c, %ts_end\n\
         \x20 %ts_ch_n = select i1 %ts_ch_lt, i32 %ts_ch_c, i32 %ts_end\n\
         \x20 br label %ts_hdr\n\n\
         ts_after:\n\
         \x20 br i1 %is_neg1, label %exit, label %ts_extra\n\n\
         ts_extra:\n\
         \x20 %ex_in = add i32 %n_slots, %tw_zm1\n\
         \x20 %ex_in64 = zext i32 %ex_in to i64\n\
         \x20 %ex_prod = mul i64 %ex_in64, %tw_x64\n\
         \x20 %ex_hi64 = lshr i64 %ex_prod, 32\n\
         \x20 %ex_hi = trunc i64 %ex_hi64 to i32\n\
         \x20 %ex_sum = add i32 %ex_hi, %ex_in\n\
         \x20 %ex_base = lshr i32 %ex_sum, %tw_y\n\
         \x20 %ex_idx = add i32 %ex_base, %expert\n\
         \x20 %ex_i64 = zext i32 %ex_idx to i64\n\
         \x20 %ex_v0 = insertelement <4 x i32> undef, i32 %expert, i32 0\n\
         \x20 %ex_v1 = insertelement <4 x i32> %ex_v0, i32 %ts_cl, i32 1\n\
         \x20 %ex_v2 = insertelement <4 x i32> %ex_v1, i32 %ts_ch, i32 2\n\
         \x20 %ex_v3 = insertelement <4 x i32> %ex_v2, i32 0, i32 3\n\
         \x20 %ex_p = getelementptr inbounds <4 x i32>, ptr addrspace(1) %tile_spec_ptr, i64 %ex_i64\n\
         \x20 store <4 x i32> %ex_v3, ptr addrspace(1) %ex_p, align 16\n\
         \x20 br label %exit\n\n\
         exit:\n\
         \x20 ret void\n\
         }}\n\n"
    );
}

fn emit_unary_gated_mmq_q8_1_d4_kernel(out: &mut String, attr_idx: u32) {
    // Fused `unary_gated_op_kernel<op_silu, float>` + `quantize_mmq_q8_1<float, D4, scatter=false>`.
    // 128 threads/WG = 4 `block_q8_1_mmq` blocks/WG, 8 lanes × `<4 x float>` per 32-elem sub-block.
    // 0 B LDS, 0 barriers, 0 software `fdiv`s (uses `exp2` + `v_rcp_f32` for both SiLU and quant).
    const SW8: [(u32, u32); 3] = [(4, 4127), (2, 2079), (1, 1055)];
    let log2e_bits = std::f32::consts::LOG2_E.to_bits();
    let inv127_bits = (1.0f32 / 127.0f32).to_bits();
    let kname = GGML_UNARY_GATED_MMQ_D4_KERNEL_NAME;
    let _ = writeln!(
        out,
        "define amdgpu_kernel void @{kname}(\
         ptr addrspace(1) readonly %x_ptr, ptr addrspace(1) readonly %g_ptr, \
         ptr addrspace(1) writeonly %dst_f32_ptr, ptr addrspace(1) noalias writeonly %vy_ptr, \
         i32 %n_cols, i32 %nrows, i32 %o0, i32 %o1, i32 %ne0, i32 %s01, \
         i32 %_pad0, i32 %_pad1) #{attr_idx} {{"
    );
    let _ = write!(
        out,
        "entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %wg_x = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %wg_y = call i32 @llvm.amdgcn.workgroup.id.y()\n\
         \x20 %wg_y128 = shl i32 %wg_y, 7\n\
         \x20 %tidx = add i32 %wg_y128, %tid\n\
         \x20 %i0 = shl i32 %tidx, 2\n\
         \x20 %i0_ok = icmp ult i32 %i0, %ne0\n\
         \x20 %row_ok = icmp ult i32 %wg_x, %nrows\n\
         \x20 %ok = and i1 %i0_ok, %row_ok\n\
         \x20 br i1 %ok, label %active, label %exit\n\n\
         active:\n\
         \x20 %log2e = bitcast i32 {log2e_bits} to float\n\
         \x20 %row64 = zext i32 %wg_x to i64\n\
         \x20 %i0_64 = zext i32 %i0 to i64\n\
         \x20 %o0_64 = zext i32 %o0 to i64\n\
         \x20 %o1_64 = zext i32 %o1 to i64\n\
         \x20 %s01_64 = zext i32 %s01 to i64\n\
         \x20 %x_base = mul i64 %row64, %o0_64\n\
         \x20 %x_off = add i64 %x_base, %i0_64\n\
         \x20 %g_base = mul i64 %row64, %o1_64\n\
         \x20 %g_off = add i64 %g_base, %i0_64\n\
         \x20 %d_base = mul i64 %row64, %s01_64\n\
         \x20 %d_off = add i64 %d_base, %i0_64\n\
         \x20 %has_f32 = icmp ne ptr addrspace(1) %dst_f32_ptr, null\n\
         \x20 %i0_p3 = add i32 %i0, 3\n\
         \x20 %full_vec = icmp ult i32 %i0_p3, %n_cols\n\
         \x20 br i1 %full_vec, label %load_vec4, label %check_tail\n\n\
         load_vec4:\n\
         \x20 %xvp = getelementptr inbounds float, ptr addrspace(1) %x_ptr, i64 %x_off\n\
         \x20 %gvp = getelementptr inbounds float, ptr addrspace(1) %g_ptr, i64 %g_off\n\
         \x20 %xv4 = load <4 x float>, ptr addrspace(1) %xvp, align 4\n\
         \x20 %gv4 = load <4 x float>, ptr addrspace(1) %gvp, align 4\n"
    );
    for c in 0..4 {
        let _ = write!(
            out,
            "  %vx{c} = extractelement <4 x float> %xv4, i32 {c}\n\
             \x20 %vg{c} = extractelement <4 x float> %gv4, i32 {c}\n\
             \x20 %nx{c} = fsub float 0.0, %vx{c}\n\
             \x20 %nl{c} = fmul float %nx{c}, %log2e\n\
             \x20 %ex{c} = call float @llvm.exp2.f32(float %nl{c})\n\
             \x20 %dn{c} = fadd float 1.0, %ex{c}\n\
             \x20 %rc{c} = call float @llvm.amdgcn.rcp.f32(float %dn{c})\n\
             \x20 %sg{c} = fmul float %vx{c}, %rc{c}\n\
             \x20 %vf{c} = fmul float %sg{c}, %vg{c}\n"
        );
    }
    out.push_str(
        "  br i1 %has_f32, label %wr_f32_vec4, label %quant\n\n\
         wr_f32_vec4:\n\
         \x20 %fv0 = insertelement <4 x float> poison, float %vf0, i32 0\n\
         \x20 %fv1 = insertelement <4 x float> %fv0, float %vf1, i32 1\n\
         \x20 %fv2 = insertelement <4 x float> %fv1, float %vf2, i32 2\n\
         \x20 %fv3 = insertelement <4 x float> %fv2, float %vf3, i32 3\n\
         \x20 %fvp = getelementptr inbounds float, ptr addrspace(1) %dst_f32_ptr, i64 %d_off\n\
         \x20 store <4 x float> %fv3, ptr addrspace(1) %fvp, align 4\n\
         \x20 br label %quant\n\n\
         check_tail:\n\
         \x20 %any_tail = icmp ult i32 %i0, %n_cols\n\
         \x20 br i1 %any_tail, label %load_tail0, label %zero_vals\n\n",
    );
    // Scalar tail handling for c = 0, 1, 2 (c = 3 cannot be in-bounds when full_vec is false).
    for c in 0..3 {
        let ld_lbl = format!("load_tail{c}");
        let wr_lbl = format!("tl{c}_wr");
        let merge_lbl = format!("tl{c}_m");
        let next_lbl = if c < 2 {
            format!("tl{}_chk", c + 1)
        } else {
            "tail_done".to_owned()
        };
        let off_c = if c == 0 {
            ("%x_off".to_owned(), "%g_off".to_owned(), "%d_off".to_owned())
        } else {
            let _ = write!(
                out,
                "tl{c}_chk:\n\
                 \x20 %i0_p{c} = add i32 %i0, {c}\n\
                 \x20 %ok{c} = icmp ult i32 %i0_p{c}, %n_cols\n\
                 \x20 br i1 %ok{c}, label %{ld_lbl}, label %tl{c}_z\n\n\
                 tl{c}_z:\n\
                 \x20 br label %{merge_lbl}\n\n"
            );
            (format!("%x_t{c}"), format!("%g_t{c}"), format!("%d_t{c}"))
        };
        let _ = writeln!(out, "{ld_lbl}:");
        if c > 0 {
            let _ = write!(
                out,
                "  %x_t{c} = add i64 %x_off, {c}\n\
                 \x20 %g_t{c} = add i64 %g_off, {c}\n\
                 \x20 %d_t{c} = add i64 %d_off, {c}\n"
            );
        }
        let _ = write!(
            out,
            "  %xp{c} = getelementptr inbounds float, ptr addrspace(1) %x_ptr, i64 {}\n\
             \x20 %gp{c} = getelementptr inbounds float, ptr addrspace(1) %g_ptr, i64 {}\n\
             \x20 %tx{c} = load float, ptr addrspace(1) %xp{c}, align 4\n\
             \x20 %tg{c} = load float, ptr addrspace(1) %gp{c}, align 4\n\
             \x20 %tnx{c} = fsub float 0.0, %tx{c}\n\
             \x20 %tnl{c} = fmul float %tnx{c}, %log2e\n\
             \x20 %tex{c} = call float @llvm.exp2.f32(float %tnl{c})\n\
             \x20 %tdn{c} = fadd float 1.0, %tex{c}\n\
             \x20 %trc{c} = call float @llvm.amdgcn.rcp.f32(float %tdn{c})\n\
             \x20 %tsg{c} = fmul float %tx{c}, %trc{c}\n\
             \x20 %tv{c} = fmul float %tsg{c}, %tg{c}\n\
             \x20 br i1 %has_f32, label %{wr_lbl}, label %{merge_lbl}\n\n\
             {wr_lbl}:\n\
             \x20 %fp{c} = getelementptr inbounds float, ptr addrspace(1) %dst_f32_ptr, i64 {}\n\
             \x20 store float %tv{c}, ptr addrspace(1) %fp{c}, align 4\n\
             \x20 br label %{merge_lbl}\n\n\
             {merge_lbl}:\n",
            off_c.0, off_c.1, off_c.2
        );
        if c == 0 {
            let _ = write!(
                out,
                "  %vt0 = phi float [ %tv0, %{ld_lbl} ], [ %tv0, %{wr_lbl} ]\n\
                 \x20 br label %{next_lbl}\n\n"
            );
        } else {
            let _ = write!(
                out,
                "  %vt{c} = phi float [ %tv{c}, %{ld_lbl} ], [ %tv{c}, %{wr_lbl} ], [ 0.0, %tl{c}_z ]\n\
                 \x20 br label %{next_lbl}\n\n"
            );
        }
    }
    out.push_str(
        "tail_done:\n\
         \x20 br label %quant\n\n\
         zero_vals:\n\
         \x20 br label %quant\n\n\
         quant:\n\
         \x20 %v0 = phi float [ %vf0, %load_vec4 ], [ %vf0, %wr_f32_vec4 ], [ %vt0, %tail_done ], [ 0.0, %zero_vals ]\n\
         \x20 %v1 = phi float [ %vf1, %load_vec4 ], [ %vf1, %wr_f32_vec4 ], [ %vt1, %tail_done ], [ 0.0, %zero_vals ]\n\
         \x20 %v2 = phi float [ %vf2, %load_vec4 ], [ %vf2, %wr_f32_vec4 ], [ %vt2, %tail_done ], [ 0.0, %zero_vals ]\n\
         \x20 %v3 = phi float [ %vf3, %load_vec4 ], [ %vf3, %wr_f32_vec4 ], [ 0.0, %tail_done ], [ 0.0, %zero_vals ]\n\
         \x20 %a0 = call float @llvm.fabs.f32(float %v0)\n\
         \x20 %a1 = call float @llvm.fabs.f32(float %v1)\n\
         \x20 %a2 = call float @llvm.fabs.f32(float %v2)\n\
         \x20 %a3 = call float @llvm.fabs.f32(float %v3)\n\
         \x20 %m01 = call float @llvm.maxnum.f32(float %a0, float %a1)\n\
         \x20 %m23 = call float @llvm.maxnum.f32(float %a2, float %a3)\n\
         \x20 %am0 = call float @llvm.maxnum.f32(float %m01, float %m23)\n",
    );
    let amax = emit_swizzle_reduce_f32(out, "ugm_mx", "%am0", &SW8, true);
    let _ = write!(
        out,
        "  %inv127 = bitcast i32 {inv127_bits} to float\n\
         \x20 %qd = fmul float {amax}, %inv127\n\
         \x20 %qnz = fcmp one float {amax}, 0.0\n\
         \x20 %amax_rcp = call float @llvm.amdgcn.rcp.f32(float {amax})\n\
         \x20 %qinv_r = fmul float 127.0, %amax_rcp\n\
         \x20 %qinv = select i1 %qnz, float %qinv_r, float 0.0\n"
    );
    for c in 0..4 {
        let _ = write!(
            out,
            "  %qsc{c} = fmul float %v{c}, %qinv\n\
             \x20 %qrd{c} = call float @llvm.round.f32(float %qsc{c})\n\
             \x20 %qcl_lo{c} = call float @llvm.maxnum.f32(float %qrd{c}, float -127.0)\n\
             \x20 %qcl{c} = call float @llvm.minnum.f32(float %qcl_lo{c}, float 127.0)\n\
             \x20 %qi{c} = fptosi float %qcl{c} to i32\n"
        );
    }
    out.push_str(
        "  %q0_u = and i32 %qi0, 255\n\
         \x20 %q1_u = and i32 %qi1, 255\n\
         \x20 %q1_s = shl i32 %q1_u, 8\n\
         \x20 %q2_u = and i32 %qi2, 255\n\
         \x20 %q2_s = shl i32 %q2_u, 16\n\
         \x20 %q3_s = shl i32 %qi3, 24\n\
         \x20 %q01 = or i32 %q0_u, %q1_s\n\
         \x20 %q23 = or i32 %q2_s, %q3_s\n\
         \x20 %qpak = or i32 %q01, %q23\n\
         \x20 %ib0 = lshr i64 %i0_64, 7\n\
         \x20 %nrows64 = zext i32 %nrows to i64\n\
         \x20 %blk_row = mul i64 %ib0, %nrows64\n\
         \x20 %blk_idx = add i64 %blk_row, %row64\n\
         \x20 %blk_i32_off = mul i64 %blk_idx, 36\n\
         \x20 %lane32 = and i32 %tid, 31\n\
         \x20 %lane32_64 = zext i32 %lane32 to i64\n\
         \x20 %q_w_off = add i64 %lane32_64, 4\n\
         \x20 %q_i32_off = add i64 %blk_i32_off, %q_w_off\n\
         \x20 %qp = getelementptr inbounds i32, ptr addrspace(1) %vy_ptr, i64 %q_i32_off\n\
         \x20 store i32 %qpak, ptr addrspace(1) %qp, align 4\n\
         \x20 %qd_i32 = bitcast float %qd to i32\n\
         \x20 %d_sw8 = call i32 @llvm.amdgcn.ds.swizzle(i32 %qd_i32, i32 8223)\n\
         \x20 %d_sw16_0 = call i32 @llvm.amdgcn.ds.swizzle(i32 %qd_i32, i32 16415)\n\
         \x20 %d_sw16_1 = call i32 @llvm.amdgcn.ds.swizzle(i32 %d_sw8, i32 16415)\n\
         \x20 %is_l0 = icmp eq i32 %lane32, 0\n\
         \x20 br i1 %is_l0, label %wr_d, label %exit\n\n\
         wr_d:\n\
         \x20 %d1_f = bitcast i32 %d_sw8 to float\n\
         \x20 %d2_f = bitcast i32 %d_sw16_0 to float\n\
         \x20 %d3_f = bitcast i32 %d_sw16_1 to float\n\
         \x20 %dv0 = insertelement <4 x float> poison, float %qd, i32 0\n\
         \x20 %dv1 = insertelement <4 x float> %dv0, float %d1_f, i32 1\n\
         \x20 %dv2 = insertelement <4 x float> %dv1, float %d2_f, i32 2\n\
         \x20 %dv3 = insertelement <4 x float> %dv2, float %d3_f, i32 3\n\
         \x20 %dp = getelementptr inbounds i32, ptr addrspace(1) %vy_ptr, i64 %blk_i32_off\n\
         \x20 store <4 x float> %dv3, ptr addrspace(1) %dp, align 16\n\
         \x20 br label %exit\n\n\
         exit:\n\
         \x20 ret void\n\
         }\n\n",
    );
}

fn emit_rms_norm_f32_w64_kernel(out: &mut String, target: IsaTarget, attr_idx: u32) {
    // Standalone 2D-grid Wave64/Wave32 vectorized `<4 x float>` `rms_norm_f32`.
    // 0 B LDS, 0 barriers, 0 software `fdiv`s (uses host `inv_ncols` + `@llvm.amdgcn.rsq.f32`).
    // - Wave64 `pair_mode` (`flags & 1`): 2 rows/WG (32 lanes/row, 1× `<4 x float>` for `ncols <= 128`).
    // - Full-wave mode (`!pair_mode`): 1 row/WG (`lanes` = 64 on CDNA, 32 on RDNA), VGPR-cached up to
    //   `lanes * 32` floats (`2048` on Wave64, `1024` on Wave32), 2-pass loop above that.
    const SW32: [(u32, u32); 5] = [(16, 16415), (8, 8223), (4, 4127), (2, 2079), (1, 1055)];
    let is_wave64 = target.is_cdna();
    let lanes: u32 = if is_wave64 { 64 } else { 32 };
    let vgpr_max_vec4: u32 = lanes * 8;
    let kname = GGML_RMS_NORM_F32_W64_KERNEL_NAME;
    // Omit `readonly`/`writeonly`/`noalias` on `%x_ptr`/`%dst_ptr` to preserve ordering for in-place RMSNorm.
    let _ = writeln!(
        out,
        "define amdgpu_kernel void @{kname}(\
         ptr addrspace(1) %x_ptr, ptr addrspace(1) %dst_ptr, \
         ptr addrspace(1) readonly %mul_ptr, ptr addrspace(1) readonly %add_ptr, \
         i64 %stride_row_x, i64 %stride_ch_x, \
         i64 %mul_stride_row, i64 %mul_stride_ch, \
         i64 %add_stride_row, i64 %add_stride_ch, \
         i32 %ncols, i32 %nrows, i32 %nchannels, \
         float %inv_ncols, float %eps, float %scale_out, \
         i32 %flags, i32 %_pad) #{attr_idx} {{"
    );

    let emit_scale_mul_add_store_v4 =
        |out: &mut String,
         pfx: &str,
         xv: &str,
         pre_scale: &str,
         post_scale: &str,
         i4_64: &str,
         dst_row: &str,
         mul_row: &str,
         add_row: &str,
         next_lbl: &str| {
            let _ = write!(
                out,
                "  %{pfx}_ps_v0 = insertelement <4 x float> poison, float {pre_scale}, i32 0\n\
                 \x20 %{pfx}_ps_v = shufflevector <4 x float> %{pfx}_ps_v0, <4 x float> poison, <4 x i32> zeroinitializer\n\
                 \x20 %{pfx}_v0 = fmul <4 x float> {xv}, %{pfx}_ps_v\n\
                 \x20 br i1 %has_mul, label %{pfx}_mul, label %{pfx}_mul_m\n\n\
                 {pfx}_mul:\n\
                 \x20 %{pfx}_mp = getelementptr inbounds <4 x float>, ptr addrspace(1) {mul_row}, i64 {i4_64}\n\
                 \x20 %{pfx}_mv = load <4 x float>, ptr addrspace(1) %{pfx}_mp, align 4\n\
                 \x20 %{pfx}_vm = fmul <4 x float> %{pfx}_v0, %{pfx}_mv\n\
                 \x20 br label %{pfx}_mul_m\n\n\
                 {pfx}_mul_m:\n\
                 \x20 %{pfx}_v1 = phi <4 x float> [ %{pfx}_v0, %{pfx}_mul_from ], [ %{pfx}_vm, %{pfx}_mul ]\n\
                 \x20 br i1 %has_add, label %{pfx}_add, label %{pfx}_add_m\n\n\
                 {pfx}_add:\n\
                 \x20 %{pfx}_ap = getelementptr inbounds <4 x float>, ptr addrspace(1) {add_row}, i64 {i4_64}\n\
                 \x20 %{pfx}_av = load <4 x float>, ptr addrspace(1) %{pfx}_ap, align 4\n\
                 \x20 %{pfx}_va = fadd <4 x float> %{pfx}_v1, %{pfx}_av\n\
                 \x20 br label %{pfx}_add_m\n\n\
                 {pfx}_add_m:\n\
                 \x20 %{pfx}_v2 = phi <4 x float> [ %{pfx}_v1, %{pfx}_mul_m ], [ %{pfx}_va, %{pfx}_add ]\n\
                 \x20 %{pfx}_po_v0 = insertelement <4 x float> poison, float {post_scale}, i32 0\n\
                 \x20 %{pfx}_po_v = shufflevector <4 x float> %{pfx}_po_v0, <4 x float> poison, <4 x i32> zeroinitializer\n\
                 \x20 %{pfx}_v3 = fmul <4 x float> %{pfx}_v2, %{pfx}_po_v\n\
                 \x20 %{pfx}_vout = select i1 %add_and_scale, <4 x float> %{pfx}_v3, <4 x float> %{pfx}_v2\n\
                 \x20 %{pfx}_dp = getelementptr inbounds <4 x float>, ptr addrspace(1) {dst_row}, i64 {i4_64}\n\
                 \x20 store <4 x float> %{pfx}_vout, ptr addrspace(1) %{pfx}_dp, align 4\n\
                 \x20 br label %{next_lbl}\n\n"
            );
        };

    let _ = write!(
        out,
        "entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %wg_x = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %wg_y = call i32 @llvm.amdgcn.workgroup.id.y()\n\
         \x20 %ch_ok = icmp ult i32 %wg_y, %nchannels\n\
         \x20 %ncols4 = lshr i32 %ncols, 2\n\
         \x20 %has_mul = icmp ne ptr addrspace(1) %mul_ptr, null\n\
         \x20 %has_add = icmp ne ptr addrspace(1) %add_ptr, null\n\
         \x20 %f_as = and i32 %flags, 2\n\
         \x20 %add_and_scale = icmp ne i32 %f_as, 0\n"
    );
    if is_wave64 {
        out.push_str(
            "  %f_pair = and i32 %flags, 1\n\
             \x20 %is_pair = icmp ne i32 %f_pair, 0\n\
             \x20 br i1 %is_pair, label %pair_entry, label %full_entry\n\n",
        );
        // Wave64 pair_mode: 2 rows per wave (subwarp 0 = lanes 0..31, subwarp 1 = lanes 32..63).
        let _ = write!(
            out,
            "pair_entry:\n\
             \x20 %p_sw = lshr i32 %tid, 5\n\
             \x20 %p_l32 = and i32 %tid, 31\n\
             \x20 %p_wgx2 = shl i32 %wg_x, 1\n\
             \x20 %p_row = add i32 %p_wgx2, %p_sw\n\
             \x20 %p_row_ok = icmp ult i32 %p_row, %nrows\n\
             \x20 %p_ok = and i1 %p_row_ok, %ch_ok\n\
             \x20 br i1 %p_ok, label %pair_active, label %exit\n\n\
             pair_active:\n\
             \x20 %p_row64 = zext i32 %p_row to i64\n\
             \x20 %p_ch64 = zext i32 %wg_y to i64\n\
             \x20 %p_nr64 = zext i32 %nrows to i64\n\
             \x20 %p_nc64 = zext i32 %ncols to i64\n\
             \x20 %p_xr = mul i64 %p_row64, %stride_row_x\n\
             \x20 %p_xc = mul i64 %p_ch64, %stride_ch_x\n\
             \x20 %p_xoff = add i64 %p_xr, %p_xc\n\
             \x20 %p_xrow = getelementptr inbounds float, ptr addrspace(1) %x_ptr, i64 %p_xoff\n\
             \x20 %p_dr0 = mul i64 %p_ch64, %p_nr64\n\
             \x20 %p_dr1 = add i64 %p_dr0, %p_row64\n\
             \x20 %p_doff = mul i64 %p_dr1, %p_nc64\n\
             \x20 %p_drow = getelementptr inbounds float, ptr addrspace(1) %dst_ptr, i64 %p_doff\n\
             \x20 %p_mr = mul i64 %p_row64, %mul_stride_row\n\
             \x20 %p_mc = mul i64 %p_ch64, %mul_stride_ch\n\
             \x20 %p_moff = add i64 %p_mr, %p_mc\n\
             \x20 %p_mrow = getelementptr inbounds float, ptr addrspace(1) %mul_ptr, i64 %p_moff\n\
             \x20 %p_ar = mul i64 %p_row64, %add_stride_row\n\
             \x20 %p_ac = mul i64 %p_ch64, %add_stride_ch\n\
             \x20 %p_aoff = add i64 %p_ar, %p_ac\n\
             \x20 %p_arow = getelementptr inbounds float, ptr addrspace(1) %add_ptr, i64 %p_aoff\n\
             \x20 %p_in = icmp ult i32 %p_l32, %ncols4\n\
             \x20 %p_l32_64 = zext i32 %p_l32 to i64\n\
             \x20 br i1 %p_in, label %pair_ld, label %pair_red\n\n\
             pair_ld:\n\
             \x20 %p_xp = getelementptr inbounds <4 x float>, ptr addrspace(1) %p_xrow, i64 %p_l32_64\n\
             \x20 %p_xv_l = load <4 x float>, ptr addrspace(1) %p_xp, align 4\n\
             \x20 %p_x0 = extractelement <4 x float> %p_xv_l, i32 0\n\
             \x20 %p_x1 = extractelement <4 x float> %p_xv_l, i32 1\n\
             \x20 %p_x2 = extractelement <4 x float> %p_xv_l, i32 2\n\
             \x20 %p_x3 = extractelement <4 x float> %p_xv_l, i32 3\n\
             \x20 %p_s0 = fmul float %p_x0, %p_x0\n\
             \x20 %p_s1 = call float @llvm.fma.f32(float %p_x1, float %p_x1, float %p_s0)\n\
             \x20 %p_s2 = call float @llvm.fma.f32(float %p_x2, float %p_x2, float %p_s1)\n\
             \x20 %p_s3 = call float @llvm.fma.f32(float %p_x3, float %p_x3, float %p_s2)\n\
             \x20 br label %pair_red\n\n\
             pair_red:\n\
             \x20 %p_xv = phi <4 x float> [ %p_xv_l, %pair_ld ], [ zeroinitializer, %pair_active ]\n\
             \x20 %p_sq0 = phi float [ %p_s3, %pair_ld ], [ 0.0, %pair_active ]\n"
        );
        let p_tot_sq = emit_swizzle_reduce_f32(out, "pr_sq", "%p_sq0", &SW32, false);
        let _ = write!(
            out,
            "  %p_mean = fmul float {p_tot_sq}, %inv_ncols\n\
             \x20 %p_var = fadd float %p_mean, %eps\n\
             \x20 %p_rsq = call float @llvm.amdgcn.rsq.f32(float %p_var)\n\
             \x20 %p_rsqs = fmul float %p_rsq, %scale_out\n\
             \x20 %p_pre = select i1 %add_and_scale, float %p_rsq, float %p_rsqs\n\
             \x20 br i1 %p_in, label %pr_mul_from, label %exit\n\n\
             pr_mul_from:\n"
        );
        emit_scale_mul_add_store_v4(
            out,
            "pr",
            "%p_xv",
            "%p_pre",
            "%scale_out",
            "%p_l32_64",
            "%p_drow",
            "%p_mrow",
            "%p_arow",
            "exit",
        );
    } else {
        out.push_str("  br label %full_entry\n\n");
    }

    // Full-wave mode: 1 row per WG (`lanes` = 64 on Wave64, 32 on Wave32).
    let _ = write!(
        out,
        "full_entry:\n\
         \x20 %f_row_ok = icmp ult i32 %wg_x, %nrows\n\
         \x20 %f_ok = and i1 %f_row_ok, %ch_ok\n\
         \x20 br i1 %f_ok, label %full_active, label %exit\n\n\
         full_active:\n\
         \x20 %f_row64 = zext i32 %wg_x to i64\n\
         \x20 %f_ch64 = zext i32 %wg_y to i64\n\
         \x20 %f_nr64 = zext i32 %nrows to i64\n\
         \x20 %f_nc64 = zext i32 %ncols to i64\n\
         \x20 %f_xr = mul i64 %f_row64, %stride_row_x\n\
         \x20 %f_xc = mul i64 %f_ch64, %stride_ch_x\n\
         \x20 %f_xoff = add i64 %f_xr, %f_xc\n\
         \x20 %f_xrow = getelementptr inbounds float, ptr addrspace(1) %x_ptr, i64 %f_xoff\n\
         \x20 %f_dr0 = mul i64 %f_ch64, %f_nr64\n\
         \x20 %f_dr1 = add i64 %f_dr0, %f_row64\n\
         \x20 %f_doff = mul i64 %f_dr1, %f_nc64\n\
         \x20 %f_drow = getelementptr inbounds float, ptr addrspace(1) %dst_ptr, i64 %f_doff\n\
         \x20 %f_mr = mul i64 %f_row64, %mul_stride_row\n\
         \x20 %f_mc = mul i64 %f_ch64, %mul_stride_ch\n\
         \x20 %f_moff = add i64 %f_mr, %f_mc\n\
         \x20 %f_mrow = getelementptr inbounds float, ptr addrspace(1) %mul_ptr, i64 %f_moff\n\
         \x20 %f_ar = mul i64 %f_row64, %add_stride_row\n\
         \x20 %f_ac = mul i64 %f_ch64, %add_stride_ch\n\
         \x20 %f_aoff = add i64 %f_ar, %f_ac\n\
         \x20 %f_arow = getelementptr inbounds float, ptr addrspace(1) %add_ptr, i64 %f_aoff\n\
         \x20 %fast_vgpr = icmp ule i32 %ncols4, {vgpr_max_vec4}\n\
         \x20 br i1 %fast_vgpr, label %fg0_chk, label %slow_sq_init\n\n"
    );
    for k in 0..8u32 {
        let base4 = k * lanes;
        let prev_sq = if k == 0 {
            "0.0".to_owned()
        } else {
            format!("%fg{}_sq", k - 1)
        };
        let next_lbl = if k == 7 {
            "fg_reduce".to_owned()
        } else {
            format!("fg{}_chk", k + 1)
        };
        let _ = write!(
            out,
            "fg{k}_chk:\n\
             \x20 %fg{k}_i4 = add i32 %tid, {base4}\n\
             \x20 %fg{k}_ok = icmp ult i32 %fg{k}_i4, %ncols4\n\
             \x20 br i1 %fg{k}_ok, label %fg{k}_ld, label %fg{k}_done\n\n\
             fg{k}_ld:\n\
             \x20 %fg{k}_i4_64 = zext i32 %fg{k}_i4 to i64\n\
             \x20 %fg{k}_xp = getelementptr inbounds <4 x float>, ptr addrspace(1) %f_xrow, i64 %fg{k}_i4_64\n\
             \x20 %fg{k}_xv_ld = load <4 x float>, ptr addrspace(1) %fg{k}_xp, align 4\n\
             \x20 %fg{k}_x0 = extractelement <4 x float> %fg{k}_xv_ld, i32 0\n\
             \x20 %fg{k}_x1 = extractelement <4 x float> %fg{k}_xv_ld, i32 1\n\
             \x20 %fg{k}_x2 = extractelement <4 x float> %fg{k}_xv_ld, i32 2\n\
             \x20 %fg{k}_x3 = extractelement <4 x float> %fg{k}_xv_ld, i32 3\n\
             \x20 %fg{k}_s0 = call float @llvm.fma.f32(float %fg{k}_x0, float %fg{k}_x0, float {prev_sq})\n\
             \x20 %fg{k}_s1 = call float @llvm.fma.f32(float %fg{k}_x1, float %fg{k}_x1, float %fg{k}_s0)\n\
             \x20 %fg{k}_s2 = call float @llvm.fma.f32(float %fg{k}_x2, float %fg{k}_x2, float %fg{k}_s1)\n\
             \x20 %fg{k}_s3 = call float @llvm.fma.f32(float %fg{k}_x3, float %fg{k}_x3, float %fg{k}_s2)\n\
             \x20 br label %fg{k}_done\n\n\
             fg{k}_done:\n\
             \x20 %fg{k}_xv = phi <4 x float> [ zeroinitializer, %fg{k}_chk ], [ %fg{k}_xv_ld, %fg{k}_ld ]\n\
             \x20 %fg{k}_sq = phi float [ {prev_sq}, %fg{k}_chk ], [ %fg{k}_s3, %fg{k}_ld ]\n\
             \x20 br label %{next_lbl}\n\n"
        );
    }
    out.push_str(
        "fg_reduce:\n\
         \x20 br label %full_red\n\n\
         slow_sq_init:\n\
         \x20 %sl_ok0 = icmp ult i32 %tid, %ncols4\n\
         \x20 br i1 %sl_ok0, label %slow_sq_loop, label %full_red\n\n\
         slow_sq_loop:\n\
         \x20 %sl_i4 = phi i32 [ %tid, %slow_sq_init ], [ %sl_i4_next, %slow_sq_loop ]\n\
         \x20 %sl_acc = phi float [ 0.0, %slow_sq_init ], [ %sl_s3, %slow_sq_loop ]\n\
         \x20 %sl_i4_64 = zext i32 %sl_i4 to i64\n\
         \x20 %sl_xp = getelementptr inbounds <4 x float>, ptr addrspace(1) %f_xrow, i64 %sl_i4_64\n\
         \x20 %sl_xv = load <4 x float>, ptr addrspace(1) %sl_xp, align 4\n\
         \x20 %sl_x0 = extractelement <4 x float> %sl_xv, i32 0\n\
         \x20 %sl_x1 = extractelement <4 x float> %sl_xv, i32 1\n\
         \x20 %sl_x2 = extractelement <4 x float> %sl_xv, i32 2\n\
         \x20 %sl_x3 = extractelement <4 x float> %sl_xv, i32 3\n\
         \x20 %sl_s0 = call float @llvm.fma.f32(float %sl_x0, float %sl_x0, float %sl_acc)\n\
         \x20 %sl_s1 = call float @llvm.fma.f32(float %sl_x1, float %sl_x1, float %sl_s0)\n\
         \x20 %sl_s2 = call float @llvm.fma.f32(float %sl_x2, float %sl_x2, float %sl_s1)\n\
         \x20 %sl_s3 = call float @llvm.fma.f32(float %sl_x3, float %sl_x3, float %sl_s2)\n",
    );
    let _ = write!(
        out,
        "  %sl_i4_next = add i32 %sl_i4, {lanes}\n\
         \x20 %sl_more = icmp ult i32 %sl_i4_next, %ncols4\n\
         \x20 br i1 %sl_more, label %slow_sq_loop, label %full_red\n\n\
         full_red:\n\
         \x20 %f_sq0 = phi float [ %fg7_sq, %fg_reduce ], [ 0.0, %slow_sq_init ], [ %sl_s3, %slow_sq_loop ]\n"
    );
    for k in 0..8u32 {
        let _ = writeln!(
            out,
            "  %all_xv_{k} = phi <4 x float> [ %fg{k}_xv, %fg_reduce ], [ zeroinitializer, %slow_sq_init ], [ zeroinitializer, %slow_sq_loop ]"
        );
    }
    let mut f_tot_sq = emit_swizzle_reduce_f32(out, "fl_sq", "%f_sq0", &SW32, false);
    if is_wave64 {
        let _ = write!(
            out,
            "  %fl_peer = xor i32 %tid, 32\n\
             \x20 %fl_bpa = shl i32 %fl_peer, 2\n\
             \x20 %fl_b32 = bitcast float {f_tot_sq} to i32\n\
             \x20 %fl_bpi = call i32 @llvm.amdgcn.ds.bpermute(i32 %fl_bpa, i32 %fl_b32)\n\
             \x20 %fl_bpf = bitcast i32 %fl_bpi to float\n\
             \x20 %fl_all = fadd float {f_tot_sq}, %fl_bpf\n"
        );
        f_tot_sq = "%fl_all".to_owned();
    }
    let _ = write!(
        out,
        "  %f_mean = fmul float {f_tot_sq}, %inv_ncols\n\
         \x20 %f_var = fadd float %f_mean, %eps\n\
         \x20 %f_rsq = call float @llvm.amdgcn.rsq.f32(float %f_var)\n\
         \x20 %f_rsqs = fmul float %f_rsq, %scale_out\n\
         \x20 %f_pre = select i1 %add_and_scale, float %f_rsq, float %f_rsqs\n\
         \x20 br i1 %fast_vgpr, label %fq0_chk, label %slow_q_init\n\n"
    );
    for k in 0..8u32 {
        let base4 = k * lanes;
        let next_lbl = if k == 7 {
            "exit".to_owned()
        } else {
            format!("fq{}_chk", k + 1)
        };
        let pfx = format!("fq{k}");
        let _ = write!(
            out,
            "fq{k}_chk:\n\
             \x20 %fq{k}_i4 = add i32 %tid, {base4}\n\
             \x20 %fq{k}_ok = icmp ult i32 %fq{k}_i4, %ncols4\n\
             \x20 br i1 %fq{k}_ok, label %{pfx}_mul_from, label %{next_lbl}\n\n\
             {pfx}_mul_from:\n\
             \x20 %fq{k}_i4_64 = zext i32 %fq{k}_i4 to i64\n"
        );
        emit_scale_mul_add_store_v4(
            out,
            &pfx,
            &format!("%all_xv_{k}"),
            "%f_pre",
            "%scale_out",
            &format!("%fq{k}_i4_64"),
            "%f_drow",
            "%f_mrow",
            "%f_arow",
            &next_lbl,
        );
    }
    let _ = write!(
        out,
        "slow_q_init:\n\
         \x20 %sq_ok0 = icmp ult i32 %tid, %ncols4\n\
         \x20 br i1 %sq_ok0, label %slow_q_loop, label %exit\n\n\
         slow_q_loop:\n\
         \x20 %sq_i4 = phi i32 [ %tid, %slow_q_init ], [ %sq_i4_next, %slow_q_next ]\n\
         \x20 %sq_i4_64 = zext i32 %sq_i4 to i64\n\
         \x20 %sq_xp = getelementptr inbounds <4 x float>, ptr addrspace(1) %f_xrow, i64 %sq_i4_64\n\
         \x20 %sq_xv = load <4 x float>, ptr addrspace(1) %sq_xp, align 4\n\
         \x20 br label %sq_mul_from\n\n\
         sq_mul_from:\n"
    );
    emit_scale_mul_add_store_v4(
        out,
        "sq",
        "%sq_xv",
        "%f_pre",
        "%scale_out",
        "%sq_i4_64",
        "%f_drow",
        "%f_mrow",
        "%f_arow",
        "slow_q_next",
    );
    let _ = write!(
        out,
        "slow_q_next:\n\
         \x20 %sq_i4_next = add i32 %sq_i4, {lanes}\n\
         \x20 %sq_more = icmp ult i32 %sq_i4_next, %ncols4\n\
         \x20 br i1 %sq_more, label %slow_q_loop, label %exit\n\n\
         exit:\n\
         \x20 ret void\n\
         }}\n\n"
    );
}

fn emit_unary_silu_q8_1_kernel(out: &mut String, attr_idx: u32) {
    const LOG2E_F64: &str = "0x3FF7154760000000";
    const INV_127_F64: &str = "0x3F80204080000000";
    const SW32: [(u32, u32); 5] = [(16, 16415), (8, 8223), (4, 4127), (2, 2079), (1, 1055)];
    let kname = GGML_UNARY_SILU_Q8_1_KERNEL_NAME;
    let _ = writeln!(
        out,
        "define amdgpu_kernel void @{kname}(\
         ptr addrspace(1) readonly %x_ptr, \
         ptr addrspace(1) writeonly %dst_f32_ptr, ptr addrspace(1) noalias writeonly %dst_q8_1_ptr, \
         i32 %n_cols, i32 %nrows, i32 %kx_padded, i32 %stride_row_q8_blocks, \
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
         \x20 %nc64 = zext i32 %n_cols to i64\n\
         \x20 %xb = mul i64 %row64, %nc64\n\
         \x20 %xi = add i64 %xb, %col64\n\
         \x20 %xp = getelementptr inbounds float, ptr addrspace(1) %x_ptr, i64 %xi\n\
         \x20 %xv = load float, ptr addrspace(1) %xp, align 4\n",
    );
    let _ = write!(
        out,
        "  %neg_x = fsub float 0.0, %xv\n\
         \x20 %nx_l2 = fmul float %neg_x, {LOG2E_F64}\n\
         \x20 %exp_nx = call float @llvm.exp2.f32(float %nx_l2)\n\
         \x20 %sig_den = fadd float 1.0, %exp_nx\n\
         \x20 %sig_rcp = call float @llvm.amdgcn.rcp.f32(float %sig_den)\n\
         \x20 %sv_calc = fmul float %xv, %sig_rcp\n\
         \x20 %has_f32 = icmp ne ptr addrspace(1) %dst_f32_ptr, null\n\
         \x20 br i1 %has_f32, label %wr_f32, label %quant\n\n\
         wr_f32:\n\
         \x20 %fp = getelementptr inbounds float, ptr addrspace(1) %dst_f32_ptr, i64 %xi\n\
         \x20 store float %sv_calc, ptr addrspace(1) %fp, align 4\n\
         \x20 br label %quant\n\n\
         quant:\n\
         \x20 %sv = phi float [ 0.0, %calc ], [ %sv_calc, %do_silu ], [ %sv_calc, %wr_f32 ]\n\
         \x20 %abs_sv = call float @llvm.fabs.f32(float %sv)\n"
    );
    let amax = emit_swizzle_reduce_f32(out, "us_mx", "%abs_sv", &SW32, true);
    let _ = write!(
        out,
        "  %qd = fmul float {amax}, {INV_127_F64}\n\
         \x20 %qnz = fcmp one float {amax}, 0.0\n\
         \x20 %q_rcp = call float @llvm.amdgcn.rcp.f32(float {amax})\n\
         \x20 %invd_r = fmul float %q_rcp, 127.0\n\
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
            "  %us_ssw_{step} = call i32 @llvm.amdgcn.ds.swizzle(i32 {scur}, i32 {mask})\n\
             \x20 %us_ss_{step} = add i32 {scur}, %us_ssw_{step}\n"
        );
        scur = format!("%us_ss_{step}");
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

/// Emits zero-barrier, zero-LDS, `rcp.f32` Wave64/Wave32 `quantize_q8_1<float>` using 8 lanes
/// per Q8_1 block (`<4 x float>` coalesced load + 3-step `ds_swizzle` + single `i32` `qs` store).
fn emit_quantize_q8_1_f32_kernel(out: &mut String, attr_idx: u32) {
    const INV_127_F64: &str = "0x3F80204080000000";
    const SW8: [(u32, u32); 3] = [(4, 4127), (2, 2079), (1, 1055)];
    let kname = GGML_QUANTIZE_Q8_1_F32_KERNEL_NAME;
    let _ = writeln!(
        out,
        "define amdgpu_kernel void @{kname}(\
         ptr addrspace(1) noalias readonly %x_ptr, \
         ptr addrspace(1) noalias writeonly %vy_ptr, \
         i64 %s01_elems, i32 %n_cols, i32 %nrows, i32 %n_blks_row, i32 %_pad) #{attr_idx} {{"
    );
    out.push_str(
        "entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %wg_x = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %wg_y = call i32 @llvm.amdgcn.workgroup.id.y()\n\
         \x20 %row_ok = icmp ult i32 %wg_y, %nrows\n\
         \x20 %grp = lshr i32 %tid, 3\n\
         \x20 %lane8 = and i32 %tid, 7\n\
         \x20 %blk_wg = shl i32 %wg_x, 3\n\
         \x20 %blk = add i32 %blk_wg, %grp\n\
         \x20 %blk_ok = icmp ult i32 %blk, %n_blks_row\n\
         \x20 %active = and i1 %row_ok, %blk_ok\n\
         \x20 br i1 %active, label %calc, label %exit\n\n\
         calc:\n\
         \x20 %col0 = shl i32 %blk, 5\n\
         \x20 %lane4 = shl i32 %lane8, 2\n\
         \x20 %col = add i32 %col0, %lane4\n\
         \x20 %col_ok = icmp ult i32 %col, %n_cols\n\
         \x20 %row64 = zext i32 %wg_y to i64\n\
         \x20 %col64 = zext i32 %col to i64\n\
         \x20 br i1 %col_ok, label %do_load, label %quant\n\n\
         do_load:\n\
         \x20 %xb = mul i64 %row64, %s01_elems\n\
         \x20 %xi = add i64 %xb, %col64\n\
         \x20 %xp = getelementptr inbounds float, ptr addrspace(1) %x_ptr, i64 %xi\n\
         \x20 %xv = load <4 x float>, ptr addrspace(1) %xp, align 4\n\
         \x20 br label %quant\n\n\
         quant:\n\
         \x20 %vec = phi <4 x float> [ zeroinitializer, %calc ], [ %xv, %do_load ]\n\
         \x20 %x0 = extractelement <4 x float> %vec, i32 0\n\
         \x20 %x1 = extractelement <4 x float> %vec, i32 1\n\
         \x20 %x2 = extractelement <4 x float> %vec, i32 2\n\
         \x20 %x3 = extractelement <4 x float> %vec, i32 3\n\
         \x20 %a0 = call float @llvm.fabs.f32(float %x0)\n\
         \x20 %a1 = call float @llvm.fabs.f32(float %x1)\n\
         \x20 %a2 = call float @llvm.fabs.f32(float %x2)\n\
         \x20 %a3 = call float @llvm.fabs.f32(float %x3)\n\
         \x20 %m01 = call float @llvm.maxnum.f32(float %a0, float %a1)\n\
         \x20 %m23 = call float @llvm.maxnum.f32(float %a2, float %a3)\n\
         \x20 %mloc = call float @llvm.maxnum.f32(float %m01, float %m23)\n",
    );
    let amax = emit_swizzle_reduce_f32(out, "qq_mx", "%mloc", &SW8, true);
    let _ = write!(
        out,
        "  %qd = fmul float {amax}, {INV_127_F64}\n\
         \x20 %qnz = fcmp one float {amax}, 0.0\n\
         \x20 %q_rcp = call float @llvm.amdgcn.rcp.f32(float {amax})\n\
         \x20 %invd_r = fmul float %q_rcp, 127.0\n\
         \x20 %qinv = select i1 %qnz, float %invd_r, float 0.0\n\
         \x20 %sc0 = fmul float %x0, %qinv\n\
         \x20 %sc1 = fmul float %x1, %qinv\n\
         \x20 %sc2 = fmul float %x2, %qinv\n\
         \x20 %sc3 = fmul float %x3, %qinv\n\
         \x20 %rd0 = call float @llvm.round.f32(float %sc0)\n\
         \x20 %rd1 = call float @llvm.round.f32(float %sc1)\n\
         \x20 %rd2 = call float @llvm.round.f32(float %sc2)\n\
         \x20 %rd3 = call float @llvm.round.f32(float %sc3)\n\
         \x20 %q0 = fptosi float %rd0 to i32\n\
         \x20 %q1 = fptosi float %rd1 to i32\n\
         \x20 %q2 = fptosi float %rd2 to i32\n\
         \x20 %q3 = fptosi float %rd3 to i32\n\
         \x20 %sum01 = add i32 %q0, %q1\n\
         \x20 %sum23 = add i32 %q2, %q3\n\
         \x20 %sloc = add i32 %sum01, %sum23\n\
         \x20 %b0 = and i32 %q0, 255\n\
         \x20 %b1r = and i32 %q1, 255\n\
         \x20 %b1 = shl i32 %b1r, 8\n\
         \x20 %b2r = and i32 %q2, 255\n\
         \x20 %b2 = shl i32 %b2r, 16\n\
         \x20 %b3 = shl i32 %q3, 24\n\
         \x20 %p01 = or i32 %b0, %b1\n\
         \x20 %p23 = or i32 %b2, %b3\n\
         \x20 %qs_word = or i32 %p01, %p23\n\
         \x20 %srq64 = zext i32 %n_blks_row to i64\n\
         \x20 %blk64 = zext i32 %blk to i64\n\
         \x20 %qblk0 = mul i64 %row64, %srq64\n\
         \x20 %qblk = add i64 %qblk0, %blk64\n\
         \x20 %qbyte = mul i64 %qblk, 36\n\
         \x20 %lane_off = add i32 %lane4, 4\n\
         \x20 %lane_off64 = zext i32 %lane_off to i64\n\
         \x20 %qoff = add i64 %qbyte, %lane_off64\n\
         \x20 %qp = getelementptr inbounds i8, ptr addrspace(1) %vy_ptr, i64 %qoff\n\
         \x20 store i32 %qs_word, ptr addrspace(1) %qp, align 4\n"
    );
    let mut scur = "%sloc".to_owned();
    for (step, mask) in SW8 {
        let _ = write!(
            out,
            "  %qq_ssw_{step} = call i32 @llvm.amdgcn.ds.swizzle(i32 {scur}, i32 {mask})\n\
             \x20 %qq_ss_{step} = add i32 {scur}, %qq_ssw_{step}\n"
        );
        scur = format!("%qq_ss_{step}");
    }
    let _ = write!(
        out,
        "  %is_l0 = icmp eq i32 %lane8, 0\n\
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
         \x20 %dsp = getelementptr inbounds i8, ptr addrspace(1) %vy_ptr, i64 %qbyte\n\
         \x20 store i32 %ds32, ptr addrspace(1) %dsp, align 4\n\
         \x20 br label %exit\n\n\
         exit:\n\
         \x20 ret void\n\
         }}\n\n"
    );
}

/// Emits fused `unary_gated_op_kernel<op_sigmoid, float>` + `quantize_q8_1<float>`:
/// 128 threads/WG = 16 Q8_1 blocks/WG = 512 floats/WG, 8 lanes × `<4 x float>` per block.
/// 0 B LDS, 0 barriers, 0 software `fdiv`s (`exp2` + `v_rcp_f32`), optional `dst_f32_ptr`.
fn emit_unary_gated_sigmoid_q8_1_f32_kernel(out: &mut String, attr_idx: u32) {
    const SW8: [(u32, u32); 3] = [(4, 4127), (2, 2079), (1, 1055)];
    let log2e_bits = std::f32::consts::LOG2_E.to_bits();
    let inv127_bits = (1.0f32 / 127.0f32).to_bits();
    let kname = GGML_UNARY_GATED_SIGMOID_Q8_1_KERNEL_NAME;
    let _ = writeln!(
        out,
        "define amdgpu_kernel void @{kname}(\
         ptr addrspace(1) readonly %x_ptr, ptr addrspace(1) readonly %g_ptr, \
         ptr addrspace(1) writeonly %dst_f32_ptr, ptr addrspace(1) noalias writeonly %dst_q8_1_ptr, \
         i32 %n_cols, i32 %nrows, i32 %o0, i32 %o1, i32 %kx_padded, i32 %stride_row_q8_blocks, \
         i32 %_pad0, i32 %_pad1) #{attr_idx} {{"
    );
    let _ = write!(
        out,
        "entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %wg_x = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %wg_y = call i32 @llvm.amdgcn.workgroup.id.y()\n\
         \x20 %row_ok = icmp ult i32 %wg_y, %nrows\n\
         \x20 %grp = lshr i32 %tid, 3\n\
         \x20 %lane8 = and i32 %tid, 7\n\
         \x20 %blk_wg = shl i32 %wg_x, 4\n\
         \x20 %blk = add i32 %blk_wg, %grp\n\
         \x20 %n_blks = lshr i32 %kx_padded, 5\n\
         \x20 %blk_ok = icmp ult i32 %blk, %n_blks\n\
         \x20 %active = and i1 %row_ok, %blk_ok\n\
         \x20 br i1 %active, label %calc, label %exit\n\n\
         calc:\n\
         \x20 %log2e = bitcast i32 {log2e_bits} to float\n\
         \x20 %col0 = shl i32 %blk, 5\n\
         \x20 %lane4 = shl i32 %lane8, 2\n\
         \x20 %col = add i32 %col0, %lane4\n\
         \x20 %row64 = zext i32 %wg_y to i64\n\
         \x20 %col64 = zext i32 %col to i64\n\
         \x20 %o0_64 = zext i32 %o0 to i64\n\
         \x20 %o1_64 = zext i32 %o1 to i64\n\
         \x20 %nc64 = zext i32 %n_cols to i64\n\
         \x20 %xb = mul i64 %row64, %o0_64\n\
         \x20 %x_off = add i64 %xb, %col64\n\
         \x20 %gb = mul i64 %row64, %o1_64\n\
         \x20 %g_off = add i64 %gb, %col64\n\
         \x20 %fb = mul i64 %row64, %nc64\n\
         \x20 %f_off = add i64 %fb, %col64\n\
         \x20 %has_f32 = icmp ne ptr addrspace(1) %dst_f32_ptr, null\n\
         \x20 %col_p3 = add i32 %col, 3\n\
         \x20 %full_vec = icmp ult i32 %col_p3, %n_cols\n\
         \x20 br i1 %full_vec, label %load_vec4, label %check_tail\n\n\
         load_vec4:\n\
         \x20 %xvp = getelementptr inbounds float, ptr addrspace(1) %x_ptr, i64 %x_off\n\
         \x20 %gvp = getelementptr inbounds float, ptr addrspace(1) %g_ptr, i64 %g_off\n\
         \x20 %xv4 = load <4 x float>, ptr addrspace(1) %xvp, align 4\n\
         \x20 %gv4 = load <4 x float>, ptr addrspace(1) %gvp, align 4\n"
    );
    for c in 0..4 {
        let _ = write!(
            out,
            "  %vx{c} = extractelement <4 x float> %xv4, i32 {c}\n\
             \x20 %vg{c} = extractelement <4 x float> %gv4, i32 {c}\n\
             \x20 %nx{c} = fsub float 0.0, %vx{c}\n\
             \x20 %nl{c} = fmul float %nx{c}, %log2e\n\
             \x20 %ex{c} = call float @llvm.exp2.f32(float %nl{c})\n\
             \x20 %dn{c} = fadd float 1.0, %ex{c}\n\
             \x20 %sg{c} = call float @llvm.amdgcn.rcp.f32(float %dn{c})\n\
             \x20 %vf{c} = fmul float %sg{c}, %vg{c}\n"
        );
    }
    out.push_str(
        "  br i1 %has_f32, label %wr_f32_vec4, label %quant\n\n\
         wr_f32_vec4:\n\
         \x20 %fv0 = insertelement <4 x float> poison, float %vf0, i32 0\n\
         \x20 %fv1 = insertelement <4 x float> %fv0, float %vf1, i32 1\n\
         \x20 %fv2 = insertelement <4 x float> %fv1, float %vf2, i32 2\n\
         \x20 %fv3 = insertelement <4 x float> %fv2, float %vf3, i32 3\n\
         \x20 %fvp = getelementptr inbounds float, ptr addrspace(1) %dst_f32_ptr, i64 %f_off\n\
         \x20 store <4 x float> %fv3, ptr addrspace(1) %fvp, align 4\n\
         \x20 br label %quant\n\n\
         check_tail:\n\
         \x20 %any_tail = icmp ult i32 %col, %n_cols\n\
         \x20 br i1 %any_tail, label %load_tail0, label %zero_vals\n\n",
    );
    for c in 0..3 {
        let ld_lbl = format!("load_tail{c}");
        let wr_lbl = format!("tl{c}_wr");
        let merge_lbl = format!("tl{c}_m");
        let next_lbl = if c < 2 {
            format!("tl{}_chk", c + 1)
        } else {
            "tail_done".to_owned()
        };
        let off_c = if c == 0 {
            ("%x_off".to_owned(), "%g_off".to_owned(), "%f_off".to_owned())
        } else {
            let _ = write!(
                out,
                "tl{c}_chk:\n\
                 \x20 %col_p{c} = add i32 %col, {c}\n\
                 \x20 %ok{c} = icmp ult i32 %col_p{c}, %n_cols\n\
                 \x20 br i1 %ok{c}, label %{ld_lbl}, label %tl{c}_z\n\n\
                 tl{c}_z:\n\
                 \x20 br label %{merge_lbl}\n\n"
            );
            (format!("%x_t{c}"), format!("%g_t{c}"), format!("%f_t{c}"))
        };
        let _ = writeln!(out, "{ld_lbl}:");
        if c > 0 {
            let _ = write!(
                out,
                "  %x_t{c} = add i64 %x_off, {c}\n\
                 \x20 %g_t{c} = add i64 %g_off, {c}\n\
                 \x20 %f_t{c} = add i64 %f_off, {c}\n"
            );
        }
        let _ = write!(
            out,
            "  %xp{c} = getelementptr inbounds float, ptr addrspace(1) %x_ptr, i64 {}\n\
             \x20 %gp{c} = getelementptr inbounds float, ptr addrspace(1) %g_ptr, i64 {}\n\
             \x20 %tx{c} = load float, ptr addrspace(1) %xp{c}, align 4\n\
             \x20 %tg{c} = load float, ptr addrspace(1) %gp{c}, align 4\n\
             \x20 %tnx{c} = fsub float 0.0, %tx{c}\n\
             \x20 %tnl{c} = fmul float %tnx{c}, %log2e\n\
             \x20 %tex{c} = call float @llvm.exp2.f32(float %tnl{c})\n\
             \x20 %tdn{c} = fadd float 1.0, %tex{c}\n\
             \x20 %tsg{c} = call float @llvm.amdgcn.rcp.f32(float %tdn{c})\n\
             \x20 %tv{c} = fmul float %tsg{c}, %tg{c}\n\
             \x20 br i1 %has_f32, label %{wr_lbl}, label %{merge_lbl}\n\n\
             {wr_lbl}:\n\
             \x20 %fp{c} = getelementptr inbounds float, ptr addrspace(1) %dst_f32_ptr, i64 {}\n\
             \x20 store float %tv{c}, ptr addrspace(1) %fp{c}, align 4\n\
             \x20 br label %{merge_lbl}\n\n\
             {merge_lbl}:\n",
            off_c.0, off_c.1, off_c.2
        );
        if c == 0 {
            let _ = write!(
                out,
                "  %vt0 = phi float [ %tv0, %{ld_lbl} ], [ %tv0, %{wr_lbl} ]\n\
                 \x20 br label %{next_lbl}\n\n"
            );
        } else {
            let _ = write!(
                out,
                "  %vt{c} = phi float [ %tv{c}, %{ld_lbl} ], [ %tv{c}, %{wr_lbl} ], [ 0.0, %tl{c}_z ]\n\
                 \x20 br label %{next_lbl}\n\n"
            );
        }
    }
    out.push_str(
        "tail_done:\n\
         \x20 br label %quant\n\n\
         zero_vals:\n\
         \x20 br label %quant\n\n\
         quant:\n\
         \x20 %v0 = phi float [ %vf0, %load_vec4 ], [ %vf0, %wr_f32_vec4 ], [ %vt0, %tail_done ], [ 0.0, %zero_vals ]\n\
         \x20 %v1 = phi float [ %vf1, %load_vec4 ], [ %vf1, %wr_f32_vec4 ], [ %vt1, %tail_done ], [ 0.0, %zero_vals ]\n\
         \x20 %v2 = phi float [ %vf2, %load_vec4 ], [ %vf2, %wr_f32_vec4 ], [ %vt2, %tail_done ], [ 0.0, %zero_vals ]\n\
         \x20 %v3 = phi float [ %vf3, %load_vec4 ], [ %vf3, %wr_f32_vec4 ], [ 0.0, %tail_done ], [ 0.0, %zero_vals ]\n\
         \x20 %a0 = call float @llvm.fabs.f32(float %v0)\n\
         \x20 %a1 = call float @llvm.fabs.f32(float %v1)\n\
         \x20 %a2 = call float @llvm.fabs.f32(float %v2)\n\
         \x20 %a3 = call float @llvm.fabs.f32(float %v3)\n\
         \x20 %m01 = call float @llvm.maxnum.f32(float %a0, float %a1)\n\
         \x20 %m23 = call float @llvm.maxnum.f32(float %a2, float %a3)\n\
         \x20 %am0 = call float @llvm.maxnum.f32(float %m01, float %m23)\n",
    );
    let amax = emit_swizzle_reduce_f32(out, "ugs_mx", "%am0", &SW8, true);
    let _ = write!(
        out,
        "  %inv127 = bitcast i32 {inv127_bits} to float\n\
         \x20 %qd = fmul float {amax}, %inv127\n\
         \x20 %qnz = fcmp one float {amax}, 0.0\n\
         \x20 %amax_rcp = call float @llvm.amdgcn.rcp.f32(float {amax})\n\
         \x20 %qinv_r = fmul float 127.0, %amax_rcp\n\
         \x20 %qinv = select i1 %qnz, float %qinv_r, float 0.0\n"
    );
    for c in 0..4 {
        let _ = write!(
            out,
            "  %qsc{c} = fmul float %v{c}, %qinv\n\
             \x20 %qrd{c} = call float @llvm.round.f32(float %qsc{c})\n\
             \x20 %qcl_lo{c} = call float @llvm.maxnum.f32(float %qrd{c}, float -127.0)\n\
             \x20 %qcl{c} = call float @llvm.minnum.f32(float %qcl_lo{c}, float 127.0)\n\
             \x20 %qi{c} = fptosi float %qcl{c} to i32\n"
        );
    }
    out.push_str(
        "  %sum01 = add i32 %qi0, %qi1\n\
         \x20 %sum23 = add i32 %qi2, %qi3\n\
         \x20 %sloc = add i32 %sum01, %sum23\n\
         \x20 %q0_u = and i32 %qi0, 255\n\
         \x20 %q1_u = and i32 %qi1, 255\n\
         \x20 %q1_s = shl i32 %q1_u, 8\n\
         \x20 %q2_u = and i32 %qi2, 255\n\
         \x20 %q2_s = shl i32 %q2_u, 16\n\
         \x20 %q3_s = shl i32 %qi3, 24\n\
         \x20 %q01 = or i32 %q0_u, %q1_s\n\
         \x20 %q23 = or i32 %q2_s, %q3_s\n\
         \x20 %qs_word = or i32 %q01, %q23\n\
         \x20 %srq64 = zext i32 %stride_row_q8_blocks to i64\n\
         \x20 %blk64 = zext i32 %blk to i64\n\
         \x20 %qblk0 = mul i64 %row64, %srq64\n\
         \x20 %qblk = add i64 %qblk0, %blk64\n\
         \x20 %qbyte = mul i64 %qblk, 36\n\
         \x20 %lane_off = add i32 %lane4, 4\n\
         \x20 %lane_off64 = zext i32 %lane_off to i64\n\
         \x20 %qoff = add i64 %qbyte, %lane_off64\n\
         \x20 %qp = getelementptr inbounds i8, ptr addrspace(1) %dst_q8_1_ptr, i64 %qoff\n\
         \x20 store i32 %qs_word, ptr addrspace(1) %qp, align 4\n",
    );
    let mut scur = "%sloc".to_owned();
    for (step, mask) in SW8 {
        let _ = write!(
            out,
            "  %ugs_ssw_{step} = call i32 @llvm.amdgcn.ds.swizzle(i32 {scur}, i32 {mask})\n\
             \x20 %ugs_ss_{step} = add i32 {scur}, %ugs_ssw_{step}\n"
        );
        scur = format!("%ugs_ss_{step}");
    }
    let _ = write!(
        out,
        "  %is_l0 = icmp eq i32 %lane8, 0\n\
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
    emit_gdn_f32_d128_kernel(out, 4);
    emit_gdn_mma_d128_kernel(out, target, 6);
    emit_concat_non_cont_u32_kernel(out, 6);
    emit_concat_non_cont_u32_t0_kernel(out, 6);
    emit_unary_gated_q8_1_kernel(out, 6);
    emit_dequant_k_f16_kernel(out, 6, false);
    emit_dequant_k_f16_kernel(out, 6, true);
    emit_dequant_iq4_xs_f16_kernel(out, 6);
    emit_cvt_v4_kernel(out, 6, true);
    emit_cvt_v4_kernel(out, 6, false);
    emit_quantize_mmq_q8_1_d4_kernel(out, 5);
    emit_quantize_mmq_q8_1_d4_fanout_kernel(out, 5);
    emit_dsv4_hc_pre_w64_kernel(out, 4);
    emit_dsv4_hc_post_w64_kernel(out, 4);
    let mm_ids_attr = if target.is_cdna() { 4 } else { 10 };
    emit_mm_ids_helper_8_kernel(out, target, mm_ids_attr);
    emit_unary_gated_mmq_q8_1_d4_kernel(out, 5);
    emit_rms_norm_f32_w64_kernel(out, target, mm_ids_attr);
    emit_unary_silu_q8_1_kernel(out, 6);
    emit_quantize_q8_1_f32_kernel(out, 4);
    emit_unary_silu_add_f32_kernel(out, 6);
    emit_unary_gated_sigmoid_q8_1_f32_kernel(out, 5);
    emit_dsv4_hc_pre_q8_1_w64_kernel(out, 4);
    emit_moe_combine_hc_post_w64_kernel(out, 4);
    emit_ssm_conv_state_nt1_w64_kernel(out, 4);
    emit_topk_qsa_w64_kernel(out, target, 4);
}

/// Emits zero-LDS, zero-barrier fused `dsv4_hc_pre<true, [false,] float>` + `quantize_q8_1<float>`:
/// 64 threads/WG = 8 `block_q8_1` blocks = 256 floats/WG, 8 lanes × `<4 x float>` per block.
/// Requires `n_vec4 % 8 == 0` so every active 8-lane sub-group is uniform in `%in_bounds`.
fn emit_dsv4_hc_pre_q8_1_w64_kernel(out: &mut String, attr_idx: u32) {
    const INV_127_F64: &str = "0x3F80204080000000";
    const SW8: [(u32, u32); 3] = [(4, 4127), (2, 2079), (1, 1055)];
    let log2e_bits = core::f32::consts::LOG2_E.to_bits() as i32;
    let kname = GGML_DSV4_HC_PRE_Q8_1_W64_KERNEL_NAME;
    // Omit `noalias` on pointer args because callers may alias `dst_f32_ptr` with `x_ptr`.
    let _ = write!(
        out,
        "define amdgpu_kernel void @{kname}(\
         ptr addrspace(1) %x_ptr, \
         ptr addrspace(1) readonly %weights_ptr, \
         ptr addrspace(1) %dst_f32_ptr, \
         ptr addrspace(1) %vy_ptr, \
         i64 %sx1_b, i64 %sx2_b, i64 %sw1_b, i64 %sw2_b, i64 %sd1_b, \
         i32 %n_vec4, i32 %n_blks_row, float %scale, i32 %flags, i32 %_pad) #{attr_idx} {{\n\
         entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %wg_x = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %wg_y = call i32 @llvm.amdgcn.workgroup.id.y()\n\
         \x20 %wg_x64 = shl i32 %wg_x, 6\n\
         \x20 %v = add i32 %wg_x64, %tid\n\
         \x20 %in_bounds = icmp ult i32 %v, %n_vec4\n\
         \x20 br i1 %in_bounds, label %body, label %exit\n\n\
         body:\n\
         \x20 %v64 = zext i32 %v to i64\n\
         \x20 %v_bytes = shl i64 %v64, 4\n\
         \x20 %tok64 = zext i32 %wg_y to i64\n\
         \x20 %x_tok_off = mul i64 %tok64, %sx2_b\n\
         \x20 %x_base_off = add i64 %x_tok_off, %v_bytes\n\
         \x20 %xp0 = getelementptr inbounds i8, ptr addrspace(1) %x_ptr, i64 %x_base_off\n\
         \x20 %xp1 = getelementptr inbounds i8, ptr addrspace(1) %xp0, i64 %sx1_b\n\
         \x20 %xp2 = getelementptr inbounds i8, ptr addrspace(1) %xp1, i64 %sx1_b\n\
         \x20 %xp3 = getelementptr inbounds i8, ptr addrspace(1) %xp2, i64 %sx1_b\n\
         \x20 %w_tok_off = mul i64 %tok64, %sw2_b\n\
         \x20 %w_base_off = add i64 %w_tok_off, %v_bytes\n\
         \x20 %wp0 = getelementptr inbounds i8, ptr addrspace(1) %weights_ptr, i64 %w_base_off\n\
         \x20 %wp1 = getelementptr inbounds i8, ptr addrspace(1) %wp0, i64 %sw1_b\n\
         \x20 %wp2 = getelementptr inbounds i8, ptr addrspace(1) %wp1, i64 %sw1_b\n\
         \x20 %wp3 = getelementptr inbounds i8, ptr addrspace(1) %wp2, i64 %sw1_b\n\
         \x20 %x0 = load <4 x float>, ptr addrspace(1) %xp0, align 16\n\
         \x20 %x1 = load <4 x float>, ptr addrspace(1) %xp1, align 16\n\
         \x20 %x2 = load <4 x float>, ptr addrspace(1) %xp2, align 16\n\
         \x20 %x3 = load <4 x float>, ptr addrspace(1) %xp3, align 16\n\
         \x20 %w0 = load <4 x float>, ptr addrspace(1) %wp0, align 16\n\
         \x20 %w1 = load <4 x float>, ptr addrspace(1) %wp1, align 16\n\
         \x20 %w2 = load <4 x float>, ptr addrspace(1) %wp2, align 16\n\
         \x20 %w3 = load <4 x float>, ptr addrspace(1) %wp3, align 16\n\
         \x20 %log2e = bitcast i32 {log2e_bits} to float\n"
    );
    let mut prev = "poison".to_owned();
    for c in 0..4u32 {
        let mut acc = String::new();
        for h in 0..4u32 {
            let _ = write!(
                out,
                "  %x{h}_{c} = extractelement <4 x float> %x{h}, i32 {c}\n\
                 \x20 %w{h}_{c} = extractelement <4 x float> %w{h}, i32 {c}\n\
                 \x20 %wn{h}_{c} = fneg float %w{h}_{c}\n\
                 \x20 %we{h}_{c} = fmul float %wn{h}_{c}, %log2e\n\
                 \x20 %wx{h}_{c} = call float @llvm.exp2.f32(float %we{h}_{c})\n\
                 \x20 %wd{h}_{c} = fadd float 1.0, %wx{h}_{c}\n\
                 \x20 %ws{h}_{c} = call float @llvm.amdgcn.rcp.f32(float %wd{h}_{c})\n\
                 \x20 %p{h}_{c} = fmul float %x{h}_{c}, %ws{h}_{c}\n"
            );
            if h == 0 {
                acc = format!("%p0_{c}");
            } else {
                let next_acc = format!("%a{h}_{c}");
                let _ = writeln!(out, "  {next_acc} = fadd float {acc}, %p{h}_{c}");
                acc = next_acc;
            }
        }
        let next_vec = format!("%out_{c}");
        let _ = write!(
            out,
            "  %s_{c} = fmul float %scale, {acc}\n\
             \x20 {next_vec} = insertelement <4 x float> {prev}, float %s_{c}, i32 {c}\n"
        );
        prev = next_vec;
    }
    let _ = write!(
        out,
        "  %f_wr = and i32 %flags, 1\n\
         \x20 %wr_flag = icmp ne i32 %f_wr, 0\n\
         \x20 %dst_nn = icmp ne ptr addrspace(1) %dst_f32_ptr, null\n\
         \x20 %do_f32 = and i1 %wr_flag, %dst_nn\n\
         \x20 br i1 %do_f32, label %wr_f32, label %quant\n\n\
         wr_f32:\n\
         \x20 %d_tok_off = mul i64 %tok64, %sd1_b\n\
         \x20 %d_base_off = add i64 %d_tok_off, %v_bytes\n\
         \x20 %dp = getelementptr inbounds i8, ptr addrspace(1) %dst_f32_ptr, i64 %d_base_off\n\
         \x20 store <4 x float> {prev}, ptr addrspace(1) %dp, align 16\n\
         \x20 br label %quant\n\n\
         quant:\n\
         \x20 %ab0 = call float @llvm.fabs.f32(float %s_0)\n\
         \x20 %ab1 = call float @llvm.fabs.f32(float %s_1)\n\
         \x20 %ab2 = call float @llvm.fabs.f32(float %s_2)\n\
         \x20 %ab3 = call float @llvm.fabs.f32(float %s_3)\n\
         \x20 %m01 = call float @llvm.maxnum.f32(float %ab0, float %ab1)\n\
         \x20 %m23 = call float @llvm.maxnum.f32(float %ab2, float %ab3)\n\
         \x20 %mloc = call float @llvm.maxnum.f32(float %m01, float %m23)\n"
    );
    let amax = emit_swizzle_reduce_f32(out, "hcq_mx", "%mloc", &SW8, true);
    let _ = write!(
        out,
        "  %qd = fmul float {amax}, {INV_127_F64}\n\
         \x20 %qnz = fcmp one float {amax}, 0.0\n\
         \x20 %q_rcp = call float @llvm.amdgcn.rcp.f32(float {amax})\n\
         \x20 %invd_r = fmul float %q_rcp, 127.0\n\
         \x20 %qinv = select i1 %qnz, float %invd_r, float 0.0\n\
         \x20 %sc0 = fmul float %s_0, %qinv\n\
         \x20 %sc1 = fmul float %s_1, %qinv\n\
         \x20 %sc2 = fmul float %s_2, %qinv\n\
         \x20 %sc3 = fmul float %s_3, %qinv\n\
         \x20 %rd0 = call float @llvm.round.f32(float %sc0)\n\
         \x20 %rd1 = call float @llvm.round.f32(float %sc1)\n\
         \x20 %rd2 = call float @llvm.round.f32(float %sc2)\n\
         \x20 %rd3 = call float @llvm.round.f32(float %sc3)\n\
         \x20 %q0 = fptosi float %rd0 to i32\n\
         \x20 %q1 = fptosi float %rd1 to i32\n\
         \x20 %q2 = fptosi float %rd2 to i32\n\
         \x20 %q3 = fptosi float %rd3 to i32\n\
         \x20 %sum01 = add i32 %q0, %q1\n\
         \x20 %sum23 = add i32 %q2, %q3\n\
         \x20 %sloc = add i32 %sum01, %sum23\n\
         \x20 %b0 = and i32 %q0, 255\n\
         \x20 %b1r = and i32 %q1, 255\n\
         \x20 %b1 = shl i32 %b1r, 8\n\
         \x20 %b2r = and i32 %q2, 255\n\
         \x20 %b2 = shl i32 %b2r, 16\n\
         \x20 %b3 = shl i32 %q3, 24\n\
         \x20 %p01 = or i32 %b0, %b1\n\
         \x20 %p23 = or i32 %b2, %b3\n\
         \x20 %qs_word = or i32 %p01, %p23\n\
         \x20 %blk = lshr i32 %v, 3\n\
         \x20 %lane8 = and i32 %tid, 7\n\
         \x20 %lane4 = shl i32 %lane8, 2\n\
         \x20 %srq64 = zext i32 %n_blks_row to i64\n\
         \x20 %blk64 = zext i32 %blk to i64\n\
         \x20 %qblk0 = mul i64 %tok64, %srq64\n\
         \x20 %qblk = add i64 %qblk0, %blk64\n\
         \x20 %qbyte = mul i64 %qblk, 36\n\
         \x20 %lane_off = add i32 %lane4, 4\n\
         \x20 %lane_off64 = zext i32 %lane_off to i64\n\
         \x20 %qoff = add i64 %qbyte, %lane_off64\n\
         \x20 %qp = getelementptr inbounds i8, ptr addrspace(1) %vy_ptr, i64 %qoff\n\
         \x20 store i32 %qs_word, ptr addrspace(1) %qp, align 4\n"
    );
    let mut scur = "%sloc".to_owned();
    for (step, mask) in SW8 {
        let _ = write!(
            out,
            "  %hcq_ssw_{step} = call i32 @llvm.amdgcn.ds.swizzle(i32 {scur}, i32 {mask})\n\
             \x20 %hcq_ss_{step} = add i32 {scur}, %hcq_ssw_{step}\n"
        );
        scur = format!("%hcq_ss_{step}");
    }
    let _ = write!(
        out,
        "  %is_l0 = icmp eq i32 %lane8, 0\n\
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
         \x20 %dsp = getelementptr inbounds i8, ptr addrspace(1) %vy_ptr, i64 %qbyte\n\
         \x20 store i32 %ds32, ptr addrspace(1) %dsp, align 4\n\
         \x20 br label %exit\n\n\
         exit:\n\
         \x20 ret void\n\
         }}\n\n"
    );
}

/// Emits zero-LDS, zero-barrier fused MoE epilogue kernel:
/// weighted expert reduction + optional gated shared expert add + optional `dsv4_hc_post`.
fn emit_moe_combine_hc_post_w64_kernel(out: &mut String, attr_idx: u32) {
    let log2e_bits = core::f32::consts::LOG2_E.to_bits() as i32;
    let kname = GGML_MOE_COMBINE_HC_POST_W64_KERNEL_NAME;
    let _ = write!(
        out,
        "define amdgpu_kernel void @{kname}(\
         ptr addrspace(1) %experts_ptr, \
         ptr addrspace(1) readonly %expert_scale_ptr, \
         ptr addrspace(1) readonly %weights_ptr, \
         ptr addrspace(1) %shexp_ptr, \
         ptr addrspace(1) readonly %shared_gate_ptr, \
         ptr addrspace(1) %comb_dst_ptr, \
         ptr addrspace(1) %residual_ptr, \
         ptr addrspace(1) readonly %post_ptr, \
         ptr addrspace(1) %hc_dst_ptr, \
         i64 %sr1_b, i64 %sr2_b, i64 %sp0_b, i64 %sp1_b, i64 %sd1_b, i64 %sd2_b, \
         i32 %n_vec4, i32 %n_expert_used, float %gate_scale_in, float %gate_scale_out, i32 %flags) #{attr_idx} {{\n\
         entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %wg_x = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %wg_y = call i32 @llvm.amdgcn.workgroup.id.y()\n\
         \x20 %wg_x64 = shl i32 %wg_x, 6\n\
         \x20 %v = add i32 %wg_x64, %tid\n\
         \x20 %in_bounds = icmp ult i32 %v, %n_vec4\n\
         \x20 br i1 %in_bounds, label %body, label %exit\n\n\
         body:\n\
         \x20 %log2e = bitcast i32 {log2e_bits} to float\n\
         \x20 %v64 = zext i32 %v to i64\n\
         \x20 %v_bytes = shl i64 %v64, 4\n\
         \x20 %tok64 = zext i32 %wg_y to i64\n\
         \x20 %nv4_64 = zext i32 %n_vec4 to i64\n\
         \x20 %row_stride_b = shl i64 %nv4_64, 4\n\
         \x20 %neu64 = zext i32 %n_expert_used to i64\n\
         \x20 %first_row = mul i64 %tok64, %neu64\n\
         \x20 %f_es_bit = and i32 %flags, 4\n\
         \x20 %f_es = icmp ne i32 %f_es_bit, 0\n\
         \x20 %es_nn = icmp ne ptr addrspace(1) %expert_scale_ptr, null\n\
         \x20 %has_es = and i1 %f_es, %es_nn\n\
         \x20 %has_experts = icmp ugt i32 %n_expert_used, 0\n\
         \x20 br i1 %has_experts, label %exp_loop, label %after_exp\n\n\
         exp_loop:\n\
         \x20 %e = phi i32 [ 0, %body ], [ %e_next, %exp_latch ]\n\
         \x20 %acc = phi <4 x float> [ zeroinitializer, %body ], [ %acc_next, %exp_latch ]\n\
         \x20 %e64 = zext i32 %e to i64\n\
         \x20 %row = add i64 %first_row, %e64\n\
         \x20 %wp = getelementptr inbounds float, ptr addrspace(1) %weights_ptr, i64 %row\n\
         \x20 %wv = load float, ptr addrspace(1) %wp, align 4\n\
         \x20 br i1 %has_es, label %load_es, label %exp_mul\n\n\
         load_es:\n\
         \x20 %esp = getelementptr inbounds float, ptr addrspace(1) %expert_scale_ptr, i64 %row\n\
         \x20 %esv = load float, ptr addrspace(1) %esp, align 4\n\
         \x20 br label %exp_mul\n\n\
         exp_mul:\n\
         \x20 %es_eff = phi float [ 1.0, %exp_loop ], [ %esv, %load_es ]\n\
         \x20 %ew = fmul float %es_eff, %wv\n\
         \x20 %ew_ins = insertelement <4 x float> poison, float %ew, i32 0\n\
         \x20 %ew_vec = shufflevector <4 x float> %ew_ins, <4 x float> poison, <4 x i32> zeroinitializer\n\
         \x20 %erow_off = mul i64 %row, %row_stride_b\n\
         \x20 %e_off = add i64 %erow_off, %v_bytes\n\
         \x20 %ep = getelementptr inbounds i8, ptr addrspace(1) %experts_ptr, i64 %e_off\n\
         \x20 %ev = load <4 x float>, ptr addrspace(1) %ep, align 16\n\
         \x20 %eprod = fmul <4 x float> %ev, %ew_vec\n\
         \x20 %acc_next = fadd <4 x float> %acc, %eprod\n\
         \x20 br label %exp_latch\n\n\
         exp_latch:\n\
         \x20 %e_next = add nuw i32 %e, 1\n\
         \x20 %e_more = icmp ult i32 %e_next, %n_expert_used\n\
         \x20 br i1 %e_more, label %exp_loop, label %after_exp\n\n\
         after_exp:\n\
         \x20 %acc_final = phi <4 x float> [ zeroinitializer, %body ], [ %acc_next, %exp_latch ]\n\
         \x20 %tok_row_off = mul i64 %tok64, %row_stride_b\n\
         \x20 %tok_v_off = add i64 %tok_row_off, %v_bytes\n\
         \x20 %f_sh_bit = and i32 %flags, 8\n\
         \x20 %f_sh = icmp ne i32 %f_sh_bit, 0\n\
         \x20 %sh_nn = icmp ne ptr addrspace(1) %shexp_ptr, null\n\
         \x20 %do_shexp = and i1 %f_sh, %sh_nn\n\
         \x20 br i1 %do_shexp, label %shexp_blk, label %after_shexp\n\n\
         shexp_blk:\n\
         \x20 %shp = getelementptr inbounds i8, ptr addrspace(1) %shexp_ptr, i64 %tok_v_off\n\
         \x20 %shv = load <4 x float>, ptr addrspace(1) %shp, align 16\n\
         \x20 %f_sg_bit = and i32 %flags, 16\n\
         \x20 %f_sg = icmp ne i32 %f_sg_bit, 0\n\
         \x20 %sg_nn = icmp ne ptr addrspace(1) %shared_gate_ptr, null\n\
         \x20 %do_sg = and i1 %f_sg, %sg_nn\n\
         \x20 br i1 %do_sg, label %sg_load, label %shexp_add\n\n\
         sg_load:\n\
         \x20 %sgp = getelementptr inbounds float, ptr addrspace(1) %shared_gate_ptr, i64 %tok64\n\
         \x20 %sgv = load float, ptr addrspace(1) %sgp, align 4\n\
         \x20 %sgn = fneg float %sgv\n\
         \x20 %sge = fmul float %sgn, %log2e\n\
         \x20 %sgx = call float @llvm.exp2.f32(float %sge)\n\
         \x20 %sgd = fadd float 1.0, %sgx\n\
         \x20 %sgs = call float @llvm.amdgcn.rcp.f32(float %sgd)\n\
         \x20 br label %shexp_add\n\n\
         shexp_add:\n\
         \x20 %sg_eff = phi float [ 1.0, %shexp_blk ], [ %sgs, %sg_load ]\n\
         \x20 %sg_ins = insertelement <4 x float> poison, float %sg_eff, i32 0\n\
         \x20 %sg_vec = shufflevector <4 x float> %sg_ins, <4 x float> poison, <4 x i32> zeroinitializer\n\
         \x20 %sh_sc = fmul <4 x float> %shv, %sg_vec\n\
         \x20 %comb_sh = fadd <4 x float> %acc_final, %sh_sc\n\
         \x20 br label %after_shexp\n\n\
         after_shexp:\n\
         \x20 %comb = phi <4 x float> [ %acc_final, %after_exp ], [ %comb_sh, %shexp_add ]\n\
         \x20 %f_cd_bit = and i32 %flags, 1\n\
         \x20 %f_cd = icmp ne i32 %f_cd_bit, 0\n\
         \x20 %cd_nn = icmp ne ptr addrspace(1) %comb_dst_ptr, null\n\
         \x20 %do_cd = and i1 %f_cd, %cd_nn\n\
         \x20 br i1 %do_cd, label %wr_comb, label %check_hc\n\n\
         wr_comb:\n\
         \x20 %cdp = getelementptr inbounds i8, ptr addrspace(1) %comb_dst_ptr, i64 %tok_v_off\n\
         \x20 store <4 x float> %comb, ptr addrspace(1) %cdp, align 16\n\
         \x20 br label %check_hc\n\n\
         check_hc:\n\
         \x20 %f_hc_bit = and i32 %flags, 2\n\
         \x20 %f_hc = icmp ne i32 %f_hc_bit, 0\n\
         \x20 %hd_nn = icmp ne ptr addrspace(1) %hc_dst_ptr, null\n\
         \x20 %hr_nn = icmp ne ptr addrspace(1) %residual_ptr, null\n\
         \x20 %hp_nn = icmp ne ptr addrspace(1) %post_ptr, null\n\
         \x20 %hc_ok0 = and i1 %f_hc, %hd_nn\n\
         \x20 %hc_ok1 = and i1 %hr_nn, %hp_nn\n\
         \x20 %do_hc = and i1 %hc_ok0, %hc_ok1\n\
         \x20 br i1 %do_hc, label %hc_post, label %exit\n\n\
         hc_post:\n\
         \x20 %p_tok_off = mul i64 %tok64, %sp1_b\n\
         \x20 %pp0 = getelementptr inbounds i8, ptr addrspace(1) %post_ptr, i64 %p_tok_off\n\
         \x20 %pp1 = getelementptr inbounds i8, ptr addrspace(1) %pp0, i64 %sp0_b\n\
         \x20 %pp2 = getelementptr inbounds i8, ptr addrspace(1) %pp1, i64 %sp0_b\n\
         \x20 %pp3 = getelementptr inbounds i8, ptr addrspace(1) %pp2, i64 %sp0_b\n\
         \x20 %pv0 = load float, ptr addrspace(1) %pp0, align 4\n\
         \x20 %pv1 = load float, ptr addrspace(1) %pp1, align 4\n\
         \x20 %pv2 = load float, ptr addrspace(1) %pp2, align 4\n\
         \x20 %pv3 = load float, ptr addrspace(1) %pp3, align 4\n"
    );
    for h in 0..4u32 {
        let _ = write!(
            out,
            "  %gp{h} = fmul float %gate_scale_in, %pv{h}\n\
             \x20 %gn{h} = fneg float %gp{h}\n\
             \x20 %ge{h} = fmul float %gn{h}, %log2e\n\
             \x20 %gx{h} = call float @llvm.exp2.f32(float %ge{h})\n\
             \x20 %gd{h} = fadd float 1.0, %gx{h}\n\
             \x20 %gs{h} = call float @llvm.amdgcn.rcp.f32(float %gd{h})\n\
             \x20 %g{h} = fmul float %gate_scale_out, %gs{h}\n"
        );
    }
    let _ = write!(
        out,
        "  %r_tok_off = mul i64 %tok64, %sr2_b\n\
         \x20 %r_off = add i64 %r_tok_off, %v_bytes\n\
         \x20 %rp0 = getelementptr inbounds i8, ptr addrspace(1) %residual_ptr, i64 %r_off\n\
         \x20 %rp1 = getelementptr inbounds i8, ptr addrspace(1) %rp0, i64 %sr1_b\n\
         \x20 %rp2 = getelementptr inbounds i8, ptr addrspace(1) %rp1, i64 %sr1_b\n\
         \x20 %rp3 = getelementptr inbounds i8, ptr addrspace(1) %rp2, i64 %sr1_b\n\
         \x20 %r0 = load <4 x float>, ptr addrspace(1) %rp0, align 16\n\
         \x20 %r1 = load <4 x float>, ptr addrspace(1) %rp1, align 16\n\
         \x20 %r2 = load <4 x float>, ptr addrspace(1) %rp2, align 16\n\
         \x20 %r3 = load <4 x float>, ptr addrspace(1) %rp3, align 16\n\
         \x20 %d_tok_off = mul i64 %tok64, %sd2_b\n\
         \x20 %d_off = add i64 %d_tok_off, %v_bytes\n\
         \x20 %dp0 = getelementptr inbounds i8, ptr addrspace(1) %hc_dst_ptr, i64 %d_off\n\
         \x20 %dp1 = getelementptr inbounds i8, ptr addrspace(1) %dp0, i64 %sd1_b\n\
         \x20 %dp2 = getelementptr inbounds i8, ptr addrspace(1) %dp1, i64 %sd1_b\n\
         \x20 %dp3 = getelementptr inbounds i8, ptr addrspace(1) %dp2, i64 %sd1_b\n"
    );
    for h in 0..4u32 {
        let _ = write!(
            out,
            "  %gv_ins{h} = insertelement <4 x float> poison, float %g{h}, i32 0\n\
             \x20 %gv{h} = shufflevector <4 x float> %gv_ins{h}, <4 x float> poison, <4 x i32> zeroinitializer\n\
             \x20 %xs{h} = fmul <4 x float> %comb, %gv{h}\n\
             \x20 %out{h} = fadd <4 x float> %xs{h}, %r{h}\n\
             \x20 store <4 x float> %out{h}, ptr addrspace(1) %dp{h}, align 16\n"
        );
    }
    out.push_str("  br label %exit\n\nexit:\n  ret void\n}\n\n");
}

/// Emits zero-LDS, zero-barrier Wave64/Wave32 `ssm_conv_state<float, 128, 4>` for
/// `n_t == 1, cols == null, n_dst == 3, state_sc == 3, state_sj == 1, store_sc == 3, store_sj == 1`.
/// Safe for in-place `store_ptr == state_ptr` (all 3 window elements loaded before writing).
fn emit_ssm_conv_state_nt1_w64_kernel(out: &mut String, attr_idx: u32) {
    let log2e_bits = core::f32::consts::LOG2_E.to_bits() as i32;
    let kname = GGML_SSM_CONV_STATE_NT1_W64_KERNEL_NAME;
    let _ = write!(
        out,
        "define amdgpu_kernel void @{kname}(\
         ptr addrspace(1) %state_ptr, \
         ptr addrspace(1) %x_ptr, \
         ptr addrspace(1) %store_ptr, \
         ptr addrspace(1) readonly %w_ptr, \
         ptr addrspace(1) %dst_ptr, \
         i64 %state_ss, i64 %x_ss, i64 %store_ss, i64 %dst_nb2_elems, \
         i32 %src1_nb1_b, i32 %nr) #{attr_idx} {{\n\
         entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %wg_x = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %wg_y = call i32 @llvm.amdgcn.workgroup.id.y()\n\
         \x20 %wg_x64 = shl i32 %wg_x, 6\n\
         \x20 %c = add i32 %wg_x64, %tid\n\
         \x20 %in_bounds = icmp ult i32 %c, %nr\n\
         \x20 br i1 %in_bounds, label %body, label %exit\n\n\
         body:\n\
         \x20 %c64 = zext i32 %c to i64\n\
         \x20 %seq64 = zext i32 %wg_y to i64\n\
         \x20 %w_is_v4 = icmp eq i32 %src1_nb1_b, 16\n\
         \x20 br i1 %w_is_v4, label %w_vec4, label %w_scalar\n\n\
         w_vec4:\n\
         \x20 %w_off_v = shl i64 %c64, 4\n\
         \x20 %wp_v = getelementptr inbounds i8, ptr addrspace(1) %w_ptr, i64 %w_off_v\n\
         \x20 %wv = load <4 x float>, ptr addrspace(1) %wp_v, align 4\n\
         \x20 %wv0 = extractelement <4 x float> %wv, i32 0\n\
         \x20 %wv1 = extractelement <4 x float> %wv, i32 1\n\
         \x20 %wv2 = extractelement <4 x float> %wv, i32 2\n\
         \x20 %wv3 = extractelement <4 x float> %wv, i32 3\n\
         \x20 br label %compute\n\n\
         w_scalar:\n\
         \x20 %nb1_64 = sext i32 %src1_nb1_b to i64\n\
         \x20 %w_off_s = mul i64 %c64, %nb1_64\n\
         \x20 %wp_s0 = getelementptr inbounds i8, ptr addrspace(1) %w_ptr, i64 %w_off_s\n\
         \x20 %wp_s1 = getelementptr inbounds float, ptr addrspace(1) %wp_s0, i64 1\n\
         \x20 %wp_s2 = getelementptr inbounds float, ptr addrspace(1) %wp_s0, i64 2\n\
         \x20 %wp_s3 = getelementptr inbounds float, ptr addrspace(1) %wp_s0, i64 3\n\
         \x20 %ws0 = load float, ptr addrspace(1) %wp_s0, align 4\n\
         \x20 %ws1 = load float, ptr addrspace(1) %wp_s1, align 4\n\
         \x20 %ws2 = load float, ptr addrspace(1) %wp_s2, align 4\n\
         \x20 %ws3 = load float, ptr addrspace(1) %wp_s3, align 4\n\
         \x20 br label %compute\n\n\
         compute:\n\
         \x20 %w0 = phi float [ %wv0, %w_vec4 ], [ %ws0, %w_scalar ]\n\
         \x20 %w1 = phi float [ %wv1, %w_vec4 ], [ %ws1, %w_scalar ]\n\
         \x20 %w2 = phi float [ %wv2, %w_vec4 ], [ %ws2, %w_scalar ]\n\
         \x20 %w3 = phi float [ %wv3, %w_vec4 ], [ %ws3, %w_scalar ]\n\
         \x20 %c3 = mul i64 %c64, 3\n\
         \x20 %st_seq = mul i64 %seq64, %state_ss\n\
         \x20 %st_idx = add i64 %st_seq, %c3\n\
         \x20 %sp0 = getelementptr inbounds float, ptr addrspace(1) %state_ptr, i64 %st_idx\n\
         \x20 %sp1 = getelementptr inbounds float, ptr addrspace(1) %sp0, i64 1\n\
         \x20 %sp2 = getelementptr inbounds float, ptr addrspace(1) %sp0, i64 2\n\
         \x20 %win0 = load float, ptr addrspace(1) %sp0, align 4\n\
         \x20 %win1 = load float, ptr addrspace(1) %sp1, align 4\n\
         \x20 %win2 = load float, ptr addrspace(1) %sp2, align 4\n\
         \x20 %x_seq = mul i64 %seq64, %x_ss\n\
         \x20 %x_idx = add i64 %x_seq, %c64\n\
         \x20 %xp = getelementptr inbounds float, ptr addrspace(1) %x_ptr, i64 %x_idx\n\
         \x20 %x0 = load float, ptr addrspace(1) %xp, align 4\n\
         \x20 %m0 = fmul float %win0, %w0\n\
         \x20 %m1 = fmul float %win1, %w1\n\
         \x20 %m2 = fmul float %win2, %w2\n\
         \x20 %m3 = fmul float %x0, %w3\n\
         \x20 %s01 = fadd float %m0, %m1\n\
         \x20 %s012 = fadd float %s01, %m2\n\
         \x20 %sumf = fadd float %s012, %m3\n\
         \x20 %log2e = bitcast i32 {log2e_bits} to float\n\
         \x20 %neg = fneg float %sumf\n\
         \x20 %e = fmul float %neg, %log2e\n\
         \x20 %ex = call float @llvm.exp2.f32(float %e)\n\
         \x20 %den = fadd float 1.0, %ex\n\
         \x20 %rcp = call float @llvm.amdgcn.rcp.f32(float %den)\n\
         \x20 %silu = fmul float %sumf, %rcp\n\
         \x20 %d_seq = mul i64 %seq64, %dst_nb2_elems\n\
         \x20 %d_idx = add i64 %d_seq, %c64\n\
         \x20 %dp = getelementptr inbounds float, ptr addrspace(1) %dst_ptr, i64 %d_idx\n\
         \x20 store float %silu, ptr addrspace(1) %dp, align 4\n\
         \x20 %sr_seq = mul i64 %seq64, %store_ss\n\
         \x20 %sr_idx = add i64 %sr_seq, %c3\n\
         \x20 %srp0 = getelementptr inbounds float, ptr addrspace(1) %store_ptr, i64 %sr_idx\n\
         \x20 %srp1 = getelementptr inbounds float, ptr addrspace(1) %srp0, i64 1\n\
         \x20 %srp2 = getelementptr inbounds float, ptr addrspace(1) %srp0, i64 2\n\
         \x20 store float %win1, ptr addrspace(1) %srp0, align 4\n\
         \x20 store float %win2, ptr addrspace(1) %srp1, align 4\n\
         \x20 store float %x0, ptr addrspace(1) %srp2, align 4\n\
         \x20 br label %exit\n\n\
         exit:\n\
         \x20 ret void\n\
         }}\n\n"
    );
}

/// Emits single-WG Wave64/Wave32 descending Top-K (`n_pool <= 1024`, `k <= n_pool`) with exact
/// lowest-index tie-breaking via sortable `u32` keys in `4,096` B static LDS.
/// Wave64 is 100% barrier-free (each lane owns its own `slot = t * 64 + tid` entries and
/// reduces `(key, idx)` via `ds_swizzle` + `ds_bpermute`).
fn emit_topk_qsa_w64_kernel(out: &mut String, target: IsaTarget, attr_idx: u32) {
    let kname = GGML_TOPK_QSA_W64_KERNEL_NAME;
    let is_wave64 = target.is_cdna();
    let _ = writeln!(
        out,
        "@{kname}.lds_k = internal unnamed_addr addrspace(3) global [1024 x i32] poison, align 16"
    );
    if !is_wave64 {
        let _ = write!(
            out,
            "@{kname}.lds_wk = internal unnamed_addr addrspace(3) global [2 x i32] poison, align 8\n\
             @{kname}.lds_wi = internal unnamed_addr addrspace(3) global [2 x i32] poison, align 8\n"
        );
    }
    let _ = write!(
        out,
        "define amdgpu_kernel void @{kname}(\
         ptr addrspace(1) readonly %src_ptr, \
         ptr addrspace(1) writeonly %dst_ptr, \
         i32 %n_pool, i32 %k) #{attr_idx} {{\n\
         entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %np_gt = icmp ugt i32 %n_pool, 1024\n\
         \x20 %n_pool_eff = select i1 %np_gt, i32 1024, i32 %n_pool\n\
         \x20 %k_gt = icmp ugt i32 %k, %n_pool_eff\n\
         \x20 %k_eff = select i1 %k_gt, i32 %n_pool_eff, i32 %k\n\
         \x20 %np_ok = icmp ugt i32 %n_pool_eff, 0\n\
         \x20 %k_ok = icmp ugt i32 %k_eff, 0\n\
         \x20 %go = and i1 %np_ok, %k_ok\n\
         \x20 br i1 %go, label %init_hdr, label %exit\n\n\
         init_hdr:\n\
         \x20 %np_p63 = add i32 %n_pool_eff, 63\n\
         \x20 %n_tiles = lshr i32 %np_p63, 6\n\
         \x20 %is_tid0 = icmp eq i32 %tid, 0\n"
    );
    if is_wave64 {
        out.push_str(
            "  %bperm_lane = xor i32 %tid, 32\n\
             \x20 %bperm_addr = shl i32 %bperm_lane, 2\n",
        );
    } else {
        out.push_str(
            "  %w32_l = and i32 %tid, 31\n\
             \x20 %w32_w = lshr i32 %tid, 5\n\
             \x20 %w32_ow = xor i32 %w32_w, 1\n\
             \x20 %w32_is0 = icmp eq i32 %w32_l, 0\n",
        );
    }
    let _ = write!(
        out,
        "  br label %load_loop\n\n\
         load_loop:\n\
         \x20 %lt = phi i32 [ 0, %init_hdr ], [ %lt_next, %load_latch ]\n\
         \x20 %lbase = shl i32 %lt, 6\n\
         \x20 %lslot = add i32 %lbase, %tid\n\
         \x20 %lslot_ok = icmp ult i32 %lslot, %n_pool_eff\n\
         \x20 br i1 %lslot_ok, label %load_elem, label %load_zero\n\n\
         load_elem:\n\
         \x20 %sp = getelementptr inbounds float, ptr addrspace(1) %src_ptr, i32 %lslot\n\
         \x20 %sv = load float, ptr addrspace(1) %sp, align 4\n\
         \x20 %bits_raw = bitcast float %sv to i32\n\
         \x20 %is_neg0 = icmp eq i32 %bits_raw, -2147483648\n\
         \x20 %bits = select i1 %is_neg0, i32 0, i32 %bits_raw\n\
         \x20 %sign = ashr i32 %bits, 31\n\
         \x20 %mask = or i32 %sign, -2147483648\n\
         \x20 %ord_raw = xor i32 %bits, %mask\n\
         \x20 %is_nan = fcmp uno float %sv, %sv\n\
         \x20 %ord_key = select i1 %is_nan, i32 1, i32 %ord_raw\n\
         \x20 br label %load_latch\n\n\
         load_zero:\n\
         \x20 br label %load_latch\n\n\
         load_latch:\n\
         \x20 %lk_val = phi i32 [ %ord_key, %load_elem ], [ 0, %load_zero ]\n\
         \x20 %lp = getelementptr inbounds i32, ptr addrspace(3) @{kname}.lds_k, i32 %lslot\n\
         \x20 store i32 %lk_val, ptr addrspace(3) %lp, align 4\n\
         \x20 %lt_next = add nuw nsw i32 %lt, 1\n\
         \x20 %lt_more = icmp ult i32 %lt_next, %n_tiles\n\
         \x20 br i1 %lt_more, label %load_loop, label %outer_loop\n\n\
         outer_loop:\n\
         \x20 %iter = phi i32 [ 0, %load_latch ], [ %iter_next, %outer_latch ]\n\
         \x20 br label %scan_loop\n\n\
         scan_loop:\n\
         \x20 %st = phi i32 [ 0, %outer_loop ], [ %st_next, %scan_loop ]\n\
         \x20 %bk = phi i32 [ 0, %outer_loop ], [ %bk_new, %scan_loop ]\n\
         \x20 %bi = phi i32 [ 2147483647, %outer_loop ], [ %bi_new, %scan_loop ]\n\
         \x20 %sbase = shl i32 %st, 6\n\
         \x20 %sslot = add i32 %sbase, %tid\n\
         \x20 %slp = getelementptr inbounds i32, ptr addrspace(3) @{kname}.lds_k, i32 %sslot\n\
         \x20 %sv_k = load i32, ptr addrspace(3) %slp, align 4\n\
         \x20 %s_gt = icmp ugt i32 %sv_k, %bk\n\
         \x20 %bk_new = select i1 %s_gt, i32 %sv_k, i32 %bk\n\
         \x20 %bi_new = select i1 %s_gt, i32 %sslot, i32 %bi\n\
         \x20 %st_next = add nuw nsw i32 %st, 1\n\
         \x20 %st_more = icmp ult i32 %st_next, %n_tiles\n\
         \x20 br i1 %st_more, label %scan_loop, label %reduce\n\n\
         reduce:\n"
    );
    let mut cur_k = "%bk_new".to_owned();
    let mut cur_i = "%bi_new".to_owned();
    for (step, mask) in [(16, 16415), (8, 8223), (4, 4127), (2, 2079), (1, 1055)] {
        let _ = write!(
            out,
            "  %ok_{step} = call i32 @llvm.amdgcn.ds.swizzle(i32 {cur_k}, i32 {mask})\n\
             \x20 %oi_{step} = call i32 @llvm.amdgcn.ds.swizzle(i32 {cur_i}, i32 {mask})\n\
             \x20 %gt_{step} = icmp ugt i32 %ok_{step}, {cur_k}\n\
             \x20 %eq_{step} = icmp eq i32 %ok_{step}, {cur_k}\n\
             \x20 %lti_{step} = icmp ult i32 %oi_{step}, {cur_i}\n\
             \x20 %tie_{step} = and i1 %eq_{step}, %lti_{step}\n\
             \x20 %tk_{step} = or i1 %gt_{step}, %tie_{step}\n\
             \x20 %nk_{step} = select i1 %tk_{step}, i32 %ok_{step}, i32 {cur_k}\n\
             \x20 %ni_{step} = select i1 %tk_{step}, i32 %oi_{step}, i32 {cur_i}\n"
        );
        cur_k = format!("%nk_{step}");
        cur_i = format!("%ni_{step}");
    }
    if is_wave64 {
        let _ = write!(
            out,
            "  %ok32 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bperm_addr, i32 {cur_k})\n\
             \x20 %oi32 = call i32 @llvm.amdgcn.ds.bpermute(i32 %bperm_addr, i32 {cur_i})\n\
             \x20 %gt32 = icmp ugt i32 %ok32, {cur_k}\n\
             \x20 %eq32 = icmp eq i32 %ok32, {cur_k}\n\
             \x20 %lti32 = icmp ult i32 %oi32, {cur_i}\n\
             \x20 %tie32 = and i1 %eq32, %lti32\n\
             \x20 %tk32 = or i1 %gt32, %tie32\n\
             \x20 %gi = select i1 %tk32, i32 %oi32, i32 {cur_i}\n\
             \x20 br label %after_reduce\n\n"
        );
    } else {
        let _ = write!(
            out,
            "  br i1 %w32_is0, label %w32_wr, label %w32_sync\n\n\
             w32_wr:\n\
             \x20 %wkp = getelementptr inbounds i32, ptr addrspace(3) @{kname}.lds_wk, i32 %w32_w\n\
             \x20 %wip = getelementptr inbounds i32, ptr addrspace(3) @{kname}.lds_wi, i32 %w32_w\n\
             \x20 store i32 {cur_k}, ptr addrspace(3) %wkp, align 4\n\
             \x20 store i32 {cur_i}, ptr addrspace(3) %wip, align 4\n\
             \x20 br label %w32_sync\n\n\
             w32_sync:\n\
             \x20 fence syncscope(\"workgroup\") release\n\
             \x20 call void @llvm.amdgcn.s.barrier()\n\
             \x20 fence syncscope(\"workgroup\") acquire\n\
             \x20 %rkp = getelementptr inbounds i32, ptr addrspace(3) @{kname}.lds_wk, i32 %w32_ow\n\
             \x20 %rip = getelementptr inbounds i32, ptr addrspace(3) @{kname}.lds_wi, i32 %w32_ow\n\
             \x20 %ok32 = load i32, ptr addrspace(3) %rkp, align 4\n\
             \x20 %oi32 = load i32, ptr addrspace(3) %rip, align 4\n\
             \x20 %gt32 = icmp ugt i32 %ok32, {cur_k}\n\
             \x20 %eq32 = icmp eq i32 %ok32, {cur_k}\n\
             \x20 %lti32 = icmp ult i32 %oi32, {cur_i}\n\
             \x20 %tie32 = and i1 %eq32, %lti32\n\
             \x20 %tk32 = or i1 %gt32, %tie32\n\
             \x20 %gi = select i1 %tk32, i32 %oi32, i32 {cur_i}\n\
             \x20 fence syncscope(\"workgroup\") release\n\
             \x20 call void @llvm.amdgcn.s.barrier()\n\
             \x20 fence syncscope(\"workgroup\") acquire\n\
             \x20 br label %after_reduce\n\n"
        );
    }
    let _ = write!(
        out,
        "after_reduce:\n\
         \x20 %win_lane = and i32 %gi, 63\n\
         \x20 %is_owner = icmp eq i32 %tid, %win_lane\n\
         \x20 br i1 %is_owner, label %clear_slot, label %maybe_write\n\n\
         clear_slot:\n\
         \x20 %cp = getelementptr inbounds i32, ptr addrspace(3) @{kname}.lds_k, i32 %gi\n\
         \x20 store i32 0, ptr addrspace(3) %cp, align 4\n\
         \x20 br label %maybe_write\n\n\
         maybe_write:\n\
         \x20 br i1 %is_tid0, label %write_dst, label %outer_latch\n\n\
         write_dst:\n\
         \x20 %dp = getelementptr inbounds i32, ptr addrspace(1) %dst_ptr, i32 %iter\n\
         \x20 store i32 %gi, ptr addrspace(1) %dp, align 4\n\
         \x20 br label %outer_latch\n\n\
         outer_latch:\n\
         \x20 %iter_next = add nuw nsw i32 %iter, 1\n\
         \x20 %iter_more = icmp ult i32 %iter_next, %k_eff\n\
         \x20 br i1 %iter_more, label %outer_loop, label %exit\n\n\
         exit:\n\
         \x20 ret void\n\
         }}\n\n"
    );
}

fn emit_unary_silu_add_f32_kernel(out: &mut String, attr_idx: u32) {
    const LOG2E_F64: &str = "0x3FF7154760000000";
    let kname = GGML_UNARY_SILU_ADD_F32_KERNEL_NAME;
    // Pointer args omit `noalias` because callers may legally alias in-place
    // (`dst_f32_ptr == x_ptr`, `dst_ptr == other_ptr`, `dst_ptr == dst_f32_ptr`, etc.).
    let _ = writeln!(
        out,
        "define amdgpu_kernel void @{kname}(\
         ptr addrspace(1) readonly %x_ptr, \
         ptr addrspace(1) readonly %other_ptr, \
         ptr addrspace(1) readonly %src2_ptr, \
         ptr addrspace(1) writeonly %dst_f32_ptr, \
         ptr addrspace(1) writeonly %dst_ptr, \
         i32 %k, i32 %flags) #{attr_idx} {{"
    );
    let _ = write!(
        out,
        "entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %wg = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %base = shl i32 %wg, 8\n\
         \x20 %idx32 = add i32 %base, %tid\n\
         \x20 %has_s2_b = and i32 %flags, 1\n\
         \x20 %has_s2 = icmp ne i32 %has_s2_b, 0\n\
         \x20 %wr_f32_b = and i32 %flags, 2\n\
         \x20 %wr_f32 = icmp ne i32 %wr_f32_b, 0\n\
         \x20 %vec4_b = and i32 %flags, 4\n\
         \x20 %is_vec4 = icmp ne i32 %vec4_b, 0\n\
         \x20 br i1 %is_vec4, label %v4_chk, label %sc_chk\n\n\
         v4_chk:\n\
         \x20 %k4 = lshr i32 %k, 2\n\
         \x20 %v4_ok = icmp ult i32 %idx32, %k4\n\
         \x20 br i1 %v4_ok, label %v4_body, label %exit\n\n\
         v4_body:\n\
         \x20 %v4_i64 = zext i32 %idx32 to i64\n\
         \x20 %v4_xp = getelementptr inbounds <4 x float>, ptr addrspace(1) %x_ptr, i64 %v4_i64\n\
         \x20 %v4_op = getelementptr inbounds <4 x float>, ptr addrspace(1) %other_ptr, i64 %v4_i64\n\
         \x20 %v4_x = load <4 x float>, ptr addrspace(1) %v4_xp, align 16\n\
         \x20 %v4_o = load <4 x float>, ptr addrspace(1) %v4_op, align 16\n"
    );
    for c in 0..4 {
        let _ = write!(
            out,
            "  %v4_x{c} = extractelement <4 x float> %v4_x, i32 {c}\n\
             \x20 %v4_nx{c} = fsub float 0.0, %v4_x{c}\n\
             \x20 %v4_nl{c} = fmul float %v4_nx{c}, {LOG2E_F64}\n\
             \x20 %v4_ex{c} = call float @llvm.exp2.f32(float %v4_nl{c})\n\
             \x20 %v4_dn{c} = fadd float 1.0, %v4_ex{c}\n\
             \x20 %v4_rc{c} = call float @llvm.amdgcn.rcp.f32(float %v4_dn{c})\n\
             \x20 %v4_sv{c} = fmul float %v4_x{c}, %v4_rc{c}\n"
        );
    }
    out.push_str(
        "  %v4_sva = insertelement <4 x float> poison, float %v4_sv0, i32 0\n\
         \x20 %v4_svb = insertelement <4 x float> %v4_sva, float %v4_sv1, i32 1\n\
         \x20 %v4_svc = insertelement <4 x float> %v4_svb, float %v4_sv2, i32 2\n\
         \x20 %v4_sv = insertelement <4 x float> %v4_svc, float %v4_sv3, i32 3\n\
         \x20 br i1 %wr_f32, label %v4_wr_f32, label %v4_add\n\n\
         v4_wr_f32:\n\
         \x20 %v4_fp = getelementptr inbounds <4 x float>, ptr addrspace(1) %dst_f32_ptr, i64 %v4_i64\n\
         \x20 store <4 x float> %v4_sv, ptr addrspace(1) %v4_fp, align 16\n\
         \x20 br label %v4_add\n\n\
         v4_add:\n\
         \x20 %v4_sum0 = fadd <4 x float> %v4_sv, %v4_o\n\
         \x20 br i1 %has_s2, label %v4_s2, label %v4_st\n\n\
         v4_s2:\n\
         \x20 %v4_s2p = getelementptr inbounds <4 x float>, ptr addrspace(1) %src2_ptr, i64 %v4_i64\n\
         \x20 %v4_s2v = load <4 x float>, ptr addrspace(1) %v4_s2p, align 16\n\
         \x20 %v4_sum1 = fadd <4 x float> %v4_sum0, %v4_s2v\n\
         \x20 br label %v4_st\n\n\
         v4_st:\n\
         \x20 %v4_res = phi <4 x float> [ %v4_sum0, %v4_add ], [ %v4_sum1, %v4_s2 ]\n\
         \x20 %v4_dp = getelementptr inbounds <4 x float>, ptr addrspace(1) %dst_ptr, i64 %v4_i64\n\
         \x20 store <4 x float> %v4_res, ptr addrspace(1) %v4_dp, align 16\n\
         \x20 br label %exit\n\n\
         sc_chk:\n\
         \x20 %sc_ok = icmp ult i32 %idx32, %k\n\
         \x20 br i1 %sc_ok, label %sc_body, label %exit\n\n\
         sc_body:\n\
         \x20 %sc_i64 = zext i32 %idx32 to i64\n\
         \x20 %sc_xp = getelementptr inbounds float, ptr addrspace(1) %x_ptr, i64 %sc_i64\n\
         \x20 %sc_op = getelementptr inbounds float, ptr addrspace(1) %other_ptr, i64 %sc_i64\n\
         \x20 %sc_x = load float, ptr addrspace(1) %sc_xp, align 4\n\
         \x20 %sc_o = load float, ptr addrspace(1) %sc_op, align 4\n\
         \x20 %sc_nx = fsub float 0.0, %sc_x\n",
    );
    let _ = write!(
        out,
        "  %sc_nl = fmul float %sc_nx, {LOG2E_F64}\n\
         \x20 %sc_ex = call float @llvm.exp2.f32(float %sc_nl)\n\
         \x20 %sc_dn = fadd float 1.0, %sc_ex\n\
         \x20 %sc_rc = call float @llvm.amdgcn.rcp.f32(float %sc_dn)\n\
         \x20 %sc_sv = fmul float %sc_x, %sc_rc\n\
         \x20 br i1 %wr_f32, label %sc_wr_f32, label %sc_add\n\n\
         sc_wr_f32:\n\
         \x20 %sc_fp = getelementptr inbounds float, ptr addrspace(1) %dst_f32_ptr, i64 %sc_i64\n\
         \x20 store float %sc_sv, ptr addrspace(1) %sc_fp, align 4\n\
         \x20 br label %sc_add\n\n\
         sc_add:\n\
         \x20 %sc_sum0 = fadd float %sc_sv, %sc_o\n\
         \x20 br i1 %has_s2, label %sc_s2, label %sc_st\n\n\
         sc_s2:\n\
         \x20 %sc_s2p = getelementptr inbounds float, ptr addrspace(1) %src2_ptr, i64 %sc_i64\n\
         \x20 %sc_s2v = load float, ptr addrspace(1) %sc_s2p, align 4\n\
         \x20 %sc_sum1 = fadd float %sc_sum0, %sc_s2v\n\
         \x20 br label %sc_st\n\n\
         sc_st:\n\
         \x20 %sc_res = phi float [ %sc_sum0, %sc_add ], [ %sc_sum1, %sc_s2 ]\n\
         \x20 %sc_dp = getelementptr inbounds float, ptr addrspace(1) %dst_ptr, i64 %sc_i64\n\
         \x20 store float %sc_res, ptr addrspace(1) %sc_dp, align 4\n\
         \x20 br label %exit\n\n\
         exit:\n\
         \x20 ret void\n\
         }}\n\n"
    );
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

        let gdn_name = "_Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4ELb1EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args";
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
        assert_eq!(d_gdn.grid_dim, [48, 1, 32]);
        assert_eq!(d_gdn.block_dim, [64, 1, 1]);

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

        let q4k_name = "_Z21dequantize_block_q4_KI6__halfEvPKvPT_";
        let q5k_name = "_Z21dequantize_block_q5_KI6__halfEvPKvPT_";
        let iq4xs_name = "_Z23dequantize_block_iq4_xsI6__halfEvPKvPT_";
        let dq_meta = KernelMetadata {
            symbol: format!("{q5k_name}.kd"),
            name: q5k_name.to_owned(),
            kernarg_segment_size: 16,
            group_segment_fixed_size: 0,
            private_segment_fixed_size: 0,
            wavefront_size: 64,
            max_flat_workgroup_size: 256,
            args: vec![ptr_arg("vx", 0), ptr_arg("yy", 8)],
        };
        assert!(is_ggml_dequant_q4_k_f16_symbol(q4k_name, &dq_meta));
        assert!(is_ggml_dequant_q5_k_f16_symbol(q5k_name, &dq_meta));
        assert!(!is_ggml_dequant_iq4_xs_f16_symbol(q5k_name, &dq_meta));
        assert!(is_ggml_dequant_iq4_xs_f16_symbol(iq4xs_name, &dq_meta));
        let mut dq_ka = [0u8; 16];
        dq_ka[0..8].copy_from_slice(&0x1000u64.to_le_bytes());
        dq_ka[8..16].copy_from_slice(&0x2000u64.to_le_bytes());
        let d_q5 = decode_ggml_dequant_f16_launch(&dq_meta, [128, 1, 1], &dq_ka, 256, 176)
            .expect("decode q5k");
        assert_eq!(d_q5.grid_dim, [8, 1, 1]);
        assert_eq!(d_q5.block_dim, [256, 1, 1]);
        assert_eq!(d_q5.vx_bytes, 128 * 176);
        assert_eq!(d_q5.y_bytes, 128 * 256 * 2);
        let d_iq4 = decode_ggml_dequant_f16_launch(&dq_meta, [64, 1, 1], &dq_ka, 256, 136)
            .expect("decode iq4xs");
        assert_eq!(d_iq4.grid_dim, [4, 1, 1]);
        assert_eq!(d_iq4.vx_bytes, 64 * 136);
        assert_eq!(d_iq4.y_bytes, 64 * 256 * 2);

        let f2h_name = "_Z23convert_unary_cont_vec4If6__halfEvPKvPT0_l";
        let h2f_name = "_Z23convert_unary_cont_vec4I6__halffEvPKvPT0_l";
        let cvt_meta = KernelMetadata {
            symbol: format!("{f2h_name}.kd"),
            name: f2h_name.to_owned(),
            kernarg_segment_size: 24,
            group_segment_fixed_size: 0,
            private_segment_fixed_size: 0,
            wavefront_size: 64,
            max_flat_workgroup_size: 256,
            args: vec![
                ptr_arg("vx", 0),
                ptr_arg("y", 8),
                KernelArgMetadata {
                    name: "k4".to_owned(),
                    offset: 16,
                    size: 8,
                    value_kind: ValueKind::ByValue,
                },
            ],
        };
        assert!(is_ggml_cvt_f32_to_f16_v4_symbol(f2h_name, &cvt_meta));
        assert!(!is_ggml_cvt_f16_to_f32_v4_symbol(f2h_name, &cvt_meta));
        assert!(is_ggml_cvt_f16_to_f32_v4_symbol(h2f_name, &cvt_meta));
        let mut cvt_ka = [0u8; 24];
        cvt_ka[0..8].copy_from_slice(&0x1000u64.to_le_bytes());
        cvt_ka[8..16].copy_from_slice(&0x2000u64.to_le_bytes());
        cvt_ka[16..24].copy_from_slice(&2560i64.to_le_bytes());
        let d_cvt = decode_ggml_cvt_v4_launch(&cvt_meta, [10, 1, 1], &cvt_ka, 4, 2)
            .expect("decode cvt");
        assert_eq!(d_cvt.grid_dim, [3, 1, 1]);
        assert_eq!(d_cvt.block_dim, [256, 1, 1]);
        assert_eq!(d_cvt.vx_bytes, 2560 * 16);
        assert_eq!(d_cvt.y_bytes, 2560 * 8);
    }

    #[test]
    fn gdn_mma_symbol_abi_decode_and_numerical_reference() {
        let sym = "_ZN29ggml_cuda_gated_delta_net_mma10gdn_singleILi16ELi32ELi1EEEv22ggml_cuda_gdn_mma_args";
        let meta = KernelMetadata {
            symbol: format!("{sym}.kd"),
            name: sym.to_owned(),
            kernarg_segment_size: 184,
            group_segment_fixed_size: 38_016,
            private_segment_fixed_size: 0,
            wavefront_size: 32,
            max_flat_workgroup_size: 256,
            args: vec![KernelArgMetadata {
                name: "a".to_owned(),
                offset: 0,
                size: 184,
                value_kind: ValueKind::ByValue,
            }],
        };
        let parsed = parse_ggml_gdn_mma_symbol(sym, &meta).expect("parse gdn_single<16,32,1>");
        assert_eq!(parsed.chunk_size, 16);
        assert_eq!(parsed.v_tile, 32);
        assert_eq!(parsed.blocks, 1);

        // b13603: leading `float` template arg (`If`) + templated `ggml_cuda_gdn_mma_args<float>`.
        let sym_b13603 = "_ZN29ggml_cuda_gated_delta_net_mma10gdn_singleIfLi16ELi32ELi1EEEv22ggml_cuda_gdn_mma_argsIT_E";
        let mut meta_b13603 = meta.clone();
        meta_b13603.symbol = format!("{sym_b13603}.kd");
        meta_b13603.name = sym_b13603.to_owned();
        let parsed_b13603 = parse_ggml_gdn_mma_symbol(sym_b13603, &meta_b13603)
            .expect("parse b13603 gdn_single<float,16,32,1>");
        assert_eq!(parsed_b13603, parsed);

        // b13603 default BLOCKS=1 form.
        let sym_b13603_d1 = "_ZN29ggml_cuda_gated_delta_net_mma10gdn_singleIfLi16ELi32EEEv22ggml_cuda_gdn_mma_argsIT_E";
        assert_eq!(
            parse_ggml_gdn_mma_symbol(sym_b13603_d1, &meta_b13603),
            Some(parsed)
        );

        // Non-matching symbol / mismatched template / non-f32 / bad struct size rejected.
        assert!(parse_ggml_gdn_mma_symbol("other_kernel", &meta).is_none());
        assert!(parse_ggml_gdn_mma_symbol(
            "_ZN29ggml_cuda_gated_delta_net_mma10gdn_singleIfLi16ELi32ELi1EEEv22ggml_cuda_gdn_mma_args",
            &meta
        )
        .is_none());
        assert!(parse_ggml_gdn_mma_symbol(
            "_ZN29ggml_cuda_gated_delta_net_mma10gdn_singleILi16ELi32ELi1EEEv22ggml_cuda_gdn_mma_argsIT_E",
            &meta
        )
        .is_none());
        assert!(parse_ggml_gdn_mma_symbol(
            "_ZN29ggml_cuda_gated_delta_net_mma10gdn_singleIDhLi16ELi32ELi1EEEv22ggml_cuda_gdn_mma_argsIT_E",
            &meta_b13603
        )
        .is_none());
        let mut bad_meta = meta.clone();
        bad_meta.args[0].size = 180;
        assert!(parse_ggml_gdn_mma_symbol(sym, &bad_meta).is_none());
        assert!(parse_ggml_gdn_mma_symbol(sym_b13603, &bad_meta).is_none());

        // Pack exact ggml_cuda_gdn_mma_args layout (184 B, ade310008).
        let mut ka = [0u8; 184];
        for i in 0..8usize {
            ka[i * 8..(i + 1) * 8].copy_from_slice(&(0x10_0000u64 + i as u64 * 0x1000).to_le_bytes());
        }
        let h: i64 = 32;
        let h_k: i64 = 16;
        let n_tokens: i64 = 512;
        let n_seqs: i64 = 1;
        let rq3: i64 = 1;
        let sq1: i64 = 128;
        let sq2: i64 = 128 * h_k;
        let sq3: i64 = sq2 * n_tokens;
        let sv1: i64 = 128;
        let sv2: i64 = 128 * h;
        let sv3: i64 = sv2 * n_tokens;
        let sb1: i64 = 1;
        let sb2: i64 = h;
        let sb3: i64 = h * n_tokens;
        for (idx, val) in [
            h, h_k, n_tokens, n_seqs, rq3, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
        ]
        .iter()
        .enumerate()
        {
            ka[64 + idx * 8..72 + idx * 8].copy_from_slice(&val.to_le_bytes());
        }
        let scale = 1.0f32 / 128.0f32.sqrt();
        ka[176..180].copy_from_slice(&scale.to_le_bytes());
        ka[180] = 1; // eligible = true

        let dec = decode_ggml_gdn_mma_launch(parsed, &meta, &ka).expect("decode gdn_mma");
        let dec_b13603 = decode_ggml_gdn_mma_launch(parsed_b13603, &meta_b13603, &ka)
            .expect("decode b13603 gdn_mma");
        assert_eq!(dec_b13603, dec);
        assert_eq!(dec.q_ptr, 0x10_0000);
        assert_eq!(dec.state_out_ptr, 0x10_7000);
        assert_eq!(dec.h, 32);
        assert_eq!(dec.h_k, 16);
        assert_eq!(dec.n_tokens, 512);
        assert_eq!(dec.n_seqs, 1);
        assert_eq!(dec.grid_dim, [8, 32, 1]);
        assert_eq!(dec.block_dim, [256, 1, 1]);
        assert_eq!(&dec.kernarg[..180], &ka[..180]);

        // eligible == 0 rejected.
        let mut ka_inelig = ka;
        ka_inelig[180] = 0;
        assert!(decode_ggml_gdn_mma_launch(parsed, &meta, &ka_inelig).is_none());

        // CPU numerical reference: exact FP32 recurrence vs chunked C=16 V=16 BF16-hi+lo Wy-rep.
        fn f32_to_bf16_pair(x: f32) -> (f32, f32) {
            let to_bf = |v: f32| -> f32 {
                let b = v.to_bits();
                let lsb = (b >> 16) & 1;
                let h = b.wrapping_add(0x7fff + lsb) >> 16;
                f32::from_bits(h << 16)
            };
            let hi = to_bf(x);
            let lo = to_bf(x - hi);
            (hi, lo)
        }
        fn prod_bf16_pair(a: &[Vec<f32>], b: &[Vec<f32>]) -> Vec<Vec<f32>> {
            let m = a.len();
            let k = a[0].len();
            let n = b[0].len();
            let ap: Vec<Vec<(f32, f32)>> = a
                .iter()
                .map(|r| r.iter().map(|&x| f32_to_bf16_pair(x)).collect())
                .collect();
            let bp: Vec<Vec<(f32, f32)>> = b
                .iter()
                .map(|r| r.iter().map(|&x| f32_to_bf16_pair(x)).collect())
                .collect();
            let mut out = vec![vec![0.0f32; n]; m];
            for i in 0..m {
                for j in 0..n {
                    let mut acc = 0.0f32;
                    for kk in 0..k {
                        acc += ap[i][kk].1 * bp[kk][j].0;
                    }
                    for kk in 0..k {
                        acc += ap[i][kk].0 * bp[kk][j].1;
                    }
                    for kk in 0..k {
                        acc += ap[i][kk].0 * bp[kk][j].0;
                    }
                    out[i][j] = acc;
                }
            }
            out
        }
        const D: usize = 128;
        const V: usize = 16;
        const C: usize = 16;
        const T: usize = 37; // 2 full chunks + tail chunk of 5
        let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut rng = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
            u * 2.0 - 1.0
        };
        let norm_row = |rng: &mut dyn FnMut() -> f32| -> Vec<f32> {
            let v: Vec<f32> = (0..D).map(|_| rng()).collect();
            let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            v.into_iter().map(|x| x / n).collect()
        };
        let q: Vec<Vec<f32>> = (0..T).map(|_| norm_row(&mut rng)).collect();
        let k: Vec<Vec<f32>> = (0..T).map(|_| norm_row(&mut rng)).collect();
        let v: Vec<Vec<f32>> = (0..T).map(|_| (0..V).map(|_| rng() * 0.5).collect()).collect();
        let g: Vec<f32> = (0..T).map(|_| -rng().abs() * 0.1).collect();
        let beta: Vec<f32> = (0..T).map(|_| 0.1 + rng().abs() * 0.7).collect();
        let s0: Vec<Vec<f32>> = (0..D).map(|_| (0..V).map(|_| rng() * 0.1).collect()).collect();

        // Exact FP32 token-by-token recurrence.
        let mut s_ref = s0.clone();
        let mut o_ref = vec![vec![0.0f32; V]; T];
        for t in 0..T {
            let gt = g[t].exp();
            for col in 0..V {
                let mut kv = 0.0f32;
                for d in 0..D {
                    kv += s_ref[d][col] * k[t][d];
                }
                let del = (v[t][col] - gt * kv) * beta[t];
                let mut o = 0.0f32;
                for d in 0..D {
                    s_ref[d][col] = gt * s_ref[d][col] + k[t][d] * del;
                    o += s_ref[d][col] * q[t][d];
                }
                o_ref[t][col] = o * scale;
            }
        }

        // Chunked Wy-representation with BF16 hi+lo 3-term product.
        let mut s_mma = s0;
        let mut o_mma = vec![vec![0.0f32; V]; T];
        for t0 in (0..T).step_by(C) {
            let valid = (T - t0).min(C);
            let qc: Vec<Vec<f32>> = (0..C)
                .map(|t| {
                    if t < valid {
                        q[t0 + t].iter().map(|&x| x * scale).collect()
                    } else {
                        vec![0.0; D]
                    }
                })
                .collect();
            let kc: Vec<Vec<f32>> = (0..C)
                .map(|t| if t < valid { k[t0 + t].clone() } else { vec![0.0; D] })
                .collect();
            let kt: Vec<Vec<f32>> = (0..D)
                .map(|d| (0..C).map(|t| kc[t][d]).collect())
                .collect();
            let mut pref = [0.0f32; C];
            let mut acc = 0.0f32;
            for t in 0..C {
                acc += if t < valid { g[t0 + t] } else { 0.0 };
                pref[t] = acc;
            }
            let bc: [f32; C] = core::array::from_fn(|t| if t < valid { beta[t0 + t] } else { 0.0 });
            let qs = prod_bf16_pair(&qc, &s_mma);
            let ks = prod_bf16_pair(&kc, &s_mma);
            let kk = prod_bf16_pair(&kc, &kt);
            let qk = prod_bf16_pair(&qc, &kt);
            let mut lower = vec![vec![0.0f32; C]; C];
            let mut p = vec![vec![0.0f32; C]; C];
            let mut delta = vec![vec![0.0f32; V]; C];
            let mut base_out = vec![vec![0.0f32; V]; C];
            for r in 0..valid {
                let dec = pref[r].exp();
                for c in 0..r {
                    lower[r][c] = kk[r][c] * (pref[r] - pref[c]).exp() * bc[r];
                }
                for c in 0..=r {
                    p[r][c] = qk[r][c] * (pref[r] - pref[c]).exp();
                }
                for j in 0..V {
                    delta[r][j] = bc[r] * (v[t0 + r][j] - dec * ks[r][j]);
                    base_out[r][j] = dec * qs[r][j];
                }
            }
            let mut inv = vec![vec![0.0f32; C]; C];
            for r in 0..C {
                let mut x = [0.0f32; C];
                for c in 0..C {
                    x[c] = if c == r {
                        1.0
                    } else if c < r {
                        -lower[r][c]
                    } else {
                        0.0
                    };
                }
                for pivot in (1..15).rev() {
                    if pivot < r {
                        let xp = x[pivot];
                        for c in 0..pivot {
                            x[c] -= xp * lower[pivot][c];
                        }
                    }
                }
                inv[r].copy_from_slice(&x);
            }
            let w = prod_bf16_pair(&inv, &delta);
            let pw = prod_bf16_pair(&p, &w);
            for t in 0..valid {
                for j in 0..V {
                    o_mma[t0 + t][j] = base_out[t][j] + pw[t][j];
                }
            }
            let wd: Vec<Vec<f32>> = (0..C)
                .map(|t| {
                    if t < valid {
                        let dec = (pref[valid - 1] - pref[t]).exp();
                        w[t].iter().map(|&x| x * dec).collect()
                    } else {
                        vec![0.0; V]
                    }
                })
                .collect();
            let decay_end = pref[valid - 1].exp();
            let kw = prod_bf16_pair(&kt, &wd);
            for d in 0..D {
                for j in 0..V {
                    s_mma[d][j] = decay_end * s_mma[d][j] + kw[d][j];
                }
            }
        }
        let max_o = (0..T)
            .flat_map(|t| (0..V).map(move |j| (t, j)))
            .map(|(t, j)| (o_ref[t][j] - o_mma[t][j]).abs())
            .fold(0.0f32, f32::max);
        let max_s = (0..D)
            .flat_map(|d| (0..V).map(move |j| (d, j)))
            .map(|(d, j)| (s_ref[d][j] - s_mma[d][j]).abs())
            .fold(0.0f32, f32::max);
        assert!(max_o < 1e-5, "max output error too high: {max_o}");
        assert!(max_s < 1e-5, "max state error too high: {max_s}");

        for target in [
            IsaTarget::Gfx942,
            IsaTarget::Gfx950,
            IsaTarget::Gfx1100,
            IsaTarget::Gfx1200,
        ] {
            let ir = crate::q4_gemv::emit_q4_gemv_module_llvm_ir(target);
            assert!(
                ir.contains(&format!(
                    "define amdgpu_kernel void @{GGML_GDN_MMA_D128_KERNEL_NAME}("
                )),
                "missing gdn_mma kernel for {target}"
            );
            if target.is_cdna() {
                assert!(
                    ir.contains("@llvm.amdgcn.mfma.f32.16x16x16bf16.1k("),
                    "expected BF16 MFMA intrinsic for {target}"
                );
            } else {
                assert!(
                    !ir.contains("@llvm.amdgcn.mfma.f32.16x16x16bf16.1k("),
                    "unexpected MFMA intrinsic for RDNA target {target}"
                );
            }
            if let Ok(dir) = std::env::var("AMDA_DUMP_GDN_IR_DIR") {
                std::fs::create_dir_all(&dir).expect("create dump dir");
                std::fs::write(format!("{dir}/q4_gemv_{target}.ll"), ir).expect("write ir");
            }
        }
    }

    #[test]
    fn dsv4_hc_pre_and_post_symbol_guards_numerical_and_ir_emit() {
        let pre_sym = "_Z11dsv4_hc_preILb1EfEvPKT0_S2_PS0_lllllllllllf";
        let pre_args: Vec<KernelArgMetadata> = (0..14)
            .map(|i| KernelArgMetadata {
                name: format!("p{i}"),
                offset: i * 8,
                size: 8,
                value_kind: if i < 3 {
                    ValueKind::GlobalBuffer
                } else {
                    ValueKind::ByValue
                },
            })
            .chain(std::iter::once(val32_arg("scale", 112)))
            .collect();
        let pre_meta = KernelMetadata {
            symbol: format!("{pre_sym}.kd"),
            name: pre_sym.to_owned(),
            kernarg_segment_size: 116,
            group_segment_fixed_size: 0,
            private_segment_fixed_size: 0,
            wavefront_size: 64,
            max_flat_workgroup_size: 64,
            args: pre_args,
        };
        let p_pre = parse_ggml_dsv4_hc_pre_symbol(pre_sym, &pre_meta).expect("parse pre");
        assert!(p_pre.gated);

        // Reject master's affine/ungated 3-template-arg variants, non-float, and wrong arity/sizes.
        let pre_master_sym = "_Z11dsv4_hc_preILb0ELb1EfEvPKT0_S2_PS0_lllllllllllf";
        assert!(parse_ggml_dsv4_hc_pre_symbol(pre_master_sym, &pre_meta).is_none());
        let pre_b13603_sym = "_Z11dsv4_hc_preILb1ELb0EfEvPKT1_S2_PS1_lllllllllllfPKfS4_ff";
        let mut pre_b13603_meta = pre_meta.clone();
        pre_b13603_meta.name = pre_b13603_sym.to_owned();
        pre_b13603_meta.args.push(ptr_arg("w_scale_in", 120));
        pre_b13603_meta.args.push(ptr_arg("w_base", 128));
        pre_b13603_meta.args.push(val32_arg("w_scale_out", 136));
        pre_b13603_meta.args.push(val32_arg("w_bias_out", 140));
        let p_b13603 =
            parse_ggml_dsv4_hc_pre_symbol(pre_b13603_sym, &pre_b13603_meta).expect("b13603 pre");
        assert!(p_b13603.gated);
        assert!(parse_ggml_dsv4_hc_pre_symbol(pre_b13603_sym, &pre_meta).is_none());
        let pre_affine_sym = "_Z11dsv4_hc_preILb1ELb1EfEvPKT1_S2_PS1_lllllllllllfPKfS4_ff";
        assert!(parse_ggml_dsv4_hc_pre_symbol(pre_affine_sym, &pre_b13603_meta).is_none());
        let pre_ungated_sym = "_Z11dsv4_hc_preILb0EfEvPKT0_S2_PS0_lllllllllllf";
        assert!(parse_ggml_dsv4_hc_pre_symbol(pre_ungated_sym, &pre_meta).is_none());
        let pre_half_sym = "_Z11dsv4_hc_preILb1E6__halfEvPKT0_S2_PS0_lllllllllllf";
        assert!(parse_ggml_dsv4_hc_pre_symbol(pre_half_sym, &pre_meta).is_none());
        let mut bad_pre_meta = pre_meta.clone();
        bad_pre_meta.args[14].size = 8;
        assert!(parse_ggml_dsv4_hc_pre_symbol(pre_sym, &bad_pre_meta).is_none());
        bad_pre_meta = pre_meta.clone();
        bad_pre_meta.args.pop();
        assert!(parse_ggml_dsv4_hc_pre_symbol(pre_sym, &bad_pre_meta).is_none());

        let pack_pre = |x: u64,
                        w: u64,
                        d: u64,
                        n_embd: i64,
                        hc: i64,
                        n_tokens: i64,
                        sx: [i64; 3],
                        sw: [i64; 3],
                        sd: [i64; 2],
                        scale: f32| {
            let mut ka = [0u8; 116];
            ka[0..8].copy_from_slice(&x.to_le_bytes());
            ka[8..16].copy_from_slice(&w.to_le_bytes());
            ka[16..24].copy_from_slice(&d.to_le_bytes());
            let vals = [
                n_embd, hc, n_tokens, sx[0], sx[1], sx[2], sw[0], sw[1], sw[2], sd[0], sd[1],
            ];
            for (i, v) in vals.iter().enumerate() {
                ka[24 + i * 8..32 + i * 8].copy_from_slice(&v.to_le_bytes());
            }
            ka[112..116].copy_from_slice(&scale.to_le_bytes());
            ka
        };
        let n_embd = 260i64; // 65 vec4 -> 2 WGs on X
        let n_tokens = 3i64;
        let pre_ka = pack_pre(
            0x1000,
            0x2000,
            0x3000,
            n_embd,
            4,
            n_tokens,
            [1, n_embd, n_embd * 4],
            [1, n_embd, n_embd * 4],
            [1, n_embd],
            0.25,
        );
        let d_pre = decode_ggml_dsv4_hc_pre_launch(p_pre, &pre_meta, &pre_ka).expect("decode pre");
        assert_eq!(d_pre.grid_dim, [2, 3, 1]);
        assert_eq!(d_pre.block_dim, [64, 1, 1]);
        assert_eq!(d_pre.n_vec4, 65);
        assert_eq!(d_pre.sx1_b, n_embd * 4);
        assert_eq!(d_pre.sx2_b, n_embd * 16);
        assert_eq!(d_pre.sd1_b, n_embd * 4);
        assert_eq!(u32::from_le_bytes(d_pre.kernarg[64..68].try_into().unwrap()), 65);
        assert_eq!(
            f32::from_le_bytes(d_pre.kernarg[68..72].try_into().unwrap()),
            0.25
        );

        // Pre guard rejections.
        let bad_pre_cases = [
            pack_pre(0, 0x2000, 0x3000, 16, 4, 1, [1, 16, 64], [1, 16, 64], [1, 16], 1.0),
            pack_pre(0x1000, 0x2004, 0x3000, 16, 4, 1, [1, 16, 64], [1, 16, 64], [1, 16], 1.0),
            pack_pre(0x1000, 0x2000, 0x3008, 16, 4, 1, [1, 16, 64], [1, 16, 64], [1, 16], 1.0),
            pack_pre(0x1000, 0x2000, 0x3000, 16, 2, 1, [1, 16, 64], [1, 16, 64], [1, 16], 1.0),
            pack_pre(0x1000, 0x2000, 0x3000, 14, 4, 1, [1, 16, 64], [1, 16, 64], [1, 16], 1.0),
            pack_pre(0x1000, 0x2000, 0x3000, 0, 4, 1, [1, 16, 64], [1, 16, 64], [1, 16], 1.0),
            pack_pre(0x1000, 0x2000, 0x3000, 16, 4, 0, [1, 16, 64], [1, 16, 64], [1, 16], 1.0),
            pack_pre(
                0x1000,
                0x2000,
                0x3000,
                16,
                4,
                i64::from(u16::MAX) + 1,
                [1, 16, 64],
                [1, 16, 64],
                [1, 16],
                1.0,
            ),
            pack_pre(0x1000, 0x2000, 0x3000, 16, 4, 1, [2, 16, 64], [1, 16, 64], [1, 16], 1.0),
            pack_pre(0x1000, 0x2000, 0x3000, 16, 4, 1, [1, 18, 64], [1, 16, 64], [1, 16], 1.0),
            pack_pre(0x1000, 0x2000, 0x3000, 16, 4, 1, [1, 16, 64], [1, 16, 66], [1, 16], 1.0),
            pack_pre(0x1000, 0x2000, 0x3000, 16, 4, 1, [1, 16, 64], [1, 16, 64], [1, 17], 1.0),
        ];
        for (idx, bad) in bad_pre_cases.iter().enumerate() {
            assert!(
                decode_ggml_dsv4_hc_pre_launch(p_pre, &pre_meta, bad).is_none(),
                "pre bad case {idx} should be rejected"
            );
        }

        // Post symbol parse & reject.
        let post_sym = "_Z12dsv4_hc_postILb0ELb1EfEvPKT1_S2_S2_S2_PS0_llllllllllllllllff";
        let post_args: Vec<KernelArgMetadata> = (0..21)
            .map(|i| KernelArgMetadata {
                name: format!("q{i}"),
                offset: i * 8,
                size: 8,
                value_kind: if i < 5 {
                    ValueKind::GlobalBuffer
                } else {
                    ValueKind::ByValue
                },
            })
            .chain([
                val32_arg("gate_scale_in", 168),
                val32_arg("gate_scale_out", 172),
            ])
            .collect();
        let post_meta = KernelMetadata {
            symbol: format!("{post_sym}.kd"),
            name: post_sym.to_owned(),
            kernarg_segment_size: 176,
            group_segment_fixed_size: 0,
            private_segment_fixed_size: 0,
            wavefront_size: 64,
            max_flat_workgroup_size: 64,
            args: post_args,
        };
        let p_post = parse_ggml_dsv4_hc_post_symbol(post_sym, &post_meta).expect("parse post");
        assert!(!p_post.has_comb && p_post.gated);
        assert!(parse_ggml_dsv4_hc_post_symbol(
            "_Z12dsv4_hc_postILb1ELb1EfEvPKT1_S2_S2_S2_PS0_llllllllllllllllff",
            &post_meta
        )
        .is_none());
        assert!(parse_ggml_dsv4_hc_post_symbol(
            "_Z12dsv4_hc_postILb0ELb0EfEvPKT1_S2_S2_S2_PS0_llllllllllllllllff",
            &post_meta
        )
        .is_none());
        assert!(parse_ggml_dsv4_hc_post_symbol(
            "_Z12dsv4_hc_postILb1EfEvPKT1_S2_S2_S2_PS0_llllllllllllllllff",
            &post_meta
        )
        .is_none());

        #[allow(clippy::too_many_arguments)]
        let pack_post = |x: u64,
                         res: u64,
                         post: u64,
                         comb: u64,
                         dst: u64,
                         n_embd: i64,
                         hc: i64,
                         n_tokens: i64,
                         sx: [i64; 2],
                         sr: [i64; 3],
                         sp: [i64; 2],
                         sd: [i64; 3],
                         g_in: f32,
                         g_out: f32| {
            let mut ka = [0u8; 176];
            for (i, p) in [x, res, post, comb, dst].iter().enumerate() {
                ka[i * 8..(i + 1) * 8].copy_from_slice(&p.to_le_bytes());
            }
            let vals = [
                n_embd, hc, n_tokens, sx[0], sx[1], sr[0], sr[1], sr[2], sp[0], sp[1], 0, 0, 0,
                sd[0], sd[1], sd[2],
            ];
            for (i, v) in vals.iter().enumerate() {
                ka[40 + i * 8..48 + i * 8].copy_from_slice(&v.to_le_bytes());
            }
            ka[168..172].copy_from_slice(&g_in.to_le_bytes());
            ka[172..176].copy_from_slice(&g_out.to_le_bytes());
            ka
        };
        // Crucial: post_ptr at +4 alignment and sp0 = 2 must be ACCEPTED!
        let post_ka = pack_post(
            0x1000,
            0x2000,
            0x3004,
            0,
            0x4000,
            n_embd,
            4,
            n_tokens,
            [1, n_embd],
            [1, n_embd, n_embd * 4],
            [2, 9],
            [1, n_embd, n_embd * 4],
            0.5,
            2.0,
        );
        let d_post =
            decode_ggml_dsv4_hc_post_launch(p_post, &post_meta, &post_ka).expect("decode post");
        assert_eq!(d_post.grid_dim, [2, 3, 1]);
        assert_eq!(d_post.block_dim, [64, 1, 1]);
        assert_eq!(d_post.sp0_b, 8);
        assert_eq!(d_post.sp1_b, 36);
        assert_eq!(
            f32::from_le_bytes(d_post.kernarg[92..96].try_into().unwrap()),
            0.5
        );
        assert_eq!(
            f32::from_le_bytes(d_post.kernarg[96..100].try_into().unwrap()),
            2.0
        );

        // Post guard rejections (including 2-byte misaligned post_ptr, null ptrs, 16B misaligned x/res/dst, bad strides).
        let bad_post_cases = [
            pack_post(0x1000, 0x2000, 0x3002, 0, 0x4000, 16, 4, 1, [1, 16], [1, 16, 64], [1, 4], [1, 16, 64], 1.0, 1.0),
            pack_post(0x1004, 0x2000, 0x3004, 0, 0x4000, 16, 4, 1, [1, 16], [1, 16, 64], [1, 4], [1, 16, 64], 1.0, 1.0),
            pack_post(0x1000, 0x2008, 0x3004, 0, 0x4000, 16, 4, 1, [1, 16], [1, 16, 64], [1, 4], [1, 16, 64], 1.0, 1.0),
            pack_post(0x1000, 0x2000, 0, 0, 0x4000, 16, 4, 1, [1, 16], [1, 16, 64], [1, 4], [1, 16, 64], 1.0, 1.0),
            pack_post(0x1000, 0x2000, 0x3004, 0, 0x4004, 16, 4, 1, [1, 16], [1, 16, 64], [1, 4], [1, 16, 64], 1.0, 1.0),
            pack_post(0x1000, 0x2000, 0x3004, 0, 0x4000, 16, 4, 1, [1, 18], [1, 16, 64], [1, 4], [1, 16, 64], 1.0, 1.0),
            pack_post(0x1000, 0x2000, 0x3004, 0, 0x4000, 16, 4, 1, [1, 16], [1, 16, 66], [1, 4], [1, 16, 64], 1.0, 1.0),
            pack_post(0x1000, 0x2000, 0x3004, 0, 0x4000, 16, 4, 1, [1, 16], [1, 16, 64], [1, 4], [1, 16, 65], 1.0, 1.0),
            pack_post(0x1000, 0x2000, 0x3004, 0, 0x4000, 16, 8, 1, [1, 16], [1, 16, 64], [1, 4], [1, 16, 64], 1.0, 1.0),
            pack_post(0x1000, 0x2000, 0x3004, 0, 0x4000, 16, 4, 1, [1, 16], [1, 16, 64], [1, 4], [2, 16, 64], 1.0, 1.0),
        ];
        for (idx, bad) in bad_post_cases.iter().enumerate() {
            assert!(
                decode_ggml_dsv4_hc_post_launch(p_post, &post_meta, bad).is_none(),
                "post bad case {idx} should be rejected"
            );
        }

        // Numerical CPU reference check incl. ±100.0 logits and in-place aliasing.
        let sig_f32 = |w: f32| -> f32 { 1.0f32 / (1.0f32 + (-w * core::f32::consts::LOG2_E).exp2()) };
        let sig_f64 = |w: f32| -> f64 { 1.0f64 / (1.0f64 + (-(w as f64)).exp()) };
        let logits = [-100.0f32, -10.0, -0.5, 0.0, 0.5, 10.0, 100.0, 12.34];
        for &w in &logits {
            let s32 = sig_f32(w);
            let s64 = sig_f64(w) as f32;
            assert!(s32.is_finite(), "sigmoid({w}) must be finite, got {s32}");
            assert!((s32 - s64).abs() < 1e-6, "sigmoid({w}): {s32} vs {s64}");
        }
        assert_eq!(sig_f32(-100.0), 0.0);
        assert_eq!(sig_f32(100.0), 1.0);

        // In-place aliasing simulation for pre (dst == x[0..n_embd]) and post (dst == residual, sp0=2).
        let ne = 8usize;
        let nt = 2usize;
        let mut x_pre = vec![0.0f32; nt * 4 * ne];
        let mut w_pre = vec![0.0f32; nt * 4 * ne];
        for t in 0..nt {
            for h in 0..4 {
                for i in 0..ne {
                    let idx = t * 4 * ne + h * ne + i;
                    x_pre[idx] = ((t * 31 + h * 7 + i) as f32) * 0.1 - 1.5;
                    w_pre[idx] = match i {
                        0 => -100.0,
                        1 => 100.0,
                        _ => ((t * 13 + h * 5 + i) as f32) * 0.3 - 2.0,
                    };
                }
            }
        }
        let scale = 1.75f32;
        let mut expected_pre = vec![0.0f32; nt * ne];
        for t in 0..nt {
            for i in 0..ne {
                let mut sum = 0.0f64;
                for h in 0..4 {
                    let idx = t * 4 * ne + h * ne + i;
                    sum += (x_pre[idx] as f64) * sig_f64(w_pre[idx]);
                }
                expected_pre[t * ne + i] = (scale as f64 * sum) as f32;
            }
        }
        // Simulate kernel reading all 8 vec4 up front before writing to aliased x_pre.
        let mut x_alias = x_pre.clone();
        for t in 0..nt {
            for v in 0..(ne / 4) {
                let mut xs = [[0.0f32; 4]; 4];
                let mut ws = [[0.0f32; 4]; 4];
                for h in 0..4 {
                    for c in 0..4 {
                        let idx = t * 4 * ne + h * ne + v * 4 + c;
                        xs[h][c] = x_alias[idx];
                        ws[h][c] = w_pre[idx];
                    }
                }
                for c in 0..4 {
                    let mut sum = 0.0f32;
                    for h in 0..4 {
                        sum += xs[h][c] * sig_f32(ws[h][c]);
                    }
                    x_alias[t * ne + v * 4 + c] = scale * sum;
                }
            }
        }
        for i in 0..(nt * ne) {
            assert!(
                (x_alias[i] - expected_pre[i]).abs() < 1e-5,
                "pre mismatch at {i}: {} vs {}",
                x_alias[i],
                expected_pre[i]
            );
        }

        // Post simulation with sp0 = 2, sp1 = 9, dst aliasing residual, ±100.0 logits.
        let sp0 = 2usize;
        let sp1 = 9usize;
        let mut post_buf = vec![999.0f32; nt * sp1];
        for t in 0..nt {
            let vals = if t == 0 {
                [-100.0f32, 0.0, 1.5, 100.0]
            } else {
                [-3.0f32, 2.5, 100.0, -100.0]
            };
            for h in 0..4 {
                post_buf[t * sp1 + h * sp0] = vals[h];
            }
        }
        let x_post: Vec<f32> = (0..(nt * ne)).map(|i| (i as f32) * 0.25 - 1.0).collect();
        let mut res_alias: Vec<f32> = (0..(nt * 4 * ne)).map(|i| (i as f32) * 0.05 + 0.5).collect();
        let res_orig = res_alias.clone();
        let (g_in, g_out) = (1.5f32, 2.0f32);
        for t in 0..nt {
            let gs: [f32; 4] =
                core::array::from_fn(|h| g_out * sig_f32(g_in * post_buf[t * sp1 + h * sp0]));
            for v in 0..(ne / 4) {
                let mut xv = [0.0f32; 4];
                let mut rs = [[0.0f32; 4]; 4];
                for c in 0..4 {
                    xv[c] = x_post[t * ne + v * 4 + c];
                }
                for h in 0..4 {
                    for c in 0..4 {
                        rs[h][c] = res_alias[t * 4 * ne + h * ne + v * 4 + c];
                    }
                }
                for h in 0..4 {
                    for c in 0..4 {
                        res_alias[t * 4 * ne + h * ne + v * 4 + c] = xv[c] * gs[h] + rs[h][c];
                    }
                }
            }
        }
        for t in 0..nt {
            for h in 0..4 {
                let g64 = (g_out as f64) * sig_f64(g_in * post_buf[t * sp1 + h * sp0]);
                for i in 0..ne {
                    let idx = t * 4 * ne + h * ne + i;
                    let exp = (x_post[t * ne + i] as f64) * g64 + (res_orig[idx] as f64);
                    assert!(
                        ((res_alias[idx] as f64) - exp).abs() < 1e-5,
                        "post mismatch at {idx}: {} vs {exp}",
                        res_alias[idx]
                    );
                }
            }
        }

        // LLVM IR emit verification across CDNA3/CDNA4/RDNA3/RDNA4.
        for target in [
            IsaTarget::Gfx942,
            IsaTarget::Gfx950,
            IsaTarget::Gfx1100,
            IsaTarget::Gfx1200,
        ] {
            let ir = crate::q4_gemv::emit_q4_gemv_module_llvm_ir(target);
            let pre_hdr = format!("define amdgpu_kernel void @{GGML_DSV4_HC_PRE_W64_KERNEL_NAME}(");
            let post_hdr = format!("define amdgpu_kernel void @{GGML_DSV4_HC_POST_W64_KERNEL_NAME}(");
            let pre_start = ir
                .find(&pre_hdr)
                .unwrap_or_else(|| panic!("missing dsv4_hc_pre kernel for {target}"));
            let pre_end = ir[pre_start..].find("\n}\n").unwrap() + pre_start;
            let pre_fn = &ir[pre_start..pre_end];
            assert!(
                !pre_fn.contains("noalias"),
                "dsv4_hc_pre must not use noalias for {target}"
            );
            assert!(pre_fn.contains(") #4 {"), "dsv4_hc_pre must use attr #4");
            assert_eq!(
                pre_fn.matches("load <4 x float>").count(),
                8,
                "dsv4_hc_pre must issue 8 vec4 loads up front"
            );
            assert!(
                pre_fn.find("store <4 x float>").unwrap()
                    > pre_fn.rfind("load <4 x float>").unwrap()
            );
            assert!(
                !pre_fn.contains("fdiv float"),
                "dsv4_hc_pre must not emit software fdiv on {target}"
            );
            assert_eq!(
                pre_fn.matches("@llvm.amdgcn.rcp.f32(").count(),
                16,
                "dsv4_hc_pre must use 16 rcp.f32 calls on {target}"
            );

            let post_start = ir
                .find(&post_hdr)
                .unwrap_or_else(|| panic!("missing dsv4_hc_post kernel for {target}"));
            let post_end = ir[post_start..].find("\n}\n").unwrap() + post_start;
            let post_fn = &ir[post_start..post_end];
            assert!(
                !post_fn.contains("noalias"),
                "dsv4_hc_post must not use noalias for {target}"
            );
            assert!(post_fn.contains(") #4 {"), "dsv4_hc_post must use attr #4");
            assert_eq!(
                post_fn.matches("load float,").count(),
                4,
                "dsv4_hc_post must issue 4 uniform scalar post loads"
            );
            assert_eq!(
                post_fn.matches("load <4 x float>").count(),
                5,
                "dsv4_hc_post must issue 5 vec4 loads up front"
            );
            assert!(
                post_fn.find("store <4 x float>").unwrap()
                    > post_fn.rfind("load <4 x float>").unwrap()
            );
            assert!(
                !post_fn.contains("fdiv float"),
                "dsv4_hc_post must not emit software fdiv on {target}"
            );
            assert_eq!(
                post_fn.matches("@llvm.amdgcn.rcp.f32(").count(),
                4,
                "dsv4_hc_post must use 4 rcp.f32 calls on {target}"
            );
            assert!(post_fn.contains("i32 %_pad) #4"));
            if let Ok(dir) = std::env::var("AMDA_DUMP_DSV4_IR_DIR") {
                std::fs::create_dir_all(&dir).expect("create dump dir");
                std::fs::write(format!("{dir}/q4_gemv_{target}.ll"), ir).expect("write ir");
            }
        }
    }

    fn make_concat_meta() -> KernelMetadata {
        let cat_name = "_Z15concat_non_contIjLi0EEvPKcS1_Pcllllmmmmllllmmmmllllmmmm";
        let args: Vec<KernelArgMetadata> = (0..27)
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
        KernelMetadata {
            symbol: format!("{cat_name}.kd"),
            name: cat_name.to_owned(),
            kernarg_segment_size: 216,
            group_segment_fixed_size: 0,
            private_segment_fixed_size: 0,
            wavefront_size: 64,
            max_flat_workgroup_size: 256,
            args,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn pack_concat_ka(
        src0_ptr: u64,
        src1_ptr: u64,
        dst_ptr: u64,
        ne0: [i64; 4],
        nb0: [u64; 4],
        ne1: [i64; 4],
        nb1: [u64; 4],
        ned: [i64; 4],
        nbd: [u64; 4],
    ) -> [u8; 216] {
        let mut ka = [0u8; 216];
        for (i, v) in [src0_ptr, src1_ptr, dst_ptr].iter().enumerate() {
            ka[i * 8..(i + 1) * 8].copy_from_slice(&v.to_le_bytes());
        }
        for (i, v) in ne0.iter().enumerate() {
            ka[24 + i * 8..32 + i * 8].copy_from_slice(&v.to_le_bytes());
        }
        for (i, v) in nb0.iter().enumerate() {
            ka[56 + i * 8..64 + i * 8].copy_from_slice(&v.to_le_bytes());
        }
        for (i, v) in ne1.iter().enumerate() {
            ka[88 + i * 8..96 + i * 8].copy_from_slice(&v.to_le_bytes());
        }
        for (i, v) in nb1.iter().enumerate() {
            ka[120 + i * 8..128 + i * 8].copy_from_slice(&v.to_le_bytes());
        }
        for (i, v) in ned.iter().enumerate() {
            ka[152 + i * 8..160 + i * 8].copy_from_slice(&v.to_le_bytes());
        }
        for (i, v) in nbd.iter().enumerate() {
            ka[184 + i * 8..192 + i * 8].copy_from_slice(&v.to_le_bytes());
        }
        ka
    }

    #[allow(clippy::too_many_arguments)]
    fn simulate_concat_t0_cta(
        src0: &[u32],
        src1: &[u32],
        dst: &mut [u32],
        nb01: usize,
        nb02: usize,
        nb03: usize,
        nb10: usize,
        nb12: usize,
        nb13: usize,
        nb1: usize,
        nb2: usize,
        nb3: usize,
        ne00: usize,
        ne10: usize,
        ne1: usize,
        ne2: usize,
        wg_x: usize,
        wg_y: usize,
        wg_z: usize,
    ) {
        let mut lds = [0xDEAD_BEEFu32; 32 * 33];
        let col_base = wg_x * 32;
        let row_base = wg_y * 32;
        let i2 = wg_z % ne2;
        let i3 = wg_z / ne2;
        let s0_sl = (i2 * nb02 + i3 * nb03) / 4;
        let s1_sl = (i2 * nb12 + i3 * nb13) / 4;
        let d_sl = (i2 * nb2 + i3 * nb3) / 4;

        // Phase 1: coalesced loads along i1 into padded 32x33 LDS tile.
        for tid in 0..256usize {
            let tx = tid & 31;
            let ty = tid >> 5;
            let s1_row = row_base + tx;
            if s1_row < ne1 {
                for k in 0..4usize {
                    let lc = ty + k * 8;
                    let scol = col_base + lc;
                    if scol < ne10 {
                        let idx = s1_sl + (scol * nb10) / 4 + s1_row;
                        lds[lc * 33 + tx] = src1[idx];
                    } else {
                        break;
                    }
                }
            }
        }
        // Verify bank-conflict-free LDS indexing across tx=0..31 for any fixed lc / tx.
        for c in 0..32usize {
            let mut seen = [false; 32];
            for tx in 0..32usize {
                let bank = (c * 33 + tx) % 32;
                assert!(!seen[bank], "LDS write bank conflict at c={c}, tx={tx}");
                seen[bank] = true;
            }
        }
        for r in 0..32usize {
            let mut seen = [false; 32];
            for tx in 0..32usize {
                let bank = (tx * 33 + r) % 32;
                assert!(!seen[bank], "LDS read bank conflict at r={r}, tx={tx}");
                seen[bank] = true;
            }
        }
        // Phase 2: transposed LDS reads & coalesced dst writes along i0.
        for tid in 0..256usize {
            let tx = tid & 31;
            let ty = tid >> 5;
            let d_col = col_base + tx;
            if d_col < ne10 {
                for k in 0..4usize {
                    let lr = ty + k * 8;
                    let drow = row_base + lr;
                    if drow < ne1 {
                        let val = lds[tx * 33 + lr];
                        assert_ne!(val, 0xDEAD_BEEF, "read uninitialized LDS slot");
                        let didx = d_sl + (drow * nb1) / 4 + ne00 + d_col;
                        dst[didx] = val;
                    } else {
                        break;
                    }
                }
            }
        }
        // Phase 3: prefix copy by wg_x == 0 only.
        if wg_x == 0 && ne00 > 0 {
            for tid in 0..256usize {
                let tx = tid & 31;
                let ty = tid >> 5;
                for k in 0..4usize {
                    let prow = row_base + ty + k * 8;
                    if prow < ne1 {
                        let mut p0 = tx;
                        while p0 < ne00 {
                            let s0idx = s0_sl + (prow * nb01) / 4 + p0;
                            let didx = d_sl + (prow * nb1) / 4 + p0;
                            dst[didx] = src0[s0idx];
                            p0 += 32;
                        }
                    } else {
                        break;
                    }
                }
            }
        }
    }

    #[test]
    fn concat_non_cont_u32_t0_decode_simulate_and_validate_ir() {
        let meta = make_concat_meta();
        assert!(is_ggml_concat_non_cont_u32_symbol(&meta.name, &meta));

        // 1. Qwen4 Gated DeltaNet shape: [3, 8192, 1] + [512, 8192, 1]^T -> [515, 8192, 1]
        let qwen_ka = pack_concat_ka(
            0x1_0000_0000,
            0x2_0000_0000,
            0x3_0000_0000,
            [3, 8192, 1, 1],
            [4, 12, 98_304, 98_304],
            [512, 8192, 1, 1],
            [32_768, 4, 16_777_216, 16_777_216],
            [515, 8192, 1, 1],
            [4, 2060, 16_875_520, 16_875_520],
        );
        assert!(decode_ggml_concat_non_cont_u32_launch(&meta, &qwen_ka).is_none());
        let dq = decode_ggml_concat_non_cont_u32_t0_launch(&meta, &qwen_ka)
            .expect("Qwen4 transposed concat must decode");
        assert_eq!(dq.grid_dim, [16, 256, 1]);
        assert_eq!(dq.block_dim, [256, 1, 1]);
        assert_eq!(dq.src0_bytes, 3 * 8192 * 4);
        assert_eq!(dq.src1_bytes, 512 * 8192 * 4);
        assert_eq!(dq.dst_bytes, 515 * 8192 * 4);
        assert_eq!(
            u64::from_le_bytes(dq.kernarg[48..56].try_into().unwrap()),
            32_768
        );
        assert_eq!(
            u32::from_le_bytes(dq.kernarg[96..100].try_into().unwrap()),
            3
        );
        assert_eq!(
            u32::from_le_bytes(dq.kernarg[100..104].try_into().unwrap()),
            512
        );
        assert_eq!(
            u32::from_le_bytes(dq.kernarg[104..108].try_into().unwrap()),
            515
        );
        assert_eq!(
            u32::from_le_bytes(dq.kernarg[108..112].try_into().unwrap()),
            8192
        );

        // 2. Rejection guards.
        // Contiguous nb10 == 4 must stay on the contiguous kernel.
        let cont_ka = pack_concat_ka(
            0x10_0000,
            0x20_0000,
            0x30_0000,
            [3, 64, 1, 1],
            [4, 12, 768, 768],
            [32, 64, 1, 1],
            [4, 128, 8192, 8192],
            [35, 64, 1, 1],
            [4, 140, 8960, 8960],
        );
        let d_cont =
            decode_ggml_concat_non_cont_u32_launch(&meta, &cont_ka).expect("contiguous path");
        assert_eq!(d_cont.src0_bytes, 3 * 64 * 4);
        assert_eq!(d_cont.src1_bytes, 32 * 64 * 4);
        assert_eq!(d_cont.dst_bytes, 35 * 64 * 4);
        assert!(decode_ggml_concat_non_cont_u32_t0_launch(&meta, &cont_ka).is_none());

        // Wrapped negative stride, unaligned nb10, zero nb10, wrong nb11/nb00/nb0.
        for bad_nb10 in [0u64, 4, 6, (i64::MAX as u64) + 1, u64::MAX - 3] {
            let bad = pack_concat_ka(
                0x1_0000,
                0x2_0000,
                0x3_0000,
                [3, 8, 1, 1],
                [4, 12, 96, 96],
                [8, 8, 1, 1],
                [bad_nb10, 4, 256, 256],
                [11, 8, 1, 1],
                [4, 44, 352, 352],
            );
            assert!(decode_ggml_concat_non_cont_u32_t0_launch(&meta, &bad).is_none());
        }
        // In-place aliasing (dst overlaps src1 and dst overlaps src0).
        let overlap_s1 = pack_concat_ka(
            0x1_0000_0000,
            0x2_0000_0000,
            0x2_0000_0000 + 1024,
            [3, 8192, 1, 1],
            [4, 12, 98_304, 98_304],
            [512, 8192, 1, 1],
            [32_768, 4, 16_777_216, 16_777_216],
            [515, 8192, 1, 1],
            [4, 2060, 16_875_520, 16_875_520],
        );
        assert!(decode_ggml_concat_non_cont_u32_t0_launch(&meta, &overlap_s1).is_none());
        let overlap_s0 = pack_concat_ka(
            0x1_0000_0000,
            0x2_0000_0000,
            0x1_0000_0000 + 64,
            [3, 8192, 1, 1],
            [4, 12, 98_304, 98_304],
            [512, 8192, 1, 1],
            [32_768, 4, 16_777_216, 16_777_216],
            [515, 8192, 1, 1],
            [4, 2060, 16_875_520, 16_875_520],
        );
        assert!(decode_ggml_concat_non_cont_u32_t0_launch(&meta, &overlap_s0).is_none());

        // grid_z > u16::MAX rejected.
        let big_z = pack_concat_ka(
            0x1_0000_0000,
            0x2_0000_0000,
            0x3_0000_0000,
            [1, 1, 256, 257],
            [4, 4, 4, 1024],
            [1, 1, 256, 257],
            [8, 4, 8, 2048],
            [2, 1, 256, 257],
            [4, 8, 8, 2048],
        );
        assert!(decode_ggml_concat_non_cont_u32_t0_launch(&meta, &big_z).is_none());

        // Pointer + span overflow rejected.
        let ptr_ovf = pack_concat_ka(
            0x1_0000,
            u64::MAX - 16,
            0x3_0000,
            [1, 8, 1, 1],
            [4, 4, 32, 32],
            [8, 8, 1, 1],
            [32, 4, 256, 256],
            [9, 8, 1, 1],
            [4, 36, 288, 288],
        );
        assert!(decode_ggml_concat_non_cont_u32_t0_launch(&meta, &ptr_ovf).is_none());

        // Unaligned dst pointer rejected.
        let unaligned = pack_concat_ka(
            0x1_0000,
            0x2_0000,
            0x3_0002,
            [1, 8, 1, 1],
            [4, 4, 32, 32],
            [8, 8, 1, 1],
            [32, 4, 256, 256],
            [9, 8, 1, 1],
            [4, 36, 288, 288],
        );
        assert!(decode_ggml_concat_non_cont_u32_t0_launch(&meta, &unaligned).is_none());

        // 3. Exact CPU simulation across tail, 3D, 4D, large-prefix, and zero-prefix shapes.
        let cases: &[(usize, usize, usize, usize, usize)] = &[
            (5, 45, 37, 2, 1),  // non-multiple-of-32 tails, 3D
            (3, 33, 17, 2, 3),  // 4D slices + single-col tail tile
            (35, 32, 33, 1, 1), // prefix > 32 (loop wrap) + single-row tail
            (0, 45, 37, 2, 1),  // empty prefix
            (3, 64, 64, 1, 1),  // exact multiple-of-32 tiles
        ];
        for &(ne00, ne10, ne1, ne2, ne3) in cases {
            let ne0 = ne00 + ne10;
            let nb01 = ne00 * 4;
            let nb02 = ne1 * nb01;
            let nb03 = ne2 * nb02;
            let nb10 = ne1 * 4 + 8; // non-tight column stride (> ne1*4) to exercise stride math
            let nb12 = ne10 * nb10;
            let nb13 = ne2 * nb12;
            let nb1 = ne0 * 4;
            let nb2 = ne1 * nb1;
            let nb3 = ne2 * nb2;

            let ka = pack_concat_ka(
                0x1_0000_0000,
                0x2_0000_0000,
                0x3_0000_0000,
                [ne00 as i64, ne1 as i64, ne2 as i64, ne3 as i64],
                [4, nb01 as u64, nb02 as u64, nb03 as u64],
                [ne10 as i64, ne1 as i64, ne2 as i64, ne3 as i64],
                [nb10 as u64, 4, nb12 as u64, nb13 as u64],
                [ne0 as i64, ne1 as i64, ne2 as i64, ne3 as i64],
                [4, nb1 as u64, nb2 as u64, nb3 as u64],
            );
            let dec = decode_ggml_concat_non_cont_u32_t0_launch(&meta, &ka)
                .expect("case must decode");
            assert_eq!(dec.grid_dim[0], (ne10 as u32).div_ceil(32));
            assert_eq!(dec.grid_dim[1], (ne1 as u32).div_ceil(32));
            assert_eq!(dec.grid_dim[2], (ne2 * ne3) as u32);
            let expected_s1_bytes = if ne10 == 0 {
                0
            } else {
                ((ne3 - 1) * nb13 + (ne2 - 1) * nb12 + (ne1 - 1) * 4 + (ne10 - 1) * nb10 + 4) as u64
            };
            assert_eq!(dec.src1_bytes, expected_s1_bytes);

            let src0_len = (ne00 * ne1 * ne2 * ne3).max(1);
            let src0: Vec<u32> = (0..src0_len)
                .map(|i| 0xA000_0000u32 ^ (i as u32).wrapping_mul(2654435761))
                .collect();
            let src1_len = (nb13 * ne3) / 4;
            let src1: Vec<u32> = (0..src1_len)
                .map(|i| 0x5000_0000u32 ^ (i as u32).wrapping_mul(2246822519))
                .collect();
            let dst_len = (nb3 * ne3) / 4;
            let mut dst = vec![0xCAFE_BABEu32; dst_len];
            let mut ref_dst = vec![0xCAFE_BABEu32; dst_len];

            for i3 in 0..ne3 {
                for i2 in 0..ne2 {
                    for i1 in 0..ne1 {
                        for i0 in 0..ne00 {
                            let s = (i3 * nb03 + i2 * nb02 + i1 * nb01) / 4 + i0;
                            let d = (i3 * nb3 + i2 * nb2 + i1 * nb1) / 4 + i0;
                            ref_dst[d] = src0[s];
                        }
                        for i0 in 0..ne10 {
                            let s = (i3 * nb13 + i2 * nb12 + i0 * nb10) / 4 + i1;
                            let d = (i3 * nb3 + i2 * nb2 + i1 * nb1) / 4 + ne00 + i0;
                            ref_dst[d] = src1[s];
                        }
                    }
                }
            }

            for wg_z in 0..dec.grid_dim[2] as usize {
                for wg_y in 0..dec.grid_dim[1] as usize {
                    for wg_x in 0..dec.grid_dim[0] as usize {
                        simulate_concat_t0_cta(
                            &src0, &src1, &mut dst, nb01, nb02, nb03, nb10, nb12, nb13, nb1, nb2,
                            nb3, ne00, ne10, ne1, ne2, wg_x, wg_y, wg_z,
                        );
                    }
                }
            }
            assert_eq!(dst, ref_dst, "mismatch for case ({ne00},{ne10},{ne1},{ne2},{ne3})");
        }

        // 4. LLVM IR structural check across CDNA3/CDNA4/RDNA3/RDNA4.
        for target in [
            IsaTarget::Gfx942,
            IsaTarget::Gfx950,
            IsaTarget::Gfx1100,
            IsaTarget::Gfx1200,
        ] {
            let ir = crate::q4_gemv::emit_q4_gemv_module_llvm_ir(target);
            let metas = crate::q4_gemv::q4_gemv_module_kernel_metadata_list(target);
            let t0_meta = metas
                .iter()
                .find(|m| m.name == GGML_CONCAT_NON_CONT_U32_T0_KERNEL_NAME)
                .expect("missing t0 metadata");
            assert_eq!(t0_meta.group_segment_fixed_size, 4224);
            assert_eq!(t0_meta.kernarg_segment_size, 120);
            assert_eq!(t0_meta.max_flat_workgroup_size, 256);

            let lds_decl = format!(
                "@{GGML_CONCAT_NON_CONT_U32_T0_KERNEL_NAME}.lds = internal unnamed_addr addrspace(3) global [1056 x i32] poison, align 4"
            );
            assert!(ir.contains(&lds_decl), "missing LDS global for {target}");
            let header = format!(
                "define amdgpu_kernel void @{GGML_CONCAT_NON_CONT_U32_T0_KERNEL_NAME}("
            );
            let start = ir.find(&header).expect("missing t0 kernel definition");
            let body = &ir[start..];
            let end = body.find("\n}\n").expect("missing t0 closing brace");
            let fn_ir = &body[..end];
            assert!(!fn_ir.contains("noalias"), "unexpected noalias in {target}");
            assert_eq!(
                fn_ir.matches("@llvm.amdgcn.s.barrier()").count(),
                1,
                "expected exactly one barrier in t0 kernel for {target}"
            );
            assert!(fn_ir.contains("mul i32 %lc_0, 33"));
            assert!(fn_ir.contains("mul i32 %tx, 33"));

            // Verify unique SSA definitions, defined block labels, and block terminators.
            let mut defined_ssa = std::collections::HashSet::new();
            let mut labels = std::collections::HashSet::new();
            let mut branch_targets = Vec::new();
            let mut cur_label: Option<&str> = None;
            let mut cur_has_term = false;
            for line in fn_ir.lines().skip(1) {
                let t = line.trim();
                if t.is_empty() {
                    continue;
                }
                if let Some(lbl) = t.strip_suffix(':') {
                    if let Some(prev) = cur_label {
                        assert!(cur_has_term, "block {prev} missing terminator on {target}");
                    }
                    assert!(labels.insert(lbl), "duplicate label {lbl} on {target}");
                    cur_label = Some(lbl);
                    cur_has_term = false;
                    continue;
                }
                if let Some((lhs, _)) = t.split_once(" = ") {
                    if lhs.starts_with('%') {
                        assert!(
                            defined_ssa.insert(lhs),
                            "duplicate SSA def {lhs} on {target}"
                        );
                    }
                }
                if t.starts_with("br ") || t.starts_with("ret ") {
                    cur_has_term = true;
                    for tok in t.split([' ', ',', ']', '[']) {
                        if let Some(lbl) = tok.strip_prefix('%') {
                            if t.contains(&format!("label %{lbl}")) {
                                branch_targets.push(lbl);
                            }
                        }
                    }
                }
            }
            if let Some(prev) = cur_label {
                assert!(cur_has_term, "final block {prev} missing terminator on {target}");
            }
            for tgt in branch_targets {
                assert!(labels.contains(tgt), "undefined branch target %{tgt} on {target}");
            }
        }
    }

    fn make_quantize_mmq_meta(name: &str, args11: bool) -> KernelMetadata {
        let mut args = vec![
            ptr_arg("x", 0),
            ptr_arg("ids", 8),
            ptr_arg("vy", 16),
            val64_arg("ne00", 24),
            val64_arg("s01", 32),
            val64_arg("s02", 40),
            val64_arg("s03", 48),
            val64_arg("ne0", 56),
            val32_arg("ne1", 64),
            val32_arg("ne2", 68),
        ];
        if args11 {
            args.push(val32_arg("ne3", 72));
        }
        KernelMetadata {
            symbol: format!("{name}.kd"),
            name: name.to_owned(),
            kernarg_segment_size: if args11 { 76 } else { 72 },
            group_segment_fixed_size: 0,
            private_segment_fixed_size: 0,
            wavefront_size: 64,
            max_flat_workgroup_size: 128,
            args,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn pack_ptx_qmmq_ka(
        x_ptr: u64,
        ids_ptr: u64,
        vy_ptr: u64,
        ne00: i64,
        s01: i64,
        s02: i64,
        s03: i64,
        ne0: i64,
        ne1: i32,
        ne2: i32,
        ne3: Option<i32>,
    ) -> Vec<u8> {
        let mut ka = Vec::with_capacity(76);
        ka.extend_from_slice(&x_ptr.to_le_bytes());
        ka.extend_from_slice(&ids_ptr.to_le_bytes());
        ka.extend_from_slice(&vy_ptr.to_le_bytes());
        ka.extend_from_slice(&ne00.to_le_bytes());
        ka.extend_from_slice(&s01.to_le_bytes());
        ka.extend_from_slice(&s02.to_le_bytes());
        ka.extend_from_slice(&s03.to_le_bytes());
        ka.extend_from_slice(&ne0.to_le_bytes());
        ka.extend_from_slice(&ne1.to_le_bytes());
        ka.extend_from_slice(&ne2.to_le_bytes());
        if let Some(n3) = ne3 {
            ka.extend_from_slice(&n3.to_le_bytes());
        }
        ka
    }

    /// Bit-exact CPU simulation of `amda_ggml_quantize_mmq_q8_1_d4` lane/swizzle/pack logic.
    #[allow(clippy::too_many_arguments)]
    fn sim_quantize_mmq_q8_1_d4(
        x: &[f32],
        ids: Option<&[i32]>,
        ne00: i64,
        s01: i64,
        s02: i64,
        s03: i64,
        ne0: i64,
        ne1: u32,
        ne2: u32,
        ne3: u32,
    ) -> Vec<u8> {
        let grid_x = ne1;
        let grid_y = (ne0 as u64).div_ceil(512) as u32;
        let grid_z = ne2 * ne3;
        let n_blk_row = (ne0 as usize) / 128;
        let mut vy = vec![0u8; (grid_z as usize) * n_blk_row * (ne1 as usize) * 144];
        for wg_z in 0..grid_z {
            let i2 = (wg_z % ne2) as i64;
            let i3 = (wg_z / ne2) as i64;
            for wg_x in 0..grid_x {
                let i1 = wg_x as i64;
                for wg_y in 0..grid_y {
                    let mut vals = [[0.0f32; 4]; 128];
                    let mut amax_lane = [0.0f32; 128];
                    let mut active = [false; 128];
                    for tid in 0..128usize {
                        let i0 = ((i64::from(wg_y) << 7) + tid as i64) << 2;
                        if i0 >= ne0 {
                            continue;
                        }
                        active[tid] = true;
                        let i01 = if let Some(ids_buf) = ids {
                            let id = ids_buf[i1 as usize];
                            if id < 0 {
                                continue;
                            }
                            i64::from(id)
                        } else {
                            i1
                        };
                        let x_off = i01 * s01 + i2 * s02 + i3 * s03 + i0;
                        for c in 0..4usize {
                            if i0 + (c as i64) >= 0 && i0 + (c as i64) < ne00 {
                                vals[tid][c] = x[(x_off + c as i64) as usize];
                            }
                        }
                        let m01 = vals[tid][0].abs().max(vals[tid][1].abs());
                        let m23 = vals[tid][2].abs().max(vals[tid][3].abs());
                        amax_lane[tid] = m01.max(m23);
                    }
                    for step in [4usize, 2, 1] {
                        let prev = amax_lane;
                        for tid in 0..128usize {
                            amax_lane[tid] = prev[tid].max(prev[tid ^ step]);
                        }
                    }
                    for tid in 0..128usize {
                        if !active[tid] {
                            continue;
                        }
                        let i0 = ((i64::from(wg_y) << 7) + tid as i64) << 2;
                        let amax = amax_lane[tid];
                        let inv127 = 1.0f32 / 127.0f32;
                        let qd = amax * inv127;
                        let qinv = if amax != 0.0f32 && !amax.is_nan() {
                            127.0f32 * (1.0f32 / amax)
                        } else {
                            0.0f32
                        };
                        let mut q = [0i32; 4];
                        for c in 0..4usize {
                            q[c] = (vals[tid][c] * qinv).round().clamp(-127.0f32, 127.0f32) as i32;
                        }
                        let qpak = (q[0] & 255)
                            | ((q[1] & 255) << 8)
                            | ((q[2] & 255) << 16)
                            | (q[3] << 24);
                        let ib0 = (i0 as usize) >> 7;
                        let blk_idx = ((wg_z as usize) * n_blk_row + ib0) * (ne1 as usize) + wg_x as usize;
                        let blk_byte = blk_idx * 144;
                        let lane32 = tid & 31;
                        let q_byte = blk_byte + (lane32 + 4) * 4;
                        vy[q_byte..q_byte + 4].copy_from_slice(&(qpak as u32).to_le_bytes());
                        if (tid & 7) == 0 {
                            let s_idx = lane32 >> 3;
                            let d_byte = blk_byte + s_idx * 4;
                            vy[d_byte..d_byte + 4].copy_from_slice(&qd.to_le_bytes());
                        }
                    }
                }
            }
        }
        vy
    }

    #[allow(clippy::too_many_arguments)]
    fn ref_quantize_mmq_q8_1_d4(
        x: &[f32],
        ids: Option<&[i32]>,
        ne00: i64,
        s01: i64,
        s02: i64,
        s03: i64,
        ne0: i64,
        ne1: u32,
        ne2: u32,
        ne3: u32,
    ) -> Vec<u8> {
        let n_blk_row = (ne0 as usize) / 128;
        let mut vy = vec![0u8; (ne2 as usize) * (ne3 as usize) * n_blk_row * (ne1 as usize) * 144];
        for i3 in 0..ne3 as usize {
            for i2 in 0..ne2 as usize {
                let z = i3 * (ne2 as usize) + i2;
                for i1 in 0..ne1 as usize {
                    let row = if let Some(ids_buf) = ids {
                        let id = ids_buf[i1];
                        if id < 0 {
                            None
                        } else {
                            Some(id as usize)
                        }
                    } else {
                        Some(i1)
                    };
                    for ib0 in 0..n_blk_row {
                        let blk_byte = ((z * n_blk_row + ib0) * (ne1 as usize) + i1) * 144;
                        for s in 0..4usize {
                            let mut vals = [0.0f32; 32];
                            let mut amax = 0.0f32;
                            if let Some(r) = row {
                                for (k, dst) in vals.iter_mut().enumerate() {
                                    let col = ib0 * 128 + s * 32 + k;
                                    if (col as i64) < ne00 {
                                        let v = x[r * (s01 as usize)
                                            + i2 * (s02 as usize)
                                            + i3 * (s03 as usize)
                                            + col];
                                        *dst = v;
                                        amax = amax.max(v.abs());
                                    }
                                }
                            }
                            let d = amax / 127.0f32;
                            let inv = if amax > 0.0f32 { 127.0f32 / amax } else { 0.0f32 };
                            vy[blk_byte + s * 4..blk_byte + s * 4 + 4]
                                .copy_from_slice(&d.to_le_bytes());
                            for k in 0..32usize {
                                let q = (vals[k] * inv).round().clamp(-127.0f32, 127.0f32) as i8;
                                vy[blk_byte + 16 + s * 32 + k] = q as u8;
                            }
                        }
                    }
                }
            }
        }
        vy
    }

    /// Bit-exact CPU simulation of `amda_ggml_quantize_mmq_q8_1_d4_fanout` (`scatter=true`).
    #[allow(clippy::too_many_arguments)]
    fn sim_quantize_mmq_q8_1_d4_fanout(
        x: &[f32],
        ids: &[i32],
        ne00: i64,
        s02: i64,
        ne0: i64,
        n_tokens: u32,
        ne1: u32,
        n_expert_used: u32,
    ) -> Vec<u8> {
        let grid_y = (ne0 as u64).div_ceil(512) as u32;
        let n_blk_row = (ne0 as usize) / 128;
        let inv127 = 1.0f32 / 127.0f32;
        let mut vy = vec![0u8; n_blk_row * (ne1 as usize) * 144];
        for wg_x in 0..n_tokens {
            let tok = wg_x as i64;
            for wg_y in 0..grid_y {
                let mut vals = [[0.0f32; 4]; 128];
                let mut amax_lane = [0.0f32; 128];
                let mut active = [false; 128];
                for tid in 0..128usize {
                    let i0 = ((i64::from(wg_y) << 7) + tid as i64) << 2;
                    if i0 >= ne0 || n_expert_used == 0 {
                        continue;
                    }
                    active[tid] = true;
                    let x_off = tok * s02 + i0;
                    for c in 0..4usize {
                        if i0 + (c as i64) < ne00 {
                            vals[tid][c] = x[(x_off + c as i64) as usize];
                        }
                    }
                    let m01 = vals[tid][0].abs().max(vals[tid][1].abs());
                    let m23 = vals[tid][2].abs().max(vals[tid][3].abs());
                    amax_lane[tid] = m01.max(m23);
                }
                for step in [4usize, 2, 1] {
                    let prev = amax_lane;
                    for tid in 0..128usize {
                        amax_lane[tid] = prev[tid].max(prev[tid ^ step]);
                    }
                }
                let ids_base = (wg_x as usize) * (n_expert_used as usize);
                for tid in 0..128usize {
                    if !active[tid] {
                        continue;
                    }
                    let i0 = ((i64::from(wg_y) << 7) + tid as i64) << 2;
                    let amax = amax_lane[tid];
                    let qd = amax * inv127;
                    let qinv = if amax != 0.0f32 && !amax.is_nan() {
                        127.0f32 * (1.0f32 / amax)
                    } else {
                        0.0f32
                    };
                    let mut q = [0i32; 4];
                    for c in 0..4usize {
                        q[c] = (vals[tid][c] * qinv).round().clamp(-127.0f32, 127.0f32) as i32;
                    }
                    let qpak = (q[0] & 255)
                        | ((q[1] & 255) << 8)
                        | ((q[2] & 255) << 16)
                        | (q[3] << 24);
                    let ib0 = (i0 as usize) >> 7;
                    let lane32 = tid & 31;
                    for slot in 0..n_expert_used as usize {
                        let id_raw = ids[ids_base + slot];
                        if (id_raw as u32) >= ne1 {
                            continue;
                        }
                        let blk_idx = ib0 * (ne1 as usize) + (id_raw as usize);
                        let blk_byte = blk_idx * 144;
                        let q_byte = blk_byte + (lane32 + 4) * 4;
                        vy[q_byte..q_byte + 4].copy_from_slice(&(qpak as u32).to_le_bytes());
                        if (tid & 7) == 0 {
                            let s_idx = lane32 >> 3;
                            let d_byte = blk_byte + s_idx * 4;
                            vy[d_byte..d_byte + 4].copy_from_slice(&qd.to_le_bytes());
                        }
                    }
                }
            }
        }
        vy
    }

    /// Reference implementation of upstream `quantize_mmq_q8_1<float, D4, scatter=true>` (`ade310008`).
    #[allow(clippy::too_many_arguments)]
    fn ref_quantize_mmq_q8_1_d4_fanout(
        x: &[f32],
        ids: &[i32],
        ne00: i64,
        s02: i64,
        ne0: i64,
        n_tokens: u32,
        ne1: u32,
        n_expert_used: u32,
    ) -> Vec<u8> {
        let n_blk_row = (ne0 as usize) / 128;
        let mut vy = vec![0u8; n_blk_row * (ne1 as usize) * 144];
        for tok in 0..n_tokens as usize {
            let base = tok * (s02 as usize);
            for ib0 in 0..n_blk_row {
                for s in 0..4usize {
                    let mut vals = [0.0f32; 32];
                    let mut amax = 0.0f32;
                    for (k, dst) in vals.iter_mut().enumerate() {
                        let col = ib0 * 128 + s * 32 + k;
                        if (col as i64) < ne00 {
                            let v = x[base + col];
                            *dst = v;
                            amax = amax.max(v.abs());
                        }
                    }
                    let d = amax / 127.0f32;
                    let inv = if amax > 0.0f32 { 127.0f32 / amax } else { 0.0f32 };
                    let qs: [u8; 32] = core::array::from_fn(|k| {
                        (vals[k] * inv).round().clamp(-127.0f32, 127.0f32) as i8 as u8
                    });
                    for slot in 0..n_expert_used as usize {
                        let id = ids[tok * (n_expert_used as usize) + slot];
                        if id < 0 || id as u32 >= ne1 {
                            continue;
                        }
                        let blk_byte = (ib0 * (ne1 as usize) + id as usize) * 144;
                        vy[blk_byte + s * 4..blk_byte + s * 4 + 4]
                            .copy_from_slice(&d.to_le_bytes());
                        vy[blk_byte + 16 + s * 32..blk_byte + 16 + s * 32 + 32]
                            .copy_from_slice(&qs);
                    }
                }
            }
        }
        vy
    }

    #[test]
    fn quantize_mmq_q8_1_d4_parse_decode_and_reject() {
        let sym_b0 = "_Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout0ELb0EEvPKT_PKiPvllllliii";
        let sym_b1 = "_Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout0ELb1EEvPKT_PKiPvllllliii";
        let sym_legacy = "_Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout0ELb0EEvPKT_PKiPvlllllji";
        let sym_ds4 = "_Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout1ELb0EEvPKT_PKiPvllllliii";
        let sym_d2s6 = "_Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout2ELb0EEvPKT_PKiPvllllliii";
        let sym_half = "_Z17quantize_mmq_q8_1I6__halfL18mmq_q8_1_ds_layout0ELb0EEvPKT_PKiPvllllliii";

        let meta11_b0 = make_quantize_mmq_meta(sym_b0, true);
        let meta11_b1 = make_quantize_mmq_meta(sym_b1, true);
        let meta10 = make_quantize_mmq_meta(sym_legacy, false);
        assert_eq!(
            parse_ggml_quantize_mmq_symbol(sym_b0, &meta11_b0),
            Some(ParsedGgmlQuantizeMmqSymbol {
                ds_layout: 0,
                scatter: false,
            })
        );
        assert_eq!(
            parse_ggml_quantize_mmq_symbol(sym_b1, &meta11_b1),
            Some(ParsedGgmlQuantizeMmqSymbol {
                ds_layout: 0,
                scatter: true,
            })
        );
        assert_eq!(
            parse_ggml_quantize_mmq_symbol(sym_legacy, &meta10),
            Some(ParsedGgmlQuantizeMmqSymbol {
                ds_layout: 0,
                scatter: false,
            })
        );
        assert_eq!(
            parse_ggml_quantize_mmq_symbol(sym_ds4, &make_quantize_mmq_meta(sym_ds4, true)),
            None
        );
        assert_eq!(
            parse_ggml_quantize_mmq_symbol(sym_d2s6, &make_quantize_mmq_meta(sym_d2s6, true)),
            None
        );
        assert_eq!(
            parse_ggml_quantize_mmq_symbol(sym_half, &make_quantize_mmq_meta(sym_half, true)),
            None
        );
        // Wrong arg count
        let mut bad_meta = make_quantize_mmq_meta(sym_b0, true);
        bad_meta.args.pop();
        bad_meta.args.pop();
        assert_eq!(parse_ggml_quantize_mmq_symbol(sym_b0, &bad_meta), None);

        // Verify all 4 live llama-b13146 Qwen4-35B-A3B Q8_0 pp512 shapes (arg[10] == 0, ids == NULL).
        let parsed = ParsedGgmlQuantizeMmqSymbol {
            ds_layout: 0,
            scatter: false,
        };
        for (ne1, gy, ne0) in [
            (512i32, 4u32, 2048i64),
            (512, 1, 512),
            (512, 16, 8192),
            (512, 8, 4096),
        ] {
            let ka = pack_ptx_qmmq_ka(
                0x1000,
                0,
                0x8000,
                ne0,
                ne0,
                ne0 * i64::from(ne1),
                ne0 * i64::from(ne1),
                ne0,
                ne1,
                1,
                Some(0),
            );
            let dec = decode_ggml_quantize_mmq_launch(
                parsed,
                &meta11_b0,
                [ne1 as u32, gy, 1],
                [128, 1, 1],
                &ka,
            )
            .expect("live b13146 pp512 shape must decode");
            assert_eq!(dec.grid_dim, [ne1 as u32, gy, 1]);
            assert_eq!(dec.block_dim, [128, 1, 1]);
            assert_eq!(dec.n_expert_used, 0);
            assert_eq!(u64::from_le_bytes(dec.kernarg[0..8].try_into().unwrap()), 0x1000);
            assert_eq!(u64::from_le_bytes(dec.kernarg[8..16].try_into().unwrap()), 0);
            assert_eq!(u64::from_le_bytes(dec.kernarg[16..24].try_into().unwrap()), 0x8000);
            assert_eq!(i64::from_le_bytes(dec.kernarg[24..32].try_into().unwrap()), ne0);
            assert_eq!(i64::from_le_bytes(dec.kernarg[56..64].try_into().unwrap()), ne0);
            assert_eq!(u32::from_le_bytes(dec.kernarg[64..68].try_into().unwrap()), ne1 as u32);
            assert_eq!(u32::from_le_bytes(dec.kernarg[68..72].try_into().unwrap()), 1);
            assert_eq!(u32::from_le_bytes(dec.kernarg[72..76].try_into().unwrap()), 1);
            assert_eq!(u32::from_le_bytes(dec.kernarg[76..80].try_into().unwrap()), 0);
        }

        // Live shape 1: ELb1E (`scatter=true`, `ids != NULL`, `arg[10]=8`)
        // grid=[512, 4, 1], block=[128, 1, 1], ne00=2048, s01=0, s02=2048, s03=0, ne0=2048, ne1=4096, ne2=1, arg10=8
        let parsed_b1 = ParsedGgmlQuantizeMmqSymbol {
            ds_layout: 0,
            scatter: true,
        };
        let ka_live_b1 = pack_ptx_qmmq_ka(
            0x1000,
            0x2000,
            0x8000,
            2048,
            0,
            2048,
            0,
            2048,
            4096,
            1,
            Some(8),
        );
        let dec_b1 = decode_ggml_quantize_mmq_launch(
            parsed_b1,
            &meta11_b1,
            [512, 4, 1],
            [128, 1, 1],
            &ka_live_b1,
        )
        .expect("live b13146 ELb1E fanout shape must decode");
        assert_eq!(dec_b1.grid_dim, [512, 4, 1]);
        assert_eq!(dec_b1.block_dim, [128, 1, 1]);
        assert_eq!(dec_b1.s01, 0);
        assert_eq!(dec_b1.s02, 2048);
        assert_eq!(dec_b1.ne1, 4096);
        assert_eq!(dec_b1.n_expert_used, 8);
        assert_eq!(u32::from_le_bytes(dec_b1.kernarg[76..80].try_into().unwrap()), 8);

        // Live shape 2: ELb0E (`scatter=false`, `ids != NULL`, `arg[10]=0`)
        // grid=[4096, 1, 1], block=[128, 1, 1], ne00=512, s01=512, s02=4096, s03=2097152, ne0=512, ne1=4096, ne2=1, arg10=0
        let ka_live_b0_ids = pack_ptx_qmmq_ka(
            0x1000,
            0x2000,
            0x8000,
            512,
            512,
            4096,
            2_097_152,
            512,
            4096,
            1,
            Some(0),
        );
        let dec_b0_ids = decode_ggml_quantize_mmq_launch(
            parsed,
            &meta11_b0,
            [4096, 1, 1],
            [128, 1, 1],
            &ka_live_b0_ids,
        )
        .expect("live b13146 ELb0E ids!=NULL shape must decode");
        assert_eq!(dec_b0_ids.grid_dim, [4096, 1, 1]);
        assert_eq!(dec_b0_ids.ids_ptr, 0x2000);
        assert_eq!(dec_b0_ids.s01, 512);
        assert_eq!(dec_b0_ids.s02, 4096);
        assert_eq!(dec_b0_ids.s03, 2_097_152);
        assert_eq!(dec_b0_ids.n_expert_used, 0);
        assert_eq!(u32::from_le_bytes(dec_b0_ids.kernarg[76..80].try_into().unwrap()), 0);

        // Legacy 10-arg defaults ne3 = 1 and accepts multi-batch when ids == NULL
        let ka10 = pack_ptx_qmmq_ka(0x1000, 0, 0x8000, 256, 256, 256 * 8, 0, 256, 8, 3, None);
        let dec10 =
            decode_ggml_quantize_mmq_launch(parsed, &meta10, [8, 1, 3], [128, 1, 1], &ka10)
                .expect("10-arg legacy multi-batch");
        assert_eq!(dec10.ne2, 3);
        assert_eq!(dec10.ne3, 1);

        // Reject invalid ELb0E/ELb1E combinations
        // - ELb0E rejects non-zero arg[10]
        let ka_fanout_b0 =
            pack_ptx_qmmq_ka(0x1000, 0x2000, 0x8000, 512, 512, 2048, 0, 512, 4, 1, Some(8));
        assert!(decode_ggml_quantize_mmq_launch(
            parsed,
            &meta11_b0,
            [4, 1, 1],
            [128, 1, 1],
            &ka_fanout_b0
        )
        .is_none());
        // - ELb1E rejects arg[10] == 0, ids == NULL, ne2 > 1, grid.z > 1, bad grid.y, legacy 10-arg
        let ka_b1_arg0 = pack_ptx_qmmq_ka(0x1000, 0x2000, 0x8000, 512, 0, 512, 0, 512, 32, 1, Some(0));
        assert!(decode_ggml_quantize_mmq_launch(
            parsed_b1,
            &meta11_b1,
            [4, 1, 1],
            [128, 1, 1],
            &ka_b1_arg0
        )
        .is_none());
        let ka_b1_null_ids = pack_ptx_qmmq_ka(0x1000, 0, 0x8000, 512, 0, 512, 0, 512, 32, 1, Some(8));
        assert!(decode_ggml_quantize_mmq_launch(
            parsed_b1,
            &meta11_b1,
            [4, 1, 1],
            [128, 1, 1],
            &ka_b1_null_ids
        )
        .is_none());
        let ka_b1_ne2 = pack_ptx_qmmq_ka(0x1000, 0x2000, 0x8000, 512, 0, 512, 0, 512, 32, 2, Some(8));
        assert!(decode_ggml_quantize_mmq_launch(
            parsed_b1,
            &meta11_b1,
            [4, 1, 1],
            [128, 1, 1],
            &ka_b1_ne2
        )
        .is_none());
        assert!(decode_ggml_quantize_mmq_launch(
            parsed_b1,
            &meta11_b1,
            [4, 1, 2],
            [128, 1, 1],
            &ka_live_b1
        )
        .is_none());
        assert!(decode_ggml_quantize_mmq_launch(
            parsed_b1,
            &meta11_b1,
            [512, 3, 1],
            [128, 1, 1],
            &ka_live_b1
        )
        .is_none());
        let ka_b1_10 = pack_ptx_qmmq_ka(0x1000, 0x2000, 0x8000, 512, 0, 512, 0, 512, 32, 1, None);
        assert!(decode_ggml_quantize_mmq_launch(
            parsed_b1,
            &meta10,
            [4, 1, 1],
            [128, 1, 1],
            &ka_b1_10
        )
        .is_none());

        // ELb0E non-null ids: accepted when ne2==1 (both 10-arg and 11-arg), rejected when ne2>1
        let ka_ids_ok = pack_ptx_qmmq_ka(0x1000, 0x2000, 0x8000, 512, 512, 0, 0, 512, 4, 1, None);
        assert!(decode_ggml_quantize_mmq_launch(
            parsed,
            &meta10,
            [4, 1, 1],
            [128, 1, 1],
            &ka_ids_ok
        )
        .is_some());
        let ka_ids_bad_batch =
            pack_ptx_qmmq_ka(0x1000, 0x2000, 0x8000, 512, 512, 2048, 0, 512, 4, 2, None);
        assert!(decode_ggml_quantize_mmq_launch(
            parsed,
            &meta10,
            [4, 1, 2],
            [128, 1, 1],
            &ka_ids_bad_batch
        )
        .is_none());
        let ka_ids11_bad_batch =
            pack_ptx_qmmq_ka(0x1000, 0x2000, 0x8000, 512, 512, 2048, 0, 512, 4, 2, Some(0));
        assert!(decode_ggml_quantize_mmq_launch(
            parsed,
            &meta11_b0,
            [4, 1, 2],
            [128, 1, 1],
            &ka_ids11_bad_batch
        )
        .is_none());

        // Reject bad alignment/aliasing/grid/block
        let ka_unaligned_ne0 =
            pack_ptx_qmmq_ka(0x1000, 0, 0x8000, 130, 130, 0, 0, 160, 4, 1, Some(0));
        assert!(decode_ggml_quantize_mmq_launch(
            parsed,
            &meta11_b0,
            [4, 1, 1],
            [128, 1, 1],
            &ka_unaligned_ne0
        )
        .is_none());
        let ka_alias = pack_ptx_qmmq_ka(0x8000, 0, 0x8000, 512, 512, 0, 0, 512, 4, 1, Some(0));
        assert!(decode_ggml_quantize_mmq_launch(
            parsed,
            &meta11_b0,
            [4, 1, 1],
            [128, 1, 1],
            &ka_alias
        )
        .is_none());
        let ka_ids_alias =
            pack_ptx_qmmq_ka(0x1000, 0x8000, 0x8000, 512, 512, 0, 0, 512, 4, 1, None);
        assert!(decode_ggml_quantize_mmq_launch(
            parsed,
            &meta10,
            [4, 1, 1],
            [128, 1, 1],
            &ka_ids_alias
        )
        .is_none());
        assert!(decode_ggml_quantize_mmq_launch(
            parsed,
            &meta10,
            [4, 1, 1],
            [256, 1, 1],
            &ka_ids_ok
        )
        .is_none());
        assert!(decode_ggml_quantize_mmq_launch(
            parsed,
            &meta10,
            [4, 2, 1],
            [128, 1, 1],
            &ka_ids_ok
        )
        .is_none());
    }

    #[test]
    fn quantize_mmq_q8_1_d4_matches_ggml_reference_with_tails_and_ids() {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_f32 = || -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((seed >> 40) as u32) as f32 / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * 6.0
        };

        // Case 1: ids == NULL, ne00 == ne0 == 512, multi-batch (ne2=2, ne3=2)
        let (ne00, ne0, ne1, ne2, ne3) = (512i64, 512i64, 5u32, 2u32, 2u32);
        let s01 = ne00;
        let s02 = s01 * i64::from(ne1);
        let s03 = s02 * i64::from(ne2);
        let mut x: Vec<f32> = (0..(s03 * i64::from(ne3)) as usize)
            .map(|_| next_f32())
            .collect();
        // Force an all-zero sub-block to check amax == 0 handling.
        for v in &mut x[32..64] {
            *v = 0.0;
        }
        let assert_d4_rcp_close = |sim: &[u8], rf: &[u8], label: &str| -> u64 {
            assert_eq!(sim.len(), rf.len(), "{label}: length mismatch");
            let mut max_ulp = 0u64;
            let n_blks = sim.len() / 144;
            for ib in 0..n_blks {
                let base = ib * 144;
                assert_eq!(
                    &sim[base + 16..base + 144],
                    &rf[base + 16..base + 144],
                    "{label}: qs mismatch at blk={ib}"
                );
                for s in 0..4usize {
                    let ds = f32::from_le_bytes(sim[base + s * 4..base + s * 4 + 4].try_into().unwrap());
                    let dr = f32::from_le_bytes(rf[base + s * 4..base + s * 4 + 4].try_into().unwrap());
                    let ulp_diff = (ds.to_bits() as i64 - dr.to_bits() as i64).unsigned_abs();
                    max_ulp = max_ulp.max(ulp_diff);
                    assert!(
                        ulp_diff <= 1,
                        "{label}: d4 diff {ulp_diff} ULP at blk={ib} sub={s}: {ds} vs {dr}"
                    );
                }
            }
            max_ulp
        };
        let sim = sim_quantize_mmq_q8_1_d4(&x, None, ne00, s01, s02, s03, ne0, ne1, ne2, ne3);
        let r = ref_quantize_mmq_q8_1_d4(&x, None, ne00, s01, s02, s03, ne0, ne1, ne2, ne3);
        let mut worst_ulp = assert_d4_rcp_close(&sim, &r, "ids==NULL full-block D4");

        // Case 2: ids == NULL, tail padding (ne00 = 131, ne0 = 256, non-contiguous s01 = 140)
        let (t_ne00, t_s01, t_ne0, t_ne1) = (131i64, 140i64, 256i64, 4u32);
        let xt: Vec<f32> = (0..(t_s01 as usize * t_ne1 as usize))
            .map(|_| next_f32())
            .collect();
        let sim_t = sim_quantize_mmq_q8_1_d4(&xt, None, t_ne00, t_s01, 0, 0, t_ne0, t_ne1, 1, 1);
        let ref_t = ref_quantize_mmq_q8_1_d4(&xt, None, t_ne00, t_s01, 0, 0, t_ne0, t_ne1, 1, 1);
        worst_ulp = worst_ulp.max(assert_d4_rcp_close(&sim_t, &ref_t, "tail-padded D4"));

        // Also test tail lengths 1, 2, 3 mod 4 explicitly.
        for tail_ne00 in [129i64, 130, 131, 132, 640] {
            let tail_ne0 = ((tail_ne00 + 127) / 128) * 128;
            let xk: Vec<f32> = (0..(tail_ne00 as usize * 3)).map(|_| next_f32()).collect();
            let s = sim_quantize_mmq_q8_1_d4(&xk, None, tail_ne00, tail_ne00, 0, 0, tail_ne0, 3, 1, 1);
            let rf = ref_quantize_mmq_q8_1_d4(&xk, None, tail_ne00, tail_ne00, 0, 0, tail_ne0, 3, 1, 1);
            worst_ulp = worst_ulp.max(assert_d4_rcp_close(&s, &rf, &format!("ne00={tail_ne00}")));
        }

        // Case 3: ids != NULL with permuted rows + sentinel -1 row
        let ids = [3i32, 0, -1, 2, 3, 1];
        let x_src: Vec<f32> = (0..(512 * 4)).map(|_| next_f32()).collect();
        let sim_id =
            sim_quantize_mmq_q8_1_d4(&x_src, Some(&ids), 512, 512, 0, 0, 512, 6, 1, 1);
        let ref_id =
            ref_quantize_mmq_q8_1_d4(&x_src, Some(&ids), 512, 512, 0, 0, 512, 6, 1, 1);
        worst_ulp = worst_ulp.max(assert_d4_rcp_close(&sim_id, &ref_id, "ids!=NULL D4"));
        // Verify sentinel row (i1 = 2) is strictly zero across all 4 blocks.
        for ib0 in 0..4usize {
            let off = (ib0 * 6 + 2) * 144;
            assert!(sim_id[off..off + 144].iter().all(|&b| b == 0));
        }

        // Case 4: ELb0E live shape pattern (ids != NULL, s01=512, s02=4096, s03=2097152, ne2=1, ne3=1)
        let ids_b0 = [2i32, 0, 3, 1, 2, 0, 3, 1];
        let sim_b0_ids = sim_quantize_mmq_q8_1_d4(
            &x_src,
            Some(&ids_b0),
            512,
            512,
            4096,
            2_097_152,
            512,
            8,
            1,
            1,
        );
        let ref_b0_ids = ref_quantize_mmq_q8_1_d4(
            &x_src,
            Some(&ids_b0),
            512,
            512,
            4096,
            2_097_152,
            512,
            8,
            1,
            1,
        );
        worst_ulp = worst_ulp.max(assert_d4_rcp_close(&sim_b0_ids, &ref_b0_ids, "ELb0E ids!=NULL"));
        assert!(worst_ulp <= 1);

        // Case 5: ELb1E fanout (`scatter=true`, `arg10=8`, `s01=0`, `ne00=ne0=640`)
        let n_tok = 3u32;
        let ne_exp = 8u32;
        let ne1_f = n_tok * ne_exp;
        let x_f: Vec<f32> = (0..(640 * n_tok as usize)).map(|_| next_f32()).collect();
        let mut x_f = x_f;
        for v in &mut x_f[64..96] {
            *v = 0.0;
        }
        // Permuted inverse map covering [0, 24)
        let ids_f: Vec<i32> = (0..ne1_f as i32).map(|k| (k * 7 + 3) % (ne1_f as i32)).collect();
        let sim_f = sim_quantize_mmq_q8_1_d4_fanout(&x_f, &ids_f, 640, 640, 640, n_tok, ne1_f, ne_exp);
        let ref_f = ref_quantize_mmq_q8_1_d4_fanout(&x_f, &ids_f, 640, 640, 640, n_tok, ne1_f, ne_exp);
        assert_eq!(sim_f.len(), ref_f.len());
        // Quantized i8 bytes match exactly; fast `*(1/127)` d4 floats match within 1 ULP.
        let n_blk_f = 640 / 128;
        for ib in 0..(n_blk_f * ne1_f as usize) {
            let base = ib * 144;
            for s in 0..4usize {
                let ds = f32::from_le_bytes(sim_f[base + s * 4..base + s * 4 + 4].try_into().unwrap());
                let dr = f32::from_le_bytes(ref_f[base + s * 4..base + s * 4 + 4].try_into().unwrap());
                let ulp_diff = (ds.to_bits() as i64 - dr.to_bits() as i64).unsigned_abs();
                assert!(ulp_diff <= 1, "d4 diff {ulp_diff} ULP at blk={ib} sub={s}: {ds} vs {dr}");
            }
            assert_eq!(
                &sim_f[base + 16..base + 144],
                &ref_f[base + 16..base + 144],
                "fanout qs mismatch at blk={ib}"
            );
        }

        // Case 6: ELb1E fanout edge cases — duplicate ids, negative sentinel, out-of-range id, non-8 arg10, tail ne00 < ne0
        let ids_edge = [
            2i32, 2, -1, 99, 0, 1, 5, 3, // token 0: triggers fallback loop (neg & OOB) + duplicate 2
            4, 4, 4, 6, 7, 8, 9, 10,     // token 1: all valid, duplicates
        ];
        for tail_ne00 in [129i64, 130, 131, 256] {
            let tail_ne0 = ((tail_ne00 + 127) / 128) * 128;
            let x_e: Vec<f32> = (0..(tail_ne00 as usize * 2)).map(|_| next_f32()).collect();
            let sim_e = sim_quantize_mmq_q8_1_d4_fanout(&x_e, &ids_edge, tail_ne00, tail_ne00, tail_ne0, 2, 12, 8);
            let ref_e = ref_quantize_mmq_q8_1_d4_fanout(&x_e, &ids_edge, tail_ne00, tail_ne00, tail_ne0, 2, 12, 8);
            let n_blk_e = (tail_ne0 as usize) / 128;
            for ib in 0..(n_blk_e * 12) {
                let base = ib * 144;
                assert_eq!(&sim_e[base + 16..base + 144], &ref_e[base + 16..base + 144]);
                for s in 0..4usize {
                    let ds = f32::from_le_bytes(sim_e[base + s * 4..base + s * 4 + 4].try_into().unwrap());
                    let dr = f32::from_le_bytes(ref_e[base + s * 4..base + s * 4 + 4].try_into().unwrap());
                    assert!((ds.to_bits() as i64 - dr.to_bits() as i64).unsigned_abs() <= 1);
                }
            }
            // Row 11 was never targeted by any valid id: must remain strictly zero.
            for ib0 in 0..n_blk_e {
                let off = (ib0 * 12 + 11) * 144;
                assert!(sim_e[off..off + 144].iter().all(|&b| b == 0));
            }
        }

        // Case 7: ELb1E non-8 fanout count (n_expert_used = 3)
        let ids_n3 = [1i32, -1, 4, 0, 2, 2];
        let x_n3: Vec<f32> = (0..(512 * 2)).map(|_| next_f32()).collect();
        let sim_n3 = sim_quantize_mmq_q8_1_d4_fanout(&x_n3, &ids_n3, 512, 512, 512, 2, 6, 3);
        let ref_n3 = ref_quantize_mmq_q8_1_d4_fanout(&x_n3, &ids_n3, 512, 512, 512, 2, 6, 3);
        for ib in 0..(4 * 6) {
            let base = ib * 144;
            assert_eq!(&sim_n3[base + 16..base + 144], &ref_n3[base + 16..base + 144]);
            for s in 0..4usize {
                let ds = f32::from_le_bytes(sim_n3[base + s * 4..base + s * 4 + 4].try_into().unwrap());
                let dr = f32::from_le_bytes(ref_n3[base + s * 4..base + s * 4 + 4].try_into().unwrap());
                assert!((ds.to_bits() as i64 - dr.to_bits() as i64).unsigned_abs() <= 1);
            }
        }
    }

    #[test]
    fn quantize_mmq_q8_1_d4_llvm_ir_validates_all_targets() {
        assert_eq!(crate::q4_gemv::Q4_GEMV_AOT_TAG, b"; AMDA_Q4_GEMV_MODULE v36");
        assert_eq!(HYBRID_OPS_KERNEL_COUNT, 27);

        for target in [
            IsaTarget::Gfx942,
            IsaTarget::Gfx950,
            IsaTarget::Gfx1100,
            IsaTarget::Gfx1200,
        ] {
            let ir = crate::q4_gemv::emit_q4_gemv_module_llvm_ir(target);
            for (meta, kname, is_fanout) in [
                (
                    quantize_mmq_q8_1_d4_kernel_metadata(target),
                    GGML_QUANTIZE_MMQ_Q8_1_D4_KERNEL_NAME,
                    false,
                ),
                (
                    quantize_mmq_q8_1_d4_fanout_kernel_metadata(target),
                    GGML_QUANTIZE_MMQ_Q8_1_D4_FANOUT_KERNEL_NAME,
                    true,
                ),
            ] {
                assert_eq!(meta.name, kname);
                assert_eq!(meta.kernarg_segment_size, 80);
                assert_eq!(meta.group_segment_fixed_size, 0);
                assert_eq!(meta.private_segment_fixed_size, 0);
                assert_eq!(meta.max_flat_workgroup_size, 128);
                assert_eq!(meta.wavefront_size, if target.is_cdna() { 64 } else { 32 });

                let marker = format!("define amdgpu_kernel void @{kname}(");
                let start = ir
                    .find(&marker)
                    .unwrap_or_else(|| panic!("missing {kname} for {target}"));
                let rest = &ir[start..];
                let end = rest.find("\n}\n").expect("closing brace for kernel");
                let fn_ir = &rest[..end + 2];

                assert!(fn_ir.contains(") #5 {"), "expected flat-wg-size=128 attr #5");
                assert!(
                    ir.contains("\"amdgpu-flat-work-group-size\"=\"128,128\""),
                    "attr #5 must declare 128,128 workgroup size"
                );
                assert!(!fn_ir.contains("addrspace(3)"), "must use 0 B LDS");
                assert!(!fn_ir.contains("s.barrier"), "must use 0 barriers");
                assert!(fn_ir.contains("load <4 x float>, ptr addrspace(1) %xvp, align 4"));
                assert!(fn_ir.contains("@llvm.round.f32("));
                assert!(fn_ir.contains("float -127.0") && fn_ir.contains("float 127.0"));
                if is_fanout {
                    assert!(fn_ir.contains("@llvm.amdgcn.ds.swizzle(i32 %qmf_mx_ri_4, i32 4127)"));
                    assert!(fn_ir.contains("@llvm.amdgcn.ds.swizzle(i32 %qmf_mx_ri_2, i32 2079)"));
                    assert!(fn_ir.contains("@llvm.amdgcn.ds.swizzle(i32 %qmf_mx_ri_1, i32 1055)"));
                    assert!(
                        fn_ir.contains("@llvm.amdgcn.rcp.f32("),
                        "fanout must use fast hardware rcp"
                    );
                    assert!(
                        !fn_ir.contains("fdiv "),
                        "fanout must avoid IEEE 754 software fdiv"
                    );
                    assert!(fn_ir.contains("store i32 %qpak, ptr addrspace(1) %f8_qp_0, align 4"));
                    assert!(fn_ir.contains("store i32 %qpak, ptr addrspace(1) %qp, align 4"));
                } else {
                    assert!(fn_ir.contains("@llvm.amdgcn.ds.swizzle(i32 %qm_mx_ri_4, i32 4127)"));
                    assert!(fn_ir.contains("@llvm.amdgcn.ds.swizzle(i32 %qm_mx_ri_2, i32 2079)"));
                    assert!(fn_ir.contains("@llvm.amdgcn.ds.swizzle(i32 %qm_mx_ri_1, i32 1055)"));
                    assert!(
                        fn_ir.contains("load <4 x float>, ptr addrspace(1) %xvp, align 16"),
                        "quantize_mmq_q8_1_d4 must emit align 16 fast-path load on {target}"
                    );
                    assert!(
                        fn_ir.contains("@llvm.amdgcn.ds.swizzle(i32 %qd_i32, i32 8223)"),
                        "quantize_mmq_q8_1_d4 must gather d4[1] via XOR-8 ds_swizzle on {target}"
                    );
                    assert!(
                        fn_ir.contains("@llvm.amdgcn.ds.swizzle(i32 %qd_i32, i32 16415)"),
                        "quantize_mmq_q8_1_d4 must gather d4[2] via XOR-16 ds_swizzle on {target}"
                    );
                    assert!(
                        fn_ir.contains("@llvm.amdgcn.ds.swizzle(i32 %d_sw8, i32 16415)"),
                        "quantize_mmq_q8_1_d4 must gather d4[3] via XOR-16 ds_swizzle on {target}"
                    );
                    assert!(
                        fn_ir.contains("store <4 x float> %dv3, ptr addrspace(1) %dp, align 16"),
                        "quantize_mmq_q8_1_d4 must coalesce d4[0..3] into one <4 x float> store on {target}"
                    );
                }

                // Basic structural IR verification: balanced braces, unique labels, all phi preds exist.
                assert_eq!(fn_ir.matches('{').count(), fn_ir.matches('}').count());
                let mut labels = std::collections::HashSet::new();
                for line in fn_ir.lines() {
                    if let Some(lbl) = line.strip_suffix(':') {
                        if !lbl.starts_with(' ') && !lbl.starts_with('\t') {
                            assert!(labels.insert(lbl), "duplicate label {lbl} in {kname} on {target}");
                        }
                    }
                }
                for line in fn_ir.lines() {
                    let t = line.trim();
                    if t.contains("= phi ") {
                        let mut rest = t;
                        while let Some(pos) = rest.find(", %") {
                            let after = &rest[pos + 3..];
                            let end_lbl = after.find([' ', ']']).unwrap_or(after.len());
                            let pred = &after[..end_lbl];
                            assert!(
                                labels.contains(pred),
                                "missing phi pred %{pred} in `{t}` ({kname} on {target})"
                            );
                            rest = &after[end_lbl..];
                        }
                    }
                }
                // Verify every `@llvm.*` intrinsic called inside `fn_ir` is declared in the module.
                let mut scan = fn_ir;
                while let Some(pos) = scan.find("@llvm.") {
                    let after = &scan[pos..];
                    let name_end = after.find('(').expect("intrinsic call paren");
                    let intr = &after[..name_end];
                    assert!(
                        ir.contains(&format!(" {intr}(")),
                        "undeclared intrinsic {intr} in module for {target}"
                    );
                    scan = &after[name_end..];
                }
            }
        }
    }

    fn mm_ids_init_fastdiv(d: u32) -> [u32; 3] {
        assert!(d > 0);
        let mut l = 0u32;
        while l < 32 && (1u32 << l) < d {
            l += 1;
        }
        assert!(l < 32);
        let mp = (((1u64 << 32) * ((1u64 << l) - u64::from(d))) / u64::from(d) + 1) as u32;
        [mp, l, d]
    }

    fn mm_ids_fastdiv(n: u32, fd: [u32; 3]) -> u32 {
        let hi = ((u64::from(n) * u64::from(fd[0])) >> 32) as u32;
        hi.wrapping_add(n) >> fd[1]
    }

    fn mm_ids_ref_metadata(name: &str, bool_size: u32) -> KernelMetadata {
        let args = vec![
            ptr_arg("ids", 0),
            ptr_arg("ids_src1", 8),
            ptr_arg("ids_dst", 16),
            ptr_arg("tile_spec", 24),
            val32_arg("n_tokens", 32),
            val32_arg("n_expert_used_var", 36),
            val32_arg("nchannels_y", 40),
            KernelArgMetadata {
                name: "tile_width".to_owned(),
                offset: 44,
                size: 12,
                value_kind: ValueKind::ByValue,
            },
            val32_arg("si1", 56),
            val32_arg("sis1", 60),
            KernelArgMetadata {
                name: "write_inverse".to_owned(),
                offset: 64,
                size: bool_size,
                value_kind: ValueKind::ByValue,
            },
            val32_arg("ne_store", 68),
            ptr_arg("dst", 72),
            val32_arg("n_experts", 80),
            val32_arg("nrows", 84),
            i64_arg("stride_channel_dst", 88),
            i64_arg("stride_col_dst", 96),
        ];
        KernelMetadata {
            symbol: format!("{name}.kd"),
            name: name.to_owned(),
            kernarg_segment_size: 104,
            group_segment_fixed_size: 2560,
            private_segment_fixed_size: 0,
            wavefront_size: 32,
            max_flat_workgroup_size: 32,
            args,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn ref_mm_ids_helper_8(
        ids: &[i32],
        n_experts: i32,
        n_tokens: i32,
        nchannels_y: i32,
        tile_width: u32,
        si1: i32,
        sis1: i32,
        write_inverse: bool,
        nrows: i32,
        stride_channel_dst: i64,
        stride_col_dst: i64,
        grid_x: u32,
        dst: &mut [f32],
    ) -> (Vec<i32>, Vec<i32>, Vec<[i32; 4]>) {
        let n_expert_used = 8i32;
        let tw = mm_ids_init_fastdiv(tile_width);
        let n_slots = (n_tokens * n_expert_used) as usize;
        let n_seams = mm_ids_fastdiv(n_slots as u32 + tw[2] - 1, tw) as usize;
        let mut ids_src1 = vec![-999i32; n_slots];
        let mut ids_dst = vec![-999i32; n_slots];
        let mut tile_spec = vec![[-999i32; 4]; n_seams + n_experts as usize];

        for bx in 0..grid_x {
            if bx as i32 > n_experts {
                let nblocks = grid_x - n_experts as u32 - 1;
                let mut it = (bx - n_experts as u32 - 1) as i32;
                while it < n_tokens {
                    for iex in 0..n_expert_used {
                        if ids[(it * si1 + iex) as usize] >= 0 {
                            continue;
                        }
                        let row_off =
                            it as i64 * stride_col_dst + iex as i64 * stride_channel_dst;
                        for i in 0..nrows {
                            dst[(row_off + i as i64) as usize] = 0.0;
                        }
                    }
                    it += nblocks as i32;
                }
                continue;
            }
            let expert = if bx as i32 == n_experts { -1 } else { bx as i32 };
            let mut nex_prev = 0i32;
            let mut store = Vec::new();
            for it in 0..n_tokens {
                for iex in 0..n_expert_used {
                    let ef = ids[(it * si1 + iex) as usize];
                    if ef < expert {
                        nex_prev += 1;
                    }
                    if ef == expert {
                        store.push((it, iex));
                    }
                }
            }
            for (k, &(it, iex)) in store.iter().enumerate() {
                let out_i = (nex_prev + k as i32) as usize;
                ids_dst[out_i] = it * n_expert_used + iex;
                if write_inverse {
                    ids_src1[(it * n_expert_used + iex) as usize] = out_i as i32;
                } else {
                    ids_src1[out_i] = it * sis1 + (iex % nchannels_y);
                }
            }
            let n_dumped = store.len() as i32;
            let mut col_low = nex_prev;
            let mut col_high = nex_prev + (tw[2] as i32).min(n_dumped);
            while col_high > (mm_ids_fastdiv((col_low + tw[2] as i32 - 1) as u32, tw) * tw[2]) as i32
            {
                let seam = mm_ids_fastdiv((col_low + tw[2] as i32 - 1) as u32, tw) as usize;
                tile_spec[seam] = [
                    expert,
                    col_low,
                    if expert < 0 { col_low } else { col_high },
                    0,
                ];
                col_low = col_high;
                col_high = (col_high + tw[2] as i32).min(nex_prev + n_dumped);
            }
            if expert >= 0 {
                let idx = mm_ids_fastdiv((n_tokens * n_expert_used) as u32 + tw[2] - 1, tw) as usize
                    + expert as usize;
                tile_spec[idx] = [expert, col_low, col_high, 0];
            }
        }
        (ids_src1, ids_dst, tile_spec)
    }

    #[allow(clippy::too_many_arguments)]
    fn sim_mm_ids_helper_8_native(
        ids: &[i32],
        n_experts: i32,
        n_tokens: i32,
        nchannels_y: i32,
        tile_width: u32,
        sis1: i32,
        write_inverse: bool,
        nrows: i32,
        stride_channel_dst: i64,
        stride_col_dst: i64,
        grid_x: u32,
        wave_size: usize,
        dst: &mut [f32],
    ) -> (Vec<i32>, Vec<i32>, Vec<[i32; 4]>) {
        let tw = mm_ids_init_fastdiv(tile_width);
        let n_slots = (n_tokens * 8) as usize;
        let step_slots = wave_size * 4;
        let store_cap = GGML_MM_IDS_HELPER_8_STORE_CAP as usize;
        let store_limit = store_cap - step_slots;
        let n_seams = mm_ids_fastdiv(n_slots as u32 + tw[2] - 1, tw) as usize;
        let mut ids_src1 = vec![-999i32; n_slots];
        let mut ids_dst = vec![-999i32; n_slots];
        let mut tile_spec = vec![[-999i32; 4]; n_seams + n_experts as usize];

        let run_step_match = |base: usize,
                              expert: i32,
                              store: &mut [u32],
                              itc: &mut usize,
                              mut np_lanes: Option<&mut [i32]>| {
            let mut my_n = vec![0u32; wave_size];
            let mut eqs = vec![[false; 4]; wave_size];
            let mut vals = vec![[i32::MAX; 4]; wave_size];
            let mut any_e = false;
            for lane in 0..wave_size {
                let s = base + lane * 4;
                if s < n_slots {
                    vals[lane].copy_from_slice(&ids[s..s + 4]);
                }
                if let Some(ref mut npl) = np_lanes.as_deref_mut() {
                    let lt = vals[lane].iter().filter(|&&v| v < expert).count() as i32;
                    npl[lane] += lt;
                }
                for c in 0..4 {
                    if vals[lane][c] == expert {
                        eqs[lane][c] = true;
                        my_n[lane] += 1;
                    }
                }
                if my_n[lane] != 0 {
                    any_e = true;
                }
            }
            if any_e {
                let mut p0 = 0u64;
                let mut p1 = 0u64;
                let mut p2 = 0u64;
                for (lane, &mn) in my_n.iter().enumerate() {
                    if (mn & 1) != 0 {
                        p0 |= 1u64 << lane;
                    }
                    if (mn & 2) != 0 {
                        p1 |= 1u64 << lane;
                    }
                    if (mn & 4) != 0 {
                        p2 |= 1u64 << lane;
                    }
                }
                let tot = p0.count_ones() + (p1.count_ones() << 1) + (p2.count_ones() << 2);
                let base_itc = *itc;
                assert!(base_itc + tot as usize <= store_cap);
                for (lane, lane_eqs) in eqs.iter().enumerate().take(wave_size) {
                    let lt_mask = (1u64 << lane) - 1;
                    let off = (p0 & lt_mask).count_ones()
                        + ((p1 & lt_mask).count_ones() << 1)
                        + ((p2 & lt_mask).count_ones() << 2);
                    let mut idx = base_itc + off as usize;
                    let s = base + lane * 4;
                    for (c, &eq) in lane_eqs.iter().enumerate() {
                        if eq {
                            store[idx] = (s + c) as u32;
                            idx += 1;
                        }
                    }
                }
                *itc = base_itc + tot as usize;
            }
        };

        let dump = |store: &[u32],
                    itc: usize,
                    np: i32,
                    nd: &mut i32,
                    ids_src1: &mut [i32],
                    ids_dst: &mut [i32]| {
            for (k, &slot) in store.iter().take(itc).enumerate() {
                let out_i = (np + *nd + k as i32) as usize;
                ids_dst[out_i] = slot as i32;
                if write_inverse {
                    ids_src1[slot as usize] = out_i as i32;
                } else {
                    let it = (slot >> 3) as i32;
                    let iex = (slot & 7) as i32;
                    let m = if nchannels_y == 1 {
                        0
                    } else if nchannels_y >= 8 {
                        iex
                    } else {
                        iex % nchannels_y
                    };
                    ids_src1[out_i] = it * sis1 + m;
                }
            }
            *nd += itc as i32;
        };

        for bx in 0..grid_x {
            if bx as i32 > n_experts {
                let nblocks = grid_x - n_experts as u32 - 1;
                let mut it = (bx - n_experts as u32 - 1) as i32;
                while it < n_tokens && nrows > 0 {
                    let sb = (it * 8) as usize;
                    let any_neg = ids[sb..sb + 8].iter().fold(0i32, |a, &b| a | b) < 0;
                    if any_neg {
                        for iex in 0..8 {
                            if ids[sb + iex] < 0 {
                                let row_off =
                                    it as i64 * stride_col_dst + iex as i64 * stride_channel_dst;
                                for i in 0..nrows {
                                    dst[(row_off + i as i64) as usize] = 0.0;
                                }
                            }
                        }
                    }
                    it += nblocks as i32;
                }
                continue;
            }
            let expert = if bx as i32 == n_experts { -1 } else { bx as i32 };
            let mut store = vec![0u32; store_cap];
            let mut np_lanes = vec![0i32; wave_size];
            let mut itc = 0usize;
            let mut base = 0usize;
            while base < n_slots && itc <= store_limit {
                run_step_match(base, expert, &mut store, &mut itc, Some(&mut np_lanes));
                base += step_slots;
            }
            let base_dumped = base;
            while base < n_slots {
                for (lane, np_l) in np_lanes.iter_mut().enumerate().take(wave_size) {
                    let s = base + lane * 4;
                    if s < n_slots {
                        for c in 0..4 {
                            if ids[s + c] < expert {
                                *np_l += 1;
                            }
                        }
                    }
                }
                base += step_slots;
            }
            let nex_prev: i32 = np_lanes.iter().sum();
            let mut n_dumped = 0i32;
            dump(&store, itc, nex_prev, &mut n_dumped, &mut ids_src1, &mut ids_dst);
            if base_dumped < n_slots {
                let mut b3 = base_dumped;
                let mut itc3 = 0usize;
                while b3 < n_slots {
                    if itc3 > store_limit {
                        dump(
                            &store,
                            itc3,
                            nex_prev,
                            &mut n_dumped,
                            &mut ids_src1,
                            &mut ids_dst,
                        );
                        itc3 = 0;
                    }
                    run_step_match(b3, expert, &mut store, &mut itc3, None);
                    b3 += step_slots;
                }
                if itc3 > 0 {
                    dump(
                        &store,
                        itc3,
                        nex_prev,
                        &mut n_dumped,
                        &mut ids_src1,
                        &mut ids_dst,
                    );
                }
            }
            let mut col_low = nex_prev;
            let mut col_high = nex_prev + (tw[2] as i32).min(n_dumped);
            while col_high > (mm_ids_fastdiv((col_low + tw[2] as i32 - 1) as u32, tw) * tw[2]) as i32
            {
                let seam = mm_ids_fastdiv((col_low + tw[2] as i32 - 1) as u32, tw) as usize;
                tile_spec[seam] = [
                    expert,
                    col_low,
                    if expert < 0 { col_low } else { col_high },
                    0,
                ];
                col_low = col_high;
                col_high = (col_high + tw[2] as i32).min(nex_prev + n_dumped);
            }
            if expert >= 0 {
                let idx = mm_ids_fastdiv((n_tokens * 8) as u32 + tw[2] - 1, tw) as usize
                    + expert as usize;
                tile_spec[idx] = [expert, col_low, col_high, 0];
            }
        }
        (ids_src1, ids_dst, tile_spec)
    }

    #[test]
    fn mm_ids_helper_8_symbol_parse_decode_and_guards() {
        let sym = "_Z13mm_ids_helperILi8EEvPKiPiS2_P25ggml_cuda_mm_id_tile_speciii5uint3iibiPfiill";
        let meta_b1 = mm_ids_ref_metadata(sym, 1);
        let parsed = parse_ggml_mm_ids_helper_symbol(sym, &meta_b1).expect("parse b13146 symbol");
        assert_eq!(parsed.n_expert_used, 8);

        // Reject wrong template arg, wrong arg count, wrong arg size.
        let sym4 = "_Z13mm_ids_helperILi4EEvPKiPiS2_P25ggml_cuda_mm_id_tile_speciii5uint3iibiPfiill";
        assert!(parse_ggml_mm_ids_helper_symbol(sym4, &mm_ids_ref_metadata(sym4, 1)).is_none());
        let sym0 = "_Z13mm_ids_helperILi0EEvPKiPiS2_P25ggml_cuda_mm_id_tile_speciii5uint3iibiPfiill";
        assert!(parse_ggml_mm_ids_helper_symbol(sym0, &mm_ids_ref_metadata(sym0, 1)).is_none());
        let mut bad_meta = meta_b1.clone();
        bad_meta.args.pop();
        assert!(parse_ggml_mm_ids_helper_symbol(sym, &bad_meta).is_none());
        let mut bad_tw = meta_b1.clone();
        bad_tw.args[7].size = 8;
        assert!(parse_ggml_mm_ids_helper_symbol(sym, &bad_tw).is_none());

        // Valid decode with both 1-byte and 4-byte bool ABI.
        let tw = mm_ids_init_fastdiv(64);
        let build_ka = |si1: i32, n_tok: i32, n_ex_var: i32, winv: bool, dst_p: u64, ids_p: u64| {
            let mut ka = [0u8; 104];
            ka[0..8].copy_from_slice(&ids_p.to_le_bytes());
            ka[8..16].copy_from_slice(&0x2000u64.to_le_bytes());
            ka[16..24].copy_from_slice(&0x3000u64.to_le_bytes());
            ka[24..32].copy_from_slice(&0x4000u64.to_le_bytes());
            ka[32..36].copy_from_slice(&n_tok.to_le_bytes());
            ka[36..40].copy_from_slice(&n_ex_var.to_le_bytes());
            ka[40..44].copy_from_slice(&1i32.to_le_bytes());
            ka[44..48].copy_from_slice(&tw[0].to_le_bytes());
            ka[48..52].copy_from_slice(&tw[1].to_le_bytes());
            ka[52..56].copy_from_slice(&tw[2].to_le_bytes());
            ka[56..60].copy_from_slice(&si1.to_le_bytes());
            ka[60..64].copy_from_slice(&1i32.to_le_bytes());
            ka[64..68].copy_from_slice(&u32::from(winv).to_le_bytes());
            ka[68..72].copy_from_slice(&640i32.to_le_bytes());
            ka[72..80].copy_from_slice(&dst_p.to_le_bytes());
            ka[80..84].copy_from_slice(&256i32.to_le_bytes());
            ka[84..88].copy_from_slice(&2048i32.to_le_bytes());
            ka[88..96].copy_from_slice(&2048i64.to_le_bytes());
            ka[96..104].copy_from_slice(&(8 * 2048i64).to_le_bytes());
            ka
        };
        let ka_ok = build_ka(8, 512, 8, true, 0x5000, 0x1000);
        let dec = decode_ggml_mm_ids_helper_launch(
            parsed,
            &meta_b1,
            [561, 1, 1],
            [32, 1, 1],
            &ka_ok,
            64,
        )
        .expect("decode valid wave64");
        assert_eq!(dec.grid_dim, [561, 1, 1]);
        assert_eq!(dec.block_dim, [64, 1, 1]);
        assert_eq!(dec.nblocks_zero, 304);
        assert!(dec.write_inverse);
        assert_eq!(dec.tile_width, tw);
        assert_eq!(u32::from_le_bytes(dec.kernarg[88..92].try_into().unwrap()), 1);
        assert_eq!(u32::from_le_bytes(dec.kernarg[92..96].try_into().unwrap()), 304);

        let meta_b4 = mm_ids_ref_metadata(sym, 4);
        assert!(parse_ggml_mm_ids_helper_symbol(sym, &meta_b4).is_some());
        let dec4 = decode_ggml_mm_ids_helper_launch(
            parsed,
            &meta_b4,
            [561, 1, 1],
            [32, 1, 1],
            &ka_ok,
            32,
        )
        .expect("decode valid wave32 4B bool");
        assert_eq!(dec4.block_dim, [32, 1, 1]);

        // Safety guards: reject unaligned/too-small si1, wrong expert count, unaligned ptr,
        // too many tokens, short grid, null dst when zero blocks active, zero tile_width.
        let dec_s256 = decode_ggml_mm_ids_helper_launch(
            parsed,
            &meta_b1,
            [561, 1, 1],
            [32, 1, 1],
            &build_ka(256, 512, 8, false, 0x5000, 0x1000),
            64,
        )
        .expect("decode live b13146 si1=256");
        assert_eq!(u32::from_le_bytes(dec_s256.kernarg[96..100].try_into().unwrap()), 256);
        assert!(decode_ggml_mm_ids_helper_launch(
            parsed,
            &meta_b1,
            [561, 1, 1],
            [32, 1, 1],
            &build_ka(10, 512, 8, false, 0x5000, 0x1000),
            64
        )
        .is_none());
        assert!(decode_ggml_mm_ids_helper_launch(
            parsed,
            &meta_b1,
            [561, 1, 1],
            [32, 1, 1],
            &build_ka(8, 512, 6, false, 0x5000, 0x1000),
            64
        )
        .is_none());
        assert!(decode_ggml_mm_ids_helper_launch(
            parsed,
            &meta_b1,
            [561, 1, 1],
            [32, 1, 1],
            &build_ka(8, 512, 8, false, 0x5000, 0x1004),
            64
        )
        .is_none());
        assert!(decode_ggml_mm_ids_helper_launch(
            parsed,
            &meta_b1,
            [561, 1, 1],
            [32, 1, 1],
            &build_ka(8, 1 << 22, 8, false, 0x5000, 0x1000),
            64
        )
        .is_none());
        assert!(decode_ggml_mm_ids_helper_launch(
            parsed,
            &meta_b1,
            [256, 1, 1],
            [32, 1, 1],
            &ka_ok,
            64
        )
        .is_none());
        assert!(decode_ggml_mm_ids_helper_launch(
            parsed,
            &meta_b1,
            [561, 1, 1],
            [32, 1, 1],
            &build_ka(8, 512, 8, false, 0, 0x1000),
            64
        )
        .is_none());
        let mut ka_tw0 = ka_ok;
        ka_tw0[52..56].copy_from_slice(&0u32.to_le_bytes());
        assert!(decode_ggml_mm_ids_helper_launch(
            parsed,
            &meta_b1,
            [561, 1, 1],
            [32, 1, 1],
            &ka_tw0,
            64
        )
        .is_none());
    }

    #[test]
    fn mm_ids_helper_8_b13603_symbol_parse_decode_and_guards() {
        let sym_b13146 =
            "_Z13mm_ids_helperILi8EEvPKiPiS2_P25ggml_cuda_mm_id_tile_speciii5uint3iibiPfiill";
        let sym_b13603 = "_Z13mm_ids_helperILi8EL9ggml_type0EEvPKiPiS3_P25ggml_cuda_mm_id_tile_speciii5uint3iibibPN20ggml_cuda_float_typeIXT0_EE4typeEiill";
        let make_b13603_meta = |name: &str, bool_size: u32, extra_bool_size: u32| {
            let args = vec![
                ptr_arg("ids", 0),
                ptr_arg("ids_src1", 8),
                ptr_arg("ids_dst", 16),
                ptr_arg("tile_spec", 24),
                val32_arg("n_tokens", 32),
                val32_arg("n_expert_used_var", 36),
                val32_arg("nchannels_y", 40),
                KernelArgMetadata {
                    name: "tile_width".to_owned(),
                    offset: 44,
                    size: 12,
                    value_kind: ValueKind::ByValue,
                },
                val32_arg("si1", 56),
                val32_arg("sis1", 60),
                KernelArgMetadata {
                    name: "write_inverse".to_owned(),
                    offset: 64,
                    size: bool_size,
                    value_kind: ValueKind::ByValue,
                },
                val32_arg("ne_store", 68),
                KernelArgMetadata {
                    name: "extra_bool".to_owned(),
                    offset: 72,
                    size: extra_bool_size,
                    value_kind: ValueKind::ByValue,
                },
                ptr_arg("dst", 80),
                val32_arg("n_experts", 88),
                val32_arg("nrows", 92),
                i64_arg("stride_channel_dst", 96),
                i64_arg("stride_col_dst", 104),
            ];
            KernelMetadata {
                symbol: format!("{name}.kd"),
                name: name.to_owned(),
                kernarg_segment_size: 112,
                group_segment_fixed_size: 2560,
                private_segment_fixed_size: 0,
                wavefront_size: 64,
                max_flat_workgroup_size: 64,
                args,
            }
        };

        let meta_b1 = make_b13603_meta(sym_b13603, 1, 1);
        let parsed = parse_ggml_mm_ids_helper_symbol(sym_b13603, &meta_b1)
            .expect("parse b13603 mm_ids_helper<8, ggml_type0>");
        assert_eq!(parsed.n_expert_used, 8);

        // Reject mismatched arg counts, wrong template enum/count, and wrong arg sizes.
        assert!(parse_ggml_mm_ids_helper_symbol(sym_b13603, &mm_ids_ref_metadata(sym_b13603, 1))
            .is_none());
        assert!(parse_ggml_mm_ids_helper_symbol(sym_b13146, &meta_b1).is_none());
        let sym_f16 = "_Z13mm_ids_helperILi8EL9ggml_type1EEvPKiPiS3_P25ggml_cuda_mm_id_tile_speciii5uint3iibibPN20ggml_cuda_float_typeIXT0_EE4typeEiill";
        assert!(parse_ggml_mm_ids_helper_symbol(sym_f16, &make_b13603_meta(sym_f16, 1, 1)).is_none());
        let sym_ex4 = "_Z13mm_ids_helperILi4EL9ggml_type0EEvPKiPiS3_P25ggml_cuda_mm_id_tile_speciii5uint3iibibPN20ggml_cuda_float_typeIXT0_EE4typeEiill";
        assert!(parse_ggml_mm_ids_helper_symbol(sym_ex4, &make_b13603_meta(sym_ex4, 1, 1)).is_none());
        assert!(
            parse_ggml_mm_ids_helper_symbol(sym_b13603, &make_b13603_meta(sym_b13603, 1, 8))
                .is_none()
        );
        let mut bad_dst = meta_b1.clone();
        bad_dst.args[13].size = 4;
        assert!(parse_ggml_mm_ids_helper_symbol(sym_b13603, &bad_dst).is_none());

        let tw = mm_ids_init_fastdiv(64);
        let build_ka_b13603 = |extra_bytes: [u8; 8], dst_p: u64, winv: bool| {
            let mut ka = [0u8; 112];
            ka[0..8].copy_from_slice(&0x1000u64.to_le_bytes());
            ka[8..16].copy_from_slice(&0x2000u64.to_le_bytes());
            ka[16..24].copy_from_slice(&0x3000u64.to_le_bytes());
            ka[24..32].copy_from_slice(&0x4000u64.to_le_bytes());
            ka[32..36].copy_from_slice(&512i32.to_le_bytes());
            ka[36..40].copy_from_slice(&8i32.to_le_bytes());
            ka[40..44].copy_from_slice(&1i32.to_le_bytes());
            ka[44..48].copy_from_slice(&tw[0].to_le_bytes());
            ka[48..52].copy_from_slice(&tw[1].to_le_bytes());
            ka[52..56].copy_from_slice(&tw[2].to_le_bytes());
            ka[56..60].copy_from_slice(&8i32.to_le_bytes());
            ka[60..64].copy_from_slice(&1i32.to_le_bytes());
            ka[64..68].copy_from_slice(&u32::from(winv).to_le_bytes());
            ka[68..72].copy_from_slice(&640i32.to_le_bytes());
            ka[72..80].copy_from_slice(&extra_bytes);
            ka[80..88].copy_from_slice(&dst_p.to_le_bytes());
            ka[88..92].copy_from_slice(&256i32.to_le_bytes());
            ka[92..96].copy_from_slice(&2048i32.to_le_bytes());
            ka[96..104].copy_from_slice(&2048i64.to_le_bytes());
            ka[104..112].copy_from_slice(&(8 * 2048i64).to_le_bytes());
            ka
        };

        // 1-byte extra_bool == 0 with dirty padding bytes 73..80 must still decode cleanly.
        let ka_ok_1b = build_ka_b13603([0, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF], 0x5000, true);
        let dec = decode_ggml_mm_ids_helper_launch(
            parsed,
            &meta_b1,
            [561, 1, 1],
            [64, 1, 1],
            &ka_ok_1b,
            64,
        )
        .expect("decode valid b13603 1B bool");
        assert_eq!(dec.dst_ptr, 0x5000);
        assert_eq!(dec.n_experts, 256);
        assert_eq!(dec.nrows, 2048);
        assert_eq!(dec.stride_channel_dst, 2048);
        assert_eq!(dec.stride_col_dst, 8 * 2048);
        assert_eq!(dec.nblocks_zero, 304);
        assert!(dec.write_inverse);
        assert_eq!(dec.block_dim, [64, 1, 1]);

        // 4-byte extra_bool == 0 also decodes cleanly.
        let meta_b4 = make_b13603_meta(sym_b13603, 4, 4);
        assert!(parse_ggml_mm_ids_helper_symbol(sym_b13603, &meta_b4).is_some());
        let ka_ok_4b = build_ka_b13603([0, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF], 0x6000, false);
        let dec4 = decode_ggml_mm_ids_helper_launch(
            parsed,
            &meta_b4,
            [561, 1, 1],
            [32, 1, 1],
            &ka_ok_4b,
            32,
        )
        .expect("decode valid b13603 4B bool");
        assert_eq!(dec4.dst_ptr, 0x6000);
        assert!(!dec4.write_inverse);

        // Non-zero extra_bool is rejected safely for both 1-byte and 4-byte bool ABIs.
        let ka_nz_1b = build_ka_b13603([1, 0, 0, 0, 0, 0, 0, 0], 0x5000, true);
        assert!(decode_ggml_mm_ids_helper_launch(
            parsed,
            &meta_b1,
            [561, 1, 1],
            [64, 1, 1],
            &ka_nz_1b,
            64,
        )
        .is_none());
        let ka_nz_4b = build_ka_b13603([0, 0, 1, 0, 0, 0, 0, 0], 0x5000, true);
        assert!(decode_ggml_mm_ids_helper_launch(
            parsed,
            &meta_b4,
            [561, 1, 1],
            [64, 1, 1],
            &ka_nz_4b,
            64,
        )
        .is_none());

        // Null shifted dst_ptr rejected when zero blocks are active.
        let ka_null_dst = build_ka_b13603([0; 8], 0, false);
        assert!(decode_ggml_mm_ids_helper_launch(
            parsed,
            &meta_b1,
            [561, 1, 1],
            [64, 1, 1],
            &ka_null_dst,
            64,
        )
        .is_none());
    }

    #[test]
    fn mm_ids_helper_8_bit_exact_cpu_simulation() {
        // 1. Qwen4-35B-A3B pp512 geometry (n_experts=256, n_tokens=512, grid=561).
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next_u32 = || -> u32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as u32
        };
        let mut q4_ids = Vec::with_capacity(512 * 8);
        for _ in 0..512 {
            for _ in 0..8 {
                let r = next_u32();
                q4_ids.push(if r % 50 == 0 { -1 } else { (r % 256) as i32 });
            }
        }
        let nrows = 16i32;
        let sc = nrows as i64;
        let scol = 8 * sc;
        for (nch, winv, tw) in [(1, false, 64), (8, false, 64), (1, true, 64), (3, false, 48)] {
            let mut ref_dst = vec![7.5f32; 512 * 8 * nrows as usize];
            let ref_out = ref_mm_ids_helper_8(
                &q4_ids, 256, 512, nch, tw, 8, 1, winv, nrows, sc, scol, 561, &mut ref_dst,
            );
            for wave_size in [32usize, 64usize] {
                let mut sim_dst = vec![7.5f32; 512 * 8 * nrows as usize];
                let sim_out = sim_mm_ids_helper_8_native(
                    &q4_ids, 256, 512, nch, tw, 1, winv, nrows, sc, scol, 561, wave_size,
                    &mut sim_dst,
                );
                assert_eq!(sim_out, ref_out, "pp512 mismatch wave={wave_size} nch={nch} winv={winv} tw={tw}");
                assert_eq!(sim_dst, ref_dst, "pp512 dst zeroing mismatch");
            }
        }

        // 2. Tail tokens (0, 1, 7, 15, 16, 17, 31, 32, 33, 513).
        for n_tok in [0i32, 1, 7, 15, 16, 17, 31, 32, 33, 513] {
            let ids: Vec<i32> = (0..(n_tok * 8))
                .map(|i| if i % 19 == 0 { -1 } else { (i * 7 + 3) % 16 })
                .collect();
            let grid_x = (16 + 1 + n_tok.min(8)) as u32;
            let mut ref_dst = vec![3.25f32; (n_tok * 8 * nrows) as usize];
            let ref_out = ref_mm_ids_helper_8(
                &ids, 16, n_tok, 2, 32, 8, 3, false, nrows, sc, scol, grid_x, &mut ref_dst,
            );
            for wave_size in [32usize, 64usize] {
                let mut sim_dst = vec![3.25f32; (n_tok * 8 * nrows) as usize];
                let sim_out = sim_mm_ids_helper_8_native(
                    &ids, 16, n_tok, 2, 32, 3, false, nrows, sc, scol, grid_x, wave_size,
                    &mut sim_dst,
                );
                assert_eq!(sim_out, ref_out, "tail n_tok={n_tok} wave={wave_size}");
                assert_eq!(sim_dst, ref_dst, "tail dst n_tok={n_tok} wave={wave_size}");
            }
        }

        // 3. Duplicates within same token + all-same-expert collapse forcing Step 1.5 + Step 3 flushes.
        let mut collapse_ids = vec![3i32; 220 * 8]; // 1760 matches > store_cap (1024)!
        collapse_ids[0..8].copy_from_slice(&[3, 3, 3, 3, 7, 7, -1, 3]);
        collapse_ids[8..16].copy_from_slice(&[1, 3, 3, 3, 3, 0, 3, 3]);
        let mut ref_dst = vec![9.0f32; 220 * 8 * nrows as usize];
        let ref_out = ref_mm_ids_helper_8(
            &collapse_ids, 8, 220, 3, 64, 8, 5, false, nrows, sc, scol, 20, &mut ref_dst,
        );
        for wave_size in [32usize, 64usize] {
            let mut sim_dst = vec![9.0f32; 220 * 8 * nrows as usize];
            let sim_out = sim_mm_ids_helper_8_native(
                &collapse_ids, 8, 220, 3, 64, 5, false, nrows, sc, scol, 20, wave_size,
                &mut sim_dst,
            );
            assert_eq!(sim_out, ref_out, "collapse/flush mismatch wave={wave_size}");
            assert_eq!(sim_dst, ref_dst, "collapse/flush dst mismatch wave={wave_size}");
        }
        // Also test collapse with write_inverse=true.
        let mut ref_dst_inv = vec![9.0f32; 220 * 8 * nrows as usize];
        let ref_inv = ref_mm_ids_helper_8(
            &collapse_ids, 8, 220, 1, 48, 8, 1, true, nrows, sc, scol, 20, &mut ref_dst_inv,
        );
        for wave_size in [32usize, 64usize] {
            let mut sim_dst_inv = vec![9.0f32; 220 * 8 * nrows as usize];
            let sim_inv = sim_mm_ids_helper_8_native(
                &collapse_ids, 8, 220, 1, 48, 1, true, nrows, sc, scol, 20, wave_size,
                &mut sim_dst_inv,
            );
            assert_eq!(sim_inv, ref_inv, "collapse/flush write_inverse wave={wave_size}");
        }
    }

    #[test]
    fn mm_ids_helper_8_llvm_ir_validates_all_targets() {
        for target in [
            IsaTarget::Gfx942,
            IsaTarget::Gfx950,
            IsaTarget::Gfx1100,
            IsaTarget::Gfx1200,
        ] {
            let meta = mm_ids_helper_8_kernel_metadata(target);
            assert_eq!(meta.name, GGML_MM_IDS_HELPER_8_KERNEL_NAME);
            assert_eq!(meta.kernarg_segment_size, 100);
            assert_eq!(meta.group_segment_fixed_size, 4096);
            assert_eq!(meta.private_segment_fixed_size, 0);
            assert_eq!(meta.wavefront_size, if target.is_cdna() { 64 } else { 32 });
            assert_eq!(meta.max_flat_workgroup_size, meta.wavefront_size);

            let ir = crate::q4_gemv::emit_q4_gemv_module_llvm_ir(target);
            let marker = format!("define amdgpu_kernel void @{GGML_MM_IDS_HELPER_8_KERNEL_NAME}(");
            let start = ir.find(&marker).unwrap_or_else(|| {
                panic!("missing {GGML_MM_IDS_HELPER_8_KERNEL_NAME} for {target}")
            });
            let rest = &ir[start..];
            let end = rest.find("\n}\n").expect("closing brace for kernel");
            let fn_ir = &rest[..end + 2];

            if target.is_cdna() {
                assert!(fn_ir.contains(") #4 {"), "expected 64,64 attr #4 on {target}");
                assert!(fn_ir.contains("@llvm.amdgcn.ballot.i64("));
                assert!(fn_ir.contains("@llvm.ctpop.i64("));
                assert!(fn_ir.contains("@llvm.amdgcn.ds.bpermute("));
            } else {
                assert!(fn_ir.contains(") #10 {"), "expected 32,32 attr #10 on {target}");
                assert!(ir.contains("\"amdgpu-flat-work-group-size\"=\"32,32\""));
                assert!(fn_ir.contains("@llvm.amdgcn.ballot.i32("));
                assert!(fn_ir.contains("@llvm.ctpop.i32("));
            }
            assert!(!fn_ir.contains("s.barrier"), "single-wave kernel must use 0 barriers");
            assert!(fn_ir.contains("load <4 x i32>, ptr addrspace(1)"));
            assert!(fn_ir.contains("store <4 x i32>"));

            // Structural IR check: balanced braces, unique labels, valid phi preds, declared intrinsics.
            assert_eq!(fn_ir.matches('{').count(), fn_ir.matches('}').count());
            let mut labels = std::collections::HashSet::new();
            for line in fn_ir.lines() {
                if let Some(lbl) = line.strip_suffix(':') {
                    if !lbl.starts_with(' ') && !lbl.starts_with('\t') {
                        assert!(labels.insert(lbl), "duplicate label {lbl} on {target}");
                    }
                }
            }
            for line in fn_ir.lines() {
                let t = line.trim();
                if t.contains("= phi ") {
                    let mut rest = t;
                    while let Some(pos) = rest.find(", %") {
                        let after = &rest[pos + 3..];
                        let end_lbl = after.find([' ', ']']).unwrap_or(after.len());
                        let pred = &after[..end_lbl];
                        assert!(labels.contains(pred), "missing phi pred %{pred} in `{t}` on {target}");
                        rest = &after[end_lbl..];
                    }
                }
            }
            let mut scan = fn_ir;
            while let Some(pos) = scan.find("@llvm.") {
                let after = &scan[pos..];
                let name_end = after.find('(').expect("intrinsic call paren");
                let intr = &after[..name_end];
                assert!(
                    ir.contains(&format!(" {intr}(")),
                    "undeclared intrinsic {intr} in module for {target}"
                );
                scan = &after[name_end..];
            }
        }
    }

    #[test]
    fn unary_gated_mmq_d4_and_rms_norm_f32_w64_ir_and_pack_validate() {
        let ka_ug = pack_ggml_unary_gated_mmq_d4_kernargs(
            0x1000, 0x2000, 0x3000, 0x4000, 1024, 512, 1024, 1024, 1024, 1024,
        );
        assert_eq!(ka_ug.len(), 64);
        assert_eq!(u64::from_le_bytes(ka_ug[0..8].try_into().unwrap()), 0x1000);
        assert_eq!(u64::from_le_bytes(ka_ug[24..32].try_into().unwrap()), 0x4000);
        assert_eq!(u32::from_le_bytes(ka_ug[32..36].try_into().unwrap()), 1024);
        assert_eq!(u32::from_le_bytes(ka_ug[36..40].try_into().unwrap()), 512);

        let ka_rn = pack_ggml_rms_norm_f32_w64_kernargs(
            0x1000, 0x2000, 0x3000, 0, 128, 2048, 0, 0, 0, 0, 128, 16, 512, 1e-6, 0.25, 1,
        );
        assert_eq!(ka_rn.len(), 112);
        assert_eq!(u32::from_le_bytes(ka_rn[80..84].try_into().unwrap()), 128);
        assert_eq!(u32::from_le_bytes(ka_rn[84..88].try_into().unwrap()), 16);
        assert_eq!(u32::from_le_bytes(ka_rn[88..92].try_into().unwrap()), 512);
        assert_eq!(
            f32::from_le_bytes(ka_rn[92..96].try_into().unwrap()),
            1.0f32 / 128.0f32
        );
        assert_eq!(u32::from_le_bytes(ka_rn[104..108].try_into().unwrap()), 1);

        let extract_fn = |ir: &str, name: &str| -> String {
            let needle = format!("define amdgpu_kernel void @{name}(");
            let start = ir.find(&needle).unwrap_or_else(|| panic!("missing @{name}"));
            let tail = &ir[start..];
            let end = tail.find("\n}\n").unwrap_or_else(|| panic!("unterminated @{name}"));
            tail[..end + 3].to_owned()
        };

        for target in [
            IsaTarget::Gfx942,
            IsaTarget::Gfx950,
            IsaTarget::Gfx1100,
            IsaTarget::Gfx1200,
        ] {
            let ir = crate::q4_gemv::emit_q4_gemv_module_llvm_ir(target);
            assert!(
                ir.contains("declare float @llvm.amdgcn.rsq.f32(float)"),
                "missing rsq.f32 intrinsic declaration on {target}"
            );
            let qd4_fn = extract_fn(&ir, GGML_QUANTIZE_MMQ_Q8_1_D4_KERNEL_NAME);
            assert!(
                !qd4_fn.contains("fdiv float"),
                "quantize_mmq_q8_1_d4 must not emit software fdiv on {target}"
            );
            assert!(
                qd4_fn.contains("@llvm.amdgcn.rcp.f32"),
                "quantize_mmq_q8_1_d4 must use rcp.f32 on {target}"
            );

            let ug_meta = unary_gated_mmq_d4_kernel_metadata(target);
            assert_eq!(ug_meta.kernarg_segment_size, 64);
            assert_eq!(ug_meta.group_segment_fixed_size, 0);
            assert_eq!(ug_meta.max_flat_workgroup_size, 128);
            let ug_fn = extract_fn(&ir, GGML_UNARY_GATED_MMQ_D4_KERNEL_NAME);
            assert!(!ug_fn.contains("fdiv float"), "unary_gated_mmq_d4 must have 0 fdiv on {target}");
            assert!(ug_fn.contains("@llvm.exp2.f32") && ug_fn.contains("@llvm.amdgcn.rcp.f32"));
            assert!(
                ug_fn.contains("@llvm.amdgcn.ds.swizzle(i32 %qd_i32, i32 8223)")
                    && ug_fn.contains("@llvm.amdgcn.ds.swizzle(i32 %qd_i32, i32 16415)")
                    && ug_fn.contains("@llvm.amdgcn.ds.swizzle(i32 %d_sw8, i32 16415)")
                    && ug_fn.contains("store <4 x float> %dv3, ptr addrspace(1) %dp, align 16"),
                "unary_gated_mmq_d4 must coalesce d4 stores via 3-swizzle vec4 on {target}"
            );

            let rn_meta = rms_norm_f32_w64_kernel_metadata(target);
            assert_eq!(rn_meta.kernarg_segment_size, 112);
            assert_eq!(rn_meta.group_segment_fixed_size, 0);
            assert_eq!(rn_meta.max_flat_workgroup_size, target.native_wave_size());
            let rn_fn = extract_fn(&ir, GGML_RMS_NORM_F32_W64_KERNEL_NAME);
            assert!(!rn_fn.contains("fdiv float"), "rms_norm_f32_w64 must have 0 fdiv on {target}");
            assert!(rn_fn.contains("@llvm.amdgcn.rsq.f32"));
            assert!(!rn_fn.contains("s.barrier"), "rms_norm_f32_w64 must be barrier-free on {target}");
        }

        // Verify unary_gated_mmq_d4 tail/full SiLU+D4 math against scalar reference.
        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        let mut next_f32 = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((seed >> 40) as u32) as f32 / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * 5.0
        };
        for n_cols in [129usize, 130, 131, 640] {
            let nrows = 3usize;
            let ne0 = n_cols.div_ceil(128) * 128;
            let x: Vec<f32> = (0..nrows * n_cols).map(|_| next_f32()).collect();
            let g: Vec<f32> = (0..nrows * n_cols).map(|_| next_f32()).collect();
            let dst: Vec<f32> = x
                .iter()
                .zip(g.iter())
                .map(|(&xv, &gv)| (xv / (1.0f32 + (-xv).exp())) * gv)
                .collect();
            let dst_fast: Vec<f32> = x
                .iter()
                .zip(g.iter())
                .map(|(&xv, &gv)| (xv * (1.0f32 / (1.0f32 + (-xv * std::f32::consts::LOG2_E).exp2()))) * gv)
                .collect();
            let max_f32_diff = dst
                .iter()
                .zip(dst_fast.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_f32_diff < 1e-5, "silu diff {max_f32_diff} for n_cols={n_cols}");
            let r = ref_quantize_mmq_q8_1_d4(
                &dst,
                None,
                n_cols as i64,
                n_cols as i64,
                0,
                0,
                ne0 as i64,
                nrows as u32,
                1,
                1,
            );
            let s = sim_quantize_mmq_q8_1_d4(
                &dst_fast,
                None,
                n_cols as i64,
                n_cols as i64,
                0,
                0,
                ne0 as i64,
                nrows as u32,
                1,
                1,
            );
            assert_eq!(r.len(), s.len());
            for ib in 0..(r.len() / 144) {
                let base = ib * 144;
                for sub in 0..4 {
                    let dr = f32::from_le_bytes(r[base + sub * 4..base + sub * 4 + 4].try_into().unwrap());
                    let ds = f32::from_le_bytes(s[base + sub * 4..base + sub * 4 + 4].try_into().unwrap());
                    assert!((dr - ds).abs() <= 1e-5 + 1e-5 * dr.abs());
                }
            }
        }
    }

    #[test]
    fn unary_silu_add_f32_metadata_pack_ir_and_validate() {
        let ka = pack_ggml_unary_silu_add_f32_kernargs(
            0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 8192, 7,
        );
        assert_eq!(ka.len(), GGML_UNARY_SILU_ADD_F32_KERNARG_BYTES as usize);
        assert_eq!(u64::from_le_bytes(ka[0..8].try_into().unwrap()), 0x1000);
        assert_eq!(u64::from_le_bytes(ka[8..16].try_into().unwrap()), 0x2000);
        assert_eq!(u64::from_le_bytes(ka[16..24].try_into().unwrap()), 0x3000);
        assert_eq!(u64::from_le_bytes(ka[24..32].try_into().unwrap()), 0x4000);
        assert_eq!(u64::from_le_bytes(ka[32..40].try_into().unwrap()), 0x5000);
        assert_eq!(u32::from_le_bytes(ka[40..44].try_into().unwrap()), 8192);
        assert_eq!(u32::from_le_bytes(ka[44..48].try_into().unwrap()), 7);

        for target in [
            IsaTarget::Gfx942,
            IsaTarget::Gfx950,
            IsaTarget::Gfx1100,
            IsaTarget::Gfx1200,
        ] {
            let meta = unary_silu_add_f32_kernel_metadata(target);
            assert_eq!(meta.name, GGML_UNARY_SILU_ADD_F32_KERNEL_NAME);
            assert_eq!(meta.kernarg_segment_size, 48);
            assert_eq!(meta.group_segment_fixed_size, 0);
            assert_eq!(meta.max_flat_workgroup_size, 256);

            let ir = crate::q4_gemv::emit_q4_gemv_module_llvm_ir(target);
            let marker = format!("define amdgpu_kernel void @{GGML_UNARY_SILU_ADD_F32_KERNEL_NAME}(");
            let start = ir.find(&marker).expect("missing unary_silu_add_f32 def");
            let rest = &ir[start..];
            let end = rest.find("\n}\n").expect("closing brace");
            let fn_ir = &rest[..end + 2];
            assert!(fn_ir.contains("@llvm.amdgcn.rcp.f32("));
            assert!(fn_ir.contains("@llvm.exp2.f32("));
            assert!(fn_ir.contains("load <4 x float>, ptr addrspace(1) %v4_xp, align 16"));
            assert!(!fn_ir.contains("fdiv float"));
            assert!(!fn_ir.contains("s.barrier"));
            assert!(!fn_ir.contains("noalias"));
            crate::ir::validate_llvm_ir(&ir)
                .unwrap_or_else(|e| panic!("{target} IR invalid: {e}"));
        }
    }

    #[test]
    fn unary_silu_q8_1_metadata_pack_and_ir_validate() {
        let ka = pack_ggml_unary_silu_q8_1_kernargs(0x1000, 0x2000, 0x3000, 512, 4, 512, 16);
        assert_eq!(ka.len(), GGML_UNARY_SILU_Q8_1_KERNARG_BYTES as usize);
        assert_eq!(u64::from_le_bytes(ka[0..8].try_into().unwrap()), 0x1000);
        assert_eq!(u64::from_le_bytes(ka[8..16].try_into().unwrap()), 0x2000);
        assert_eq!(u64::from_le_bytes(ka[16..24].try_into().unwrap()), 0x3000);
        assert_eq!(u32::from_le_bytes(ka[24..28].try_into().unwrap()), 512);
        assert_eq!(u32::from_le_bytes(ka[28..32].try_into().unwrap()), 4);
        assert_eq!(u32::from_le_bytes(ka[32..36].try_into().unwrap()), 512);
        assert_eq!(u32::from_le_bytes(ka[36..40].try_into().unwrap()), 16);

        for target in [
            IsaTarget::Gfx942,
            IsaTarget::Gfx950,
            IsaTarget::Gfx1100,
            IsaTarget::Gfx1200,
        ] {
            let meta = unary_silu_q8_1_kernel_metadata(target);
            assert_eq!(meta.name, GGML_UNARY_SILU_Q8_1_KERNEL_NAME);
            assert_eq!(meta.kernarg_segment_size, 48);
            assert_eq!(meta.group_segment_fixed_size, 0);
            assert_eq!(meta.max_flat_workgroup_size, 256);

            let ir = crate::q4_gemv::emit_q4_gemv_module_llvm_ir(target);
            let marker = format!("define amdgpu_kernel void @{GGML_UNARY_SILU_Q8_1_KERNEL_NAME}(");
            let start = ir.find(&marker).expect("missing unary_silu_q8_1 def");
            let rest = &ir[start..];
            let end = rest.find("\n}\n").expect("closing brace");
            let fn_ir = &rest[..end + 2];
            assert!(fn_ir.contains(") #6 {"));
            assert!(fn_ir.contains("@llvm.amdgcn.rcp.f32("));
            assert!(fn_ir.contains("@llvm.exp2.f32("));
            assert!(fn_ir.contains("@llvm.amdgcn.ds.swizzle("));
            assert!(!fn_ir.contains("fdiv float"), "unary_silu_q8_1 must not use fdiv on {target}");
            assert!(!fn_ir.contains("s.barrier"), "unary_silu_q8_1 must be barrier-free on {target}");
            assert!(
                !fn_ir.contains("noalias readonly %x_ptr"),
                "x_ptr must allow in-place aliasing with dst_f32_ptr"
            );
            crate::ir::validate_llvm_ir(&ir)
                .unwrap_or_else(|e| panic!("{target} IR invalid: {e}"));
        }
    }

    #[test]
    fn quantize_q8_1_f32_metadata_pack_ir_and_cpu_reference() {
        let ka = pack_ggml_quantize_q8_1_f32_kernargs(0x1000, 0x2000, 640, 512, 8, 16);
        assert_eq!(ka.len(), GGML_QUANTIZE_Q8_1_F32_KERNARG_BYTES as usize);
        assert_eq!(u64::from_le_bytes(ka[0..8].try_into().unwrap()), 0x1000);
        assert_eq!(u64::from_le_bytes(ka[8..16].try_into().unwrap()), 0x2000);
        assert_eq!(u64::from_le_bytes(ka[16..24].try_into().unwrap()), 640);
        assert_eq!(u32::from_le_bytes(ka[24..28].try_into().unwrap()), 512);
        assert_eq!(u32::from_le_bytes(ka[28..32].try_into().unwrap()), 8);
        assert_eq!(u32::from_le_bytes(ka[32..36].try_into().unwrap()), 16);

        for target in [
            IsaTarget::Gfx942,
            IsaTarget::Gfx950,
            IsaTarget::Gfx1100,
            IsaTarget::Gfx1200,
        ] {
            let meta = quantize_q8_1_f32_kernel_metadata(target);
            assert_eq!(meta.name, GGML_QUANTIZE_Q8_1_F32_KERNEL_NAME);
            assert_eq!(meta.kernarg_segment_size, 40);
            assert_eq!(meta.group_segment_fixed_size, 0);
            assert_eq!(meta.max_flat_workgroup_size, 64);

            let ir = crate::q4_gemv::emit_q4_gemv_module_llvm_ir(target);
            let marker = format!("define amdgpu_kernel void @{GGML_QUANTIZE_Q8_1_F32_KERNEL_NAME}(");
            let start = ir.find(&marker).expect("missing quantize_q8_1_f32 def");
            let rest = &ir[start..];
            let end = rest.find("\n}\n").expect("closing brace");
            let fn_ir = &rest[..end + 2];
            assert!(fn_ir.contains(") #4 {"), "expected 64-thread attr #4 on {target}");
            assert!(fn_ir.contains("load <4 x float>"));
            assert!(fn_ir.contains("store i32 %qs_word"));
            assert!(fn_ir.contains("@llvm.amdgcn.rcp.f32("));
            assert!(fn_ir.contains("@llvm.amdgcn.ds.swizzle("));
            assert!(!fn_ir.contains("fdiv float"), "quantize_q8_1_f32 must not use fdiv on {target}");
            assert!(!fn_ir.contains("s.barrier"), "quantize_q8_1_f32 must be barrier-free on {target}");
            assert!(!fn_ir.contains("addrspace(3)"), "quantize_q8_1_f32 must use zero LDS on {target}");
            assert_eq!(fn_ir.matches("@llvm.amdgcn.ds.swizzle(").count(), 6);
            crate::ir::validate_llvm_ir(&ir)
                .unwrap_or_else(|e| panic!("{target} IR invalid: {e}"));
        }

        // Numerical CPU reference check: `rcp.f32` + 8-lane vec4 packing vs ggml `quantize_q8_1`.
        let f32_to_f16_bits = |val: f32| -> u16 {
            let bits = val.to_bits();
            let sign = ((bits >> 16) & 0x8000) as u16;
            let exp = ((bits >> 23) & 0xff) as i32;
            let mant = bits & 0x007f_ffff;
            if exp == 255 {
                return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
            }
            let h_exp = exp - 127 + 15;
            if h_exp >= 31 {
                return sign | 0x7c00;
            }
            if h_exp <= 0 {
                if h_exp < -10 {
                    return sign;
                }
                let m = (mant | 0x0080_0000) >> (1 - h_exp);
                let rounded = (m + 0x0000_1000) >> 13;
                return sign | (rounded as u16);
            }
            let h_mant = (mant + 0x0000_1000) >> 13;
            if h_mant == 0x0400 {
                sign | (((h_exp + 1) as u16) << 10)
            } else {
                sign | ((h_exp as u16) << 10) | (h_mant as u16)
            }
        };
        let n_cols = 64usize;
        let nrows = 3usize;
        let s01 = 96usize;
        let n_blks_row = 3usize; // includes 1 zero-padded trailing block per row
        let mut x = vec![0.0f32; nrows * s01];
        for r in 0..nrows {
            for c in 0..n_cols {
                // Row 1 is all zeros to exercise the amax == 0 branch.
                x[r * s01 + c] = if r == 1 {
                    0.0
                } else {
                    ((r * 13 + c * 7) as f32 * 0.137).sin() * (r as f32 + 0.5)
                };
            }
        }
        let mut sim = vec![0u8; nrows * n_blks_row * 36];
        let mut ref_out = vec![0u8; nrows * n_blks_row * 36];
        let inv_127 = 1.0f32 / 127.0f32;
        for r in 0..nrows {
            for blk in 0..n_blks_row {
                let mut lane_vals = [[0.0f32; 4]; 8];
                for (lane, lv) in lane_vals.iter_mut().enumerate() {
                    let col = blk * 32 + lane * 4;
                    if col < n_cols {
                        for (j, slot) in lv.iter_mut().enumerate() {
                            *slot = x[r * s01 + col + j];
                        }
                    }
                }
                let amax = lane_vals
                    .iter()
                    .flatten()
                    .fold(0.0f32, |m, &v| m.max(v.abs()));
                let qd = amax * inv_127;
                let qinv = if amax != 0.0 { (1.0f32 / amax) * 127.0 } else { 0.0 };
                let base = (r * n_blks_row + blk) * 36;
                let mut sum_sim = 0i32;
                for (lane, lv) in lane_vals.iter().enumerate() {
                    let mut word = 0u32;
                    for (j, &v) in lv.iter().enumerate() {
                        let q = (v * qinv).round() as i32;
                        sum_sim += q;
                        word |= ((q & 0xff) as u32) << (j * 8);
                    }
                    sim[base + 4 + lane * 4..base + 8 + lane * 4]
                        .copy_from_slice(&word.to_le_bytes());
                }
                let ds_sim = u32::from(f32_to_f16_bits(qd))
                    | (u32::from(f32_to_f16_bits(qd * sum_sim as f32)) << 16);
                sim[base..base + 4].copy_from_slice(&ds_sim.to_le_bytes());

                // ggml reference using exact fdiv.
                let d_ref = amax / 127.0f32;
                let mut sum_ref = 0i32;
                for (lane, lv) in lane_vals.iter().enumerate() {
                    for (j, &v) in lv.iter().enumerate() {
                        let q = if amax == 0.0 { 0 } else { (v / d_ref).round() as i32 };
                        sum_ref += q;
                        ref_out[base + 4 + lane * 4 + j] = (q as i8) as u8;
                    }
                }
                let ds_ref = u32::from(f32_to_f16_bits(d_ref))
                    | (u32::from(f32_to_f16_bits(d_ref * sum_ref as f32)) << 16);
                ref_out[base..base + 4].copy_from_slice(&ds_ref.to_le_bytes());

                assert_eq!(&sim[base + 4..base + 36], &ref_out[base + 4..base + 36]);
                assert_eq!(&sim[base..base + 4], &ref_out[base..base + 4]);
            }
        }
        // Zero row and padded trailing block must emit all zeros.
        for blk in 0..n_blks_row {
            let b = (n_blks_row + blk) * 36;
            assert!(sim[b..b + 36].iter().all(|&v| v == 0));
        }
        for r in 0..nrows {
            let b = (r * n_blks_row + 2) * 36;
            assert!(sim[b..b + 36].iter().all(|&v| v == 0));
        }
    }

    #[test]
    fn gdn_mma_d128_cdna_ir_structure_and_optimizations() {
        let verify_fn_cfg_and_ssa = |fn_ir: &str, name: &str, target: IsaTarget| {
            assert_eq!(fn_ir.matches('{').count(), fn_ir.matches('}').count());
            let mut defs = std::collections::HashSet::new();
            let mut blocks: Vec<(&str, Vec<&str>)> = Vec::new();
            let mut labels = std::collections::HashSet::new();
            // Collect parameter names (defined before first block).
            let header = fn_ir.lines().next().unwrap_or("");
            let mut hrest = header;
            while let Some(pos) = hrest.find('%') {
                let after = &hrest[pos + 1..];
                let end = after.find(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '.').unwrap_or(after.len());
                defs.insert(&after[..end]);
                hrest = &after[end..];
            }
            for line in fn_ir.lines().skip(1) {
                let raw = line.trim_end();
                if let Some(lbl) = raw.strip_suffix(':') {
                    if !lbl.starts_with(' ') && !lbl.starts_with('\t') {
                        assert!(labels.insert(lbl), "duplicate label {lbl} in {name} on {target}");
                        blocks.push((lbl, Vec::new()));
                        continue;
                    }
                }
                let t = raw.trim();
                if t.is_empty() || t == "}" || t.starts_with(';') {
                    continue;
                }
                if let Some((_, body)) = blocks.last_mut() {
                    body.push(t);
                }
            }
            // Build exact predecessor map from br / switch terminators.
            let mut preds: std::collections::HashMap<&str, std::collections::HashSet<&str>> =
                labels.iter().map(|&l| (l, std::collections::HashSet::new())).collect();
            for (blk, body) in &blocks {
                let term = *body.last().unwrap_or_else(|| panic!("empty block {blk} in {name}"));
                if term.starts_with("br ") || term.starts_with("switch ") {
                    let mut rest = term;
                    while let Some(pos) = rest.find("label %") {
                        let after = &rest[pos + 7..];
                        let end = after.find(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '.').unwrap_or(after.len());
                        let dst = &after[..end];
                        assert!(labels.contains(dst), "branch to missing label %{dst} from {blk} in {name}");
                        preds.get_mut(dst).unwrap().insert(*blk);
                        rest = &after[end..];
                    }
                } else {
                    assert!(term == "ret void", "unexpected terminator `{term}` in {blk} of {name}");
                }
                // Check SSA def uniqueness (no duplicate %name or %name colliding with label).
                for line in body {
                    if line.starts_with('%') {
                        if let Some((lhs, _)) = line.split_once(" = ") {
                            let vname = lhs.trim_start_matches('%');
                            assert!(!labels.contains(vname), "SSA %{vname} collides with label in {name}");
                            assert!(defs.insert(vname), "duplicate SSA %{vname} in {name} on {target}");
                        }
                    }
                }
            }
            // Verify every phi has EXACTLY the block's predecessor set (and appears before non-phi).
            for (blk, body) in &blocks {
                let expected = &preds[blk];
                let mut seen_non_phi = false;
                for line in body {
                    if line.contains(" = phi ") {
                        assert!(!seen_non_phi, "phi after non-phi in {blk} of {name}: `{line}`");
                        let mut got = std::collections::HashSet::new();
                        let mut r = *line;
                        while let Some(pos) = r.find(", %") {
                            let after = &r[pos + 3..];
                            let end = after.find([' ', ']']).unwrap_or(after.len());
                            let p = &after[..end];
                            assert!(got.insert(p), "duplicate phi pred %{p} in {blk} of {name}");
                            r = &after[end..];
                        }
                        assert_eq!(
                            &got, expected,
                            "phi pred mismatch in {blk} of {name} on {target}: got={got:?} expected={expected:?}"
                        );
                    } else {
                        seen_non_phi = true;
                    }
                }
            }
        };

        for target in [IsaTarget::Gfx942, IsaTarget::Gfx950] {
            let ir = crate::q4_gemv::emit_q4_gemv_module_llvm_ir(target);
            for kname in [
                GGML_GDN_MMA_D128_KERNEL_NAME,
                GGML_QUANTIZE_MMQ_Q8_1_D4_KERNEL_NAME,
                GGML_UNARY_GATED_SIGMOID_Q8_1_KERNEL_NAME,
            ] {
                let marker = format!("define amdgpu_kernel void @{kname}(");
                let start = ir.find(&marker).unwrap_or_else(|| panic!("missing {kname}"));
                let rest = &ir[start..];
                let end = rest.find("\n}\n").expect("unterminated kernel");
                let fn_ir = &rest[..end + 2];
                verify_fn_cfg_and_ssa(fn_ir, kname, target);
            }

            let marker = format!("define amdgpu_kernel void @{GGML_GDN_MMA_D128_KERNEL_NAME}(");
            let start = ir.find(&marker).expect("missing gdn_mma kernel");
            let rest = &ir[start..];
            let end = rest.find("\n}\n").expect("unterminated gdn_mma kernel");
            let fn_ir = &rest[..end + 2];

            // 1. Uniform step1_qk fast-path issues all 4 <4 x float> align 16 loads together.
            assert!(fn_ir.contains("step1_qk_fast:"));
            assert!(fn_ir.contains("%q0_fv = load <4 x float>, ptr addrspace(1) %qp0_f, align 16"));
            assert!(fn_ir.contains("%k0_fv = load <4 x float>, ptr addrspace(1) %kp0_f, align 16"));
            assert!(fn_ir.contains("%q1_fv = load <4 x float>, ptr addrspace(1) %qp1_f, align 16"));
            assert!(fn_ir.contains("%k1_fv = load <4 x float>, ptr addrspace(1) %kp1_f, align 16"));
            assert!(fn_ir.contains("step1_qk_slow_sca:"));

            // 2. step5_w1_o (O = base_out + P @ W + v_tmp + dst_ptr store) is decoupled AFTER step4_b4.
            let pos_b4 = fn_ir.find("step4_b4:").expect("missing step4_b4");
            let pos_w1_o = fn_ir.find("step5_w1_o:").expect("missing step5_w1_o");
            let pos_s5 = fn_ir.find("step5_update:").expect("missing step5_update");
            assert!(pos_b4 < pos_w1_o && pos_w1_o < pos_s5);
            assert!(fn_ir[pos_w1_o..pos_s5].contains("store <4 x float> %s41_ov4, ptr addrspace(1) %s41_op, align 16"));

            // 3. Next-chunk prefetch occurs before chunk_latch and skips step1_qk on hit.
            let pos_pref = fn_ir.find("s5_pref_qk:").expect("missing s5_pref_qk");
            let pos_latch = fn_ir.find("chunk_latch:").expect("missing chunk_latch");
            assert!(pos_s5 < pos_pref && pos_pref < pos_latch);
            assert!(fn_ir.contains("br i1 %has_pref, label %step1_mfma, label %step1_qk"));
        }
    }

    #[test]
    fn unary_gated_sigmoid_q8_1_f32_metadata_pack_ir_and_cpu_reference() {
        let ka = pack_ggml_unary_gated_sigmoid_q8_1_kernargs(
            0x1000, 0x2000, 0x3000, 0x4000, 512, 8, 512, 512, 512, 16,
        );
        assert_eq!(ka.len(), GGML_UNARY_GATED_SIGMOID_Q8_1_KERNARG_BYTES as usize);
        assert_eq!(u64::from_le_bytes(ka[0..8].try_into().unwrap()), 0x1000);
        assert_eq!(u64::from_le_bytes(ka[8..16].try_into().unwrap()), 0x2000);
        assert_eq!(u64::from_le_bytes(ka[16..24].try_into().unwrap()), 0x3000);
        assert_eq!(u64::from_le_bytes(ka[24..32].try_into().unwrap()), 0x4000);
        assert_eq!(u32::from_le_bytes(ka[32..36].try_into().unwrap()), 512);
        assert_eq!(u32::from_le_bytes(ka[36..40].try_into().unwrap()), 8);
        assert_eq!(u32::from_le_bytes(ka[48..52].try_into().unwrap()), 512);
        assert_eq!(u32::from_le_bytes(ka[52..56].try_into().unwrap()), 16);

        for target in [
            IsaTarget::Gfx942,
            IsaTarget::Gfx950,
            IsaTarget::Gfx1100,
            IsaTarget::Gfx1200,
        ] {
            let meta = unary_gated_sigmoid_q8_1_kernel_metadata(target);
            assert_eq!(meta.name, GGML_UNARY_GATED_SIGMOID_Q8_1_KERNEL_NAME);
            assert_eq!(meta.kernarg_segment_size, 64);
            assert_eq!(meta.group_segment_fixed_size, 0);
            assert_eq!(meta.private_segment_fixed_size, 0);
            assert_eq!(meta.max_flat_workgroup_size, 128);
            assert_eq!(meta.wavefront_size, target.native_wave_size());

            let ir = crate::q4_gemv::emit_q4_gemv_module_llvm_ir(target);
            let marker = format!(
                "define amdgpu_kernel void @{GGML_UNARY_GATED_SIGMOID_Q8_1_KERNEL_NAME}("
            );
            let start = ir.find(&marker).unwrap_or_else(|| panic!("missing kernel on {target}"));
            let rest = &ir[start..];
            let end = rest.find("\n}\n").expect("unterminated kernel");
            let fn_ir = &rest[..end + 2];

            assert!(fn_ir.contains(") #5 {"), "expected attr #5 (128 threads) on {target}");
            assert!(fn_ir.contains("label %calc"), "expected %calc label on {target}");
            assert!(!fn_ir.contains("addrspace(3)"), "must use 0 B LDS on {target}");
            assert!(!fn_ir.contains("s.barrier"), "must use 0 barriers on {target}");
            assert!(!fn_ir.contains("fdiv "), "must have 0 software fdiv on {target}");
            assert!(fn_ir.contains("@llvm.exp2.f32") && fn_ir.contains("@llvm.amdgcn.rcp.f32"));
            assert!(fn_ir.contains("ds.swizzle(i32 %ugs_mx_ri_4, i32 4127)"));
            assert!(fn_ir.contains("ds.swizzle(i32 %ugs_ss_4, i32 2079)"));
            assert!(fn_ir.contains("store i32 %qs_word, ptr addrspace(1) %qp, align 4"));

            assert_eq!(fn_ir.matches('{').count(), fn_ir.matches('}').count());
            let mut labels = std::collections::HashSet::new();
            for line in fn_ir.lines() {
                if let Some(lbl) = line.strip_suffix(':') {
                    if !lbl.starts_with(' ') && !lbl.starts_with('\t') {
                        assert!(labels.insert(lbl), "duplicate label {lbl} on {target}");
                    }
                }
            }
            for line in fn_ir.lines() {
                let t = line.trim();
                if t.contains("= phi ") {
                    let mut r = t;
                    while let Some(pos) = r.find(", %") {
                        let after = &r[pos + 3..];
                        let end_lbl = after.find([' ', ']']).unwrap_or(after.len());
                        let pred = &after[..end_lbl];
                        assert!(labels.contains(pred), "missing phi pred %{pred} in `{t}` on {target}");
                        r = &after[end_lbl..];
                    }
                }
            }
        }

        // Verify numerical accuracy & block_q8_1 byte layout for tg128 (512x8) and tail (131x3).
        let f32_to_f16_bits = |x: f32| -> u16 {
            let bits = x.to_bits();
            let sign = ((bits >> 16) & 0x8000) as u16;
            let exp = ((bits >> 23) & 0xff) as i32;
            let mant = bits & 0x7f_ffff;
            if exp == 0xff {
                return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
            }
            let e = exp - 127 + 15;
            if e >= 31 {
                sign | 0x7c00
            } else if e <= 0 {
                sign
            } else {
                let h = (e as u32) << 10 | (mant >> 13);
                let round_bit = (mant >> 12) & 1;
                let sticky = if (mant & 0xfff) != 0 { 1 } else { 0 };
                let inc = if round_bit != 0 && (sticky != 0 || (h & 1) != 0) { 1 } else { 0 };
                sign | (h as u16).wrapping_add(inc)
            }
        };
        let mut seed = 0xCAFE_BABE_1234_5678u64;
        let mut next_f32 = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((seed >> 40) as u32) as f32 / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * 6.0
        };
        let inv_127 = 1.0f32 / 127.0f32;
        for (n_cols, nrows, kx_padded) in [(512usize, 8usize, 512usize), (131, 3, 160)] {
            let n_blks_row = kx_padded / 32;
            let x: Vec<f32> = (0..nrows * n_cols).map(|_| next_f32()).collect();
            let mut g: Vec<f32> = (0..nrows * n_cols).map(|_| next_f32()).collect();
            // Force one zero row to test amax == 0 path.
            for v in &mut g[(nrows - 1) * n_cols..nrows * n_cols] {
                *v = 0.0;
            }
            let mut max_f32_diff = 0.0f32;
            for r in 0..nrows {
                for blk in 0..n_blks_row {
                    let mut sim_vals = [0.0f32; 32];
                    let mut ref_vals = [0.0f32; 32];
                    for k in 0..32 {
                        let col = blk * 32 + k;
                        if col < n_cols {
                            let xv = x[r * n_cols + col];
                            let gv = g[r * n_cols + col];
                            let sv_fast = (1.0f32 / (1.0f32 + (-xv * std::f32::consts::LOG2_E).exp2())) * gv;
                            let sv_ref = (1.0f32 / (1.0f32 + (-xv).exp())) * gv;
                            sim_vals[k] = sv_fast;
                            ref_vals[k] = sv_ref;
                            max_f32_diff = max_f32_diff.max((sv_fast - sv_ref).abs());
                        }
                    }
                    let amax_s = sim_vals.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                    let amax_r = ref_vals.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                    let qd_s = amax_s * inv_127;
                    let qd_r = amax_r / 127.0f32;
                    let qinv_s = if amax_s != 0.0 { 127.0f32 * (1.0f32 / amax_s) } else { 0.0 };
                    let mut sum_s = 0i32;
                    let mut sum_r = 0i32;
                    for k in 0..32 {
                        let qs = (sim_vals[k] * qinv_s).round().clamp(-127.0, 127.0) as i32;
                        let qr = if amax_r == 0.0 { 0 } else { (ref_vals[k] / qd_r).round() as i32 };
                        assert!((qs - qr).abs() <= 1, "q8 diff {qs} vs {qr} at ({r},{blk},{k})");
                        sum_s += qs;
                        sum_r += qr;
                    }
                    let ds_s = f32_to_f16_bits(qd_s);
                    let ds_r = f32_to_f16_bits(qd_r);
                    let ss_s = f32_to_f16_bits(qd_s * sum_s as f32);
                    let ss_r = f32_to_f16_bits(qd_r * sum_r as f32);
                    assert!((ds_s as i32 - ds_r as i32).abs() <= 1);
                    assert!((ss_s as i32 - ss_r as i32).abs() <= 2);
                }
            }
            assert!(max_f32_diff < 1e-5, "sigmoid*g diff too large: {max_f32_diff}");
        }
    }

    fn v36_f32_to_f16_bits(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32;
        let mant = bits & 0x7FFFFF;
        if exp == 0xFF {
            sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 }
        } else if exp > 142 {
            sign | 0x7C00
        } else if exp <= 112 {
            let shift = 113 - exp;
            if shift > 24 {
                sign
            } else {
                let m = (mant | 0x800000) >> shift;
                sign | (m as u16)
            }
        } else {
            let h = ((exp - 112) << 10) | (mant >> 13) as i32;
            let rem = mant & 0x1FFF;
            let round_bit = rem & 0x1000;
            let sticky = rem & 0x0FFF;
            let inc = if round_bit != 0 && (sticky != 0 || (h & 1) != 0) {
                1
            } else {
                0
            };
            sign | (h as u16).wrapping_add(inc)
        }
    }

    #[test]
    fn hybrid_ops_v36_metadata_and_llvm_ir_validate_all_targets() {
        assert_eq!(HYBRID_OPS_KERNEL_COUNT, 27);
        assert_eq!(HYBRID_OPS_V36_EXTRA_KERNEL_COUNT, 4);

        for target in [
            IsaTarget::Gfx942,
            IsaTarget::Gfx1201,
            IsaTarget::Gfx1100,
            IsaTarget::Gfx1030,
        ] {
            let mut all_metas = Vec::new();
            append_hybrid_ops_metadata(target, &mut all_metas);
            assert_eq!(all_metas.len(), HYBRID_OPS_KERNEL_COUNT);
            let metas = &all_metas[all_metas.len() - HYBRID_OPS_V36_EXTRA_KERNEL_COUNT..];
            assert_eq!(metas[0].name, GGML_DSV4_HC_PRE_Q8_1_W64_KERNEL_NAME);
            assert_eq!(metas[0].kernarg_segment_size, GGML_DSV4_HC_PRE_Q8_1_W64_KERNARG_BYTES);
            assert_eq!(metas[0].group_segment_fixed_size, 0);
            assert_eq!(metas[1].name, GGML_MOE_COMBINE_HC_POST_W64_KERNEL_NAME);
            assert_eq!(metas[1].kernarg_segment_size, GGML_MOE_COMBINE_HC_POST_W64_KERNARG_BYTES);
            assert_eq!(metas[1].group_segment_fixed_size, 0);
            assert_eq!(metas[2].name, GGML_SSM_CONV_STATE_NT1_W64_KERNEL_NAME);
            assert_eq!(metas[2].kernarg_segment_size, GGML_SSM_CONV_STATE_NT1_W64_KERNARG_BYTES);
            assert_eq!(metas[2].group_segment_fixed_size, 0);
            assert_eq!(metas[3].name, GGML_TOPK_QSA_W64_KERNEL_NAME);
            assert_eq!(metas[3].kernarg_segment_size, GGML_TOPK_QSA_W64_KERNARG_BYTES);
            let expected_lds = if target.is_cdna() {
                GGML_TOPK_QSA_W64_LDS_BYTES
            } else {
                GGML_TOPK_QSA_W64_LDS_BYTES + 16
            };
            assert_eq!(metas[3].group_segment_fixed_size, expected_lds);

            let full_ir = crate::q4_gemv::emit_q4_gemv_module_llvm_ir(target);
            crate::ir::validate_llvm_ir(&full_ir)
                .unwrap_or_else(|e| panic!("v36 LLVM IR invalid on {target}: {e}"));

            let start = full_ir
                .find(&format!("define amdgpu_kernel void @{GGML_DSV4_HC_PRE_Q8_1_W64_KERNEL_NAME}("))
                .expect("v36 kernels present in q4_gemv IR");
            let end = full_ir[start..]
                .find("attributes #0 = ")
                .map(|off| start + off)
                .expect("attributes #0 marker in q4_gemv IR");
            let v36_ir = &full_ir[start..end];

            // Check no software fdiv and expected intrinsics per kernel.
            assert!(!v36_ir.contains("fdiv float"), "v36 kernels must avoid fdiv on {target}");
            assert!(v36_ir.contains("@llvm.amdgcn.rcp.f32"));
            assert!(v36_ir.contains("@llvm.exp2.f32"));
            assert!(!v36_ir.contains("llvm.cttz"), "cttz is not declared in q4_gemv module");
            assert!(!v36_ir.contains("llvm.umin.i32"), "umin.i32 is not declared in q4_gemv module");
        }
    }

    #[test]
    fn moe_weighted_reduction_parsers_and_decoders_match_both_abis() {
        // b13146: 5-arg non-template F32 kernel.
        let sym_5 = "_Z26moe_weighted_reduction_f32PKfS0_Pfxi";
        let meta_5 = KernelMetadata {
            symbol: sym_5.to_owned(),
            name: sym_5.to_owned(),
            kernarg_segment_size: 36,
            group_segment_fixed_size: 0,
            private_segment_fixed_size: 0,
            wavefront_size: 32,
            max_flat_workgroup_size: 256,
            args: vec![
                ptr_arg("experts", 0),
                ptr_arg("weights", 8),
                ptr_arg("dst", 16),
                i64_arg("n_embd", 24),
                val32_arg("n_expert_used", 32),
            ],
        };
        let parsed_5 = parse_ggml_moe_weighted_reduction_symbol(sym_5, &meta_5)
            .expect("parse 5-arg moe_weighted_reduction_f32");
        assert!(!parsed_5.has_expert_scale_arg);
        let mut ka_5 = [0u8; 36];
        ka_5[0..8].copy_from_slice(&0x1000_0000u64.to_le_bytes());
        ka_5[8..16].copy_from_slice(&0x2000_0000u64.to_le_bytes());
        ka_5[16..24].copy_from_slice(&0x3000_0000u64.to_le_bytes());
        ka_5[24..32].copy_from_slice(&2048i64.to_le_bytes());
        ka_5[32..36].copy_from_slice(&8i32.to_le_bytes());
        let dec_5 = decode_ggml_moe_weighted_reduction_launch(parsed_5, &meta_5, [3, 8, 1], &ka_5)
            .expect("decode 5-arg");
        assert_eq!(dec_5.n_tokens, 3);
        assert_eq!(dec_5.n_vec4, 512);
        assert_eq!(dec_5.n_expert_used, 8);
        assert_eq!(dec_5.expert_scale_ptr, 0);
        assert_eq!(dec_5.grid_dim, [8, 3, 1]);
        assert_eq!(dec_5.block_dim, [64, 1, 1]);
        let flags_5 = read_le_u32(&dec_5.kernarg, 136).unwrap();
        assert_eq!(flags_5, GGML_MOE_COMBINE_FLAG_WRITE_COMB_DST);

        // b13603+: 6-arg template `<float>` kernel.
        let sym_6 = "_Z22moe_weighted_reductionIfEvPKT_PKfS3_PS0_xi";
        let meta_6 = KernelMetadata {
            symbol: sym_6.to_owned(),
            name: sym_6.to_owned(),
            kernarg_segment_size: 44,
            group_segment_fixed_size: 0,
            private_segment_fixed_size: 0,
            wavefront_size: 32,
            max_flat_workgroup_size: 256,
            args: vec![
                ptr_arg("experts", 0),
                ptr_arg("expert_scale", 8),
                ptr_arg("weights", 16),
                ptr_arg("dst", 24),
                i64_arg("n_embd", 32),
                val32_arg("n_expert_used", 40),
            ],
        };
        let parsed_6 = parse_ggml_moe_weighted_reduction_symbol(sym_6, &meta_6)
            .expect("parse 6-arg moe_weighted_reduction<float>");
        assert!(parsed_6.has_expert_scale_arg);
        let mut ka_6 = [0u8; 44];
        ka_6[0..8].copy_from_slice(&0x1000_0000u64.to_le_bytes());
        ka_6[8..16].copy_from_slice(&0x1800_0000u64.to_le_bytes());
        ka_6[16..24].copy_from_slice(&0x2000_0000u64.to_le_bytes());
        ka_6[24..32].copy_from_slice(&0x3000_0000u64.to_le_bytes());
        ka_6[32..40].copy_from_slice(&2048i64.to_le_bytes());
        ka_6[40..44].copy_from_slice(&8i32.to_le_bytes());
        let dec_6 = decode_ggml_moe_weighted_reduction_launch(parsed_6, &meta_6, [2, 8, 1], &ka_6)
            .expect("decode 6-arg");
        assert_eq!(dec_6.expert_scale_ptr, 0x1800_0000);
        let flags_6 = read_le_u32(&dec_6.kernarg, 136).unwrap();
        assert_eq!(
            flags_6,
            GGML_MOE_COMBINE_FLAG_WRITE_COMB_DST | GGML_MOE_COMBINE_FLAG_HAS_EXPERT_SCALE
        );

        // Reject BF16 instantiation.
        let sym_bf16 = "_Z22moe_weighted_reductionI13__nv_bfloat16EvPKT_PKfS4_PS0_xi";
        assert!(parse_ggml_moe_weighted_reduction_symbol(sym_bf16, &meta_6).is_none());
        // Reject unaligned n_embd.
        let mut bad_ka = ka_6;
        bad_ka[32..40].copy_from_slice(&2046i64.to_le_bytes());
        assert!(decode_ggml_moe_weighted_reduction_launch(parsed_6, &meta_6, [2, 8, 1], &bad_ka).is_none());
    }

    #[test]
    fn ssm_conv_state_parser_decoder_and_rejections() {
        let sym = "_Z14ssm_conv_stateIfLm128ELm4EEv24ggml_cuda_ssm_conv_stateIT_EPKfiPS1_iix";
        let meta = KernelMetadata {
            symbol: sym.to_owned(),
            name: sym.to_owned(),
            kernarg_segment_size: 152,
            group_segment_fixed_size: 0,
            private_segment_fixed_size: 0,
            wavefront_size: 32,
            max_flat_workgroup_size: 128,
            args: vec![
                KernelArgMetadata {
                    name: "args".to_owned(),
                    offset: 0,
                    size: 112,
                    value_kind: ValueKind::ByValue,
                },
                ptr_arg("w_ptr", 112),
                val32_arg("src1_nb1", 120),
                ptr_arg("dst", 128),
                val32_arg("dst_nb1", 136),
                val32_arg("dst_nb2", 140),
                i64_arg("n_t", 144),
            ],
        };
        let parsed = parse_ggml_ssm_conv_state_symbol(sym, &meta).expect("parse ssm_conv_state");
        assert_eq!(parsed.split_d_inner, 128);
        assert_eq!(parsed.d_conv, 4);

        let build_ka = |cols: u64, n_dst: i64, n_t: i64, state_sc: i64, store_sj: i64| -> [u8; 152] {
            let mut ka = [0u8; 152];
            ka[0..8].copy_from_slice(&0x1000_0000u64.to_le_bytes()); // state
            ka[8..16].copy_from_slice(&state_sc.to_le_bytes()); // state_sc
            ka[16..24].copy_from_slice(&1i64.to_le_bytes()); // state_sj
            ka[24..32].copy_from_slice(&24_576i64.to_le_bytes()); // state_ss
            ka[32..40].copy_from_slice(&cols.to_le_bytes()); // cols
            ka[40..48].copy_from_slice(&0i64.to_le_bytes()); // cols_ss
            ka[48..56].copy_from_slice(&0x2000_0000u64.to_le_bytes()); // x
            ka[56..64].copy_from_slice(&8192i64.to_le_bytes()); // x_st
            ka[64..72].copy_from_slice(&8192i64.to_le_bytes()); // x_ss
            ka[72..80].copy_from_slice(&0x1000_0000u64.to_le_bytes()); // store (in-place!)
            ka[80..88].copy_from_slice(&3i64.to_le_bytes()); // store_sc
            ka[88..96].copy_from_slice(&store_sj.to_le_bytes()); // store_sj
            ka[96..104].copy_from_slice(&24_576i64.to_le_bytes()); // store_ss
            ka[104..112].copy_from_slice(&n_dst.to_le_bytes()); // n_dst
            ka[112..120].copy_from_slice(&0x3000_0000u64.to_le_bytes()); // w_ptr
            ka[120..124].copy_from_slice(&16i32.to_le_bytes()); // src1_nb1
            ka[128..136].copy_from_slice(&0x4000_0000u64.to_le_bytes()); // dst
            ka[136..140].copy_from_slice(&32_768i32.to_le_bytes()); // dst_nb1
            ka[140..144].copy_from_slice(&32_768i32.to_le_bytes()); // dst_nb2
            ka[144..152].copy_from_slice(&n_t.to_le_bytes()); // n_t
            ka
        };

        let ok_ka = build_ka(0, 3, 1, 3, 1);
        let dec = decode_ggml_ssm_conv_state_launch(parsed, &meta, [2, 64, 1], [128, 1, 1], &ok_ka)
            .expect("decode valid nt1 ssm_conv_state");
        assert_eq!(dec.nr, 8192);
        assert_eq!(dec.n_s, 2);
        assert_eq!(dec.dst_nb2_elems, 8192);
        assert_eq!(dec.grid_dim, [128, 2, 1]);
        assert_eq!(dec.block_dim, [64, 1, 1]);
        assert_eq!(read_le_i32(&dec.kernarg, 72).unwrap(), 16);
        assert_eq!(read_le_u32(&dec.kernarg, 76).unwrap(), 8192);

        // Reject n_t != 1, cols != null, n_dst != 3, non-contiguous state/store strides.
        assert!(decode_ggml_ssm_conv_state_launch(parsed, &meta, [2, 64, 1], [128, 1, 1], &build_ka(0, 3, 2, 3, 1)).is_none());
        assert!(decode_ggml_ssm_conv_state_launch(parsed, &meta, [2, 64, 1], [128, 1, 1], &build_ka(0x5000, 3, 1, 3, 1)).is_none());
        assert!(decode_ggml_ssm_conv_state_launch(parsed, &meta, [2, 64, 1], [128, 1, 1], &build_ka(0, 2, 1, 3, 1)).is_none());
        assert!(decode_ggml_ssm_conv_state_launch(parsed, &meta, [2, 64, 1], [128, 1, 1], &build_ka(0, 3, 1, 4, 1)).is_none());
        assert!(decode_ggml_ssm_conv_state_launch(parsed, &meta, [2, 64, 1], [128, 1, 1], &build_ka(0, 3, 1, 3, 2)).is_none());

        // Exact b13603 2-template-arg symbol (`ssm_conv_state_f32<128, 4>`).
        let sym_b13603 = "_Z18ssm_conv_state_f32ILm128ELm4EEv24ggml_cuda_ssm_conv_statePKfiPfiil";
        let parsed_b13603 =
            parse_ggml_ssm_conv_state_symbol(sym_b13603, &meta).expect("parse b13603 ssm_conv_state_f32");
        assert_eq!(
            parsed_b13603,
            ParsedGgmlSsmConvStateSymbol {
                split_d_inner: 128,
                d_conv: 4,
            }
        );
        let dec_b13603 =
            decode_ggml_ssm_conv_state_launch(parsed_b13603, &meta, [1, 64, 1], [128, 1, 1], &ok_ka)
                .expect("decode b13603 ssm_conv_state_f32");
        assert_eq!(dec_b13603.grid_dim, [128, 1, 1]);
        assert_eq!(dec_b13603.nr, 8192);
    }

    #[test]
    fn cub_topk_chain_symbol_parsing_decoding_and_rejections() {
        let make_meta = |name: &str, sizes: &[u32]| -> KernelMetadata {
            let mut off = 0u32;
            let args = sizes
                .iter()
                .map(|&size| {
                    let align = if size >= 8 { 8 } else { 4.min(size) };
                    off = (off + align - 1) & !(align - 1);
                    let a = KernelArgMetadata {
                        name: String::new(),
                        offset: off,
                        size,
                        value_kind: if size == 8 {
                            ValueKind::GlobalBuffer
                        } else {
                            ValueKind::ByValue
                        },
                    };
                    off += size;
                    a
                })
                .collect();
            KernelMetadata {
                name: name.to_owned(),
                symbol: "k.kd".to_owned(),
                kernarg_segment_size: off,
                group_segment_fixed_size: 0,
                private_segment_fixed_size: 0,
                wavefront_size: 32,
                max_flat_workgroup_size: 512,
                args,
            }
        };
        let h_name = "_ZN3cub49_V_300403_SM_500_610_700_750_800_860_890_900_12006detail4topk25DeviceTopKHistogramKernelINS2_26policy_selector_from_typesIfEEPKfN4cuda3__416discard_iteratorENS9_17counting_iteratorIilLi0ELi0ELi0EEEPijjfNS2_16extract_bin_op_tIfLNS2_6selectE1ELi11ENS1_21identity_decomposer_tELb1EEEEEvT0_T1_T2_T3_PNS2_7CounterINS8_3std3__415iterator_traitsISI_vE10value_typeET4_T5_EEPSS_SS_ST_SS_T7_ib";
        let t_name = "_ZN3cub49_V_300403_SM_500_610_700_750_800_860_890_900_12006detail4topk16DeviceTopKKernelINS2_26policy_selector_from_typesIfEEPKfN4cuda3__416discard_iteratorENS9_17counting_iteratorIilLi0ELi0ELi0EEEPijjfNS2_16extract_bin_op_tIfLNS2_6selectE1ELi11ENS1_21identity_decomposer_tELb1EEENS2_24identify_candidates_op_tIfLSF_1ELi11ESG_Lb1EEEEEvT0_T1_T2_T3_PT6_PT4_SP_SR_PNS2_7CounterINS8_3std3__415iterator_traitsISK_vE10value_typeESQ_T5_EESR_SQ_SY_SQ_T7_T8_ib";
        let l_name = "_ZN3cub49_V_300403_SM_500_610_700_750_800_860_890_900_12006detail4topk26DeviceTopKLastFilterKernelINS2_26policy_selector_from_typesIfEEPKfN4cuda3__416discard_iteratorENS9_17counting_iteratorIilLi0ELi0ELi0EEEPijjfNS2_24identify_candidates_op_tIfLNS2_6selectE1ELi11ENS1_21identity_decomposer_tELb1EEEEEvT0_T1_T2_T3_PT6_PT4_PNS2_7CounterINS8_3std3__415iterator_traitsISI_vE10value_typeESO_T5_EESO_SW_SO_T7_i";
        let m0 = make_meta(h_name, &[8, 8, 4, 8, 8, 8, 4, 4, 4, 12, 4, 1]);
        let m1 = make_meta(t_name, &[8, 8, 4, 8, 8, 8, 8, 8, 8, 8, 4, 4, 4, 12, 16, 4, 1]);
        let m3 = make_meta(l_name, &[8, 8, 4, 8, 8, 8, 8, 4, 4, 4, 16, 4]);
        let wr_u64 = |buf: &mut [u8], m: &KernelMetadata, i: usize, v: u64| {
            let o = m.args[i].offset as usize;
            buf[o..o + 8].copy_from_slice(&v.to_le_bytes());
        };
        let wr_u32 = |buf: &mut [u8], m: &KernelMetadata, i: usize, v: u32| {
            let o = m.args[i].offset as usize;
            buf[o..o + 4].copy_from_slice(&v.to_le_bytes());
        };
        let build = |src: u64, dst: u64, base: u32, n: u32, k: u32| {
            let mut k0 = vec![0u8; m0.kernarg_segment_size as usize];
            wr_u64(&mut k0, &m0, 0, src);
            wr_u64(&mut k0, &m0, 3, dst);
            wr_u64(&mut k0, &m0, 4, 0x3000_0000);
            wr_u64(&mut k0, &m0, 5, 0x4000_0000);
            wr_u32(&mut k0, &m0, 6, n);
            wr_u32(&mut k0, &m0, 7, k);
            let mut k1 = vec![0u8; m1.kernarg_segment_size as usize];
            wr_u64(&mut k1, &m1, 0, src);
            wr_u32(&mut k1, &m1, 2, base);
            wr_u64(&mut k1, &m1, 3, dst);
            wr_u64(&mut k1, &m1, 8, 0x3000_0000);
            wr_u32(&mut k1, &m1, 10, n);
            wr_u32(&mut k1, &m1, 11, k);
            let mut k3 = vec![0u8; m3.kernarg_segment_size as usize];
            wr_u64(&mut k3, &m3, 0, src);
            wr_u32(&mut k3, &m3, 2, base);
            wr_u64(&mut k3, &m3, 3, dst);
            wr_u64(&mut k3, &m3, 6, 0x3000_0000);
            wr_u32(&mut k3, &m3, 7, n);
            wr_u32(&mut k3, &m3, 8, k);
            (k0, k1, k3)
        };
        let (k0, k1, k3) = build(0x1000_0000, 0x2000_0000, 0, 512, 64);
        let dec = decode_cub_topk_chain_launch(
            &m0, [1, 1, 1], [512, 1, 1], &k0,
            &m1, [1, 1, 1], [512, 1, 1], &k1,
            &m1, [1, 1, 1], [512, 1, 1], &k1,
            &m3, [1, 1, 1], [512, 1, 1], &k3,
        )
        .expect("decode valid cub topk chain");
        assert_eq!(dec.src_ptr, 0x1000_0000);
        assert_eq!(dec.dst_ptr, 0x2000_0000);
        assert_eq!(dec.n_pool, 512);
        assert_eq!(dec.k, 64);

        // Reject n_pool > 1024, non-zero counting_iterator offset, overlap, and grid != [1,1,1].
        let (bk0, bk1, bk3) = build(0x1000_0000, 0x2000_0000, 0, 2048, 64);
        assert!(decode_cub_topk_chain_launch(
            &m0, [1, 1, 1], [512, 1, 1], &bk0,
            &m1, [1, 1, 1], [512, 1, 1], &bk1,
            &m1, [1, 1, 1], [512, 1, 1], &bk1,
            &m3, [1, 1, 1], [512, 1, 1], &bk3,
        ).is_none());
        let (bk0, bk1, bk3) = build(0x1000_0000, 0x2000_0000, 1, 512, 64);
        assert!(decode_cub_topk_chain_launch(
            &m0, [1, 1, 1], [512, 1, 1], &bk0,
            &m1, [1, 1, 1], [512, 1, 1], &bk1,
            &m1, [1, 1, 1], [512, 1, 1], &bk1,
            &m3, [1, 1, 1], [512, 1, 1], &bk3,
        ).is_none());
        let (bk0, bk1, bk3) = build(0x1000_0000, 0x1000_0100, 0, 512, 64);
        assert!(decode_cub_topk_chain_launch(
            &m0, [1, 1, 1], [512, 1, 1], &bk0,
            &m1, [1, 1, 1], [512, 1, 1], &bk1,
            &m1, [1, 1, 1], [512, 1, 1], &bk1,
            &m3, [1, 1, 1], [512, 1, 1], &bk3,
        ).is_none());
        assert!(decode_cub_topk_chain_launch(
            &m0, [2, 1, 1], [512, 1, 1], &k0,
            &m1, [1, 1, 1], [512, 1, 1], &k1,
            &m1, [1, 1, 1], [512, 1, 1], &k1,
            &m3, [1, 1, 1], [512, 1, 1], &k3,
        ).is_none());
    }

    #[test]
    fn hybrid_ops_v36_cpu_reference_spot_checks() {
        let sig_fast = |x: f32| -> f32 {
            1.0f32 / (1.0f32 + (-x * core::f32::consts::LOG2_E).exp2())
        };
        let sig_ref = |x: f32| -> f32 { 1.0f32 / (1.0f32 + (-x).exp()) };

        // 1. dsv4_hc_pre_q8_1 reference check (256 floats = 8 Q8_1 blocks).
        let mut seed = 0x5A5A_1234_ABCD_EF01u64;
        let mut next_f32 = |amp: f32| -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((seed >> 40) as u32) as f32 / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * amp
        };
        let n_cols = 256usize;
        let x: Vec<f32> = (0..4 * n_cols).map(|_| next_f32(3.0)).collect();
        let w: Vec<f32> = (0..4 * n_cols).map(|_| next_f32(2.0)).collect();
        let scale = 0.5f32;
        let mut pre_fast = vec![0.0f32; n_cols];
        let mut pre_ref = vec![0.0f32; n_cols];
        for c in 0..n_cols {
            let mut af = 0.0f32;
            let mut ar = 0.0f32;
            for h in 0..4 {
                af += x[h * n_cols + c] * sig_fast(w[h * n_cols + c]);
                ar += x[h * n_cols + c] * sig_ref(w[h * n_cols + c]);
            }
            pre_fast[c] = scale * af;
            pre_ref[c] = scale * ar;
            assert!((pre_fast[c] - pre_ref[c]).abs() < 1e-5);
        }
        let inv_127 = f64::from_bits(0x3F80_2040_8000_0000) as f32;
        for blk in 0..(n_cols / 32) {
            let slice_f = &pre_fast[blk * 32..(blk + 1) * 32];
            let slice_r = &pre_ref[blk * 32..(blk + 1) * 32];
            let amax_f = slice_f.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let amax_r = slice_r.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let qd_f = amax_f * inv_127;
            let qd_r = amax_r / 127.0f32;
            let qinv_f = if amax_f != 0.0 { 127.0f32 * (1.0f32 / amax_f) } else { 0.0 };
            let mut sf = 0i32;
            let mut sr = 0i32;
            for k in 0..32 {
                let qf = (slice_f[k] * qinv_f).round() as i32;
                let qr = if amax_r == 0.0 { 0 } else { (slice_r[k] / qd_r).round() as i32 };
                assert!((qf - qr).abs() <= 1);
                sf += qf;
                sr += qr;
            }
            assert!((v36_f32_to_f16_bits(qd_f) as i32 - v36_f32_to_f16_bits(qd_r) as i32).abs() <= 1);
            assert!(
                (v36_f32_to_f16_bits(qd_f * sf as f32) as i32
                    - v36_f32_to_f16_bits(qd_r * sr as f32) as i32)
                    .abs()
                    <= 2
            );
        }

        // 2. moe_combine_hc_post reference check.
        let n_eu = 8usize;
        let experts: Vec<f32> = (0..n_eu * 4).map(|_| next_f32(2.0)).collect();
        let e_scale: Vec<f32> = (0..n_eu).map(|_| next_f32(1.5)).collect();
        let weights: Vec<f32> = (0..n_eu).map(|_| next_f32(1.0)).collect();
        let shexp = [next_f32(1.0), next_f32(1.0), next_f32(1.0), next_f32(1.0)];
        let sg = next_f32(2.0);
        let post = [next_f32(2.0), next_f32(2.0), next_f32(2.0), next_f32(2.0)];
        let residual: Vec<f32> = (0..16).map(|_| next_f32(3.0)).collect();
        let (gin, gout) = (1.5f32, 2.0f32);
        for c in 0..4 {
            let mut acc_f = 0.0f32;
            let mut acc_r = 0.0f32;
            for e in 0..n_eu {
                acc_f += experts[e * 4 + c] * (e_scale[e] * weights[e]);
                acc_r += (experts[e * 4 + c] * e_scale[e]) * weights[e];
            }
            let comb_f = acc_f + shexp[c] * sig_fast(sg);
            let comb_r = acc_r + shexp[c] * sig_ref(sg);
            assert!((comb_f - comb_r).abs() < 1e-5);
            for h in 0..4 {
                let hf = comb_f * (gout * sig_fast(gin * post[h])) + residual[h * 4 + c];
                let hr = comb_r * (gout * sig_ref(gin * post[h])) + residual[h * 4 + c];
                assert!((hf - hr).abs() < 1e-5);
            }
        }

        // 3. ssm_conv_state_nt1 in-place shift & SiLU check.
        let mut state = [1.0f32, -2.0, 0.5];
        let x0 = 3.0f32;
        let w_conv = [0.25f32, -0.5, 0.75, 1.25];
        let win = [state[0], state[1], state[2]];
        let sumf = ((win[0] * w_conv[0]) + (win[1] * w_conv[1])) + (win[2] * w_conv[2]) + (x0 * w_conv[3]);
        let silu_f = sumf * sig_fast(sumf);
        let silu_r = sumf * sig_ref(sumf);
        assert!((silu_f - silu_r).abs() < 1e-5);
        state = [win[1], win[2], x0];
        assert_eq!(state, [-2.0, 0.5, 3.0]);

        // 4. topk_qsa ordered-key encoding & lowest-index tie-break check (matches lane-vs-idx edge case!).
        let ordered_key = |v: f32| -> u32 {
            let bits_raw = v.to_bits();
            let bits = if bits_raw == 0x8000_0000 { 0 } else { bits_raw };
            let sign = ((bits as i32) >> 31) as u32;
            let mask = sign | 0x8000_0000;
            if v.is_nan() {
                1
            } else {
                bits ^ mask
            }
        };
        let mut pool = vec![-5.0f32; 130];
        // Deliberately trigger lane-0 vs lane-1 cross-tile tie:
        // lane 0 has idx=0 (val=1.0) and idx=64 (val=10.0); lane 1 has idx=1 (val=10.0).
        pool[0] = 1.0;
        pool[64] = 10.0;
        pool[1] = 10.0;
        pool[129] = f32::NEG_INFINITY;
        pool[5] = -0.0;
        pool[2] = 0.0;
        pool[70] = -0.0;
        pool[3] = f32::NAN;
        pool[10] = f32::INFINITY;
        pool[128] = 10.0;
        let k = 8usize;
        let mut keys: Vec<u32> = pool.iter().map(|&v| ordered_key(v)).collect();
        let mut out = Vec::with_capacity(k);
        for _ in 0..k {
            let mut best_k = 0u32;
            let mut best_i = usize::MAX;
            for (i, &key) in keys.iter().enumerate() {
                if key > best_k || (key == best_k && i < best_i) {
                    best_k = key;
                    best_i = i;
                }
            }
            out.push(best_i);
            keys[best_i] = 0;
        }
        // Expected descending order with lowest-index tie-break:
        // +inf(10), 10.0(1, 64, 128), 1.0(0), ±0.0(2, 5, 70).
        assert_eq!(out, vec![10, 1, 64, 128, 0, 2, 5, 70]);
        // Also confirm key(NaN) == 1 < key(-inf) < key(-5.0) < key(-0.0) == key(+0.0) < key(+inf).
        assert_eq!(ordered_key(f32::NAN), 1);
        assert!(ordered_key(f32::NAN) < ordered_key(f32::NEG_INFINITY));
        assert!(ordered_key(f32::NEG_INFINITY) < ordered_key(-5.0));
        assert_eq!(ordered_key(-0.0), ordered_key(0.0));
        assert!(ordered_key(0.0) < ordered_key(f32::INFINITY));
    }
}
