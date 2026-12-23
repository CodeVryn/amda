//! Module loader, kernel descriptor wrapper, and kernarg buffer packing.

use crate::error::RuntimeError;
use amda_compiler::{
    fingerprint_ggml_fattn_tile, fingerprint_ggml_mmq, fingerprint_ggml_mmq_few,
    fingerprint_ggml_mmvq, ggml_mmq_kernel_name, ggml_mmvq_glu_q8_1_kernel_name,
    ggml_mmvq_kernel_name, ggml_mmvq_qkv3_kernel_name, inspect_module_bytes_for_target,
    is_ggml_concat_non_cont_u32_symbol, is_ggml_cvt_f16_to_f32_v4_symbol,
    is_ggml_cvt_f32_to_f16_v4_symbol, is_ggml_dequant_iq4_xs_f16_symbol,
    is_ggml_dequant_q4_k_f16_symbol, is_ggml_dequant_q5_k_f16_symbol,
    is_ggml_fattn_combine_symbol, is_ggml_fattn_stream_k_fixup_symbol,
    is_ggml_fattn_stream_k_symbol, is_ggml_mmq_fixup_symbol, parse_ggml_bf16_gemv_symbol,
    parse_ggml_dsv4_hc_post_symbol, parse_ggml_dsv4_hc_pre_symbol, parse_ggml_gdn_mma_symbol,
    parse_ggml_gdn_symbol, parse_ggml_mm_ids_helper_symbol,
    parse_ggml_moe_weighted_reduction_symbol, parse_ggml_quantize_mmq_symbol,
    parse_ggml_ssm_conv_state_symbol, parse_ggml_topk_moe_symbol, scan_ptx_entries_fast, sha256,
    CompileTier, Compiler, DecodedGgmlFattnLaunch, ExtractedInput, GgmlMmQuantType, IrKernel,
    IrModule, MmqTileVariant, MmvqWaveWidth, ParsedGgmlBf16GemvSymbol, ParsedGgmlDsv4HcPostSymbol,
    ParsedGgmlDsv4HcPreSymbol, ParsedGgmlFattnTileSymbol, ParsedGgmlGdnMmaSymbol,
    ParsedGgmlGdnSymbol, ParsedGgmlMmIdsHelperSymbol, ParsedGgmlMmqFewSymbol, ParsedGgmlMmqSymbol,
    ParsedGgmlMmvqSymbol, ParsedGgmlMoeWeightedReductionSymbol, ParsedGgmlQuantizeMmqSymbol,
    ParsedGgmlSsmConvStateSymbol, ParsedGgmlTopkMoeSymbol, PtxModule, RegAllocSummary, TierPolicy,
    GGML_BF16_GEMV_W64_KERNEL_NAME, GGML_CONCAT_NON_CONT_U32_KERNEL_NAME,
    GGML_CONCAT_NON_CONT_U32_T0_KERNEL_NAME, GGML_CVT_F16_TO_F32_V4_KERNEL_NAME,
    GGML_CVT_F32_TO_F16_V4_KERNEL_NAME, GGML_DEQUANT_IQ4_XS_F16_KERNEL_NAME,
    GGML_DEQUANT_Q4_K_F16_KERNEL_NAME, GGML_DEQUANT_Q5_K_F16_KERNEL_NAME,
    GGML_DSV4_HC_POST_W64_KERNEL_NAME, GGML_DSV4_HC_PRE_Q8_1_W64_KERNEL_NAME,
    GGML_DSV4_HC_PRE_W64_KERNEL_NAME, GGML_FATTN_COMBINE_Q8_1_KERNEL_NAME, GGML_FATTN_F16,
    GGML_FATTN_KERNARG_BYTES, GGML_FATTN_LEGACY_KERNARG_BYTES, GGML_FATTN_MFMA_BR,
    GGML_FATTN_MFMA_D256_BR, GGML_FATTN_MFMA_F16, GGML_FATTN_MFMA_F16_D256, GGML_FATTN_WMMA_BR,
    GGML_FATTN_WMMA_F16, GGML_FATTN_WMMA_F16_D256, GGML_GDN_F32_D128_KERNEL_NAME,
    GGML_GDN_MMA_D128_KERNEL_NAME, GGML_MM_IDS_HELPER_8_KERNEL_NAME,
    GGML_MMVQ_W256_F32_Q8_0_KERNEL_NAME, GGML_MOE_COMBINE_HC_POST_W64_KERNEL_NAME,
    GGML_QUANTIZE_MMQ_Q8_1_D4_FANOUT_KERNEL_NAME, GGML_QUANTIZE_MMQ_Q8_1_D4_KERNEL_NAME,
    GGML_QUANTIZE_Q8_1_F32_KERNEL_NAME, GGML_RMS_NORM_F32_W64_KERNEL_NAME,
    GGML_RMS_NORM_Q8_1_KERNEL_NAME, GGML_ROPE_QK_SET_ROWS_V_KERNEL_NAME,
    GGML_SSM_CONV_STATE_NT1_W64_KERNEL_NAME, GGML_TOPK_MOE_W64_KERNEL_NAME,
    GGML_TOPK_QSA_W64_KERNEL_NAME, GGML_UNARY_GATED_MMQ_D4_KERNEL_NAME,
    GGML_UNARY_GATED_Q8_1_KERNEL_NAME, GGML_UNARY_GATED_SIGMOID_Q8_1_KERNEL_NAME,
    GGML_UNARY_SILU_ADD_F32_KERNEL_NAME, GGML_UNARY_SILU_Q8_1_KERNEL_NAME, WARP_PACK64_SUFFIX,
};
use amda_elf::{parse_hsaco, IsaTarget, KernelMetadata};
use amda_hal::{CodeObjectId, DeviceBackend, KernelHandle};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

const LAZY_PTX_KERNEL_THRESHOLD: usize = 8;

/// Pre-loaded native Wave64/Wave32 `ggml` `mmvq` kernel handle & metadata entry.
#[derive(Debug, Clone)]
pub struct MmvqNativeEntry {
    pub handle: KernelHandle,
    pub metadata: KernelMetadata,
}

/// Device-loaded native `Q4_GEMV_MODULE` lookup table shared across eager launches and graphs.
#[derive(Debug)]
pub struct MmvqNativeTable {
    pub code_object: CodeObjectId,
    pub single: HashMap<(MmvqWaveWidth, GgmlMmQuantType), MmvqNativeEntry>,
    pub qkv3: HashMap<(MmvqWaveWidth, GgmlMmQuantType), MmvqNativeEntry>,
    pub rms_norm_q8_1: MmvqNativeEntry,
    pub fattn_combine_q8_1: MmvqNativeEntry,
    pub mmvq_glu_q8_1: HashMap<GgmlMmQuantType, MmvqNativeEntry>,
    pub rope_qk_set_rows_v: MmvqNativeEntry,
    pub bf16_gemv_w64: MmvqNativeEntry,
    pub topk_moe_w64: MmvqNativeEntry,
    pub gdn_f32_d128: MmvqNativeEntry,
    pub gdn_mma_d128: MmvqNativeEntry,
    pub concat_non_cont_u32: MmvqNativeEntry,
    /// Optional until `Q4_GEMV_AOT_TAG` rebuild includes `amda_ggml_concat_non_cont_u32_t0`.
    pub concat_non_cont_u32_t0: Option<MmvqNativeEntry>,
    pub unary_gated_q8_1: MmvqNativeEntry,
    pub dequant_q4_k_f16: MmvqNativeEntry,
    pub dequant_q5_k_f16: MmvqNativeEntry,
    pub dequant_iq4_xs_f16: MmvqNativeEntry,
    pub cvt_f32_to_f16_v4: MmvqNativeEntry,
    pub cvt_f16_to_f32_v4: MmvqNativeEntry,
    pub dsv4_hc_pre_w64: Option<MmvqNativeEntry>,
    pub dsv4_hc_post_w64: Option<MmvqNativeEntry>,
    pub quantize_mmq_q8_1_d4: Option<MmvqNativeEntry>,
    /// Optional until `Q4_GEMV_AOT_TAG` v24 rebuild includes `amda_ggml_quantize_mmq_q8_1_d4_fanout`.
    pub quantize_mmq_q8_1_d4_fanout: Option<MmvqNativeEntry>,
    /// Optional until `Q4_GEMV_AOT_TAG` rebuild (`v24`) includes `amda_ggml_mm_ids_helper_8`.
    pub mm_ids_helper_8: Option<MmvqNativeEntry>,
    /// Optional until `Q4_GEMV_AOT_TAG` rebuild includes `amda_ggml_unary_gated_mmq_q8_1_d4`.
    pub unary_gated_mmq_d4: Option<MmvqNativeEntry>,
    /// Optional until `Q4_GEMV_AOT_TAG` rebuild includes `amda_ggml_rms_norm_f32_w64`.
    pub rms_norm_f32_w64: Option<MmvqNativeEntry>,
    /// Optional until `Q4_GEMV_AOT_TAG` rebuild includes `amda_ggml_unary_silu_q8_1`.
    pub unary_silu_q8_1: Option<MmvqNativeEntry>,
    /// Optional until `Q4_GEMV_AOT_TAG` rebuild includes `amda_ggml_unary_silu_add_f32`.
    pub unary_silu_add_f32: Option<MmvqNativeEntry>,
    /// Optional until `Q4_GEMV_AOT_TAG` rebuild includes `amda_ggml_quantize_q8_1_f32`.
    pub quantize_q8_1_f32: Option<MmvqNativeEntry>,
    /// Optional until `Q4_GEMV_AOT_TAG` rebuild includes `amda_ggml_unary_gated_sigmoid_q8_1_f32`.
    pub unary_gated_sigmoid_q8_1_f32: Option<MmvqNativeEntry>,
    /// Optional until `Q4_GEMV_AOT_TAG` rebuild includes `amda_ggml_mmvq_w256_f32_q8_0`.
    pub mmvq_w256_f32_q8_0: Option<MmvqNativeEntry>,
    /// Optional until `Q4_GEMV_AOT_TAG` v36 rebuild includes `amda_ggml_dsv4_hc_pre_q8_1_w64`.
    pub dsv4_hc_pre_q8_1_w64: Option<MmvqNativeEntry>,
    /// Optional until `Q4_GEMV_AOT_TAG` v36 rebuild includes `amda_ggml_moe_combine_hc_post_w64`.
    pub moe_combine_hc_post_w64: Option<MmvqNativeEntry>,
    /// Optional until `Q4_GEMV_AOT_TAG` v36 rebuild includes `amda_ggml_ssm_conv_state_nt1_w64`.
    pub ssm_conv_state_nt1_w64: Option<MmvqNativeEntry>,
    /// Optional until `Q4_GEMV_AOT_TAG` v36 rebuild includes `amda_ggml_topk_qsa_w64`.
    pub topk_qsa_w64: Option<MmvqNativeEntry>,
}

impl MmvqNativeTable {
    /// Compiles (or hits embedded AOT) and loads the native quantized `mmvq` module onto `device`.
    pub fn load(
        backend: &dyn DeviceBackend,
        compiler: &Compiler,
        device: usize,
        isa: IsaTarget,
    ) -> Result<Self, RuntimeError> {
        let art = compiler.compile_q4_gemv_module(isa)?;
        let code_object = backend.load_code_object(device, &art.hsaco)?;
        let mut single = HashMap::with_capacity(10);
        let mut qkv3 = HashMap::with_capacity(10);
        for width in MmvqWaveWidth::ALL {
            for qtype in GgmlMmQuantType::ALL {
                let s_name = ggml_mmvq_kernel_name(width, qtype);
                match backend.get_kernel(code_object, &s_name) {
                    Ok((handle, metadata)) => {
                        single.insert((width, qtype), MmvqNativeEntry { handle, metadata });
                    }
                    Err(e) => {
                        let _ = backend.unload_code_object(code_object);
                        return Err(e.into());
                    }
                }
                let q_name = ggml_mmvq_qkv3_kernel_name(width, qtype);
                match backend.get_kernel(code_object, &q_name) {
                    Ok((handle, metadata)) => {
                        qkv3.insert((width, qtype), MmvqNativeEntry { handle, metadata });
                    }
                    Err(e) => {
                        let _ = backend.unload_code_object(code_object);
                        return Err(e.into());
                    }
                }
            }
        }
        let load_extra = |name: &str| -> Result<MmvqNativeEntry, RuntimeError> {
            match backend.get_kernel(code_object, name) {
                Ok((handle, metadata)) => Ok(MmvqNativeEntry { handle, metadata }),
                Err(e) => {
                    let _ = backend.unload_code_object(code_object);
                    Err(e.into())
                }
            }
        };
        let rms_norm_q8_1 = load_extra(GGML_RMS_NORM_Q8_1_KERNEL_NAME)?;
        let fattn_combine_q8_1 = load_extra(GGML_FATTN_COMBINE_Q8_1_KERNEL_NAME)?;
        let mut mmvq_glu_q8_1 = HashMap::with_capacity(GgmlMmQuantType::ALL.len());
        for qtype in GgmlMmQuantType::ALL {
            let kname = ggml_mmvq_glu_q8_1_kernel_name(qtype);
            mmvq_glu_q8_1.insert(qtype, load_extra(&kname)?);
        }
        let rope_qk_set_rows_v = load_extra(GGML_ROPE_QK_SET_ROWS_V_KERNEL_NAME)?;
        let bf16_gemv_w64 = load_extra(GGML_BF16_GEMV_W64_KERNEL_NAME)?;
        let topk_moe_w64 = load_extra(GGML_TOPK_MOE_W64_KERNEL_NAME)?;
        let gdn_f32_d128 = load_extra(GGML_GDN_F32_D128_KERNEL_NAME)?;
        let gdn_mma_d128 = load_extra(GGML_GDN_MMA_D128_KERNEL_NAME)?;
        let concat_non_cont_u32 = load_extra(GGML_CONCAT_NON_CONT_U32_KERNEL_NAME)?;
        let concat_non_cont_u32_t0 = Some(load_extra(GGML_CONCAT_NON_CONT_U32_T0_KERNEL_NAME)?);
        let unary_gated_q8_1 = load_extra(GGML_UNARY_GATED_Q8_1_KERNEL_NAME)?;
        let dequant_q4_k_f16 = load_extra(GGML_DEQUANT_Q4_K_F16_KERNEL_NAME)?;
        let dequant_q5_k_f16 = load_extra(GGML_DEQUANT_Q5_K_F16_KERNEL_NAME)?;
        let dequant_iq4_xs_f16 = load_extra(GGML_DEQUANT_IQ4_XS_F16_KERNEL_NAME)?;
        let cvt_f32_to_f16_v4 = load_extra(GGML_CVT_F32_TO_F16_V4_KERNEL_NAME)?;
        let cvt_f16_to_f32_v4 = load_extra(GGML_CVT_F16_TO_F32_V4_KERNEL_NAME)?;
        let dsv4_hc_pre_w64 = Some(load_extra(GGML_DSV4_HC_PRE_W64_KERNEL_NAME)?);
        let dsv4_hc_post_w64 = Some(load_extra(GGML_DSV4_HC_POST_W64_KERNEL_NAME)?);
        let quantize_mmq_q8_1_d4 = Some(load_extra(GGML_QUANTIZE_MMQ_Q8_1_D4_KERNEL_NAME)?);
        let quantize_mmq_q8_1_d4_fanout =
            Some(load_extra(GGML_QUANTIZE_MMQ_Q8_1_D4_FANOUT_KERNEL_NAME)?);
        let mm_ids_helper_8 = Some(load_extra(GGML_MM_IDS_HELPER_8_KERNEL_NAME)?);
        let load_optional = |name: &str| -> Option<MmvqNativeEntry> {
            backend
                .get_kernel(code_object, name)
                .ok()
                .map(|(handle, metadata)| MmvqNativeEntry { handle, metadata })
        };
        let unary_gated_mmq_d4 = load_optional(GGML_UNARY_GATED_MMQ_D4_KERNEL_NAME);
        let rms_norm_f32_w64 = load_optional(GGML_RMS_NORM_F32_W64_KERNEL_NAME);
        let unary_silu_q8_1 = load_optional(GGML_UNARY_SILU_Q8_1_KERNEL_NAME);
        let unary_silu_add_f32 = load_optional(GGML_UNARY_SILU_ADD_F32_KERNEL_NAME);
        let quantize_q8_1_f32 = load_optional(GGML_QUANTIZE_Q8_1_F32_KERNEL_NAME);
        let unary_gated_sigmoid_q8_1_f32 =
            load_optional(GGML_UNARY_GATED_SIGMOID_Q8_1_KERNEL_NAME);
        let mmvq_w256_f32_q8_0 = load_optional(GGML_MMVQ_W256_F32_Q8_0_KERNEL_NAME);
        let dsv4_hc_pre_q8_1_w64 = load_optional(GGML_DSV4_HC_PRE_Q8_1_W64_KERNEL_NAME);
        let moe_combine_hc_post_w64 = load_optional(GGML_MOE_COMBINE_HC_POST_W64_KERNEL_NAME);
        let ssm_conv_state_nt1_w64 = load_optional(GGML_SSM_CONV_STATE_NT1_W64_KERNEL_NAME);
        let topk_qsa_w64 = load_optional(GGML_TOPK_QSA_W64_KERNEL_NAME);
        Ok(Self {
            code_object,
            single,
            qkv3,
            rms_norm_q8_1,
            fattn_combine_q8_1,
            mmvq_glu_q8_1,
            rope_qk_set_rows_v,
            bf16_gemv_w64,
            topk_moe_w64,
            gdn_f32_d128,
            gdn_mma_d128,
            concat_non_cont_u32,
            concat_non_cont_u32_t0,
            unary_gated_q8_1,
            dequant_q4_k_f16,
            dequant_q5_k_f16,
            dequant_iq4_xs_f16,
            cvt_f32_to_f16_v4,
            cvt_f16_to_f32_v4,
            dsv4_hc_pre_w64,
            dsv4_hc_post_w64,
            quantize_mmq_q8_1_d4,
            quantize_mmq_q8_1_d4_fanout,
            mm_ids_helper_8,
            unary_gated_mmq_d4,
            rms_norm_f32_w64,
            unary_silu_q8_1,
            unary_silu_add_f32,
            quantize_q8_1_f32,
            unary_gated_sigmoid_q8_1_f32,
            mmvq_w256_f32_q8_0,
            dsv4_hc_pre_q8_1_w64,
            moe_combine_hc_post_w64,
            ssm_conv_state_nt1_w64,
            topk_qsa_w64,
        })
    }
}

/// Device-loaded native `MMQ_MODULE` lookup table shared across eager launches and CUDA Graphs.
#[derive(Debug)]
pub struct MmqNativeTable {
    pub code_object: CodeObjectId,
    pub kernels: HashMap<(MmqTileVariant, GgmlMmQuantType), MmvqNativeEntry>,
}

impl MmqNativeTable {
    /// Compiles (or hits embedded AOT) and loads all native INT8-MFMA/WMMA `MMQ` kernels.
    pub fn load(
        backend: &dyn DeviceBackend,
        compiler: &Compiler,
        device: usize,
        isa: IsaTarget,
    ) -> Result<Self, RuntimeError> {
        let art = compiler.compile_mmq_module(isa)?;
        let code_object = backend.load_code_object(device, &art.hsaco)?;
        let mut kernels = HashMap::with_capacity(amda_compiler::MMQ_KERNEL_COUNT);
        for variant in MmqTileVariant::ALL {
            let optional = matches!(
                variant,
                MmqTileVariant::T64x32Sb
                    | MmqTileVariant::T64x64Sb
                    | MmqTileVariant::IdT64x32Sb
                    | MmqTileVariant::IdGluT64x32Sb
                    | MmqTileVariant::T128x64Sb
                    | MmqTileVariant::FewT64x32Sb
                    | MmqTileVariant::FewIdT64x32Sb
            );
            for qtype in GgmlMmQuantType::MMQ_ALL {
                let kname = ggml_mmq_kernel_name(variant, qtype);
                match backend.get_kernel(code_object, &kname) {
                    Ok((handle, metadata)) => {
                        kernels.insert((variant, qtype), MmvqNativeEntry { handle, metadata });
                    }
                    Err(_) if optional => {
                        // Optional single-buffered variant absent in legacy 49/56/63/70-kernel v8/v9/v10/v11 AOT bundles.
                    }
                    Err(e) => {
                        let _ = backend.unload_code_object(code_object);
                        return Err(e.into());
                    }
                }
            }
        }
        Ok(Self {
            code_object,
            kernels,
        })
    }

    /// Looks up `(variant, qtype)`, falling back from optional single-buffered variants
    /// (`T64x32Sb`, `T64x64Sb`, `IdT64x32Sb`, `IdGluT64x32Sb`, `T128x64Sb`) to their
    /// double-buffered counterparts when loaded from a legacy `49`/`56`/`63`/`70`-kernel
    /// `v8`/`v9`/`v10`/`v11` AOT bundle.
    pub fn get_with_fallback(
        &self,
        variant: MmqTileVariant,
        qtype: GgmlMmQuantType,
    ) -> Option<&MmvqNativeEntry> {
        self.kernels.get(&(variant, qtype)).or_else(|| {
            let fallback = match variant {
                MmqTileVariant::T64x32Sb => MmqTileVariant::T64x32,
                MmqTileVariant::T64x64Sb => MmqTileVariant::T64x64,
                MmqTileVariant::IdT64x32Sb => MmqTileVariant::IdT64x32,
                MmqTileVariant::IdGluT64x32Sb => MmqTileVariant::IdGluT64x32,
                MmqTileVariant::T128x64Sb => MmqTileVariant::T128x64,
                _ => return None,
            };
            self.kernels.get(&(fallback, qtype))
        })
    }
}

/// Device-loaded native `FLASH_ATTN_MODULE` entries for `llama.cpp` `flash_attn_tile` / `flash_attn_ext_f16`.
#[derive(Debug)]
pub struct FattnNativeTable {
    pub code_object: CodeObjectId,
    pub prefill: Option<MmvqNativeEntry>,
    pub prefill_bf16_br: u32,
    pub prefill_d256: Option<MmvqNativeEntry>,
    pub short_query: Option<MmvqNativeEntry>,
}

impl FattnNativeTable {
    /// Compiles (or hits embedded AOT) and loads available `amda_ggml_fattn_*` kernels onto `device`.
    pub fn load(
        backend: &dyn DeviceBackend,
        compiler: &Compiler,
        device: usize,
        isa: IsaTarget,
    ) -> Result<Self, RuntimeError> {
        let art = compiler.compile_flash_attn_module(isa)?;
        let code_object = backend.load_code_object(device, &art.hsaco)?;
        let load_opt = |name: &str| {
            backend
                .get_kernel(code_object, name)
                .ok()
                .map(|(handle, metadata)| MmvqNativeEntry { handle, metadata })
        };
        let (prefill, prefill_bf16_br, prefill_d256) = if isa.is_cdna() {
            (
                load_opt(GGML_FATTN_MFMA_F16),
                GGML_FATTN_MFMA_BR,
                load_opt(GGML_FATTN_MFMA_F16_D256),
            )
        } else if amda_compiler::tile_wmma_supported(isa) {
            (
                load_opt(GGML_FATTN_WMMA_F16),
                GGML_FATTN_WMMA_BR,
                load_opt(GGML_FATTN_WMMA_F16_D256),
            )
        } else {
            (None, 1, None)
        };
        let short_query = load_opt(GGML_FATTN_F16);
        if prefill.is_none() && prefill_d256.is_none() && short_query.is_none() {
            let _ = backend.unload_code_object(code_object);
            return Err(RuntimeError::InvalidArgument(format!(
                "FlashAttention module for {isa} exports no ggml_fattn kernels"
            )));
        }
        Ok(Self {
            code_object,
            prefill,
            prefill_bf16_br,
            prefill_d256,
            short_query,
        })
    }

    /// Returns `true` if this table has at least one native kernel capable of running `head_dim`.
    pub fn supports_head_dim(&self, head_dim: u32) -> bool {
        if self.short_query.is_some() {
            return true;
        }
        if head_dim == 256 {
            self.prefill_d256.is_some()
        } else {
            self.prefill.is_some()
        }
    }

    /// Selects the best loaded native kernel, launch geometry, and kernarg byte length (`144` or legacy `136`).
    pub fn select_for_launch(
        &self,
        dec: &DecodedGgmlFattnLaunch,
    ) -> Option<(&MmvqNativeEntry, [u32; 3], [u32; 3], usize)> {
        let (entry, br) = if dec.seq_q < 16 {
            if let Some(sq) = self.short_query.as_ref() {
                (sq, 1u32)
            } else if !dec.has_sinks {
                if dec.head_dim == 256 {
                    (self.prefill_d256.as_ref()?, GGML_FATTN_MFMA_D256_BR)
                } else {
                    (self.prefill.as_ref()?, self.prefill_bf16_br)
                }
            } else {
                return None;
            }
        } else if dec.head_dim == 256 {
            if let Some(p) = self.prefill_d256.as_ref() {
                (p, GGML_FATTN_MFMA_D256_BR)
            } else {
                (self.short_query.as_ref()?, 1u32)
            }
        } else if let Some(p) = self.prefill.as_ref() {
            (p, self.prefill_bf16_br)
        } else {
            (self.short_query.as_ref()?, 1u32)
        };
        let supports_sinks = entry.metadata.kernarg_segment_size >= GGML_FATTN_KERNARG_BYTES;
        if dec.has_sinks && !supports_sinks {
            return None;
        }
        let ka_len = if supports_sinks {
            dec.kernarg.len()
        } else {
            GGML_FATTN_LEGACY_KERNARG_BYTES as usize
        };
        let grid_dim = [dec.seq_q.div_ceil(br), dec.grid_dim[1], dec.grid_dim[2]];
        let block_dim = [entry.metadata.max_flat_workgroup_size, 1, 1];
        Some((entry, grid_dim, block_dim, ka_len))
    }
}

/// Resolved executable kernel inside a [`LoadedModule`].
#[derive(Debug, Clone)]
pub struct KernelFunction {
    pub name: String,
    pub handle: KernelHandle,
    pub warp_packed_handle: Option<KernelHandle>,
    pub warp_packed_lds_bytes: u32,
    pub mmvq_symbol: Option<ParsedGgmlMmvqSymbol>,
    pub mmq_symbol: Option<ParsedGgmlMmqSymbol>,
    pub mmq_few_symbol: Option<ParsedGgmlMmqFewSymbol>,
    pub is_mmq_fixup: bool,
    pub fattn_tile_symbol: Option<ParsedGgmlFattnTileSymbol>,
    pub is_fattn_stream_k: bool,
    pub is_fattn_stream_k_fixup: bool,
    pub is_fattn_combine: bool,
    pub bf16_gemv_symbol: Option<ParsedGgmlBf16GemvSymbol>,
    pub topk_moe_symbol: Option<ParsedGgmlTopkMoeSymbol>,
    pub gdn_symbol: Option<ParsedGgmlGdnSymbol>,
    pub gdn_mma_symbol: Option<ParsedGgmlGdnMmaSymbol>,
    pub is_concat_non_cont_u32: bool,
    pub is_dequant_q4_k_f16: bool,
    pub is_dequant_q5_k_f16: bool,
    pub is_dequant_iq4_xs_f16: bool,
    pub is_cvt_f32_to_f16_v4: bool,
    pub is_cvt_f16_to_f32_v4: bool,
    pub dsv4_hc_pre_symbol: Option<ParsedGgmlDsv4HcPreSymbol>,
    pub dsv4_hc_post_symbol: Option<ParsedGgmlDsv4HcPostSymbol>,
    pub quantize_mmq_symbol: Option<ParsedGgmlQuantizeMmqSymbol>,
    pub mm_ids_helper_symbol: Option<ParsedGgmlMmIdsHelperSymbol>,
    pub moe_weighted_reduction_symbol: Option<ParsedGgmlMoeWeightedReductionSymbol>,
    pub ssm_conv_state_symbol: Option<ParsedGgmlSsmConvStateSymbol>,
    pub metadata: KernelMetadata,
    pub ir_kernel: Option<Arc<IrKernel>>,
    pub tier: CompileTier,
    pub regalloc: Option<RegAllocSummary>,
}

struct LazyPtxModule {
    ptx_src: Arc<str>,
    entries: Arc<Vec<(String, usize, usize)>>,
    fallback_ptx_mod: OnceLock<PtxModule>,
    module_digest: [u8; 32],
    backend: Arc<dyn DeviceBackend>,
    compiler: Arc<Compiler>,
    device: usize,
    isa: IsaTarget,
    policy: TierPolicy,
    compiled_kernels: Mutex<HashMap<String, KernelFunction>>,
    code_objects: Mutex<Vec<CodeObjectId>>,
}

// CUDA ptxVersion is the virtual architecture, not the PTX ISA .version.
// CUB dispatches only to architectures present in the translation unit.
fn ptx_arch(src: &str) -> Option<i32> {
    for line in src.lines() {
        let mut words = line.split_ascii_whitespace();
        if words.next() == Some(".target") {
            let sm = words.next()?.strip_prefix("sm_")?;
            return sm.split(|c: char| !c.is_ascii_digit()).next()?.parse().ok();
        }
    }
    None
}

/// Loaded module managing its HSACO code object and resolved kernel entry points.
pub struct LoadedModule {
    /// Virtual SM selected from the input PTX, if present.
    pub ptx_arch: Option<i32>,
    pub code_object: CodeObjectId,
    pub tier: CompileTier,
    pub kernels: HashMap<String, KernelFunction>,
    lazy: Option<LazyPtxModule>,
}

impl LoadedModule {
    /// Compiles/validates `data` (HSACO, fatbin, or PTX), loads it onto `device`, and indexes kernels.
    pub fn load(
        backend: &dyn DeviceBackend,
        compiler: &Compiler,
        device: usize,
        isa: IsaTarget,
        data: &[u8],
    ) -> Result<Self, RuntimeError> {
        Self::load_eager(backend, compiler, device, isa, data)
    }

    /// Loads `data` onto `device`, using on-demand per-kernel compilation when a PTX/fatbin module
    /// contains more than [`LAZY_PTX_KERNEL_THRESHOLD`] `.entry` kernels (unless `AMDA_EAGER_MODULE_COMPILE=1`).
    pub fn load_shared(
        backend: &Arc<dyn DeviceBackend>,
        compiler: &Arc<Compiler>,
        device: usize,
        isa: IsaTarget,
        data: &[u8],
    ) -> Result<Self, RuntimeError> {
        let eager_forced = std::env::var("AMDA_EAGER_MODULE_COMPILE").as_deref() == Ok("1")
            || amda_compiler::is_tile_gemm_module_request(data)
            || amda_compiler::is_flash_attn_module_request(data)
            || amda_compiler::is_q4_gemv_module_request(data)
            || amda_compiler::is_f32_mfma_module_request(data);
        let prefer_native_hsaco = backend
            .devices()
            .get(device)
            .is_none_or(|d| d.backend_name != "mock-virtual-gpu");
        if !eager_forced {
            let extracted = inspect_module_bytes_for_target(data, Some(isa), prefer_native_hsaco)?;
            let maybe_ptx = match &extracted {
                ExtractedInput::RawPtx(s) => Some(*s),
                ExtractedInput::FatbinPtx(s) => Some(s.as_str()),
                ExtractedInput::Hsaco(_) | ExtractedInput::FatbinHsaco(_) => None,
            };
            if let Some(ptx_src) = maybe_ptx {
                if !compiler.has_tier1_aot_or_cached(isa, ptx_src.as_bytes()) {
                    let entries = scan_ptx_entries_fast(ptx_src);
                    if entries.len() > LAZY_PTX_KERNEL_THRESHOLD
                        || (entries.len() > 1 && ptx_src.len() > 256 * 1024)
                    {
                        let module_digest = sha256(ptx_src.as_bytes());
                        let policy = TierPolicy::from_env();
                        let tier = match policy {
                            TierPolicy::ForceTier0 => CompileTier::Tier0Fast,
                            TierPolicy::ForceTier1 | TierPolicy::Auto => CompileTier::Tier1Optimizing,
                        };
                        return Ok(Self {
                            ptx_arch: ptx_arch(ptx_src),
                            code_object: CodeObjectId(0),
                            tier,
                            kernels: HashMap::new(),
                            lazy: Some(LazyPtxModule {
                                ptx_src: Arc::from(ptx_src),
                                entries: Arc::new(entries),
                                fallback_ptx_mod: OnceLock::new(),
                                module_digest,
                                backend: Arc::clone(backend),
                                compiler: Arc::clone(compiler),
                                device,
                                isa,
                                policy,
                                compiled_kernels: Mutex::new(HashMap::new()),
                                code_objects: Mutex::new(Vec::new()),
                            }),
                        });
                    }
                }
                // Reuse the selected PTX instead of unpacking the fatbin again.
                return Self::load_eager(&**backend, compiler, device, isa, ptx_src.as_bytes());
            }
        }
        Self::load_eager(&**backend, compiler, device, isa, data)
    }

    fn load_eager(
        backend: &dyn DeviceBackend,
        compiler: &Compiler,
        device: usize,
        isa: IsaTarget,
        data: &[u8],
    ) -> Result<Self, RuntimeError> {
        let prefer_native_hsaco = backend
            .devices()
            .get(device)
            .is_none_or(|d| d.backend_name != "mock-virtual-gpu");
        let artifact =
            compiler.compile_module_artifact_with_mode(data, isa, prefer_native_hsaco)?;
        let ptx_arch = match inspect_module_bytes_for_target(data, Some(isa), prefer_native_hsaco) {
            Ok(ExtractedInput::RawPtx(src)) => ptx_arch(src),
            Ok(ExtractedInput::FatbinPtx(src)) => ptx_arch(&src),
            _ => None,
        };
        let image = parse_hsaco(&artifact.hsaco)?;
        let ir_mod = image
            .amda_ir_payload
            .as_deref()
            .and_then(|bytes| IrModule::from_bytes(bytes).ok());

        let code_object = backend.load_code_object(device, &artifact.hsaco)?;
        let mut raw_handles = HashMap::with_capacity(image.kernels.len());
        let mut wp_lds_map = HashMap::new();
        let mut non_wp_metas = Vec::with_capacity(image.kernels.len());
        for meta in image.kernels {
            if meta.name.ends_with(WARP_PACK64_SUFFIX) {
                if let Ok((handle, resolved_meta)) = backend.get_kernel(code_object, &meta.name) {
                    wp_lds_map.insert(
                        resolved_meta.name.clone(),
                        resolved_meta.group_segment_fixed_size,
                    );
                    raw_handles.insert(resolved_meta.name, handle);
                }
            } else {
                let (handle, resolved_meta) = backend.get_kernel(code_object, &meta.name)?;
                raw_handles.insert(resolved_meta.name.clone(), handle);
                non_wp_metas.push((handle, resolved_meta));
            }
        }

        let mut kernels = HashMap::with_capacity(non_wp_metas.len());
        for (handle, resolved_meta) in non_wp_metas {
            let wp_name = format!("{}{WARP_PACK64_SUFFIX}", resolved_meta.name);
            let warp_packed_handle = raw_handles.get(&wp_name).copied();
            let warp_packed_lds_bytes = wp_lds_map.get(&wp_name).copied().unwrap_or(0);
            let ir_kernel = ir_mod.as_ref().and_then(|m| {
                m.kernels
                    .iter()
                    .find(|k| k.name == resolved_meta.name)
                    .cloned()
                    .map(Arc::new)
            });
            let regalloc = artifact
                .regalloc
                .iter()
                .find(|r| r.kernel_name == resolved_meta.name)
                .cloned();
            let mmvq_symbol = fingerprint_ggml_mmvq(
                &resolved_meta.name,
                &resolved_meta,
                ir_kernel.as_deref(),
            );
            let mmq_symbol = fingerprint_ggml_mmq(
                &resolved_meta.name,
                &resolved_meta,
                ir_kernel.as_deref(),
            );
            let mmq_few_symbol = fingerprint_ggml_mmq_few(&resolved_meta.name, &resolved_meta);
            let is_mmq_fixup = is_ggml_mmq_fixup_symbol(&resolved_meta.name, &resolved_meta);
            let fattn_tile_symbol = fingerprint_ggml_fattn_tile(
                &resolved_meta.name,
                &resolved_meta,
                ir_kernel.as_deref(),
            );
            let is_fattn_stream_k =
                is_ggml_fattn_stream_k_symbol(&resolved_meta.name, &resolved_meta);
            let is_fattn_stream_k_fixup =
                is_ggml_fattn_stream_k_fixup_symbol(&resolved_meta.name, &resolved_meta);
            let is_fattn_combine = is_ggml_fattn_combine_symbol(&resolved_meta.name, &resolved_meta);
            let bf16_gemv_symbol = parse_ggml_bf16_gemv_symbol(&resolved_meta.name, &resolved_meta);
            let topk_moe_symbol = parse_ggml_topk_moe_symbol(&resolved_meta.name, &resolved_meta);
            let gdn_symbol = parse_ggml_gdn_symbol(&resolved_meta.name, &resolved_meta);
            let gdn_mma_symbol = parse_ggml_gdn_mma_symbol(&resolved_meta.name, &resolved_meta);
            let is_concat_non_cont_u32 =
                is_ggml_concat_non_cont_u32_symbol(&resolved_meta.name, &resolved_meta);
            let is_dequant_q4_k_f16 =
                is_ggml_dequant_q4_k_f16_symbol(&resolved_meta.name, &resolved_meta);
            let is_dequant_q5_k_f16 =
                is_ggml_dequant_q5_k_f16_symbol(&resolved_meta.name, &resolved_meta);
            let is_dequant_iq4_xs_f16 =
                is_ggml_dequant_iq4_xs_f16_symbol(&resolved_meta.name, &resolved_meta);
            let is_cvt_f32_to_f16_v4 =
                is_ggml_cvt_f32_to_f16_v4_symbol(&resolved_meta.name, &resolved_meta);
            let is_cvt_f16_to_f32_v4 =
                is_ggml_cvt_f16_to_f32_v4_symbol(&resolved_meta.name, &resolved_meta);
            let dsv4_hc_pre_symbol =
                parse_ggml_dsv4_hc_pre_symbol(&resolved_meta.name, &resolved_meta);
            let dsv4_hc_post_symbol =
                parse_ggml_dsv4_hc_post_symbol(&resolved_meta.name, &resolved_meta);
            let quantize_mmq_symbol =
                parse_ggml_quantize_mmq_symbol(&resolved_meta.name, &resolved_meta);
            let mm_ids_helper_symbol =
                parse_ggml_mm_ids_helper_symbol(&resolved_meta.name, &resolved_meta);
            let moe_weighted_reduction_symbol =
                parse_ggml_moe_weighted_reduction_symbol(&resolved_meta.name, &resolved_meta);
            let ssm_conv_state_symbol =
                parse_ggml_ssm_conv_state_symbol(&resolved_meta.name, &resolved_meta);
            kernels.insert(
                resolved_meta.name.clone(),
                KernelFunction {
                    name: resolved_meta.name.clone(),
                    handle,
                    warp_packed_handle,
                    warp_packed_lds_bytes,
                    mmvq_symbol,
                    mmq_symbol,
                    mmq_few_symbol,
                    is_mmq_fixup,
                    fattn_tile_symbol,
                    is_fattn_stream_k,
                    is_fattn_stream_k_fixup,
                    is_fattn_combine,
                    bf16_gemv_symbol,
                    topk_moe_symbol,
                    gdn_symbol,
                    gdn_mma_symbol,
                    is_concat_non_cont_u32,
                    is_dequant_q4_k_f16,
                    is_dequant_q5_k_f16,
                    is_dequant_iq4_xs_f16,
                    is_cvt_f32_to_f16_v4,
                    is_cvt_f16_to_f32_v4,
                    dsv4_hc_pre_symbol,
                    dsv4_hc_post_symbol,
                    quantize_mmq_symbol,
                    mm_ids_helper_symbol,
                    moe_weighted_reduction_symbol,
                    ssm_conv_state_symbol,
                    metadata: resolved_meta,
                    ir_kernel,
                    tier: artifact.tier,
                    regalloc,
                },
            );
        }

        Ok(Self {
            code_object,
            tier: artifact.tier,
            kernels,
            ptx_arch,
            lazy: None,
        })
    }

    /// Returns `true` when `name` is already materialized in memory (no lazy HSACO load required).
    pub fn is_function_compiled(&self, name: &str) -> bool {
        if self.kernels.contains_key(name) {
            return true;
        }
        self.lazy.as_ref().is_some_and(|l| {
            l.compiled_kernels
                .lock()
                .expect("lazy compiled_kernels lock")
                .contains_key(name)
        })
    }

    /// Looks up a kernel entry point by name (compiling it on demand for large template modules).
    pub fn get_function(&self, name: &str) -> Result<KernelFunction, RuntimeError> {
        if let Some(kf) = self.kernels.get(name) {
            return Ok(kf.clone());
        }
        let Some(lazy) = &self.lazy else {
            return Err(RuntimeError::KernelNotFound(name.to_owned()));
        };
        if let Some(existing) = lazy
            .compiled_kernels
            .lock()
            .expect("lazy compiled_kernels lock")
            .get(name)
            .cloned()
        {
            return Ok(existing);
        }
        if !lazy.entries.iter().any(|(k, _, _)| k == name) {
            return Err(RuntimeError::KernelNotFound(name.to_owned()));
        }
        if let Some(dir) = std::env::var_os("AMDA_DUMP_PTX_DIR") {
            if let Some((_, start, end)) = lazy.entries.iter().find(|(k, _, _)| k == name) {
                if let Some(body) = lazy.ptx_src.get(*start..*end) {
                    let short: String = name.chars().take(120).collect();
                    let _ = std::fs::create_dir_all(&dir);
                    let _ = std::fs::write(
                        std::path::Path::new(&dir).join(format!("{short}.ptx")),
                        body,
                    );
                }
            }
        }

        let artifact = lazy.compiler.compile_ptx_single_kernel_lazy(
            &lazy.ptx_src,
            &lazy.entries,
            &lazy.fallback_ptx_mod,
            &lazy.module_digest,
            name,
            lazy.isa,
            lazy.policy,
        )?;
        let code_object = lazy.backend.load_code_object(lazy.device, &artifact.hsaco)?;
        let (handle, resolved_meta) = match lazy.backend.get_kernel(code_object, name) {
            Ok(pair) => pair,
            Err(e) => {
                let _ = lazy.backend.unload_code_object(code_object);
                return Err(e.into());
            }
        };
        let ir_kernel = artifact
            .ir
            .kernels
            .iter()
            .find(|k| k.name == resolved_meta.name)
            .cloned()
            .map(Arc::new);
        let regalloc = artifact
            .regalloc
            .iter()
            .find(|r| r.kernel_name == resolved_meta.name)
            .cloned();
        let wp_name = format!("{name}{WARP_PACK64_SUFFIX}");
        let (warp_packed_handle, warp_packed_lds_bytes) = match lazy
            .backend
            .get_kernel(code_object, &wp_name)
        {
            Ok((h, wp_meta)) => (Some(h), wp_meta.group_segment_fixed_size),
            Err(_) => (None, 0),
        };
        let mmvq_symbol = fingerprint_ggml_mmvq(
            &resolved_meta.name,
            &resolved_meta,
            ir_kernel.as_deref(),
        );
        let mmq_symbol = fingerprint_ggml_mmq(
            &resolved_meta.name,
            &resolved_meta,
            ir_kernel.as_deref(),
        );
        let mmq_few_symbol = fingerprint_ggml_mmq_few(&resolved_meta.name, &resolved_meta);
        let is_mmq_fixup = is_ggml_mmq_fixup_symbol(&resolved_meta.name, &resolved_meta);
        let fattn_tile_symbol = fingerprint_ggml_fattn_tile(
            &resolved_meta.name,
            &resolved_meta,
            ir_kernel.as_deref(),
        );
        let is_fattn_stream_k =
            is_ggml_fattn_stream_k_symbol(&resolved_meta.name, &resolved_meta);
        let is_fattn_stream_k_fixup =
            is_ggml_fattn_stream_k_fixup_symbol(&resolved_meta.name, &resolved_meta);
        let is_fattn_combine = is_ggml_fattn_combine_symbol(&resolved_meta.name, &resolved_meta);
        let bf16_gemv_symbol = parse_ggml_bf16_gemv_symbol(&resolved_meta.name, &resolved_meta);
        let topk_moe_symbol = parse_ggml_topk_moe_symbol(&resolved_meta.name, &resolved_meta);
        let gdn_symbol = parse_ggml_gdn_symbol(&resolved_meta.name, &resolved_meta);
        let gdn_mma_symbol = parse_ggml_gdn_mma_symbol(&resolved_meta.name, &resolved_meta);
        let is_concat_non_cont_u32 =
            is_ggml_concat_non_cont_u32_symbol(&resolved_meta.name, &resolved_meta);
        let is_dequant_q4_k_f16 =
            is_ggml_dequant_q4_k_f16_symbol(&resolved_meta.name, &resolved_meta);
        let is_dequant_q5_k_f16 =
            is_ggml_dequant_q5_k_f16_symbol(&resolved_meta.name, &resolved_meta);
        let is_dequant_iq4_xs_f16 =
            is_ggml_dequant_iq4_xs_f16_symbol(&resolved_meta.name, &resolved_meta);
        let is_cvt_f32_to_f16_v4 =
            is_ggml_cvt_f32_to_f16_v4_symbol(&resolved_meta.name, &resolved_meta);
        let is_cvt_f16_to_f32_v4 =
            is_ggml_cvt_f16_to_f32_v4_symbol(&resolved_meta.name, &resolved_meta);
        let dsv4_hc_pre_symbol =
            parse_ggml_dsv4_hc_pre_symbol(&resolved_meta.name, &resolved_meta);
        let dsv4_hc_post_symbol =
            parse_ggml_dsv4_hc_post_symbol(&resolved_meta.name, &resolved_meta);
        let quantize_mmq_symbol =
            parse_ggml_quantize_mmq_symbol(&resolved_meta.name, &resolved_meta);
        let mm_ids_helper_symbol =
            parse_ggml_mm_ids_helper_symbol(&resolved_meta.name, &resolved_meta);
        let moe_weighted_reduction_symbol =
            parse_ggml_moe_weighted_reduction_symbol(&resolved_meta.name, &resolved_meta);
        let ssm_conv_state_symbol =
            parse_ggml_ssm_conv_state_symbol(&resolved_meta.name, &resolved_meta);
        let kf = KernelFunction {
            name: resolved_meta.name.clone(),
            handle,
            warp_packed_handle,
            warp_packed_lds_bytes,
            mmvq_symbol,
            mmq_symbol,
            mmq_few_symbol,
            is_mmq_fixup,
            fattn_tile_symbol,
            is_fattn_stream_k,
            is_fattn_stream_k_fixup,
            is_fattn_combine,
            bf16_gemv_symbol,
            topk_moe_symbol,
            gdn_symbol,
            gdn_mma_symbol,
            is_concat_non_cont_u32,
            is_dequant_q4_k_f16,
            is_dequant_q5_k_f16,
            is_dequant_iq4_xs_f16,
            is_cvt_f32_to_f16_v4,
            is_cvt_f16_to_f32_v4,
            dsv4_hc_pre_symbol,
            dsv4_hc_post_symbol,
            quantize_mmq_symbol,
            mm_ids_helper_symbol,
            moe_weighted_reduction_symbol,
            ssm_conv_state_symbol,
            metadata: resolved_meta,
            ir_kernel,
            tier: artifact.tier,
            regalloc,
        };

        let mut ck_guard = lazy
            .compiled_kernels
            .lock()
            .expect("lazy compiled_kernels lock");
        if let Some(raced) = ck_guard.get(name).cloned() {
            drop(ck_guard);
            let _ = lazy.backend.unload_code_object(code_object);
            return Ok(raced);
        }
        ck_guard.insert(name.to_owned(), kf.clone());
        drop(ck_guard);
        lazy.code_objects
            .lock()
            .expect("lazy code_objects lock")
            .push(code_object);
        Ok(kf)
    }

    pub(crate) fn lazy_kernel_count(&self) -> Option<usize> {
        self.lazy.as_ref().map(|l| l.entries.len())
    }

    pub(crate) fn drain_lazy_resources(&self) -> (Vec<KernelHandle>, Vec<CodeObjectId>) {
        let Some(lazy) = &self.lazy else {
            return (Vec::new(), Vec::new());
        };
        let handles = lazy
            .compiled_kernels
            .lock()
            .expect("lazy compiled_kernels lock")
            .drain()
            .map(|(_, kf)| kf.handle)
            .collect();
        let objs = lazy
            .code_objects
            .lock()
            .expect("lazy code_objects lock")
            .drain(..)
            .collect();
        (handles, objs)
    }
}

/// Returns total LDS allocation (bytes) combining static LDS (`fixed`) and launch dynamic
/// shared memory (`dynamic`), 16-byte aligned before appending dynamic `.extern .shared`.
pub(crate) const fn effective_group_segment_size(fixed: u32, dynamic: u32) -> u32 {
    if dynamic > 0 {
        let aligned_fixed = fixed.saturating_add(15) & !15;
        aligned_fixed.saturating_add(dynamic)
    } else {
        fixed
    }
}

/// Packs ordered argument byte slices into an AMDGPU `kernarg` segment buffer
/// matching `meta.args` offsets and `meta.kernarg_segment_size`.
pub fn pack_kernargs_into(
    meta: &KernelMetadata,
    arg_slices: &[&[u8]],
    dst: &mut [u8],
) -> Result<(), RuntimeError> {
    if arg_slices.len() < meta.args.len() {
        return Err(RuntimeError::InvalidArgument(format!(
            "kernel '{}' expects {} arguments, got {}",
            meta.name,
            meta.args.len(),
            arg_slices.len()
        )));
    }
    dst.fill(0);
    for (arg_meta, bytes) in meta.args.iter().zip(arg_slices.iter()) {
        let start = arg_meta.offset as usize;
        let size = arg_meta.size as usize;
        let end = start + size;
        if end > dst.len() {
            return Err(RuntimeError::InvalidArgument(format!(
                "kernel '{}' argument '{}' exceeds kernarg segment size",
                meta.name, arg_meta.name
            )));
        }
        let copy_len = bytes.len().min(size);
        dst[start..start + copy_len].copy_from_slice(&bytes[..copy_len]);
    }
    Ok(())
}

pub fn pack_kernargs(meta: &KernelMetadata, arg_slices: &[&[u8]]) -> Result<Vec<u8>, RuntimeError> {
    let mut buf = vec![0u8; meta.kernarg_segment_size as usize];
    pack_kernargs_into(meta, arg_slices, &mut buf)?;
    Ok(buf)
}
