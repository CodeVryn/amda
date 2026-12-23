//! Native AMDGPU Wave64 / Wave32 Quantized GEMV & `ggml` `mul_mat_vec_q` LLVM IR emitter.
//!
//! Emits a single multi-entry `amdgcn-amd-amdhsa` HSACO module containing:
//! 1. [`Q4_GEMV_KERNEL_NAME`] (`amda_q4_gemv_f32`): standalone `Q4_0 × F32 -> F32` C ABI kernel.
//! 2. `amda_ggml_mmvq_{w64,w256}_{q4_0,q8_0,q4_k,q6_k}`: hardware `sdot4`/`sudot4` Wave64/Wave32
//!    `{Q4_0, Q8_0, Q4_K, Q6_K} × Q8_1 -> F32` kernels supporting multi-channel GQA, optional
//!    `x_bias`, and fused `Gate + Up + {SwiGLU, GEGLU, SwiGLU-OAI, SwiGLU-Clamp}` epilogues.
//! 3. `amda_ggml_mmvq_qkv3_{w64,w256}_{q4_0,q8_0,q4_k,q6_k}`: horizontal 2-way / 3-way fused
//!    multi-projection (`Q + K + V` or `Gate + Up`) kernels sharing a single `Q8_1` activation
//!    vector across all output rows in one AQL dispatch.

use amda_elf::{IsaTarget, KernelArgMetadata, KernelMetadata, ValueKind};
use std::fmt::Write as _;

/// Sentinel string passed to `cuModuleLoadData` to request the native quantized GEMV module.
pub const Q4_GEMV_MODULE_SENTINEL: &str = "; AMDA_Q4_GEMV_MODULE";
/// Versioned AOT / artifact-cache key tag for the multi-kernel quantized GEMV module.
pub const Q4_GEMV_AOT_TAG: &[u8] = b"; AMDA_Q4_GEMV_MODULE v36";
/// Previous embedded AOT tag retained for hosts without external LLVM (e.g. macOS tests).
pub const Q4_GEMV_PREV_AOT_TAG: &[u8] = b"; AMDA_Q4_GEMV_MODULE v35";
/// Maximum contraction width `K` (`ncols_x`) supported by native `mmvq` (`909 * 32 = 29,088`).
pub const GGML_MMVQ_MAX_LDS_NCOLS: u32 = 29_088;
/// Exported kernel symbol name for native `Q4_0 × F32 -> F32` GEMV.
pub const Q4_GEMV_KERNEL_NAME: &str = "amda_q4_gemv_f32";
/// Exported kernel symbol name for fused `RMSNorm(F32) + Quantize(Q8_1)` (`1` WG of `256` threads).
pub const GGML_RMS_NORM_Q8_1_KERNEL_NAME: &str = "amda_ggml_rms_norm_q8_1";
/// Workgroup thread count for [`GGML_RMS_NORM_Q8_1_KERNEL_NAME`].
pub const GGML_RMS_NORM_Q8_1_THREADS: u32 = 256;
/// Static LDS bytes for [`GGML_RMS_NORM_Q8_1_KERNEL_NAME`] (`[8 x float]` = `32` B).
pub const GGML_RMS_NORM_Q8_1_LDS_BYTES: u32 = 32;
/// Kernarg segment byte size for [`GGML_RMS_NORM_Q8_1_KERNEL_NAME`] (`5` pointers + `8` scalars = `72` B).
pub const GGML_RMS_NORM_Q8_1_KERNARG_BYTES: u32 = 72;
/// Exported kernel symbol name for fused `FlashAttnCombine + Quantize(Q8_1)` (`n_heads` WGs of `128` threads).
pub const GGML_FATTN_COMBINE_Q8_1_KERNEL_NAME: &str = "amda_ggml_fattn_combine_q8_1";
/// Workgroup thread count for [`GGML_FATTN_COMBINE_Q8_1_KERNEL_NAME`].
pub const GGML_FATTN_COMBINE_Q8_1_THREADS: u32 = 128;
/// Static LDS bytes for [`GGML_FATTN_COMBINE_Q8_1_KERNEL_NAME`] (`[256 x float]` = `1,024` B).
pub const GGML_FATTN_COMBINE_Q8_1_LDS_BYTES: u32 = 1_024;
/// Kernarg segment byte size for [`GGML_FATTN_COMBINE_Q8_1_KERNEL_NAME`] (`4` pointers + `4` scalars = `48` B).
pub const GGML_FATTN_COMBINE_Q8_1_KERNARG_BYTES: u32 = 48;
/// Exported kernel symbol name for fused `FFN Gate+Up+GLU + Quantize(Q8_1)` (`Q4_0`, `nrows/32` WGs of `512` threads).
pub const GGML_MMVQ_GLU_Q8_1_KERNEL_NAME: &str = "amda_ggml_mmvq_glu_q8_1_q4_0";

/// Returns the native fused `FFN Gate+Up+GLU + Quantize(Q8_1)` kernel name for `qtype`.
#[must_use]
pub fn ggml_mmvq_glu_q8_1_kernel_name(qtype: GgmlMmQuantType) -> String {
    format!("amda_ggml_mmvq_glu_q8_1_{}", qtype.suffix())
}
/// Workgroup thread count for [`GGML_MMVQ_GLU_Q8_1_KERNEL_NAME`].
pub const GGML_MMVQ_GLU_Q8_1_THREADS: u32 = 512;

/// Returns the workgroup thread count for `amda_ggml_mmvq_glu_q8_1_<qtype>` (`256` for 256-weight
/// K-quants to maximize CU occupancy; `512` for 32-weight types).
#[must_use]
pub const fn ggml_mmvq_glu_q8_1_threads(qtype: GgmlMmQuantType) -> u32 {
    if qtype.qk() == 256 {
        256
    } else {
        GGML_MMVQ_GLU_Q8_1_THREADS
    }
}
/// Static LDS bytes on Wave64 for [`GGML_MMVQ_GLU_Q8_1_KERNEL_NAME`] (`[32 x float]` = `128` B).
pub const GGML_MMVQ_GLU_Q8_1_LDS_BYTES: u32 = 128;
/// Kernarg segment byte size for [`GGML_MMVQ_GLU_Q8_1_KERNEL_NAME`] (`5` pointers + `6` scalars = `64` B).
pub const GGML_MMVQ_GLU_Q8_1_KERNARG_BYTES: u32 = 64;
/// Exported kernel symbol name for fused `RoPE(Q) + RoPE_SetRows(K) + SetRows(V)` (`n_heads_q + n_heads_k + 1` WGs of `64` threads).
pub const GGML_ROPE_QK_SET_ROWS_V_KERNEL_NAME: &str = "amda_ggml_rope_qk_set_rows_v";
/// Workgroup thread count for [`GGML_ROPE_QK_SET_ROWS_V_KERNEL_NAME`].
pub const GGML_ROPE_QK_SET_ROWS_V_THREADS: u32 = 64;
/// Kernarg segment byte size for [`GGML_ROPE_QK_SET_ROWS_V_KERNEL_NAME`] (`9` pointers + `11` scalars = `116` B).
pub const GGML_ROPE_QK_SET_ROWS_V_KERNARG_BYTES: u32 = 116;
/// Output rows computed per `256`-thread workgroup in [`Q4_GEMV_KERNEL_NAME`].
pub const Q4_GEMV_ROWS_PER_BLOCK: u32 = 4;
/// Static LDS bytes per workgroup in [`Q4_GEMV_KERNEL_NAME`] (`[4 x float]` = 16 B).
pub const Q4_GEMV_LDS_BYTES: u32 = 16;
/// Kernarg segment byte size for [`Q4_GEMV_KERNEL_NAME`] (`3` pointers + `2` `u32` = `32` B).
pub const Q4_GEMV_KERNARG_BYTES: u32 = 32;
/// Kernarg segment byte size for `amda_ggml_mmvq_*` (`10` pointers + `20` scalars = `160` B).
pub const GGML_MMVQ_KERNARG_BYTES: u32 = 160;
/// Flag bit in `mmvq` kernarg offset `108` (`_reserved` / flags): inline `F32 -> Q8_1` activation source.
pub const GGML_MMVQ_FLAG_F32_SRC: u32 = 1;
/// Flag bit in `mmvq` kernarg offset `108` (`_reserved` / flags): multiply final `dst` output by `dst_scale` (offset `156`).
pub const GGML_MMVQ_FLAG_DST_SCALE: u32 = 2;
/// Kernarg segment byte size for `amda_ggml_mmvq_qkv3_*` (`10` pointers + `8` scalars = `112` B).
pub const GGML_MMVQ_QKV3_KERNARG_BYTES: u32 = 112;

const Q4_DATALAYOUT: &str = concat!(
    "e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-p8:128:128-",
    "i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-",
    "n32:64-S32-A5-G1-ni:7:8"
);

/// Exported kernel symbol name for optional `W256` inline `F32 -> Q8_1` LDS `Q8_0` MMVQ.
pub const GGML_MMVQ_W256_F32_Q8_0_KERNEL_NAME: &str = "amda_ggml_mmvq_w256_f32_q8_0";

/// `AMDA_Q4_GEMV_MODULE` kernel count (`1` + `16` mmvq + `16` qkv3 + `1` rms + `1` fattn_combine + `8` glu_q8_1 + `1` rope + `1` w256_f32_q8_0 + hybrid_ops).
pub const Q4_GEMV_KERNEL_COUNT: usize = 45 + crate::hybrid_ops::HYBRID_OPS_KERNEL_COUNT;
/// Legacy `v35` embedded AOT kernel count (prior to Track-3 v36 kernels).
pub const Q4_GEMV_V35_KERNEL_COUNT: usize = 45 + 23;
/// Legacy `v30` embedded AOT kernel count (prior to optional `unary_gated_sigmoid_q8_1_f32`).
pub const Q4_GEMV_V30_KERNEL_COUNT: usize = 45 + 22;
/// Legacy `v29` embedded AOT kernel count (prior to optional `unary_silu_add_f32`).
pub const Q4_GEMV_V29_KERNEL_COUNT: usize = 45 + 21;
/// Legacy `v28` embedded AOT kernel count (prior to optional `quantize_q8_1_f32`).
pub const Q4_GEMV_V28_KERNEL_COUNT: usize = 45 + 20;
/// Legacy `v27` embedded AOT kernel count (prior to optional `unary_silu_q8_1` and `mmvq_w256_f32_q8_0`).
pub const Q4_GEMV_V27_KERNEL_COUNT: usize = 44 + 19;
/// Legacy `v26` embedded AOT kernel count (prior to optional `unary_gated_mmq_q8_1_d4` and `rms_norm_f32_w64`).
pub const Q4_GEMV_LEGACY_KERNEL_COUNT: usize = 44 + 17;

/// Supported `ggml_type` quantized weight formats for native `mul_mat_vec_q` acceleration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GgmlMmQuantType {
    /// `GGML_TYPE_Q4_0 = 2` (`32` weights / `18` B).
    Q4_0,
    /// `GGML_TYPE_Q4_1 = 3` (`32` weights / `20` B).
    Q4_1,
    /// `GGML_TYPE_Q8_0 = 8` (`32` weights / `34` B).
    Q8_0,
    /// `GGML_TYPE_Q4_K = 12` (`256` weights / `144` B).
    Q4K,
    /// `GGML_TYPE_Q5_K = 13` (`256` weights / `176` B).
    Q5K,
    /// `GGML_TYPE_Q6_K = 14` (`256` weights / `210` B).
    Q6K,
    /// `GGML_TYPE_IQ4_NL = 20` (`32` weights / `18` B).
    Iq4Nl,
    /// `GGML_TYPE_IQ4_XS = 23` (`256` weights / `136` B).
    Iq4Xs,
}

impl GgmlMmQuantType {
    /// All supported quantized weight formats emitted into the native MMVQ module.
    pub const ALL: [Self; 8] = [
        Self::Q4_0,
        Self::Q4_1,
        Self::Q8_0,
        Self::Q4K,
        Self::Q5K,
        Self::Q6K,
        Self::Iq4Nl,
        Self::Iq4Xs,
    ];
    /// Quantized weight formats emitted into the Matrix-Core MMQ module.
    pub const MMQ_ALL: [Self; 7] = [
        Self::Q4_0,
        Self::Q4_1,
        Self::Q8_0,
        Self::Q4K,
        Self::Q5K,
        Self::Q6K,
        Self::Iq4Xs,
    ];

    /// Maps a numeric `enum ggml_type` discriminant to [`GgmlMmQuantType`].
    pub const fn from_ggml_type_id(id: u32) -> Option<Self> {
        match id {
            2 => Some(Self::Q4_0),
            3 => Some(Self::Q4_1),
            8 => Some(Self::Q8_0),
            12 => Some(Self::Q4K),
            13 => Some(Self::Q5K),
            14 => Some(Self::Q6K),
            20 => Some(Self::Iq4Nl),
            23 => Some(Self::Iq4Xs),
            _ => None,
        }
    }

    /// Short symbol suffix used in exported kernel names.
    pub const fn suffix(self) -> &'static str {
        match self {
            Self::Q4_0 => "q4_0",
            Self::Q4_1 => "q4_1",
            Self::Q8_0 => "q8_0",
            Self::Q4K => "q4_k",
            Self::Q5K => "q5_k",
            Self::Q6K => "q6_k",
            Self::Iq4Nl => "iq4_nl",
            Self::Iq4Xs => "iq4_xs",
        }
    }

    /// Number of scalar weights per quantized weight block (`qk`).
    pub const fn qk(self) -> u32 {
        match self {
            Self::Q4_0 | Self::Q4_1 | Self::Q8_0 | Self::Iq4Nl => 32,
            Self::Q4K | Self::Q5K | Self::Q6K | Self::Iq4Xs => 256,
        }
    }

    /// Byte size of one quantized weight block (`sizeof(block_q*)`).
    pub const fn block_bytes(self) -> u32 {
        match self {
            Self::Q4_0 | Self::Iq4Nl => 18,
            Self::Q4_1 => 20,
            Self::Q8_0 => 34,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::Iq4Xs => 136,
        }
    }
}

/// Workgroup wave-cooperation & occupancy tier for native Wave64/Wave32 `mmvq` kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MmvqWaveWidth {
    /// Single-row `64`-thread (`1`-Wave64) workgroup (`nrows_dst < 2,432`, `2,304`-byte optional
    /// `lds_vy` for `flags = 1` fused quantize, `0` barriers & pure `addrspace(1)` when `flags = 0`).
    W64,
    /// Multi-row `128`-thread (`2`-Wave64, `2` rows/Wave64 = `4` rows/WG) zero-barrier workgroup
    /// (`nrows_dst >= 2,432`, `0` B LDS on Wave64, `0` barriers, shared `vy` in VGPRs across rows).
    W256,
}

impl MmvqWaveWidth {
    /// All workgroup width variants emitted into the native module.
    pub const ALL: [Self; 2] = [Self::W64, Self::W256];

    /// Selects `W64` (`1` row/WG, `0` B fixed LDS on Wave64 = `16` WGs/CU across all `304` CUs)
    /// when `nrows_dst < 4,864`, and `W256` (`4` rows/WG, `2` rows/Wave64, `0` barriers) on wider
    /// projections (`FFN Gate+Up` and `LM head`).
    pub const fn select_for_shape(_ncols_x: u32, nrows_dst: u32) -> Self {
        if nrows_dst < 4864 {
            Self::W64
        } else {
            Self::W256
        }
    }

    /// Selects `W64` for 256-weight superblock GLU launches (`1` row × `2` matrices per Wave64
    /// avoids `W256` VGPR pressure and saturates CUs on `nrows <= 17408`).
    pub fn select_for_launch(
        qtype: GgmlMmQuantType,
        ncols_x: u32,
        nrows_dst: u32,
        has_gate: bool,
    ) -> Self {
        if has_gate
            && qtype.qk() == 256
            && nrows_dst <= 17_408
            && std::env::var("AMDA_MMVQ_K256_GLU_W64").as_deref() != Ok("0")
        {
            return Self::W64;
        }
        Self::select_for_shape(ncols_x, nrows_dst)
    }

    /// Selects `W64` for `K <= 2,048` and `W256` for wider rows.
    pub const fn select_for_ncols(ncols_x: u32) -> Self {
        if ncols_x <= 2048 {
            Self::W64
        } else {
            Self::W256
        }
    }

    /// Maximum `ncols_x` (`K`) supported by `flags = 1` dynamic LDS `vy` staging (`5,120` for `W64`).
    pub const fn max_lds_ncols(self) -> u32 {
        match self {
            Self::W64 => 5120,
            Self::W256 => GGML_MMVQ_MAX_LDS_NCOLS,
        }
    }

    /// Number of static `i32` words in `lds_vy` (`0`; `W64` uses dynamic `@amda_mmvq_dyn_lds` only when `flags = 1`).
    pub const fn lds_vy_words(self) -> u32 {
        let _ = self;
        0
    }

    /// Workgroup flat thread count (`64` for `W64`, `128` for `W256`).
    pub const fn threads(self) -> u32 {
        match self {
            Self::W64 => 64,
            Self::W256 => 128,
        }
    }

    /// Cooperating lanes reducing each output row (`64` = `1` Wave64 for both `W64` and `W256`).
    pub const fn lane_width(self) -> u32 {
        64
    }

    /// Number of output rows computed per workgroup (`1` for `W64`, `4` for `W256`).
    pub const fn rows_per_wg(self) -> u32 {
        match self {
            Self::W64 => 1,
            Self::W256 => 4,
        }
    }

    /// Workgroup count along `grid.x` needed to cover `nrows` output rows.
    pub const fn grid_x_for_rows(self, nrows: u32) -> u32 {
        nrows.div_ceil(self.rows_per_wg())
    }

    /// Symbol tag (`"w64"` or `"w256"`).
    pub const fn tag(self) -> &'static str {
        match self {
            Self::W64 => "w64",
            Self::W256 => "w256",
        }
    }

    const fn padded_lds_vy_words(self) -> u32 {
        let _ = self;
        0
    }

    /// Fixed LDS bytes required for single/GLU `amda_ggml_mmvq_*` on `target` (`0` on Wave64).
    pub const fn lds_bytes(self, target: IsaTarget) -> u32 {
        match self {
            Self::W64 => {
                if target.native_wave_size() == 64 {
                    0
                } else {
                    16
                }
            }
            Self::W256 => {
                if target.native_wave_size() == 64 {
                    0
                } else {
                    32
                }
            }
        }
    }

    /// Fixed LDS bytes required for fused `amda_ggml_mmvq_qkv3_*` on `target` (`0` on Wave64).
    pub const fn qkv3_lds_bytes(self, target: IsaTarget) -> u32 {
        match self {
            Self::W64 => {
                if target.native_wave_size() == 64 {
                    0
                } else {
                    16
                }
            }
            Self::W256 => {
                if target.native_wave_size() == 64 {
                    0
                } else {
                    16
                }
            }
        }
    }
}

/// Returns the exported symbol name for the single/GLU native `mmvq` kernel.
pub fn ggml_mmvq_kernel_name(width: MmvqWaveWidth, qtype: GgmlMmQuantType) -> String {
    format!("amda_ggml_mmvq_{}_{}", width.tag(), qtype.suffix())
}

/// Returns the exported symbol name for the 2-way/3-way horizontal fused `Q+K+V` `mmvq` kernel.
pub fn ggml_mmvq_qkv3_kernel_name(width: MmvqWaveWidth, qtype: GgmlMmQuantType) -> String {
    format!("amda_ggml_mmvq_qkv3_{}_{}", width.tag(), qtype.suffix())
}

/// Verified upstream `llama.cpp` `mul_mat_vec_q` host-to-device PTX parameter ABI.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlMmvqAbi {
    /// `llama.cpp` `b5062` 7-parameter `(vx, vy, dst, ncols_x, nrows_x, nrows_y, nrows_dst)` ABI.
    V1B5062,
    /// `llama.cpp` `master` 19-parameter stride + `ggml_cuda_mm_fusion_args_device` ABI.
    V2Master {
        /// Whether template parameter `has_fusion` is `true` (`Lb1E`).
        has_fusion: bool,
        /// Whether template parameter `small_k` is `true` (`Lb1E`, `rows_per_block = nwarps`).
        small_k: bool,
    },
    /// `llama.cpp` `e1d0e16+` 20-parameter ABI adding `ggml_type type_dst` (`a[5]`) after `dst` (`a[4]`).
    V3Master {
        /// Whether template parameter `has_fusion` is `true` (`Lb1E`).
        has_fusion: bool,
        /// Whether template parameter `small_k` is `true` (`Lb1E`, `rows_per_block = nwarps`).
        small_k: bool,
    },
    /// `llama.cpp` `b13603+` 21-parameter ABI adding `uint32_t nrows_dst` (`a[7]`) after `ncols_x` (`a[6]`).
    V4Master {
        /// Whether template parameter `has_fusion` is `true` (`Lb1E`).
        has_fusion: bool,
        /// Whether template parameter `small_k` is `true` (`Lb1E`, `rows_per_block = nwarps`).
        small_k: bool,
    },
}

/// Parsed and ABI-verified `mul_mat_vec_q` PTX symbol descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParsedGgmlMmvqSymbol {
    /// Quantized weight block format.
    pub qtype: GgmlMmQuantType,
    /// Verified host parameter layout.
    pub abi: GgmlMmvqAbi,
}

/// Decoded single-launch `mul_mat_vec_q` parameters ready for native Wave64 dispatch or graph fusion.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedGgmlMmvqLaunch {
    /// Quantized weight format.
    pub qtype: GgmlMmQuantType,
    /// Selected Wave64/Wave32 workgroup width (`64` or `256`).
    pub width: MmvqWaveWidth,
    /// Native `160`-byte `amda_ggml_mmvq_*` kernarg payload.
    pub kernarg: [u8; GGML_MMVQ_KERNARG_BYTES as usize],
    /// Native grid dimensions `[ceil(rows / rows_per_wg), grid_y, grid_z]`.
    pub grid_dim: [u32; 3],
    /// Native block dimensions `[64 | 128, 1, 1]`.
    pub block_dim: [u32; 3],
    /// Quantized weight pointer (`vx`).
    pub vx_ptr: u64,
    /// Quantized `Q8_1` activation pointer (`vy`).
    pub vy_ptr: u64,
    /// Output `f32` destination pointer (`dst`).
    pub dst_ptr: u64,
    /// Optional `f32` bias pointer (`x_bias`).
    pub x_bias_ptr: u64,
    /// Optional fused gate weight pointer (`vgate`).
    pub gate_ptr: u64,
    /// Optional fused gate bias pointer (`gate_bias`).
    pub gate_bias_ptr: u64,
    /// Optional MoE expert index pointer (`ids`).
    pub ids_ptr: u64,
    /// Optional MoE shared-expert up weight pointer (`fusion.shared_up`).
    pub shared_up_ptr: u64,
    /// Contraction dimension `K` (`ncols_x`).
    pub ncols_x: u32,
    /// Output row count (`nrows_dst`).
    pub nrows_dst: u32,
    /// Row stride of `vx` in quantized weight blocks.
    pub stride_row_x: u32,
    /// `ggml_glu_op` code when `gate_ptr != 0`.
    pub glu_op: u32,
    /// Clamp limit for `SWIGLU_CLAMP`.
    pub glu_limit: f32,
    /// `true` when MoE routing (`ids_ptr != 0` or `shared_up_ptr != 0`) is active.
    pub is_moe: bool,
    /// `true` when `grid_y == 1 && grid_z == 1 && gate_ptr == 0 && !is_moe` (eligible for `Q+K+V` / `Gate+Up` fusion).
    pub is_simple_1d: bool,
}

impl DecodedGgmlMmvqLaunch {
    /// Select the native geometry for a single projection after ABI validation.
    /// On gfx1201, four rows per workgroup amortize activation loads for
    /// 1,024-row dense Q8 projections, including K=2,560 for Qwen3-4B.
    /// At 2,048 rows the single-row kernel wins again. Keep gate, MoE and
    /// QKV dispatch unchanged.
    #[must_use]
    pub fn for_target(mut self, target: IsaTarget) -> Self {
        if target == IsaTarget::Gfx1201
            && self.qtype == GgmlMmQuantType::Q8_0
            && self.is_simple_1d
            && matches!(self.ncols_x, 1024 | 2048 | 2560 | 3072)
            && self.nrows_dst == 1024
        {
            self.width = MmvqWaveWidth::W256;
            self.grid_dim[0] = self.width.grid_x_for_rows(self.nrows_dst);
            self.block_dim[0] = self.width.threads();
        }
        self
    }
}

/// Verifies whether `(name, meta)` is an interceptable `ncols_dst == 1` `llama.cpp` `mul_mat_vec_q`
/// kernel using generic Itanium template tokenization (tolerating trailing template params).
pub fn parse_ggml_mmvq_symbol(name: &str, meta: &KernelMetadata) -> Option<ParsedGgmlMmvqSymbol> {
    crate::ggml_fingerprint::fingerprint_ggml_mmvq(name, meta, None)
}

/// Structural + Itanium fingerprinter accepting an optional lowered [`crate::IrKernel`].
pub fn parse_ggml_mmvq_structural(
    name: &str,
    meta: &KernelMetadata,
    ir: Option<&crate::IrKernel>,
) -> Option<ParsedGgmlMmvqSymbol> {
    crate::ggml_fingerprint::fingerprint_ggml_mmvq(name, meta, ir)
}

fn read_le_u32(buf: &[u8], off: usize) -> Option<u32> {
    let s = buf.get(off..off.checked_add(4)?)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_le_u64(buf: &[u8], off: usize) -> Option<u64> {
    let s = buf.get(off..off.checked_add(8)?)?;
    Some(u64::from_le_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

#[allow(clippy::too_many_arguments)]
fn pack_single_mmvq_kernarg(
    vx_ptr: u64,
    vy_ptr: u64,
    dst_ptr: u64,
    x_bias_ptr: u64,
    gate_ptr: u64,
    gate_bias_ptr: u64,
    ncols_x: u32,
    nrows_dst: u32,
    stride_row_x: u32,
    stride_col_y: u32,
    stride_col_dst: u32,
    channel_ratio_d: u32,
    stride_channel_x: u32,
    stride_channel_y: u32,
    stride_channel_dst: u32,
    sample_ratio_d: u32,
    stride_sample_x: u32,
    stride_sample_y: u32,
    stride_sample_dst: u32,
    glu_op: u32,
    glu_limit: f32,
    ids_ptr: u64,
    shared_up_ptr: u64,
    shared_gate_ptr: u64,
    shared_dst_ptr: u64,
    nchannels_y: u32,
    shared_stride_col_dst: u32,
    n_routed_experts: u32,
) -> [u8; GGML_MMVQ_KERNARG_BYTES as usize] {
    let mut ka = [0u8; GGML_MMVQ_KERNARG_BYTES as usize];
    ka[0..8].copy_from_slice(&vx_ptr.to_le_bytes());
    ka[8..16].copy_from_slice(&vy_ptr.to_le_bytes());
    ka[16..24].copy_from_slice(&dst_ptr.to_le_bytes());
    ka[24..32].copy_from_slice(&x_bias_ptr.to_le_bytes());
    ka[32..40].copy_from_slice(&gate_ptr.to_le_bytes());
    ka[40..48].copy_from_slice(&gate_bias_ptr.to_le_bytes());
    ka[48..52].copy_from_slice(&ncols_x.to_le_bytes());
    ka[52..56].copy_from_slice(&nrows_dst.to_le_bytes());
    ka[56..60].copy_from_slice(&stride_row_x.to_le_bytes());
    ka[60..64].copy_from_slice(&stride_col_y.to_le_bytes());
    ka[64..68].copy_from_slice(&stride_col_dst.to_le_bytes());
    ka[68..72].copy_from_slice(&channel_ratio_d.max(1).to_le_bytes());
    ka[72..76].copy_from_slice(&stride_channel_x.to_le_bytes());
    ka[76..80].copy_from_slice(&stride_channel_y.to_le_bytes());
    ka[80..84].copy_from_slice(&stride_channel_dst.to_le_bytes());
    ka[84..88].copy_from_slice(&sample_ratio_d.max(1).to_le_bytes());
    ka[88..92].copy_from_slice(&stride_sample_x.to_le_bytes());
    ka[92..96].copy_from_slice(&stride_sample_y.to_le_bytes());
    ka[96..100].copy_from_slice(&stride_sample_dst.to_le_bytes());
    ka[100..104].copy_from_slice(&glu_op.to_le_bytes());
    ka[104..108].copy_from_slice(&glu_limit.to_bits().to_le_bytes());
    ka[112..120].copy_from_slice(&ids_ptr.to_le_bytes());
    ka[120..128].copy_from_slice(&shared_up_ptr.to_le_bytes());
    ka[128..136].copy_from_slice(&shared_gate_ptr.to_le_bytes());
    ka[136..144].copy_from_slice(&shared_dst_ptr.to_le_bytes());
    ka[144..148].copy_from_slice(&nchannels_y.max(1).to_le_bytes());
    ka[148..152].copy_from_slice(&shared_stride_col_dst.to_le_bytes());
    ka[152..156].copy_from_slice(&n_routed_experts.to_le_bytes());
    ka
}

/// Decodes an intercepted `mul_mat_vec_q` launch's packed PTX kernargs and launch dimensions into
/// a native [`DecodedGgmlMmvqLaunch`], supporting dense, fused-GLU, and MoE (`ids != null`,
/// `shared_up != null`) dispatches. Returns `None` on unsupported types/biases or non-aligned `ncols_x`.
pub fn decode_ggml_mmvq_launch(
    parsed: ParsedGgmlMmvqSymbol,
    meta: &KernelMetadata,
    orig_grid: [u32; 3],
    orig_block: [u32; 3],
    ptx_kernargs: &[u8],
) -> Option<DecodedGgmlMmvqLaunch> {
    let qk = parsed.qtype.qk();
    match parsed.abi {
        GgmlMmvqAbi::V1B5062 => {
            if orig_grid[1] != 1 || orig_grid[2] != 1 {
                return None;
            }
            let a = &meta.args;
            let vx_ptr = read_le_u64(ptx_kernargs, a[0].offset as usize)?;
            let vy_ptr = read_le_u64(ptx_kernargs, a[1].offset as usize)?;
            let dst_ptr = read_le_u64(ptx_kernargs, a[2].offset as usize)?;
            let ncols_x = read_le_u32(ptx_kernargs, a[3].offset as usize)?;
            let nrows_x = read_le_u32(ptx_kernargs, a[4].offset as usize)?;
            let nrows_y = read_le_u32(ptx_kernargs, a[5].offset as usize)?;
            let nrows_dst = read_le_u32(ptx_kernargs, a[6].offset as usize)?;
            if vx_ptr == 0
                || vy_ptr == 0
                || dst_ptr == 0
                || ncols_x == 0
                || ncols_x > GGML_MMVQ_MAX_LDS_NCOLS
                || !ncols_x.is_multiple_of(qk)
                || nrows_x == 0
                || nrows_dst == 0
            {
                return None;
            }
            let effective_rows = nrows_x.min(nrows_dst);
            let stride_row_x = ncols_x / qk;
            let stride_col_y = nrows_y / 32;
            let width = MmvqWaveWidth::select_for_shape(ncols_x, effective_rows);
            let kernarg = pack_single_mmvq_kernarg(
                vx_ptr,
                vy_ptr,
                dst_ptr,
                0,
                0,
                0,
                ncols_x,
                effective_rows,
                stride_row_x,
                stride_col_y,
                nrows_dst,
                1,
                0,
                0,
                0,
                1,
                0,
                0,
                0,
                0,
                0.0,
                0,
                0,
                0,
                0,
                1,
                0,
                u32::MAX,
            );
            Some(DecodedGgmlMmvqLaunch {
                qtype: parsed.qtype,
                width,
                kernarg,
                grid_dim: [width.grid_x_for_rows(effective_rows), 1, 1],
                block_dim: [width.threads(), 1, 1],
                vx_ptr,
                vy_ptr,
                dst_ptr,
                x_bias_ptr: 0,
                gate_ptr: 0,
                gate_bias_ptr: 0,
                ids_ptr: 0,
                shared_up_ptr: 0,
                ncols_x,
                nrows_dst: effective_rows,
                stride_row_x,
                glu_op: 0,
                glu_limit: 0.0,
                is_moe: false,
                is_simple_1d: true,
            })
        }
        GgmlMmvqAbi::V2Master {
            has_fusion,
            small_k,
        }
        | GgmlMmvqAbi::V3Master {
            has_fusion,
            small_k,
        }
        | GgmlMmvqAbi::V4Master {
            has_fusion,
            small_k,
        } => {
            let is_v3 = matches!(parsed.abi, GgmlMmvqAbi::V3Master { .. });
            let is_v4 = matches!(parsed.abi, GgmlMmvqAbi::V4Master { .. });
            let s = if is_v4 { 2usize } else { usize::from(is_v3) };
            let a = &meta.args;
            let vx_ptr = read_le_u64(ptx_kernargs, a[0].offset as usize)?;
            let vy_ptr = read_le_u64(ptx_kernargs, a[1].offset as usize)?;
            let ids_ptr = read_le_u64(ptx_kernargs, a[2].offset as usize)?;
            if vx_ptr == 0 || vy_ptr == 0 {
                return None;
            }
            let fus_off = a[3].offset as usize;
            let (
                x_bias_ptr,
                gate_ptr,
                gate_bias_ptr,
                glu_op,
                glu_limit,
                shared_up_ptr,
                shared_gate_ptr,
                shared_dst_ptr,
                shared_stride_col_dst,
            ) = if has_fusion {
                let xb = read_le_u64(ptx_kernargs, fus_off)?;
                let gt = read_le_u64(ptx_kernargs, fus_off + 8)?;
                let gb = read_le_u64(ptx_kernargs, fus_off + 16)?;
                let xs = read_le_u64(ptx_kernargs, fus_off + 24)?;
                let gs = read_le_u64(ptx_kernargs, fus_off + 32)?;
                let op = read_le_u32(ptx_kernargs, fus_off + 40)?;
                let lim = f32::from_bits(read_le_u32(ptx_kernargs, fus_off + 44)?);
                let sh_up = read_le_u64(ptx_kernargs, fus_off + 48)?;
                let sh_gt = if a[3].size >= 64 {
                    read_le_u64(ptx_kernargs, fus_off + 56)?
                } else {
                    0
                };
                let sh_dst = if a[3].size >= 72 {
                    read_le_u64(ptx_kernargs, fus_off + 64)?
                } else {
                    0
                };
                let sh_sc = if a[3].size >= 76 {
                    read_le_u32(ptx_kernargs, fus_off + 72)?
                } else {
                    0
                };
                let x_bias_type = if a[3].size >= 80 {
                    read_le_u32(ptx_kernargs, fus_off + 76)?
                } else {
                    0
                };
                if xs != 0 || gs != 0 || (xb != 0 && x_bias_type != 0) {
                    return None;
                }
                if sh_up != 0 && (sh_dst == 0 || orig_grid[1] < 2) {
                    return None;
                }
                if (ids_ptr != 0 || sh_up != 0) && (xb != 0 || gb != 0) {
                    return None;
                }
                (xb, gt, gb, op, lim, sh_up, sh_gt, sh_dst, sh_sc)
            } else {
                (0, 0, 0, 0, 0.0, 0, 0, 0, 0)
            };
            let is_moe = ids_ptr != 0 || shared_up_ptr != 0;

            let dst_ptr = read_le_u64(ptx_kernargs, a[4].offset as usize)?;
            if is_v3 || is_v4 {
                // `V3Master`/`V4Master`: only intercept `GGML_TYPE_F32` (`type_dst == 0`) outputs.
                let type_dst = read_le_u32(ptx_kernargs, a[5].offset as usize)?;
                if type_dst != 0 {
                    return None;
                }
            }
            let ncols_x_idx = if is_v4 { 6 } else { 5 + s };
            let ncols_x = read_le_u32(ptx_kernargs, a[ncols_x_idx].offset as usize)?;
            if dst_ptr == 0
                || ncols_x == 0
                || ncols_x > GGML_MMVQ_MAX_LDS_NCOLS
                || !ncols_x.is_multiple_of(qk)
            {
                return None;
            }
            let nchannels_y = read_le_u32(ptx_kernargs, a[6 + s].offset as usize + 8)?.max(1);
            let stride_row_x = read_le_u32(ptx_kernargs, a[7 + s].offset as usize)?;
            let stride_col_y = read_le_u32(ptx_kernargs, a[8 + s].offset as usize)?;
            let stride_col_dst = read_le_u32(ptx_kernargs, a[9 + s].offset as usize)?;
            let channel_ratio_d = read_le_u32(ptx_kernargs, a[10 + s].offset as usize + 8)?.max(1);
            let stride_channel_x = read_le_u32(ptx_kernargs, a[11 + s].offset as usize)?;
            let stride_channel_y = read_le_u32(ptx_kernargs, a[12 + s].offset as usize)?;
            let stride_channel_dst = read_le_u32(ptx_kernargs, a[13 + s].offset as usize)?;
            let sample_ratio_d = read_le_u32(ptx_kernargs, a[14 + s].offset as usize + 8)?.max(1);
            let stride_sample_x = read_le_u32(ptx_kernargs, a[15 + s].offset as usize)?;
            let stride_sample_y = read_le_u32(ptx_kernargs, a[16 + s].offset as usize)?;
            let stride_sample_dst = read_le_u32(ptx_kernargs, a[17 + s].offset as usize)?;

            let nrows_dst = if is_v4 {
                read_le_u32(ptx_kernargs, a[7].offset as usize)?
            } else if small_k {
                let max_launched = orig_grid[0].checked_mul(orig_block[1].max(1))?;
                if stride_col_dst > 0 && stride_col_dst <= max_launched {
                    stride_col_dst
                } else {
                    max_launched
                }
            } else {
                orig_grid[0]
            };
            if nrows_dst == 0 {
                return None;
            }

            let width = if is_moe {
                if nrows_dst >= 512
                    && nrows_dst.is_multiple_of(4)
                    && (shared_up_ptr == 0 || shared_stride_col_dst.is_multiple_of(4))
                {
                    MmvqWaveWidth::W256
                } else {
                    MmvqWaveWidth::W64
                }
            } else {
                MmvqWaveWidth::select_for_launch(parsed.qtype, ncols_x, nrows_dst, gate_ptr != 0)
            };
            let n_routed_experts = if shared_up_ptr != 0 {
                orig_grid[1] - 1
            } else {
                u32::MAX
            };
            let kernarg = pack_single_mmvq_kernarg(
                vx_ptr,
                vy_ptr,
                dst_ptr,
                x_bias_ptr,
                gate_ptr,
                gate_bias_ptr,
                ncols_x,
                nrows_dst,
                stride_row_x,
                stride_col_y,
                stride_col_dst,
                channel_ratio_d,
                stride_channel_x,
                stride_channel_y,
                stride_channel_dst,
                sample_ratio_d,
                stride_sample_x,
                stride_sample_y,
                stride_sample_dst,
                glu_op,
                glu_limit,
                ids_ptr,
                shared_up_ptr,
                shared_gate_ptr,
                shared_dst_ptr,
                nchannels_y,
                shared_stride_col_dst,
                n_routed_experts,
            );
            let grid_rows = if shared_up_ptr != 0 {
                nrows_dst.max(shared_stride_col_dst)
            } else {
                nrows_dst
            };
            Some(DecodedGgmlMmvqLaunch {
                qtype: parsed.qtype,
                width,
                kernarg,
                grid_dim: [width.grid_x_for_rows(grid_rows), orig_grid[1], orig_grid[2]],
                block_dim: [width.threads(), 1, 1],
                vx_ptr,
                vy_ptr,
                dst_ptr,
                x_bias_ptr,
                gate_ptr,
                gate_bias_ptr,
                ids_ptr,
                shared_up_ptr,
                ncols_x,
                nrows_dst,
                stride_row_x,
                glu_op,
                glu_limit,
                is_moe,
                is_simple_1d: orig_grid[1] == 1 && orig_grid[2] == 1 && gate_ptr == 0 && !is_moe,
            })
        }
    }
}

/// Packs a `112`-byte `amda_ggml_mmvq_*` kernarg block fusing an `up` projection and a `gate`
/// projection with a GLU activation (`glu_op = 2` for `SwiGLU`, `1` for `GEGLU`, etc.).
pub fn pack_ggml_mmvq_fused_glu_kernargs(
    up: &DecodedGgmlMmvqLaunch,
    gate: &DecodedGgmlMmvqLaunch,
    out_dst_ptr: u64,
    glu_op: u32,
    glu_limit: f32,
) -> [u8; GGML_MMVQ_KERNARG_BYTES as usize] {
    pack_single_mmvq_kernarg(
        up.vx_ptr,
        up.vy_ptr,
        out_dst_ptr,
        up.x_bias_ptr,
        gate.vx_ptr,
        gate.x_bias_ptr,
        up.ncols_x,
        up.nrows_dst,
        up.stride_row_x,
        0,
        up.nrows_dst,
        1,
        0,
        0,
        0,
        1,
        0,
        0,
        0,
        glu_op,
        glu_limit,
        0,
        0,
        0,
        0,
        1,
        0,
        u32::MAX,
    )
}

/// Packs a `112`-byte `amda_ggml_mmvq_qkv3_*` kernarg block fusing 2 or 3 sibling 1D `mmvq`
/// projections sharing `(qtype, vy_ptr, ncols_x)` (`Q + K + V` or `Gate + Up`).
pub fn pack_ggml_mmvq_qkv3_kernargs(
    p0: &DecodedGgmlMmvqLaunch,
    p1: &DecodedGgmlMmvqLaunch,
    p2: Option<&DecodedGgmlMmvqLaunch>,
) -> [u8; GGML_MMVQ_QKV3_KERNARG_BYTES as usize] {
    let (vx2, dst2, bias2, rows2, srow2) = match p2 {
        Some(p) => (p.vx_ptr, p.dst_ptr, p.x_bias_ptr, p.nrows_dst, p.stride_row_x),
        None => (0, 0, 0, 0, 0),
    };
    let mut ka = [0u8; GGML_MMVQ_QKV3_KERNARG_BYTES as usize];
    ka[0..8].copy_from_slice(&p0.vy_ptr.to_le_bytes());
    ka[8..16].copy_from_slice(&p0.vx_ptr.to_le_bytes());
    ka[16..24].copy_from_slice(&p0.dst_ptr.to_le_bytes());
    ka[24..32].copy_from_slice(&p0.x_bias_ptr.to_le_bytes());
    ka[32..40].copy_from_slice(&p1.vx_ptr.to_le_bytes());
    ka[40..48].copy_from_slice(&p1.dst_ptr.to_le_bytes());
    ka[48..56].copy_from_slice(&p1.x_bias_ptr.to_le_bytes());
    ka[56..64].copy_from_slice(&vx2.to_le_bytes());
    ka[64..72].copy_from_slice(&dst2.to_le_bytes());
    ka[72..80].copy_from_slice(&bias2.to_le_bytes());
    ka[80..84].copy_from_slice(&p0.ncols_x.to_le_bytes());
    ka[84..88].copy_from_slice(&p0.nrows_dst.to_le_bytes());
    ka[88..92].copy_from_slice(&p1.nrows_dst.to_le_bytes());
    ka[92..96].copy_from_slice(&rows2.to_le_bytes());
    ka[96..100].copy_from_slice(&p0.stride_row_x.to_le_bytes());
    ka[100..104].copy_from_slice(&p1.stride_row_x.to_le_bytes());
    ka[104..108].copy_from_slice(&srow2.to_le_bytes());
    ka
}

/// Sets [`GGML_MMVQ_FLAG_DST_SCALE`] in `ka[108..112]` and stores `dst_scale` at `ka[156..160]`
/// so `amda_ggml_mmvq_*` multiplies each final scalar `f32` output by `dst_scale` in the epilogue.
/// Leaving [`GGML_MMVQ_FLAG_DST_SCALE`] cleared skips the multiply entirely (bit-exact default).
pub fn set_ggml_mmvq_dst_scale(
    ka: &mut [u8; GGML_MMVQ_KERNARG_BYTES as usize],
    dst_scale: f32,
) {
    let flags = u32::from_le_bytes(ka[108..112].try_into().expect("4-byte flags slice"));
    ka[108..112].copy_from_slice(&(flags | GGML_MMVQ_FLAG_DST_SCALE).to_le_bytes());
    ka[156..160].copy_from_slice(&dst_scale.to_bits().to_le_bytes());
}

/// Packs a `72`-byte [`GGML_RMS_NORM_Q8_1_KERNEL_NAME`] kernarg block fusing 1D/multi-row
/// `rms_norm_f32` and `quantize_q8_1` into a single `256`-thread-per-row workgroup dispatch.
/// Row `0` of `mul_ptr` and `add_ptr` are broadcast to every row (`mul_stride_row = add_stride_row = 0`).
#[allow(clippy::too_many_arguments)]
pub fn pack_ggml_rms_norm_q8_1_kernargs(
    x_ptr: u64,
    mul_ptr: u64,
    add_ptr: u64,
    dst_f32_ptr: u64,
    vy_q8_1_ptr: u64,
    ncols: u32,
    ne0_padded: u32,
    eps: f32,
    scale_out: f32,
    stride_row_x: u32,
    stride_row_dst: u32,
) -> [u8; GGML_RMS_NORM_Q8_1_KERNARG_BYTES as usize] {
    pack_ggml_rms_norm_q8_1_kernargs_strided(
        x_ptr,
        mul_ptr,
        add_ptr,
        dst_f32_ptr,
        vy_q8_1_ptr,
        ncols,
        ne0_padded,
        eps,
        scale_out,
        stride_row_x,
        stride_row_dst,
        0,
        0,
    )
}

/// Packs a `72`-byte [`GGML_RMS_NORM_Q8_1_KERNEL_NAME`] kernarg block with per-row `mul` and `add`
/// strides in `f32` elements (matching `stride_row_x` / `stride_row_dst`). A stride of `0` broadcasts row `0`.
#[allow(clippy::too_many_arguments)]
pub fn pack_ggml_rms_norm_q8_1_kernargs_strided(
    x_ptr: u64,
    mul_ptr: u64,
    add_ptr: u64,
    dst_f32_ptr: u64,
    vy_q8_1_ptr: u64,
    ncols: u32,
    ne0_padded: u32,
    eps: f32,
    scale_out: f32,
    stride_row_x: u32,
    stride_row_dst: u32,
    mul_stride_row: u32,
    add_stride_row: u32,
) -> [u8; GGML_RMS_NORM_Q8_1_KERNARG_BYTES as usize] {
    let mut ka = [0u8; GGML_RMS_NORM_Q8_1_KERNARG_BYTES as usize];
    ka[0..8].copy_from_slice(&x_ptr.to_le_bytes());
    ka[8..16].copy_from_slice(&mul_ptr.to_le_bytes());
    ka[16..24].copy_from_slice(&add_ptr.to_le_bytes());
    ka[24..32].copy_from_slice(&dst_f32_ptr.to_le_bytes());
    ka[32..40].copy_from_slice(&vy_q8_1_ptr.to_le_bytes());
    ka[40..44].copy_from_slice(&ncols.to_le_bytes());
    ka[44..48].copy_from_slice(&ne0_padded.to_le_bytes());
    ka[48..52].copy_from_slice(&eps.to_bits().to_le_bytes());
    ka[52..56].copy_from_slice(&scale_out.to_bits().to_le_bytes());
    ka[56..60].copy_from_slice(&stride_row_x.to_le_bytes());
    ka[60..64].copy_from_slice(&stride_row_dst.to_le_bytes());
    ka[64..68].copy_from_slice(&mul_stride_row.to_le_bytes());
    ka[68..72].copy_from_slice(&add_stride_row.to_le_bytes());
    ka
}

/// Packs a `48`-byte [`GGML_FATTN_COMBINE_Q8_1_KERNEL_NAME`] kernarg block fusing
/// `flash_attn_combine_results` and `quantize_q8_1` into a single `256`-thread workgroup dispatch.
#[allow(clippy::too_many_arguments)]
pub fn pack_ggml_fattn_combine_q8_1_kernargs(
    vkq_parts_ptr: u64,
    vkq_meta_ptr: u64,
    dst_f32_ptr: u64,
    vy_q8_1_ptr: u64,
    d_head: u32,
    n_heads: u32,
    parallel_blocks: u32,
    ne0_padded: u32,
) -> [u8; GGML_FATTN_COMBINE_Q8_1_KERNARG_BYTES as usize] {
    let mut ka = [0u8; GGML_FATTN_COMBINE_Q8_1_KERNARG_BYTES as usize];
    ka[0..8].copy_from_slice(&vkq_parts_ptr.to_le_bytes());
    ka[8..16].copy_from_slice(&vkq_meta_ptr.to_le_bytes());
    ka[16..24].copy_from_slice(&dst_f32_ptr.to_le_bytes());
    ka[24..32].copy_from_slice(&vy_q8_1_ptr.to_le_bytes());
    ka[32..36].copy_from_slice(&d_head.to_le_bytes());
    ka[36..40].copy_from_slice(&n_heads.to_le_bytes());
    ka[40..44].copy_from_slice(&parallel_blocks.to_le_bytes());
    ka[44..48].copy_from_slice(&ne0_padded.to_le_bytes());
    ka
}

/// Packs the `64`-byte kernarg payload for [`GGML_MMVQ_GLU_Q8_1_KERNEL_NAME`].
#[allow(clippy::too_many_arguments)]
pub fn pack_ggml_mmvq_glu_q8_1_kernargs(
    vx_up_ptr: u64,
    vy_in_ptr: u64,
    vx_gate_ptr: u64,
    dst_f32_ptr: u64,
    vy_out_ptr: u64,
    ncols_x: u32,
    stride_row_x: u32,
    nrows: u32,
    glu_op: u32,
    glu_limit: f32,
    ne0_padded: u32,
) -> [u8; GGML_MMVQ_GLU_Q8_1_KERNARG_BYTES as usize] {
    let mut ka = [0u8; GGML_MMVQ_GLU_Q8_1_KERNARG_BYTES as usize];
    ka[0..8].copy_from_slice(&vx_up_ptr.to_le_bytes());
    ka[8..16].copy_from_slice(&vy_in_ptr.to_le_bytes());
    ka[16..24].copy_from_slice(&vx_gate_ptr.to_le_bytes());
    ka[24..32].copy_from_slice(&dst_f32_ptr.to_le_bytes());
    ka[32..40].copy_from_slice(&vy_out_ptr.to_le_bytes());
    ka[40..44].copy_from_slice(&ncols_x.to_le_bytes());
    ka[44..48].copy_from_slice(&stride_row_x.to_le_bytes());
    ka[48..52].copy_from_slice(&nrows.to_le_bytes());
    ka[52..56].copy_from_slice(&glu_op.to_le_bytes());
    ka[56..60].copy_from_slice(&glu_limit.to_bits().to_le_bytes());
    ka[60..64].copy_from_slice(&ne0_padded.to_le_bytes());
    ka
}

/// Packs the `116`-byte kernarg payload for [`GGML_ROPE_QK_SET_ROWS_V_KERNEL_NAME`].
#[allow(clippy::too_many_arguments)]
pub fn pack_ggml_rope_qk_set_rows_v_kernargs(
    q_src_ptr: u64,
    q_dst_ptr: u64,
    k_src_ptr: u64,
    k_dst_ptr: u64,
    v_src_ptr: u64,
    v_dst_ptr: u64,
    pos_ptr: u64,
    k_row_idx_ptr: u64,
    v_row_idx_ptr: u64,
    d_head: u32,
    n_heads_q: u32,
    n_heads_k: u32,
    q_s01: u32,
    q_s1: u32,
    k_s01: u32,
    k_s1: u32,
    k_set_rows_stride: u32,
    v_ne_total: u32,
    v_s1: u32,
    theta_scale: f32,
) -> [u8; GGML_ROPE_QK_SET_ROWS_V_KERNARG_BYTES as usize] {
    let mut ka = [0u8; GGML_ROPE_QK_SET_ROWS_V_KERNARG_BYTES as usize];
    ka[0..8].copy_from_slice(&q_src_ptr.to_le_bytes());
    ka[8..16].copy_from_slice(&q_dst_ptr.to_le_bytes());
    ka[16..24].copy_from_slice(&k_src_ptr.to_le_bytes());
    ka[24..32].copy_from_slice(&k_dst_ptr.to_le_bytes());
    ka[32..40].copy_from_slice(&v_src_ptr.to_le_bytes());
    ka[40..48].copy_from_slice(&v_dst_ptr.to_le_bytes());
    ka[48..56].copy_from_slice(&pos_ptr.to_le_bytes());
    ka[56..64].copy_from_slice(&k_row_idx_ptr.to_le_bytes());
    ka[64..72].copy_from_slice(&v_row_idx_ptr.to_le_bytes());
    ka[72..76].copy_from_slice(&d_head.to_le_bytes());
    ka[76..80].copy_from_slice(&n_heads_q.to_le_bytes());
    ka[80..84].copy_from_slice(&n_heads_k.to_le_bytes());
    ka[84..88].copy_from_slice(&q_s01.to_le_bytes());
    ka[88..92].copy_from_slice(&q_s1.to_le_bytes());
    ka[92..96].copy_from_slice(&k_s01.to_le_bytes());
    ka[96..100].copy_from_slice(&k_s1.to_le_bytes());
    ka[100..104].copy_from_slice(&k_set_rows_stride.to_le_bytes());
    ka[104..108].copy_from_slice(&v_ne_total.to_le_bytes());
    ka[108..112].copy_from_slice(&v_s1.to_le_bytes());
    ka[112..116].copy_from_slice(&theta_scale.to_bits().to_le_bytes());
    ka
}

/// Returns `true` when `data` starts with [`Q4_GEMV_MODULE_SENTINEL`].
pub fn is_q4_gemv_module_request(data: &[u8]) -> bool {
    let trimmed = data
        .iter()
        .position(|b| !b.is_ascii_whitespace())
        .map_or(&data[..0], |start| &data[start..]);
    trimmed.starts_with(Q4_GEMV_MODULE_SENTINEL.as_bytes())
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

/// Baseline [`KernelMetadata`] for [`Q4_GEMV_KERNEL_NAME`] on `target`.
pub fn q4_gemv_kernel_metadata(target: IsaTarget) -> KernelMetadata {
    KernelMetadata {
        name: Q4_GEMV_KERNEL_NAME.to_owned(),
        symbol: format!("{Q4_GEMV_KERNEL_NAME}.kd"),
        kernarg_segment_size: Q4_GEMV_KERNARG_BYTES,
        group_segment_fixed_size: Q4_GEMV_LDS_BYTES,
        private_segment_fixed_size: 0,
        wavefront_size: target.native_wave_size(),
        max_flat_workgroup_size: 256,
        args: vec![
            ptr_arg("w_ptr", 0),
            ptr_arg("x_ptr", 8),
            ptr_arg("y_ptr", 16),
            val32_arg("rows", 24),
            val32_arg("cols", 28),
        ],
    }
}

fn ggml_mmvq_kernel_metadata(
    target: IsaTarget,
    width: MmvqWaveWidth,
    qtype: GgmlMmQuantType,
) -> KernelMetadata {
    let name = ggml_mmvq_kernel_name(width, qtype);
    KernelMetadata {
        symbol: format!("{name}.kd"),
        name,
        kernarg_segment_size: GGML_MMVQ_KERNARG_BYTES,
        group_segment_fixed_size: width.lds_bytes(target),
        private_segment_fixed_size: 0,
        wavefront_size: target.native_wave_size(),
        max_flat_workgroup_size: width.threads(),
        args: vec![
            ptr_arg("vx_ptr", 0),
            ptr_arg("vy_ptr", 8),
            ptr_arg("dst_ptr", 16),
            ptr_arg("x_bias_ptr", 24),
            ptr_arg("gate_ptr", 32),
            ptr_arg("gate_bias_ptr", 40),
            val32_arg("ncols_x", 48),
            val32_arg("nrows_dst", 52),
            val32_arg("stride_row_x", 56),
            val32_arg("stride_col_y", 60),
            val32_arg("stride_col_dst", 64),
            val32_arg("channel_ratio_d", 68),
            val32_arg("stride_channel_x", 72),
            val32_arg("stride_channel_y", 76),
            val32_arg("stride_channel_dst", 80),
            val32_arg("sample_ratio_d", 84),
            val32_arg("stride_sample_x", 88),
            val32_arg("stride_sample_y", 92),
            val32_arg("stride_sample_dst", 96),
            val32_arg("glu_op", 100),
            val32_arg("glu_limit", 104),
            val32_arg("_reserved", 108),
            ptr_arg("ids_ptr", 112),
            ptr_arg("shared_up_ptr", 120),
            ptr_arg("shared_gate_ptr", 128),
            ptr_arg("shared_dst_ptr", 136),
            val32_arg("nchannels_y", 144),
            val32_arg("shared_stride_col_dst", 148),
            val32_arg("n_routed_experts", 152),
            val32_arg("dst_scale", 156),
        ],
    }
}

fn ggml_mmvq_qkv3_kernel_metadata(
    target: IsaTarget,
    width: MmvqWaveWidth,
    qtype: GgmlMmQuantType,
) -> KernelMetadata {
    let name = ggml_mmvq_qkv3_kernel_name(width, qtype);
    KernelMetadata {
        symbol: format!("{name}.kd"),
        name,
        kernarg_segment_size: GGML_MMVQ_QKV3_KERNARG_BYTES,
        group_segment_fixed_size: width.qkv3_lds_bytes(target),
        private_segment_fixed_size: 0,
        wavefront_size: target.native_wave_size(),
        max_flat_workgroup_size: width.threads(),
        args: vec![
            ptr_arg("vy_ptr", 0),
            ptr_arg("vx0_ptr", 8),
            ptr_arg("dst0_ptr", 16),
            ptr_arg("bias0_ptr", 24),
            ptr_arg("vx1_ptr", 32),
            ptr_arg("dst1_ptr", 40),
            ptr_arg("bias1_ptr", 48),
            ptr_arg("vx2_ptr", 56),
            ptr_arg("dst2_ptr", 64),
            ptr_arg("bias2_ptr", 72),
            val32_arg("ncols_x", 80),
            val32_arg("rows0", 84),
            val32_arg("rows1", 88),
            val32_arg("rows2", 92),
            val32_arg("srow0", 96),
            val32_arg("srow1", 100),
            val32_arg("srow2", 104),
            val32_arg("_reserved", 108),
        ],
    }
}

fn ggml_rms_norm_q8_1_kernel_metadata(target: IsaTarget) -> KernelMetadata {
    KernelMetadata {
        name: GGML_RMS_NORM_Q8_1_KERNEL_NAME.to_owned(),
        symbol: format!("{GGML_RMS_NORM_Q8_1_KERNEL_NAME}.kd"),
        kernarg_segment_size: GGML_RMS_NORM_Q8_1_KERNARG_BYTES,
        group_segment_fixed_size: GGML_RMS_NORM_Q8_1_LDS_BYTES,
        private_segment_fixed_size: 0,
        wavefront_size: target.native_wave_size(),
        max_flat_workgroup_size: GGML_RMS_NORM_Q8_1_THREADS,
        args: vec![
            ptr_arg("x_ptr", 0),
            ptr_arg("mul_ptr", 8),
            ptr_arg("add_ptr", 16),
            ptr_arg("dst_f32_ptr", 24),
            ptr_arg("vy_q8_1_ptr", 32),
            val32_arg("ncols", 40),
            val32_arg("ne0_padded", 44),
            val32_arg("eps", 48),
            val32_arg("scale_out", 52),
            val32_arg("stride_row_x", 56),
            val32_arg("stride_row_dst", 60),
            val32_arg("mul_stride_row", 64),
            val32_arg("add_stride_row", 68),
        ],
    }
}

fn ggml_fattn_combine_q8_1_kernel_metadata(target: IsaTarget) -> KernelMetadata {
    KernelMetadata {
        name: GGML_FATTN_COMBINE_Q8_1_KERNEL_NAME.to_owned(),
        symbol: format!("{GGML_FATTN_COMBINE_Q8_1_KERNEL_NAME}.kd"),
        kernarg_segment_size: GGML_FATTN_COMBINE_Q8_1_KERNARG_BYTES,
        group_segment_fixed_size: GGML_FATTN_COMBINE_Q8_1_LDS_BYTES,
        private_segment_fixed_size: 0,
        wavefront_size: target.native_wave_size(),
        max_flat_workgroup_size: GGML_FATTN_COMBINE_Q8_1_THREADS,
        args: vec![
            ptr_arg("vkq_parts_ptr", 0),
            ptr_arg("vkq_meta_ptr", 8),
            ptr_arg("dst_f32_ptr", 16),
            ptr_arg("vy_q8_1_ptr", 24),
            val32_arg("d_head", 32),
            val32_arg("n_heads", 36),
            val32_arg("parallel_blocks", 40),
            val32_arg("ne0_padded", 44),
        ],
    }
}

fn ggml_mmvq_glu_q8_1_kernel_metadata(target: IsaTarget, qtype: GgmlMmQuantType) -> KernelMetadata {
    let kname = ggml_mmvq_glu_q8_1_kernel_name(qtype);
    let lds = if target.native_wave_size() == 64 {
        GGML_MMVQ_GLU_Q8_1_LDS_BYTES
    } else {
        GGML_MMVQ_GLU_Q8_1_LDS_BYTES * 3
    };
    KernelMetadata {
        name: kname.clone(),
        symbol: format!("{kname}.kd"),
        kernarg_segment_size: GGML_MMVQ_GLU_Q8_1_KERNARG_BYTES,
        group_segment_fixed_size: lds,
        private_segment_fixed_size: 0,
        wavefront_size: target.native_wave_size(),
        max_flat_workgroup_size: ggml_mmvq_glu_q8_1_threads(qtype),
        args: vec![
            ptr_arg("vx_up_ptr", 0),
            ptr_arg("vy_in_ptr", 8),
            ptr_arg("vx_gate_ptr", 16),
            ptr_arg("dst_f32_ptr", 24),
            ptr_arg("vy_out_ptr", 32),
            val32_arg("ncols_x", 40),
            val32_arg("stride_row_x", 44),
            val32_arg("nrows", 48),
            val32_arg("glu_op", 52),
            val32_arg("glu_limit", 56),
            val32_arg("ne0_padded", 60),
        ],
    }
}

fn ggml_rope_qk_set_rows_v_kernel_metadata(target: IsaTarget) -> KernelMetadata {
    KernelMetadata {
        name: GGML_ROPE_QK_SET_ROWS_V_KERNEL_NAME.to_owned(),
        symbol: format!("{GGML_ROPE_QK_SET_ROWS_V_KERNEL_NAME}.kd"),
        kernarg_segment_size: GGML_ROPE_QK_SET_ROWS_V_KERNARG_BYTES,
        group_segment_fixed_size: 0,
        private_segment_fixed_size: 0,
        wavefront_size: target.native_wave_size(),
        max_flat_workgroup_size: GGML_ROPE_QK_SET_ROWS_V_THREADS,
        args: vec![
            ptr_arg("q_src_ptr", 0),
            ptr_arg("q_dst_ptr", 8),
            ptr_arg("k_src_ptr", 16),
            ptr_arg("k_dst_ptr", 24),
            ptr_arg("v_src_ptr", 32),
            ptr_arg("v_dst_ptr", 40),
            ptr_arg("pos_ptr", 48),
            ptr_arg("k_row_idx_ptr", 56),
            ptr_arg("v_row_idx_ptr", 64),
            val32_arg("d_head", 72),
            val32_arg("n_heads_q", 76),
            val32_arg("n_heads_k", 80),
            val32_arg("q_s01", 84),
            val32_arg("q_s1", 88),
            val32_arg("k_s01", 92),
            val32_arg("k_s1", 96),
            val32_arg("k_set_rows_stride", 100),
            val32_arg("v_ne_total", 104),
            val32_arg("v_s1", 108),
            val32_arg("theta_scale", 112),
        ],
    }
}

/// Ordered [`KernelMetadata`] list for all [`Q4_GEMV_KERNEL_COUNT`] kernels in the quantized GEMV module on `target`.
pub fn q4_gemv_module_kernel_metadata_list(target: IsaTarget) -> Vec<KernelMetadata> {
    let mut metas = Vec::with_capacity(Q4_GEMV_KERNEL_COUNT);
    metas.push(q4_gemv_kernel_metadata(target));
    for width in MmvqWaveWidth::ALL {
        for qtype in GgmlMmQuantType::ALL {
            metas.push(ggml_mmvq_kernel_metadata(target, width, qtype));
        }
    }
    for width in MmvqWaveWidth::ALL {
        for qtype in GgmlMmQuantType::ALL {
            metas.push(ggml_mmvq_qkv3_kernel_metadata(target, width, qtype));
        }
    }
    metas.push(ggml_rms_norm_q8_1_kernel_metadata(target));
    metas.push(ggml_fattn_combine_q8_1_kernel_metadata(target));
    for qtype in GgmlMmQuantType::ALL {
        metas.push(ggml_mmvq_glu_q8_1_kernel_metadata(target, qtype));
    }
    metas.push(ggml_rope_qk_set_rows_v_kernel_metadata(target));
    let mut w256_f32_meta =
        ggml_mmvq_kernel_metadata(target, MmvqWaveWidth::W256, GgmlMmQuantType::Q8_0);
    w256_f32_meta.name = GGML_MMVQ_W256_F32_Q8_0_KERNEL_NAME.to_owned();
    w256_f32_meta.symbol = format!("{GGML_MMVQ_W256_F32_Q8_0_KERNEL_NAME}.kd");
    metas.push(w256_f32_meta);
    crate::hybrid_ops::append_hybrid_ops_metadata(target, &mut metas);
    metas
}

const fn uses_sudot4(target: IsaTarget) -> bool {
    matches!(
        target,
        IsaTarget::Gfx1100
            | IsaTarget::Gfx1101
            | IsaTarget::Gfx1102
            | IsaTarget::Gfx1103
            | IsaTarget::Gfx1150
            | IsaTarget::Gfx1151
            | IsaTarget::Gfx1200
            | IsaTarget::Gfx1201
    )
}

fn emit_sdot4_call(out: &mut String, target: IsaTarget, dst: &str, a: &str, b: &str, acc: &str) {
    if uses_sudot4(target) {
        let _ = writeln!(
            out,
            "  {dst} = call i32 @llvm.amdgcn.sudot4(i1 true, i32 {a}, i1 true, i32 {b}, i32 {acc}, i1 false)"
        );
    } else {
        let _ = writeln!(
            out,
            "  {dst} = call i32 @llvm.amdgcn.sdot4(i32 {a}, i32 {b}, i32 {acc}, i1 false)"
        );
    }
}

/// Stages `F32 -> Q8_1` into `@{kname}.lds_vy` (`[576 x i32]`, `K <= 2,048`) for `W64` when
/// `(flags & 1) != 0` using `rcp.f32` (zero `fdiv`s) and 4-lane packed `i32` LDS stores,
/// branching to `lds_loop_label` on completion.
#[allow(clippy::too_many_arguments)]
fn emit_w64_lds_vy_quantize_stage(
    out: &mut String,
    lds_vy_sym: &str,
    y_src_ptr: &str,
    raw_tid: &str,
    nyblocks: &str,
    lds_loop_label: &str,
) {
    const INV_127_F64: &str = "0x3F80204080000000";
    let q_groups = MmvqWaveWidth::W64.threads() / 32;
    let _ = write!(
        out,
        "vy_q_init:\n\
         \x20 %vy_qgrp = lshr i32 {raw_tid}, 5\n\
         \x20 %vy_qlane = and i32 {raw_tid}, 31\n\
         \x20 br label %vy_q_loop\n\n\
         vy_q_loop:\n\
         \x20 %vy_qb = phi i32 [ 0, %vy_q_init ], [ %vy_qb_next, %vy_q_latch ]\n\
         \x20 %vy_ib = add i32 %vy_qb, %vy_qgrp\n\
         \x20 %vy_ib_ok = icmp ult i32 %vy_ib, {nyblocks}\n\
         \x20 br i1 %vy_ib_ok, label %vy_q_body, label %vy_q_latch\n\n\
         vy_q_body:\n\
         \x20 %vy_ib32 = shl i32 %vy_ib, 5\n\
         \x20 %vy_eidx = add i32 %vy_ib32, %vy_qlane\n\
         \x20 %vy_eidx64 = zext i32 %vy_eidx to i64\n\
         \x20 %vy_xp = getelementptr inbounds float, ptr addrspace(1) {y_src_ptr}, i64 %vy_eidx64\n\
         \x20 %vy_xi = load float, ptr addrspace(1) %vy_xp, align 4\n\
         \x20 %vy_ax0 = call float @llvm.fabs.f32(float %vy_xi)\n"
    );
    let mut mcur = "%vy_ax0".to_owned();
    for (step, mask) in [(16, 16415), (8, 8223), (4, 4127), (2, 2079), (1, 1055)] {
        let _ = write!(
            out,
            "  %vy_mi_{step} = bitcast float {mcur} to i32\n\
             \x20 %vy_msw_{step} = call i32 @llvm.amdgcn.ds.swizzle(i32 %vy_mi_{step}, i32 {mask})\n\
             \x20 %vy_mf_{step} = bitcast i32 %vy_msw_{step} to float\n\
             \x20 %vy_mx_{step} = call float @llvm.maxnum.f32(float {mcur}, float %vy_mf_{step})\n"
        );
        mcur = format!("%vy_mx_{step}");
    }
    let _ = write!(
        out,
        "  %vy_d = fmul float {mcur}, {INV_127_F64}\n\
         \x20 %vy_nz = fcmp one float {mcur}, 0.0\n\
         \x20 %vy_rcp = call float @llvm.amdgcn.rcp.f32(float {mcur})\n\
         \x20 %vy_invd_r = fmul float %vy_rcp, 127.0\n\
         \x20 %vy_invd = select i1 %vy_nz, float %vy_invd_r, float 0.0\n\
         \x20 %vy_scaled = fmul float %vy_xi, %vy_invd\n\
         \x20 %vy_rnd = call float @llvm.round.f32(float %vy_scaled)\n\
         \x20 %vy_qraw = fptosi float %vy_rnd to i32\n\
         \x20 %vy_qi0 = select i1 %vy_nz, i32 %vy_qraw, i32 0\n"
    );
    let mut scur = "%vy_qi0".to_owned();
    for (step, mask) in [(16, 16415), (8, 8223), (4, 4127), (2, 2079), (1, 1055)] {
        let _ = write!(
            out,
            "  %vy_ssw_{step} = call i32 @llvm.amdgcn.ds.swizzle(i32 {scur}, i32 {mask})\n\
             \x20 %vy_ss_{step} = add i32 {scur}, %vy_ssw_{step}\n"
        );
        scur = format!("%vy_ss_{step}");
    }
    let _ = write!(
        out,
        "  %vy_bu8 = and i32 %vy_qi0, 255\n\
         \x20 %vy_bx1 = call i32 @llvm.amdgcn.ds.swizzle(i32 %vy_bu8, i32 1055)\n\
         \x20 %vy_bs8 = shl i32 %vy_bx1, 8\n\
         \x20 %vy_p01 = or i32 %vy_bu8, %vy_bs8\n\
         \x20 %vy_px2 = call i32 @llvm.amdgcn.ds.swizzle(i32 %vy_p01, i32 2079)\n\
         \x20 %vy_ps16 = shl i32 %vy_px2, 16\n\
         \x20 %vy_p0123 = or i32 %vy_p01, %vy_ps16\n\
         \x20 %vy_lm4 = and i32 %vy_qlane, 3\n\
         \x20 %vy_isl4 = icmp eq i32 %vy_lm4, 0\n\
         \x20 br i1 %vy_isl4, label %vy_wr_q4, label %vy_q_latch\n\n\
         vy_wr_q4:\n\
         \x20 %vy_widx = mul i32 %vy_ib, 9\n\
         \x20 %vy_qlane4 = lshr i32 %vy_qlane, 2\n\
         \x20 %vy_qoff0 = add i32 %vy_widx, 1\n\
         \x20 %vy_qoff = add i32 %vy_qoff0, %vy_qlane4\n\
         \x20 %vy_qlds = getelementptr inbounds i32, ptr addrspace(3) {lds_vy_sym}, i32 %vy_qoff\n\
         \x20 store i32 %vy_p0123, ptr addrspace(3) %vy_qlds, align 4\n\
         \x20 %vy_isl0 = icmp eq i32 %vy_qlane, 0\n\
         \x20 br i1 %vy_isl0, label %vy_q_ds, label %vy_q_latch\n\n\
         vy_q_ds:\n\
         \x20 %vy_dh = fptrunc float %vy_d to half\n\
         \x20 %vy_sumf = sitofp i32 {scur} to float\n\
         \x20 %vy_dsf = fmul float %vy_d, %vy_sumf\n\
         \x20 %vy_sh = fptrunc float %vy_dsf to half\n\
         \x20 %vy_d16 = bitcast half %vy_dh to i16\n\
         \x20 %vy_s16 = bitcast half %vy_sh to i16\n\
         \x20 %vy_d32 = zext i16 %vy_d16 to i32\n\
         \x20 %vy_s32 = zext i16 %vy_s16 to i32\n\
         \x20 %vy_s32hi = shl i32 %vy_s32, 16\n\
         \x20 %vy_ds32 = or i32 %vy_d32, %vy_s32hi\n\
         \x20 %vy_dslds = getelementptr inbounds i32, ptr addrspace(3) {lds_vy_sym}, i32 %vy_widx\n\
         \x20 store i32 %vy_ds32, ptr addrspace(3) %vy_dslds, align 4\n\
         \x20 br label %vy_q_latch\n\n\
         vy_q_latch:\n\
         \x20 %vy_qb_next = add i32 %vy_qb, {q_groups}\n\
         \x20 %vy_q_more = icmp ult i32 %vy_qb_next, {nyblocks}\n\
         \x20 br i1 %vy_q_more, label %vy_q_loop, label %vy_stage_sync\n\n\
         vy_stage_sync:\n\
         \x20 fence syncscope(\"workgroup\") release\n\
         \x20 call void @llvm.amdgcn.s.barrier()\n\
         \x20 fence syncscope(\"workgroup\") acquire\n\
         \x20 br label %{lds_loop_label}\n\n"
    );
}

struct RowDotSpec<'a> {
    tag_suffix: &'a str,
    w_ptr: &'a str,
    gate_ptr: Option<&'a str>,
    x_row_blk: &'a str,
    acc_in: &'a str,
    gate_acc_in: Option<&'a str>,
}

fn emit_vy_gep(
    out: &mut String,
    dst: &str,
    elem_ty: &str,
    vy_ptr_ty: &str,
    vy_ptr: &str,
    idx_i32: &str,
) {
    if vy_ptr_ty == "ptr addrspace(3)" {
        let _ = writeln!(
            out,
            "  {dst} = getelementptr inbounds {elem_ty}, {vy_ptr_ty} {vy_ptr}, i32 {idx_i32}"
        );
    } else {
        let idx64 = format!("{dst}_i64");
        let _ = write!(
            out,
            "  {idx64} = zext i32 {idx_i32} to i64\n\
             \x20 {dst} = getelementptr inbounds {elem_ty}, {vy_ptr_ty} {vy_ptr}, i64 {idx64}\n"
        );
    }
}

/// Emits one contraction step loading `vy` once into VGPRs and accumulating `vec_dot(w_row, vy)`
/// (plus optional `gate_row`) across 1 or 2 output rows per Wave64.
#[allow(clippy::too_many_arguments)]
fn emit_quant_block_dot_multi(
    out: &mut String,
    target: IsaTarget,
    qtype: GgmlMmQuantType,
    pfx: &str,
    vy_ptr_ty: &str,
    vy_ptr: &str,
    kbx: &str,
    tid: &str,
    rows: &[RowDotSpec<'_>],
) -> Vec<(String, Option<String>)> {
    match qtype {
        GgmlMmQuantType::Q4_0 | GgmlMmQuantType::Iq4Nl => {
            let is_iq4nl = qtype == GgmlMmQuantType::Iq4Nl;
            let t0 = i32::from_le_bytes([-127i8 as u8, -104i8 as u8, -83i8 as u8, -65i8 as u8]);
            let t1 = i32::from_le_bytes([-49i8 as u8, -35i8 as u8, -22i8 as u8, -10i8 as u8]);
            let t2 = i32::from_le_bytes([1u8, 13, 25, 38]);
            let t3 = i32::from_le_bytes([53u8, 69, 89, 113]);
            // VDR = 2 (`2` lanes per `32`-weight / `18`-byte Q4_0 or IQ4_NL block) with ONE single coalesced
            // 4-byte-aligned `<3 x i32>` (`global_load_dwordx3`) at `pbyte + {0, 8, 16, 24}` per
            // weight block + intra-quad `ds_swizzle(1055)` scale broadcast (`0` `ushort` loads).
            let _ = write!(
                out,
                "  %{pfx}_sub = and i32 {tid}, 1\n\
                 \x20 %{pfx}_is_sub1 = icmp ne i32 %{pfx}_sub, 0\n\
                 \x20 %{pfx}_sub2 = shl i32 %{pfx}_sub, 1\n\
                 \x20 %{pfx}_sub8 = shl i32 %{pfx}_sub, 3\n\
                 \x20 %{pfx}_sub8_64 = zext i32 %{pfx}_sub8 to i64\n\
                 \x20 %{pfx}_yw = mul i32 {kbx}, 9\n"
            );
            emit_vy_gep(out, &format!("%{pfx}_ydsp"), "i32", vy_ptr_ty, vy_ptr, &format!("%{pfx}_yw"));
            let _ = write!(
                out,
                "  %{pfx}_yds = load i32, {vy_ptr_ty} %{pfx}_ydsp, align 4\n\
                 \x20 %{pfx}_yd16 = trunc i32 %{pfx}_yds to i16\n\
                 \x20 %{pfx}_dy_h = bitcast i16 %{pfx}_yd16 to half\n\
                 \x20 %{pfx}_dy = fpext half %{pfx}_dy_h to float\n\
                 \x20 %{pfx}_yshi = lshr i32 %{pfx}_yds, 16\n\
                 \x20 %{pfx}_ys16 = trunc i32 %{pfx}_yshi to i16\n\
                 \x20 %{pfx}_sy_h = bitcast i16 %{pfx}_ys16 to half\n\
                 \x20 %{pfx}_sy = fpext half %{pfx}_sy_h to float\n\
                 \x20 %{pfx}_n4sy = fmul float %{pfx}_sy, -4.0\n\
                 \x20 %{pfx}_ylo_w0 = add i32 %{pfx}_yw, 1\n\
                 \x20 %{pfx}_ylo_w = add i32 %{pfx}_ylo_w0, %{pfx}_sub2\n\
                 \x20 %{pfx}_yhi_w0 = add i32 %{pfx}_yw, 5\n\
                 \x20 %{pfx}_yhi_w = add i32 %{pfx}_yhi_w0, %{pfx}_sub2\n"
            );
            emit_vy_gep(out, &format!("%{pfx}_ylo_p"), "i32", vy_ptr_ty, vy_ptr, &format!("%{pfx}_ylo_w"));
            emit_vy_gep(out, &format!("%{pfx}_yhi_p"), "i32", vy_ptr_ty, vy_ptr, &format!("%{pfx}_yhi_w"));
            let _ = write!(
                out,
                "  %{pfx}_ylov = load <2 x i32>, {vy_ptr_ty} %{pfx}_ylo_p, align 4\n\
                 \x20 %{pfx}_yhiv = load <2 x i32>, {vy_ptr_ty} %{pfx}_yhi_p, align 4\n\
                 \x20 %{pfx}_yl0 = extractelement <2 x i32> %{pfx}_ylov, i32 0\n\
                 \x20 %{pfx}_yl1 = extractelement <2 x i32> %{pfx}_ylov, i32 1\n\
                 \x20 %{pfx}_yh0 = extractelement <2 x i32> %{pfx}_yhiv, i32 0\n\
                 \x20 %{pfx}_yh1 = extractelement <2 x i32> %{pfx}_yhiv, i32 1\n\
                 \x20 %{pfx}_kbx64 = zext i32 {kbx} to i64\n"
            );
            let mut results = Vec::with_capacity(rows.len());
            for row in rows {
                let rtag = format!("{pfx}_{}", row.tag_suffix);
                let _ = write!(
                    out,
                    "  %{rtag}_gblk = add i64 {}, %{pfx}_kbx64\n\
                     \x20 %{rtag}_odd64 = and i64 %{rtag}_gblk, 1\n\
                     \x20 %{rtag}_is_odd = icmp ne i64 %{rtag}_odd64, 0\n\
                     \x20 %{rtag}_gpair = lshr i64 %{rtag}_gblk, 1\n\
                     \x20 %{rtag}_pbyte = mul i64 %{rtag}_gpair, 36\n\
                     \x20 %{rtag}_odd16 = shl i64 %{rtag}_odd64, 4\n\
                     \x20 %{rtag}_woff0 = add i64 %{rtag}_pbyte, %{rtag}_odd16\n\
                     \x20 %{rtag}_woff = add i64 %{rtag}_woff0, %{pfx}_sub8_64\n",
                    row.x_row_blk
                );
                let emit_one_w = |out: &mut String, tag: &str, base: &str, cur_acc: &str| -> String {
                    let _ = write!(
                        out,
                        "  %{tag}_wptr = getelementptr inbounds i8, ptr addrspace(1) {base}, i64 %{rtag}_woff\n\
                         \x20 %{tag}_wv3 = load <3 x i32>, ptr addrspace(1) %{tag}_wptr, align 4\n\
                         \x20 %{tag}_w0 = extractelement <3 x i32> %{tag}_wv3, i32 0\n\
                         \x20 %{tag}_w1 = extractelement <3 x i32> %{tag}_wv3, i32 1\n\
                         \x20 %{tag}_w2 = extractelement <3 x i32> %{tag}_wv3, i32 2\n\
                         \x20 %{tag}_dhi = lshr i32 %{tag}_w0, 16\n\
                         \x20 %{tag}_dcand = select i1 %{rtag}_is_odd, i32 %{tag}_dhi, i32 %{tag}_w0\n\
                         \x20 %{tag}_dsw = call i32 @llvm.amdgcn.ds.swizzle(i32 %{tag}_dcand, i32 1055)\n\
                         \x20 %{tag}_du32 = select i1 %{pfx}_is_sub1, i32 %{tag}_dsw, i32 %{tag}_dcand\n\
                         \x20 %{tag}_d16 = trunc i32 %{tag}_du32 to i16\n\
                         \x20 %{tag}_dh = bitcast i16 %{tag}_d16 to half\n\
                         \x20 %{tag}_df = fpext half %{tag}_dh to float\n\
                         \x20 %{tag}_fs0 = call i32 @llvm.fshl.i32(i32 %{tag}_w1, i32 %{tag}_w0, i32 16)\n\
                         \x20 %{tag}_fs1 = call i32 @llvm.fshl.i32(i32 %{tag}_w2, i32 %{tag}_w1, i32 16)\n\
                         \x20 %{tag}_q0 = select i1 %{rtag}_is_odd, i32 %{tag}_w1, i32 %{tag}_fs0\n\
                         \x20 %{tag}_q1 = select i1 %{rtag}_is_odd, i32 %{tag}_w2, i32 %{tag}_fs1\n"
                    );
                    let mut d_prev = "0".to_owned();
                    for wi in 0..2 {
                        let (lo_val, hi_val) = if is_iq4nl {
                            let _ = writeln!(out, "  %{tag}_qhi_{wi} = lshr i32 %{tag}_q{wi}, 4");
                            let mut emit_perm = |htag: &str, q_in: &str| -> String {
                                let _ = write!(
                                    out,
                                    "  %{tag}_{htag}_q7 = and i32 {q_in}, 117901063\n\
                                     \x20 %{tag}_{htag}_lo = call i32 @llvm.amdgcn.perm(i32 {t1}, i32 {t0}, i32 %{tag}_{htag}_q7)\n\
                                     \x20 %{tag}_{htag}_hi = call i32 @llvm.amdgcn.perm(i32 {t3}, i32 {t2}, i32 %{tag}_{htag}_q7)\n\
                                     \x20 %{tag}_{htag}_msb = and i32 {q_in}, 134744072\n\
                                     \x20 %{tag}_{htag}_msh = lshr i32 %{tag}_{htag}_msb, 1\n\
                                     \x20 %{tag}_{htag}_msk = or i32 %{tag}_{htag}_msh, 50462976\n\
                                     \x20 %{tag}_{htag}_out = call i32 @llvm.amdgcn.perm(i32 %{tag}_{htag}_hi, i32 %{tag}_{htag}_lo, i32 %{tag}_{htag}_msk)\n"
                                );
                                format!("%{tag}_{htag}_out")
                            };
                            (
                                emit_perm(&format!("nl_l{wi}"), &format!("%{tag}_q{wi}")),
                                emit_perm(&format!("nl_h{wi}"), &format!("%{tag}_qhi_{wi}")),
                            )
                        } else {
                            let _ = write!(
                                out,
                                "  %{tag}_ul{wi} = and i32 %{tag}_q{wi}, 252645135\n\
                                 \x20 %{tag}_sh{wi} = lshr i32 %{tag}_q{wi}, 4\n\
                                 \x20 %{tag}_uh{wi} = and i32 %{tag}_sh{wi}, 252645135\n"
                            );
                            (format!("%{tag}_ul{wi}"), format!("%{tag}_uh{wi}"))
                        };
                        let dl = format!("%{tag}_dl{wi}");
                        let dh_acc = format!("%{tag}_dh{wi}");
                        emit_sdot4_call(
                            out,
                            target,
                            &dl,
                            &lo_val,
                            &format!("%{pfx}_yl{wi}"),
                            &d_prev,
                        );
                        emit_sdot4_call(
                            out,
                            target,
                            &dh_acc,
                            &hi_val,
                            &format!("%{pfx}_yh{wi}"),
                            &dl,
                        );
                        d_prev = dh_acc;
                    }
                    if is_iq4nl {
                        let _ = write!(
                            out,
                            "  %{tag}_dotf = sitofp i32 {d_prev} to float\n\
                             \x20 %{tag}_sc_f = fmul float %{tag}_df, %{pfx}_dy\n\
                             \x20 %{tag}_nout = call float @llvm.fma.f32(float %{tag}_sc_f, float %{tag}_dotf, float {cur_acc})\n"
                        );
                    } else {
                        let _ = write!(
                            out,
                            "  %{tag}_dotf = sitofp i32 {d_prev} to float\n\
                             \x20 %{tag}_term = call float @llvm.fma.f32(float %{pfx}_dy, float %{tag}_dotf, float %{pfx}_n4sy)\n\
                             \x20 %{tag}_nout = call float @llvm.fma.f32(float %{tag}_df, float %{tag}_term, float {cur_acc})\n"
                        );
                    }
                    format!("%{tag}_nout")
                };
                let up_out = emit_one_w(out, &format!("{rtag}_up"), row.w_ptr, row.acc_in);
                let gate_out = match (row.gate_ptr, row.gate_acc_in) {
                    (Some(gp), Some(ga)) => Some(emit_one_w(out, &format!("{rtag}_gt"), gp, ga)),
                    _ => None,
                };
                results.push((up_out, gate_out));
            }
            results
        }
        GgmlMmQuantType::Q4_1 => {
            // VDR = 2 (`2` lanes per `32`-weight / `20`-byte aligned Q4_1 block): both lanes issue
            // one coalesced `<3 x i32>` (`global_load_dwordx3`) at `blk_base + sub * 8` + `ds_swizzle(1055)`.
            let _ = write!(
                out,
                "  %{pfx}_sub = and i32 {tid}, 1\n\
                 \x20 %{pfx}_is_sub1 = icmp ne i32 %{pfx}_sub, 0\n\
                 \x20 %{pfx}_sub2 = shl i32 %{pfx}_sub, 1\n\
                 \x20 %{pfx}_sub8 = shl i32 %{pfx}_sub, 3\n\
                 \x20 %{pfx}_sub8_64 = zext i32 %{pfx}_sub8 to i64\n\
                 \x20 %{pfx}_yw = mul i32 {kbx}, 9\n"
            );
            emit_vy_gep(out, &format!("%{pfx}_ydsp"), "i32", vy_ptr_ty, vy_ptr, &format!("%{pfx}_yw"));
            let _ = write!(
                out,
                "  %{pfx}_yds = load i32, {vy_ptr_ty} %{pfx}_ydsp, align 4\n\
                 \x20 %{pfx}_yd16 = trunc i32 %{pfx}_yds to i16\n\
                 \x20 %{pfx}_dy_h = bitcast i16 %{pfx}_yd16 to half\n\
                 \x20 %{pfx}_dy = fpext half %{pfx}_dy_h to float\n\
                 \x20 %{pfx}_yshi = lshr i32 %{pfx}_yds, 16\n\
                 \x20 %{pfx}_ys16 = trunc i32 %{pfx}_yshi to i16\n\
                 \x20 %{pfx}_sy_h = bitcast i16 %{pfx}_ys16 to half\n\
                 \x20 %{pfx}_sy = fpext half %{pfx}_sy_h to float\n\
                 \x20 %{pfx}_ylo_w0 = add i32 %{pfx}_yw, 1\n\
                 \x20 %{pfx}_ylo_w = add i32 %{pfx}_ylo_w0, %{pfx}_sub2\n\
                 \x20 %{pfx}_yhi_w0 = add i32 %{pfx}_yw, 5\n\
                 \x20 %{pfx}_yhi_w = add i32 %{pfx}_yhi_w0, %{pfx}_sub2\n"
            );
            emit_vy_gep(out, &format!("%{pfx}_ylo_p"), "i32", vy_ptr_ty, vy_ptr, &format!("%{pfx}_ylo_w"));
            emit_vy_gep(out, &format!("%{pfx}_yhi_p"), "i32", vy_ptr_ty, vy_ptr, &format!("%{pfx}_yhi_w"));
            let _ = write!(
                out,
                "  %{pfx}_ylov = load <2 x i32>, {vy_ptr_ty} %{pfx}_ylo_p, align 4\n\
                 \x20 %{pfx}_yhiv = load <2 x i32>, {vy_ptr_ty} %{pfx}_yhi_p, align 4\n\
                 \x20 %{pfx}_yl0 = extractelement <2 x i32> %{pfx}_ylov, i32 0\n\
                 \x20 %{pfx}_yl1 = extractelement <2 x i32> %{pfx}_ylov, i32 1\n\
                 \x20 %{pfx}_yh0 = extractelement <2 x i32> %{pfx}_yhiv, i32 0\n\
                 \x20 %{pfx}_yh1 = extractelement <2 x i32> %{pfx}_yhiv, i32 1\n\
                 \x20 %{pfx}_kbx64 = zext i32 {kbx} to i64\n"
            );
            let mut results = Vec::with_capacity(rows.len());
            for row in rows {
                let rtag = format!("{pfx}_{}", row.tag_suffix);
                let _ = write!(
                    out,
                    "  %{rtag}_gblk = add i64 {}, %{pfx}_kbx64\n\
                     \x20 %{rtag}_bbyte = mul i64 %{rtag}_gblk, 20\n\
                     \x20 %{rtag}_woff = add i64 %{rtag}_bbyte, %{pfx}_sub8_64\n",
                    row.x_row_blk
                );
                let emit_one_w = |out: &mut String, tag: &str, base: &str, cur_acc: &str| -> String {
                    let _ = write!(
                        out,
                        "  %{tag}_wptr = getelementptr inbounds i8, ptr addrspace(1) {base}, i64 %{rtag}_woff\n\
                         \x20 %{tag}_wv3 = load <3 x i32>, ptr addrspace(1) %{tag}_wptr, align 4\n\
                         \x20 %{tag}_w0 = extractelement <3 x i32> %{tag}_wv3, i32 0\n\
                         \x20 %{tag}_q0 = extractelement <3 x i32> %{tag}_wv3, i32 1\n\
                         \x20 %{tag}_q1 = extractelement <3 x i32> %{tag}_wv3, i32 2\n\
                         \x20 %{tag}_dsw = call i32 @llvm.amdgcn.ds.swizzle(i32 %{tag}_w0, i32 1055)\n\
                         \x20 %{tag}_dm32 = select i1 %{pfx}_is_sub1, i32 %{tag}_dsw, i32 %{tag}_w0\n\
                         \x20 %{tag}_d16 = trunc i32 %{tag}_dm32 to i16\n\
                         \x20 %{tag}_dh = bitcast i16 %{tag}_d16 to half\n\
                         \x20 %{tag}_df = fpext half %{tag}_dh to float\n\
                         \x20 %{tag}_mhi = lshr i32 %{tag}_dm32, 16\n\
                         \x20 %{tag}_m16 = trunc i32 %{tag}_mhi to i16\n\
                         \x20 %{tag}_mh = bitcast i16 %{tag}_m16 to half\n\
                         \x20 %{tag}_mf = fpext half %{tag}_mh to float\n"
                    );
                    let mut d_prev = "0".to_owned();
                    for wi in 0..2 {
                        let _ = write!(
                            out,
                            "  %{tag}_ul{wi} = and i32 %{tag}_q{wi}, 252645135\n\
                             \x20 %{tag}_sh{wi} = lshr i32 %{tag}_q{wi}, 4\n\
                             \x20 %{tag}_uh{wi} = and i32 %{tag}_sh{wi}, 252645135\n"
                        );
                        let dl = format!("%{tag}_dl{wi}");
                        let dh_acc = format!("%{tag}_dh{wi}");
                        emit_sdot4_call(
                            out,
                            target,
                            &dl,
                            &format!("%{tag}_ul{wi}"),
                            &format!("%{pfx}_yl{wi}"),
                            &d_prev,
                        );
                        emit_sdot4_call(
                            out,
                            target,
                            &dh_acc,
                            &format!("%{tag}_uh{wi}"),
                            &format!("%{pfx}_yh{wi}"),
                            &dl,
                        );
                        d_prev = dh_acc;
                    }
                    let _ = write!(
                        out,
                        "  %{tag}_dotf = sitofp i32 {d_prev} to float\n\
                         \x20 %{tag}_dd = fmul float %{tag}_df, %{pfx}_dy\n\
                         \x20 %{tag}_ms = fmul float %{tag}_mf, %{pfx}_sy\n\
                         \x20 %{tag}_mst = select i1 %{pfx}_is_sub1, float 0.0, float %{tag}_ms\n\
                         \x20 %{tag}_bval = call float @llvm.fma.f32(float %{tag}_dotf, float %{tag}_dd, float %{tag}_mst)\n\
                         \x20 %{tag}_nout = fadd float {cur_acc}, %{tag}_bval\n"
                    );
                    format!("%{tag}_nout")
                };
                let up_out = emit_one_w(out, &format!("{rtag}_up"), row.w_ptr, row.acc_in);
                let gate_out = match (row.gate_ptr, row.gate_acc_in) {
                    (Some(gp), Some(ga)) => Some(emit_one_w(out, &format!("{rtag}_gt"), gp, ga)),
                    _ => None,
                };
                results.push((up_out, gate_out));
            }
            results
        }
        GgmlMmQuantType::Q8_0 => {
            let _ = write!(
                out,
                "  %{pfx}_sub = and i32 {tid}, 1\n\
                 \x20 %{pfx}_sub4 = shl i32 %{pfx}_sub, 2\n\
                 \x20 %{pfx}_sub16 = shl i32 %{pfx}_sub, 4\n\
                 \x20 %{pfx}_sub16_64 = zext i32 %{pfx}_sub16 to i64\n\
                 \x20 %{pfx}_yw = mul i32 {kbx}, 9\n"
            );
            emit_vy_gep(out, &format!("%{pfx}_ydsp"), "i32", vy_ptr_ty, vy_ptr, &format!("%{pfx}_yw"));
            let _ = write!(
                out,
                "  %{pfx}_yds = load i32, {vy_ptr_ty} %{pfx}_ydsp, align 4\n\
                 \x20 %{pfx}_yd16 = trunc i32 %{pfx}_yds to i16\n\
                 \x20 %{pfx}_dy_h = bitcast i16 %{pfx}_yd16 to half\n\
                 \x20 %{pfx}_dy = fpext half %{pfx}_dy_h to float\n\
                 \x20 %{pfx}_yq_w0 = add i32 %{pfx}_yw, 1\n\
                 \x20 %{pfx}_yq_w = add i32 %{pfx}_yq_w0, %{pfx}_sub4\n"
            );
            emit_vy_gep(out, &format!("%{pfx}_yq_p"), "i32", vy_ptr_ty, vy_ptr, &format!("%{pfx}_yq_w"));
            let _ = write!(
                out,
                "  %{pfx}_yv = load <4 x i32>, {vy_ptr_ty} %{pfx}_yq_p, align 4\n\
                 \x20 %{pfx}_y0 = extractelement <4 x i32> %{pfx}_yv, i32 0\n\
                 \x20 %{pfx}_y1 = extractelement <4 x i32> %{pfx}_yv, i32 1\n\
                 \x20 %{pfx}_y2 = extractelement <4 x i32> %{pfx}_yv, i32 2\n\
                 \x20 %{pfx}_y3 = extractelement <4 x i32> %{pfx}_yv, i32 3\n\
                 \x20 %{pfx}_kbx64 = zext i32 {kbx} to i64\n"
            );
            let mut results = Vec::with_capacity(rows.len());
            for row in rows {
                let rtag = format!("{pfx}_{}", row.tag_suffix);
                let _ = write!(
                    out,
                    "  %{rtag}_gblk = add i64 {}, %{pfx}_kbx64\n\
                     \x20 %{rtag}_odd64 = and i64 %{rtag}_gblk, 1\n\
                     \x20 %{rtag}_is_odd = icmp ne i64 %{rtag}_odd64, 0\n\
                     \x20 %{rtag}_gpair = lshr i64 %{rtag}_gblk, 1\n\
                     \x20 %{rtag}_pbyte = mul i64 %{rtag}_gpair, 68\n\
                     \x20 %{rtag}_dadd = mul i64 %{rtag}_odd64, 34\n\
                     \x20 %{rtag}_doff = add i64 %{rtag}_pbyte, %{rtag}_dadd\n\
                     \x20 %{rtag}_vbase = select i1 %{rtag}_is_odd, i64 36, i64 0\n\
                     \x20 %{rtag}_voff0 = add i64 %{rtag}_pbyte, %{rtag}_vbase\n\
                     \x20 %{rtag}_voff = add i64 %{rtag}_voff0, %{pfx}_sub16_64\n\
                     \x20 %{rtag}_heven0 = add i64 %{rtag}_pbyte, 16\n\
                     \x20 %{rtag}_heven = add i64 %{rtag}_heven0, %{pfx}_sub16_64\n\
                     \x20 %{rtag}_hoff = select i1 %{rtag}_is_odd, i64 %{rtag}_doff, i64 %{rtag}_heven\n",
                    row.x_row_blk
                );
                let emit_one_w = |out: &mut String, tag: &str, base: &str, cur_acc: &str| -> String {
                    let _ = write!(
                        out,
                        "  %{tag}_dptr = getelementptr inbounds i8, ptr addrspace(1) {base}, i64 %{rtag}_doff\n\
                         \x20 %{tag}_dh = load half, ptr addrspace(1) %{tag}_dptr, align 2\n\
                         \x20 %{tag}_df = fpext half %{tag}_dh to float\n\
                         \x20 %{tag}_vptr = getelementptr inbounds i8, ptr addrspace(1) {base}, i64 %{rtag}_voff\n\
                         \x20 %{tag}_wv = load <4 x i32>, ptr addrspace(1) %{tag}_vptr, align 4\n\
                         \x20 %{tag}_hptr = getelementptr inbounds i8, ptr addrspace(1) {base}, i64 %{rtag}_hoff\n\
                         \x20 %{tag}_h16 = load i16, ptr addrspace(1) %{tag}_hptr, align 2\n\
                         \x20 %{tag}_h32 = zext i16 %{tag}_h16 to i32\n\
                         \x20 %{tag}_e0 = extractelement <4 x i32> %{tag}_wv, i32 0\n\
                         \x20 %{tag}_e1 = extractelement <4 x i32> %{tag}_wv, i32 1\n\
                         \x20 %{tag}_e2 = extractelement <4 x i32> %{tag}_wv, i32 2\n\
                         \x20 %{tag}_e3 = extractelement <4 x i32> %{tag}_wv, i32 3\n\
                         \x20 %{tag}_sh0 = call i32 @llvm.fshl.i32(i32 %{tag}_e1, i32 %{tag}_e0, i32 16)\n\
                         \x20 %{tag}_sh1 = call i32 @llvm.fshl.i32(i32 %{tag}_e2, i32 %{tag}_e1, i32 16)\n\
                         \x20 %{tag}_sh2 = call i32 @llvm.fshl.i32(i32 %{tag}_e3, i32 %{tag}_e2, i32 16)\n\
                         \x20 %{tag}_sh3 = call i32 @llvm.fshl.i32(i32 %{tag}_h32, i32 %{tag}_e3, i32 16)\n\
                         \x20 %{tag}_w0 = select i1 %{rtag}_is_odd, i32 %{tag}_e0, i32 %{tag}_sh0\n\
                         \x20 %{tag}_w1 = select i1 %{rtag}_is_odd, i32 %{tag}_e1, i32 %{tag}_sh1\n\
                         \x20 %{tag}_w2 = select i1 %{rtag}_is_odd, i32 %{tag}_e2, i32 %{tag}_sh2\n\
                         \x20 %{tag}_w3 = select i1 %{rtag}_is_odd, i32 %{tag}_e3, i32 %{tag}_sh3\n"
                    );
                    emit_sdot4_call(out, target, &format!("%{tag}_d1"), &format!("%{tag}_w0"), &format!("%{pfx}_y0"), "0");
                    emit_sdot4_call(out, target, &format!("%{tag}_d2"), &format!("%{tag}_w1"), &format!("%{pfx}_y1"), &format!("%{tag}_d1"));
                    emit_sdot4_call(out, target, &format!("%{tag}_d3"), &format!("%{tag}_w2"), &format!("%{pfx}_y2"), &format!("%{tag}_d2"));
                    emit_sdot4_call(out, target, &format!("%{tag}_d4"), &format!("%{tag}_w3"), &format!("%{pfx}_y3"), &format!("%{tag}_d3"));
                    let _ = write!(
                        out,
                        "  %{tag}_dotf = sitofp i32 %{tag}_d4 to float\n\
                         \x20 %{tag}_sc = fmul float %{tag}_df, %{pfx}_dy\n\
                         \x20 %{tag}_nout = call float @llvm.fma.f32(float %{tag}_sc, float %{tag}_dotf, float {cur_acc})\n"
                    );
                    format!("%{tag}_nout")
                };
                let up_out = emit_one_w(out, &format!("{rtag}_up"), row.w_ptr, row.acc_in);
                let gate_out = match (row.gate_ptr, row.gate_acc_in) {
                    (Some(gp), Some(ga)) => Some(emit_one_w(out, &format!("{rtag}_gt"), gp, ga)),
                    _ => None,
                };
                results.push((up_out, gate_out));
            }
            results
        }
        GgmlMmQuantType::Q4K | GgmlMmQuantType::Q5K => {
            let is_q5k = qtype == GgmlMmQuantType::Q5K;
            let blk_stride = if is_q5k { 176 } else { 144 };
            let qs_base = if is_q5k { 48 } else { 16 };
            let _ = write!(
                out,
                "  %{pfx}_lsb = and i32 {tid}, 15\n\
                 \x20 %{pfx}_sblk = lshr i32 %{pfx}_lsb, 1\n\
                 \x20 %{pfx}_half = and i32 %{pfx}_lsb, 1\n\
                 \x20 %{pfx}_is_sub0 = icmp eq i32 %{pfx}_half, 0\n\
                 \x20 %{pfx}_sub16 = shl i32 %{pfx}_half, 4\n\
                 \x20 %{pfx}_pair = lshr i32 %{pfx}_sblk, 1\n\
                 \x20 %{pfx}_hinib = and i32 %{pfx}_sblk, 1\n\
                 \x20 %{pfx}_nsh = shl i32 %{pfx}_hinib, 2\n\
                 \x20 %{pfx}_kbx8 = shl i32 {kbx}, 3\n\
                 \x20 %{pfx}_kby = add i32 %{pfx}_kbx8, %{pfx}_sblk\n\
                 \x20 %{pfx}_y_bbyte = mul i32 %{pfx}_kby, 36\n"
            );
            emit_vy_gep(out, &format!("%{pfx}_y_bptr"), "i8", vy_ptr_ty, vy_ptr, &format!("%{pfx}_y_bbyte"));
            let _ = write!(
                out,
                "  %{pfx}_yds = load i32, {vy_ptr_ty} %{pfx}_y_bptr, align 4\n\
                 \x20 %{pfx}_yd16 = trunc i32 %{pfx}_yds to i16\n\
                 \x20 %{pfx}_dy_h = bitcast i16 %{pfx}_yd16 to half\n\
                 \x20 %{pfx}_dy = fpext half %{pfx}_dy_h to float\n\
                 \x20 %{pfx}_yshi = lshr i32 %{pfx}_yds, 16\n\
                 \x20 %{pfx}_ys16 = trunc i32 %{pfx}_yshi to i16\n\
                 \x20 %{pfx}_sy_h = bitcast i16 %{pfx}_ys16 to half\n\
                 \x20 %{pfx}_sy = fpext half %{pfx}_sy_h to float\n\
                 \x20 %{pfx}_y0_off32 = add i32 %{pfx}_sub16, 4\n"
            );
            emit_vy_gep(out, &format!("%{pfx}_y0_ptr"), "i8", vy_ptr_ty, &format!("%{pfx}_y_bptr"), &format!("%{pfx}_y0_off32"));
            let _ = write!(
                out,
                "  %{pfx}_yv = load <4 x i32>, {vy_ptr_ty} %{pfx}_y0_ptr, align 4\n\
                 \x20 %{pfx}_y0 = extractelement <4 x i32> %{pfx}_yv, i32 0\n\
                 \x20 %{pfx}_y1 = extractelement <4 x i32> %{pfx}_yv, i32 1\n\
                 \x20 %{pfx}_y2 = extractelement <4 x i32> %{pfx}_yv, i32 2\n\
                 \x20 %{pfx}_y3 = extractelement <4 x i32> %{pfx}_yv, i32 3\n\
                 \x20 %{pfx}_kbx64 = zext i32 {kbx} to i64\n\
                 \x20 %{pfx}_pair32 = shl i32 %{pfx}_pair, 5\n\
                 \x20 %{pfx}_qbase32 = add i32 %{pfx}_pair32, {qs_base}\n\
                 \x20 %{pfx}_q0_off32 = add i32 %{pfx}_qbase32, %{pfx}_sub16\n\
                 \x20 %{pfx}_q0_off = zext i32 %{pfx}_q0_off32 to i64\n\
                 \x20 %{pfx}_lt4 = icmp ult i32 %{pfx}_sblk, 4\n\
                 \x20 %{pfx}_lane_sub = and i32 %{pfx}_sblk, 3\n\
                 \x20 %{pfx}_sc_sh = shl i32 %{pfx}_lane_sub, 3\n"
            );
            if is_q5k {
                let _ = write!(
                    out,
                    "  %{pfx}_qh_off32 = add i32 %{pfx}_sub16, 16\n\
                     \x20 %{pfx}_qh_off = zext i32 %{pfx}_qh_off32 to i64\n"
                );
            }
            let mut row_items: Vec<(String, &str, Option<&str>)> = Vec::with_capacity(rows.len());
            // Phase 1: compute offsets and issue all weight loads across rows (and gate)
            // before unpacking/contracting so every LLVM version preserves multi-row HBM MLP.
            for row in rows {
                let rtag = format!("{pfx}_{}", row.tag_suffix);
                let _ = write!(
                    out,
                    "  %{rtag}_gblk = add i64 {}, %{pfx}_kbx64\n\
                     \x20 %{rtag}_w_bbyte = mul i64 %{rtag}_gblk, {blk_stride}\n",
                    row.x_row_blk
                );
                let emit_loads = |out: &mut String, tag: &str, base: &str| {
                    let _ = write!(
                        out,
                        "  %{tag}_bptr = getelementptr inbounds i8, ptr addrspace(1) {base}, i64 %{rtag}_w_bbyte\n\
                         \x20 %{tag}_hdr = load <4 x i32>, ptr addrspace(1) %{tag}_bptr, align 4\n\
                         \x20 %{tag}_q0ptr = getelementptr inbounds i8, ptr addrspace(1) %{tag}_bptr, i64 %{pfx}_q0_off\n\
                         \x20 %{tag}_qwv = load <4 x i32>, ptr addrspace(1) %{tag}_q0ptr, align 4\n"
                    );
                    if is_q5k {
                        let _ = write!(
                            out,
                            "  %{tag}_qhptr = getelementptr inbounds i8, ptr addrspace(1) %{tag}_bptr, i64 %{pfx}_qh_off\n\
                             \x20 %{tag}_qhv = load <4 x i32>, ptr addrspace(1) %{tag}_qhptr, align 4\n"
                        );
                    }
                };
                emit_loads(out, &format!("{rtag}_up"), row.w_ptr);
                let gate_acc = match (row.gate_ptr, row.gate_acc_in) {
                    (Some(gp), Some(ga)) => {
                        emit_loads(out, &format!("{rtag}_gt"), gp);
                        Some(ga)
                    }
                    _ => None,
                };
                row_items.push((rtag, row.acc_in, gate_acc));
            }
            // Phase 2: unpack and contract all loaded rows.
            let mut results = Vec::with_capacity(row_items.len());
            for (rtag, acc_in, gate_acc) in row_items {
                let emit_compute = |out: &mut String, tag: &str, cur_acc: &str| -> String {
                    let _ = write!(
                        out,
                        "  %{tag}_ddm = extractelement <4 x i32> %{tag}_hdr, i32 0\n\
                         \x20 %{tag}_w0 = extractelement <4 x i32> %{tag}_hdr, i32 1\n\
                         \x20 %{tag}_w1 = extractelement <4 x i32> %{tag}_hdr, i32 2\n\
                         \x20 %{tag}_w2 = extractelement <4 x i32> %{tag}_hdr, i32 3\n\
                         \x20 %{tag}_d16 = trunc i32 %{tag}_ddm to i16\n\
                         \x20 %{tag}_dh = bitcast i16 %{tag}_d16 to half\n\
                         \x20 %{tag}_df = fpext half %{tag}_dh to float\n\
                         \x20 %{tag}_dmhi = lshr i32 %{tag}_ddm, 16\n\
                         \x20 %{tag}_dm16 = trunc i32 %{tag}_dmhi to i16\n\
                         \x20 %{tag}_dmh = bitcast i16 %{tag}_dm16 to half\n\
                         \x20 %{tag}_dmf = fpext half %{tag}_dmh to float\n\
                         \x20 %{tag}_b0_s = lshr i32 %{tag}_w0, %{pfx}_sc_sh\n\
                         \x20 %{tag}_b1_s = lshr i32 %{tag}_w1, %{pfx}_sc_sh\n\
                         \x20 %{tag}_b2_s = lshr i32 %{tag}_w2, %{pfx}_sc_sh\n\
                         \x20 %{tag}_b0 = and i32 %{tag}_b0_s, 255\n\
                         \x20 %{tag}_b1 = and i32 %{tag}_b1_s, 255\n\
                         \x20 %{tag}_b2 = and i32 %{tag}_b2_s, 255\n\
                         \x20 %{tag}_sc_lo = and i32 %{tag}_b0, 63\n\
                         \x20 %{tag}_mn_lo = and i32 %{tag}_b1, 63\n\
                         \x20 %{tag}_hi_ln = and i32 %{tag}_b2, 15\n\
                         \x20 %{tag}_hi_hn = lshr i32 %{tag}_b2, 4\n\
                         \x20 %{tag}_b0_top = lshr i32 %{tag}_b0, 6\n\
                         \x20 %{tag}_b0_sh = shl i32 %{tag}_b0_top, 4\n\
                         \x20 %{tag}_b1_top = lshr i32 %{tag}_b1, 6\n\
                         \x20 %{tag}_b1_sh = shl i32 %{tag}_b1_top, 4\n\
                         \x20 %{tag}_sc_hi = or i32 %{tag}_hi_ln, %{tag}_b0_sh\n\
                         \x20 %{tag}_mn_hi = or i32 %{tag}_hi_hn, %{tag}_b1_sh\n\
                         \x20 %{tag}_sc_i = select i1 %{pfx}_lt4, i32 %{tag}_sc_lo, i32 %{tag}_sc_hi\n\
                         \x20 %{tag}_mn_i = select i1 %{pfx}_lt4, i32 %{tag}_mn_lo, i32 %{tag}_mn_hi\n\
                         \x20 %{tag}_sc_f = uitofp i32 %{tag}_sc_i to float\n\
                         \x20 %{tag}_mn_f = uitofp i32 %{tag}_mn_i to float\n\
                         \x20 %{tag}_qw0 = extractelement <4 x i32> %{tag}_qwv, i32 0\n\
                         \x20 %{tag}_qw1 = extractelement <4 x i32> %{tag}_qwv, i32 1\n\
                         \x20 %{tag}_qw2 = extractelement <4 x i32> %{tag}_qwv, i32 2\n\
                         \x20 %{tag}_qw3 = extractelement <4 x i32> %{tag}_qwv, i32 3\n\
                         \x20 %{tag}_q0s = lshr i32 %{tag}_qw0, %{pfx}_nsh\n\
                         \x20 %{tag}_q1s = lshr i32 %{tag}_qw1, %{pfx}_nsh\n\
                         \x20 %{tag}_q2s = lshr i32 %{tag}_qw2, %{pfx}_nsh\n\
                         \x20 %{tag}_q3s = lshr i32 %{tag}_qw3, %{pfx}_nsh\n\
                         \x20 %{tag}_u0 = and i32 %{tag}_q0s, 252645135\n\
                         \x20 %{tag}_u1 = and i32 %{tag}_q1s, 252645135\n\
                         \x20 %{tag}_u2 = and i32 %{tag}_q2s, 252645135\n\
                         \x20 %{tag}_u3 = and i32 %{tag}_q3s, 252645135\n"
                    );
                    let (q0_val, q1_val, q2_val, q3_val) = if is_q5k {
                        let _ = write!(
                            out,
                            "  %{tag}_qh0 = extractelement <4 x i32> %{tag}_qhv, i32 0\n\
                             \x20 %{tag}_qh1 = extractelement <4 x i32> %{tag}_qhv, i32 1\n\
                             \x20 %{tag}_qh2 = extractelement <4 x i32> %{tag}_qhv, i32 2\n\
                             \x20 %{tag}_qh3 = extractelement <4 x i32> %{tag}_qhv, i32 3\n\
                             \x20 %{tag}_h0s = lshr i32 %{tag}_qh0, %{pfx}_sblk\n\
                             \x20 %{tag}_h1s = lshr i32 %{tag}_qh1, %{pfx}_sblk\n\
                             \x20 %{tag}_h2s = lshr i32 %{tag}_qh2, %{pfx}_sblk\n\
                             \x20 %{tag}_h3s = lshr i32 %{tag}_qh3, %{pfx}_sblk\n\
                             \x20 %{tag}_h0m = and i32 %{tag}_h0s, 16843009\n\
                             \x20 %{tag}_h1m = and i32 %{tag}_h1s, 16843009\n\
                             \x20 %{tag}_h2m = and i32 %{tag}_h2s, 16843009\n\
                             \x20 %{tag}_h3m = and i32 %{tag}_h3s, 16843009\n\
                             \x20 %{tag}_h0b4 = shl i32 %{tag}_h0m, 4\n\
                             \x20 %{tag}_h1b4 = shl i32 %{tag}_h1m, 4\n\
                             \x20 %{tag}_h2b4 = shl i32 %{tag}_h2m, 4\n\
                             \x20 %{tag}_h3b4 = shl i32 %{tag}_h3m, 4\n\
                             \x20 %{tag}_q5_0 = or i32 %{tag}_u0, %{tag}_h0b4\n\
                             \x20 %{tag}_q5_1 = or i32 %{tag}_u1, %{tag}_h1b4\n\
                             \x20 %{tag}_q5_2 = or i32 %{tag}_u2, %{tag}_h2b4\n\
                             \x20 %{tag}_q5_3 = or i32 %{tag}_u3, %{tag}_h3b4\n"
                        );
                        (
                            format!("%{tag}_q5_0"),
                            format!("%{tag}_q5_1"),
                            format!("%{tag}_q5_2"),
                            format!("%{tag}_q5_3"),
                        )
                    } else {
                        (
                            format!("%{tag}_u0"),
                            format!("%{tag}_u1"),
                            format!("%{tag}_u2"),
                            format!("%{tag}_u3"),
                        )
                    };
                    emit_sdot4_call(out, target, &format!("%{tag}_d1"), &q0_val, &format!("%{pfx}_y0"), "0");
                    emit_sdot4_call(out, target, &format!("%{tag}_d2"), &q1_val, &format!("%{pfx}_y1"), &format!("%{tag}_d1"));
                    emit_sdot4_call(out, target, &format!("%{tag}_d3"), &q2_val, &format!("%{pfx}_y2"), &format!("%{tag}_d2"));
                    emit_sdot4_call(out, target, &format!("%{tag}_d4"), &q3_val, &format!("%{pfx}_y3"), &format!("%{tag}_d3"));
                    let _ = write!(
                        out,
                        "  %{tag}_dotf = sitofp i32 %{tag}_d4 to float\n\
                         \x20 %{tag}_dsc = fmul float %{tag}_df, %{tag}_sc_f\n\
                         \x20 %{tag}_dscy = fmul float %{tag}_dsc, %{pfx}_dy\n\
                         \x20 %{tag}_dmn = fmul float %{tag}_dmf, %{tag}_mn_f\n\
                         \x20 %{tag}_mterm = fmul float %{tag}_dmn, %{pfx}_sy\n\
                         \x20 %{tag}_msel = select i1 %{pfx}_is_sub0, float %{tag}_mterm, float 0.0\n\
                         \x20 %{tag}_acc1 = fsub float {cur_acc}, %{tag}_msel\n\
                         \x20 %{tag}_nout = call float @llvm.fma.f32(float %{tag}_dscy, float %{tag}_dotf, float %{tag}_acc1)\n"
                    );
                    format!("%{tag}_nout")
                };
                let up_out = emit_compute(out, &format!("{rtag}_up"), acc_in);
                let gate_out = gate_acc.map(|ga| emit_compute(out, &format!("{rtag}_gt"), ga));
                results.push((up_out, gate_out));
            }
            results
        }
        GgmlMmQuantType::Q6K => {
            // 32 lanes per 256-weight Q6_K super-block (`210` B weight super-block, `2` super-blocks
            // per 64-lane Wave64, `8` weights = `2 × sdot4` per lane, `100%` byte utilization).
            let _ = write!(
                out,
                "  %{pfx}_lsb = and i32 {tid}, 31\n\
                 \x20 %{pfx}_g8 = lshr i32 %{pfx}_lsb, 1\n\
                 \x20 %{pfx}_half16 = and i32 %{pfx}_lsb, 1\n\
                 \x20 %{pfx}_sub = and i32 %{pfx}_lsb, 3\n\
                 \x20 %{pfx}_sub8 = shl i32 %{pfx}_sub, 3\n\
                 \x20 %{pfx}_hidx = lshr i32 %{pfx}_g8, 3\n\
                 \x20 %{pfx}_sub16 = and i32 %{pfx}_g8, 7\n\
                 \x20 %{pfx}_quad = lshr i32 %{pfx}_sub16, 1\n\
                 \x20 %{pfx}_is16 = and i32 %{pfx}_sub16, 1\n\
                 \x20 %{pfx}_kbx8 = shl i32 {kbx}, 3\n\
                 \x20 %{pfx}_yblk_in = lshr i32 %{pfx}_g8, 1\n\
                 \x20 %{pfx}_kby = add i32 %{pfx}_kbx8, %{pfx}_yblk_in\n\
                 \x20 %{pfx}_y_bbyte = mul i32 %{pfx}_kby, 36\n"
            );
            emit_vy_gep(out, &format!("%{pfx}_y_bptr"), "i8", vy_ptr_ty, vy_ptr, &format!("%{pfx}_y_bbyte"));
            let _ = write!(
                out,
                "  %{pfx}_dy_h = load half, {vy_ptr_ty} %{pfx}_y_bptr, align 2\n\
                 \x20 %{pfx}_dy = fpext half %{pfx}_dy_h to float\n\
                 \x20 %{pfx}_yq_off32 = add i32 %{pfx}_sub8, 4\n"
            );
            emit_vy_gep(out, &format!("%{pfx}_yq_ptr"), "i8", vy_ptr_ty, &format!("%{pfx}_y_bptr"), &format!("%{pfx}_yq_off32"));
            let _ = write!(
                out,
                "  %{pfx}_yv = load <2 x i32>, {vy_ptr_ty} %{pfx}_yq_ptr, align 4\n\
                 \x20 %{pfx}_y0 = extractelement <2 x i32> %{pfx}_yv, i32 0\n\
                 \x20 %{pfx}_y1 = extractelement <2 x i32> %{pfx}_yv, i32 1\n\
                 \x20 %{pfx}_is16_16 = shl i32 %{pfx}_is16, 4\n\
                 \x20 %{pfx}_h16_8 = shl i32 %{pfx}_half16, 3\n\
                 \x20 %{pfx}_lbase = add i32 %{pfx}_is16_16, %{pfx}_h16_8\n\
                 \x20 %{pfx}_h64 = shl i32 %{pfx}_hidx, 6\n\
                 \x20 %{pfx}_qodd = and i32 %{pfx}_quad, 1\n\
                 \x20 %{pfx}_qodd32 = shl i32 %{pfx}_qodd, 5\n\
                 \x20 %{pfx}_ql_a = add i32 %{pfx}_h64, %{pfx}_qodd32\n\
                 \x20 %{pfx}_ql_off32 = add i32 %{pfx}_ql_a, %{pfx}_lbase\n\
                 \x20 %{pfx}_ql_off = zext i32 %{pfx}_ql_off32 to i64\n\
                 \x20 %{pfx}_h32 = shl i32 %{pfx}_hidx, 5\n\
                 \x20 %{pfx}_qh_a = add i32 %{pfx}_h32, 128\n\
                 \x20 %{pfx}_qh_off32 = add i32 %{pfx}_qh_a, %{pfx}_lbase\n\
                 \x20 %{pfx}_qh_off = zext i32 %{pfx}_qh_off32 to i64\n\
                 \x20 %{pfx}_sc_off32 = add i32 %{pfx}_g8, 192\n\
                 \x20 %{pfx}_sc_off = zext i32 %{pfx}_sc_off32 to i64\n\
                 \x20 %{pfx}_qhi = lshr i32 %{pfx}_quad, 1\n\
                 \x20 %{pfx}_ql_sh = shl i32 %{pfx}_qhi, 2\n\
                 \x20 %{pfx}_qh_sh = shl i32 %{pfx}_quad, 1\n\
                 \x20 %{pfx}_kbx64 = zext i32 {kbx} to i64\n"
            );
            let mut results = Vec::with_capacity(rows.len());
            for row in rows {
                let rtag = format!("{pfx}_{}", row.tag_suffix);
                let _ = write!(
                    out,
                    "  %{rtag}_gblk = add i64 {}, %{pfx}_kbx64\n\
                     \x20 %{rtag}_odd64 = and i64 %{rtag}_gblk, 1\n\
                     \x20 %{rtag}_is_odd = icmp ne i64 %{rtag}_odd64, 0\n\
                     \x20 %{rtag}_w_bbyte = mul i64 %{rtag}_gblk, 210\n\
                     \x20 %{rtag}_ql_abs = add i64 %{rtag}_w_bbyte, %{pfx}_ql_off\n\
                     \x20 %{rtag}_ql_al = and i64 %{rtag}_ql_abs, -4\n\
                     \x20 %{rtag}_ql_al_hi = add i64 %{rtag}_ql_al, 8\n\
                     \x20 %{rtag}_qh_abs = add i64 %{rtag}_w_bbyte, %{pfx}_qh_off\n\
                     \x20 %{rtag}_qh_al = and i64 %{rtag}_qh_abs, -4\n\
                     \x20 %{rtag}_qh_al_hi = add i64 %{rtag}_qh_al, 8\n",
                    row.x_row_blk
                );
                let emit_one_w = |out: &mut String, tag: &str, base: &str, cur_acc: &str| -> String {
                    let _ = write!(
                        out,
                        "  %{tag}_bptr = getelementptr inbounds i8, ptr addrspace(1) {base}, i64 %{rtag}_w_bbyte\n\
                         \x20 %{tag}_dptr = getelementptr inbounds i8, ptr addrspace(1) %{tag}_bptr, i64 208\n\
                         \x20 %{tag}_dh = load half, ptr addrspace(1) %{tag}_dptr, align 2\n\
                         \x20 %{tag}_df = fpext half %{tag}_dh to float\n\
                         \x20 %{tag}_scptr = getelementptr inbounds i8, ptr addrspace(1) %{tag}_bptr, i64 %{pfx}_sc_off\n\
                         \x20 %{tag}_sc8 = load i8, ptr addrspace(1) %{tag}_scptr, align 1\n\
                         \x20 %{tag}_sci = sext i8 %{tag}_sc8 to i32\n\
                         \x20 %{tag}_qlptr = getelementptr inbounds i8, ptr addrspace(1) {base}, i64 %{rtag}_ql_al\n\
                         \x20 %{tag}_qlhptr = getelementptr inbounds i8, ptr addrspace(1) {base}, i64 %{rtag}_ql_al_hi\n\
                         \x20 %{tag}_qhptr = getelementptr inbounds i8, ptr addrspace(1) {base}, i64 %{rtag}_qh_al\n\
                         \x20 %{tag}_qhhptr = getelementptr inbounds i8, ptr addrspace(1) {base}, i64 %{rtag}_qh_al_hi\n\
                         \x20 %{tag}_qlv = load <2 x i32>, ptr addrspace(1) %{tag}_qlptr, align 4\n\
                         \x20 %{tag}_qlh16 = load i16, ptr addrspace(1) %{tag}_qlhptr, align 2\n\
                         \x20 %{tag}_qlh32 = zext i16 %{tag}_qlh16 to i32\n\
                         \x20 %{tag}_qlr0 = extractelement <2 x i32> %{tag}_qlv, i32 0\n\
                         \x20 %{tag}_qlr1 = extractelement <2 x i32> %{tag}_qlv, i32 1\n\
                         \x20 %{tag}_qlo0 = call i32 @llvm.fshl.i32(i32 %{tag}_qlr1, i32 %{tag}_qlr0, i32 16)\n\
                         \x20 %{tag}_qlo1 = call i32 @llvm.fshl.i32(i32 %{tag}_qlh32, i32 %{tag}_qlr1, i32 16)\n\
                         \x20 %{tag}_qlw0 = select i1 %{rtag}_is_odd, i32 %{tag}_qlo0, i32 %{tag}_qlr0\n\
                         \x20 %{tag}_qlw1 = select i1 %{rtag}_is_odd, i32 %{tag}_qlo1, i32 %{tag}_qlr1\n\
                         \x20 %{tag}_qhv = load <2 x i32>, ptr addrspace(1) %{tag}_qhptr, align 4\n\
                         \x20 %{tag}_qhh16 = load i16, ptr addrspace(1) %{tag}_qhhptr, align 2\n\
                         \x20 %{tag}_qhh32 = zext i16 %{tag}_qhh16 to i32\n\
                         \x20 %{tag}_qhr0 = extractelement <2 x i32> %{tag}_qhv, i32 0\n\
                         \x20 %{tag}_qhr1 = extractelement <2 x i32> %{tag}_qhv, i32 1\n\
                         \x20 %{tag}_qho0 = call i32 @llvm.fshl.i32(i32 %{tag}_qhr1, i32 %{tag}_qhr0, i32 16)\n\
                         \x20 %{tag}_qho1 = call i32 @llvm.fshl.i32(i32 %{tag}_qhh32, i32 %{tag}_qhr1, i32 16)\n\
                         \x20 %{tag}_qhw0 = select i1 %{rtag}_is_odd, i32 %{tag}_qho0, i32 %{tag}_qhr0\n\
                         \x20 %{tag}_qhw1 = select i1 %{rtag}_is_odd, i32 %{tag}_qho1, i32 %{tag}_qhr1\n"
                    );
                    let mut d_prev = "0".to_owned();
                    for wi in 0..2 {
                        let _ = write!(
                            out,
                            "  %{tag}_qls{wi} = lshr i32 %{tag}_qlw{wi}, %{pfx}_ql_sh\n\
                             \x20 %{tag}_ql4_{wi} = and i32 %{tag}_qls{wi}, 252645135\n\
                             \x20 %{tag}_qhs{wi} = lshr i32 %{tag}_qhw{wi}, %{pfx}_qh_sh\n\
                             \x20 %{tag}_qh2_{wi} = and i32 %{tag}_qhs{wi}, 50529027\n\
                             \x20 %{tag}_qh4_{wi} = shl i32 %{tag}_qh2_{wi}, 4\n\
                             \x20 %{tag}_qu{wi} = or i32 %{tag}_ql4_{wi}, %{tag}_qh4_{wi}\n\
                             \x20 %{tag}_qa{wi} = add i32 %{tag}_qu{wi}, 1616928864\n\
                             \x20 %{tag}_qs{wi} = xor i32 %{tag}_qa{wi}, -2139062144\n"
                        );
                        let d_cur = format!("%{tag}_d{wi}");
                        emit_sdot4_call(
                            out,
                            target,
                            &d_cur,
                            &format!("%{tag}_qs{wi}"),
                            &format!("%{pfx}_y{wi}"),
                            &d_prev,
                        );
                        d_prev = d_cur;
                    }
                    let _ = write!(
                        out,
                        "  %{tag}_sd = mul nsw i32 %{tag}_sci, {d_prev}\n\
                         \x20 %{tag}_dotf = sitofp i32 %{tag}_sd to float\n\
                         \x20 %{tag}_sc = fmul float %{tag}_df, %{pfx}_dy\n\
                         \x20 %{tag}_nout = call float @llvm.fma.f32(float %{tag}_sc, float %{tag}_dotf, float {cur_acc})\n"
                    );
                    format!("%{tag}_nout")
                };
                let up_out = emit_one_w(out, &format!("{rtag}_up"), row.w_ptr, row.acc_in);
                let gate_out = match (row.gate_ptr, row.gate_acc_in) {
                    (Some(gp), Some(ga)) => Some(emit_one_w(out, &format!("{rtag}_gt"), gp, ga)),
                    _ => None,
                };
                results.push((up_out, gate_out));
            }
            results
        }
        GgmlMmQuantType::Iq4Xs => {
            let t0 = i32::from_le_bytes([-127i8 as u8, -104i8 as u8, -83i8 as u8, -65i8 as u8]);
            let t1 = i32::from_le_bytes([-49i8 as u8, -35i8 as u8, -22i8 as u8, -10i8 as u8]);
            let t2 = i32::from_le_bytes([1u8, 13, 25, 38]);
            let t3 = i32::from_le_bytes([53u8, 69, 89, 113]);
            let _ = write!(
                out,
                "  %{pfx}_lsb = and i32 {tid}, 15\n\
                 \x20 %{pfx}_sblk = lshr i32 %{pfx}_lsb, 1\n\
                 \x20 %{pfx}_half = and i32 %{pfx}_lsb, 1\n\
                 \x20 %{pfx}_sub8 = shl i32 %{pfx}_half, 3\n\
                 \x20 %{pfx}_kbx8 = shl i32 {kbx}, 3\n\
                 \x20 %{pfx}_kby = add i32 %{pfx}_kbx8, %{pfx}_sblk\n\
                 \x20 %{pfx}_y_bbyte = mul i32 %{pfx}_kby, 36\n"
            );
            emit_vy_gep(
                out,
                &format!("%{pfx}_y_bptr"),
                "i8",
                vy_ptr_ty,
                vy_ptr,
                &format!("%{pfx}_y_bbyte"),
            );
            let _ = write!(
                out,
                "  %{pfx}_yds = load i32, {vy_ptr_ty} %{pfx}_y_bptr, align 4\n\
                 \x20 %{pfx}_yd16 = trunc i32 %{pfx}_yds to i16\n\
                 \x20 %{pfx}_dy_h = bitcast i16 %{pfx}_yd16 to half\n\
                 \x20 %{pfx}_dy = fpext half %{pfx}_dy_h to float\n\
                 \x20 %{pfx}_y0_off = add i32 %{pfx}_sub8, 4\n\
                 \x20 %{pfx}_y1_off = add i32 %{pfx}_sub8, 20\n"
            );
            emit_vy_gep(
                out,
                &format!("%{pfx}_y0_ptr"),
                "i8",
                vy_ptr_ty,
                &format!("%{pfx}_y_bptr"),
                &format!("%{pfx}_y0_off"),
            );
            emit_vy_gep(
                out,
                &format!("%{pfx}_y1_ptr"),
                "i8",
                vy_ptr_ty,
                &format!("%{pfx}_y_bptr"),
                &format!("%{pfx}_y1_off"),
            );
            let _ = write!(
                out,
                "  %{pfx}_yv_lo = load <2 x i32>, {vy_ptr_ty} %{pfx}_y0_ptr, align 4\n\
                 \x20 %{pfx}_y0 = extractelement <2 x i32> %{pfx}_yv_lo, i32 0\n\
                 \x20 %{pfx}_y1 = extractelement <2 x i32> %{pfx}_yv_lo, i32 1\n\
                 \x20 %{pfx}_yv_hi = load <2 x i32>, {vy_ptr_ty} %{pfx}_y1_ptr, align 4\n\
                 \x20 %{pfx}_y2 = extractelement <2 x i32> %{pfx}_yv_hi, i32 0\n\
                 \x20 %{pfx}_y3 = extractelement <2 x i32> %{pfx}_yv_hi, i32 1\n\
                 \x20 %{pfx}_kbx64 = zext i32 {kbx} to i64\n\
                 \x20 %{pfx}_sblk4 = shl i32 %{pfx}_sblk, 2\n\
                 \x20 %{pfx}_sh_sh = shl i32 %{pfx}_sblk, 1\n\
                 \x20 %{pfx}_sblk16 = shl i32 %{pfx}_sblk, 4\n\
                 \x20 %{pfx}_q_off0 = add i32 %{pfx}_sblk16, %{pfx}_sub8\n\
                 \x20 %{pfx}_q_off32 = add i32 %{pfx}_q_off0, 8\n\
                 \x20 %{pfx}_q_off = zext i32 %{pfx}_q_off32 to i64\n"
            );
            let mut row_items: Vec<(String, &str, Option<&str>)> = Vec::with_capacity(rows.len());
            // Phase 1: issue all IQ4_XS header + quant loads across rows (and gate) before LUT unpack.
            for row in rows {
                let rtag = format!("{pfx}_{}", row.tag_suffix);
                let _ = write!(
                    out,
                    "  %{rtag}_gblk = add i64 {}, %{pfx}_kbx64\n\
                     \x20 %{rtag}_w_bbyte = mul i64 %{rtag}_gblk, 136\n",
                    row.x_row_blk
                );
                let emit_loads = |out: &mut String, tag: &str, base: &str| {
                    let _ = write!(
                        out,
                        "  %{tag}_bptr = getelementptr inbounds i8, ptr addrspace(1) {base}, i64 %{rtag}_w_bbyte\n\
                         \x20 %{tag}_dsh = load i32, ptr addrspace(1) %{tag}_bptr, align 4\n\
                         \x20 %{tag}_slp = getelementptr inbounds i8, ptr addrspace(1) %{tag}_bptr, i64 4\n\
                         \x20 %{tag}_slw = load i32, ptr addrspace(1) %{tag}_slp, align 4\n\
                         \x20 %{tag}_qptr = getelementptr inbounds i8, ptr addrspace(1) %{tag}_bptr, i64 %{pfx}_q_off\n\
                         \x20 %{tag}_qv2 = load <2 x i32>, ptr addrspace(1) %{tag}_qptr, align 4\n"
                    );
                };
                emit_loads(out, &format!("{rtag}_up"), row.w_ptr);
                let gate_acc = match (row.gate_ptr, row.gate_acc_in) {
                    (Some(gp), Some(ga)) => {
                        emit_loads(out, &format!("{rtag}_gt"), gp);
                        Some(ga)
                    }
                    _ => None,
                };
                row_items.push((rtag, row.acc_in, gate_acc));
            }
            // Phase 2: unpack via v_perm LUT and contract all loaded rows.
            let mut results = Vec::with_capacity(row_items.len());
            for (rtag, acc_in, gate_acc) in row_items {
                let emit_compute = |out: &mut String, tag: &str, cur_acc: &str| -> String {
                    let _ = write!(
                        out,
                        "  %{tag}_d16 = trunc i32 %{tag}_dsh to i16\n\
                         \x20 %{tag}_dh = bitcast i16 %{tag}_d16 to half\n\
                         \x20 %{tag}_df = fpext half %{tag}_dh to float\n\
                         \x20 %{tag}_sch = lshr i32 %{tag}_dsh, 16\n\
                         \x20 %{tag}_sls = lshr i32 %{tag}_slw, %{pfx}_sblk4\n\
                         \x20 %{tag}_lslo = and i32 %{tag}_sls, 15\n\
                         \x20 %{tag}_shs = lshr i32 %{tag}_sch, %{pfx}_sh_sh\n\
                         \x20 %{tag}_shm = and i32 %{tag}_shs, 3\n\
                         \x20 %{tag}_lshi = shl i32 %{tag}_shm, 4\n\
                         \x20 %{tag}_lsu = or i32 %{tag}_lslo, %{tag}_lshi\n\
                         \x20 %{tag}_lss = sub i32 %{tag}_lsu, 32\n\
                         \x20 %{tag}_qw0 = extractelement <2 x i32> %{tag}_qv2, i32 0\n\
                         \x20 %{tag}_qw1 = extractelement <2 x i32> %{tag}_qv2, i32 1\n\
                         \x20 %{tag}_qw0_hi = lshr i32 %{tag}_qw0, 4\n\
                         \x20 %{tag}_qw1_hi = lshr i32 %{tag}_qw1, 4\n"
                    );
                    let mut emit_perm_lut = |htag: &str, q_in: &str| -> String {
                        let _ = write!(
                            out,
                            "  %{tag}_{htag}_q7 = and i32 {q_in}, 117901063\n\
                             \x20 %{tag}_{htag}_lo = call i32 @llvm.amdgcn.perm(i32 {t1}, i32 {t0}, i32 %{tag}_{htag}_q7)\n\
                             \x20 %{tag}_{htag}_hi = call i32 @llvm.amdgcn.perm(i32 {t3}, i32 {t2}, i32 %{tag}_{htag}_q7)\n\
                             \x20 %{tag}_{htag}_msb = and i32 {q_in}, 134744072\n\
                             \x20 %{tag}_{htag}_msh = lshr i32 %{tag}_{htag}_msb, 1\n\
                             \x20 %{tag}_{htag}_msk = or i32 %{tag}_{htag}_msh, 50462976\n\
                             \x20 %{tag}_{htag}_out = call i32 @llvm.amdgcn.perm(i32 %{tag}_{htag}_hi, i32 %{tag}_{htag}_lo, i32 %{tag}_{htag}_msk)\n"
                        );
                        format!("%{tag}_{htag}_out")
                    };
                    let lx0 = emit_perm_lut("lx0", &format!("%{tag}_qw0"));
                    let hx0 = emit_perm_lut("hx0", &format!("%{tag}_qw0_hi"));
                    let lx1 = emit_perm_lut("lx1", &format!("%{tag}_qw1"));
                    let hx1 = emit_perm_lut("hx1", &format!("%{tag}_qw1_hi"));
                    emit_sdot4_call(out, target, &format!("%{tag}_d1"), &lx0, &format!("%{pfx}_y0"), "0");
                    emit_sdot4_call(out, target, &format!("%{tag}_d2"), &hx0, &format!("%{pfx}_y2"), &format!("%{tag}_d1"));
                    emit_sdot4_call(out, target, &format!("%{tag}_d3"), &lx1, &format!("%{pfx}_y1"), &format!("%{tag}_d2"));
                    emit_sdot4_call(out, target, &format!("%{tag}_d4"), &hx1, &format!("%{pfx}_y3"), &format!("%{tag}_d3"));
                    let _ = write!(
                        out,
                        "  %{tag}_sci = mul i32 %{tag}_d4, %{tag}_lss\n\
                         \x20 %{tag}_dotf = sitofp i32 %{tag}_sci to float\n\
                         \x20 %{tag}_sc_f = fmul float %{tag}_df, %{pfx}_dy\n\
                         \x20 %{tag}_nout = call float @llvm.fma.f32(float %{tag}_sc_f, float %{tag}_dotf, float {cur_acc})\n"
                    );
                    format!("%{tag}_nout")
                };
                let up_out = emit_compute(out, &format!("{rtag}_up"), acc_in);
                let gate_out = gate_acc.map(|ga| emit_compute(out, &format!("{rtag}_gt"), ga));
                results.push((up_out, gate_out));
            }
            results
        }
    }
}

struct LoopRowCfg<'a> {
    w_ptr: &'a str,
    gate_ptr: Option<&'a str>,
    x_row_blk: &'a str,
}

/// Emits a single-entry (`{pfx}_entry`) / single-exit (`{pfx}_done`, branching to `exit_target`)
/// contraction loop subgraph with 2x unrolled main body (`u2`), branchless full-step body (`s1`),
/// and single-shot tail (`tl`, `0` back-edges).
#[allow(clippy::too_many_arguments)]
fn emit_unrolled_dot_subgraph(
    out: &mut String,
    target: IsaTarget,
    qtype: GgmlMmQuantType,
    pfx: &str,
    vy_ptr_ty: &str,
    vy_ptr: &str,
    b_in_step: &str,
    tid: &str,
    nblocks: &str,
    step_blocks: u32,
    rows: &[LoopRowCfg<'_>],
    exit_target: &str,
) -> (String, Vec<(String, Option<String>)>) {
    let step2 = step_blocks * 2;
    let step4 = step_blocks * 4;
    let has_gate = rows[0].gate_ptr.is_some();
    let use_u4 = rows.len() == 1
        && !has_gate
        && matches!(
            qtype,
            GgmlMmQuantType::Q4_0 | GgmlMmQuantType::Q4_1 | GgmlMmQuantType::Q8_0 | GgmlMmQuantType::Iq4Nl
        );
    let u2_pred_lbl = if use_u4 {
        let _ = write!(
            out,
            "{pfx}_entry:\n\
             \x20 %{pfx}_can_u4 = icmp uge i32 {nblocks}, {step4}\n\
             \x20 br i1 %{pfx}_can_u4, label %{pfx}_u4, label %{pfx}_pre_u2\n\n\
             {pfx}_u4:\n\
             \x20 %{pfx}_b4 = phi i32 [ 0, %{pfx}_entry ], [ %{pfx}_b4_next, %{pfx}_u4 ]\n\
             \x20 %{pfx}_u4_acc = phi float [ 0.0, %{pfx}_entry ], [ %{pfx}_u4_out, %{pfx}_u4 ]\n\
             \x20 %{pfx}_kbx4_0 = add i32 %{pfx}_b4, {b_in_step}\n\
             \x20 %{pfx}_b4_1 = add i32 %{pfx}_b4, {step_blocks}\n\
             \x20 %{pfx}_kbx4_1 = add i32 %{pfx}_b4_1, {b_in_step}\n\
             \x20 %{pfx}_b4_2 = add i32 %{pfx}_b4, {step2}\n\
             \x20 %{pfx}_kbx4_2 = add i32 %{pfx}_b4_2, {b_in_step}\n\
             \x20 %{pfx}_b4_3 = add i32 %{pfx}_b4, {}\n\
             \x20 %{pfx}_kbx4_3 = add i32 %{pfx}_b4_3, {b_in_step}\n",
            step_blocks * 3
        );
        let u4_in = format!("%{pfx}_u4_acc");
        let o0 = emit_quant_block_dot_multi(
            out,
            target,
            qtype,
            &format!("{pfx}_q0"),
            vy_ptr_ty,
            vy_ptr,
            &format!("%{pfx}_kbx4_0"),
            tid,
            &[RowDotSpec {
                tag_suffix: "r0",
                w_ptr: rows[0].w_ptr,
                gate_ptr: None,
                x_row_blk: rows[0].x_row_blk,
                acc_in: &u4_in,
                gate_acc_in: None,
            }],
        );
        let o1 = emit_quant_block_dot_multi(
            out,
            target,
            qtype,
            &format!("{pfx}_q1"),
            vy_ptr_ty,
            vy_ptr,
            &format!("%{pfx}_kbx4_1"),
            tid,
            &[RowDotSpec {
                tag_suffix: "r0",
                w_ptr: rows[0].w_ptr,
                gate_ptr: None,
                x_row_blk: rows[0].x_row_blk,
                acc_in: &o0[0].0,
                gate_acc_in: None,
            }],
        );
        let o2 = emit_quant_block_dot_multi(
            out,
            target,
            qtype,
            &format!("{pfx}_q2"),
            vy_ptr_ty,
            vy_ptr,
            &format!("%{pfx}_kbx4_2"),
            tid,
            &[RowDotSpec {
                tag_suffix: "r0",
                w_ptr: rows[0].w_ptr,
                gate_ptr: None,
                x_row_blk: rows[0].x_row_blk,
                acc_in: &o1[0].0,
                gate_acc_in: None,
            }],
        );
        let o3 = emit_quant_block_dot_multi(
            out,
            target,
            qtype,
            &format!("{pfx}_q3"),
            vy_ptr_ty,
            vy_ptr,
            &format!("%{pfx}_kbx4_3"),
            tid,
            &[RowDotSpec {
                tag_suffix: "r0",
                w_ptr: rows[0].w_ptr,
                gate_ptr: None,
                x_row_blk: rows[0].x_row_blk,
                acc_in: &o2[0].0,
                gate_acc_in: None,
            }],
        );
        let _ = write!(
            out,
            "  %{pfx}_u4_out = fadd float {}, 0.0\n\
             \x20 %{pfx}_b4_next = add i32 %{pfx}_b4, {step4}\n\
             \x20 %{pfx}_b4_end = add i32 %{pfx}_b4_next, {step4}\n\
             \x20 %{pfx}_more4 = icmp ule i32 %{pfx}_b4_end, {nblocks}\n\
             \x20 br i1 %{pfx}_more4, label %{pfx}_u4, label %{pfx}_pre_u2\n\n\
             {pfx}_pre_u2:\n\
             \x20 %{pfx}_b2_init = phi i32 [ 0, %{pfx}_entry ], [ %{pfx}_b4_next, %{pfx}_u4 ]\n\
             \x20 %{pfx}_u2_init0 = phi float [ 0.0, %{pfx}_entry ], [ %{pfx}_u4_out, %{pfx}_u4 ]\n\
             \x20 %{pfx}_b2_chk = add i32 %{pfx}_b2_init, {step2}\n\
             \x20 %{pfx}_can_u2 = icmp ule i32 %{pfx}_b2_chk, {nblocks}\n\
             \x20 br i1 %{pfx}_can_u2, label %{pfx}_u2, label %{pfx}_after_u2\n\n\
             {pfx}_u2:\n\
             \x20 %{pfx}_b2 = phi i32 [ %{pfx}_b2_init, %{pfx}_pre_u2 ], [ %{pfx}_b2_next, %{pfx}_u2 ]\n",
            o3[0].0
        );
        format!("{pfx}_pre_u2")
    } else {
        let _ = write!(
            out,
            "{pfx}_entry:\n\
             \x20 %{pfx}_can_u2 = icmp uge i32 {nblocks}, {step2}\n\
             \x20 br i1 %{pfx}_can_u2, label %{pfx}_u2, label %{pfx}_after_u2\n\n\
             {pfx}_u2:\n\
             \x20 %{pfx}_b2 = phi i32 [ 0, %{pfx}_entry ], [ %{pfx}_b2_next, %{pfx}_u2 ]\n"
        );
        format!("{pfx}_entry")
    };
    for r in 0..rows.len() {
        let init_up = if use_u4 && r == 0 {
            format!("%{pfx}_u2_init0")
        } else {
            "0.0".to_owned()
        };
        let _ = writeln!(
            out,
            "  %{pfx}_u2_up_{r} = phi float [ {init_up}, %{u2_pred_lbl} ], [ %{pfx}_u2_up_out_{r}, %{pfx}_u2 ]"
        );
        if has_gate {
            let _ = writeln!(
                out,
                "  %{pfx}_u2_gt_{r} = phi float [ 0.0, %{u2_pred_lbl} ], [ %{pfx}_u2_gt_out_{r}, %{pfx}_u2 ]"
            );
        }
    }
    let _ = write!(
        out,
        "  %{pfx}_kbx2_0 = add i32 %{pfx}_b2, {b_in_step}\n\
         \x20 %{pfx}_b2_mid = add i32 %{pfx}_b2, {step_blocks}\n\
         \x20 %{pfx}_kbx2_1 = add i32 %{pfx}_b2_mid, {b_in_step}\n"
    );
    let specs_a: Vec<RowDotSpec<'_>> = rows
        .iter()
        .enumerate()
        .map(|(r, rc)| RowDotSpec {
            tag_suffix: if r == 0 { "r0" } else { "r1" },
            w_ptr: rc.w_ptr,
            gate_ptr: rc.gate_ptr,
            x_row_blk: rc.x_row_blk,
            acc_in: if r == 0 { "0" } else { "1" }, // placeholder replaced below
            gate_acc_in: None,
        })
        .collect();
    let _ = specs_a;
    let acc_u2_in_up: Vec<String> = (0..rows.len()).map(|r| format!("%{pfx}_u2_up_{r}")).collect();
    let acc_u2_in_gt: Vec<String> = (0..rows.len()).map(|r| format!("%{pfx}_u2_gt_{r}")).collect();
    let tags: [&str; 4] = ["r0", "r1", "r2", "r3"];
    let step_a_specs: Vec<RowDotSpec<'_>> = rows
        .iter()
        .enumerate()
        .map(|(r, rc)| RowDotSpec {
            tag_suffix: tags[r],
            w_ptr: rc.w_ptr,
            gate_ptr: rc.gate_ptr,
            x_row_blk: rc.x_row_blk,
            acc_in: &acc_u2_in_up[r],
            gate_acc_in: has_gate.then_some(acc_u2_in_gt[r].as_str()),
        })
        .collect();
    let out_a = emit_quant_block_dot_multi(
        out,
        target,
        qtype,
        &format!("{pfx}_a"),
        vy_ptr_ty,
        vy_ptr,
        &format!("%{pfx}_kbx2_0"),
        tid,
        &step_a_specs,
    );
    let step_b_specs: Vec<RowDotSpec<'_>> = rows
        .iter()
        .enumerate()
        .map(|(r, rc)| RowDotSpec {
            tag_suffix: tags[r],
            w_ptr: rc.w_ptr,
            gate_ptr: rc.gate_ptr,
            x_row_blk: rc.x_row_blk,
            acc_in: &out_a[r].0,
            gate_acc_in: out_a[r].1.as_deref(),
        })
        .collect();
    let out_b = emit_quant_block_dot_multi(
        out,
        target,
        qtype,
        &format!("{pfx}_b"),
        vy_ptr_ty,
        vy_ptr,
        &format!("%{pfx}_kbx2_1"),
        tid,
        &step_b_specs,
    );
    for (r, (up_v, gt_v)) in out_b.iter().enumerate() {
        let _ = writeln!(out, "  %{pfx}_u2_up_out_{r} = fadd float {up_v}, 0.0");
        if let Some(gv) = gt_v {
            let _ = writeln!(out, "  %{pfx}_u2_gt_out_{r} = fadd float {gv}, 0.0");
        }
    }
    let b_after_u2_init = if use_u4 {
        format!("%{pfx}_b2_init")
    } else {
        "0".to_owned()
    };
    let _ = write!(
        out,
        "  %{pfx}_b2_next = add i32 %{pfx}_b2, {step2}\n\
         \x20 %{pfx}_b2_end = add i32 %{pfx}_b2_next, {step2}\n\
         \x20 %{pfx}_more2 = icmp ule i32 %{pfx}_b2_end, {nblocks}\n\
         \x20 br i1 %{pfx}_more2, label %{pfx}_u2, label %{pfx}_after_u2\n\n\
         {pfx}_after_u2:\n\
         \x20 %{pfx}_bs1 = phi i32 [ {b_after_u2_init}, %{u2_pred_lbl} ], [ %{pfx}_b2_next, %{pfx}_u2 ]\n"
    );
    for r in 0..rows.len() {
        let init_up = if use_u4 && r == 0 {
            format!("%{pfx}_u2_init0")
        } else {
            "0.0".to_owned()
        };
        let _ = writeln!(
            out,
            "  %{pfx}_s1_up_{r} = phi float [ {init_up}, %{u2_pred_lbl} ], [ %{pfx}_u2_up_out_{r}, %{pfx}_u2 ]"
        );
        if has_gate {
            let _ = writeln!(
                out,
                "  %{pfx}_s1_gt_{r} = phi float [ 0.0, %{u2_pred_lbl} ], [ %{pfx}_u2_gt_out_{r}, %{pfx}_u2 ]"
            );
        }
    }
    let _ = write!(
        out,
        "  %{pfx}_bs1_end = add i32 %{pfx}_bs1, {step_blocks}\n\
         \x20 %{pfx}_can_s1 = icmp ule i32 %{pfx}_bs1_end, {nblocks}\n\
         \x20 br i1 %{pfx}_can_s1, label %{pfx}_s1_body, label %{pfx}_after_s1\n\n\
         {pfx}_s1_body:\n\
         \x20 %{pfx}_kbx_s1 = add i32 %{pfx}_bs1, {b_in_step}\n"
    );
    let s1_in_up: Vec<String> = (0..rows.len()).map(|r| format!("%{pfx}_s1_up_{r}")).collect();
    let s1_in_gt: Vec<String> = (0..rows.len()).map(|r| format!("%{pfx}_s1_gt_{r}")).collect();
    let s1_specs: Vec<RowDotSpec<'_>> = rows
        .iter()
        .enumerate()
        .map(|(r, rc)| RowDotSpec {
            tag_suffix: tags[r],
            w_ptr: rc.w_ptr,
            gate_ptr: rc.gate_ptr,
            x_row_blk: rc.x_row_blk,
            acc_in: &s1_in_up[r],
            gate_acc_in: has_gate.then_some(s1_in_gt[r].as_str()),
        })
        .collect();
    let out_s1 = emit_quant_block_dot_multi(
        out,
        target,
        qtype,
        &format!("{pfx}_s1"),
        vy_ptr_ty,
        vy_ptr,
        &format!("%{pfx}_kbx_s1"),
        tid,
        &s1_specs,
    );
    let _ = write!(
        out,
        "  br label %{pfx}_after_s1\n\n\
         {pfx}_after_s1:\n\
         \x20 %{pfx}_btl = phi i32 [ %{pfx}_bs1, %{pfx}_after_u2 ], [ %{pfx}_bs1_end, %{pfx}_s1_body ]\n"
    );
    for (r, (s1_u, s1_g)) in out_s1.iter().enumerate() {
        let _ = writeln!(
            out,
            "  %{pfx}_tl_up_{r} = phi float [ %{pfx}_s1_up_{r}, %{pfx}_after_u2 ], [ {s1_u}, %{pfx}_s1_body ]"
        );
        if let Some(gv) = s1_g {
            let _ = writeln!(
                out,
                "  %{pfx}_tl_gt_{r} = phi float [ %{pfx}_s1_gt_{r}, %{pfx}_after_u2 ], [ {gv}, %{pfx}_s1_body ]"
            );
        }
    }
    let _ = write!(
        out,
        "  %{pfx}_kbx_tl = add i32 %{pfx}_btl, {b_in_step}\n\
         \x20 %{pfx}_ok_tl = icmp ult i32 %{pfx}_kbx_tl, {nblocks}\n\
         \x20 br i1 %{pfx}_ok_tl, label %{pfx}_tl_body, label %{pfx}_done\n\n\
         {pfx}_tl_body:\n"
    );
    let tl_in_up: Vec<String> = (0..rows.len()).map(|r| format!("%{pfx}_tl_up_{r}")).collect();
    let tl_in_gt: Vec<String> = (0..rows.len()).map(|r| format!("%{pfx}_tl_gt_{r}")).collect();
    let tl_specs: Vec<RowDotSpec<'_>> = rows
        .iter()
        .enumerate()
        .map(|(r, rc)| RowDotSpec {
            tag_suffix: tags[r],
            w_ptr: rc.w_ptr,
            gate_ptr: rc.gate_ptr,
            x_row_blk: rc.x_row_blk,
            acc_in: &tl_in_up[r],
            gate_acc_in: has_gate.then_some(tl_in_gt[r].as_str()),
        })
        .collect();
    let out_tl = emit_quant_block_dot_multi(
        out,
        target,
        qtype,
        &format!("{pfx}_tl"),
        vy_ptr_ty,
        vy_ptr,
        &format!("%{pfx}_kbx_tl"),
        tid,
        &tl_specs,
    );
    let done_lbl = format!("{pfx}_done");
    let _ = write!(out, "  br label %{done_lbl}\n\n{done_lbl}:\n");
    let mut finals = Vec::with_capacity(rows.len());
    for (r, (tl_u, tl_g)) in out_tl.iter().enumerate() {
        let f_up = format!("%{pfx}_fin_up_{r}");
        let _ = writeln!(
            out,
            "  {f_up} = phi float [ %{pfx}_tl_up_{r}, %{pfx}_after_s1 ], [ {tl_u}, %{pfx}_tl_body ]"
        );
        let f_gt = if let Some(gv) = tl_g {
            let fg = format!("%{pfx}_fin_gt_{r}");
            let _ = writeln!(
                out,
                "  {fg} = phi float [ %{pfx}_tl_gt_{r}, %{pfx}_after_s1 ], [ {gv}, %{pfx}_tl_body ]"
            );
            Some(fg)
        } else {
            None
        };
        finals.push((f_up, f_gt));
    }
    let _ = write!(out, "  br label %{exit_target}\n\n");
    (done_lbl, finals)
}

/// Emits a 1-row `addrspace(3)` loop for `W64` `flags = 1` (`F32` staged in `lds_vy`):
/// non-gated calls use a branch-free `u2` main loop + `s1` full step + single-shot `tl` tail
/// (matching `emit_unrolled_dot_subgraph` without dead `u4`); gated calls stay compact.
#[allow(clippy::too_many_arguments)]
fn emit_compact_lds_dot_subgraph(
    out: &mut String,
    target: IsaTarget,
    qtype: GgmlMmQuantType,
    pfx: &str,
    lds_vy_sym: &str,
    b_in_step: &str,
    tid: &str,
    nblocks: &str,
    step_blocks: u32,
    w_ptr: &str,
    gate_ptr: Option<&str>,
    x_row_blk: &str,
    exit_target: &str,
) -> (String, String, Option<String>) {
    let has_gate = gate_ptr.is_some();
    if !has_gate {
        let step2 = step_blocks * 2;
        let _ = write!(
            out,
            "{pfx}_entry:\n\
             \x20 %{pfx}_can_u2 = icmp uge i32 {nblocks}, {step2}\n\
             \x20 br i1 %{pfx}_can_u2, label %{pfx}_u2, label %{pfx}_after_u2\n\n\
             {pfx}_u2:\n\
             \x20 %{pfx}_b2 = phi i32 [ 0, %{pfx}_entry ], [ %{pfx}_b2_next, %{pfx}_u2 ]\n\
             \x20 %{pfx}_u2_acc = phi float [ 0.0, %{pfx}_entry ], [ %{pfx}_u2_out, %{pfx}_u2 ]\n\
             \x20 %{pfx}_kbx2_0 = add i32 %{pfx}_b2, {b_in_step}\n\
             \x20 %{pfx}_b2_mid = add i32 %{pfx}_b2, {step_blocks}\n\
             \x20 %{pfx}_kbx2_1 = add i32 %{pfx}_b2_mid, {b_in_step}\n"
        );
        let u2_in = format!("%{pfx}_u2_acc");
        let out_a = emit_quant_block_dot_multi(
            out,
            target,
            qtype,
            &format!("{pfx}_a"),
            "ptr addrspace(3)",
            lds_vy_sym,
            &format!("%{pfx}_kbx2_0"),
            tid,
            &[RowDotSpec {
                tag_suffix: "r0",
                w_ptr,
                gate_ptr: None,
                x_row_blk,
                acc_in: &u2_in,
                gate_acc_in: None,
            }],
        );
        let out_b = emit_quant_block_dot_multi(
            out,
            target,
            qtype,
            &format!("{pfx}_b"),
            "ptr addrspace(3)",
            lds_vy_sym,
            &format!("%{pfx}_kbx2_1"),
            tid,
            &[RowDotSpec {
                tag_suffix: "r0",
                w_ptr,
                gate_ptr: None,
                x_row_blk,
                acc_in: &out_a[0].0,
                gate_acc_in: None,
            }],
        );
        let _ = write!(
            out,
            "  %{pfx}_u2_out = fadd float {}, 0.0\n\
             \x20 %{pfx}_b2_next = add i32 %{pfx}_b2, {step2}\n\
             \x20 %{pfx}_b2_end = add i32 %{pfx}_b2_next, {step2}\n\
             \x20 %{pfx}_more2 = icmp ule i32 %{pfx}_b2_end, {nblocks}\n\
             \x20 br i1 %{pfx}_more2, label %{pfx}_u2, label %{pfx}_after_u2\n\n\
             {pfx}_after_u2:\n\
             \x20 %{pfx}_bs1 = phi i32 [ 0, %{pfx}_entry ], [ %{pfx}_b2_next, %{pfx}_u2 ]\n\
             \x20 %{pfx}_s1_acc = phi float [ 0.0, %{pfx}_entry ], [ %{pfx}_u2_out, %{pfx}_u2 ]\n\
             \x20 %{pfx}_bs1_end = add i32 %{pfx}_bs1, {step_blocks}\n\
             \x20 %{pfx}_can_s1 = icmp ule i32 %{pfx}_bs1_end, {nblocks}\n\
             \x20 br i1 %{pfx}_can_s1, label %{pfx}_s1_body, label %{pfx}_after_s1\n\n\
             {pfx}_s1_body:\n\
             \x20 %{pfx}_kbx_s1 = add i32 %{pfx}_bs1, {b_in_step}\n",
            out_b[0].0
        );
        let s1_in = format!("%{pfx}_s1_acc");
        let out_s1 = emit_quant_block_dot_multi(
            out,
            target,
            qtype,
            &format!("{pfx}_s1"),
            "ptr addrspace(3)",
            lds_vy_sym,
            &format!("%{pfx}_kbx_s1"),
            tid,
            &[RowDotSpec {
                tag_suffix: "r0",
                w_ptr,
                gate_ptr: None,
                x_row_blk,
                acc_in: &s1_in,
                gate_acc_in: None,
            }],
        );
        let _ = write!(
            out,
            "  br label %{pfx}_after_s1\n\n\
             {pfx}_after_s1:\n\
             \x20 %{pfx}_btl = phi i32 [ %{pfx}_bs1, %{pfx}_after_u2 ], [ %{pfx}_bs1_end, %{pfx}_s1_body ]\n\
             \x20 %{pfx}_tl_acc = phi float [ %{pfx}_s1_acc, %{pfx}_after_u2 ], [ {}, %{pfx}_s1_body ]\n\
             \x20 %{pfx}_kbx_tl = add i32 %{pfx}_btl, {b_in_step}\n\
             \x20 %{pfx}_ok_tl = icmp ult i32 %{pfx}_kbx_tl, {nblocks}\n\
             \x20 br i1 %{pfx}_ok_tl, label %{pfx}_tl_body, label %{pfx}_done\n\n\
             {pfx}_tl_body:\n",
            out_s1[0].0
        );
        let tl_in = format!("%{pfx}_tl_acc");
        let out_tl = emit_quant_block_dot_multi(
            out,
            target,
            qtype,
            &format!("{pfx}_tl"),
            "ptr addrspace(3)",
            lds_vy_sym,
            &format!("%{pfx}_kbx_tl"),
            tid,
            &[RowDotSpec {
                tag_suffix: "r0",
                w_ptr,
                gate_ptr: None,
                x_row_blk,
                acc_in: &tl_in,
                gate_acc_in: None,
            }],
        );
        let done_lbl = format!("{pfx}_done");
        let _ = write!(
            out,
            "  br label %{done_lbl}\n\n\
             {done_lbl}:\n\
             \x20 %{pfx}_fin = phi float [ %{pfx}_tl_acc, %{pfx}_after_s1 ], [ {}, %{pfx}_tl_body ]\n\
             \x20 br label %{exit_target}\n\n",
            out_tl[0].0
        );
        return (done_lbl, format!("%{pfx}_fin"), None);
    }
    let _ = write!(
        out,
        "{pfx}_entry:\n\
         \x20 br label %{pfx}_loop\n\n\
         {pfx}_loop:\n\
         \x20 %{pfx}_b = phi i32 [ 0, %{pfx}_entry ], [ %{pfx}_b_next, %{pfx}_latch ]\n\
         \x20 %{pfx}_acc = phi float [ 0.0, %{pfx}_entry ], [ %{pfx}_acc_next, %{pfx}_latch ]\n"
    );
    if has_gate {
        let _ = writeln!(
            out,
            "  %{pfx}_gacc = phi float [ 0.0, %{pfx}_entry ], [ %{pfx}_gacc_next, %{pfx}_latch ]"
        );
    }
    let _ = write!(
        out,
        "  %{pfx}_kbx = add i32 %{pfx}_b, {b_in_step}\n\
         \x20 %{pfx}_ok = icmp ult i32 %{pfx}_kbx, {nblocks}\n\
         \x20 br i1 %{pfx}_ok, label %{pfx}_body, label %{pfx}_latch\n\n\
         {pfx}_body:\n"
    );
    let gacc_name = format!("%{pfx}_gacc");
    let spec = [RowDotSpec {
        tag_suffix: "r0",
        w_ptr,
        gate_ptr,
        x_row_blk,
        acc_in: &format!("%{pfx}_acc"),
        gate_acc_in: has_gate.then_some(gacc_name.as_str()),
    }];
    let res = emit_quant_block_dot_multi(
        out,
        target,
        qtype,
        &format!("{pfx}_bd"),
        "ptr addrspace(3)",
        lds_vy_sym,
        &format!("%{pfx}_kbx"),
        tid,
        &spec,
    );
    let latch_lbl = format!("{pfx}_latch");
    let _ = write!(
        out,
        "  br label %{latch_lbl}\n\n\
         {latch_lbl}:\n\
         \x20 %{pfx}_acc_next = phi float [ %{pfx}_acc, %{pfx}_loop ], [ {}, %{pfx}_body ]\n",
        res[0].0
    );
    let g_out = if let Some(ref gv) = res[0].1 {
        let gn = format!("%{pfx}_gacc_next");
        let _ = writeln!(
            out,
            "  {gn} = phi float [ %{pfx}_gacc, %{pfx}_loop ], [ {gv}, %{pfx}_body ]"
        );
        Some(gn)
    } else {
        None
    };
    let _ = write!(
        out,
        "  %{pfx}_b_next = add i32 %{pfx}_b, {step_blocks}\n\
         \x20 %{pfx}_more = icmp ult i32 %{pfx}_b_next, {nblocks}\n\
         \x20 br i1 %{pfx}_more, label %{pfx}_loop, label %{exit_target}\n\n"
    );
    (latch_lbl, format!("%{pfx}_acc_next"), g_out)
}

const fn lanes_per_block(qtype: GgmlMmQuantType) -> u32 {
    match qtype {
        GgmlMmQuantType::Q4_0 | GgmlMmQuantType::Q4_1 | GgmlMmQuantType::Q8_0 | GgmlMmQuantType::Iq4Nl => 2,
        GgmlMmQuantType::Q4K | GgmlMmQuantType::Q5K | GgmlMmQuantType::Iq4Xs => 16,
        GgmlMmQuantType::Q6K => 32,
    }
}

const fn lanes_per_block_shift(qtype: GgmlMmQuantType) -> u32 {
    match qtype {
        GgmlMmQuantType::Q4_0 | GgmlMmQuantType::Q4_1 | GgmlMmQuantType::Q8_0 | GgmlMmQuantType::Iq4Nl => 1,
        GgmlMmQuantType::Q4K | GgmlMmQuantType::Q5K | GgmlMmQuantType::Iq4Xs => 4,
        GgmlMmQuantType::Q6K => 5,
    }
}

const fn qk_shift(qtype: GgmlMmQuantType) -> u32 {
    match qtype {
        GgmlMmQuantType::Q4_0 | GgmlMmQuantType::Q4_1 | GgmlMmQuantType::Q8_0 | GgmlMmQuantType::Iq4Nl => 5,
        GgmlMmQuantType::Q4K | GgmlMmQuantType::Q5K | GgmlMmQuantType::Q6K | GgmlMmQuantType::Iq4Xs => 8,
    }
}

fn emit_intra32_swizzle_reduce(out: &mut String, pfx: &str, init_val: &str) -> String {
    let mut cur = init_val.to_owned();
    for (step, mask) in [(16, 16415), (8, 8223), (4, 4127), (2, 2079), (1, 1055)] {
        let _ = write!(
            out,
            "  %{pfx}_ri_{step} = bitcast float {cur} to i32\n\
             \x20 %{pfx}_sw_{step} = call i32 @llvm.amdgcn.ds.swizzle(i32 %{pfx}_ri_{step}, i32 {mask})\n\
             \x20 %{pfx}_rf_{step} = bitcast i32 %{pfx}_sw_{step} to float\n\
             \x20 %{pfx}_rs_{step} = fadd float {cur}, %{pfx}_rf_{step}\n"
        );
        cur = format!("%{pfx}_rs_{step}");
    }
    cur
}

/// Emits the GLU epilogue matching `mmvq.cu` (`SWIGLU=2`, `GEGLU=1`, `SWIGLU_OAI=3`, `SWIGLU_CLAMP=6`, default `up * gate`).
fn emit_glu_epilogue(
    out: &mut String,
    pfx: &str,
    up_val: &str,
    gate_val: &str,
    glu_op: &str,
    glu_limit: &str,
) -> String {
    // Exact IEEE-754 f32 bit patterns via `bitcast i32 ... to float` so `llc` never rejects decimals.
    let log2e_bits = core::f32::consts::LOG2_E.to_bits() as i32;
    let sqrt_2_over_pi_bits = 0.797_884_6_f32.to_bits() as i32;
    let gelu_a_bits = 0.044_715_f32.to_bits() as i32;
    let oai_alpha_bits = 1.702_f32.to_bits() as i32;

    let _ = write!(
        out,
        "  %{pfx}_log2e = bitcast i32 {log2e_bits} to float\n\
         \x20 %{pfx}_s2pi = bitcast i32 {sqrt_2_over_pi_bits} to float\n\
         \x20 %{pfx}_ga = bitcast i32 {gelu_a_bits} to float\n\
         \x20 %{pfx}_alpha = bitcast i32 {oai_alpha_bits} to float\n\
         \x20 ; SWIGLU (op == 2)\n\
         \x20 %{pfx}_ng = fneg float {gate_val}\n\
         \x20 %{pfx}_nge = fmul float %{pfx}_ng, %{pfx}_log2e\n\
         \x20 %{pfx}_ex = call float @llvm.exp2.f32(float %{pfx}_nge)\n\
         \x20 %{pfx}_den = fadd float 1.0, %{pfx}_ex\n\
         \x20 %{pfx}_silu = fdiv float {gate_val}, %{pfx}_den\n\
         \x20 %{pfx}_swiglu = fmul float {up_val}, %{pfx}_silu\n\
         \x20 ; GEGLU (op == 1)\n\
         \x20 %{pfx}_g2 = fmul float {gate_val}, {gate_val}\n\
         \x20 %{pfx}_gag2 = call float @llvm.fma.f32(float %{pfx}_ga, float %{pfx}_g2, float 1.0)\n\
         \x20 %{pfx}_gin = fmul float {gate_val}, %{pfx}_gag2\n\
         \x20 %{pfx}_gz = fmul float %{pfx}_s2pi, %{pfx}_gin\n\
         \x20 %{pfx}_gzc = call float @llvm.maxnum.f32(float %{pfx}_gz, float -16.0)\n\
         \x20 %{pfx}_gzc2 = call float @llvm.minnum.f32(float %{pfx}_gzc, float 16.0)\n\
         \x20 %{pfx}_t2 = fmul float %{pfx}_gzc2, 2.0\n\
         \x20 %{pfx}_t2e = fmul float %{pfx}_t2, %{pfx}_log2e\n\
         \x20 %{pfx}_e2z = call float @llvm.exp2.f32(float %{pfx}_t2e)\n\
         \x20 %{pfx}_tnum = fsub float %{pfx}_e2z, 1.0\n\
         \x20 %{pfx}_tden = fadd float %{pfx}_e2z, 1.0\n\
         \x20 %{pfx}_tanh = fdiv float %{pfx}_tnum, %{pfx}_tden\n\
         \x20 %{pfx}_1pt = fadd float 1.0, %{pfx}_tanh\n\
         \x20 %{pfx}_hg = fmul float 0.5, {gate_val}\n\
         \x20 %{pfx}_gelu = fmul float %{pfx}_hg, %{pfx}_1pt\n\
         \x20 %{pfx}_geglu = fmul float {up_val}, %{pfx}_gelu\n\
         \x20 ; SWIGLU_OAI (op == 3)\n\
         \x20 %{pfx}_ox = call float @llvm.minnum.f32(float {gate_val}, float 7.0)\n\
         \x20 %{pfx}_og1 = call float @llvm.minnum.f32(float {up_val}, float 7.0)\n\
         \x20 %{pfx}_og = call float @llvm.maxnum.f32(float %{pfx}_og1, float -7.0)\n\
         \x20 %{pfx}_onx = fneg float %{pfx}_ox\n\
         \x20 %{pfx}_onxa = fmul float %{pfx}_onx, %{pfx}_alpha\n\
         \x20 %{pfx}_onxe = fmul float %{pfx}_onxa, %{pfx}_log2e\n\
         \x20 %{pfx}_oex = call float @llvm.exp2.f32(float %{pfx}_onxe)\n\
         \x20 %{pfx}_oden = fadd float 1.0, %{pfx}_oex\n\
         \x20 %{pfx}_osig = fdiv float %{pfx}_ox, %{pfx}_oden\n\
         \x20 %{pfx}_o1pg = fadd float 1.0, %{pfx}_og\n\
         \x20 %{pfx}_oai = fmul float %{pfx}_osig, %{pfx}_o1pg\n\
         \x20 ; SWIGLU_CLAMP (op == 6)\n\
         \x20 %{pfx}_nlim = fneg float {glu_limit}\n\
         \x20 %{pfx}_cg = call float @llvm.minnum.f32(float {gate_val}, float {glu_limit})\n\
         \x20 %{pfx}_cu1 = call float @llvm.minnum.f32(float {up_val}, float {glu_limit})\n\
         \x20 %{pfx}_cu = call float @llvm.maxnum.f32(float %{pfx}_cu1, float %{pfx}_nlim)\n\
         \x20 %{pfx}_ncg = fneg float %{pfx}_cg\n\
         \x20 %{pfx}_ncge = fmul float %{pfx}_ncg, %{pfx}_log2e\n\
         \x20 %{pfx}_cex = call float @llvm.exp2.f32(float %{pfx}_ncge)\n\
         \x20 %{pfx}_cden = fadd float 1.0, %{pfx}_cex\n\
         \x20 %{pfx}_csilu = fdiv float %{pfx}_cg, %{pfx}_cden\n\
         \x20 %{pfx}_clamp = fmul float %{pfx}_csilu, %{pfx}_cu\n\
         \x20 ; Default (up * gate)\n\
         \x20 %{pfx}_def = fmul float {up_val}, {gate_val}\n\
         \x20 %{pfx}_is_sw = icmp eq i32 {glu_op}, 2\n\
         \x20 %{pfx}_is_ge = icmp eq i32 {glu_op}, 1\n\
         \x20 %{pfx}_is_oa = icmp eq i32 {glu_op}, 3\n\
         \x20 %{pfx}_is_cl = icmp eq i32 {glu_op}, 6\n\
         \x20 %{pfx}_s1 = select i1 %{pfx}_is_cl, float %{pfx}_clamp, float %{pfx}_def\n\
         \x20 %{pfx}_s2 = select i1 %{pfx}_is_oa, float %{pfx}_oai, float %{pfx}_s1\n\
         \x20 %{pfx}_s3 = select i1 %{pfx}_is_ge, float %{pfx}_geglu, float %{pfx}_s2\n\
         \x20 %{pfx}_s4 = select i1 %{pfx}_is_sw, float %{pfx}_swiglu, float %{pfx}_s3\n"
    );
    format!("%{pfx}_s4")
}

fn emit_single_row_epilogue_store(
    out: &mut String,
    pfx: &str,
    entry_lbl: &str,
    tot_up: &str,
    tot_gt: &str,
    dst_idx: &str,
    next_lbl: &str,
) {
    let _ = write!(
        out,
        "  %{pfx}_has_xb = icmp ne ptr addrspace(1) %x_bias_ptr, null\n\
         \x20 br i1 %{pfx}_has_xb, label %{pfx}_load_xb, label %{pfx}_after_xb\n\n\
         {pfx}_load_xb:\n\
         \x20 %{pfx}_xb_p = getelementptr inbounds float, ptr addrspace(1) %x_bias_ptr, i64 {dst_idx}\n\
         \x20 %{pfx}_xb_v = load float, ptr addrspace(1) %{pfx}_xb_p, align 4\n\
         \x20 %{pfx}_up_wb = fadd float {tot_up}, %{pfx}_xb_v\n\
         \x20 br label %{pfx}_after_xb\n\n\
         {pfx}_after_xb:\n\
         \x20 %{pfx}_up_val = phi float [ {tot_up}, %{entry_lbl} ], [ %{pfx}_up_wb, %{pfx}_load_xb ]\n\
         \x20 br i1 %use_gate, label %{pfx}_apply_gate, label %{pfx}_store_res\n\n\
         {pfx}_apply_gate:\n\
         \x20 %{pfx}_has_gb = icmp ne ptr addrspace(1) %gate_bias_ptr, null\n\
         \x20 br i1 %{pfx}_has_gb, label %{pfx}_load_gb, label %{pfx}_after_gb\n\n\
         {pfx}_load_gb:\n\
         \x20 %{pfx}_gb_p = getelementptr inbounds float, ptr addrspace(1) %gate_bias_ptr, i64 {dst_idx}\n\
         \x20 %{pfx}_gb_v = load float, ptr addrspace(1) %{pfx}_gb_p, align 4\n\
         \x20 %{pfx}_gt_wb = fadd float {tot_gt}, %{pfx}_gb_v\n\
         \x20 br label %{pfx}_after_gb\n\n\
         {pfx}_after_gb:\n\
         \x20 %{pfx}_gt_val = phi float [ {tot_gt}, %{pfx}_apply_gate ], [ %{pfx}_gt_wb, %{pfx}_load_gb ]\n"
    );
    let glu_res = emit_glu_epilogue(
        out,
        &format!("{pfx}_glu"),
        &format!("%{pfx}_up_val"),
        &format!("%{pfx}_gt_val"),
        "%glu_op",
        "%glu_limit",
    );
    let _ = write!(
        out,
        "  br label %{pfx}_store_res\n\n\
         {pfx}_store_res:\n\
         \x20 %{pfx}_final_raw = phi float [ %{pfx}_up_val, %{pfx}_after_xb ], [ {glu_res}, %{pfx}_after_gb ]\n\
         \x20 br i1 %has_dst_scale, label %{pfx}_scale_res, label %{pfx}_do_store\n\n\
         {pfx}_scale_res:\n\
         \x20 %{pfx}_final_sc = fmul float %{pfx}_final_raw, %dst_scale\n\
         \x20 br label %{pfx}_do_store\n\n\
         {pfx}_do_store:\n\
         \x20 %{pfx}_final_v = phi float [ %{pfx}_final_raw, %{pfx}_store_res ], [ %{pfx}_final_sc, %{pfx}_scale_res ]\n\
         \x20 %{pfx}_out_p = getelementptr inbounds float, ptr addrspace(1) %dst_ptr, i64 {dst_idx}\n\
         \x20 store float %{pfx}_final_v, ptr addrspace(1) %{pfx}_out_p, align 4\n\
         \x20 br label %{next_lbl}\n\n"
    );
}

fn emit_mmvq_single_kernel(
    out: &mut String,
    target: IsaTarget,
    width: MmvqWaveWidth,
    qtype: GgmlMmQuantType,
    attr_idx: u32,
) {
    let kname = ggml_mmvq_kernel_name(width, qtype);
    let row_lanes = width.lane_width();
    let step_blocks = row_lanes / lanes_per_block(qtype);
    let b_shift = lanes_per_block_shift(qtype);
    let k_shift = qk_shift(qtype);
    let is_wave64_hw = target.native_wave_size() == 64;
    let lds_vy_words = width.padded_lds_vy_words();
    let lds_vy_sym = if width == MmvqWaveWidth::W64 {
        "@amda_mmvq_dyn_lds".to_owned()
    } else {
        format!("@{kname}.lds_vy")
    };

    if lds_vy_words > 0 {
        let _ = writeln!(
            out,
            "{lds_vy_sym} = internal unnamed_addr addrspace(3) global [{lds_vy_words} x i32] poison, align 16"
        );
    }
    if !is_wave64_hw {
        if width == MmvqWaveWidth::W256 {
            for nm in ["lds_up0", "lds_up1", "lds_gt0", "lds_gt1"] {
                let _ = writeln!(
                    out,
                    "@{kname}.{nm} = internal unnamed_addr addrspace(3) global [2 x float] poison, align 8"
                );
            }
            out.push('\n');
        } else {
            let _ = writeln!(
                out,
                "@{kname}.lds_up = internal unnamed_addr addrspace(3) global [1 x float] poison, align 4"
            );
            let _ = writeln!(
                out,
                "@{kname}.lds_gt = internal unnamed_addr addrspace(3) global [1 x float] poison, align 4\n"
            );
        }
    } else {
        out.push('\n');
    }

    let (p_vx, p_dst, p_gate) = ("%in_vx_ptr", "%in_dst_ptr", "%in_gate_ptr");
    let _ = writeln!(
        out,
        "define amdgpu_kernel void @{kname}(\
         ptr addrspace(1) readonly {p_vx}, \
         ptr addrspace(1) readonly %vy_ptr, \
         ptr addrspace(1) writeonly {p_dst}, \
         ptr addrspace(1) readonly %x_bias_ptr, \
         ptr addrspace(1) readonly {p_gate}, \
         ptr addrspace(1) readonly %gate_bias_ptr, \
         i32 %ncols_x, i32 %nrows_dst, i32 %stride_row_x, i32 %stride_col_y, i32 %stride_col_dst, \
         i32 %channel_ratio_d, i32 %stride_channel_x, i32 %stride_channel_y, i32 %stride_channel_dst, \
         i32 %sample_ratio_d, i32 %stride_sample_x, i32 %stride_sample_y, i32 %stride_sample_dst, \
         i32 %glu_op, float %glu_limit, i32 %_reserved, \
         ptr addrspace(1) readonly %ids_ptr, \
         ptr addrspace(1) readonly %shared_up_ptr, \
         ptr addrspace(1) readonly %shared_gate_ptr, \
         ptr addrspace(1) writeonly %shared_dst_ptr, \
         i32 %nchannels_y, i32 %shared_stride_col_dst, i32 %n_routed_experts, float %dst_scale) #{attr_idx} {{"
    );

    if width == MmvqWaveWidth::W64 {
        let _ = write!(
            out,
            "entry:\n\
             \x20 %raw_tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
             \x20 %wg_x = call i32 @llvm.amdgcn.workgroup.id.x()\n\
             \x20 %tid = add i32 %raw_tid, 0\n\
             \x20 %row = add i32 %wg_x, 0\n\
             \x20 %wg_y = call i32 @llvm.amdgcn.workgroup.id.y()\n\
             \x20 %sp_dst = call i32 @llvm.amdgcn.workgroup.id.z()\n\
             \x20 %has_shared = icmp ne ptr addrspace(1) %shared_up_ptr, null\n\
             \x20 %is_last_y = icmp eq i32 %wg_y, %n_routed_experts\n\
             \x20 %is_shared = and i1 %has_shared, %is_last_y\n\
             \x20 %vx_ptr = select i1 %is_shared, ptr addrspace(1) %shared_up_ptr, ptr addrspace(1) %in_vx_ptr\n\
             \x20 %gate_ptr = select i1 %is_shared, ptr addrspace(1) %shared_gate_ptr, ptr addrspace(1) %in_gate_ptr\n\
             \x20 %dst_ptr = select i1 %is_shared, ptr addrspace(1) %shared_dst_ptr, ptr addrspace(1) %in_dst_ptr\n\
             \x20 %ch_dst = select i1 %is_shared, i32 0, i32 %wg_y\n\
             \x20 %sh_sc_pos = icmp ugt i32 %shared_stride_col_dst, 0\n\
             \x20 %use_sh_rows = and i1 %is_shared, %sh_sc_pos\n\
             \x20 %eff_nrows_dst = select i1 %use_sh_rows, i32 %shared_stride_col_dst, i32 %nrows_dst\n\
             \x20 %row_ok = icmp ult i32 %row, %eff_nrows_dst\n\
             \x20 %has_ids_ptr = icmp ne ptr addrspace(1) %ids_ptr, null\n\
             \x20 %not_shared = xor i1 %is_shared, true\n\
             \x20 %use_ids = and i1 %has_ids_ptr, %not_shared\n\
             \x20 br i1 %use_ids, label %moe_load_id, label %no_ids\n\n\
             moe_load_id:\n\
             \x20 %ch_dst_i64 = zext i32 %ch_dst to i64\n\
             \x20 %id_p = getelementptr inbounds i32, ptr addrspace(1) %ids_ptr, i64 %ch_dst_i64\n\
             \x20 %exp_id = load i32, ptr addrspace(1) %id_p, align 4\n\
             \x20 %id_neg = icmp slt i32 %exp_id, 0\n\
             \x20 br i1 %id_neg, label %moe_zero_exit, label %moe_id_ok\n\n\
             moe_zero_exit:\n\
             \x20 %is_t0_z = icmp eq i32 %tid, 0\n\
             \x20 %do_z = and i1 %is_t0_z, %row_ok\n\
             \x20 br i1 %do_z, label %moe_store_zero, label %exit\n\n\
             moe_store_zero:\n\
             \x20 %sp_z64 = zext i32 %sp_dst to i64\n\
             \x20 %ch_z64 = zext i32 %ch_dst to i64\n\
             \x20 %row_z64 = zext i32 %row to i64\n\
             \x20 %ssd_z64 = zext i32 %stride_sample_dst to i64\n\
             \x20 %scd_z64 = zext i32 %stride_channel_dst to i64\n\
             \x20 %z_sp = mul i64 %sp_z64, %ssd_z64\n\
             \x20 %z_ch = mul i64 %ch_z64, %scd_z64\n\
             \x20 %z_sc = add i64 %z_sp, %z_ch\n\
             \x20 %z_idx = add i64 %z_sc, %row_z64\n\
             \x20 %z_p = getelementptr inbounds float, ptr addrspace(1) %dst_ptr, i64 %z_idx\n\
             \x20 store float 0.0, ptr addrspace(1) %z_p, align 4\n\
             \x20 br label %exit\n\n\
             moe_id_ok:\n\
             \x20 %ncy_pos = icmp ugt i32 %nchannels_y, 0\n\
             \x20 %ncy_safe = select i1 %ncy_pos, i32 %nchannels_y, i32 1\n\
             \x20 %moe_ch_y = urem i32 %ch_dst, %ncy_safe\n\
             \x20 br label %ch_resolved\n\n\
             no_ids:\n\
             \x20 %cr_pos = icmp ugt i32 %channel_ratio_d, 0\n\
             \x20 %cr_safe = select i1 %cr_pos, i32 %channel_ratio_d, i32 1\n\
             \x20 %std_ch_x = udiv i32 %ch_dst, %cr_safe\n\
             \x20 %non_id_ch_x = select i1 %is_shared, i32 0, i32 %std_ch_x\n\
             \x20 br label %ch_resolved\n\n\
             ch_resolved:\n\
             \x20 %ch_x = phi i32 [ %exp_id, %moe_id_ok ], [ %non_id_ch_x, %no_ids ]\n\
             \x20 %ch_y = phi i32 [ %moe_ch_y, %moe_id_ok ], [ %ch_dst, %no_ids ]\n\
             \x20 %sr_pos = icmp ugt i32 %sample_ratio_d, 0\n\
             \x20 %sr_safe = select i1 %sr_pos, i32 %sample_ratio_d, i32 1\n\
             \x20 %sp_x = udiv i32 %sp_dst, %sr_safe\n\
             \x20 %sp_dst64 = zext i32 %sp_dst to i64\n\
             \x20 %ch_dst64 = zext i32 %ch_dst to i64\n\
             \x20 %sp_x64 = zext i32 %sp_x to i64\n\
             \x20 %ch_x64 = zext i32 %ch_x to i64\n\
             \x20 %ch_y64 = zext i32 %ch_y to i64\n\
             \x20 %row64 = zext i32 %row to i64\n\
             \x20 %ssy64 = zext i32 %stride_sample_y to i64\n\
             \x20 %scy64 = zext i32 %stride_channel_y to i64\n\
             \x20 %y_sp_off = mul i64 %sp_dst64, %ssy64\n\
             \x20 %y_ch_off = mul i64 %ch_y64, %scy64\n\
             \x20 %y_blk_off = add i64 %y_sp_off, %y_ch_off\n\
             \x20 %y_byte_off = mul i64 %y_blk_off, 36\n\
             \x20 %y_row_ptr = getelementptr inbounds i8, ptr addrspace(1) %vy_ptr, i64 %y_byte_off\n\
             \x20 %ssx64 = zext i32 %stride_sample_x to i64\n\
             \x20 %scx64 = zext i32 %stride_channel_x to i64\n\
             \x20 %srx64 = zext i32 %stride_row_x to i64\n\
             \x20 %x_sp_off = mul i64 %sp_x64, %ssx64\n\
             \x20 %x_ch_off = mul i64 %ch_x64, %scx64\n\
             \x20 %x_r_off = mul i64 %row64, %srx64\n\
             \x20 %x_sc_sum = add i64 %x_sp_off, %x_ch_off\n\
             \x20 %x_row_blk = add i64 %x_sc_sum, %x_r_off\n\
             \x20 %nblocks = lshr i32 %ncols_x, {k_shift}\n\
             \x20 %nyblocks = lshr i32 %ncols_x, 5\n\
             \x20 %b_in_step = lshr i32 %tid, {b_shift}\n\
             \x20 %use_gate = icmp ne ptr addrspace(1) %gate_ptr, null\n\
             \x20 %nb_gt0 = icmp ugt i32 %nblocks, 0\n\
             \x20 %f32_bit = and i32 %_reserved, 1\n\
             \x20 %is_f32_src = icmp ne i32 %f32_bit, 0\n\
             \x20 %do_vy_q = and i1 %nb_gt0, %is_f32_src\n\
             \x20 br i1 %do_vy_q, label %vy_q_init, label %after_vy\n\n"
        );
        emit_w64_lds_vy_quantize_stage(
            out,
            &lds_vy_sym,
            "%y_row_ptr",
            "%raw_tid",
            "%nyblocks",
            "lds_dispatch",
        );
        let _ = write!(
            out,
            "lds_dispatch:\n\
             \x20 %enter_lds = and i1 %row_ok, %nb_gt0\n\
             \x20 br i1 %enter_lds, label %lds_chk_gate, label %reduce\n\n\
             lds_chk_gate:\n\
             \x20 br i1 %use_gate, label %ldsg_entry, label %ldsng_entry\n\n"
        );
        let (ldsng_lbl, ldsng_up, _) = emit_compact_lds_dot_subgraph(
            out,
            target,
            qtype,
            "ldsng",
            &lds_vy_sym,
            "%b_in_step",
            "%tid",
            "%nblocks",
            step_blocks,
            "%vx_ptr",
            None,
            "%x_row_blk",
            "reduce",
        );
        let (ldsg_lbl, ldsg_up, ldsg_gt) = emit_compact_lds_dot_subgraph(
            out,
            target,
            qtype,
            "ldsg",
            &lds_vy_sym,
            "%b_in_step",
            "%tid",
            "%nblocks",
            step_blocks,
            "%vx_ptr",
            Some("%gate_ptr"),
            "%x_row_blk",
            "reduce",
        );
        let ldsg_gt = ldsg_gt.expect("lds gate emitted");

        let _ = write!(
            out,
            "after_vy:\n\
             \x20 %enter_gbl = and i1 %row_ok, %nb_gt0\n\
             \x20 br i1 %enter_gbl, label %gbl_chk_gate, label %reduce\n\n\
             gbl_chk_gate:\n\
             \x20 br i1 %use_gate, label %gblg_entry, label %gblng_entry\n\n"
        );
        let (gblng_lbl, gblng_res) = emit_unrolled_dot_subgraph(
            out,
            target,
            qtype,
            "gblng",
            "ptr addrspace(1)",
            "%y_row_ptr",
            "%b_in_step",
            "%tid",
            "%nblocks",
            step_blocks,
            &[LoopRowCfg {
                w_ptr: "%vx_ptr",
                gate_ptr: None,
                x_row_blk: "%x_row_blk",
            }],
            "reduce",
        );
        let (gblg_lbl, gblg_res) = emit_unrolled_dot_subgraph(
            out,
            target,
            qtype,
            "gblg",
            "ptr addrspace(1)",
            "%y_row_ptr",
            "%b_in_step",
            "%tid",
            "%nblocks",
            step_blocks,
            &[LoopRowCfg {
                w_ptr: "%vx_ptr",
                gate_ptr: Some("%gate_ptr"),
                x_row_blk: "%x_row_blk",
            }],
            "reduce",
        );
        let gblng_up = &gblng_res[0].0;
        let gblg_up = &gblg_res[0].0;
        let gblg_gt = gblg_res[0].1.as_deref().expect("gbl gate emitted");

        let _ = write!(
            out,
            "reduce:\n\
             \x20 %r_up_0 = phi float [ 0.0, %lds_dispatch ], [ 0.0, %after_vy ], [ {ldsng_up}, %{ldsng_lbl} ], [ {ldsg_up}, %{ldsg_lbl} ], [ {gblng_up}, %{gblng_lbl} ], [ {gblg_up}, %{gblg_lbl} ]\n\
             \x20 %r_gt_0 = phi float [ 0.0, %lds_dispatch ], [ 0.0, %after_vy ], [ 0.0, %{ldsng_lbl} ], [ {ldsg_gt}, %{ldsg_lbl} ], [ 0.0, %{gblng_lbl} ], [ {gblg_gt}, %{gblg_lbl} ]\n"
        );
        let r_up_32 = emit_intra32_swizzle_reduce(out, "rup", "%r_up_0");
        let r_gt_32 = emit_intra32_swizzle_reduce(out, "rgt", "%r_gt_0");
        if is_wave64_hw {
            let _ = write!(
                out,
                "  %up_b32 = bitcast float {r_up_32} to i32\n\
                 \x20 %up_p32_i = call i32 @llvm.amdgcn.ds.bpermute(i32 128, i32 %up_b32)\n\
                 \x20 %up_p32 = bitcast i32 %up_p32_i to float\n\
                 \x20 %tot_up = fadd float {r_up_32}, %up_p32\n\
                 \x20 %gt_b32 = bitcast float {r_gt_32} to i32\n\
                 \x20 %gt_p32_i = call i32 @llvm.amdgcn.ds.bpermute(i32 128, i32 %gt_b32)\n\
                 \x20 %gt_p32 = bitcast i32 %gt_p32_i to float\n\
                 \x20 %tot_gt = fadd float {r_gt_32}, %gt_p32\n\
                 \x20 %is_t0 = icmp eq i32 %tid, 0\n\
                 \x20 %do_write = and i1 %is_t0, %row_ok\n\
                 \x20 br i1 %do_write, label %write_out, label %exit\n\n\
                 write_out:\n"
            );
        } else {
            let _ = write!(
                out,
                "  %is_t32 = icmp eq i32 %tid, 32\n\
                 \x20 br i1 %is_t32, label %lds_wr, label %lds_sync\n\n\
                 lds_wr:\n\
                 \x20 store float {r_up_32}, ptr addrspace(3) @{kname}.lds_up, align 4\n\
                 \x20 store float {r_gt_32}, ptr addrspace(3) @{kname}.lds_gt, align 4\n\
                 \x20 br label %lds_sync\n\n\
                 lds_sync:\n\
                 \x20 fence syncscope(\"workgroup\") release\n\
                 \x20 call void @llvm.amdgcn.s.barrier()\n\
                 \x20 fence syncscope(\"workgroup\") acquire\n\
                 \x20 %is_t0 = icmp eq i32 %tid, 0\n\
                 \x20 %do_write = and i1 %is_t0, %row_ok\n\
                 \x20 br i1 %do_write, label %write_out, label %exit\n\n\
                 write_out:\n\
                 \x20 %hi_up = load float, ptr addrspace(3) @{kname}.lds_up, align 4\n\
                 \x20 %tot_up = fadd float {r_up_32}, %hi_up\n\
                 \x20 %hi_gt = load float, ptr addrspace(3) @{kname}.lds_gt, align 4\n\
                 \x20 %tot_gt = fadd float {r_gt_32}, %hi_gt\n"
            );
        }
        let _ = write!(
            out,
            "  %ssd64 = zext i32 %stride_sample_dst to i64\n\
             \x20 %scd64 = zext i32 %stride_channel_dst to i64\n\
             \x20 %d_sp = mul i64 %sp_dst64, %ssd64\n\
             \x20 %d_ch = mul i64 %ch_dst64, %scd64\n\
             \x20 %d_sc = add i64 %d_sp, %d_ch\n\
             \x20 %dst_idx = add i64 %d_sc, %row64\n\
             \x20 %ds_bit = and i32 %_reserved, {GGML_MMVQ_FLAG_DST_SCALE}\n\
             \x20 %has_dst_scale = icmp ne i32 %ds_bit, 0\n"
        );
        emit_single_row_epilogue_store(
            out,
            "ep0",
            "write_out",
            "%tot_up",
            "%tot_gt",
            "%dst_idx",
            "exit",
        );
        out.push_str("exit:\n  ret void\n}\n\n");
        return;
    }

    // W256: 128 threads = 2 independent 64-lane waves × 2 output rows/wave = 4 rows/WG,
    // 0 LDS & 0 barriers on Wave64, sharing `vy` in VGPRs across both rows (and MoE routed/shared!).
    let _ = write!(
        out,
        "entry:\n\
         \x20 %raw_tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %wg_x = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %wave_id = lshr i32 %raw_tid, 6\n\
         \x20 %tid = and i32 %raw_tid, 63\n\
         \x20 %wg4 = shl i32 %wg_x, 2\n\
         \x20 %w2 = shl i32 %wave_id, 1\n\
         \x20 %row0 = add i32 %wg4, %w2\n\
         \x20 %row1 = add i32 %row0, 1\n\
         \x20 %wg_y = call i32 @llvm.amdgcn.workgroup.id.y()\n\
         \x20 %sp_dst = call i32 @llvm.amdgcn.workgroup.id.z()\n\
         \x20 %has_shared = icmp ne ptr addrspace(1) %shared_up_ptr, null\n\
         \x20 %is_last_y = icmp eq i32 %wg_y, %n_routed_experts\n\
         \x20 %is_shared = and i1 %has_shared, %is_last_y\n\
         \x20 %vx_ptr = select i1 %is_shared, ptr addrspace(1) %shared_up_ptr, ptr addrspace(1) %in_vx_ptr\n\
         \x20 %gate_ptr = select i1 %is_shared, ptr addrspace(1) %shared_gate_ptr, ptr addrspace(1) %in_gate_ptr\n\
         \x20 %dst_ptr = select i1 %is_shared, ptr addrspace(1) %shared_dst_ptr, ptr addrspace(1) %in_dst_ptr\n\
         \x20 %ch_dst = select i1 %is_shared, i32 0, i32 %wg_y\n\
         \x20 %sh_sc_pos = icmp ugt i32 %shared_stride_col_dst, 0\n\
         \x20 %use_sh_rows = and i1 %is_shared, %sh_sc_pos\n\
         \x20 %eff_nrows_dst = select i1 %use_sh_rows, i32 %shared_stride_col_dst, i32 %nrows_dst\n\
         \x20 %row0_ok = icmp ult i32 %row0, %eff_nrows_dst\n\
         \x20 %row1_ok = icmp ult i32 %row1, %eff_nrows_dst\n\
         \x20 %row1_safe = select i1 %row1_ok, i32 %row1, i32 %row0\n\
         \x20 %has_ids_ptr = icmp ne ptr addrspace(1) %ids_ptr, null\n\
         \x20 %not_shared = xor i1 %is_shared, true\n\
         \x20 %use_ids = and i1 %has_ids_ptr, %not_shared\n\
         \x20 br i1 %use_ids, label %moe_load_id, label %no_ids\n\n\
         moe_load_id:\n\
         \x20 %ch_dst_i64 = zext i32 %ch_dst to i64\n\
         \x20 %id_p = getelementptr inbounds i32, ptr addrspace(1) %ids_ptr, i64 %ch_dst_i64\n\
         \x20 %exp_id = load i32, ptr addrspace(1) %id_p, align 4\n\
         \x20 %id_neg = icmp slt i32 %exp_id, 0\n\
         \x20 br i1 %id_neg, label %moe_zero_exit, label %moe_id_ok\n\n\
         moe_zero_exit:\n\
         \x20 %is_t0_z = icmp eq i32 %tid, 0\n\
         \x20 %do_z0 = and i1 %is_t0_z, %row0_ok\n\
         \x20 br i1 %do_z0, label %moe_store_zero0, label %exit\n\n\
         moe_store_zero0:\n\
         \x20 %sp_z64 = zext i32 %sp_dst to i64\n\
         \x20 %ch_z64 = zext i32 %ch_dst to i64\n\
         \x20 %row0_z64 = zext i32 %row0 to i64\n\
         \x20 %ssd_z64 = zext i32 %stride_sample_dst to i64\n\
         \x20 %scd_z64 = zext i32 %stride_channel_dst to i64\n\
         \x20 %z_sp = mul i64 %sp_z64, %ssd_z64\n\
         \x20 %z_ch = mul i64 %ch_z64, %scd_z64\n\
         \x20 %z_sc = add i64 %z_sp, %z_ch\n\
         \x20 %z_idx0 = add i64 %z_sc, %row0_z64\n\
         \x20 %z_p0 = getelementptr inbounds float, ptr addrspace(1) %dst_ptr, i64 %z_idx0\n\
         \x20 store float 0.0, ptr addrspace(1) %z_p0, align 4\n\
         \x20 br i1 %row1_ok, label %moe_store_zero1, label %exit\n\n\
         moe_store_zero1:\n\
         \x20 %row1_z64 = zext i32 %row1 to i64\n\
         \x20 %z_idx1 = add i64 %z_sc, %row1_z64\n\
         \x20 %z_p1 = getelementptr inbounds float, ptr addrspace(1) %dst_ptr, i64 %z_idx1\n\
         \x20 store float 0.0, ptr addrspace(1) %z_p1, align 4\n\
         \x20 br label %exit\n\n\
         moe_id_ok:\n\
         \x20 %ncy_pos = icmp ugt i32 %nchannels_y, 0\n\
         \x20 %ncy_safe = select i1 %ncy_pos, i32 %nchannels_y, i32 1\n\
         \x20 %moe_ch_y = urem i32 %ch_dst, %ncy_safe\n\
         \x20 br label %ch_resolved\n\n\
         no_ids:\n\
         \x20 %cr_pos = icmp ugt i32 %channel_ratio_d, 0\n\
         \x20 %cr_safe = select i1 %cr_pos, i32 %channel_ratio_d, i32 1\n\
         \x20 %std_ch_x = udiv i32 %ch_dst, %cr_safe\n\
         \x20 %non_id_ch_x = select i1 %is_shared, i32 0, i32 %std_ch_x\n\
         \x20 br label %ch_resolved\n\n\
         ch_resolved:\n\
         \x20 %ch_x = phi i32 [ %exp_id, %moe_id_ok ], [ %non_id_ch_x, %no_ids ]\n\
         \x20 %ch_y = phi i32 [ %moe_ch_y, %moe_id_ok ], [ %ch_dst, %no_ids ]\n\
         \x20 %sr_pos = icmp ugt i32 %sample_ratio_d, 0\n\
         \x20 %sr_safe = select i1 %sr_pos, i32 %sample_ratio_d, i32 1\n\
         \x20 %sp_x = udiv i32 %sp_dst, %sr_safe\n\
         \x20 %sp_dst64 = zext i32 %sp_dst to i64\n\
         \x20 %ch_dst64 = zext i32 %ch_dst to i64\n\
         \x20 %sp_x64 = zext i32 %sp_x to i64\n\
         \x20 %ch_x64 = zext i32 %ch_x to i64\n\
         \x20 %ch_y64 = zext i32 %ch_y to i64\n\
         \x20 %row0_64 = zext i32 %row0 to i64\n\
         \x20 %row1_64 = zext i32 %row1 to i64\n\
         \x20 %row1s_64 = zext i32 %row1_safe to i64\n\
         \x20 %ssy64 = zext i32 %stride_sample_y to i64\n\
         \x20 %scy64 = zext i32 %stride_channel_y to i64\n\
         \x20 %y_sp_off = mul i64 %sp_dst64, %ssy64\n\
         \x20 %y_ch_off = mul i64 %ch_y64, %scy64\n\
         \x20 %y_blk_off = add i64 %y_sp_off, %y_ch_off\n\
         \x20 %y_byte_off = mul i64 %y_blk_off, 36\n\
         \x20 %y_row_ptr = getelementptr inbounds i8, ptr addrspace(1) %vy_ptr, i64 %y_byte_off\n\
         \x20 %ssx64 = zext i32 %stride_sample_x to i64\n\
         \x20 %scx64 = zext i32 %stride_channel_x to i64\n\
         \x20 %srx64 = zext i32 %stride_row_x to i64\n\
         \x20 %x_sp_off = mul i64 %sp_x64, %ssx64\n\
         \x20 %x_ch_off = mul i64 %ch_x64, %scx64\n\
         \x20 %x_sc_sum = add i64 %x_sp_off, %x_ch_off\n\
         \x20 %x_r0_off = mul i64 %row0_64, %srx64\n\
         \x20 %x_r1_off = mul i64 %row1s_64, %srx64\n\
         \x20 %x_row_blk0 = add i64 %x_sc_sum, %x_r0_off\n\
         \x20 %x_row_blk1 = add i64 %x_sc_sum, %x_r1_off\n\
         \x20 %nblocks = lshr i32 %ncols_x, {k_shift}\n\
         \x20 %b_in_step = lshr i32 %tid, {b_shift}\n\
         \x20 %use_gate = icmp ne ptr addrspace(1) %gate_ptr, null\n\
         \x20 %nb_gt0 = icmp ugt i32 %nblocks, 0\n\
         \x20 %enter_k = and i1 %row0_ok, %nb_gt0\n\
         \x20 br i1 %enter_k, label %chk_gate, label %reduce\n\n\
         chk_gate:\n\
         \x20 br i1 %use_gate, label %g_entry, label %ng_entry\n\n"
    );
    let (ng_lbl, ng_res) = emit_unrolled_dot_subgraph(
        out,
        target,
        qtype,
        "ng",
        "ptr addrspace(1)",
        "%y_row_ptr",
        "%b_in_step",
        "%tid",
        "%nblocks",
        step_blocks,
        &[
            LoopRowCfg {
                w_ptr: "%vx_ptr",
                gate_ptr: None,
                x_row_blk: "%x_row_blk0",
            },
            LoopRowCfg {
                w_ptr: "%vx_ptr",
                gate_ptr: None,
                x_row_blk: "%x_row_blk1",
            },
        ],
        "reduce",
    );
    let (g_lbl, g_res) = emit_unrolled_dot_subgraph(
        out,
        target,
        qtype,
        "g",
        "ptr addrspace(1)",
        "%y_row_ptr",
        "%b_in_step",
        "%tid",
        "%nblocks",
        step_blocks,
        &[
            LoopRowCfg {
                w_ptr: "%vx_ptr",
                gate_ptr: Some("%gate_ptr"),
                x_row_blk: "%x_row_blk0",
            },
            LoopRowCfg {
                w_ptr: "%vx_ptr",
                gate_ptr: Some("%gate_ptr"),
                x_row_blk: "%x_row_blk1",
            },
        ],
        "reduce",
    );
    let ng_u0 = &ng_res[0].0;
    let ng_u1 = &ng_res[1].0;
    let g_u0 = &g_res[0].0;
    let g_u1 = &g_res[1].0;
    let g_gt0 = g_res[0].1.as_deref().expect("gate0 emitted");
    let g_gt1 = g_res[1].1.as_deref().expect("gate1 emitted");

    let _ = write!(
        out,
        "reduce:\n\
         \x20 %r_up0 = phi float [ 0.0, %ch_resolved ], [ {ng_u0}, %{ng_lbl} ], [ {g_u0}, %{g_lbl} ]\n\
         \x20 %r_up1 = phi float [ 0.0, %ch_resolved ], [ {ng_u1}, %{ng_lbl} ], [ {g_u1}, %{g_lbl} ]\n\
         \x20 %r_gt0 = phi float [ 0.0, %ch_resolved ], [ 0.0, %{ng_lbl} ], [ {g_gt0}, %{g_lbl} ]\n\
         \x20 %r_gt1 = phi float [ 0.0, %ch_resolved ], [ 0.0, %{ng_lbl} ], [ {g_gt1}, %{g_lbl} ]\n"
    );
    let r_up0_32 = emit_intra32_swizzle_reduce(out, "rup0", "%r_up0");
    let r_up1_32 = emit_intra32_swizzle_reduce(out, "rup1", "%r_up1");
    let r_gt0_32 = emit_intra32_swizzle_reduce(out, "rgt0", "%r_gt0");
    let r_gt1_32 = emit_intra32_swizzle_reduce(out, "rgt1", "%r_gt1");

    if is_wave64_hw {
        let _ = write!(
            out,
            "  %u0_b = bitcast float {r_up0_32} to i32\n\
             \x20 %u0_pi = call i32 @llvm.amdgcn.ds.bpermute(i32 128, i32 %u0_b)\n\
             \x20 %u0_p = bitcast i32 %u0_pi to float\n\
             \x20 %tot_up0 = fadd float {r_up0_32}, %u0_p\n\
             \x20 %u1_b = bitcast float {r_up1_32} to i32\n\
             \x20 %u1_pi = call i32 @llvm.amdgcn.ds.bpermute(i32 128, i32 %u1_b)\n\
             \x20 %u1_p = bitcast i32 %u1_pi to float\n\
             \x20 %tot_up1 = fadd float {r_up1_32}, %u1_p\n\
             \x20 %g0_b = bitcast float {r_gt0_32} to i32\n\
             \x20 %g0_pi = call i32 @llvm.amdgcn.ds.bpermute(i32 128, i32 %g0_b)\n\
             \x20 %g0_p = bitcast i32 %g0_pi to float\n\
             \x20 %tot_gt0 = fadd float {r_gt0_32}, %g0_p\n\
             \x20 %g1_b = bitcast float {r_gt1_32} to i32\n\
             \x20 %g1_pi = call i32 @llvm.amdgcn.ds.bpermute(i32 128, i32 %g1_b)\n\
             \x20 %g1_p = bitcast i32 %g1_pi to float\n\
             \x20 %tot_gt1 = fadd float {r_gt1_32}, %g1_p\n\
             \x20 %is_t0 = icmp eq i32 %tid, 0\n\
             \x20 %do_write0 = and i1 %is_t0, %row0_ok\n\
             \x20 br i1 %do_write0, label %write_row0, label %exit\n\n\
             write_row0:\n"
        );
    } else {
        let _ = write!(
            out,
            "  %is_t32 = icmp eq i32 %tid, 32\n\
             \x20 br i1 %is_t32, label %lds_wr, label %lds_sync\n\n\
             lds_wr:\n\
             \x20 %lu0_p = getelementptr inbounds float, ptr addrspace(3) @{kname}.lds_up0, i32 %wave_id\n\
             \x20 %lu1_p = getelementptr inbounds float, ptr addrspace(3) @{kname}.lds_up1, i32 %wave_id\n\
             \x20 %lg0_p = getelementptr inbounds float, ptr addrspace(3) @{kname}.lds_gt0, i32 %wave_id\n\
             \x20 %lg1_p = getelementptr inbounds float, ptr addrspace(3) @{kname}.lds_gt1, i32 %wave_id\n\
             \x20 store float {r_up0_32}, ptr addrspace(3) %lu0_p, align 4\n\
             \x20 store float {r_up1_32}, ptr addrspace(3) %lu1_p, align 4\n\
             \x20 store float {r_gt0_32}, ptr addrspace(3) %lg0_p, align 4\n\
             \x20 store float {r_gt1_32}, ptr addrspace(3) %lg1_p, align 4\n\
             \x20 br label %lds_sync\n\n\
             lds_sync:\n\
             \x20 fence syncscope(\"workgroup\") release\n\
             \x20 call void @llvm.amdgcn.s.barrier()\n\
             \x20 fence syncscope(\"workgroup\") acquire\n\
             \x20 %is_t0 = icmp eq i32 %tid, 0\n\
             \x20 %do_write0 = and i1 %is_t0, %row0_ok\n\
             \x20 br i1 %do_write0, label %write_row0, label %exit\n\n\
             write_row0:\n\
             \x20 %ru0_p = getelementptr inbounds float, ptr addrspace(3) @{kname}.lds_up0, i32 %wave_id\n\
             \x20 %ru1_p = getelementptr inbounds float, ptr addrspace(3) @{kname}.lds_up1, i32 %wave_id\n\
             \x20 %rg0_p = getelementptr inbounds float, ptr addrspace(3) @{kname}.lds_gt0, i32 %wave_id\n\
             \x20 %rg1_p = getelementptr inbounds float, ptr addrspace(3) @{kname}.lds_gt1, i32 %wave_id\n\
             \x20 %hi_u0 = load float, ptr addrspace(3) %ru0_p, align 4\n\
             \x20 %hi_u1 = load float, ptr addrspace(3) %ru1_p, align 4\n\
             \x20 %hi_g0 = load float, ptr addrspace(3) %rg0_p, align 4\n\
             \x20 %hi_g1 = load float, ptr addrspace(3) %rg1_p, align 4\n\
             \x20 %tot_up0 = fadd float {r_up0_32}, %hi_u0\n\
             \x20 %tot_up1 = fadd float {r_up1_32}, %hi_u1\n\
             \x20 %tot_gt0 = fadd float {r_gt0_32}, %hi_g0\n\
             \x20 %tot_gt1 = fadd float {r_gt1_32}, %hi_g1\n"
        );
    }
    let _ = write!(
        out,
        "  %ssd64 = zext i32 %stride_sample_dst to i64\n\
         \x20 %scd64 = zext i32 %stride_channel_dst to i64\n\
         \x20 %d_sp = mul i64 %sp_dst64, %ssd64\n\
         \x20 %d_ch = mul i64 %ch_dst64, %scd64\n\
         \x20 %d_sc = add i64 %d_sp, %d_ch\n\
         \x20 %dst_idx0 = add i64 %d_sc, %row0_64\n\
         \x20 %dst_idx1 = add i64 %d_sc, %row1_64\n\
         \x20 %ds_bit = and i32 %_reserved, {GGML_MMVQ_FLAG_DST_SCALE}\n\
         \x20 %has_dst_scale = icmp ne i32 %ds_bit, 0\n"
    );
    emit_single_row_epilogue_store(
        out,
        "ep0",
        "write_row0",
        "%tot_up0",
        "%tot_gt0",
        "%dst_idx0",
        "check_row1",
    );
    out.push_str(
        "check_row1:\n\
         \x20 br i1 %row1_ok, label %write_row1, label %exit\n\n\
         write_row1:\n",
    );
    emit_single_row_epilogue_store(
        out,
        "ep1",
        "write_row1",
        "%tot_up1",
        "%tot_gt1",
        "%dst_idx1",
        "exit",
    );
    out.push_str("exit:\n  ret void\n}\n\n");
}

/// Stages `F32 -> Q8_1` into `@amda_mmvq_dyn_lds` using all `128` threads (`4` subwarps × `32`
/// lanes) with `rcp.f32` (zero `fdiv`s) for `amda_ggml_mmvq_w256_f32_q8_0`.
fn emit_w256_lds_vy_quantize_stage(
    out: &mut String,
    lds_vy_sym: &str,
    y_src_ptr: &str,
    raw_tid: &str,
    nyblocks: &str,
    lds_loop_label: &str,
) {
    const INV_127_F64: &str = "0x3F80204080000000";
    let q_groups = MmvqWaveWidth::W256.threads() / 32;
    let _ = write!(
        out,
        "vy_q_init:\n\
         \x20 %vy_qgrp = lshr i32 {raw_tid}, 5\n\
         \x20 %vy_qlane = and i32 {raw_tid}, 31\n\
         \x20 br label %vy_q_loop\n\n\
         vy_q_loop:\n\
         \x20 %vy_qb = phi i32 [ 0, %vy_q_init ], [ %vy_qb_next, %vy_q_latch ]\n\
         \x20 %vy_ib = add i32 %vy_qb, %vy_qgrp\n\
         \x20 %vy_ib_ok = icmp ult i32 %vy_ib, {nyblocks}\n\
         \x20 br i1 %vy_ib_ok, label %vy_q_body, label %vy_q_latch\n\n\
         vy_q_body:\n\
         \x20 %vy_ib32 = shl i32 %vy_ib, 5\n\
         \x20 %vy_eidx = add i32 %vy_ib32, %vy_qlane\n\
         \x20 %vy_eidx64 = zext i32 %vy_eidx to i64\n\
         \x20 %vy_xp = getelementptr inbounds float, ptr addrspace(1) {y_src_ptr}, i64 %vy_eidx64\n\
         \x20 %vy_xi = load float, ptr addrspace(1) %vy_xp, align 4\n\
         \x20 %vy_ax0 = call float @llvm.fabs.f32(float %vy_xi)\n"
    );
    let mut mcur = "%vy_ax0".to_owned();
    for (step, mask) in [(16, 16415), (8, 8223), (4, 4127), (2, 2079), (1, 1055)] {
        let _ = write!(
            out,
            "  %vy_mi_{step} = bitcast float {mcur} to i32\n\
             \x20 %vy_msw_{step} = call i32 @llvm.amdgcn.ds.swizzle(i32 %vy_mi_{step}, i32 {mask})\n\
             \x20 %vy_mf_{step} = bitcast i32 %vy_msw_{step} to float\n\
             \x20 %vy_mx_{step} = call float @llvm.maxnum.f32(float {mcur}, float %vy_mf_{step})\n"
        );
        mcur = format!("%vy_mx_{step}");
    }
    let _ = write!(
        out,
        "  %vy_d = fmul float {mcur}, {INV_127_F64}\n\
         \x20 %vy_nz = fcmp one float {mcur}, 0.0\n\
         \x20 %vy_rcp = call float @llvm.amdgcn.rcp.f32(float {mcur})\n\
         \x20 %vy_invd_r = fmul float %vy_rcp, 127.0\n\
         \x20 %vy_invd = select i1 %vy_nz, float %vy_invd_r, float 0.0\n\
         \x20 %vy_scaled = fmul float %vy_xi, %vy_invd\n\
         \x20 %vy_rnd = call float @llvm.round.f32(float %vy_scaled)\n\
         \x20 %vy_qi0 = fptosi float %vy_rnd to i32\n"
    );
    let mut scur = "%vy_qi0".to_owned();
    for (step, mask) in [(16, 16415), (8, 8223), (4, 4127), (2, 2079), (1, 1055)] {
        let _ = write!(
            out,
            "  %vy_ssw_{step} = call i32 @llvm.amdgcn.ds.swizzle(i32 {scur}, i32 {mask})\n\
             \x20 %vy_ss_{step} = add i32 {scur}, %vy_ssw_{step}\n"
        );
        scur = format!("%vy_ss_{step}");
    }
    let _ = write!(
        out,
        "  %vy_qb8 = trunc i32 %vy_qi0 to i8\n\
         \x20 %vy_bbyte = mul i32 %vy_ib, 36\n\
         \x20 %vy_qoff0 = add i32 %vy_bbyte, 4\n\
         \x20 %vy_qoff = add i32 %vy_qoff0, %vy_qlane\n\
         \x20 %vy_qlds = getelementptr inbounds i8, ptr addrspace(3) {lds_vy_sym}, i32 %vy_qoff\n\
         \x20 store i8 %vy_qb8, ptr addrspace(3) %vy_qlds, align 1\n\
         \x20 %vy_isl0 = icmp eq i32 %vy_qlane, 0\n\
         \x20 br i1 %vy_isl0, label %vy_q_ds, label %vy_q_latch\n\n\
         vy_q_ds:\n\
         \x20 %vy_dh = fptrunc float %vy_d to half\n\
         \x20 %vy_sumf = sitofp i32 {scur} to float\n\
         \x20 %vy_dsf = fmul float %vy_d, %vy_sumf\n\
         \x20 %vy_sh = fptrunc float %vy_dsf to half\n\
         \x20 %vy_d16 = bitcast half %vy_dh to i16\n\
         \x20 %vy_s16 = bitcast half %vy_sh to i16\n\
         \x20 %vy_d32 = zext i16 %vy_d16 to i32\n\
         \x20 %vy_s32 = zext i16 %vy_s16 to i32\n\
         \x20 %vy_s32hi = shl i32 %vy_s32, 16\n\
         \x20 %vy_ds32 = or i32 %vy_d32, %vy_s32hi\n\
         \x20 %vy_widx = mul i32 %vy_ib, 9\n\
         \x20 %vy_dslds = getelementptr inbounds i32, ptr addrspace(3) {lds_vy_sym}, i32 %vy_widx\n\
         \x20 store i32 %vy_ds32, ptr addrspace(3) %vy_dslds, align 4\n\
         \x20 br label %vy_q_latch\n\n\
         vy_q_latch:\n\
         \x20 %vy_qb_next = add i32 %vy_qb, {q_groups}\n\
         \x20 %vy_q_more = icmp ult i32 %vy_qb_next, {nyblocks}\n\
         \x20 br i1 %vy_q_more, label %vy_q_loop, label %vy_stage_sync\n\n\
         vy_stage_sync:\n\
         \x20 fence syncscope(\"workgroup\") release\n\
         \x20 call void @llvm.amdgcn.s.barrier()\n\
         \x20 fence syncscope(\"workgroup\") acquire\n\
         \x20 br label %{lds_loop_label}\n\n"
    );
}

/// Emits a compact 2-row `addrspace(3)` loop sharing every `vy` LDS load across both rows per wave.
#[allow(clippy::too_many_arguments)]
fn emit_compact_lds_dot_subgraph_2row(
    out: &mut String,
    target: IsaTarget,
    qtype: GgmlMmQuantType,
    pfx: &str,
    lds_vy_sym: &str,
    b_in_step: &str,
    tid: &str,
    nblocks: &str,
    step_blocks: u32,
    w_ptr: &str,
    gate_ptr: Option<&str>,
    x_row_blk0: &str,
    x_row_blk1: &str,
    exit_target: &str,
) -> (String, String, String, Option<String>, Option<String>) {
    let has_gate = gate_ptr.is_some();
    let _ = write!(
        out,
        "{pfx}_entry:\n\
         \x20 br label %{pfx}_loop\n\n\
         {pfx}_loop:\n\
         \x20 %{pfx}_b = phi i32 [ 0, %{pfx}_entry ], [ %{pfx}_b_next, %{pfx}_latch ]\n\
         \x20 %{pfx}_acc0 = phi float [ 0.0, %{pfx}_entry ], [ %{pfx}_acc0_next, %{pfx}_latch ]\n\
         \x20 %{pfx}_acc1 = phi float [ 0.0, %{pfx}_entry ], [ %{pfx}_acc1_next, %{pfx}_latch ]\n"
    );
    if has_gate {
        let _ = write!(
            out,
            "  %{pfx}_gacc0 = phi float [ 0.0, %{pfx}_entry ], [ %{pfx}_gacc0_next, %{pfx}_latch ]\n\
             \x20 %{pfx}_gacc1 = phi float [ 0.0, %{pfx}_entry ], [ %{pfx}_gacc1_next, %{pfx}_latch ]\n"
        );
    }
    let _ = write!(
        out,
        "  %{pfx}_kbx = add i32 %{pfx}_b, {b_in_step}\n\
         \x20 %{pfx}_ok = icmp ult i32 %{pfx}_kbx, {nblocks}\n\
         \x20 br i1 %{pfx}_ok, label %{pfx}_body, label %{pfx}_latch\n\n\
         {pfx}_body:\n"
    );
    let gacc0_name = format!("%{pfx}_gacc0");
    let gacc1_name = format!("%{pfx}_gacc1");
    let acc0_name = format!("%{pfx}_acc0");
    let acc1_name = format!("%{pfx}_acc1");
    let specs = [
        RowDotSpec {
            tag_suffix: "r0",
            w_ptr,
            gate_ptr,
            x_row_blk: x_row_blk0,
            acc_in: &acc0_name,
            gate_acc_in: has_gate.then_some(gacc0_name.as_str()),
        },
        RowDotSpec {
            tag_suffix: "r1",
            w_ptr,
            gate_ptr,
            x_row_blk: x_row_blk1,
            acc_in: &acc1_name,
            gate_acc_in: has_gate.then_some(gacc1_name.as_str()),
        },
    ];
    let res = emit_quant_block_dot_multi(
        out,
        target,
        qtype,
        &format!("{pfx}_bd"),
        "ptr addrspace(3)",
        lds_vy_sym,
        &format!("%{pfx}_kbx"),
        tid,
        &specs,
    );
    let latch_lbl = format!("{pfx}_latch");
    let _ = write!(
        out,
        "  br label %{latch_lbl}\n\n\
         {latch_lbl}:\n\
         \x20 %{pfx}_acc0_next = phi float [ %{pfx}_acc0, %{pfx}_loop ], [ {}, %{pfx}_body ]\n\
         \x20 %{pfx}_acc1_next = phi float [ %{pfx}_acc1, %{pfx}_loop ], [ {}, %{pfx}_body ]\n",
        res[0].0, res[1].0
    );
    let (g0_out, g1_out) = match (&res[0].1, &res[1].1) {
        (Some(gv0), Some(gv1)) => {
            let gn0 = format!("%{pfx}_gacc0_next");
            let gn1 = format!("%{pfx}_gacc1_next");
            let _ = write!(
                out,
                "  {gn0} = phi float [ %{pfx}_gacc0, %{pfx}_loop ], [ {gv0}, %{pfx}_body ]\n\
                 \x20 {gn1} = phi float [ %{pfx}_gacc1, %{pfx}_loop ], [ {gv1}, %{pfx}_body ]\n"
            );
            (Some(gn0), Some(gn1))
        }
        _ => (None, None),
    };
    let _ = write!(
        out,
        "  %{pfx}_b_next = add i32 %{pfx}_b, {step_blocks}\n\
         \x20 %{pfx}_more = icmp ult i32 %{pfx}_b_next, {nblocks}\n\
         \x20 br i1 %{pfx}_more, label %{pfx}_loop, label %{exit_target}\n\n"
    );
    (
        latch_lbl,
        format!("%{pfx}_acc0_next"),
        format!("%{pfx}_acc1_next"),
        g0_out,
        g1_out,
    )
}

/// Optional `W256` (`128`-thread, `4` rows/WG) inline `F32 -> Q8_1` LDS `Q8_0` MMVQ kernel.
/// Always expects `F32` at `%vy_ptr` (`nchannels_y == 1`, `grid_z == 1`), staged via
/// `@amda_mmvq_dyn_lds` (`16 + nyblocks * 36` B; `592 B` at `K=512`, `2,320 B` at `K=2048`).
fn emit_mmvq_w256_f32_q8_0_kernel(out: &mut String, target: IsaTarget, attr_idx: u32) {
    let kname = GGML_MMVQ_W256_F32_Q8_0_KERNEL_NAME;
    let qtype = GgmlMmQuantType::Q8_0;
    let row_lanes = MmvqWaveWidth::W256.lane_width();
    let step_blocks = row_lanes / lanes_per_block(qtype);
    let b_shift = lanes_per_block_shift(qtype);
    let k_shift = qk_shift(qtype);
    let is_wave64_hw = target.native_wave_size() == 64;
    let lds_vy_sym = "@amda_mmvq_dyn_lds";

    if !is_wave64_hw {
        for nm in ["lds_up0", "lds_up1", "lds_gt0", "lds_gt1"] {
            let _ = writeln!(
                out,
                "@{kname}.{nm} = internal unnamed_addr addrspace(3) global [2 x float] poison, align 8"
            );
        }
        out.push('\n');
    }

    let (p_vx, p_dst, p_gate) = ("%in_vx_ptr", "%in_dst_ptr", "%in_gate_ptr");
    let _ = writeln!(
        out,
        "define amdgpu_kernel void @{kname}(\
         ptr addrspace(1) readonly {p_vx}, \
         ptr addrspace(1) readonly %vy_ptr, \
         ptr addrspace(1) writeonly {p_dst}, \
         ptr addrspace(1) readonly %x_bias_ptr, \
         ptr addrspace(1) readonly {p_gate}, \
         ptr addrspace(1) readonly %gate_bias_ptr, \
         i32 %ncols_x, i32 %nrows_dst, i32 %stride_row_x, i32 %stride_col_y, i32 %stride_col_dst, \
         i32 %channel_ratio_d, i32 %stride_channel_x, i32 %stride_channel_y, i32 %stride_channel_dst, \
         i32 %sample_ratio_d, i32 %stride_sample_x, i32 %stride_sample_y, i32 %stride_sample_dst, \
         i32 %glu_op, float %glu_limit, i32 %_reserved, \
         ptr addrspace(1) readonly %ids_ptr, \
         ptr addrspace(1) readonly %shared_up_ptr, \
         ptr addrspace(1) readonly %shared_gate_ptr, \
         ptr addrspace(1) writeonly %shared_dst_ptr, \
         i32 %nchannels_y, i32 %shared_stride_col_dst, i32 %n_routed_experts, float %dst_scale) #{attr_idx} {{"
    );
    let _ = write!(
        out,
        "entry:\n\
         \x20 %raw_tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %wg_x = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %wave_id = lshr i32 %raw_tid, 6\n\
         \x20 %tid = and i32 %raw_tid, 63\n\
         \x20 %wg4 = shl i32 %wg_x, 2\n\
         \x20 %w2 = shl i32 %wave_id, 1\n\
         \x20 %row0 = add i32 %wg4, %w2\n\
         \x20 %row1 = add i32 %row0, 1\n\
         \x20 %wg_y = call i32 @llvm.amdgcn.workgroup.id.y()\n\
         \x20 %sp_dst = call i32 @llvm.amdgcn.workgroup.id.z()\n\
         \x20 %has_shared = icmp ne ptr addrspace(1) %shared_up_ptr, null\n\
         \x20 %is_last_y = icmp eq i32 %wg_y, %n_routed_experts\n\
         \x20 %is_shared = and i1 %has_shared, %is_last_y\n\
         \x20 %vx_ptr = select i1 %is_shared, ptr addrspace(1) %shared_up_ptr, ptr addrspace(1) %in_vx_ptr\n\
         \x20 %gate_ptr = select i1 %is_shared, ptr addrspace(1) %shared_gate_ptr, ptr addrspace(1) %in_gate_ptr\n\
         \x20 %dst_ptr = select i1 %is_shared, ptr addrspace(1) %shared_dst_ptr, ptr addrspace(1) %in_dst_ptr\n\
         \x20 %ch_dst = select i1 %is_shared, i32 0, i32 %wg_y\n\
         \x20 %sh_sc_pos = icmp ugt i32 %shared_stride_col_dst, 0\n\
         \x20 %use_sh_rows = and i1 %is_shared, %sh_sc_pos\n\
         \x20 %eff_nrows_dst = select i1 %use_sh_rows, i32 %shared_stride_col_dst, i32 %nrows_dst\n\
         \x20 %row0_ok = icmp ult i32 %row0, %eff_nrows_dst\n\
         \x20 %row1_ok = icmp ult i32 %row1, %eff_nrows_dst\n\
         \x20 %row1_safe = select i1 %row1_ok, i32 %row1, i32 %row0\n\
         \x20 %has_ids_ptr = icmp ne ptr addrspace(1) %ids_ptr, null\n\
         \x20 %not_shared = xor i1 %is_shared, true\n\
         \x20 %use_ids = and i1 %has_ids_ptr, %not_shared\n\
         \x20 %nblocks = lshr i32 %ncols_x, {k_shift}\n\
         \x20 %nb_gt0 = icmp ugt i32 %nblocks, 0\n\
         \x20 br i1 %nb_gt0, label %vy_q_init, label %exit\n\n"
    );
    emit_w256_lds_vy_quantize_stage(
        out,
        lds_vy_sym,
        "%vy_ptr",
        "%raw_tid",
        "%nblocks",
        "after_vy_q",
    );
    let _ = write!(
        out,
        "after_vy_q:\n\
         \x20 br i1 %use_ids, label %moe_load_id, label %no_ids\n\n\
         moe_load_id:\n\
         \x20 %ch_dst_i64 = zext i32 %ch_dst to i64\n\
         \x20 %id_p = getelementptr inbounds i32, ptr addrspace(1) %ids_ptr, i64 %ch_dst_i64\n\
         \x20 %exp_id = load i32, ptr addrspace(1) %id_p, align 4\n\
         \x20 %id_neg = icmp slt i32 %exp_id, 0\n\
         \x20 br i1 %id_neg, label %moe_zero_exit, label %ch_resolved\n\n\
         moe_zero_exit:\n\
         \x20 %is_t0_z = icmp eq i32 %tid, 0\n\
         \x20 %do_z0 = and i1 %is_t0_z, %row0_ok\n\
         \x20 br i1 %do_z0, label %moe_store_zero0, label %exit\n\n\
         moe_store_zero0:\n\
         \x20 %sp_z64 = zext i32 %sp_dst to i64\n\
         \x20 %ch_z64 = zext i32 %ch_dst to i64\n\
         \x20 %row0_z64 = zext i32 %row0 to i64\n\
         \x20 %ssd_z64 = zext i32 %stride_sample_dst to i64\n\
         \x20 %scd_z64 = zext i32 %stride_channel_dst to i64\n\
         \x20 %z_sp = mul i64 %sp_z64, %ssd_z64\n\
         \x20 %z_ch = mul i64 %ch_z64, %scd_z64\n\
         \x20 %z_sc = add i64 %z_sp, %z_ch\n\
         \x20 %z_idx0 = add i64 %z_sc, %row0_z64\n\
         \x20 %z_p0 = getelementptr inbounds float, ptr addrspace(1) %dst_ptr, i64 %z_idx0\n\
         \x20 store float 0.0, ptr addrspace(1) %z_p0, align 4\n\
         \x20 br i1 %row1_ok, label %moe_store_zero1, label %exit\n\n\
         moe_store_zero1:\n\
         \x20 %row1_z64 = zext i32 %row1 to i64\n\
         \x20 %z_idx1 = add i64 %z_sc, %row1_z64\n\
         \x20 %z_p1 = getelementptr inbounds float, ptr addrspace(1) %dst_ptr, i64 %z_idx1\n\
         \x20 store float 0.0, ptr addrspace(1) %z_p1, align 4\n\
         \x20 br label %exit\n\n\
         no_ids:\n\
         \x20 %cr_pos = icmp ugt i32 %channel_ratio_d, 0\n\
         \x20 %cr_safe = select i1 %cr_pos, i32 %channel_ratio_d, i32 1\n\
         \x20 %std_ch_x = udiv i32 %ch_dst, %cr_safe\n\
         \x20 %non_id_ch_x = select i1 %is_shared, i32 0, i32 %std_ch_x\n\
         \x20 br label %ch_resolved\n\n\
         ch_resolved:\n\
         \x20 %ch_x = phi i32 [ %exp_id, %moe_load_id ], [ %non_id_ch_x, %no_ids ]\n\
         \x20 %sr_pos = icmp ugt i32 %sample_ratio_d, 0\n\
         \x20 %sr_safe = select i1 %sr_pos, i32 %sample_ratio_d, i32 1\n\
         \x20 %sp_x = udiv i32 %sp_dst, %sr_safe\n\
         \x20 %sp_dst64 = zext i32 %sp_dst to i64\n\
         \x20 %ch_dst64 = zext i32 %ch_dst to i64\n\
         \x20 %sp_x64 = zext i32 %sp_x to i64\n\
         \x20 %ch_x64 = zext i32 %ch_x to i64\n\
         \x20 %row0_64 = zext i32 %row0 to i64\n\
         \x20 %row1_64 = zext i32 %row1 to i64\n\
         \x20 %row1s_64 = zext i32 %row1_safe to i64\n\
         \x20 %ssx64 = zext i32 %stride_sample_x to i64\n\
         \x20 %scx64 = zext i32 %stride_channel_x to i64\n\
         \x20 %srx64 = zext i32 %stride_row_x to i64\n\
         \x20 %x_sp_off = mul i64 %sp_x64, %ssx64\n\
         \x20 %x_ch_off = mul i64 %ch_x64, %scx64\n\
         \x20 %x_sc_sum = add i64 %x_sp_off, %x_ch_off\n\
         \x20 %x_r0_off = mul i64 %row0_64, %srx64\n\
         \x20 %x_r1_off = mul i64 %row1s_64, %srx64\n\
         \x20 %x_row_blk0 = add i64 %x_sc_sum, %x_r0_off\n\
         \x20 %x_row_blk1 = add i64 %x_sc_sum, %x_r1_off\n\
         \x20 %b_in_step = lshr i32 %tid, {b_shift}\n\
         \x20 %use_gate = icmp ne ptr addrspace(1) %gate_ptr, null\n\
         \x20 br i1 %row0_ok, label %chk_gate, label %reduce\n\n\
         chk_gate:\n\
         \x20 br i1 %use_gate, label %ldsg_entry, label %ldsng_entry\n\n"
    );
    let (ldsng_lbl, ldsng_u0, ldsng_u1, _, _) = emit_compact_lds_dot_subgraph_2row(
        out,
        target,
        qtype,
        "ldsng",
        lds_vy_sym,
        "%b_in_step",
        "%tid",
        "%nblocks",
        step_blocks,
        "%vx_ptr",
        None,
        "%x_row_blk0",
        "%x_row_blk1",
        "reduce",
    );
    let (ldsg_lbl, ldsg_u0, ldsg_u1, ldsg_gt0, ldsg_gt1) = emit_compact_lds_dot_subgraph_2row(
        out,
        target,
        qtype,
        "ldsg",
        lds_vy_sym,
        "%b_in_step",
        "%tid",
        "%nblocks",
        step_blocks,
        "%vx_ptr",
        Some("%gate_ptr"),
        "%x_row_blk0",
        "%x_row_blk1",
        "reduce",
    );
    let ldsg_gt0 = ldsg_gt0.expect("lds gate0 emitted");
    let ldsg_gt1 = ldsg_gt1.expect("lds gate1 emitted");
    let _ = write!(
        out,
        "reduce:\n\
         \x20 %r_up0 = phi float [ 0.0, %ch_resolved ], [ {ldsng_u0}, %{ldsng_lbl} ], [ {ldsg_u0}, %{ldsg_lbl} ]\n\
         \x20 %r_up1 = phi float [ 0.0, %ch_resolved ], [ {ldsng_u1}, %{ldsng_lbl} ], [ {ldsg_u1}, %{ldsg_lbl} ]\n\
         \x20 %r_gt0 = phi float [ 0.0, %ch_resolved ], [ 0.0, %{ldsng_lbl} ], [ {ldsg_gt0}, %{ldsg_lbl} ]\n\
         \x20 %r_gt1 = phi float [ 0.0, %ch_resolved ], [ 0.0, %{ldsng_lbl} ], [ {ldsg_gt1}, %{ldsg_lbl} ]\n"
    );
    let r_up0_32 = emit_intra32_swizzle_reduce(out, "rup0", "%r_up0");
    let r_up1_32 = emit_intra32_swizzle_reduce(out, "rup1", "%r_up1");
    let r_gt0_32 = emit_intra32_swizzle_reduce(out, "rgt0", "%r_gt0");
    let r_gt1_32 = emit_intra32_swizzle_reduce(out, "rgt1", "%r_gt1");
    if is_wave64_hw {
        let _ = write!(
            out,
            "  %u0_b = bitcast float {r_up0_32} to i32\n\
             \x20 %u0_pi = call i32 @llvm.amdgcn.ds.bpermute(i32 128, i32 %u0_b)\n\
             \x20 %u0_p = bitcast i32 %u0_pi to float\n\
             \x20 %tot_up0 = fadd float {r_up0_32}, %u0_p\n\
             \x20 %u1_b = bitcast float {r_up1_32} to i32\n\
             \x20 %u1_pi = call i32 @llvm.amdgcn.ds.bpermute(i32 128, i32 %u1_b)\n\
             \x20 %u1_p = bitcast i32 %u1_pi to float\n\
             \x20 %tot_up1 = fadd float {r_up1_32}, %u1_p\n\
             \x20 %g0_b = bitcast float {r_gt0_32} to i32\n\
             \x20 %g0_pi = call i32 @llvm.amdgcn.ds.bpermute(i32 128, i32 %g0_b)\n\
             \x20 %g0_p = bitcast i32 %g0_pi to float\n\
             \x20 %tot_gt0 = fadd float {r_gt0_32}, %g0_p\n\
             \x20 %g1_b = bitcast float {r_gt1_32} to i32\n\
             \x20 %g1_pi = call i32 @llvm.amdgcn.ds.bpermute(i32 128, i32 %g1_b)\n\
             \x20 %g1_p = bitcast i32 %g1_pi to float\n\
             \x20 %tot_gt1 = fadd float {r_gt1_32}, %g1_p\n\
             \x20 %is_t0 = icmp eq i32 %tid, 0\n\
             \x20 %do_write0 = and i1 %is_t0, %row0_ok\n\
             \x20 br i1 %do_write0, label %write_row0, label %exit\n\n\
             write_row0:\n"
        );
    } else {
        let _ = write!(
            out,
            "  %is_t32 = icmp eq i32 %tid, 32\n\
             \x20 br i1 %is_t32, label %lds_wr, label %lds_sync\n\n\
             lds_wr:\n\
             \x20 %lu0_p = getelementptr inbounds float, ptr addrspace(3) @{kname}.lds_up0, i32 %wave_id\n\
             \x20 %lu1_p = getelementptr inbounds float, ptr addrspace(3) @{kname}.lds_up1, i32 %wave_id\n\
             \x20 %lg0_p = getelementptr inbounds float, ptr addrspace(3) @{kname}.lds_gt0, i32 %wave_id\n\
             \x20 %lg1_p = getelementptr inbounds float, ptr addrspace(3) @{kname}.lds_gt1, i32 %wave_id\n\
             \x20 store float {r_up0_32}, ptr addrspace(3) %lu0_p, align 4\n\
             \x20 store float {r_up1_32}, ptr addrspace(3) %lu1_p, align 4\n\
             \x20 store float {r_gt0_32}, ptr addrspace(3) %lg0_p, align 4\n\
             \x20 store float {r_gt1_32}, ptr addrspace(3) %lg1_p, align 4\n\
             \x20 br label %lds_sync\n\n\
             lds_sync:\n\
             \x20 fence syncscope(\"workgroup\") release\n\
             \x20 call void @llvm.amdgcn.s.barrier()\n\
             \x20 fence syncscope(\"workgroup\") acquire\n\
             \x20 %is_t0 = icmp eq i32 %tid, 0\n\
             \x20 %do_write0 = and i1 %is_t0, %row0_ok\n\
             \x20 br i1 %do_write0, label %write_row0, label %exit\n\n\
             write_row0:\n\
             \x20 %ru0_p = getelementptr inbounds float, ptr addrspace(3) @{kname}.lds_up0, i32 %wave_id\n\
             \x20 %ru1_p = getelementptr inbounds float, ptr addrspace(3) @{kname}.lds_up1, i32 %wave_id\n\
             \x20 %rg0_p = getelementptr inbounds float, ptr addrspace(3) @{kname}.lds_gt0, i32 %wave_id\n\
             \x20 %rg1_p = getelementptr inbounds float, ptr addrspace(3) @{kname}.lds_gt1, i32 %wave_id\n\
             \x20 %hi_u0 = load float, ptr addrspace(3) %ru0_p, align 4\n\
             \x20 %hi_u1 = load float, ptr addrspace(3) %ru1_p, align 4\n\
             \x20 %hi_g0 = load float, ptr addrspace(3) %rg0_p, align 4\n\
             \x20 %hi_g1 = load float, ptr addrspace(3) %rg1_p, align 4\n\
             \x20 %tot_up0 = fadd float {r_up0_32}, %hi_u0\n\
             \x20 %tot_up1 = fadd float {r_up1_32}, %hi_u1\n\
             \x20 %tot_gt0 = fadd float {r_gt0_32}, %hi_g0\n\
             \x20 %tot_gt1 = fadd float {r_gt1_32}, %hi_g1\n"
        );
    }
    let _ = write!(
        out,
        "  %ssd64 = zext i32 %stride_sample_dst to i64\n\
         \x20 %scd64 = zext i32 %stride_channel_dst to i64\n\
         \x20 %d_sp = mul i64 %sp_dst64, %ssd64\n\
         \x20 %d_ch = mul i64 %ch_dst64, %scd64\n\
         \x20 %d_sc = add i64 %d_sp, %d_ch\n\
         \x20 %dst_idx0 = add i64 %d_sc, %row0_64\n\
         \x20 %dst_idx1 = add i64 %d_sc, %row1_64\n\
         \x20 %ds_bit = and i32 %_reserved, {GGML_MMVQ_FLAG_DST_SCALE}\n\
         \x20 %has_dst_scale = icmp ne i32 %ds_bit, 0\n"
    );
    emit_single_row_epilogue_store(
        out,
        "ep0",
        "write_row0",
        "%tot_up0",
        "%tot_gt0",
        "%dst_idx0",
        "check_row1",
    );
    out.push_str(
        "check_row1:\n\
         \x20 br i1 %row1_ok, label %write_row1, label %exit\n\n\
         write_row1:\n",
    );
    emit_single_row_epilogue_store(
        out,
        "ep1",
        "write_row1",
        "%tot_up1",
        "%tot_gt1",
        "%dst_idx1",
        "exit",
    );
    out.push_str("exit:\n  ret void\n}\n\n");
}

fn emit_qkv_row_select(out: &mut String, pfx: &str, grow: &str) {
    let _ = write!(
        out,
        "  %{pfx}_in0 = icmp ult i32 {grow}, %rows0\n\
         \x20 %{pfx}_in1 = icmp ult i32 {grow}, %r01\n\
         \x20 %{pfx}_rm0 = sub i32 {grow}, %rows0\n\
         \x20 %{pfx}_rm01 = sub i32 {grow}, %r01\n\
         \x20 %{pfx}_r12 = select i1 %{pfx}_in1, i32 %{pfx}_rm0, i32 %{pfx}_rm01\n\
         \x20 %{pfx}_lrow = select i1 %{pfx}_in0, i32 {grow}, i32 %{pfx}_r12\n\
         \x20 %{pfx}_sr12 = select i1 %{pfx}_in1, i32 %srow1, i32 %srow2\n\
         \x20 %{pfx}_srow = select i1 %{pfx}_in0, i32 %srow0, i32 %{pfx}_sr12\n\
         \x20 %{pfx}_vx12 = select i1 %{pfx}_in1, ptr addrspace(1) %vx1_ptr, ptr addrspace(1) %vx2_ptr\n\
         \x20 %{pfx}_vx = select i1 %{pfx}_in0, ptr addrspace(1) %vx0_ptr, ptr addrspace(1) %{pfx}_vx12\n\
         \x20 %{pfx}_dst12 = select i1 %{pfx}_in1, ptr addrspace(1) %dst1_ptr, ptr addrspace(1) %dst2_ptr\n\
         \x20 %{pfx}_dst = select i1 %{pfx}_in0, ptr addrspace(1) %dst0_ptr, ptr addrspace(1) %{pfx}_dst12\n\
         \x20 %{pfx}_bs12 = select i1 %{pfx}_in1, ptr addrspace(1) %bias1_ptr, ptr addrspace(1) %bias2_ptr\n\
         \x20 %{pfx}_bs = select i1 %{pfx}_in0, ptr addrspace(1) %bias0_ptr, ptr addrspace(1) %{pfx}_bs12\n\
         \x20 %{pfx}_lrow64 = zext i32 %{pfx}_lrow to i64\n\
         \x20 %{pfx}_srow64 = zext i32 %{pfx}_srow to i64\n\
         \x20 %{pfx}_xblk = mul i64 %{pfx}_lrow64, %{pfx}_srow64\n"
    );
}

fn emit_mmvq_qkv3_kernel(
    out: &mut String,
    target: IsaTarget,
    width: MmvqWaveWidth,
    qtype: GgmlMmQuantType,
    attr_idx: u32,
) {
    let kname = ggml_mmvq_qkv3_kernel_name(width, qtype);
    let row_lanes = width.lane_width();
    let step_blocks = row_lanes / lanes_per_block(qtype);
    let b_shift = lanes_per_block_shift(qtype);
    let k_shift = qk_shift(qtype);
    let is_wave64_hw = target.native_wave_size() == 64;
    let lds_vy_words = width.padded_lds_vy_words();
    let lds_vy_sym = if width == MmvqWaveWidth::W64 {
        "@amda_mmvq_dyn_lds".to_owned()
    } else {
        format!("@{kname}.lds_vy")
    };

    if lds_vy_words > 0 {
        let _ = writeln!(
            out,
            "{lds_vy_sym} = internal unnamed_addr addrspace(3) global [{lds_vy_words} x i32] poison, align 16"
        );
    }
    if !is_wave64_hw {
        if width == MmvqWaveWidth::W256 {
            let _ = writeln!(
                out,
                "@{kname}.lds0 = internal unnamed_addr addrspace(3) global [2 x float] poison, align 8"
            );
            let _ = writeln!(
                out,
                "@{kname}.lds1 = internal unnamed_addr addrspace(3) global [2 x float] poison, align 8\n"
            );
        } else {
            let _ = writeln!(
                out,
                "@{kname}.lds = internal unnamed_addr addrspace(3) global [1 x float] poison, align 4\n"
            );
        }
    } else {
        out.push('\n');
    }

    let _ = writeln!(
        out,
        "define amdgpu_kernel void @{kname}(\
         ptr addrspace(1) noalias readonly %vy_ptr, \
         ptr addrspace(1) readonly %vx0_ptr, ptr addrspace(1) noalias writeonly %dst0_ptr, ptr addrspace(1) readonly %bias0_ptr, \
         ptr addrspace(1) readonly %vx1_ptr, ptr addrspace(1) noalias writeonly %dst1_ptr, ptr addrspace(1) readonly %bias1_ptr, \
         ptr addrspace(1) readonly %vx2_ptr, ptr addrspace(1) noalias writeonly %dst2_ptr, ptr addrspace(1) readonly %bias2_ptr, \
         i32 %ncols_x, i32 %rows0, i32 %rows1, i32 %rows2, \
         i32 %srow0, i32 %srow1, i32 %srow2, i32 %_reserved) #{attr_idx} {{"
    );

    if width == MmvqWaveWidth::W64 {
        let _ = write!(
            out,
            "entry:\n\
             \x20 %raw_tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
             \x20 %wg_x = call i32 @llvm.amdgcn.workgroup.id.x()\n\
             \x20 %tid = add i32 %raw_tid, 0\n\
             \x20 %grow = add i32 %wg_x, 0\n\
             \x20 %r01 = add i32 %rows0, %rows1\n\
             \x20 %r012 = add i32 %r01, %rows2\n\
             \x20 %row_ok = icmp ult i32 %grow, %r012\n"
        );
        emit_qkv_row_select(out, "s0", "%grow");
        let _ = write!(
            out,
            "  %nblocks = lshr i32 %ncols_x, {k_shift}\n\
             \x20 %nyblocks = lshr i32 %ncols_x, 5\n\
             \x20 %b_in_step = lshr i32 %tid, {b_shift}\n\
             \x20 %nb_gt0 = icmp ugt i32 %nblocks, 0\n\
             \x20 %f32_bit = and i32 %_reserved, 1\n\
             \x20 %is_f32_src = icmp ne i32 %f32_bit, 0\n\
             \x20 %do_vy_q = and i1 %nb_gt0, %is_f32_src\n\
             \x20 br i1 %do_vy_q, label %vy_q_init, label %after_vy\n\n"
        );
        emit_w64_lds_vy_quantize_stage(
            out,
            &lds_vy_sym,
            "%vy_ptr",
            "%raw_tid",
            "%nyblocks",
            "lds_dispatch",
        );
        let _ = write!(
            out,
            "lds_dispatch:\n\
             \x20 %enter_lds = and i1 %row_ok, %nb_gt0\n\
             \x20 br i1 %enter_lds, label %ldsqkv_entry, label %reduce\n\n"
        );
        let (ldsqkv_lbl, ldsqkv_up, _) = emit_compact_lds_dot_subgraph(
            out,
            target,
            qtype,
            "ldsqkv",
            &lds_vy_sym,
            "%b_in_step",
            "%tid",
            "%nblocks",
            step_blocks,
            "%s0_vx",
            None,
            "%s0_xblk",
            "reduce",
        );
        let _ = write!(
            out,
            "after_vy:\n\
             \x20 %enter_gbl = and i1 %row_ok, %nb_gt0\n\
             \x20 br i1 %enter_gbl, label %gblqkv_entry, label %reduce\n\n"
        );
        let (gblqkv_lbl, gblqkv_res) = emit_unrolled_dot_subgraph(
            out,
            target,
            qtype,
            "gblqkv",
            "ptr addrspace(1)",
            "%vy_ptr",
            "%b_in_step",
            "%tid",
            "%nblocks",
            step_blocks,
            &[LoopRowCfg {
                w_ptr: "%s0_vx",
                gate_ptr: None,
                x_row_blk: "%s0_xblk",
            }],
            "reduce",
        );
        let gblqkv_up = &gblqkv_res[0].0;
        let _ = write!(
            out,
            "reduce:\n\
             \x20 %r_0 = phi float [ 0.0, %lds_dispatch ], [ 0.0, %after_vy ], [ {ldsqkv_up}, %{ldsqkv_lbl} ], [ {gblqkv_up}, %{gblqkv_lbl} ]\n"
        );
        let r_32 = emit_intra32_swizzle_reduce(out, "rqkv", "%r_0");
        if is_wave64_hw {
            let _ = write!(
                out,
                "  %b32 = bitcast float {r_32} to i32\n\
                 \x20 %p32_i = call i32 @llvm.amdgcn.ds.bpermute(i32 128, i32 %b32)\n\
                 \x20 %p32 = bitcast i32 %p32_i to float\n\
                 \x20 %tot = fadd float {r_32}, %p32\n\
                 \x20 %is_t0 = icmp eq i32 %tid, 0\n\
                 \x20 %do_write = and i1 %is_t0, %row_ok\n\
                 \x20 br i1 %do_write, label %write_out, label %exit\n\n\
                 write_out:\n"
            );
        } else {
            let _ = write!(
                out,
                "  %is_t32 = icmp eq i32 %tid, 32\n\
                 \x20 br i1 %is_t32, label %lds_wr, label %lds_sync\n\n\
                 lds_wr:\n\
                 \x20 store float {r_32}, ptr addrspace(3) @{kname}.lds, align 4\n\
                 \x20 br label %lds_sync\n\n\
                 lds_sync:\n\
                 \x20 fence syncscope(\"workgroup\") release\n\
                 \x20 call void @llvm.amdgcn.s.barrier()\n\
                 \x20 fence syncscope(\"workgroup\") acquire\n\
                 \x20 %is_t0 = icmp eq i32 %tid, 0\n\
                 \x20 %do_write = and i1 %is_t0, %row_ok\n\
                 \x20 br i1 %do_write, label %write_out, label %exit\n\n\
                 write_out:\n\
                 \x20 %hi = load float, ptr addrspace(3) @{kname}.lds, align 4\n\
                 \x20 %tot = fadd float {r_32}, %hi\n"
            );
        }
        let _ = write!(
            out,
            "  %has_bs = icmp ne ptr addrspace(1) %s0_bs, null\n\
             \x20 br i1 %has_bs, label %load_bs, label %store_res\n\n\
             load_bs:\n\
             \x20 %bs_p = getelementptr inbounds float, ptr addrspace(1) %s0_bs, i64 %s0_lrow64\n\
             \x20 %bs_v = load float, ptr addrspace(1) %bs_p, align 4\n\
             \x20 %tot_wb = fadd float %tot, %bs_v\n\
             \x20 br label %store_res\n\n\
             store_res:\n\
             \x20 %final_v = phi float [ %tot, %write_out ], [ %tot_wb, %load_bs ]\n\
             \x20 %out_p = getelementptr inbounds float, ptr addrspace(1) %s0_dst, i64 %s0_lrow64\n\
             \x20 store float %final_v, ptr addrspace(1) %out_p, align 4\n\
             \x20 br label %exit\n\n\
             exit:\n\
             \x20 ret void\n\
             }}\n\n"
        );
        return;
    }

    // W256: 2 independent Wave64s × 2 rows/Wave64 = 4 rows/WG, 0 LDS & 0 barriers on Wave64.
    let _ = write!(
        out,
        "entry:\n\
         \x20 %raw_tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %wg_x = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %wave_id = lshr i32 %raw_tid, 6\n\
         \x20 %tid = and i32 %raw_tid, 63\n\
         \x20 %wg4 = shl i32 %wg_x, 2\n\
         \x20 %w2 = shl i32 %wave_id, 1\n\
         \x20 %grow0 = add i32 %wg4, %w2\n\
         \x20 %grow1 = add i32 %grow0, 1\n\
         \x20 %r01 = add i32 %rows0, %rows1\n\
         \x20 %r012 = add i32 %r01, %rows2\n\
         \x20 %row0_ok = icmp ult i32 %grow0, %r012\n\
         \x20 %row1_ok = icmp ult i32 %grow1, %r012\n\
         \x20 %grow1_safe = select i1 %row1_ok, i32 %grow1, i32 %grow0\n"
    );
    emit_qkv_row_select(out, "s0", "%grow0");
    emit_qkv_row_select(out, "s1", "%grow1_safe");
    let _ = write!(
        out,
        "  %nblocks = lshr i32 %ncols_x, {k_shift}\n\
         \x20 %b_in_step = lshr i32 %tid, {b_shift}\n\
         \x20 %nb_gt0 = icmp ugt i32 %nblocks, 0\n\
         \x20 %enter_k = and i1 %row0_ok, %nb_gt0\n\
         \x20 br i1 %enter_k, label %qkv2_entry, label %reduce\n\n"
    );
    let (qkv2_lbl, qkv2_res) = emit_unrolled_dot_subgraph(
        out,
        target,
        qtype,
        "qkv2",
        "ptr addrspace(1)",
        "%vy_ptr",
        "%b_in_step",
        "%tid",
        "%nblocks",
        step_blocks,
        &[
            LoopRowCfg {
                w_ptr: "%s0_vx",
                gate_ptr: None,
                x_row_blk: "%s0_xblk",
            },
            LoopRowCfg {
                w_ptr: "%s1_vx",
                gate_ptr: None,
                x_row_blk: "%s1_xblk",
            },
        ],
        "reduce",
    );
    let q0_v = &qkv2_res[0].0;
    let q1_v = &qkv2_res[1].0;
    let _ = write!(
        out,
        "reduce:\n\
         \x20 %r_0 = phi float [ 0.0, %entry ], [ {q0_v}, %{qkv2_lbl} ]\n\
         \x20 %r_1 = phi float [ 0.0, %entry ], [ {q1_v}, %{qkv2_lbl} ]\n"
    );
    let r0_32 = emit_intra32_swizzle_reduce(out, "rq0", "%r_0");
    let r1_32 = emit_intra32_swizzle_reduce(out, "rq1", "%r_1");
    if is_wave64_hw {
        let _ = write!(
            out,
            "  %b0 = bitcast float {r0_32} to i32\n\
             \x20 %p0_i = call i32 @llvm.amdgcn.ds.bpermute(i32 128, i32 %b0)\n\
             \x20 %p0 = bitcast i32 %p0_i to float\n\
             \x20 %tot0 = fadd float {r0_32}, %p0\n\
             \x20 %b1 = bitcast float {r1_32} to i32\n\
             \x20 %p1_i = call i32 @llvm.amdgcn.ds.bpermute(i32 128, i32 %b1)\n\
             \x20 %p1 = bitcast i32 %p1_i to float\n\
             \x20 %tot1 = fadd float {r1_32}, %p1\n\
             \x20 %is_t0 = icmp eq i32 %tid, 0\n\
             \x20 %do_write0 = and i1 %is_t0, %row0_ok\n\
             \x20 br i1 %do_write0, label %write_row0, label %exit\n\n\
             write_row0:\n"
        );
    } else {
        let _ = write!(
            out,
            "  %is_t32 = icmp eq i32 %tid, 32\n\
             \x20 br i1 %is_t32, label %lds_wr, label %lds_sync\n\n\
             lds_wr:\n\
             \x20 %lw0 = getelementptr inbounds float, ptr addrspace(3) @{kname}.lds0, i32 %wave_id\n\
             \x20 %lw1 = getelementptr inbounds float, ptr addrspace(3) @{kname}.lds1, i32 %wave_id\n\
             \x20 store float {r0_32}, ptr addrspace(3) %lw0, align 4\n\
             \x20 store float {r1_32}, ptr addrspace(3) %lw1, align 4\n\
             \x20 br label %lds_sync\n\n\
             lds_sync:\n\
             \x20 fence syncscope(\"workgroup\") release\n\
             \x20 call void @llvm.amdgcn.s.barrier()\n\
             \x20 fence syncscope(\"workgroup\") acquire\n\
             \x20 %is_t0 = icmp eq i32 %tid, 0\n\
             \x20 %do_write0 = and i1 %is_t0, %row0_ok\n\
             \x20 br i1 %do_write0, label %write_row0, label %exit\n\n\
             write_row0:\n\
             \x20 %lr0 = getelementptr inbounds float, ptr addrspace(3) @{kname}.lds0, i32 %wave_id\n\
             \x20 %lr1 = getelementptr inbounds float, ptr addrspace(3) @{kname}.lds1, i32 %wave_id\n\
             \x20 %hi0 = load float, ptr addrspace(3) %lr0, align 4\n\
             \x20 %hi1 = load float, ptr addrspace(3) %lr1, align 4\n\
             \x20 %tot0 = fadd float {r0_32}, %hi0\n\
             \x20 %tot1 = fadd float {r1_32}, %hi1\n"
        );
    }
    out.push_str(
        "  %has_bs0 = icmp ne ptr addrspace(1) %s0_bs, null\n\
         \x20 br i1 %has_bs0, label %load_bs0, label %store_res0\n\n\
         load_bs0:\n\
         \x20 %bs0_p = getelementptr inbounds float, ptr addrspace(1) %s0_bs, i64 %s0_lrow64\n\
         \x20 %bs0_v = load float, ptr addrspace(1) %bs0_p, align 4\n\
         \x20 %tot0_wb = fadd float %tot0, %bs0_v\n\
         \x20 br label %store_res0\n\n\
         store_res0:\n\
         \x20 %fin0 = phi float [ %tot0, %write_row0 ], [ %tot0_wb, %load_bs0 ]\n\
         \x20 %out0_p = getelementptr inbounds float, ptr addrspace(1) %s0_dst, i64 %s0_lrow64\n\
         \x20 store float %fin0, ptr addrspace(1) %out0_p, align 4\n\
         \x20 br i1 %row1_ok, label %write_row1, label %exit\n\n\
         write_row1:\n\
         \x20 %has_bs1 = icmp ne ptr addrspace(1) %s1_bs, null\n\
         \x20 br i1 %has_bs1, label %load_bs1, label %store_res1\n\n\
         load_bs1:\n\
         \x20 %bs1_p = getelementptr inbounds float, ptr addrspace(1) %s1_bs, i64 %s1_lrow64\n\
         \x20 %bs1_v = load float, ptr addrspace(1) %bs1_p, align 4\n\
         \x20 %tot1_wb = fadd float %tot1, %bs1_v\n\
         \x20 br label %store_res1\n\n\
         store_res1:\n\
         \x20 %fin1 = phi float [ %tot1, %write_row1 ], [ %tot1_wb, %load_bs1 ]\n\
         \x20 %out1_p = getelementptr inbounds float, ptr addrspace(1) %s1_dst, i64 %s1_lrow64\n\
         \x20 store float %fin1, ptr addrspace(1) %out1_p, align 4\n\
         \x20 br label %exit\n\n\
         exit:\n\
         \x20 ret void\n\
         }\n\n",
    );
}

/// Emits standalone `amdgcn-amd-amdhsa` LLVM IR for [`Q4_GEMV_KERNEL_NAME`] and all 16 native
/// Wave64/Wave32 `ggml` `mmvq` + `qkv3` kernels on `target`.
pub fn emit_q4_gemv_module_llvm_ir(target: IsaTarget) -> String {
    let wave_feat = if target == IsaTarget::Gfx1030 {
        "+wavefrontsize32,-wavefrontsize64,-unaligned-access-mode"
    } else if target.native_wave_size() == 32 {
        "+wavefrontsize32,-wavefrontsize64"
    } else {
        "-wavefrontsize32,+wavefrontsize64"
    };

    let mut out = String::with_capacity(96 * 1024);
    let _ = writeln!(
        out,
        "; AMDA Native Wave64/Wave32 Quantized GEMV & GGML MMVQ Module ({target})"
    );
    let _ = writeln!(out, "target datalayout = \"{Q4_DATALAYOUT}\"");
    let _ = writeln!(out, "target triple = \"amdgcn-amd-amdhsa\"\n");

    let _ = writeln!(
        out,
        "@{Q4_GEMV_KERNEL_NAME}.lds = internal unnamed_addr addrspace(3) global [4 x float] poison, align 16\n\
         @amda_mmvq_dyn_lds = external unnamed_addr addrspace(3) global [0 x i32], align 16\n"
    );
    out.push_str(
        "declare i32 @llvm.amdgcn.workitem.id.x() #1\n\
         declare i32 @llvm.amdgcn.workgroup.id.x() #1\n\
         declare i32 @llvm.amdgcn.workgroup.id.y() #1\n\
         declare i32 @llvm.amdgcn.workgroup.id.z() #1\n\
         declare void @llvm.amdgcn.s.barrier() #2\n\
         declare i32 @llvm.amdgcn.ds.swizzle(i32, i32 immarg) #3\n\
         declare i32 @llvm.amdgcn.ds.bpermute(i32, i32) #3\n\
         declare i32 @llvm.amdgcn.ballot.i32(i1) #3\n\
         declare i64 @llvm.amdgcn.ballot.i64(i1) #3\n\
         declare i32 @llvm.ctpop.i32(i32) #1\n\
         declare i64 @llvm.ctpop.i64(i64) #1\n\
         declare i32 @llvm.amdgcn.perm(i32, i32, i32) #1\n\
         declare i32 @llvm.fshl.i32(i32, i32, i32) #1\n\
         declare float @llvm.fma.f32(float, float, float) #1\n\
         declare float @llvm.fabs.f32(float) #1\n\
         declare float @llvm.round.f32(float) #1\n\
         declare float @llvm.sqrt.f32(float) #1\n\
         declare float @llvm.amdgcn.rcp.f32(float) #1\n\
         declare float @llvm.amdgcn.rsq.f32(float) #1\n\
         declare float @llvm.exp2.f32(float) #1\n\
         declare float @llvm.log2.f32(float) #1\n\
         declare float @llvm.sin.f32(float) #1\n\
         declare float @llvm.cos.f32(float) #1\n\
         declare float @llvm.minnum.f32(float, float) #1\n\
         declare float @llvm.maxnum.f32(float, float) #1\n\
         declare double @llvm.fma.f64(double, double, double) #1\n\
         declare double @llvm.rint.f64(double) #1\n",
    );
    if uses_sudot4(target) {
        out.push_str(
            "declare i32 @llvm.amdgcn.sudot4(i1 immarg, i32, i1 immarg, i32, i32, i1 immarg) #1\n\n",
        );
    } else {
        out.push_str("declare i32 @llvm.amdgcn.sdot4(i32, i32, i32, i1 immarg) #1\n");
        if target.is_cdna() {
            out.push_str(
                "declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x16bf16.1k(<4 x i16>, <4 x i16>, <4 x float>, i32 immarg, i32 immarg, i32 immarg) #3\n",
            );
        }
        out.push('\n');
    }

    let _ = writeln!(
        out,
        "define amdgpu_kernel void @{Q4_GEMV_KERNEL_NAME}(\
         ptr addrspace(1) noalias readonly %W, \
         ptr addrspace(1) noalias readonly %X, \
         ptr addrspace(1) noalias writeonly %Y, \
         i32 %rows, i32 %cols) #0 {{"
    );
    out.push_str(
        "entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %wg = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %row_wg = lshr i32 %tid, 6\n\
         \x20 %lane64 = and i32 %tid, 63\n\
         \x20 %wg4 = shl i32 %wg, 2\n\
         \x20 %row = add i32 %wg4, %row_wg\n\
         \x20 %row_ok = icmp ult i32 %row, %rows\n\
         \x20 %nblocks = lshr i32 %cols, 5\n\
         \x20 %b_in_step = lshr i32 %lane64, 2\n\
         \x20 %sub = and i32 %lane64, 3\n\
         \x20 %sub4 = shl i32 %sub, 2\n\
         \x20 %q_off32 = add i32 %sub4, 2\n\
         \x20 %q_off64 = zext i32 %q_off32 to i64\n\
         \x20 %sub4_64 = zext i32 %sub4 to i64\n\
         \x20 %row64 = zext i32 %row to i64\n\
         \x20 %nb64 = zext i32 %nblocks to i64\n\
         \x20 %row_blk_base = mul i64 %row64, %nb64\n\
         \x20 %nb_gt0 = icmp ugt i32 %nblocks, 0\n\
         \x20 %enter_loop = and i1 %row_ok, %nb_gt0\n\
         \x20 br i1 %enter_loop, label %loop, label %reduce\n\n\
         loop:\n\
         \x20 %b_base = phi i32 [ 0, %entry ], [ %b_next, %loop_latch ]\n\
         \x20 %acc = phi float [ 0.0, %entry ], [ %acc_next, %loop_latch ]\n\
         \x20 %blk = add i32 %b_base, %b_in_step\n\
         \x20 %blk_ok = icmp ult i32 %blk, %nblocks\n\
         \x20 br i1 %blk_ok, label %blk_body, label %loop_latch\n\n\
         blk_body:\n\
         \x20 %blk64 = zext i32 %blk to i64\n\
         \x20 %gblk = add i64 %row_blk_base, %blk64\n\
         \x20 %byte_base = mul i64 %gblk, 18\n\
         \x20 %d_ptr = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %byte_base\n\
         \x20 %d_h = load half, ptr addrspace(1) %d_ptr, align 2\n\
         \x20 %d_f = fpext half %d_h to float\n\
         \x20 %q_byte = add i64 %byte_base, %q_off64\n\
         \x20 %gblk_odd64 = and i64 %gblk, 1\n\
         \x20 %gblk_is_odd = icmp ne i64 %gblk_odd64, 0\n\
         \x20 br i1 %gblk_is_odd, label %q_load_odd, label %q_load_even\n\n\
         q_load_odd:\n\
         \x20 %q_odd_ptr = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %q_byte\n\
         \x20 %q32_odd = load i32, ptr addrspace(1) %q_odd_ptr, align 4\n\
         \x20 br label %q_load_done\n\n\
         q_load_even:\n\
         \x20 %q_ev_lo_byte = add i64 %byte_base, %sub4_64\n\
         \x20 %q_ev_lo_ptr = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %q_ev_lo_byte\n\
         \x20 %q_ev_w0 = load i32, ptr addrspace(1) %q_ev_lo_ptr, align 4\n\
         \x20 %q_ev_hi_byte = add i64 %q_ev_lo_byte, 4\n\
         \x20 %q_ev_hi_ptr = getelementptr inbounds i8, ptr addrspace(1) %W, i64 %q_ev_hi_byte\n\
         \x20 %q_ev_h16 = load i16, ptr addrspace(1) %q_ev_hi_ptr, align 2\n\
         \x20 %q_ev_h32 = zext i16 %q_ev_h16 to i32\n\
         \x20 %q32_even = call i32 @llvm.fshl.i32(i32 %q_ev_h32, i32 %q_ev_w0, i32 16)\n\
         \x20 br label %q_load_done\n\n\
         q_load_done:\n\
         \x20 %q32 = phi i32 [ %q32_odd, %q_load_odd ], [ %q32_even, %q_load_even ]\n\
         \x20 %x_idx_base = shl i32 %blk, 5\n\
         \x20 %x_lo_idx32 = add i32 %x_idx_base, %sub4\n\
         \x20 %x_hi_idx32 = add i32 %x_lo_idx32, 16\n\
         \x20 %x_lo_idx64 = zext i32 %x_lo_idx32 to i64\n\
         \x20 %x_hi_idx64 = zext i32 %x_hi_idx32 to i64\n\
         \x20 %x_lo_ptr = getelementptr inbounds float, ptr addrspace(1) %X, i64 %x_lo_idx64\n\
         \x20 %x_hi_ptr = getelementptr inbounds float, ptr addrspace(1) %X, i64 %x_hi_idx64\n\
         \x20 %x_lo_vec = load <4 x float>, ptr addrspace(1) %x_lo_ptr, align 4\n\
         \x20 %x_hi_vec = load <4 x float>, ptr addrspace(1) %x_hi_ptr, align 4\n",
    );

    let mut dot_cur = "0.0".to_owned();
    for j in 0..4 {
        let sh_lo = j * 8;
        let sh_hi = j * 8 + 4;
        let _ = writeln!(out, "  %xlo{j} = extractelement <4 x float> %x_lo_vec, i32 {j}");
        let _ = writeln!(out, "  %xhi{j} = extractelement <4 x float> %x_hi_vec, i32 {j}");
        if sh_lo == 0 {
            let _ = writeln!(out, "  %nlo_u{j} = and i32 %q32, 15");
        } else {
            let _ = writeln!(out, "  %slo{j} = lshr i32 %q32, {sh_lo}");
            let _ = writeln!(out, "  %nlo_u{j} = and i32 %slo{j}, 15");
        }
        let _ = writeln!(out, "  %shi{j} = lshr i32 %q32, {sh_hi}");
        let _ = writeln!(out, "  %nhi_u{j} = and i32 %shi{j}, 15");
        let _ = writeln!(out, "  %nlo_s{j} = sub nsw i32 %nlo_u{j}, 8");
        let _ = writeln!(out, "  %nhi_s{j} = sub nsw i32 %nhi_u{j}, 8");
        let _ = writeln!(out, "  %wlo{j} = sitofp i32 %nlo_s{j} to float");
        let _ = writeln!(out, "  %whi{j} = sitofp i32 %nhi_s{j} to float");
        let _ = writeln!(
            out,
            "  %d1_{j} = call float @llvm.fma.f32(float %wlo{j}, float %xlo{j}, float {dot_cur})"
        );
        let _ = writeln!(
            out,
            "  %d2_{j} = call float @llvm.fma.f32(float %whi{j}, float %xhi{j}, float %d1_{j})"
        );
        dot_cur = format!("%d2_{j}");
    }

    let _ = write!(
        out,
        "  %acc_upd = call float @llvm.fma.f32(float %d_f, float {dot_cur}, float %acc)\n\
         \x20 br label %loop_latch\n\n\
         loop_latch:\n\
         \x20 %acc_next = phi float [ %acc, %loop ], [ %acc_upd, %q_load_done ]\n\
         \x20 %b_next = add i32 %b_base, 16\n\
         \x20 %more = icmp ult i32 %b_next, %nblocks\n\
         \x20 br i1 %more, label %loop, label %reduce\n\n\
         reduce:\n\
         \x20 %r_init = phi float [ 0.0, %entry ], [ %acc_next, %loop_latch ]\n"
    );

    let r_cur = emit_intra32_swizzle_reduce(&mut out, "f32g", "%r_init");

    let _ = write!(
        out,
        "  %is_l32 = icmp eq i32 %lane64, 32\n\
         \x20 br i1 %is_l32, label %lds_wr, label %lds_sync\n\n\
         lds_wr:\n\
         \x20 %lds_wptr = getelementptr inbounds float, ptr addrspace(3) @{Q4_GEMV_KERNEL_NAME}.lds, i32 %row_wg\n\
         \x20 store float {r_cur}, ptr addrspace(3) %lds_wptr, align 4\n\
         \x20 br label %lds_sync\n\n\
         lds_sync:\n\
         \x20 fence syncscope(\"workgroup\") release\n\
         \x20 call void @llvm.amdgcn.s.barrier()\n\
         \x20 fence syncscope(\"workgroup\") acquire\n\
         \x20 %is_l0 = icmp eq i32 %lane64, 0\n\
         \x20 %do_out = and i1 %is_l0, %row_ok\n\
         \x20 br i1 %do_out, label %write_out, label %exit\n\n\
         write_out:\n\
         \x20 %lds_rptr = getelementptr inbounds float, ptr addrspace(3) @{Q4_GEMV_KERNEL_NAME}.lds, i32 %row_wg\n\
         \x20 %hi_half = load float, ptr addrspace(3) %lds_rptr, align 4\n\
         \x20 %total = fadd float {r_cur}, %hi_half\n\
         \x20 %y_ptr = getelementptr inbounds float, ptr addrspace(1) %Y, i64 %row64\n\
         \x20 store float %total, ptr addrspace(1) %y_ptr, align 4\n\
         \x20 br label %exit\n\n\
         exit:\n\
         \x20 ret void\n\
         }}\n\n"
    );

    for width in MmvqWaveWidth::ALL {
        for qtype in GgmlMmQuantType::ALL {
            let attr_idx = match width {
                MmvqWaveWidth::W64 => 4,
                // Under `opt -O3 -mcpu=gfx942`, `Q5_K` needs slightly >128 VGPRs; avoid forcing
                // `waves-per-eu="4,4"` (`#8`) which causes a 20 B scratch spill on CDNA.
                MmvqWaveWidth::W256 if qtype == GgmlMmQuantType::Q5K && target.is_cdna() => 5,
                MmvqWaveWidth::W256 if qtype.qk() == 256 => 8,
                MmvqWaveWidth::W256 => 5,
            };
            emit_mmvq_single_kernel(&mut out, target, width, qtype, attr_idx);
        }
    }
    for width in MmvqWaveWidth::ALL {
        for qtype in GgmlMmQuantType::ALL {
            let attr_idx = match width {
                MmvqWaveWidth::W64 => 4,
                MmvqWaveWidth::W256 if qtype == GgmlMmQuantType::Q5K && target.is_cdna() => 5,
                MmvqWaveWidth::W256 => 9,
            };
            emit_mmvq_qkv3_kernel(&mut out, target, width, qtype, attr_idx);
        }
    }
    emit_rms_norm_q8_1_kernel(&mut out, 6);
    emit_fattn_combine_q8_1_kernel(&mut out, 5);
    for qtype in GgmlMmQuantType::ALL {
        let glu_attr = if qtype.qk() == 256 { 6 } else { 7 };
        emit_mmvq_glu_q8_1_kernel(&mut out, target, qtype, glu_attr);
    }
    emit_rope_qk_set_rows_v_kernel(&mut out, 4);
    emit_mmvq_w256_f32_q8_0_kernel(&mut out, target, 5);
    crate::hybrid_ops::append_hybrid_ops_llvm_ir(&mut out, target);

    let _ = writeln!(
        out,
        "attributes #0 = {{ \"amdgpu-flat-work-group-size\"=\"256,256\" \"target-cpu\"=\"{}\" \"target-features\"=\"{}\" \"uniform-work-group-size\"=\"true\" }}",
        target.as_str(),
        wave_feat
    );
    out.push_str("attributes #1 = { nocallback nofree nosync nounwind speculatable willreturn memory(none) }\n");
    out.push_str("attributes #2 = { convergent nocallback nofree nounwind willreturn }\n");
    out.push_str("attributes #3 = { convergent nocallback nofree nosync nounwind willreturn memory(none) }\n");
    let _ = writeln!(
        out,
        "attributes #4 = {{ \"amdgpu-flat-work-group-size\"=\"64,64\" \"target-cpu\"=\"{}\" \"target-features\"=\"{}\" \"uniform-work-group-size\"=\"true\" }}",
        target.as_str(),
        wave_feat
    );
    let _ = writeln!(
        out,
        "attributes #5 = {{ \"amdgpu-flat-work-group-size\"=\"128,128\" \"target-cpu\"=\"{}\" \"target-features\"=\"{}\" \"uniform-work-group-size\"=\"true\" }}",
        target.as_str(),
        wave_feat
    );
    let _ = writeln!(
        out,
        "attributes #6 = {{ \"amdgpu-flat-work-group-size\"=\"256,256\" \"target-cpu\"=\"{}\" \"target-features\"=\"{}\" \"uniform-work-group-size\"=\"true\" }}",
        target.as_str(),
        wave_feat
    );
    let _ = writeln!(
        out,
        "attributes #7 = {{ \"amdgpu-flat-work-group-size\"=\"512,512\" \"target-cpu\"=\"{}\" \"target-features\"=\"{}\" \"uniform-work-group-size\"=\"true\" }}",
        target.as_str(),
        wave_feat
    );
    let (w256_hint, qkv3_w256_hint) = if target.is_cdna() {
        (
            " \"amdgpu-waves-per-eu\"=\"4,4\"",
            " \"amdgpu-waves-per-eu\"=\"6,8\"",
        )
    } else {
        ("", "")
    };
    let _ = writeln!(
        out,
        "attributes #8 = {{ \"amdgpu-flat-work-group-size\"=\"128,128\"{w256_hint} \"target-cpu\"=\"{}\" \"target-features\"=\"{}\" \"uniform-work-group-size\"=\"true\" }}",
        target.as_str(),
        wave_feat
    );
    let _ = writeln!(
        out,
        "attributes #9 = {{ \"amdgpu-flat-work-group-size\"=\"128,128\"{qkv3_w256_hint} \"target-cpu\"=\"{}\" \"target-features\"=\"{}\" \"uniform-work-group-size\"=\"true\" }}",
        target.as_str(),
        wave_feat
    );
    let _ = writeln!(
        out,
        "attributes #10 = {{ \"amdgpu-flat-work-group-size\"=\"32,32\" \"target-cpu\"=\"{}\" \"target-features\"=\"{}\" \"uniform-work-group-size\"=\"true\" }}",
        target.as_str(),
        wave_feat
    );
    out
}

#[allow(clippy::too_many_arguments)]
fn emit_packed_q8_1_quantize_and_store(
    out: &mut String,
    pfx: &str,
    v_out: &str,
    ib: &str,
    lane: &str,
    is_l0: &str,
    vy_ptr: &str,
    done_lbl: &str,
) {
    let _ = writeln!(out, "  %{pfx}_ax0 = call float @llvm.fabs.f32(float {v_out})");
    let mut mcur = format!("%{pfx}_ax0");
    for (step, mask) in [(16, 16415), (8, 8223), (4, 4127), (2, 2079), (1, 1055)] {
        let _ = write!(
            out,
            "  %{pfx}_mi_{step} = bitcast float {mcur} to i32\n\
             \x20 %{pfx}_msw_{step} = call i32 @llvm.amdgcn.ds.swizzle(i32 %{pfx}_mi_{step}, i32 {mask})\n\
             \x20 %{pfx}_mf_{step} = bitcast i32 %{pfx}_msw_{step} to float\n\
             \x20 %{pfx}_mx_{step} = call float @llvm.maxnum.f32(float {mcur}, float %{pfx}_mf_{step})\n"
        );
        mcur = format!("%{pfx}_mx_{step}");
    }
    let _ = write!(
        out,
        "  %{pfx}_qd = fdiv float {mcur}, 127.0\n\
         \x20 %{pfx}_qnz = fcmp one float {mcur}, 0.0\n\
         \x20 %{pfx}_qdsafe = select i1 %{pfx}_qnz, float %{pfx}_qd, float 1.0\n\
         \x20 %{pfx}_qsc = fdiv float {v_out}, %{pfx}_qdsafe\n\
         \x20 %{pfx}_qrnd = call float @llvm.round.f32(float %{pfx}_qsc)\n\
         \x20 %{pfx}_qraw = fptosi float %{pfx}_qrnd to i32\n\
         \x20 %{pfx}_qi0 = select i1 %{pfx}_qnz, i32 %{pfx}_qraw, i32 0\n"
    );
    let mut scur = format!("%{pfx}_qi0");
    for (step, mask) in [(16, 16415), (8, 8223), (4, 4127), (2, 2079), (1, 1055)] {
        let _ = write!(
            out,
            "  %{pfx}_ssw_{step} = call i32 @llvm.amdgcn.ds.swizzle(i32 {scur}, i32 {mask})\n\
             \x20 %{pfx}_ss_{step} = add i32 {scur}, %{pfx}_ssw_{step}\n"
        );
        scur = format!("%{pfx}_ss_{step}");
    }
    let _ = write!(
        out,
        "  %{pfx}_bu8 = and i32 %{pfx}_qi0, 255\n\
         \x20 %{pfx}_bx1 = call i32 @llvm.amdgcn.ds.swizzle(i32 %{pfx}_bu8, i32 1055)\n\
         \x20 %{pfx}_bs8 = shl i32 %{pfx}_bx1, 8\n\
         \x20 %{pfx}_p01 = or i32 %{pfx}_bu8, %{pfx}_bs8\n\
         \x20 %{pfx}_px2 = call i32 @llvm.amdgcn.ds.swizzle(i32 %{pfx}_p01, i32 2079)\n\
         \x20 %{pfx}_ps16 = shl i32 %{pfx}_px2, 16\n\
         \x20 %{pfx}_p0123 = or i32 %{pfx}_p01, %{pfx}_ps16\n\
         \x20 %{pfx}_lm4 = and i32 {lane}, 3\n\
         \x20 %{pfx}_isl4 = icmp eq i32 %{pfx}_lm4, 0\n\
         \x20 br i1 %{pfx}_isl4, label %{pfx}_wr_q4, label %{done_lbl}\n\n\
         {pfx}_wr_q4:\n\
         \x20 %{pfx}_ib64 = zext i32 {ib} to i64\n\
         \x20 %{pfx}_bbyte = mul i64 %{pfx}_ib64, 36\n\
         \x20 %{pfx}_lane64 = zext i32 {lane} to i64\n\
         \x20 %{pfx}_qoff0 = add i64 %{pfx}_bbyte, 4\n\
         \x20 %{pfx}_qoff = add i64 %{pfx}_qoff0, %{pfx}_lane64\n\
         \x20 %{pfx}_qgp = getelementptr inbounds i8, ptr addrspace(1) {vy_ptr}, i64 %{pfx}_qoff\n\
         \x20 store i32 %{pfx}_p0123, ptr addrspace(1) %{pfx}_qgp, align 4\n\
         \x20 br i1 {is_l0}, label %{pfx}_wr_ds, label %{done_lbl}\n\n\
         {pfx}_wr_ds:\n\
         \x20 %{pfx}_dh = fptrunc float %{pfx}_qd to half\n\
         \x20 %{pfx}_sumf = sitofp i32 {scur} to float\n\
         \x20 %{pfx}_dsf = fmul float %{pfx}_qd, %{pfx}_sumf\n\
         \x20 %{pfx}_sh = fptrunc float %{pfx}_dsf to half\n\
         \x20 %{pfx}_d16 = bitcast half %{pfx}_dh to i16\n\
         \x20 %{pfx}_s16 = bitcast half %{pfx}_sh to i16\n\
         \x20 %{pfx}_d32 = zext i16 %{pfx}_d16 to i32\n\
         \x20 %{pfx}_s32 = zext i16 %{pfx}_s16 to i32\n\
         \x20 %{pfx}_s32hi = shl i32 %{pfx}_s32, 16\n\
         \x20 %{pfx}_ds32 = or i32 %{pfx}_d32, %{pfx}_s32hi\n\
         \x20 %{pfx}_dsp = getelementptr inbounds i8, ptr addrspace(1) {vy_ptr}, i64 %{pfx}_bbyte\n\
         \x20 store i32 %{pfx}_ds32, ptr addrspace(1) %{pfx}_dsp, align 4\n\
         \x20 br label %{done_lbl}\n\n"
    );
}

#[allow(clippy::too_many_arguments)]
fn emit_vec4_q8_1_quantize_and_store_8lane(
    out: &mut String,
    pfx: &str,
    v0: &str,
    v1: &str,
    v2: &str,
    v3: &str,
    ib: &str,
    sub8: &str,
    is_sub0: &str,
    vy_ptr: &str,
    done_lbl: &str,
) {
    let _ = write!(
        out,
        "  %{pfx}_a0 = call float @llvm.fabs.f32(float {v0})\n\
         \x20 %{pfx}_a1 = call float @llvm.fabs.f32(float {v1})\n\
         \x20 %{pfx}_a2 = call float @llvm.fabs.f32(float {v2})\n\
         \x20 %{pfx}_a3 = call float @llvm.fabs.f32(float {v3})\n\
         \x20 %{pfx}_m01 = call float @llvm.maxnum.f32(float %{pfx}_a0, float %{pfx}_a1)\n\
         \x20 %{pfx}_m23 = call float @llvm.maxnum.f32(float %{pfx}_a2, float %{pfx}_a3)\n\
         \x20 %{pfx}_mloc = call float @llvm.maxnum.f32(float %{pfx}_m01, float %{pfx}_m23)\n"
    );
    let mut mcur = format!("%{pfx}_mloc");
    for (step, mask) in [(4, 4127), (2, 2079), (1, 1055)] {
        let _ = write!(
            out,
            "  %{pfx}_mi_{step} = bitcast float {mcur} to i32\n\
             \x20 %{pfx}_msw_{step} = call i32 @llvm.amdgcn.ds.swizzle(i32 %{pfx}_mi_{step}, i32 {mask})\n\
             \x20 %{pfx}_mf_{step} = bitcast i32 %{pfx}_msw_{step} to float\n\
             \x20 %{pfx}_mx_{step} = call float @llvm.maxnum.f32(float {mcur}, float %{pfx}_mf_{step})\n"
        );
        mcur = format!("%{pfx}_mx_{step}");
    }
    // `1.0 / 127.0` exact f32 bit pattern (`0x3C010204`) as hex f64 literal; avoids software `fdiv`.
    const INV_127_F64: &str = "0x3F80204080000000";
    let _ = write!(
        out,
        "  %{pfx}_qd = fmul float {mcur}, {INV_127_F64}\n\
         \x20 %{pfx}_qnz = fcmp one float {mcur}, 0.0\n\
         \x20 %{pfx}_rcp = call float @llvm.amdgcn.rcp.f32(float {mcur})\n\
         \x20 %{pfx}_invd = fmul float %{pfx}_rcp, 127.0\n\
         \x20 %{pfx}_qinv = select i1 %{pfx}_qnz, float %{pfx}_invd, float 0.0\n"
    );
    for (vi, vv) in [(0, v0), (1, v1), (2, v2), (3, v3)] {
        let _ = write!(
            out,
            "  %{pfx}_qs{vi} = fmul float {vv}, %{pfx}_qinv\n\
             \x20 %{pfx}_qr{vi} = call float @llvm.round.f32(float %{pfx}_qs{vi})\n\
             \x20 %{pfx}_qi{vi} = fptosi float %{pfx}_qr{vi} to i32\n"
        );
    }
    let _ = write!(
        out,
        "  %{pfx}_s01 = add i32 %{pfx}_qi0, %{pfx}_qi1\n\
         \x20 %{pfx}_s23 = add i32 %{pfx}_qi2, %{pfx}_qi3\n\
         \x20 %{pfx}_sloc = add i32 %{pfx}_s01, %{pfx}_s23\n"
    );
    let mut scur = format!("%{pfx}_sloc");
    for (step, mask) in [(4, 4127), (2, 2079), (1, 1055)] {
        let _ = write!(
            out,
            "  %{pfx}_ssw_{step} = call i32 @llvm.amdgcn.ds.swizzle(i32 {scur}, i32 {mask})\n\
             \x20 %{pfx}_ss_{step} = add i32 {scur}, %{pfx}_ssw_{step}\n"
        );
        scur = format!("%{pfx}_ss_{step}");
    }
    let _ = write!(
        out,
        "  %{pfx}_b0 = and i32 %{pfx}_qi0, 255\n\
         \x20 %{pfx}_b1 = and i32 %{pfx}_qi1, 255\n\
         \x20 %{pfx}_b2 = and i32 %{pfx}_qi2, 255\n\
         \x20 %{pfx}_b3 = and i32 %{pfx}_qi3, 255\n\
         \x20 %{pfx}_b1s = shl i32 %{pfx}_b1, 8\n\
         \x20 %{pfx}_b2s = shl i32 %{pfx}_b2, 16\n\
         \x20 %{pfx}_b3s = shl i32 %{pfx}_b3, 24\n\
         \x20 %{pfx}_p01 = or i32 %{pfx}_b0, %{pfx}_b1s\n\
         \x20 %{pfx}_p23 = or i32 %{pfx}_b2s, %{pfx}_b3s\n\
         \x20 %{pfx}_pack = or i32 %{pfx}_p01, %{pfx}_p23\n\
         \x20 %{pfx}_ib9 = mul i32 {ib}, 9\n\
         \x20 %{pfx}_qw0 = add i32 %{pfx}_ib9, 1\n\
         \x20 %{pfx}_qw = add i32 %{pfx}_qw0, {sub8}\n\
         \x20 %{pfx}_qw64 = zext i32 %{pfx}_qw to i64\n\
         \x20 %{pfx}_qp = getelementptr inbounds i32, ptr addrspace(1) {vy_ptr}, i64 %{pfx}_qw64\n\
         \x20 store i32 %{pfx}_pack, ptr addrspace(1) %{pfx}_qp, align 4\n\
         \x20 br i1 {is_sub0}, label %{pfx}_wr_ds, label %{done_lbl}\n\n\
         {pfx}_wr_ds:\n\
         \x20 %{pfx}_dh = fptrunc float %{pfx}_qd to half\n\
         \x20 %{pfx}_sumf = sitofp i32 {scur} to float\n\
         \x20 %{pfx}_dsf = fmul float %{pfx}_qd, %{pfx}_sumf\n\
         \x20 %{pfx}_sh = fptrunc float %{pfx}_dsf to half\n\
         \x20 %{pfx}_d16 = bitcast half %{pfx}_dh to i16\n\
         \x20 %{pfx}_s16 = bitcast half %{pfx}_sh to i16\n\
         \x20 %{pfx}_d32 = zext i16 %{pfx}_d16 to i32\n\
         \x20 %{pfx}_s32 = zext i16 %{pfx}_s16 to i32\n\
         \x20 %{pfx}_s32hi = shl i32 %{pfx}_s32, 16\n\
         \x20 %{pfx}_ds32 = or i32 %{pfx}_d32, %{pfx}_s32hi\n\
         \x20 %{pfx}_ib9_64 = zext i32 %{pfx}_ib9 to i64\n\
         \x20 %{pfx}_dsp = getelementptr inbounds i32, ptr addrspace(1) {vy_ptr}, i64 %{pfx}_ib9_64\n\
         \x20 store i32 %{pfx}_ds32, ptr addrspace(1) %{pfx}_dsp, align 4\n\
         \x20 br label %{done_lbl}\n\n"
    );
}

fn emit_rms_norm_q8_1_kernel(out: &mut String, attr_idx: u32) {
    let kname = GGML_RMS_NORM_Q8_1_KERNEL_NAME;
    // `[8 x float]` (`32` B LDS) for 8-subwarp (`256`-thread) single-barrier reduction; `x` stays
    // in `<4 x float>` VGPRs for `ncols <= 8,192` (`0` LDS cache reads/writes, `1` `s_barrier`!).
    let _ = writeln!(
        out,
        "@{kname}.lds = internal unnamed_addr addrspace(3) global [8 x float] poison, align 16\n"
    );
    let _ = writeln!(
        out,
        "define amdgpu_kernel void @{kname}(\
         ptr addrspace(1) readonly %in_x_ptr, \
         ptr addrspace(1) readonly %in_mul_ptr, \
         ptr addrspace(1) readonly %in_add_ptr, \
         ptr addrspace(1) writeonly %in_dst_f32_ptr, \
         ptr addrspace(1) noalias writeonly %in_vy_ptr, \
         i32 %ncols, i32 %ne0_padded, float %eps, float %scale_out, \
         i32 %stride_row_x, i32 %stride_row_dst, \
         i32 %mul_stride_row, i32 %add_stride_row) #{attr_idx} {{"
    );
    let _ = write!(
        out,
        "entry:\n\
         \x20 %wg_x = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %wg_x64 = zext i32 %wg_x to i64\n\
         \x20 %srx_pos = icmp ugt i32 %stride_row_x, 0\n\
         \x20 %eff_srx = select i1 %srx_pos, i32 %stride_row_x, i32 %ncols\n\
         \x20 %eff_srx64 = zext i32 %eff_srx to i64\n\
         \x20 %x_row_off = mul i64 %wg_x64, %eff_srx64\n\
         \x20 %x_ptr = getelementptr inbounds float, ptr addrspace(1) %in_x_ptr, i64 %x_row_off\n\
         \x20 %srd_pos = icmp ugt i32 %stride_row_dst, 0\n\
         \x20 %eff_srd = select i1 %srd_pos, i32 %stride_row_dst, i32 %ncols\n\
         \x20 %eff_srd64 = zext i32 %eff_srd to i64\n\
         \x20 %dst_row_off = mul i64 %wg_x64, %eff_srd64\n\
         \x20 %has_dst = icmp ne ptr addrspace(1) %in_dst_f32_ptr, null\n\
         \x20 %dst_row_gep = getelementptr inbounds float, ptr addrspace(1) %in_dst_f32_ptr, i64 %dst_row_off\n\
         \x20 %dst_f32_ptr = select i1 %has_dst, ptr addrspace(1) %dst_row_gep, ptr addrspace(1) null\n\
         \x20 %nb_total = lshr i32 %ne0_padded, 5\n\
         \x20 %nb_total64 = zext i32 %nb_total to i64\n\
         \x20 %vy_row_blks = mul i64 %wg_x64, %nb_total64\n\
         \x20 %vy_row_i32s = mul i64 %vy_row_blks, 9\n\
         \x20 %vy_ptr = getelementptr inbounds i32, ptr addrspace(1) %in_vy_ptr, i64 %vy_row_i32s\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %sw_id = lshr i32 %tid, 5\n\
         \x20 %sw_lane = and i32 %tid, 31\n\
         \x20 %is_sw0 = icmp eq i32 %sw_lane, 0\n\
         \x20 %grp8 = lshr i32 %tid, 3\n\
         \x20 %sub8 = and i32 %tid, 7\n\
         \x20 %is_sub0 = icmp eq i32 %sub8, 0\n\
         \x20 %ncols4 = lshr i32 %ncols, 2\n\
         \x20 %nb_valid = lshr i32 %ncols, 5\n\
         \x20 %has_mul = icmp ne ptr addrspace(1) %in_mul_ptr, null\n\
         \x20 %msr64 = zext i32 %mul_stride_row to i64\n\
         \x20 %mul_row_off = mul i64 %wg_x64, %msr64\n\
         \x20 %mul_row_gep = getelementptr inbounds float, ptr addrspace(1) %in_mul_ptr, i64 %mul_row_off\n\
         \x20 %mul_ptr = select i1 %has_mul, ptr addrspace(1) %mul_row_gep, ptr addrspace(1) null\n\
         \x20 %has_add = icmp ne ptr addrspace(1) %in_add_ptr, null\n\
         \x20 %asr64 = zext i32 %add_stride_row to i64\n\
         \x20 %add_row_off = mul i64 %wg_x64, %asr64\n\
         \x20 %add_row_gep = getelementptr inbounds float, ptr addrspace(1) %in_add_ptr, i64 %add_row_off\n\
         \x20 %add_ptr = select i1 %has_add, ptr addrspace(1) %add_row_gep, ptr addrspace(1) null\n\
         \x20 %fast_vgpr = icmp ule i32 %ncols, 8192\n\
         \x20 br i1 %fast_vgpr, label %fg0_chk, label %slow_sq_init\n\n"
    );
    for k in 0..8u32 {
        let base4 = k * 256;
        let prev_sq = if k == 0 {
            "0.0".to_owned()
        } else {
            format!("%fg{}_sq", k - 1)
        };
        let next_chk = if k == 7 {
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
             \x20 %fg{k}_xp = getelementptr inbounds <4 x float>, ptr addrspace(1) %x_ptr, i64 %fg{k}_i4_64\n\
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
             \x20 br label %{next_chk}\n\n"
        );
    }
    let _ = write!(
        out,
        "slow_sq_init:\n\
         \x20 %sl_ok0 = icmp ult i32 %tid, %ncols4\n\
         \x20 br i1 %sl_ok0, label %slow_sq_loop, label %all_reduce\n\n\
         slow_sq_loop:\n\
         \x20 %sl_i4 = phi i32 [ %tid, %slow_sq_init ], [ %sl_i4_next, %slow_sq_loop ]\n\
         \x20 %sl_acc = phi float [ 0.0, %slow_sq_init ], [ %sl_s3, %slow_sq_loop ]\n\
         \x20 %sl_i4_64 = zext i32 %sl_i4 to i64\n\
         \x20 %sl_xp = getelementptr inbounds <4 x float>, ptr addrspace(1) %x_ptr, i64 %sl_i4_64\n\
         \x20 %sl_xv = load <4 x float>, ptr addrspace(1) %sl_xp, align 4\n\
         \x20 %sl_x0 = extractelement <4 x float> %sl_xv, i32 0\n\
         \x20 %sl_x1 = extractelement <4 x float> %sl_xv, i32 1\n\
         \x20 %sl_x2 = extractelement <4 x float> %sl_xv, i32 2\n\
         \x20 %sl_x3 = extractelement <4 x float> %sl_xv, i32 3\n\
         \x20 %sl_s0 = call float @llvm.fma.f32(float %sl_x0, float %sl_x0, float %sl_acc)\n\
         \x20 %sl_s1 = call float @llvm.fma.f32(float %sl_x1, float %sl_x1, float %sl_s0)\n\
         \x20 %sl_s2 = call float @llvm.fma.f32(float %sl_x2, float %sl_x2, float %sl_s1)\n\
         \x20 %sl_s3 = call float @llvm.fma.f32(float %sl_x3, float %sl_x3, float %sl_s2)\n\
         \x20 %sl_i4_next = add i32 %sl_i4, 256\n\
         \x20 %sl_more = icmp ult i32 %sl_i4_next, %ncols4\n\
         \x20 br i1 %sl_more, label %slow_sq_loop, label %all_reduce\n\n\
         fg_reduce:\n\
         \x20 br label %all_reduce\n\n\
         all_reduce:\n\
         \x20 %sq_part = phi float [ %fg7_sq, %fg_reduce ], [ 0.0, %slow_sq_init ], [ %sl_s3, %slow_sq_loop ]\n"
    );
    for k in 0..8u32 {
        let _ = writeln!(
            out,
            "  %all_xv_{k} = phi <4 x float> [ %fg{k}_xv, %fg_reduce ], [ zeroinitializer, %slow_sq_init ], [ zeroinitializer, %slow_sq_loop ]"
        );
    }
    let sq32 = emit_intra32_swizzle_reduce(out, "rmssq", "%sq_part");
    let _ = write!(
        out,
        "  br i1 %is_sw0, label %sq_lds_wr, label %sq_sync1\n\n\
         sq_lds_wr:\n\
         \x20 %lds_wp = getelementptr inbounds float, ptr addrspace(3) @{kname}.lds, i32 %sw_id\n\
         \x20 store float {sq32}, ptr addrspace(3) %lds_wp, align 4\n\
         \x20 br label %sq_sync1\n\n\
         sq_sync1:\n\
         \x20 fence syncscope(\"workgroup\") release\n\
         \x20 call void @llvm.amdgcn.s.barrier()\n\
         \x20 fence syncscope(\"workgroup\") acquire\n\
         \x20 %rv_lo = load <4 x float>, ptr addrspace(3) @{kname}.lds, align 16\n\
         \x20 %rv_hip = getelementptr inbounds i8, ptr addrspace(3) @{kname}.lds, i32 16\n\
         \x20 %rv_hi = load <4 x float>, ptr addrspace(3) %rv_hip, align 16\n\
         \x20 %rv_4 = fadd <4 x float> %rv_lo, %rv_hi\n\
         \x20 %rv0 = extractelement <4 x float> %rv_4, i32 0\n\
         \x20 %rv1 = extractelement <4 x float> %rv_4, i32 1\n\
         \x20 %rv2 = extractelement <4 x float> %rv_4, i32 2\n\
         \x20 %rv3 = extractelement <4 x float> %rv_4, i32 3\n\
         \x20 %rv01 = fadd float %rv0, %rv1\n\
         \x20 %rv23 = fadd float %rv2, %rv3\n\
         \x20 %tot_sq = fadd float %rv01, %rv23\n\
         \x20 %nc_f = uitofp i32 %ncols to float\n\
         \x20 %inv_nc = call float @llvm.amdgcn.rcp.f32(float %nc_f)\n\
         \x20 %mean_sq = fmul float %tot_sq, %inv_nc\n\
         \x20 %var_eps = fadd float %mean_sq, %eps\n\
         \x20 %rsq = call float @llvm.amdgcn.rsq.f32(float %var_eps)\n\
         \x20 %rscale = fmul float %scale_out, %rsq\n\
         \x20 br i1 %fast_vgpr, label %fq0_chk, label %slow_q_init\n\n"
    );
    let emit_scale_mul_add_vec4 =
        |out: &mut String, pfx: &str, xv: &str, i4_64: &str, entry_lbl: &str, quant_lbl: &str| {
            let _ = write!(
                out,
                "  %{pfx}_x0 = extractelement <4 x float> {xv}, i32 0\n\
                 \x20 %{pfx}_x1 = extractelement <4 x float> {xv}, i32 1\n\
                 \x20 %{pfx}_x2 = extractelement <4 x float> {xv}, i32 2\n\
                 \x20 %{pfx}_x3 = extractelement <4 x float> {xv}, i32 3\n\
                 \x20 %{pfx}_s0 = fmul float %{pfx}_x0, %rscale\n\
                 \x20 %{pfx}_s1 = fmul float %{pfx}_x1, %rscale\n\
                 \x20 %{pfx}_s2 = fmul float %{pfx}_x2, %rscale\n\
                 \x20 %{pfx}_s3 = fmul float %{pfx}_x3, %rscale\n\
                 \x20 br i1 %has_mul, label %{pfx}_do_mul, label %{pfx}_after_mul\n\n\
                 {pfx}_do_mul:\n\
                 \x20 %{pfx}_mp = getelementptr inbounds <4 x float>, ptr addrspace(1) %mul_ptr, i64 {i4_64}\n\
                 \x20 %{pfx}_mv = load <4 x float>, ptr addrspace(1) %{pfx}_mp, align 4\n\
                 \x20 %{pfx}_m0 = extractelement <4 x float> %{pfx}_mv, i32 0\n\
                 \x20 %{pfx}_m1 = extractelement <4 x float> %{pfx}_mv, i32 1\n\
                 \x20 %{pfx}_m2 = extractelement <4 x float> %{pfx}_mv, i32 2\n\
                 \x20 %{pfx}_m3 = extractelement <4 x float> %{pfx}_mv, i32 3\n\
                 \x20 %{pfx}_vm0 = fmul float %{pfx}_s0, %{pfx}_m0\n\
                 \x20 %{pfx}_vm1 = fmul float %{pfx}_s1, %{pfx}_m1\n\
                 \x20 %{pfx}_vm2 = fmul float %{pfx}_s2, %{pfx}_m2\n\
                 \x20 %{pfx}_vm3 = fmul float %{pfx}_s3, %{pfx}_m3\n\
                 \x20 br label %{pfx}_after_mul\n\n\
                 {pfx}_after_mul:\n\
                 \x20 %{pfx}_u0 = phi float [ %{pfx}_s0, %{entry_lbl} ], [ %{pfx}_vm0, %{pfx}_do_mul ]\n\
                 \x20 %{pfx}_u1 = phi float [ %{pfx}_s1, %{entry_lbl} ], [ %{pfx}_vm1, %{pfx}_do_mul ]\n\
                 \x20 %{pfx}_u2 = phi float [ %{pfx}_s2, %{entry_lbl} ], [ %{pfx}_vm2, %{pfx}_do_mul ]\n\
                 \x20 %{pfx}_u3 = phi float [ %{pfx}_s3, %{entry_lbl} ], [ %{pfx}_vm3, %{pfx}_do_mul ]\n\
                 \x20 br i1 %has_add, label %{pfx}_do_add, label %{pfx}_after_add\n\n\
                 {pfx}_do_add:\n\
                 \x20 %{pfx}_ap = getelementptr inbounds <4 x float>, ptr addrspace(1) %add_ptr, i64 {i4_64}\n\
                 \x20 %{pfx}_av = load <4 x float>, ptr addrspace(1) %{pfx}_ap, align 4\n\
                 \x20 %{pfx}_a0v = extractelement <4 x float> %{pfx}_av, i32 0\n\
                 \x20 %{pfx}_a1v = extractelement <4 x float> %{pfx}_av, i32 1\n\
                 \x20 %{pfx}_a2v = extractelement <4 x float> %{pfx}_av, i32 2\n\
                 \x20 %{pfx}_a3v = extractelement <4 x float> %{pfx}_av, i32 3\n\
                 \x20 %{pfx}_aso0 = call float @llvm.fma.f32(float %{pfx}_a0v, float %scale_out, float %{pfx}_u0)\n\
                 \x20 %{pfx}_aso1 = call float @llvm.fma.f32(float %{pfx}_a1v, float %scale_out, float %{pfx}_u1)\n\
                 \x20 %{pfx}_aso2 = call float @llvm.fma.f32(float %{pfx}_a2v, float %scale_out, float %{pfx}_u2)\n\
                 \x20 %{pfx}_aso3 = call float @llvm.fma.f32(float %{pfx}_a3v, float %scale_out, float %{pfx}_u3)\n\
                 \x20 br label %{pfx}_after_add\n\n\
                 {pfx}_after_add:\n\
                 \x20 %{pfx}_o0 = phi float [ %{pfx}_u0, %{pfx}_after_mul ], [ %{pfx}_aso0, %{pfx}_do_add ]\n\
                 \x20 %{pfx}_o1 = phi float [ %{pfx}_u1, %{pfx}_after_mul ], [ %{pfx}_aso1, %{pfx}_do_add ]\n\
                 \x20 %{pfx}_o2 = phi float [ %{pfx}_u2, %{pfx}_after_mul ], [ %{pfx}_aso2, %{pfx}_do_add ]\n\
                 \x20 %{pfx}_o3 = phi float [ %{pfx}_u3, %{pfx}_after_mul ], [ %{pfx}_aso3, %{pfx}_do_add ]\n\
                 \x20 br i1 %has_dst, label %{pfx}_wr_dst, label %{quant_lbl}\n\n\
                 {pfx}_wr_dst:\n\
                 \x20 %{pfx}_dv0 = insertelement <4 x float> poison, float %{pfx}_o0, i32 0\n\
                 \x20 %{pfx}_dv1 = insertelement <4 x float> %{pfx}_dv0, float %{pfx}_o1, i32 1\n\
                 \x20 %{pfx}_dv2 = insertelement <4 x float> %{pfx}_dv1, float %{pfx}_o2, i32 2\n\
                 \x20 %{pfx}_dv3 = insertelement <4 x float> %{pfx}_dv2, float %{pfx}_o3, i32 3\n\
                 \x20 %{pfx}_dp = getelementptr inbounds <4 x float>, ptr addrspace(1) %dst_f32_ptr, i64 {i4_64}\n\
                 \x20 store <4 x float> %{pfx}_dv3, ptr addrspace(1) %{pfx}_dp, align 4\n\
                 \x20 br label %{quant_lbl}\n\n\
                 {quant_lbl}:\n"
            );
        };
    for k in 0..8u32 {
        let base4 = k * 256;
        let blk_off = k * 32;
        let next_lbl = if k == 7 {
            "pad_chk".to_owned()
        } else {
            format!("fq{}_chk", k + 1)
        };
        let _ = write!(
            out,
            "fq{k}_chk:\n\
             \x20 %fq{k}_ib = add i32 %grp8, {blk_off}\n\
             \x20 %fq{k}_ok = icmp ult i32 %fq{k}_ib, %nb_valid\n\
             \x20 br i1 %fq{k}_ok, label %fq{k}_body, label %{next_lbl}\n\n\
             fq{k}_body:\n\
             \x20 %fq{k}_i4 = add i32 %tid, {base4}\n\
             \x20 %fq{k}_i4_64 = zext i32 %fq{k}_i4 to i64\n"
        );
        emit_scale_mul_add_vec4(
            out,
            &format!("fq{k}"),
            &format!("%all_xv_{k}"),
            &format!("%fq{k}_i4_64"),
            &format!("fq{k}_body"),
            &format!("fq{k}_quant"),
        );
        emit_vec4_q8_1_quantize_and_store_8lane(
            out,
            &format!("fq{k}q"),
            &format!("%fq{k}_o0"),
            &format!("%fq{k}_o1"),
            &format!("%fq{k}_o2"),
            &format!("%fq{k}_o3"),
            &format!("%fq{k}_ib"),
            "%sub8",
            "%is_sub0",
            "%vy_ptr",
            &next_lbl,
        );
    }
    let _ = write!(
        out,
        "slow_q_init:\n\
         \x20 %sq_has = icmp ugt i32 %nb_valid, 0\n\
         \x20 br i1 %sq_has, label %slow_q_loop, label %pad_chk\n\n\
         slow_q_loop:\n\
         \x20 %sq_b = phi i32 [ 0, %slow_q_init ], [ %sq_b_next, %slow_q_latch ]\n\
         \x20 %sq_ib = add i32 %sq_b, %grp8\n\
         \x20 %sq_ok = icmp ult i32 %sq_ib, %nb_valid\n\
         \x20 br i1 %sq_ok, label %slow_q_body, label %slow_q_latch\n\n\
         slow_q_body:\n\
         \x20 %sq_i4_0 = shl i32 %sq_ib, 3\n\
         \x20 %sq_i4 = add i32 %sq_i4_0, %sub8\n\
         \x20 %sq_i4_64 = zext i32 %sq_i4 to i64\n\
         \x20 %sq_xp = getelementptr inbounds <4 x float>, ptr addrspace(1) %x_ptr, i64 %sq_i4_64\n\
         \x20 %sq_xv = load <4 x float>, ptr addrspace(1) %sq_xp, align 4\n"
    );
    emit_scale_mul_add_vec4(
        out,
        "sqv",
        "%sq_xv",
        "%sq_i4_64",
        "slow_q_body",
        "slow_q_quant",
    );
    emit_vec4_q8_1_quantize_and_store_8lane(
        out,
        "sqq",
        "%sqv_o0",
        "%sqv_o1",
        "%sqv_o2",
        "%sqv_o3",
        "%sq_ib",
        "%sub8",
        "%is_sub0",
        "%vy_ptr",
        "slow_q_latch",
    );
    let _ = write!(
        out,
        "slow_q_latch:\n\
         \x20 %sq_b_next = add i32 %sq_b, 32\n\
         \x20 %sq_more = icmp ult i32 %sq_b_next, %nb_valid\n\
         \x20 br i1 %sq_more, label %slow_q_loop, label %pad_chk\n\n\
         pad_chk:\n\
         \x20 %need_pad = icmp ult i32 %nb_valid, %nb_total\n\
         \x20 br i1 %need_pad, label %pad_loop, label %exit\n\n\
         pad_loop:\n\
         \x20 %pb = phi i32 [ %nb_valid, %pad_chk ], [ %pb_next, %pad_latch ]\n\
         \x20 %pib = add i32 %pb, %sw_id\n\
         \x20 %pib_ok = icmp ult i32 %pib, %nb_total\n\
         \x20 %in_p9 = icmp ult i32 %sw_lane, 9\n\
         \x20 %do_pw = and i1 %pib_ok, %in_p9\n\
         \x20 br i1 %do_pw, label %wr_pad9, label %pad_latch\n\n\
         wr_pad9:\n\
         \x20 %pib9 = mul i32 %pib, 9\n\
         \x20 %pwidx = add i32 %pib9, %sw_lane\n\
         \x20 %pwidx64 = zext i32 %pwidx to i64\n\
         \x20 %pwp = getelementptr inbounds i32, ptr addrspace(1) %vy_ptr, i64 %pwidx64\n\
         \x20 store i32 0, ptr addrspace(1) %pwp, align 4\n\
         \x20 br label %pad_latch\n\n\
         pad_latch:\n\
         \x20 %pb_next = add i32 %pb, 8\n\
         \x20 %pad_more = icmp ult i32 %pb_next, %nb_total\n\
         \x20 br i1 %pad_more, label %pad_loop, label %exit\n\n\
         exit:\n\
         \x20 ret void\n\
         }}\n\n"
    );
}

fn emit_fattn_combine_q8_1_kernel(out: &mut String, attr_idx: u32) {
    let kname = GGML_FATTN_COMBINE_Q8_1_KERNEL_NAME;
    let log2e_bits = core::f32::consts::LOG2_E.to_bits() as i32;
    // Per-head multi-CU kernel: `grid = [n_heads, 1, 1]`, `block = [128, 1, 1]`, `[256 x float]` LDS.
    let _ = writeln!(
        out,
        "@{kname}.lds = internal unnamed_addr addrspace(3) global [256 x float] poison, align 16\n"
    );
    let _ = writeln!(
        out,
        "define amdgpu_kernel void @{kname}(\
         ptr addrspace(1) readonly %vkq_parts_ptr, \
         ptr addrspace(1) readonly %vkq_meta_ptr, \
         ptr addrspace(1) writeonly %dst_f32_ptr, \
         ptr addrspace(1) writeonly %vy_ptr, \
         i32 %d_head, i32 %n_heads, i32 %parallel_blocks, i32 %ne0_padded) #{attr_idx} {{"
    );
    let _ = write!(
        out,
        "entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %head = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %grp = lshr i32 %tid, 5\n\
         \x20 %lane = and i32 %tid, 31\n\
         \x20 %is_l0 = icmp eq i32 %lane, 0\n\
         \x20 %head_ok = icmp ult i32 %head, %n_heads\n\
         \x20 %pb_ok = icmp ugt i32 %parallel_blocks, 0\n\
         \x20 %run_ok = and i1 %head_ok, %pb_ok\n\
         \x20 br i1 %run_ok, label %head_init, label %exit\n\n\
         head_init:\n\
         \x20 %h_pb = mul i32 %head, %parallel_blocks\n\
         \x20 %meta_fbase = shl i32 %h_pb, 1\n\
         \x20 %p_base0 = mul i32 %h_pb, %d_head\n\
         \x20 %dst_hbase = mul i32 %head, %d_head\n\
         \x20 %has_dst = icmp ne ptr addrspace(1) %dst_f32_ptr, null\n\
         \x20 %log2e = bitcast i32 {log2e_bits} to float\n\
         \x20 %mf0_64 = zext i32 %meta_fbase to i64\n\
         \x20 %mp0 = getelementptr inbounds float, ptr addrspace(1) %vkq_meta_ptr, i64 %mf0_64\n\
         \x20 %m0x = load float, ptr addrspace(1) %mp0, align 4\n\
         \x20 %gt1 = icmp ugt i32 %parallel_blocks, 1\n\
         \x20 br i1 %gt1, label %max_loop, label %after_max\n\n\
         max_loop:\n\
         \x20 %lm = phi i32 [ 1, %head_init ], [ %lm_next, %max_loop ]\n\
         \x20 %cur_max = phi float [ %m0x, %head_init ], [ %nxt_max, %max_loop ]\n\
         \x20 %lm2 = shl i32 %lm, 1\n\
         \x20 %mfi = add i32 %meta_fbase, %lm2\n\
         \x20 %mfi64 = zext i32 %mfi to i64\n\
         \x20 %mpi = getelementptr inbounds float, ptr addrspace(1) %vkq_meta_ptr, i64 %mfi64\n\
         \x20 %mix = load float, ptr addrspace(1) %mpi, align 4\n\
         \x20 %nxt_max = call float @llvm.maxnum.f32(float %cur_max, float %mix)\n\
         \x20 %lm_next = add i32 %lm, 1\n\
         \x20 %more_m = icmp ult i32 %lm_next, %parallel_blocks\n\
         \x20 br i1 %more_m, label %max_loop, label %after_max\n\n\
         after_max:\n\
         \x20 %kqmax = phi float [ %m0x, %head_init ], [ %nxt_max, %max_loop ]\n\
         \x20 %in_d0 = icmp ult i32 %tid, %d_head\n\
         \x20 br i1 %in_d0, label %d_loop, label %c_sync\n\n\
         d_loop:\n\
         \x20 %d_idx = phi i32 [ %tid, %after_max ], [ %d_idx_next, %c_after_dst ]\n\
         \x20 %p_base = add i32 %p_base0, %d_idx\n\
         \x20 br label %sum_loop\n\n\
         sum_loop:\n\
         \x20 %ls = phi i32 [ 0, %d_loop ], [ %ls_next, %sum_loop ]\n\
         \x20 %num = phi float [ 0.0, %d_loop ], [ %num_next, %sum_loop ]\n\
         \x20 %den = phi float [ 0.0, %d_loop ], [ %den_next, %sum_loop ]\n\
         \x20 %ls2 = shl i32 %ls, 1\n\
         \x20 %sfi_x = add i32 %meta_fbase, %ls2\n\
         \x20 %sfi_y = add i32 %sfi_x, 1\n\
         \x20 %sfi_x64 = zext i32 %sfi_x to i64\n\
         \x20 %sfi_y64 = zext i32 %sfi_y to i64\n\
         \x20 %spx = getelementptr inbounds float, ptr addrspace(1) %vkq_meta_ptr, i64 %sfi_x64\n\
         \x20 %spy = getelementptr inbounds float, ptr addrspace(1) %vkq_meta_ptr, i64 %sfi_y64\n\
         \x20 %smx = load float, ptr addrspace(1) %spx, align 4\n\
         \x20 %smy = load float, ptr addrspace(1) %spy, align 4\n\
         \x20 %mdiff = fsub float %smx, %kqmax\n\
         \x20 %mdiffe = fmul float %mdiff, %log2e\n\
         \x20 %mscale = call float @llvm.exp2.f32(float %mdiffe)\n\
         \x20 %ld = mul i32 %ls, %d_head\n\
         \x20 %pidx = add i32 %p_base, %ld\n\
         \x20 %pidx64 = zext i32 %pidx to i64\n\
         \x20 %pp = getelementptr inbounds float, ptr addrspace(1) %vkq_parts_ptr, i64 %pidx64\n\
         \x20 %pv = load float, ptr addrspace(1) %pp, align 4\n\
         \x20 %num_next = call float @llvm.fma.f32(float %mscale, float %pv, float %num)\n\
         \x20 %den_next = call float @llvm.fma.f32(float %mscale, float %smy, float %den)\n\
         \x20 %ls_next = add i32 %ls, 1\n\
         \x20 %more_s = icmp ult i32 %ls_next, %parallel_blocks\n\
         \x20 br i1 %more_s, label %sum_loop, label %c_norm\n\n\
         c_norm:\n\
         \x20 %nz0 = fcmp oeq float %num_next, 0.0\n\
         \x20 %dz0 = fcmp oeq float %den_next, 0.0\n\
         \x20 %bz0 = and i1 %nz0, %dz0\n\
         \x20 %quot = fdiv float %num_next, %den_next\n\
         \x20 %cval = select i1 %bz0, float 0.0, float %quot\n\
         \x20 %lwp = getelementptr inbounds float, ptr addrspace(3) @{kname}.lds, i32 %d_idx\n\
         \x20 store float %cval, ptr addrspace(3) %lwp, align 4\n\
         \x20 br i1 %has_dst, label %c_wr_dst, label %c_after_dst\n\n\
         c_wr_dst:\n\
         \x20 %gcol = add i32 %dst_hbase, %d_idx\n\
         \x20 %gcol64 = zext i32 %gcol to i64\n\
         \x20 %cdp = getelementptr inbounds float, ptr addrspace(1) %dst_f32_ptr, i64 %gcol64\n\
         \x20 store float %cval, ptr addrspace(1) %cdp, align 4\n\
         \x20 br label %c_after_dst\n\n\
         c_after_dst:\n\
         \x20 %d_idx_next = add i32 %d_idx, 128\n\
         \x20 %more_d = icmp ult i32 %d_idx_next, %d_head\n\
         \x20 br i1 %more_d, label %d_loop, label %c_sync\n\n\
         c_sync:\n\
         \x20 fence syncscope(\"workgroup\") release\n\
         \x20 call void @llvm.amdgcn.s.barrier()\n\
         \x20 fence syncscope(\"workgroup\") acquire\n\
         \x20 %hb_cnt = lshr i32 %d_head, 5\n\
         \x20 %hb_base = mul i32 %head, %hb_cnt\n\
         \x20 %hb_gt0 = icmp ugt i32 %hb_cnt, 0\n\
         \x20 br i1 %hb_gt0, label %q_loop, label %check_pad\n\n\
         q_loop:\n\
         \x20 %qb = phi i32 [ 0, %c_sync ], [ %qb_next, %q_latch ]\n\
         \x20 %lb = add i32 %qb, %grp\n\
         \x20 %lb_ok = icmp ult i32 %lb, %hb_cnt\n\
         \x20 br i1 %lb_ok, label %q_valid, label %q_latch\n\n\
         q_valid:\n\
         \x20 %lb32 = shl i32 %lb, 5\n\
         \x20 %lcol = add i32 %lb32, %lane\n\
         \x20 %lrp = getelementptr inbounds float, ptr addrspace(3) @{kname}.lds, i32 %lcol\n\
         \x20 %v_out = load float, ptr addrspace(3) %lrp, align 4\n\
         \x20 %ib = add i32 %hb_base, %lb\n"
    );
    emit_packed_q8_1_quantize_and_store(
        out,
        "fcq",
        "%v_out",
        "%ib",
        "%lane",
        "%is_l0",
        "%vy_ptr",
        "q_latch",
    );
    let _ = write!(
        out,
        "q_latch:\n\
         \x20 %qb_next = add i32 %qb, 4\n\
         \x20 %q_more = icmp ult i32 %qb_next, %hb_cnt\n\
         \x20 br i1 %q_more, label %q_loop, label %check_pad\n\n\
         check_pad:\n\
         \x20 %is_h0 = icmp eq i32 %head, 0\n\
         \x20 %ncols = mul i32 %d_head, %n_heads\n\
         \x20 %nb_valid = lshr i32 %ncols, 5\n\
         \x20 %nb_total = lshr i32 %ne0_padded, 5\n\
         \x20 %has_pad = icmp ugt i32 %nb_total, %nb_valid\n\
         \x20 %do_pad = and i1 %is_h0, %has_pad\n\
         \x20 br i1 %do_pad, label %pad_loop, label %exit\n\n\
         pad_loop:\n\
         \x20 %pb = phi i32 [ %nb_valid, %check_pad ], [ %pb_next, %pad_latch ]\n\
         \x20 %pib = add i32 %pb, %grp\n\
         \x20 %pib_ok = icmp ult i32 %pib, %nb_total\n\
         \x20 %in_p9 = icmp ult i32 %lane, 9\n\
         \x20 %do_pw = and i1 %pib_ok, %in_p9\n\
         \x20 br i1 %do_pw, label %wr_pad9, label %pad_latch\n\n\
         wr_pad9:\n\
         \x20 %pib9 = mul i32 %pib, 9\n\
         \x20 %pwidx = add i32 %pib9, %lane\n\
         \x20 %pwidx64 = zext i32 %pwidx to i64\n\
         \x20 %pwp = getelementptr inbounds i32, ptr addrspace(1) %vy_ptr, i64 %pwidx64\n\
         \x20 store i32 0, ptr addrspace(1) %pwp, align 4\n\
         \x20 br label %pad_latch\n\n\
         pad_latch:\n\
         \x20 %pb_next = add i32 %pb, 4\n\
         \x20 %pad_more = icmp ult i32 %pb_next, %nb_total\n\
         \x20 br i1 %pad_more, label %pad_loop, label %exit\n\n\
         exit:\n\
         \x20 ret void\n\
         }}\n"
    );
}

fn emit_mmvq_glu_q8_1_kernel(
    out: &mut String,
    target: IsaTarget,
    qtype: GgmlMmQuantType,
    attr_idx: u32,
) {
    let kname = ggml_mmvq_glu_q8_1_kernel_name(qtype);
    let k_shift = qk_shift(qtype);
    let b_shift = lanes_per_block_shift(qtype);
    let step_blocks = 64 / lanes_per_block(qtype);
    let is_wave64_hw = target.native_wave_size() == 64;
    let _ = writeln!(
        out,
        "@{kname}.lds = internal unnamed_addr addrspace(3) global [32 x float] poison, align 16"
    );
    if !is_wave64_hw {
        let _ = writeln!(
            out,
            "@{kname}.lds_red = internal unnamed_addr addrspace(3) global [64 x float] poison, align 16"
        );
    }
    let _ = writeln!(
        out,
        "define amdgpu_kernel void @{kname}(\
         ptr addrspace(1) noalias readonly %vx_up_ptr, \
         ptr addrspace(1) noalias readonly %vy_in_ptr, \
         ptr addrspace(1) noalias readonly %vx_gate_ptr, \
         ptr addrspace(1) writeonly %dst_f32_ptr, \
         ptr addrspace(1) writeonly %vy_out_ptr, \
         i32 %ncols_x, i32 %stride_row_x, i32 %nrows, i32 %glu_op, float %glu_limit, i32 %ne0_padded) #{attr_idx} {{"
    );
    if qtype.qk() == 256 {
        // 4 Wave64s × 8 sequential passes × 1 compact row per pass (= 32 rows/WG) keeps live
        // VGPRs low (`<=64`) so `256`-thread WGs hit 4× CU occupancy on MI300X (`544` WGs in ~1 wave).
        let _ = write!(
            out,
            "entry:\n\
             \x20 %raw_tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
             \x20 %bid = call i32 @llvm.amdgcn.workgroup.id.x()\n\
             \x20 %wave_id = lshr i32 %raw_tid, 6\n\
             \x20 %tid = and i32 %raw_tid, 63\n\
             \x20 %is_t0 = icmp eq i32 %tid, 0\n\
             \x20 %row_base0 = shl i32 %bid, 5\n\
             \x20 %w2 = shl i32 %wave_id, 1\n\
             \x20 %srx64 = zext i32 %stride_row_x to i64\n\
             \x20 %nblocks = lshr i32 %ncols_x, {k_shift}\n\
             \x20 %b_in_step = lshr i32 %tid, {b_shift}\n\
             \x20 %nb_gt0 = icmp ugt i32 %nblocks, 0\n\
             \x20 br label %pass_loop\n\n\
             pass_loop:\n\
             \x20 %pass = phi i32 [ 0, %entry ], [ %pass_next, %pass_latch ]\n\
             \x20 %p4 = shl i32 %pass, 2\n\
             \x20 %w_local_row = add i32 %p4, %wave_id\n\
             \x20 %p_row = add i32 %row_base0, %w_local_row\n\
             \x20 %p_ok = icmp ult i32 %p_row, %nrows\n\
             \x20 %p_rs = select i1 %p_ok, i32 %p_row, i32 0\n\
             \x20 %p_r64 = zext i32 %p_rs to i64\n\
             \x20 %p_blk = mul i64 %p_r64, %srx64\n\
             \x20 %enter_k = and i1 %p_ok, %nb_gt0\n\
             \x20 br i1 %enter_k, label %pk_loop, label %pass_reduce\n\n\
             pk_loop:\n\
             \x20 %pk_b = phi i32 [ 0, %pass_loop ], [ %pk_b_next, %pk_latch ]\n\
             \x20 %pk_au = phi float [ 0.0, %pass_loop ], [ %pk_au_next, %pk_latch ]\n\
             \x20 %pk_ag = phi float [ 0.0, %pass_loop ], [ %pk_ag_next, %pk_latch ]\n\
             \x20 %pk_kbx = add i32 %pk_b, %b_in_step\n\
             \x20 %pk_ok = icmp ult i32 %pk_kbx, %nblocks\n\
             \x20 br i1 %pk_ok, label %pk_body, label %pk_latch\n\n\
             pk_body:\n"
        );
        let row_cfgs = [RowDotSpec {
            tag_suffix: "r0",
            w_ptr: "%vx_up_ptr",
            gate_ptr: Some("%vx_gate_ptr"),
            x_row_blk: "%p_blk",
            acc_in: "%pk_au",
            gate_acc_in: Some("%pk_ag"),
        }];
        let res = emit_quant_block_dot_multi(
            out,
            target,
            qtype,
            "glp0",
            "ptr addrspace(1)",
            "%vy_in_ptr",
            "%pk_kbx",
            "%tid",
            &row_cfgs,
        );
        let up_val = &res[0].0;
        let gt_val = res[0].1.as_deref().expect("gate acc emitted");
        let _ = write!(
            out,
            "  br label %pk_latch\n\n\
             pk_latch:\n\
             \x20 %pk_au_next = phi float [ %pk_au, %pk_loop ], [ {up_val}, %pk_body ]\n\
             \x20 %pk_ag_next = phi float [ %pk_ag, %pk_loop ], [ {gt_val}, %pk_body ]\n\
             \x20 %pk_b_next = add i32 %pk_b, {step_blocks}\n\
             \x20 %pk_more = icmp ult i32 %pk_b_next, %nblocks\n\
             \x20 br i1 %pk_more, label %pk_loop, label %pass_reduce\n\n\
             pass_reduce:\n\
             \x20 %p_ru = phi float [ 0.0, %pass_loop ], [ %pk_au_next, %pk_latch ]\n\
             \x20 %p_rg = phi float [ 0.0, %pass_loop ], [ %pk_ag_next, %pk_latch ]\n"
        );
        let ru = emit_intra32_swizzle_reduce(out, "g0u0", "%p_ru");
        let rg = emit_intra32_swizzle_reduce(out, "g0g0", "%p_rg");
        let (tot_u, tot_g) = if is_wave64_hw {
            let _ = write!(
                out,
                "  %p_ub = bitcast float {ru} to i32\n\
                 \x20 %p_upi = call i32 @llvm.amdgcn.ds.bpermute(i32 128, i32 %p_ub)\n\
                 \x20 %p_upf = bitcast i32 %p_upi to float\n\
                 \x20 %p_tu = fadd float {ru}, %p_upf\n\
                 \x20 %p_gb = bitcast float {rg} to i32\n\
                 \x20 %p_gpi = call i32 @llvm.amdgcn.ds.bpermute(i32 128, i32 %p_gb)\n\
                 \x20 %p_gpf = bitcast i32 %p_gpi to float\n\
                 \x20 %p_tg = fadd float {rg}, %p_gpf\n\
                 \x20 br i1 %is_t0, label %pass_wr_lds, label %pass_latch\n\n\
                 pass_wr_lds:\n"
            );
            ("%p_tu".to_owned(), "%p_tg".to_owned())
        } else {
            let _ = write!(
                out,
                "  %p_is32 = icmp eq i32 %tid, 32\n\
                 \x20 br i1 %p_is32, label %pass_red_wr, label %pass_red_sync\n\n\
                 pass_red_wr:\n\
                 \x20 %p_ridxg = add i32 %w2, 1\n\
                 \x20 %p_rwpu = getelementptr inbounds float, ptr addrspace(3) @{kname}.lds_red, i32 %w2\n\
                 \x20 %p_rwpg = getelementptr inbounds float, ptr addrspace(3) @{kname}.lds_red, i32 %p_ridxg\n\
                 \x20 store float {ru}, ptr addrspace(3) %p_rwpu, align 4\n\
                 \x20 store float {rg}, ptr addrspace(3) %p_rwpg, align 4\n\
                 \x20 br label %pass_red_sync\n\n\
                 pass_red_sync:\n\
                 \x20 fence syncscope(\"workgroup\") release\n\
                 \x20 call void @llvm.amdgcn.s.barrier()\n\
                 \x20 fence syncscope(\"workgroup\") acquire\n\
                 \x20 br i1 %is_t0, label %pass_wr_lds, label %pass_latch\n\n\
                 pass_wr_lds:\n\
                 \x20 %p_rrxg = add i32 %w2, 1\n\
                 \x20 %p_rrpu = getelementptr inbounds float, ptr addrspace(3) @{kname}.lds_red, i32 %w2\n\
                 \x20 %p_rrpg = getelementptr inbounds float, ptr addrspace(3) @{kname}.lds_red, i32 %p_rrxg\n\
                 \x20 %p_hiu = load float, ptr addrspace(3) %p_rrpu, align 4\n\
                 \x20 %p_hig = load float, ptr addrspace(3) %p_rrpg, align 4\n\
                 \x20 %p_tu = fadd float {ru}, %p_hiu\n\
                 \x20 %p_tg = fadd float {rg}, %p_hig\n"
            );
            ("%p_tu".to_owned(), "%p_tg".to_owned())
        };
        let glu_res = emit_glu_epilogue(out, "p0e0", &tot_u, &tot_g, "%glu_op", "%glu_limit");
        let _ = write!(
            out,
            "  %p_lp = getelementptr inbounds float, ptr addrspace(3) @{kname}.lds, i32 %w_local_row\n\
             \x20 store float {glu_res}, ptr addrspace(3) %p_lp, align 4\n\
             \x20 br label %pass_latch\n\n\
             pass_latch:\n\
             \x20 %pass_next = add i32 %pass, 1\n\
             \x20 %pass_more = icmp ult i32 %pass_next, 8\n\
             \x20 br i1 %pass_more, label %pass_loop, label %p0_done\n\np0_done:\n"
        );
    } else {
        let _ = write!(
            out,
            "entry:\n\
             \x20 %raw_tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
             \x20 %bid = call i32 @llvm.amdgcn.workgroup.id.x()\n\
             \x20 %wave_id = lshr i32 %raw_tid, 6\n\
             \x20 %tid = and i32 %raw_tid, 63\n\
             \x20 %is_t0 = icmp eq i32 %tid, 0\n\
             \x20 %row_base0 = shl i32 %bid, 5\n\
             \x20 %w4 = shl i32 %wave_id, 2\n\
             \x20 %w8 = shl i32 %wave_id, 3\n\
             \x20 %wrow_base = add i32 %row_base0, %w4\n\
             \x20 %srx64 = zext i32 %stride_row_x to i64\n\
             \x20 %nblocks = lshr i32 %ncols_x, {k_shift}\n\
             \x20 %b_in_step = lshr i32 %tid, {b_shift}\n\
             \x20 %wrow_ok = icmp ult i32 %wrow_base, %nrows\n\
             \x20 %nb_gt0 = icmp ugt i32 %nblocks, 0\n\
             \x20 %enter_k = and i1 %wrow_ok, %nb_gt0\n"
        );
        for r in 0..4u32 {
            let _ = write!(
                out,
                "  %p0_row{r} = add i32 %wrow_base, {r}\n\
                 \x20 %p0_ok{r} = icmp ult i32 %p0_row{r}, %nrows\n\
                 \x20 %p0_rs{r} = select i1 %p0_ok{r}, i32 %p0_row{r}, i32 0\n\
                 \x20 %p0_r64_{r} = zext i32 %p0_rs{r} to i64\n\
                 \x20 %p0_blk{r} = mul i64 %p0_r64_{r}, %srx64\n"
            );
        }
        let _ = writeln!(out, "  br i1 %enter_k, label %glp0_entry, label %p0_reduce\n");

        let row_cfgs = [
            LoopRowCfg {
                w_ptr: "%vx_up_ptr",
                gate_ptr: Some("%vx_gate_ptr"),
                x_row_blk: "%p0_blk0",
            },
            LoopRowCfg {
                w_ptr: "%vx_up_ptr",
                gate_ptr: Some("%vx_gate_ptr"),
                x_row_blk: "%p0_blk1",
            },
            LoopRowCfg {
                w_ptr: "%vx_up_ptr",
                gate_ptr: Some("%vx_gate_ptr"),
                x_row_blk: "%p0_blk2",
            },
            LoopRowCfg {
                w_ptr: "%vx_up_ptr",
                gate_ptr: Some("%vx_gate_ptr"),
                x_row_blk: "%p0_blk3",
            },
        ];
        let (lbl_end, res) = emit_unrolled_dot_subgraph(
            out,
            target,
            qtype,
            "glp0",
            "ptr addrspace(1)",
            "%vy_in_ptr",
            "%b_in_step",
            "%tid",
            "%nblocks",
            step_blocks,
            &row_cfgs,
            "p0_reduce",
        );
        let _ = writeln!(out, "p0_reduce:");
        for (r, (up_val, gt_opt)) in res.iter().enumerate() {
            let gt_val = gt_opt.as_deref().expect("gate acc emitted");
            let _ = write!(
                out,
                "  %p0_ru{r} = phi float [ 0.0, %entry ], [ {up_val}, %{lbl_end} ]\n\
                 \x20 %p0_rg{r} = phi float [ 0.0, %entry ], [ {gt_val}, %{lbl_end} ]\n"
            );
        }
        let mut r_ups = Vec::with_capacity(4);
        let mut r_gts = Vec::with_capacity(4);
        for r in 0..4usize {
            r_ups.push(emit_intra32_swizzle_reduce(
                out,
                &format!("g0u{r}"),
                &format!("%p0_ru{r}"),
            ));
            r_gts.push(emit_intra32_swizzle_reduce(
                out,
                &format!("g0g{r}"),
                &format!("%p0_rg{r}"),
            ));
        }

        let mut tot_ups = Vec::with_capacity(4);
        let mut tot_gts = Vec::with_capacity(4);
        if is_wave64_hw {
            for (r, (ru, rg)) in r_ups.iter().zip(r_gts.iter()).enumerate() {
                let _ = write!(
                    out,
                    "  %p0_ub{r} = bitcast float {ru} to i32\n\
                     \x20 %p0_upi{r} = call i32 @llvm.amdgcn.ds.bpermute(i32 128, i32 %p0_ub{r})\n\
                     \x20 %p0_upf{r} = bitcast i32 %p0_upi{r} to float\n\
                     \x20 %p0_tu{r} = fadd float {ru}, %p0_upf{r}\n\
                     \x20 %p0_gb{r} = bitcast float {rg} to i32\n\
                     \x20 %p0_gpi{r} = call i32 @llvm.amdgcn.ds.bpermute(i32 128, i32 %p0_gb{r})\n\
                     \x20 %p0_gpf{r} = bitcast i32 %p0_gpi{r} to float\n\
                     \x20 %p0_tg{r} = fadd float {rg}, %p0_gpf{r}\n"
                );
                tot_ups.push(format!("%p0_tu{r}"));
                tot_gts.push(format!("%p0_tg{r}"));
            }
            let _ = write!(
                out,
                "  br i1 %is_t0, label %p0_wr_lds, label %p0_done\n\n\
                 p0_wr_lds:\n"
            );
        } else {
            let _ = write!(
                out,
                "  %p0_is32 = icmp eq i32 %tid, 32\n\
                 \x20 br i1 %p0_is32, label %p0_red_wr, label %p0_red_sync\n\n\
                 p0_red_wr:\n"
            );
            for r in 0..4usize {
                let off_u = r;
                let off_g = 4 + r;
                let _ = write!(
                    out,
                    "  %p0_ridxu{r} = add i32 %w8, {off_u}\n\
                     \x20 %p0_ridxg{r} = add i32 %w8, {off_g}\n\
                     \x20 %p0_rwpu{r} = getelementptr inbounds float, ptr addrspace(3) @{kname}.lds_red, i32 %p0_ridxu{r}\n\
                     \x20 %p0_rwpg{r} = getelementptr inbounds float, ptr addrspace(3) @{kname}.lds_red, i32 %p0_ridxg{r}\n\
                     \x20 store float {}, ptr addrspace(3) %p0_rwpu{r}, align 4\n\
                     \x20 store float {}, ptr addrspace(3) %p0_rwpg{r}, align 4\n",
                    r_ups[r], r_gts[r]
                );
            }
            let _ = write!(
                out,
                "  br label %p0_red_sync\n\n\
                 p0_red_sync:\n\
                 \x20 fence syncscope(\"workgroup\") release\n\
                 \x20 call void @llvm.amdgcn.s.barrier()\n\
                 \x20 fence syncscope(\"workgroup\") acquire\n\
                 \x20 br i1 %is_t0, label %p0_wr_lds, label %p0_done\n\n\
                 p0_wr_lds:\n"
            );
            for r in 0..4usize {
                let off_u = r;
                let off_g = 4 + r;
                let _ = write!(
                    out,
                    "  %p0_rrxu{r} = add i32 %w8, {off_u}\n\
                     \x20 %p0_rrxg{r} = add i32 %w8, {off_g}\n\
                     \x20 %p0_rrpu{r} = getelementptr inbounds float, ptr addrspace(3) @{kname}.lds_red, i32 %p0_rrxu{r}\n\
                     \x20 %p0_rrpg{r} = getelementptr inbounds float, ptr addrspace(3) @{kname}.lds_red, i32 %p0_rrxg{r}\n\
                     \x20 %p0_hiu{r} = load float, ptr addrspace(3) %p0_rrpu{r}, align 4\n\
                     \x20 %p0_hig{r} = load float, ptr addrspace(3) %p0_rrpg{r}, align 4\n\
                     \x20 %p0_tu{r} = fadd float {}, %p0_hiu{r}\n\
                     \x20 %p0_tg{r} = fadd float {}, %p0_hig{r}\n",
                    r_ups[r], r_gts[r]
                );
                tot_ups.push(format!("%p0_tu{r}"));
                tot_gts.push(format!("%p0_tg{r}"));
            }
        }

        for r in 0..4usize {
            let glu_res = emit_glu_epilogue(
                out,
                &format!("p0e{r}"),
                &tot_ups[r],
                &tot_gts[r],
                "%glu_op",
                "%glu_limit",
            );
            let _ = write!(
                out,
                "  %p0_li{r} = add i32 %w4, {r}\n\
                 \x20 %p0_lp{r} = getelementptr inbounds float, ptr addrspace(3) @{kname}.lds, i32 %p0_li{r}\n\
                 \x20 store float {glu_res}, ptr addrspace(3) %p0_lp{r}, align 4\n"
            );
        }
        let _ = write!(out, "  br label %p0_done\n\np0_done:\n");
    }

    let _ = write!(
        out,
        "  fence syncscope(\"workgroup\") release\n\
         \x20 call void @llvm.amdgcn.s.barrier()\n\
         \x20 fence syncscope(\"workgroup\") acquire\n\
         \x20 %is_w0_lo = icmp ult i32 %raw_tid, 32\n\
         \x20 br i1 %is_w0_lo, label %quant_q8, label %exit\n\n\
         quant_q8:\n\
         \x20 %q_lrp = getelementptr inbounds float, ptr addrspace(3) @{kname}.lds, i32 %raw_tid\n\
         \x20 %q_vraw = load float, ptr addrspace(3) %q_lrp, align 4\n\
         \x20 %q_gcol = add i32 %row_base0, %raw_tid\n\
         \x20 %q_inrow = icmp ult i32 %q_gcol, %nrows\n\
         \x20 %q_has_dst = icmp ne ptr addrspace(1) %dst_f32_ptr, null\n\
         \x20 %q_wr_dst = and i1 %q_inrow, %q_has_dst\n\
         \x20 br i1 %q_wr_dst, label %do_dst, label %after_dst\n\n\
         do_dst:\n\
         \x20 %q_gcol64 = zext i32 %q_gcol to i64\n\
         \x20 %q_dp = getelementptr inbounds float, ptr addrspace(1) %dst_f32_ptr, i64 %q_gcol64\n\
         \x20 store float %q_vraw, ptr addrspace(1) %q_dp, align 4\n\
         \x20 br label %after_dst\n\n\
         after_dst:\n\
         \x20 %q_v = select i1 %q_inrow, float %q_vraw, float 0.0\n\
         \x20 %q_is_l0 = icmp eq i32 %raw_tid, 0\n"
    );
    emit_packed_q8_1_quantize_and_store(
        out,
        "gluq",
        "%q_v",
        "%bid",
        "%raw_tid",
        "%q_is_l0",
        "%vy_out_ptr",
        "check_pad",
    );
    let _ = write!(
        out,
        "check_pad:\n\
         \x20 %is_b0 = icmp eq i32 %bid, 0\n\
         \x20 %nb_valid = lshr i32 %nrows, 5\n\
         \x20 %nb_total = lshr i32 %ne0_padded, 5\n\
         \x20 %has_pad = icmp ugt i32 %nb_total, %nb_valid\n\
         \x20 %do_pad = and i1 %is_b0, %has_pad\n\
         \x20 br i1 %do_pad, label %pad_loop, label %exit\n\n\
         pad_loop:\n\
         \x20 %pb = phi i32 [ %nb_valid, %check_pad ], [ %pb_next, %pad_next ]\n\
         \x20 %in_p9 = icmp ult i32 %raw_tid, 9\n\
         \x20 br i1 %in_p9, label %wr_pad9, label %pad_next\n\n\
         wr_pad9:\n\
         \x20 %pb9 = mul i32 %pb, 9\n\
         \x20 %pwidx = add i32 %pb9, %raw_tid\n\
         \x20 %pwidx64 = zext i32 %pwidx to i64\n\
         \x20 %pwp = getelementptr inbounds i32, ptr addrspace(1) %vy_out_ptr, i64 %pwidx64\n\
         \x20 store i32 0, ptr addrspace(1) %pwp, align 4\n\
         \x20 br label %pad_next\n\n\
         pad_next:\n\
         \x20 %pb_next = add i32 %pb, 1\n\
         \x20 %pad_more = icmp ult i32 %pb_next, %nb_total\n\
         \x20 br i1 %pad_more, label %pad_loop, label %exit\n\n\
         exit:\n\
         \x20 ret void\n\
         }}\n\n"
    );
}

fn f64_hex(v: f64) -> String {
    format!("0x{:016X}", v.to_bits())
}

fn emit_rope_cos_sin_f64(
    out: &mut String,
    pfx: &str,
    pos_f64: &str,
    ts_f64: &str,
    pair_idx: &str,
) -> (String, String) {
    let mut acc = "1.0".to_owned();
    let mut base = ts_f64.to_owned();
    for bit in 0..8 {
        let mask = 1u32 << bit;
        let _ = write!(
            out,
            "  %{pfx}_m{bit} = and i32 {pair_idx}, {mask}\n\
             \x20 %{pfx}_on{bit} = icmp ne i32 %{pfx}_m{bit}, 0\n\
             \x20 %{pfx}_am{bit} = fmul double {acc}, {base}\n\
             \x20 %{pfx}_acc{bit} = select i1 %{pfx}_on{bit}, double %{pfx}_am{bit}, double {acc}\n"
        );
        acc = format!("%{pfx}_acc{bit}");
        if bit < 7 {
            let _ = writeln!(out, "  %{pfx}_base{bit} = fmul double {base}, {base}");
            base = format!("%{pfx}_base{bit}");
        }
    }

    let inv_pi_2 = f64_hex(2.0_f64 / std::f64::consts::PI);
    let neg_pi_2_hi = f64_hex(-std::f64::consts::FRAC_PI_2);
    let neg_pi_2_lo = f64_hex(-6.123_233_995_736_766e-17_f64);
    let s9 = f64_hex(1.0_f64 / 362_880.0_f64);
    let s7 = f64_hex(-1.0_f64 / 5_040.0_f64);
    let s5 = f64_hex(1.0_f64 / 120.0_f64);
    let s3 = f64_hex(-1.0_f64 / 6.0_f64);
    let c8 = f64_hex(1.0_f64 / 40_320.0_f64);
    let c6 = f64_hex(-1.0_f64 / 720.0_f64);
    let c4 = f64_hex(1.0_f64 / 24.0_f64);
    let c2 = f64_hex(-0.5_f64);

    let _ = write!(
        out,
        "  %{pfx}_th = fmul double {pos_f64}, {acc}\n\
         \x20 %{pfx}_karg = fmul double %{pfx}_th, {inv_pi_2}\n\
         \x20 %{pfx}_k = call double @llvm.rint.f64(double %{pfx}_karg)\n\
         \x20 %{pfx}_r0 = call double @llvm.fma.f64(double %{pfx}_k, double {neg_pi_2_hi}, double %{pfx}_th)\n\
         \x20 %{pfx}_r = call double @llvm.fma.f64(double %{pfx}_k, double {neg_pi_2_lo}, double %{pfx}_r0)\n\
         \x20 %{pfx}_r2 = fmul double %{pfx}_r, %{pfx}_r\n\
         \x20 %{pfx}_r3 = fmul double %{pfx}_r2, %{pfx}_r\n\
         \x20 %{pfx}_sp1 = call double @llvm.fma.f64(double %{pfx}_r2, double {s9}, double {s7})\n\
         \x20 %{pfx}_sp2 = call double @llvm.fma.f64(double %{pfx}_r2, double %{pfx}_sp1, double {s5})\n\
         \x20 %{pfx}_sp3 = call double @llvm.fma.f64(double %{pfx}_r2, double %{pfx}_sp2, double {s3})\n\
         \x20 %{pfx}_sin_r = call double @llvm.fma.f64(double %{pfx}_r3, double %{pfx}_sp3, double %{pfx}_r)\n\
         \x20 %{pfx}_cp1 = call double @llvm.fma.f64(double %{pfx}_r2, double {c8}, double {c6})\n\
         \x20 %{pfx}_cp2 = call double @llvm.fma.f64(double %{pfx}_r2, double %{pfx}_cp1, double {c4})\n\
         \x20 %{pfx}_cp3 = call double @llvm.fma.f64(double %{pfx}_r2, double %{pfx}_cp2, double {c2})\n\
         \x20 %{pfx}_cos_r = call double @llvm.fma.f64(double %{pfx}_r2, double %{pfx}_cp3, double 1.0)\n\
         \x20 %{pfx}_ki = fptosi double %{pfx}_k to i32\n\
         \x20 %{pfx}_qbit0 = and i32 %{pfx}_ki, 1\n\
         \x20 %{pfx}_qodd = icmp ne i32 %{pfx}_qbit0, 0\n\
         \x20 %{pfx}_cabs = select i1 %{pfx}_qodd, double %{pfx}_sin_r, double %{pfx}_cos_r\n\
         \x20 %{pfx}_sabs = select i1 %{pfx}_qodd, double %{pfx}_cos_r, double %{pfx}_sin_r\n\
         \x20 %{pfx}_ki1 = add i32 %{pfx}_ki, 1\n\
         \x20 %{pfx}_ncb = and i32 %{pfx}_ki1, 2\n\
         \x20 %{pfx}_negc = icmp ne i32 %{pfx}_ncb, 0\n\
         \x20 %{pfx}_nsb = and i32 %{pfx}_ki, 2\n\
         \x20 %{pfx}_negs = icmp ne i32 %{pfx}_nsb, 0\n\
         \x20 %{pfx}_cneg = fneg double %{pfx}_cabs\n\
         \x20 %{pfx}_sneg = fneg double %{pfx}_sabs\n\
         \x20 %{pfx}_c64 = select i1 %{pfx}_negc, double %{pfx}_cneg, double %{pfx}_cabs\n\
         \x20 %{pfx}_s64 = select i1 %{pfx}_negs, double %{pfx}_sneg, double %{pfx}_sabs\n\
         \x20 %{pfx}_c32 = fptrunc double %{pfx}_c64 to float\n\
         \x20 %{pfx}_s32 = fptrunc double %{pfx}_s64 to float\n"
    );
    (format!("%{pfx}_c32"), format!("%{pfx}_s32"))
}

fn emit_rope_qk_set_rows_v_kernel(out: &mut String, attr_idx: u32) {
    let kname = GGML_ROPE_QK_SET_ROWS_V_KERNEL_NAME;
    let _ = writeln!(
        out,
        "define amdgpu_kernel void @{kname}(\
         ptr addrspace(1) noalias readonly %q_src_ptr, \
         ptr addrspace(1) writeonly %q_dst_ptr, \
         ptr addrspace(1) noalias readonly %k_src_ptr, \
         ptr addrspace(1) writeonly %k_dst_ptr, \
         ptr addrspace(1) noalias readonly %v_src_ptr, \
         ptr addrspace(1) writeonly %v_dst_ptr, \
         ptr addrspace(1) readonly %pos_ptr, \
         ptr addrspace(1) readonly %k_row_idx_ptr, \
         ptr addrspace(1) readonly %v_row_idx_ptr, \
         i32 %d_head, i32 %n_heads_q, i32 %n_heads_k, \
         i32 %q_s01, i32 %q_s1, i32 %k_s01, i32 %k_s1, i32 %k_set_rows_stride, \
         i32 %v_ne_total, i32 %v_s1, float %theta_scale) #{attr_idx} {{"
    );
    let _ = write!(
        out,
        "entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %bid = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %half_d = lshr i32 %d_head, 1\n\
         \x20 %is_q = icmp ult i32 %bid, %n_heads_q\n\
         \x20 br i1 %is_q, label %do_q, label %chk_k\n\n\
         do_q:\n\
         \x20 %q_in0 = icmp ult i32 %tid, %half_d\n\
         \x20 br i1 %q_in0, label %q_prep, label %exit\n\n\
         q_prep:\n\
         \x20 %qp_i = load i32, ptr addrspace(1) %pos_ptr, align 4\n\
         \x20 %qp_f64 = sitofp i32 %qp_i to double\n\
         \x20 %qts_f64 = fpext float %theta_scale to double\n\
         \x20 %q_sbase = mul i32 %bid, %q_s01\n\
         \x20 %q_dbase = mul i32 %bid, %q_s1\n\
         \x20 br label %q_loop\n\n\
         q_loop:\n\
         \x20 %qp = phi i32 [ %tid, %q_prep ], [ %qp_next, %q_loop ]\n"
    );
    let (q_c, q_s) = emit_rope_cos_sin_f64(out, "qcs", "%qp_f64", "%qts_f64", "%qp");
    let _ = write!(
        out,
        "  %q_si0 = add i32 %q_sbase, %qp\n\
         \x20 %q_si1 = add i32 %q_si0, %half_d\n\
         \x20 %q_si0_64 = zext i32 %q_si0 to i64\n\
         \x20 %q_si1_64 = zext i32 %q_si1 to i64\n\
         \x20 %q_sp0 = getelementptr inbounds float, ptr addrspace(1) %q_src_ptr, i64 %q_si0_64\n\
         \x20 %q_sp1 = getelementptr inbounds float, ptr addrspace(1) %q_src_ptr, i64 %q_si1_64\n\
         \x20 %q_x0 = load float, ptr addrspace(1) %q_sp0, align 4\n\
         \x20 %q_x1 = load float, ptr addrspace(1) %q_sp1, align 4\n\
         \x20 %q_nsx1 = fmul float %q_x1, {q_s}\n\
         \x20 %q_xc0 = fmul float %q_x0, {q_c}\n\
         \x20 %q_y0 = fsub float %q_xc0, %q_nsx1\n\
         \x20 %q_sx0 = fmul float %q_x0, {q_s}\n\
         \x20 %q_y1 = call float @llvm.fma.f32(float %q_x1, float {q_c}, float %q_sx0)\n\
         \x20 %q_di0 = add i32 %q_dbase, %qp\n\
         \x20 %q_di1 = add i32 %q_di0, %half_d\n\
         \x20 %q_di0_64 = zext i32 %q_di0 to i64\n\
         \x20 %q_di1_64 = zext i32 %q_di1 to i64\n\
         \x20 %q_dp0 = getelementptr inbounds float, ptr addrspace(1) %q_dst_ptr, i64 %q_di0_64\n\
         \x20 %q_dp1 = getelementptr inbounds float, ptr addrspace(1) %q_dst_ptr, i64 %q_di1_64\n\
         \x20 store float %q_y0, ptr addrspace(1) %q_dp0, align 4\n\
         \x20 store float %q_y1, ptr addrspace(1) %q_dp1, align 4\n\
         \x20 %qp_next = add i32 %qp, 64\n\
         \x20 %q_more = icmp ult i32 %qp_next, %half_d\n\
         \x20 br i1 %q_more, label %q_loop, label %exit\n\n\
         chk_k:\n\
         \x20 %hk = sub i32 %bid, %n_heads_q\n\
         \x20 %is_k = icmp ult i32 %hk, %n_heads_k\n\
         \x20 br i1 %is_k, label %do_k, label %chk_v\n\n\
         do_k:\n\
         \x20 %k_in0 = icmp ult i32 %tid, %half_d\n\
         \x20 br i1 %k_in0, label %k_prep, label %exit\n\n\
         k_prep:\n\
         \x20 %kp_i = load i32, ptr addrspace(1) %pos_ptr, align 4\n\
         \x20 %kp_f64 = sitofp i32 %kp_i to double\n\
         \x20 %kts_f64 = fpext float %theta_scale to double\n\
         \x20 %k_row = load i64, ptr addrspace(1) %k_row_idx_ptr, align 8\n\
         \x20 %k_stride64 = zext i32 %k_set_rows_stride to i64\n\
         \x20 %k_rbase = mul i64 %k_row, %k_stride64\n\
         \x20 %k_hs1 = mul i32 %hk, %k_s1\n\
         \x20 %k_hs1_64 = zext i32 %k_hs1 to i64\n\
         \x20 %k_dbase = add i64 %k_rbase, %k_hs1_64\n\
         \x20 %k_sbase = mul i32 %hk, %k_s01\n\
         \x20 %half_d64 = zext i32 %half_d to i64\n\
         \x20 br label %k_loop\n\n\
         k_loop:\n\
         \x20 %kp = phi i32 [ %tid, %k_prep ], [ %kp_next, %k_loop ]\n"
    );
    let (k_c, k_s) = emit_rope_cos_sin_f64(out, "kcs", "%kp_f64", "%kts_f64", "%kp");
    let _ = write!(
        out,
        "  %k_si0 = add i32 %k_sbase, %kp\n\
         \x20 %k_si1 = add i32 %k_si0, %half_d\n\
         \x20 %k_si0_64 = zext i32 %k_si0 to i64\n\
         \x20 %k_si1_64 = zext i32 %k_si1 to i64\n\
         \x20 %k_sp0 = getelementptr inbounds float, ptr addrspace(1) %k_src_ptr, i64 %k_si0_64\n\
         \x20 %k_sp1 = getelementptr inbounds float, ptr addrspace(1) %k_src_ptr, i64 %k_si1_64\n\
         \x20 %k_x0 = load float, ptr addrspace(1) %k_sp0, align 4\n\
         \x20 %k_x1 = load float, ptr addrspace(1) %k_sp1, align 4\n\
         \x20 %k_nsx1 = fmul float %k_x1, {k_s}\n\
         \x20 %k_xc0 = fmul float %k_x0, {k_c}\n\
         \x20 %k_y0 = fsub float %k_xc0, %k_nsx1\n\
         \x20 %k_sx0 = fmul float %k_x0, {k_s}\n\
         \x20 %k_y1 = call float @llvm.fma.f32(float %k_x1, float {k_c}, float %k_sx0)\n\
         \x20 %k_h0 = fptrunc float %k_y0 to half\n\
         \x20 %k_h1 = fptrunc float %k_y1 to half\n\
         \x20 %kp64 = zext i32 %kp to i64\n\
         \x20 %k_di0 = add i64 %k_dbase, %kp64\n\
         \x20 %k_di1 = add i64 %k_di0, %half_d64\n\
         \x20 %k_dp0 = getelementptr inbounds half, ptr addrspace(1) %k_dst_ptr, i64 %k_di0\n\
         \x20 %k_dp1 = getelementptr inbounds half, ptr addrspace(1) %k_dst_ptr, i64 %k_di1\n\
         \x20 store half %k_h0, ptr addrspace(1) %k_dp0, align 2\n\
         \x20 store half %k_h1, ptr addrspace(1) %k_dp1, align 2\n\
         \x20 %kp_next = add i32 %kp, 64\n\
         \x20 %k_more = icmp ult i32 %kp_next, %half_d\n\
         \x20 br i1 %k_more, label %k_loop, label %exit\n\n\
         chk_v:\n\
         \x20 %is_v = icmp eq i32 %hk, %n_heads_k\n\
         \x20 %v_ok = icmp ult i32 %tid, %v_ne_total\n\
         \x20 %do_v = and i1 %is_v, %v_ok\n\
         \x20 br i1 %do_v, label %v_prep, label %exit\n\n\
         v_prep:\n\
         \x20 %v_row = load i64, ptr addrspace(1) %v_row_idx_ptr, align 8\n\
         \x20 %v_s1_64 = zext i32 %v_s1 to i64\n\
         \x20 %v_dbase = mul i64 %v_row, %v_s1_64\n\
         \x20 br label %v_loop\n\n\
         v_loop:\n\
         \x20 %vi = phi i32 [ %tid, %v_prep ], [ %vi_next, %v_loop ]\n\
         \x20 %vi64 = zext i32 %vi to i64\n\
         \x20 %v_sp = getelementptr inbounds float, ptr addrspace(1) %v_src_ptr, i64 %vi64\n\
         \x20 %v_vf = load float, ptr addrspace(1) %v_sp, align 4\n\
         \x20 %v_vh = fptrunc float %v_vf to half\n\
         \x20 %v_di = add i64 %v_dbase, %vi64\n\
         \x20 %v_dp = getelementptr inbounds half, ptr addrspace(1) %v_dst_ptr, i64 %v_di\n\
         \x20 store half %v_vh, ptr addrspace(1) %v_dp, align 2\n\
         \x20 %vi_next = add i32 %vi, 64\n\
         \x20 %v_more = icmp ult i32 %vi_next, %v_ne_total\n\
         \x20 br i1 %v_more, label %v_loop, label %exit\n\n\
         exit:\n\
         \x20 ret void\n\
         }}\n"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::validate_llvm_ir;

    #[test]
    fn q4_gemv_and_ggml_mmvq_llvm_ir_validates_across_cdna_and_rdna() {
        for target in [
            IsaTarget::Gfx942,
            IsaTarget::Gfx1030,
            IsaTarget::Gfx1100,
            IsaTarget::Gfx1103,
            IsaTarget::Gfx1151,
            IsaTarget::Gfx1200,
            IsaTarget::Gfx1201,
        ] {
            let ir = emit_q4_gemv_module_llvm_ir(target);
            assert!(ir.contains("define amdgpu_kernel void @amda_q4_gemv_f32("));
            assert!(
                !ir.contains("load i32, ptr addrspace(1) %q_ptr, align 2"),
                "amda_q4_gemv_f32 must not emit unaligned align-2 i32 load on {target}"
            );
            assert!(ir.contains("q_load_odd:") && ir.contains("q_load_even:"));
            assert!(
                !ir.contains("_qlv16 = load <4 x i16>") && !ir.contains("_qhv16 = load <4 x i16>"),
                "q6_k must not emit unaligned <4 x i16> align-2 loads on {target}"
            );
            assert_eq!(
                ir.contains("-unaligned-access-mode"),
                target == IsaTarget::Gfx1030,
                "expected -unaligned-access-mode only on gfx1030, got mismatch for {target}"
            );
            assert_eq!(
                ir.contains("\"amdgpu-waves-per-eu\"=\"4,4\""),
                target.is_cdna(),
                "expected W256 waves-per-eu=4,4 only on CDNA, got mismatch for {target}"
            );
            assert_eq!(
                ir.contains("\"amdgpu-waves-per-eu\"=\"6,8\""),
                target.is_cdna(),
                "expected QKV3 W256 waves-per-eu=6,8 only on CDNA, got mismatch for {target}"
            );
            for width in MmvqWaveWidth::ALL {
                for qtype in GgmlMmQuantType::ALL {
                    let s_name = ggml_mmvq_kernel_name(width, qtype);
                    let q_name = ggml_mmvq_qkv3_kernel_name(width, qtype);
                    assert!(
                        ir.contains(&format!("define amdgpu_kernel void @{s_name}(")),
                        "missing {s_name} in {target} IR"
                    );
                    if width == MmvqWaveWidth::W256 {
                        let expected_attr =
                            if qtype.qk() == 256 && !(target.is_cdna() && qtype == GgmlMmQuantType::Q5K) {
                                ") #8 {"
                            } else {
                                ") #5 {"
                            };
                        let def_start = ir.find(&format!("define amdgpu_kernel void @{s_name}(")).unwrap();
                        let def_line_end = ir[def_start..].find('\n').unwrap() + def_start;
                        assert!(
                            ir[def_start..def_line_end].contains(expected_attr),
                            "expected {s_name} to use {expected_attr} on {target}"
                        );
                    }
                    assert!(
                        ir.contains(&format!("define amdgpu_kernel void @{q_name}(")),
                        "missing {q_name} in {target} IR"
                    );
                }
            }
            if uses_sudot4(target) {
                assert!(ir.contains("@llvm.amdgcn.sudot4("));
            } else {
                assert!(ir.contains("@llvm.amdgcn.sdot4("));
            }
            validate_llvm_ir(&ir).unwrap_or_else(|e| panic!("{target} LLVM IR failed validation: {e}"));
        }
    }

    #[test]
    fn ggml_mmvq_symbol_parser_and_decoder_verify_b5062_and_master_abis() {
        // 1. `llama.cpp` b5062 7-arg ABI (`40 B`)
        let v1_name = "_Z13mul_mat_vec_qIL9ggml_type2ELi1EEPKvS1_Pfiiii";
        let v1_meta = KernelMetadata {
            name: v1_name.to_owned(),
            symbol: format!("{v1_name}.kd"),
            kernarg_segment_size: 40,
            group_segment_fixed_size: 0,
            private_segment_fixed_size: 0,
            wavefront_size: 64,
            max_flat_workgroup_size: 128,
            args: vec![
                ptr_arg("vx", 0),
                ptr_arg("vy", 8),
                ptr_arg("dst", 16),
                val32_arg("ncols_x", 24),
                val32_arg("nrows_x", 28),
                val32_arg("nrows_y", 32),
                val32_arg("nrows_dst", 36),
            ],
        };
        let parsed_v1 = parse_ggml_mmvq_symbol(v1_name, &v1_meta).expect("v1 must match");
        assert_eq!(parsed_v1.qtype, GgmlMmQuantType::Q4_0);
        assert_eq!(parsed_v1.abi, GgmlMmvqAbi::V1B5062);

        let mut v1_ka = [0u8; 40];
        v1_ka[0..8].copy_from_slice(&0x1000u64.to_le_bytes());
        v1_ka[8..16].copy_from_slice(&0x2000u64.to_le_bytes());
        v1_ka[16..24].copy_from_slice(&0x3000u64.to_le_bytes());
        v1_ka[24..28].copy_from_slice(&896u32.to_le_bytes());
        v1_ka[28..32].copy_from_slice(&896u32.to_le_bytes());
        v1_ka[32..36].copy_from_slice(&896u32.to_le_bytes());
        v1_ka[36..40].copy_from_slice(&896u32.to_le_bytes());
        let dec_v1 =
            decode_ggml_mmvq_launch(parsed_v1, &v1_meta, [896, 1, 1], [32, 2, 1], &v1_ka)
                .expect("decode v1");
        assert_eq!(dec_v1.width, MmvqWaveWidth::W64);
        assert_eq!(dec_v1.grid_dim, [896, 1, 1]);
        assert_eq!(dec_v1.block_dim, [64, 1, 1]);
        assert!(dec_v1.is_simple_1d);

        // Use a real decoded payload so geometry changes cannot silently
        // modify the kernel ABI. Other targets and quantizations stay on W64.
        let mut q8 = parsed_v1;
        q8.qtype = GgmlMmQuantType::Q8_0;
        for (k, rows, use_four_rows) in [
            (1024u32, 1024u32, true),
            (2048, 1024, true),
            (2560, 1024, true),
            (3072, 1024, true),
            (2528, 1024, false),
            (2592, 1024, false),
            (2560, 1023, false),
            (2560, 1025, false),
            (2560, 4096, false),
            (1024, 2048, false),
            (512, 1024, false),
            (1024, 1023, false),
            (1024, 1025, false),
            (4096, 1024, false),
        ] {
            for (offset, value) in [(24, k), (28, rows), (32, k), (36, rows)] {
                v1_ka[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
            }
            let decode = |parsed| decode_ggml_mmvq_launch(
                parsed, &v1_meta, [rows, 1, 1], [32, 2, 1], &v1_ka,
            ).unwrap();
            let original = decode(q8);
            let gfx12 = original.clone().for_target(IsaTarget::Gfx1201);
            if use_four_rows {
                assert_eq!(gfx12.width, MmvqWaveWidth::W256);
                assert_eq!(gfx12.block_dim, [128, 1, 1]);
                assert_eq!(gfx12.grid_dim, [rows / 4, 1, 1]);
                assert_eq!(gfx12.kernarg, original.kernarg);
            } else {
                assert_eq!(gfx12, original);
            }
            assert_eq!(original.clone().for_target(IsaTarget::Gfx942), original);
            assert_eq!(original.clone().for_target(IsaTarget::Gfx1200), original);
            assert_eq!(decode(parsed_v1).for_target(IsaTarget::Gfx1201), decode(parsed_v1));
            let mut routed = original;
            routed.is_simple_1d = false;
            assert_eq!(routed.clone().for_target(IsaTarget::Gfx1201), routed);
        }

        // Reject `ncols_dst == 2` (`ELi2E`) cleanly!
        let ncols2_name = "_Z13mul_mat_vec_qIL9ggml_type2ELi2EEPKvS1_Pfiiii";
        assert!(parse_ggml_mmvq_symbol(ncols2_name, &v1_meta).is_none());

        // 2. `llama.cpp` master 19-arg ABI with `has_fusion = true, small_k = true` on `Q6_K` (`14`)
        let v2_name = "_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb1ELb1ELb0EEvPKvS1_PKi31ggml_cuda_mm_fusion_args_devicePfjjjj";
        let struct_arg = |nm: &str, off: u32, sz: u32| KernelArgMetadata {
            name: nm.to_owned(),
            offset: off,
            size: sz,
            value_kind: ValueKind::ByValue,
        };
        let v2_meta = KernelMetadata {
            name: v2_name.to_owned(),
            symbol: format!("{v2_name}.kd"),
            kernarg_segment_size: 200,
            group_segment_fixed_size: 0,
            private_segment_fixed_size: 0,
            wavefront_size: 64,
            max_flat_workgroup_size: 128,
            args: vec![
                ptr_arg("vx", 0),
                ptr_arg("vy", 8),
                ptr_arg("ids", 16),
                struct_arg("fusion", 24, 80),
                ptr_arg("dst", 104),
                val32_arg("ncols_x", 112),
                struct_arg("nchannels_y", 116, 12),
                val32_arg("stride_row_x", 128),
                val32_arg("stride_col_y", 132),
                val32_arg("stride_col_dst", 136),
                struct_arg("channel_ratio", 140, 12),
                val32_arg("stride_channel_x", 152),
                val32_arg("stride_channel_y", 156),
                val32_arg("stride_channel_dst", 160),
                struct_arg("sample_ratio", 164, 12),
                val32_arg("stride_sample_x", 176),
                val32_arg("stride_sample_y", 180),
                val32_arg("stride_sample_dst", 184),
                val32_arg("ids_stride", 188),
            ],
        };
        let parsed_v2 = parse_ggml_mmvq_symbol(v2_name, &v2_meta).expect("v2 must match");
        assert_eq!(parsed_v2.qtype, GgmlMmQuantType::Q6K);
        assert_eq!(
            parsed_v2.abi,
            GgmlMmvqAbi::V2Master {
                has_fusion: true,
                small_k: true,
            }
        );

        let mut v2_ka = [0u8; 200];
        v2_ka[0..8].copy_from_slice(&0xA000u64.to_le_bytes()); // vx
        v2_ka[8..16].copy_from_slice(&0xB000u64.to_le_bytes()); // vy
        v2_ka[24..32].copy_from_slice(&0xC000u64.to_le_bytes()); // fusion.x_bias
        v2_ka[32..40].copy_from_slice(&0xD000u64.to_le_bytes()); // fusion.gate
        v2_ka[64..68].copy_from_slice(&2u32.to_le_bytes()); // fusion.glu_op = SWIGLU
        v2_ka[104..112].copy_from_slice(&0xE000u64.to_le_bytes()); // dst
        v2_ka[112..116].copy_from_slice(&3584u32.to_le_bytes()); // ncols_x
        v2_ka[128..132].copy_from_slice(&14u32.to_le_bytes()); // stride_row_x = 3584/256
        v2_ka[136..140].copy_from_slice(&18944u32.to_le_bytes()); // stride_col_dst = nrows_dst
        v2_ka[148..152].copy_from_slice(&1u32.to_le_bytes()); // channel_ratio.z
        v2_ka[172..176].copy_from_slice(&1u32.to_le_bytes()); // sample_ratio.z
        let dec_v2 =
            decode_ggml_mmvq_launch(parsed_v2, &v2_meta, [4736, 1, 1], [32, 4, 1], &v2_ka)
                .expect("decode v2");
        assert_eq!(dec_v2.width, MmvqWaveWidth::W256);
        assert_eq!(dec_v2.nrows_dst, 18944);
        assert_eq!(dec_v2.grid_dim, [4736, 1, 1]);
        assert_eq!(dec_v2.block_dim, [128, 1, 1]);
        assert_eq!(dec_v2.gate_ptr, 0xD000);
        assert_eq!(dec_v2.glu_op, 2);
        assert!(!dec_v2.is_simple_1d);
        assert_eq!(MmvqWaveWidth::select_for_ncols(18944), MmvqWaveWidth::W256);

        // 3. `llama.cpp` e1d0e16 20-arg ABI (`type_dst` at arg[5]) on `Q4_0` (`2`)
        let v3_name = "_Z13mul_mat_vec_qIL9ggml_type2ELi1ELb1ELb1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePvS0_j5uint3jjjS7_jjjS7_jjjj";
        let v3_meta = KernelMetadata {
            name: v3_name.to_owned(),
            symbol: format!("{v3_name}.kd"),
            kernarg_segment_size: 204,
            group_segment_fixed_size: 0,
            private_segment_fixed_size: 0,
            wavefront_size: 64,
            max_flat_workgroup_size: 128,
            args: vec![
                ptr_arg("vx", 0),
                ptr_arg("vy", 8),
                ptr_arg("ids", 16),
                struct_arg("fusion", 24, 80),
                ptr_arg("dst", 104),
                val32_arg("type_dst", 112),
                val32_arg("ncols_x", 116),
                struct_arg("nchannels_y", 120, 12),
                val32_arg("stride_row_x", 132),
                val32_arg("stride_col_y", 136),
                val32_arg("stride_col_dst", 140),
                struct_arg("channel_ratio", 144, 12),
                val32_arg("stride_channel_x", 156),
                val32_arg("stride_channel_y", 160),
                val32_arg("stride_channel_dst", 164),
                struct_arg("sample_ratio", 168, 12),
                val32_arg("stride_sample_x", 180),
                val32_arg("stride_sample_y", 184),
                val32_arg("stride_sample_dst", 188),
                val32_arg("ids_stride", 192),
            ],
        };
        let parsed_v3 = parse_ggml_mmvq_symbol(v3_name, &v3_meta).expect("v3 must match");
        assert_eq!(parsed_v3.qtype, GgmlMmQuantType::Q4_0);
        assert_eq!(
            parsed_v3.abi,
            GgmlMmvqAbi::V3Master {
                has_fusion: true,
                small_k: true,
            }
        );

        let mut v3_ka = [0u8; 204];
        v3_ka[0..8].copy_from_slice(&0xA000u64.to_le_bytes());
        v3_ka[8..16].copy_from_slice(&0xB000u64.to_le_bytes());
        v3_ka[104..112].copy_from_slice(&0xE000u64.to_le_bytes());
        v3_ka[112..116].copy_from_slice(&0u32.to_le_bytes()); // type_dst = F32
        v3_ka[116..120].copy_from_slice(&896u32.to_le_bytes()); // ncols_x
        v3_ka[132..136].copy_from_slice(&28u32.to_le_bytes()); // stride_row_x = 896/32
        v3_ka[140..144].copy_from_slice(&896u32.to_le_bytes()); // stride_col_dst
        v3_ka[152..156].copy_from_slice(&1u32.to_le_bytes()); // channel_ratio.z
        v3_ka[176..180].copy_from_slice(&1u32.to_le_bytes()); // sample_ratio.z
        let dec_v3 =
            decode_ggml_mmvq_launch(parsed_v3, &v3_meta, [448, 1, 1], [32, 2, 1], &v3_ka)
                .expect("decode v3");
        assert_eq!(dec_v3.ncols_x, 896);
        assert_eq!(dec_v3.nrows_dst, 896);
        assert!(dec_v3.is_simple_1d);

        // Non-F32 `type_dst` must cleanly reject native decode.
        v3_ka[112..116].copy_from_slice(&1u32.to_le_bytes());
        assert!(
            decode_ggml_mmvq_launch(parsed_v3, &v3_meta, [448, 1, 1], [32, 2, 1], &v3_ka).is_none()
        );

        // 4. MoE routed + shared expert (`ids_ptr != 0` and `fusion.shared_up != 0`):
        // large shapes (`>= 512` rows, multiple of 4) upgrade to W256 (`4` rows/WG), smaller stay W64.
        let mut moe_ka = [0u8; 204];
        moe_ka[0..8].copy_from_slice(&0xA000u64.to_le_bytes()); // vx
        moe_ka[8..16].copy_from_slice(&0xB000u64.to_le_bytes()); // vy
        moe_ka[16..24].copy_from_slice(&0xC000u64.to_le_bytes()); // ids_ptr
        moe_ka[32..40].copy_from_slice(&0xD000u64.to_le_bytes()); // fusion.gate
        moe_ka[64..68].copy_from_slice(&2u32.to_le_bytes()); // glu_op = SWIGLU
        moe_ka[72..80].copy_from_slice(&0xAA00u64.to_le_bytes()); // fusion.shared_up
        moe_ka[80..88].copy_from_slice(&0xBB00u64.to_le_bytes()); // fusion.shared_gate
        moe_ka[88..96].copy_from_slice(&0xCC00u64.to_le_bytes()); // fusion.shared_dst
        moe_ka[96..100].copy_from_slice(&512u32.to_le_bytes()); // shared_stride_col_dst
        moe_ka[104..112].copy_from_slice(&0xE000u64.to_le_bytes()); // dst
        moe_ka[112..116].copy_from_slice(&0u32.to_le_bytes()); // type_dst = F32
        moe_ka[116..120].copy_from_slice(&2048u32.to_le_bytes()); // ncols_x
        moe_ka[128..132].copy_from_slice(&8u32.to_le_bytes()); // nchannels_y.z
        moe_ka[132..136].copy_from_slice(&64u32.to_le_bytes()); // stride_row_x
        moe_ka[140..144].copy_from_slice(&512u32.to_le_bytes()); // stride_col_dst
        moe_ka[152..156].copy_from_slice(&1u32.to_le_bytes());
        moe_ka[176..180].copy_from_slice(&1u32.to_le_bytes());
        let dec_moe =
            decode_ggml_mmvq_launch(parsed_v3, &v3_meta, [256, 9, 1], [32, 2, 1], &moe_ka)
                .expect("decode moe");
        assert!(dec_moe.is_moe);
        assert!(!dec_moe.is_simple_1d);
        assert_eq!(dec_moe.width, MmvqWaveWidth::W256);
        assert_eq!(dec_moe.grid_dim, [128, 9, 1]);
        assert_eq!(dec_moe.block_dim, [128, 1, 1]);
        assert_eq!(dec_moe.ids_ptr, 0xC000);
        assert_eq!(dec_moe.shared_up_ptr, 0xAA00);
        assert_eq!(
            u32::from_le_bytes(dec_moe.kernarg[144..148].try_into().unwrap()),
            8
        );
        assert_eq!(
            u32::from_le_bytes(dec_moe.kernarg[152..156].try_into().unwrap()),
            8
        );

        moe_ka[96..100].copy_from_slice(&256u32.to_le_bytes());
        moe_ka[140..144].copy_from_slice(&256u32.to_le_bytes());
        let dec_moe_small =
            decode_ggml_mmvq_launch(parsed_v3, &v3_meta, [128, 9, 1], [32, 2, 1], &moe_ka)
                .expect("decode small moe");
        assert_eq!(dec_moe_small.width, MmvqWaveWidth::W64);
        assert_eq!(dec_moe_small.grid_dim, [256, 9, 1]);
    }

    #[test]
    fn mmvq_w256_f32_q8_0_metadata_and_llvm_ir_validate_all_targets() {
        for target in [
            IsaTarget::Gfx942,
            IsaTarget::Gfx950,
            IsaTarget::Gfx1100,
            IsaTarget::Gfx1200,
        ] {
            let metas = q4_gemv_module_kernel_metadata_list(target);
            assert_eq!(metas.len(), Q4_GEMV_KERNEL_COUNT);
            let meta = metas
                .iter()
                .find(|m| m.name == GGML_MMVQ_W256_F32_Q8_0_KERNEL_NAME)
                .expect("missing w256_f32_q8_0 metadata");
            assert_eq!(meta.kernarg_segment_size, GGML_MMVQ_KERNARG_BYTES);
            assert_eq!(meta.max_flat_workgroup_size, 128);
            assert_eq!(meta.group_segment_fixed_size, MmvqWaveWidth::W256.lds_bytes(target));

            let ir = emit_q4_gemv_module_llvm_ir(target);
            let marker = format!("define amdgpu_kernel void @{GGML_MMVQ_W256_F32_Q8_0_KERNEL_NAME}(");
            let start = ir.find(&marker).expect("missing w256_f32_q8_0 kernel def");
            let rest = &ir[start..];
            let end = rest.find("\n}\n").expect("closing brace");
            let fn_ir = &rest[..end + 2];
            assert!(fn_ir.contains(") #5 {"), "expected uncapped attr #5 on {target}");
            assert!(fn_ir.contains("@amda_mmvq_dyn_lds"));
            assert!(fn_ir.contains("ptr addrspace(3)"));
            assert!(fn_ir.contains("@llvm.amdgcn.rcp.f32("));
            let q_start = fn_ir.find("vy_q_init:").expect("missing vy_q_init");
            let q_end = fn_ir[q_start..].find("after_vy_q:").expect("missing after_vy_q") + q_start;
            let q_ir = &fn_ir[q_start..q_end];
            assert!(!q_ir.contains("fdiv float"), "w256_f32_q8_0 quantize stage must not use fdiv on {target}");
            assert!(fn_ir.contains("@llvm.amdgcn.s.barrier()"));
            validate_llvm_ir(&ir).unwrap_or_else(|e| panic!("{target} IR invalid: {e}"));
        }
    }

    #[test]
    fn w64_lds_quantize_and_dot_optimize_all_targets() {
        let mmvq_name = ggml_mmvq_kernel_name(MmvqWaveWidth::W64, GgmlMmQuantType::Q8_0);
        let qkv3_name = ggml_mmvq_qkv3_kernel_name(MmvqWaveWidth::W64, GgmlMmQuantType::Q8_0);
        for target in [
            IsaTarget::Gfx942,
            IsaTarget::Gfx950,
            IsaTarget::Gfx1100,
            IsaTarget::Gfx1200,
        ] {
            let ir = emit_q4_gemv_module_llvm_ir(target);
            for (kname, dot_pfx) in [(&mmvq_name, "ldsng"), (&qkv3_name, "ldsqkv")] {
                let marker = format!("define amdgpu_kernel void @{kname}(");
                let start = ir.find(&marker).unwrap_or_else(|| panic!("missing {kname} on {target}"));
                let rest = &ir[start..];
                let end = rest.find("\n}\n").expect("closing brace");
                let fn_ir = &rest[..end + 2];
                let q_start = fn_ir.find("vy_q_init:").expect("missing vy_q_init");
                let q_end =
                    fn_ir[q_start..].find("lds_dispatch:").expect("missing lds_dispatch") + q_start;
                let q_ir = &fn_ir[q_start..q_end];
                assert!(
                    !q_ir.contains("fdiv float"),
                    "{kname} vy quantize stage must not use fdiv on {target}"
                );
                assert!(
                    q_ir.contains("@llvm.amdgcn.rcp.f32("),
                    "{kname} vy quantize stage must use rcp.f32 on {target}"
                );
                assert!(
                    q_ir.contains("store i32 %vy_p0123, ptr addrspace(3) %vy_qlds, align 4"),
                    "{kname} vy quantize stage must use packed i32 LDS store on {target}"
                );
                assert!(
                    !q_ir.contains("store i8 %vy_qb8"),
                    "{kname} vy quantize stage must not emit byte-wise store i8 on {target}"
                );
                assert!(
                    fn_ir.contains(&format!("{dot_pfx}_u2:")),
                    "{kname} must emit u2 branch-free LDS dot loop on {target}"
                );
                assert!(
                    fn_ir.contains(&format!("{dot_pfx}_s1_body:")),
                    "{kname} must emit s1 full-step LDS dot body on {target}"
                );
                assert!(
                    fn_ir.contains(&format!("{dot_pfx}_tl_body:")),
                    "{kname} must emit tl scalar tail LDS dot body on {target}"
                );
                assert!(
                    !fn_ir.contains(&format!("%{dot_pfx}_ok = icmp")),
                    "{kname} must not emit per-block branch inside LDS dot loop on {target}"
                );
                assert!(
                    !fn_ir.contains("_is_odd, label"),
                    "{kname} must not branch on inner per-block odd flag in LDS dot on {target}"
                );
            }
            validate_llvm_ir(&ir).unwrap_or_else(|e| panic!("{target} IR invalid: {e}"));
        }
    }

    #[test]
    fn rms_norm_q8_1_strided_mul_add_metadata_and_ir_validate_all_targets() {
        assert_eq!(GGML_RMS_NORM_Q8_1_KERNARG_BYTES, 72);
        let ka_default = pack_ggml_rms_norm_q8_1_kernargs(
            0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 2048, 2048, 1e-5, 1.0, 2048, 2048,
        );
        let ka_zero_stride = pack_ggml_rms_norm_q8_1_kernargs_strided(
            0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 2048, 2048, 1e-5, 1.0, 2048, 2048, 0, 0,
        );
        assert_eq!(ka_default, ka_zero_stride);
        assert_eq!(u32::from_le_bytes(ka_default[64..68].try_into().unwrap()), 0);
        assert_eq!(u32::from_le_bytes(ka_default[68..72].try_into().unwrap()), 0);

        let ka_strided = pack_ggml_rms_norm_q8_1_kernargs_strided(
            0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 2048, 2048, 1e-5, 1.0, 2048, 2048, 2048, 512,
        );
        assert_eq!(
            u32::from_le_bytes(ka_strided[64..68].try_into().unwrap()),
            2048
        );
        assert_eq!(
            u32::from_le_bytes(ka_strided[68..72].try_into().unwrap()),
            512
        );

        for target in [
            IsaTarget::Gfx942,
            IsaTarget::Gfx950,
            IsaTarget::Gfx1100,
            IsaTarget::Gfx1200,
        ] {
            let metas = q4_gemv_module_kernel_metadata_list(target);
            let meta = metas
                .iter()
                .find(|m| m.name == GGML_RMS_NORM_Q8_1_KERNEL_NAME)
                .expect("missing rms_norm_q8_1 metadata");
            assert_eq!(meta.kernarg_segment_size, 72);
            let mul_arg = meta
                .args
                .iter()
                .find(|a| a.name == "mul_stride_row")
                .expect("missing mul_stride_row arg");
            let add_arg = meta
                .args
                .iter()
                .find(|a| a.name == "add_stride_row")
                .expect("missing add_stride_row arg");
            assert_eq!((mul_arg.offset, mul_arg.size), (64, 4));
            assert_eq!((add_arg.offset, add_arg.size), (68, 4));

            let ir = emit_q4_gemv_module_llvm_ir(target);
            let marker = format!("define amdgpu_kernel void @{GGML_RMS_NORM_Q8_1_KERNEL_NAME}(");
            let start = ir.find(&marker).expect("missing rms_norm_q8_1 def");
            let rest = &ir[start..];
            let end = rest.find("\n}\n").expect("closing brace");
            let fn_ir = &rest[..end + 2];
            assert!(fn_ir.contains("i32 %mul_stride_row, i32 %add_stride_row)"));
            assert!(fn_ir.contains("%mul_row_off = mul i64 %wg_x64, %msr64"));
            assert!(fn_ir.contains(
                "%mul_row_gep = getelementptr inbounds float, ptr addrspace(1) %in_mul_ptr, i64 %mul_row_off"
            ));
            assert!(fn_ir.contains("%add_row_off = mul i64 %wg_x64, %asr64"));
            assert!(fn_ir.contains(
                "%add_row_gep = getelementptr inbounds float, ptr addrspace(1) %in_add_ptr, i64 %add_row_off"
            ));
            assert!(fn_ir.contains(
                "%mul_ptr = select i1 %has_mul, ptr addrspace(1) %mul_row_gep, ptr addrspace(1) null"
            ));
            assert!(fn_ir.contains(
                "%add_ptr = select i1 %has_add, ptr addrspace(1) %add_row_gep, ptr addrspace(1) null"
            ));
            assert!(
                fn_ir.contains("@llvm.amdgcn.rsq.f32(")
                    && fn_ir.contains("@llvm.amdgcn.rcp.f32(")
                    && !fn_ir.contains("fdiv float"),
                "rms_norm_q8_1 must use rsq.f32 + rcp.f32 with zero software fdiv on {target}"
            );
            validate_llvm_ir(&ir).unwrap_or_else(|e| panic!("{target} IR invalid: {e}"));
        }
    }

    #[test]
    fn mmvq_dst_scale_epilogue_metadata_and_ir_validate_all_targets() {
        assert_eq!(GGML_MMVQ_KERNARG_BYTES, 160);
        assert_eq!(GGML_MMVQ_FLAG_F32_SRC, 1);
        assert_eq!(GGML_MMVQ_FLAG_DST_SCALE, 2);

        let mut ka = pack_single_mmvq_kernarg(
            0x1000, 0x2000, 0x3000, 0, 0, 0, 2048, 256, 64, 0, 256, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0.0,
            0, 0, 0, 0, 1, 0, u32::MAX,
        );
        // Default: flag bit 1 cleared, dst_scale bytes == 0 (bit-exact default, no multiply).
        assert_eq!(
            u32::from_le_bytes(ka[108..112].try_into().unwrap()) & GGML_MMVQ_FLAG_DST_SCALE,
            0
        );
        assert_eq!(&ka[156..160], &[0, 0, 0, 0]);

        // Preserves existing flag bits (e.g. F32_SRC) while enabling DST_SCALE.
        ka[108..112].copy_from_slice(&GGML_MMVQ_FLAG_F32_SRC.to_le_bytes());
        set_ggml_mmvq_dst_scale(&mut ka, 0.25);
        assert_eq!(
            u32::from_le_bytes(ka[108..112].try_into().unwrap()),
            GGML_MMVQ_FLAG_F32_SRC | GGML_MMVQ_FLAG_DST_SCALE
        );
        assert_eq!(
            f32::from_bits(u32::from_le_bytes(ka[156..160].try_into().unwrap())),
            0.25
        );

        let kernels = [
            (
                ggml_mmvq_kernel_name(MmvqWaveWidth::W64, GgmlMmQuantType::Q8_0),
                "write_out:",
            ),
            (
                ggml_mmvq_kernel_name(MmvqWaveWidth::W256, GgmlMmQuantType::Q8_0),
                "write_row0:",
            ),
            (
                ggml_mmvq_kernel_name(MmvqWaveWidth::W64, GgmlMmQuantType::Q4K),
                "write_out:",
            ),
            (
                ggml_mmvq_kernel_name(MmvqWaveWidth::W64, GgmlMmQuantType::Q6K),
                "write_out:",
            ),
            (GGML_MMVQ_W256_F32_Q8_0_KERNEL_NAME.to_owned(), "write_row0:"),
        ];
        for target in [
            IsaTarget::Gfx942,
            IsaTarget::Gfx950,
            IsaTarget::Gfx1100,
            IsaTarget::Gfx1200,
        ] {
            let metas = q4_gemv_module_kernel_metadata_list(target);
            let ir = emit_q4_gemv_module_llvm_ir(target);
            for (kname, ep_label) in &kernels {
                let meta = metas
                    .iter()
                    .find(|m| m.name == *kname)
                    .unwrap_or_else(|| panic!("missing {kname} metadata on {target}"));
                assert_eq!(meta.kernarg_segment_size, 160);
                let ds_arg = meta
                    .args
                    .iter()
                    .find(|a| a.name == "dst_scale")
                    .unwrap_or_else(|| panic!("missing dst_scale arg in {kname}"));
                assert_eq!((ds_arg.offset, ds_arg.size), (156, 4));

                let marker = format!("define amdgpu_kernel void @{kname}(");
                let start = ir
                    .find(&marker)
                    .unwrap_or_else(|| panic!("missing {kname} def on {target}"));
                let rest = &ir[start..];
                let end = rest.find("\n}\n").expect("closing brace");
                let fn_ir = &rest[..end + 2];
                assert!(fn_ir.contains("float %dst_scale)"));
                let ep_pos = fn_ir
                    .find(ep_label)
                    .unwrap_or_else(|| panic!("missing {ep_label} in {kname}"));
                let (pre_ep, ep_ir) = fn_ir.split_at(ep_pos);
                let pre_body = pre_ep.split("entry:").nth(1).expect("entry block");
                assert!(
                    !pre_body.contains("dst_scale"),
                    "{kname} must not touch dst_scale before epilogue on {target}"
                );
                assert!(ep_ir.contains("%ds_bit = and i32 %_reserved, 2"));
                assert!(ep_ir.contains("%has_dst_scale = icmp ne i32 %ds_bit, 0"));
                assert!(ep_ir.contains("br i1 %has_dst_scale, label %ep0_scale_res, label %ep0_do_store"));
                assert!(ep_ir.contains("%ep0_final_sc = fmul float %ep0_final_raw, %dst_scale"));
                if *ep_label == "write_row0:" {
                    assert!(ep_ir.contains("br i1 %has_dst_scale, label %ep1_scale_res, label %ep1_do_store"));
                    assert!(ep_ir.contains("%ep1_final_sc = fmul float %ep1_final_raw, %dst_scale"));
                }
            }
            validate_llvm_ir(&ir).unwrap_or_else(|e| panic!("{target} IR invalid: {e}"));
        }
    }
}
